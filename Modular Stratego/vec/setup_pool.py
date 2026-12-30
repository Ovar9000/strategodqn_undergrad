"""
Setups drawn from the maximum-entropy optimum of the network's own value estimate.

Choosing a starting arrangement s to maximise  E[V(s)] + tau * entropy  has the closed-form solution
p(s) ~ exp(V(s) / tau). V(s) is what the policy-value network predicts at ply 0, where the
observation depends on the own arrangement only (all 40 enemy pieces are hidden). So instead of
training a second network to place the pieces (Ataraxos uses a 12.6M-parameter transformer), a pool of
Markov chains samples that distribution directly: propose swapping two pieces, accept with
probability min(1, exp((V' - V) / tau)). tau sets how varied (hard to predict) the setups stay.

    python -m vec.setup_pool --net <net.pt> --out bank.pt --size 4096 --steps 800 --tau 0.03
    python -m vec.setup_pool --net <net.pt> --compare bank.pt        # plays it against the default bank
"""
import argparse
import time
from typing import Dict, Tuple

import torch

from vec.engine import BOMB, FLAG, SCOUT
from vec.games import Stratego
from vec.net import NetPolicy, PolicyValueNet, load
from vec.setups import diverse_setup_bank


@torch.no_grad()
def setup_value(net: PolicyValueNet, setups: torch.Tensor, chunk: int = 4096, game=Stratego) -> torch.Tensor:
    """(M,) predicted result of the side to move at ply 0 with these setups."""
    dev = setups.device
    out = []
    for s in setups.split(chunk):
        env = game.make_env(s.size(0), dev)
        env.reset(torch.arange(s.size(0), device=dev), s, s)     # the enemy's (hidden) ranks are not observed
        obs, _ = env.observe()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            _, v = net(obs.contiguous(memory_format=torch.channels_last))
        out.append(v.float())
    return torch.cat(out)


@torch.no_grad()
def mcmc_steps(net: PolicyValueNet, setups: torch.Tensor, values: torch.Tensor, steps: int,
               tau: float, game=Stratego) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """`steps` Metropolis swaps on every chain. Returns (setups, values, share of proposals accepted)."""
    M, dev = setups.size(0), setups.device
    ar = torch.arange(M, device=dev)
    setups, values, acc = setups.clone(), values.clone(), 0.0
    for _ in range(steps):
        i = torch.randint(0, setups.size(1), (M,), device=dev)
        # j: a square with a different rank (a swap of equal pieces would waste the evaluation). Either
        # square of a pair can be drawn first, and the pair holds the same two ranks after the swap,
        # so a swap and its reverse are proposed equally often.
        differs = setups != setups[ar, i][:, None]
        j = torch.multinomial(differs.float(), 1).squeeze(1)
        prop = setups.clone()
        prop[ar, i], prop[ar, j] = setups[ar, j], setups[ar, i]
        v = setup_value(net, prop, game=game)
        ok = torch.rand(M, device=dev).log() < (v - values) / tau
        setups = torch.where(ok[:, None], prop, setups)
        values = torch.where(ok, v, values)
        acc += float(ok.float().mean())
    return setups, values, acc / max(steps, 1)


def describe(bank: torch.Tensor) -> Dict[str, float]:
    """How varied a bank is: entropy (nats) of the rank on each square averaged over squares (uniform
    placement: 2.24), and where the Flag and the Bombs next to it are."""
    b = bank.cpu()
    onehot = torch.nn.functional.one_hot(b, 13).float().mean(0)[:, 1:]        # (40, 12)
    ent = float(-(onehot * onehot.clamp_min(1e-9).log()).sum(1).mean())
    flag = (b == FLAG).float().argmax(1)
    r, c = flag // 10, flag % 10
    guarded, total = torch.zeros(b.size(0)), torch.zeros(b.size(0))
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < 4) & (cc >= 0) & (cc < 10)
        total += rr < 0                                      # in front of the first row: open ground
        sq = (rr.clamp(0, 3) * 10 + cc.clamp(0, 9))
        total += ok
        guarded += ok & (b[torch.arange(b.size(0)), sq] == BOMB)
    return {'square_entropy': ent, 'flag_back_row': float((r == 3).float().mean()),
            'flag_corner': float(((r == 3) & ((c == 0) | (c == 9))).float().mean()),
            'flag_sealed_by_bombs': float((guarded == total).float().mean()),
            'scouts_front_row': float((b[:, :10] == SCOUT).float().sum(1).mean()),
            'bombs_front_row': float((b[:, :10] == BOMB).float().sum(1).mean()),
            'distinct': float(torch.unique(b, dim=0).size(0)) / b.size(0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--net', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--compare', default=None)
    ap.add_argument('--size', type=int, default=4096)
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--tau', type=float, default=0.03)
    ap.add_argument('--games', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args(argv)
    from vec.ladder import play_match_balanced
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    net = load(args.net, dev).eval()
    base = diverse_setup_bank(max(args.size, 8000), seed=args.seed).to(dev)
    bank_path = args.compare
    if args.out:
        s = base[:args.size]
        v = setup_value(net, s)
        print(f'start: V {float(v.mean()):+.3f} (sd {float(v.std()):.3f}) {describe(s)}', flush=True)
        t0, done = time.time(), 0
        while done < args.steps:
            k = min(100, args.steps - done)
            s, v, acc = mcmc_steps(net, s, v, k, args.tau)
            done += k
            print(f'step {done}: V {float(v.mean()):+.3f} (sd {float(v.std()):.3f}) accepted {acc:.2f} {time.time() - t0:.0f}s', flush=True)
        print(describe(s))
        torch.save(s.to(torch.uint8).cpu(), args.out)
        bank_path = args.out
    if bank_path and args.games:
        bank = torch.load(bank_path, map_location=dev, weights_only=True).long()
        p = NetPolicy(net, 1.0)
        r = play_match_balanced(p, p, args.games, bank, dev, bank_b=base)
        print(f"same network, this bank vs the default bank: {r['wins']}/{r['losses']}/{r['draws']} "
              f"score {100 * r['score_rate']:.1f}% ({args.games} games)", flush=True)


if __name__ == '__main__':
    main()
