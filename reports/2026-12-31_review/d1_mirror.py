"""D1, criteria fixed with Neon before the games: does mirror averaging make the final network stronger, and is it more than
a sharper policy? Run from "Modular Stratego/":  python ../reports/2026-12-31_review/d1_mirror.py NET.pt POOL.pt [games] [seeds...]

Lines, each against the plain network at T = 1 (or greedy), default setup bank on both sides, the same fresh seeds:
  mirror (T=1), mirror by averaging probabilities (T=1), plain network at the temperature T* whose mean entropy equals the
  mirror average's, mirror greedy vs greedy; and the sampled line once more with the network's own setups (context).
Default on only if: greedy >= 52% on both seeds with pooled z >= 2.5, AND sampled >= 51.5% pooled with no seed under 50.5%, AND
mirror vs T* directly >= 51.0% pooled (z >= 1.5, no seed under 50%)."""
import json, sys, time
sys.path.insert(0, '.')
import torch
from vec.engine import VecStratego
from vec.ladder import play_match_balanced
from vec.net import NetPolicy, load, masked_logits
from vec.setups import diverse_setup_bank
from vec.symmetry import Mirrored
from vec.verify import fresh_seeds, score_stats

dev = torch.device('cuda')
path, games = sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 2000
pool = torch.load(sys.argv[2], map_location=dev, weights_only=True).long()
seeds = [int(s) for s in sys.argv[4:]] or fresh_seeds(2)
net = load(path, dev).eval()
mir = Mirrored(net).eval()
cl = lambda o: o.contiguous(memory_format=torch.channels_last)


class ProbMean:
    """The arithmetic mean of the two policies."""
    name = 'probmean'

    @torch.no_grad()
    def act(self, env, idx=None):
        o, _ = env.observe(idx)
        legal = env.legal if idx is None else env.legal[idx]
        with torch.autocast('cuda'):
            a, b = net(cl(o))[0], net(cl(mir.reflect(o)))[0]
        p = torch.softmax(masked_logits(a, legal), 1) + torch.softmax(masked_logits(b[:, mir.actions], legal), 1)
        return torch.multinomial(p, 1).squeeze(1)


@torch.no_grad()
def temperature_of_equal_entropy():
    env, bank, p = VecStratego(2048, dev), diverse_setup_bank(8000, seed=5).to(dev), NetPolicy(net, 1.0)
    i = torch.arange(2048, device=dev)
    env.reset(i, bank[:2048], bank[2048:4096])
    plain, both, tv = [], [], []
    ent = lambda l: -(torch.softmax(l, 1) * torch.log_softmax(l, 1).nan_to_num(neginf=0.0)).sum(1)
    for ply in range(400):
        if ply % 25 == 10:
            j = (~env.done).nonzero().flatten()
            o, _ = env.observe(j)
            with torch.autocast('cuda'):
                a, b = net(cl(o))[0], mir(cl(o))[0]
            a, b = masked_logits(a, env.legal[j]), masked_logits(b, env.legal[j])
            plain.append(a.cpu()); both.append(float(ent(b).mean()))
            tv.append(float((torch.softmax(a, 1) - torch.softmax(b, 1)).abs().sum(1).mean() / 2))
        env.step(p.act(env))
        d = env.done.nonzero().flatten()
        env.reset(d, bank[torch.randint(0, 8000, (d.numel(),), device=dev)], bank[torch.randint(0, 8000, (d.numel(),), device=dev)])
    want = sum(both) / len(both)
    H = lambda T: sum(float(ent((a / T).to(dev)).mean()) for a in plain) / len(plain)
    lo, hi = 0.3, 2.0
    for _ in range(18):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if H(m) < want else (lo, m)
    print(f'mean entropy: plain {H(1.0):.3f}, mirror average {want:.3f} -> T* = {lo:.3f}; TV(plain, average) {sum(tv) / len(tv):.3f}', flush=True)
    return lo


T = temperature_of_equal_entropy()
plain, greedy = NetPolicy(net, 1.0), NetPolicy(net, 0.0)
lines = {'mirror_sampled': (NetPolicy(mir, 1.0), plain), 'plain_at_T*': (NetPolicy(net, T), plain), 'probmean_sampled': (ProbMean(), plain),
         'mirror_vs_T*': (NetPolicy(mir, 1.0), NetPolicy(net, T)), 'mirror_greedy': (NetPolicy(mir, 0.0), greedy),
         'mirror_own_setups': (NetPolicy(mir, 1.0), plain)}
res = {'net': path, 'seeds': seeds, 'games': games, 'T*': T}
for name, (a, b) in lines.items():
    raw = []
    for s in seeds:
        torch.manual_seed(s)
        t, bank = time.time(), pool if name == 'mirror_own_setups' else diverse_setup_bank(20000, seed=s).to(dev)
        r = play_match_balanced(a, b, games, bank, dev)
        raw.append((r['wins'], r['losses'], r['draws']))
        x = score_stats(*raw[-1])
        print(f"{name:18s} seed {s}: {raw[-1]} {100 * x['score']:.2f}% +-{196 * x['se']:.2f} z {x['z']:.2f} ({time.time() - t:.0f}s)", flush=True)
    x = score_stats(*(sum(c) for c in zip(*raw)))
    print(f"{name:18s} pooled {100 * x['score']:.2f}% +-{196 * x['se']:.2f} z {x['z']:.2f}", flush=True)
    res[name] = {'raw': raw, **x}
json.dump(res, open('../reports/2026-12-31_review/d1_mirror.json', 'w'), indent=1)
