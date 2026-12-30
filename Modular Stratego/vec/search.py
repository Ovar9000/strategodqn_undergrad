"""
Play-time search over sampled hidden positions (after Sokota et al., arXiv 2511.07312, section S3.7).

At a position the side to move cannot see the enemy's ranks. The search
  1. samples complete hidden arrangements from the network's belief head, always consistent with what
     is public (the exact multiset of hidden ranks; moved pieces are not Bombs or the Flag; long movers
     are Scouts);
  2. for each candidate move and each sampled arrangement plays the move and then lets the network
     play both sides for `depth - 1` more plies, each side seeing only its own view;
  3. averages the value the network gives the positions reached (or the result, if the game ended);
  4. takes one step of magnetic mirror descent from the network's policy pi:
         pi_search ~ [exp(q) * magnet^alpha * pi^eta]^(1 / (alpha + eta)).
The step size keeps the search close to pi unless the evidence is strong; without that term the search
overfits its own rollouts and plays far worse than the network alone (the paper's ablation).

Hidden enemy ranks are never read: the environment's `opp` is used only for occupancy, for revealed
pieces and for the public multiset of what is still hidden (test/test_search.py checks this).
"""
from dataclasses import dataclass
from typing import Optional

import torch

from vec.damped import magnet_log_probs
from vec.engine import BOMB, FLAG, NUM_RANKS, NUM_SQUARES, SCOUT, VecStratego
from vec.net import PolicyValueNet, masked_logits

STATE_FIELDS = ('own', 'opp', 'own_rev', 'opp_rev', 'own_mov', 'opp_mov', 'own_long', 'opp_long', 'side', 'ply',
                'nb', 'done', 'winner', 'end_type', 'legal', 'last', 'own_hist', 'opp_hist')


@dataclass
class SearchConfig:
    rollouts: int = 256          # per decision, shared by its candidate moves
    depth: int = 20              # plies, the candidate move included; even, so that the leaf is our own turn
    candidates: int = 10         # at most this many moves, the network's most likely ones
    min_prob: float = 0.003      # and none the network finds less likely than this
    eta: float = 0.02            # reverse KL to the network's policy
    alpha: float = 0.002         # reverse KL to the magnet
    gamma: float = 0.998         # discount per own decision, as in training
    draw: float = -0.5           # value of a draw, as in training
    sweeps: int = 100            # Metropolis sweeps over all hidden squares that refine each sampled arrangement
    belief_temp: float = 1.0     # > 1 flattens the belief (robustness to unusual opponents)
    max_rows: int = 6144         # simulated games run at once


def copy_rows(env: VecStratego, rows: torch.Tensor) -> VecStratego:
    """A new environment whose game k is a copy of game rows[k]."""
    out = VecStratego(rows.numel(), env.device, max_plies=env.max_plies, no_battle_plies=env.no_battle_plies)
    for f in STATE_FIELDS:
        setattr(out, f, getattr(env, f)[rows].clone())
    return out


@torch.no_grad()
def sample_worlds(belief_logits: torch.Tensor, opp: torch.Tensor, opp_rev: torch.Tensor, opp_mov: torch.Tensor,
                  opp_long: torch.Tensor, worlds: int, sweeps: int = 100, temp: float = 1.0) -> torch.Tensor:
    """(B, worlds, 100) enemy ranks: revealed pieces as they are, hidden ones sampled with
    probability ~ prod_s belief(rank on s), subject to the public constraints.

    A sequential draw without replacement gives a consistent start (moved pieces first, so a legal
    completion always exists); Metropolis sweeps over the hidden squares then remove the order bias."""
    B, dev = opp.size(0), opp.device
    M = B * worlds
    present = opp > 0
    hidden = present & ~opp_rev
    counts = torch.zeros(B, NUM_RANKS + 1, device=dev).scatter_add_(1, torch.where(hidden, opp, 0), hidden.float())[:, 1:]
    logb = torch.log_softmax(belief_logits.float() / temp, 1).transpose(1, 2).clamp_min(-20.0)      # (B, 100, 12)
    ninf = torch.tensor(-1e6, device=dev)
    moved = (hidden & opp_mov)[..., None]
    immobile = torch.zeros(NUM_RANKS, dtype=torch.bool, device=dev)
    immobile[[FLAG - 1, BOMB - 1]] = True
    logb = torch.where(moved & immobile, ninf, logb)
    scout = torch.zeros(NUM_RANKS, dtype=torch.bool, device=dev)
    scout[SCOUT - 1] = True
    logb = torch.where((hidden & opp_long)[..., None] & ~scout, ninf, logb)
    logb = logb.repeat_interleave(worlds, 0)                                                         # (M, 100, 12)
    cnt = counts.repeat_interleave(worlds, 0)
    hid = hidden.repeat_interleave(worlds, 0)
    # order: long movers, then moved pieces, then the rest, random within each group
    group = torch.where(opp_long, 0.0, torch.where(opp_mov, 1.0, 2.0)).repeat_interleave(worlds, 0)
    key = torch.where(hid, group + torch.rand(M, NUM_SQUARES, device=dev), 9.0)
    H = int(hidden.sum(1).max()) if B else 0
    order = key.argsort(1)[:, :max(H, 1)]                                                            # (M, H)
    n_hid = hid.sum(1)
    ar = torch.arange(M, device=dev)
    w = torch.where(opp_rev, opp, torch.zeros_like(opp)).repeat_interleave(worlds, 0)
    for k in range(H):
        live = k < n_hid
        sq = order[:, k]
        lp = logb[ar, sq].masked_fill(cnt <= 0, -1e9)
        g = -torch.log(-torch.log(torch.rand_like(lp).clamp(1e-9, 1 - 1e-7)))
        r = (lp + g).argmax(1)
        w[ar, sq] = torch.where(live, r + 1, w[ar, sq])
        cnt[ar, r] -= live.float()
    # Metropolis sweeps: each one pairs up all hidden squares at random and proposes to swap every pair. The
    # pairs are disjoint, so they can be accepted independently; one sweep does the work of H / 2 single swaps.
    pairs = H // 2
    row = ar[:, None]
    for _ in range(sweeps if pairs else 0):
        slot = torch.rand(M, H, device=dev).masked_fill(torch.arange(H, device=dev) >= n_hid[:, None], 9.0).argsort(1)
        i, j = order[row, slot[:, :2 * pairs:2]], order[row, slot[:, 1:2 * pairs:2]]                 # (M, pairs)
        ok = 2 * torch.arange(pairs, device=dev) + 1 < n_hid[:, None]                                # both squares exist
        ri, rj = w[row, i], w[row, j]
        x, y = (ri - 1).clamp_min(0), (rj - 1).clamp_min(0)
        delta = logb[row, i, y] + logb[row, j, x] - logb[row, i, x] - logb[row, j, y]
        ok = ok & (torch.rand(M, pairs, device=dev).clamp_min(1e-9).log() < delta)
        w[row, i], w[row, j] = torch.where(ok, rj, ri), torch.where(ok, ri, rj)
    return w.view(B, worlds, NUM_SQUARES)


class SearchPolicy:
    """The network plus search, as an arena policy. `temperature` 1 samples pi_search, 0 plays its mode, others sharpen or flatten it."""

    def __init__(self, net: PolicyValueNet, cfg: Optional[SearchConfig] = None, temperature: float = 1.0,
                 rollout_net: Optional[PolicyValueNet] = None, safe: bool = False, name: str = 'search'):
        self.net, self.cfg, self.temperature, self.safe, self.name = net, cfg or SearchConfig(), temperature, safe, name
        if self.cfg.depth < 2 or self.cfg.depth % 2:
            raise ValueError('depth must be even: an odd one ends on the enemy\'s turn, whose value is not minus ours')
        self.rollout_net = rollout_net or net
        self.last = None                      # details of the last call (for the player page)

    def _forward(self, net, obs, belief=False):
        with torch.autocast(obs.device.type, dtype=torch.bfloat16, enabled=obs.is_cuda):
            return net(obs.contiguous(memory_format=torch.channels_last), with_belief=belief)

    @torch.no_grad()
    def act(self, env: VecStratego, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        idx = torch.arange(env.n, device=env.device) if idx is None else idx
        W = max(self.cfg.rollouts // self.cfg.candidates, 1)
        per_root = self.cfg.candidates * W
        out = [self._act_chunk(env, c) for c in idx.split(max(self.cfg.max_rows // per_root, 1))]
        return torch.cat(out)

    def _act_chunk(self, env: VecStratego, idx: torch.Tensor) -> torch.Tensor:
        c, dev, B = self.cfg, env.device, idx.numel()
        self.net.eval()
        self.rollout_net.eval()
        obs, _ = env.observe(idx)
        logits, v0, belief = self._forward(self.net, obs, belief=True)
        legal = env.legal[idx]
        if self.safe:
            from vec.safety import safe_mask_for_env
            legal = safe_mask_for_env(env, idx)
        lp = torch.log_softmax(masked_logits(logits, legal), 1)
        K = min(c.candidates, int(legal.sum(1).max()))
        top_lp, top_a = lp.topk(K, 1)                                                   # (B, K)
        cand = (top_lp > torch.log(torch.tensor(c.min_prob))) & torch.isfinite(top_lp)
        cand[:, 0] = True
        n_cand = cand.sum(1)
        W = max(c.rollouts // c.candidates, 1)
        # a position with fewer candidates spreads the same number of rollouts over them
        search = n_cand > 1
        rows_g, rows_k = (cand & search[:, None]).nonzero(as_tuple=True)
        q = torch.zeros(B, K, device=dev)
        se = torch.zeros(B, K, device=dev)
        if rows_g.numel():
            per = (c.rollouts // n_cand.clamp_min(1)).clamp(min=W)                      # worlds per position
            Wmax = int(per[search].max())
            worlds = sample_worlds(belief.float(), env.opp[idx], env.opp_rev[idx], env.opp_mov[idx],
                                   env.opp_long[idx], Wmax, c.sweeps, c.belief_temp)
            reps = per[rows_g]
            g = rows_g.repeat_interleave(reps)
            k = rows_k.repeat_interleave(reps)
            first = torch.cumsum(reps, 0) - reps
            world = torch.arange(g.numel(), device=dev) - first.repeat_interleave(reps)
            val = torch.cat([self._rollout(env, idx[gg], worlds[gg, ww], top_a[gg, kk])
                             for gg, kk, ww in zip(g.split(c.max_rows), k.split(c.max_rows), world.split(c.max_rows))])
            cell = g * K + k
            n = torch.zeros(B * K, device=dev).scatter_add_(0, cell, torch.ones_like(val))
            s1 = torch.zeros(B * K, device=dev).scatter_add_(0, cell, val)
            s2 = torch.zeros(B * K, device=dev).scatter_add_(0, cell, val * val)
            mean = s1 / n.clamp_min(1)
            q = mean.view(B, K)
            se = ((s2 / n.clamp_min(1) - mean ** 2).clamp_min(0) / n.clamp_min(1)).sqrt().view(B, K)
        mag = magnet_log_probs(legal).gather(1, top_a)
        score = (q + c.alpha * mag + c.eta * top_lp) / (c.alpha + c.eta)
        score = score.masked_fill(~cand, float('-inf'))
        post = torch.softmax(score, 1)
        if self.temperature > 0:
            pick = torch.multinomial(torch.softmax(score / self.temperature, 1), 1).squeeze(1)
        else:
            pick = post.argmax(1)
        self.last = {'actions': top_a, 'prior': top_lp.exp(), 'q': q, 'se': se, 'post': post, 'cand': cand,
                     'value': v0.float()}
        return top_a.gather(1, pick[:, None]).squeeze(1)

    def _rollout(self, env, rows, worlds, first_action) -> torch.Tensor:
        """Discounted value of each simulated game for the side to move at the root."""
        c = self.cfg
        sim = copy_rows(env, rows)
        sim.opp = torch.where((sim.opp > 0) & ~sim.opp_rev, worlds, sim.opp)
        root_side = sim.side.clone()
        val = torch.zeros(sim.n, device=env.device)
        actions = first_action.clone()
        for d in range(c.depth):
            done, res = sim.step(actions)
            mover_is_root = d % 2 == 0
            z = res.float() if mover_is_root else -res.float()
            z = torch.where(res == 0, torch.full_like(z, c.draw), z)
            # as in training (vec.ppo.side_gae): a result counts in full for the decision it follows
            val = torch.where(done, z * c.gamma ** (d // 2), val)
            live = (~sim.done).nonzero().flatten()
            if live.numel() == 0:
                return val
            last = d == c.depth - 1
            o, _ = sim.observe(live)
            lg, v = self._forward(self.net if last else self.rollout_net, o)
            if last:
                sign = torch.where(sim.side[live] == root_side[live], 1.0, -1.0)
                val[live] = sign * v.float() * c.gamma ** ((d + 1) // 2)
            else:
                p = torch.softmax(masked_logits(lg, sim.legal[live]), 1)
                actions[live] = torch.multinomial(p, 1).squeeze(1)
        return val


def main(argv=None):
    """python -m vec.search --net A.pt [--opp B.pt] --games 300 --rollouts 200 --depth 10
    plays A + search against B (default: A) without search, both sampling, balanced colours."""
    import argparse
    import json
    import time

    from vec.ladder import play_match_balanced
    from vec.net import NetPolicy, load
    from vec.setups import diverse_setup_bank
    from vec.verify import score_stats

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument('--net', required=True)
    ap.add_argument('--opp', default=None)
    ap.add_argument('--rollout-net', default=None)
    ap.add_argument('--games', type=int, default=300)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--safe', action='store_true', help='safety filter on both sides')
    ap.add_argument('--setups-a', default=None, help="the searching player's own setup pool (default: the default bank)")
    ap.add_argument('--setups-b', default=None, help="the opponent's own setup pool (default: the default bank)")
    ap.add_argument('--out', default=None, help='append the result to this JSON-lines file')
    for f, v in SearchConfig().__dict__.items():
        ap.add_argument('--' + f.replace('_', '-'), type=type(v), default=v)
    args = ap.parse_args(argv)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False                      # the batch size changes every ply
    torch.manual_seed(args.seed)
    cfg = SearchConfig(**{f: getattr(args, f) for f in SearchConfig().__dict__})
    net = load(args.net, dev).eval()
    opp = load(args.opp, dev).eval() if args.opp else net
    roll = load(args.rollout_net, dev).eval() if args.rollout_net else None
    bank = diverse_setup_bank(8000, seed=args.seed).to(dev)
    own = [bank if p is None else torch.load(p, map_location=dev, weights_only=True).long() for p in (args.setups_a, args.setups_b)]
    t0 = time.time()
    r = play_match_balanced(SearchPolicy(net, cfg, rollout_net=roll, safe=args.safe), NetPolicy(opp, 1.0, safe=args.safe),
                            args.games, own[0], dev, bank_b=own[1])
    s = score_stats(r['wins'], r['losses'], r['draws'])
    print(f"[search] {args.net} +search {cfg} vs {args.opp or 'itself'} (setups {args.setups_a or 'default'} vs {args.setups_b or 'default'}): {r['wins']}/{r['losses']}/{r['draws']} "
          f"score {100 * s['score']:.1f}% +- {100 * s['se']:.1f} (z {s['z']:+.2f}), {time.time() - t0:.0f}s", flush=True)
    if args.out:
        with open(args.out, 'a') as f:
            f.write(json.dumps({'args': vars(args), 'result': r, 'stats': s, 'seconds': time.time() - t0}) + '\n')


if __name__ == '__main__':
    main()
