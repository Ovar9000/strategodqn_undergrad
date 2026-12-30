"""How often does a network, in complete self-play games, stand next to a Flag that MUST be the Flag (public counts) and play
something else, and what does that cost? Run from "Modular Stratego/": python ../reports/2026-12-31_review/certain_flag.py NET.pt POOL.pt"""
import sys
sys.path.insert(0, '.')
import torch
from vec.engine import FLAG, VecStratego, rank_distribution
from vec.net import NetPolicy, load
dev, N = torch.device('cuda'), 1024
torch.manual_seed(9)
net, pool = load(sys.argv[1], dev).eval(), torch.load(sys.argv[2], map_location=dev, weights_only=True).long()
env, p, i = VecStratego(N, dev), NetPolicy(net, 1.0), torch.arange(N, device=dev)
env.reset(i, *(pool[torch.randint(0, pool.size(0), (N,), device=dev)] for _ in range(2)))
first, side0, chances, missed = torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, dtype=torch.long, device=dev), 0, 0
end = torch.zeros(N, dtype=torch.long, device=dev)
to = env.t.act_to.clamp(max=99)
while not bool(env.done.all()):
    dist = rank_distribution(env.opp, env.opp_rev, env.opp_mov, env.opp_long, env.t)
    sure = dist[:, FLAG - 1] > 0.9999
    assert bool((env.opp[sure & (env.opp > 0) & ~env.done[:, None]] == FLAG).all())
    can = (env.legal & sure[:, to]).any(1) & ~env.done
    live, a, mover = (~env.done).nonzero().flatten(), torch.zeros(N, dtype=torch.long, device=dev), env.side.clone()
    a[live] = p.act(env, live)
    took = env.opp[i, to[a]] == FLAG
    chances += int(can.sum()); missed += int((can & ~took).sum())
    new = can & ~took & ~first
    side0 = torch.where(new, mover, side0); first |= new
    env.step(a)
n = int(first.sum())
won = int((env.winner[first] == side0[first]).sum())
print(f'{sys.argv[1]}: {N} games, {chances} decisions with a certain Flag in reach, {missed} not taken ({100 * missed / max(chances, 1):.1f}%); '
      f'{n} games ({100 * n / N:.1f}%) with a miss, of which the same side still won {won} ({100 * won / max(n, 1):.1f}%), drew {int((env.winner[first] == 0).sum())}')
