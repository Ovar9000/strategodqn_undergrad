"""Where does the belief of a self-play network fail: by phase of the game, by whose games they are? Same setup bank for all games.
Gain (nats per hidden piece) over the distribution that follows from counting. Run from "Modular Stratego/"."""
import sys
sys.path.insert(0, '.')
import torch
from vec.engine import VecStratego, rank_distribution
from vec.exam import Net
from vec.expert import VecExpert
from vec.net import NetPolicy, load
from vec.setups import diverse_setup_bank
dev, N = torch.device('cuda'), 512
nets = {n: load(p, dev) for n, p in (('ppo_5', '../runs/ppo_5/net_final.pt'), ('10x128', '../runs/ppo_5_10x128/net_final.pt'), ('damped_1', sys.argv[1]))}
players = {'experts': VecExpert(), 'damped_1': NetPolicy(nets['damped_1'], 1.0)}
bank = diverse_setup_bank(4000, seed=77).to(dev)
for who, pol in players.items():
    torch.manual_seed(3)
    env, i = VecStratego(N, dev), torch.arange(N, device=dev)
    env.reset(i, bank[:N], bank[N:2 * N])
    for ply in range(1, 402):
        live = (~env.done).nonzero().flatten()
        if ply in (1, 21, 51, 101, 201, 401):
            sub = live
            hidden = (env.opp[sub] > 0) & ~env.opp_rev[sub]
            counts = rank_distribution(env.opp, env.opp_rev, env.opp_mov, env.opp_long, env.t)[sub]
            pick = lambda lp: float(-(lp.gather(1, (env.opp[sub] - 1).clamp_min(0)[:, None]).squeeze(1) * hidden).sum() / hidden.sum())
            base = pick(counts.clamp_min(1e-6).log())
            row = []
            from vec.search import copy_rows
            e = copy_rows(env, sub)
            for n, net in nets.items():
                row.append(f'{n} {base - pick(Net(net)(e)[2]):+.3f}')
            shown = float((env.opp_rev[sub] & (env.opp[sub] > 0)).sum(1).float().mean())
            print(f'games of {who:9s} ply {ply - 1:3d}  games {sub.numel():3d}  shown {shown:4.1f}  counting {base:.3f} | ' + '  '.join(row), flush=True)
        a = torch.zeros(N, dtype=torch.long, device=dev)
        a[live] = pol.act(env, live).long()
        env.step(a)
