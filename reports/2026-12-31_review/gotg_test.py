"""Test of a Game of the Generals network, fixed before its run (D4): beats the random player > 95% and the scripted player > 70%,
sampled moves, 2 fresh seeds x 1000 games each. Run from "Modular Stratego/": python ../reports/2026-12-31_review/gotg_test.py NET.pt OUT.json"""
import json, sys
sys.path.insert(0, '.')
import torch
from vec.games import GameOfTheGenerals as G
from vec.gotg import RandomPolicy, RulePolicy
from vec.ladder import play_match_balanced
from vec.net import NetPolicy, load
from vec.symmetry import Mirrored
from vec.verify import fresh_seeds, score_stats
dev = torch.device('cuda')
net, seeds, out = load(sys.argv[1], dev).eval(), fresh_seeds(2), {}
lines = {'random': (NetPolicy(net, 1.0), RandomPolicy()), 'rules': (NetPolicy(net, 1.0), RulePolicy()), 'rules_greedy': (NetPolicy(net, 0.0), RulePolicy()),
         'mirror_vs_plain': (NetPolicy(Mirrored(net), 1.0), NetPolicy(net, 1.0))}
for name, (a, b) in lines.items():
    raw = []
    for s in seeds:
        torch.manual_seed(s)
        r = play_match_balanced(a, b, 1000, G.setup_bank(8000, s).to(dev), dev, game=G)
        raw.append((r['wins'], r['losses'], r['draws']))
    x = score_stats(*(sum(c) for c in zip(*raw)))
    out[name] = {'seeds': seeds, 'raw': raw, **x}
    print(f"{name:16s} {raw} {100 * x['score']:.2f}% +-{196 * x['se']:.2f}", flush=True)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
