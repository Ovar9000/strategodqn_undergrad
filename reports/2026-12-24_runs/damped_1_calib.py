"""Calibration of V on full on-policy games: predicted value vs discounted result. usage: calib.py GAMES net.pt[,pool.pt] ..."""
import sys, os, secrets, functools
print = functools.partial(print, flush=True)
sys.path.insert(0, os.getcwd())
import torch
from vec.damped import draw_setups
from vec.engine import VecStratego
from vec.net import load, masked_logits
from vec.setups import diverse_setup_bank
dev = torch.device('cuda'); G, DR = 0.998, -0.5
N = int(sys.argv[1])
@torch.no_grad()
def run(spec):
    p, *q = spec.split(',')
    net = load(p, dev).eval(); seed = secrets.randbelow(10**6); torch.manual_seed(seed)
    bank = diverse_setup_bank(8000, seed=seed).to(dev)
    pool = torch.load(q[0], map_location=dev, weights_only=True).long() if q else None
    env = VecStratego(N, dev); ar = torch.arange(N, device=dev)
    def draw():
        frm = torch.rand(N, device=dev) < 0.7 if pool is not None else torch.zeros(N, dtype=torch.bool, device=dev)
        s = bank[torch.randint(0, len(bank), (N,), device=dev)]
        return (torch.where(frm[:, None], pool[torch.randint(0, len(pool), (N,), device=dev)], s) if pool is not None else s), frm
    (sa, fa), (sb, fb) = draw(), draw()
    env.reset(ar, sa, sb)
    V = torch.zeros(1500, N, device=dev); live = torch.zeros(1500, N, dtype=torch.bool, device=dev)
    z = torch.zeros(N, device=dev); L = torch.zeros(N, dtype=torch.long, device=dev)
    for t in range(1500):
        if t % 8 == 0 and env.done.all(): break
        live[t] = ~env.done
        if not live[t].any(): continue
        ix = live[t].nonzero().flatten()
        obs, _ = env.observe(ix)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg, v = net(obs.contiguous(memory_format=torch.channels_last))
        V[t, ix] = v.float()
        a = torch.zeros(N, dtype=torch.long, device=dev)
        a[ix] = torch.multinomial(torch.softmax(masked_logits(lg, env.legal[ix]), 1), 1).squeeze(1)
        d, r = env.step(a)
        z = torch.where(d, r.float(), z); L = torch.where(d, t + 1, L)
    tt = torch.arange(1500, device=dev)[:, None]
    same = (L[None] - 1 - tt) % 2 == 0
    res = torch.where(z[None] == 0, DR, torch.where(same, z[None], -z[None]))
    k = torch.where(same, (L[None] - 1 - tt) // 2, (L[None] - 2 - tt) // 2).clamp_min(0)
    ret = res * G ** k
    print(f'\n{spec} seed {seed} games {N} len {L.float().mean():.0f} draws {(z==0).float().mean():.3f}')
    edges = torch.tensor([-1.01, -.9, -.7, -.4, -.15, .15, .4, .7, .9, 1.01], device=dev)
    def line(name, m):
        w = m.float(); n = w.sum(0); dsum = ((V - ret) * w).sum(0); tot = n.sum()
        if tot == 0: return
        bias = dsum.sum() / tot; se = ((dsum - bias * n) ** 2).sum().sqrt() / tot      # clustered by game
        print(f'{name:18s} n {int(tot):7d}  V {float((V*w).sum()/tot):+.3f}  actual {float((ret*w).sum()/tot):+.3f}  V-actual {float(bias):+.3f} +-{1.96*float(se):.3f}')
    line('all', live)
    for lo, hi in zip(edges[:-1], edges[1:]): line(f'V in [{lo:.2f},{hi:.2f})', live & (V >= lo) & (V < hi))
    for name, f0, f1 in (('pool', fa, fb), ('bank', ~fa, ~fb)):
        m = torch.zeros_like(live); m[0] = f0; line(f'ply 0 {name}', m)
        m = torch.zeros_like(live); m[1] = f1; line(f'ply 1 {name}', m)
for s in sys.argv[2:]: run(s)
