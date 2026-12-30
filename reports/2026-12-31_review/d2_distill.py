"""D2, criteria fixed with Neon before the run: teach the final network its own mirror average, so that one forward pass is enough.
Waits for the queue (after.py), distils for some minutes, then tests net_final.pt against its parent on 2 x 2000 fresh games (default bank).
Accepted only if: greedy >= 52% pooled, sampled >= 49.5% pooled, disagreement with the mirrored policy at ply 100 at least halved, belief
log-loss in the exam not worse by more than 0.02. Run from "Modular Stratego/": python ../reports/2026-12-31_review/d2_distill.py [minutes]"""
import os, subprocess, sys, time
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'
sys.path.insert(0, '.')
PY = os.path.join(os.path.dirname(sys.executable), 'python.exe')
P, S, R = '../runs/damped_1/net_final.pt', '../runs/damped_1_sym', '../reports/2026-12-31_review'
def run(args, out):
    with open(out, 'a') as f:
        return subprocess.run([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=0x08000000).returncode


def asymmetry():
    import torch
    from vec.engine import VecStratego
    from vec.net import NetPolicy, load, masked_logits
    from vec.setups import diverse_setup_bank
    from vec.symmetry import Mirrored
    dev, N = torch.device('cuda'), 1024
    parent = load(P, dev).eval()
    env, bank, i = VecStratego(N, dev), diverse_setup_bank(8000, seed=77).to(dev), torch.arange(N, device=dev)
    env.reset(i, bank[:N], bank[N:2 * N])
    for _ in range(100):
        live = (~env.done).nonzero().flatten()
        a = torch.zeros(N, dtype=torch.long, device=dev)
        a[live] = NetPolicy(parent, 1.0).act(env, live)
        env.step(a)
    j = (~env.done).nonzero().flatten()
    obs, legal = env.observe(j)[0], env.legal[j]
    for name, path in (('parent', P), ('distilled', f'{S}/net_final.pt')):
        net = load(path, dev).eval()
        m = Mirrored(net)
        with torch.no_grad():
            a, b = torch.softmax(masked_logits(net(obs)[0], legal), 1), torch.softmax(masked_logits(net(m.reflect(obs))[0][:, m.actions], legal), 1)
        print(f'{name}: ply 100, {j.numel()} positions, TV(policy, mirrored policy) {float((a - b).abs().sum(1).mean() / 2):.3f}, '
              f'same best move {float((a.argmax(1) == b.argmax(1)).float().mean()):.2f}', flush=True)


if sys.argv[1:] == ['asymmetry']:
    asymmetry(); sys.exit()
while not (os.path.exists(f'{R}/gotg_test.txt') and 'QUEUE DONE' in open(f'{R}/gotg_test.txt').read()):
    time.sleep(10)
O = f'{R}/d2_distill.txt'
run(['-m', 'vec.distill', '--teacher', f'mirror:{P}', '--init', P, '--out', S, '--minutes', sys.argv[1] if len(sys.argv) > 1 else '15', '--lr', '1e-4', '--lr-end',
     '1e-5', '--weight-decay', '0', '--warmup', '0', '--belief-coef', '0.05', '--burn-in', '512', '--envs', '1024', '--setups-file', '../runs/damped_1/setups.pt',
     '--eval-every', '0', '--eval-games', '0', '--seed', '12'], '../runs/damped_1_sym.out')
run([f'{R}/d2_distill.py', 'asymmetry'], O)
run(['-m', 'vec.verify', f'{S}/net_final.pt', P, '--games', '2000', '--modes', 'sampled_raw', 'greedy_raw', '--out', f'{R}/d2_verify.json'], O)
run(['-m', 'vec.exam', P, f'{S}/net_final.pt', '--positions', '24000', '--out', f'{R}/d2_exam.json'], O)
open(O, 'a').write(f'D2 DONE {time.strftime("%H:%M")}\n')
