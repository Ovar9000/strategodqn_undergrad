"""Resume damped_1 to 8 h, then its final test. Started detached from "Modular Stratego/" (pythonw, no console)."""
import os, subprocess, sys, time
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'
os.environ['PYTHONIOENCODING'] = 'utf-8'
PY = os.path.join(os.path.dirname(sys.executable), 'python.exe')
D = '../runs/damped_1'; NEW, POOL = f'{D}/net_final.pt', f'{D}/setups.pt'
OLD, OLDPOOL = '../runs/ppo_5_10x128/net_final.pt', '../runs/search/pool_ppo5big.pt'
E3 = '../runs/ppo_2/expert_styles.json#1'
def run(args, out, title=None):
    with open(out, 'a') as f:
        if title: f.write(f'=== {title} ({time.strftime("%H:%M")})\n'); f.flush()
        return subprocess.run([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=0x08000000).returncode
if not os.path.exists(NEW):
    rc = run(['-m', 'vec.damped', '--out', D, '--init', '../runs/e4_pool/net_final.pt', '--hours', '8', '--eval-every-min', '45', '--eval-games', '1000',
      '--lam-adv', '0.85', '--lam-val', '0.95', '--alpha', '0.01', '--alpha-end', '0.002', '--lr', '1e-4', '--lr-end', '2e-5', '--ema', '0.99', '--value-extra', '0.125',
      '--setup-pool', '2048', '--setup-init', '../runs/e4_pool/setups.pt', '--setup-tau', '0.02', '--setup-tau-end', '0.01', '--burn-in', '512',
      '--eval-ref', f'shipped={OLD}', 'lam=../runs/e4_lam/net_final.pt', '--seed', '31'], '../runs/damped_1.out')
    if rc or not os.path.exists(NEW): sys.exit(1)          # paused with STOP, or crashed: no final test
O, V = f'{D}/final_test.out', ['-m', 'vec.verify']
own = ['--setups-a', POOL]
run(V + [NEW, OLD] + own + ['--games', '2000', '--out', f'{D}/verify_shipped.json'], O, 'PRIMARY (fixed 2026-12-24): complete player vs ppo_5_10x128 on the default bank')
run(V + [NEW, OLD] + own + ['--setups-b', OLDPOOL, '--games', '1000', '--modes', 'sampled_raw', 'greedy_raw', '--out', f'{D}/verify_shipped_pool.json'], O, 'both with their own learned setups')
run(V + [NEW, OLD, '--games', '1000', '--modes', 'sampled_raw', 'greedy_raw', '--out', f'{D}/verify_shipped_oldbank.json'], O, 'default bank on both sides')
run(V + [NEW, f'{D}/ema_574.pt'] + own + ['--setups-b', f'{D}/setups_574.pt', '--games', '1000', '--modes', 'sampled_raw', 'greedy_raw', '--out', f'{D}/verify_574.json'], O, 'vs itself at 3.84 h (what the second half added)')
for x in ('expert', E3):
    run(V + [NEW, x] + own + ['--games', '1000', '--modes', 'sampled_raw', '--seeds', '61011', '61012'], O, f'new vs {x}')
    run(V + [OLD, x, '--games', '1000', '--modes', 'sampled_raw', '--seeds', '61011', '61012'], O, f'shipped vs {x}')
run([f'{D}/calib.py', '768', f'{NEW},{POOL}'], O, 'value calibration')
open(O, 'a').write(f'TESTS DONE {time.strftime("%H:%M")}\n')
