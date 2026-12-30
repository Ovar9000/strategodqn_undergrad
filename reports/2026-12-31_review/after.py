"""The agreed queue for the GPU after damped_1: waits for its final tests, then D1 (mirror test), then the Game of the Generals run and
its test. Started detached (pythonw) from "Modular Stratego/". Stops if runs/damped_1/STOP_AFTER exists."""
import os, subprocess, sys, time
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'
os.environ['PYTHONIOENCODING'] = 'utf-8'
PY = os.path.join(os.path.dirname(sys.executable), 'python.exe')
D, R, G = '../runs/damped_1', '../reports/2026-12-31_review', '../runs/gotg_1'
def run(args, out):
    if os.path.exists(f'{D}/STOP_AFTER'): sys.exit()
    with open(out, 'a') as f:
        return subprocess.run([PY, '-u'] + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=0x08000000).returncode
while not (os.path.exists(f'{D}/final_test.out') and 'TESTS DONE' in open(f'{D}/final_test.out').read()):
    if os.path.exists(f'{D}/STOP_AFTER') or time.localtime().tm_hour >= 9: sys.exit()
    time.sleep(20)
run([f'{R}/d1_mirror.py', f'{D}/net_final.pt', f'{D}/setups.pt', '2000'], f'{R}/d1_mirror.txt')
run(['-m', 'vec.damped', '--game', 'gotg', '--out', G, '--channels', '64', '--blocks', '6', '--hours', '0.5', '--envs', '2048', '--steps', '32', '--minibatch', '512',
     '--lr', '1e-3', '--lr-end', '1e-4', '--alpha', '0.03', '--alpha-end', '0.005', '--lam-adv', '0.85', '--lam-val', '0.95', '--ema', '0.97', '--no-battle', '100',
     '--value-extra', '0.125', '--eval-every-min', '5', '--eval-games', '400', '--eval-ref', 'random=gotg-random', 'rules=gotg-rules', '--seed', '2'], '../runs/gotg_1.out')
run([f'{R}/gotg_test.py', f'{G}/net_final.pt', f'{R}/gotg_test.json'], f'{R}/gotg_test.txt')
open(f'{R}/gotg_test.txt', 'a').write(f'QUEUE DONE {time.strftime("%H:%M")}\n')
