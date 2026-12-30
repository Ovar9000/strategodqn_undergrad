# Session notes, 2026-12-24 onward (is PPO the best option on this laptop?)

User request: check whether PPO is really the best choice for on-device training, find something
better, be careful with storage, no cloud. Start: ppo_5_10x128 (Elo 2140 on the ladder, expert = 1500).
Disk at start: C: 46 GB free, runs/ 3.6 GB (memory_probe 866 MB, exploit 213 MB). New runs keep <= 2
numbered checkpoints + state.pt (vec/damped.py --keep).

## What the literature says (read 2026-12-24)
- Rudolph et al., ICLR 2026 (arXiv 2502.08938): 7000+ runs, 5 games; NFSP, PSRO, ESCHER, R-NaD do not
  beat generic policy gradients (PPO, PPG, MMD). => PPO is the right family; what matters is
  regularisation (entropy 0.05-0.2 best there, library default 0.01).
- Ataraxos (arXiv 2511.07312, Methods + S3 read from the PDF): clipped PG + KL to data policy 0.1 + annealed
  KL to a uniform magnet; train only on the top 25% |advantage|, 1 epoch; lambda 0.5 (adv) / 0.8 (value);
  EMA weights; pure self-play; learned setups; belief-sampled rollouts at play time (2095 -> 2218 Elo at
  1000 x 40 plies; without the KL term to the network the search drops to 1733).
- Straka et al. (arXiv 2606.23348, Generals.io): filter = +150-250 Elo at equal wall clock, EMA +32-65.

## Profile (10x128, laptop throttles at 86-87 C, 900-1200 MHz)
forward 37 us/position, train step 100 us/sample, engine ~8 us/ply at 4096 games. Old PPO trained twice on
every sample (47 updates of 4096 per 131k plies): ~80% of its time; B4 ran at 1.7k decisions/s.

## Code written
- vec/damped.py (trainer), test/test_vec_damped.py: smoke run 26 s per 262k decisions = ~10k decisions/s.
- vec/setup_pool.py: setups sampled by MCMC from exp(V(setup)/tau), the closed-form optimum of
  "win value + tau * entropy"; no setup network. Optional co-training in vec/damped.py (--setup-pool).
- vec/search.py, test/test_search.py: belief-sampled rollouts + one MMD step (S3.7), top moves only.
- vec/serve.py + web/play.html: local GPU search server for the player page (sends the bot's view only);
  test_web_engine checks JS view -> env -> same 59 planes and legal moves.

## Experiments
E1 (running, queue q1): damped vs old PPO, 1.0 h each from ppo_5_10x128, seed 21, primary = sampled raw H2H
    2 x 1000 games, fresh OS seeds. Outputs runs/cmp_damped, runs/cmp_ppo.
E2 (queued, q2): setup pool from ppo_5_10x128 (tau 0.03); search depth 4 / 10 / 20 at 200 rollouts with ppo_5.

### E1 result (04:18)
| comparison (2 x 1000 games, fresh seeds) | sampled raw | greedy raw |
|---|---|---|
| damped vs PPO (primary = sampled) | 52.70% +-2.17 (53.55 / 51.85) | 49.45% +-2.12 |
| damped vs start | 54.52% +-2.16 | - |
| PPO vs start | 54.75% +-2.17 | - |

Decisions in 1 h: damped 41.2M, PPO 82 x 131072 = 10.7M (3.8x; the "about 6x" in the profile compared with
the slower B4 log). Reading: primary says damped is ahead, but greedy and the common opponent say tie. NOT a
convincing win. Likely cause: under-stepped (klold .0027 -> .0006, clip fraction <= .03; lr power 2 decays too fast).
Both 1 h continuations beat the shipped net by ~54.6%, so the shipped net was not converged.
E3 (queue q3, after q2): lr 3e-4 -> 3e-5 and 1e-4 -> 3e-5 (power 1), rest as E1; primary = sampled raw vs cmp_damped.
Setup pool built from ppo_5_10x128: mean V +0.161 (default bank) -> +0.356 in 600 steps (52 s), settled by step 200.
That is the net's own estimate; the 2000-game check follows in runs/search/pool.txt.

### E2a result: learned setups (runs/search/pool.txt)
Same network (ppo_5_10x128) on both sides, pool setups vs the default bank: 1135/858/7 = 56.9% over 2000 games.
Free strength at play time, no training. Caveats: opponents used default-bank setups and the same net's play, so
this is a best response to that, not a balanced setup strategy. Only 0.9% of the pool seals the Flag with bombs
(default bank 68%), 94% keep it on the back row: a human who learns this could rush open flags. Co-training
(--setup-pool) is what should correct it, because the opponents then meet these setups too.

### E2b result: search depth (runs/search/tests.txt), ppo_5 6x64, 200 rollouts, 300 games vs itself without search
depth 4: 66.8% +-2.7 | depth 10: 80.8% +-2.3 | depth 20: 82.7% +-2.2 (10 vs 20 = noise). 667 / 1405 / 2455 s.
Leak check (CPU, trained net, 48 positions, all hidden ranks shuffled consistently): identical q and moves.
Caveat: opponent = the net used to model replies. Still to test: 10x128 net, a different opponent, greedy opponent,
ppo_5 as cheap rollout net for 10x128.
Next: after q3 pick the lr, then the long run with co-trained setups (--setup-pool).

### E3 result: learning rate (runs/e3_verify.out), 1 h arms vs cmp_damped, 2 x 1000 games
| arm | sampled raw (primary) | greedy raw |
|---|---|---|
| lr 3e-4 -> 3e-5 | 50.30% +-2.16 | 52.48% +-2.09 |
| lr 1e-4 -> 3e-5 | 52.05% +-2.15 | 52.15% +-2.08 |
Step size was NOT the main reason for the E1 tie. Use 1e-4 -> 3e-5 from here (not worse, both modes point up).
Side effect of falling alpha: entropy .76 -> .46 and longer games (305 -> 370 plies).

E4 (queue q4): one change each on top of lr 1e-4 -> 3e-5: (a) lam-adv .85 / lam-val .95 (search needed 10 plies,
4 were not enough, and lam-adv .5 credits ~4 plies); (b) co-trained setup pool. Primary: sampled raw vs e3_lr1,
2 x 2000 games. Then q5: ppo_5+search vs ppo_5_10x128 raw; ppo_5_10x128+search (ppo_5 rollouts) vs itself.

### E4 result (runs/e4_verify.out, runs/search/agents.txt), 1 h arms vs e3_lr1
| arm | sampled raw (primary, old bank both sides, 4000 g) | greedy raw |
|---|---|---|
| lam-adv .85 / lam-val .95 | 52.51% +-1.51 | 53.09% +-1.46 |
| co-trained setup pool | 45.17% +-1.51 | 44.74% +-1.45 |
The primary says the pool arm LOST. It measures play from setups the player would not choose. Complete players
(chosen AFTER seeing that, 2000 g each): e4_pool+pool vs e3_lr1+default 65.5%; vs e3_lr1+static pool 68.6%;
vs e4_lam+default 61.9%; e3_lr1+static pool vs e3_lr1+default 61.9%. Pool: bombs around the flag 0.9% -> 31%.
From here the primary for a player with a pool = complete player vs opponent on the default bank, stated in advance.

LONG RUN damped_1 (long1.sh, starts after q5): 8 h from e4_pool net + pool, lam .85/.95, lr 1e-4 -> 2e-5,
alpha .01 -> .002, ema .99, tau .02 -> .01, seed 31, eval every 45 min vs shipped and e4_lam (1000 g, complete player).
Resume = rerun the same command (state.pt). Planned primary at the end: damped_1 + its setups vs ppo_5_10x128 +
default bank, sampled, 2 x 2000 games on fresh seeds; also both on the default bank, greedy, experts.

### q5, first half: ppo_5 (6x64) + search 200x10 vs ppo_5_10x128 without search: 145/54/1 = 72.8% +-3.1 (SE), 200 games
The opponent is NOT the net the search uses to model replies (80.8% when it was). Second half (10x128 + search with
ppo_5 rollouts) stopped unfinished, no result.

PAUSED 10:24 on 2026-12-24 at the user's request (they need the PC). Nothing is running. damped_1 had not started.
To continue: rerun the second search of q5, then the damped_1 command (see "LONG RUN" above).

### Resumed 21:22, code review of all changes
Fixed: trainer saves every 10 min and pauses cleanly on <out>/STOP (loses nothing); value loss gets an unbiased random
sample of the filtered-out decisions (--value-extra); page: New game while the bot thinks, saved games name the real
bot, menu hidden without a server, time limit; vec.serve hands its --setups to the page as setups.json, checks Host.
Calibration (768 self-play games, V minus discounted result): e4_pool +0.039 +-0.010 (own setups at ply 0 +0.080
+-0.052), e4_lam +0.026 +-0.012. damped_1 now also uses --value-extra 0.125 (strength effect not tested).
PAUSE damped_1: create ../runs/damped_1/STOP. RESUME: rerun the command in the first line of damped_1/log.txt.

### q5, second half: ppo_5_10x128 + search 200x10 (rollouts by ppo_5, leaves by itself) vs itself without search
146/51/3 = 73.8% +-3.1 (SE), 200 games, 1943 s (GPU shared part of the time), seed 1. ppo_5 + search scored 72.8% against
the same opponent, so with search the two networks are level within the noise.

damped_1 STARTED 21:55 on 2026-12-24, due about 05:55 on 2026-12-25 (evaluations count inside the 8 h).

### damped_1, first check (0.76 h, iteration 113, 1000 games each, complete player vs the default bank)
vs shipped 651/336/13 = 65.8% (+-2.9); vs e4_lam 562/411/27 = 57.6% (+-3.0). The network it STARTED from scored 61.9%
(+-2.1) against e4_lam, so there is no gain yet, perhaps a small dip. Likely reason (not tested): alpha, lr and tau were
set back to their high starting values, entropy rose .66 -> 1.05 and sampled play is looser. Healthy signs: 56% of the
pool seals the Flag (31% in e4_pool at iteration 100), draws 1.8% of games, pool V down to +0.05.
HALFWAY RULE (fixed now): at the 5th check (~02:00, alpha back near e4_pool's final value) damped_1 must be above 61.9% vs
e4_lam; if not, the long run is not adding strength and the settings get rethought instead of spending the full 8 h.
Final test queued: runs/damped_1/final_test.sh (primary and replacement rule stated at its top).
vec.verify now takes --setups-a / --setups-b (complete players) and `expert` / `styles.json#i` as B; vec.search too has --setups-*.

### damped_1 PAUSED 01:46 on 2026-12-25 at the user's request (they need the PC), at iteration 574, 3.84 h of 8 h
Clean pause: state.pt written, reloaded on the CPU and all weights finite. Nothing is running. 4.16 h of training are left.
RESUME: `bash ../runs/damped_1/run.sh` (same command as before, now kept in the run folder), then queue
`bash ../runs/damped_1/final_test.sh <new trainer pid>`; the old waiter ended with "the run did not finish; no final test".
Checks so far (1000 games each, complete player vs the default bank):
  0.76 h: 65.8% vs shipped, 57.6% vs e4_lam | 1.54 h: 75.8%, 67.5% | 2.31 h: 83.2%, 77.8% | 3.09 h: 85.8%, 79.7%
The halfway mark (above 61.9% vs e4_lam) was passed from the 2nd check on, so the run goes the full 8 h. The dip at the
first check was temporary. The last step was smaller (+2.6 and +1.9 points). 69% of the pool now seals the Flag. Entropy back to .59.
The 5th check comes about a minute after resuming (due at ~3.86 h).
