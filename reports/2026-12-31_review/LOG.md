# Overnight review with Gemini 4 Neon, 2026-12-31

Working rule: both reviewers state a position, claims are reproduced before they are accepted, and the
kill criterion is written down before an experiment starts. If no agreement: Sonnet 5.6 breaks the tie.
Branch: `next/damped-search-generality`. Times are local.

## State (update this first)
- 03:03 `damped_1` at 4.9 h of 8 h (detached: `runs/damped_1/night.py`), due about 06:10. Its final tests follow by themselves in
  `runs/damped_1/final_test.out`. Pause: create `runs/damped_1/STOP`.
- Then `after.py` (also detached, waiting) runs D1 (`d1_mirror.txt`), 30 min of Game of the Generals (`runs/gotg_1.out`) and its test
  (`gotg_test.txt`, ends with QUEUE DONE). Stop the queue: create `runs/damped_1/STOP_AFTER`.
- By hand afterwards: replace the web model if P1 passes, D2 if D1 passes, normalise the value loss, Appendix C, REVIEW section 6.
- Checks during training (1000 sampled games each, own setups): vs the shipped network 85.8% (3.1 h), 86.9% (3.85 h), 88.6% (4.63 h);
  vs e4_lam 79.7%, 84.3%, 84.0%.
- Order agreed for 06:05-08:00: final tests, D1 (mirror test), Game of the Generals on the GPU, then D2 if time remains.

## Round 1: claims and what the checks said
| Claim | By | Check | Verdict |
|---|---|---|---|
| Search samples hidden arrangements with an order bias | Neon | exact case: P = 0.549, code gave 0.094 | confirmed, fixed (0.55) |
| Sampling from the product of per-square beliefs overstates confident squares | Neon | 0.80 becomes 0.94 on a two-square case | confirmed, open; strength effect unknown |
| Search discounts a result once too often; odd depths are wrong | Neon | compared with `side_gae` | confirmed, fixed |
| Resume forgets the evaluation clock, repeats the random stream, restarts all games at ply 0 | Neon | read the code | confirmed, fixed (`--burn-in`) |
| Stored policy is wrong beyond 64 legal moves | Neon | 0 such positions in 1,536 self-play games | real, no effect so far |
| Value loss is 4 times too large | Neon | scale is deliberate and documented | disputed: a setting to test |
| damped_1's lead is mostly its setups | Neon | both sides with their own learned setups: 82.8% sampled, 81.1% greedy (2 x 1000 games each) | refuted |
| Stopping decided games early saves time | Claude | \|V\| > 0.95 for 8 plies saves 0.7% of plies | refuted |
| Faster GPU kernels are available | Claude | fp16, NCHW, frozen graph: under 5% or slower; forward pass is 87% of play time | refuted |
| The network ignores the board's mirror symmetry | Claude | policy vs mirrored policy: total variation 0.33, same top move 64%. Averaging both, 2000 games each: sampled 52.5%, 53.3%; greedy 55.5%, 55.0% (`mirror_net459.txt`) | confirmed; fresh seeds to follow |


## Rounds 2 and 3: decisions and their kill criteria
| Id | Decision | Accepted only if |
|---|---|---|
| P1 | Finish `damped_1` unchanged, then test | web model replaced only with >= 53% on both fresh seeds and no loss against the experts |
| D1 | Mirror averaging at play time (`d1_mirror.py`) | greedy >= 52% on both seeds (pooled z >= 2.5), sampled >= 51.5% pooled and no seed under 50.5%, and mirror vs the entropy-matched plain network >= 51.0% pooled (z >= 1.5, no seed under 50%) |
| D2 | 15 min distillation of the final network into its own mirror average; judge `net_final.pt` | vs parent on 2 x 2000 fresh games: greedy >= 52% pooled, sampled >= 49.5%, disagreement at ply 100 at least halved, exam belief log-loss not worse by more than 0.02 |
| D3 | Game of the Generals as a second game on the same trainer | done; parity with an engine Neon wrote independently |
| D4 | GPU run for it, from random weights | beats random > 95% and the scripted player > 70% |

Game of the Generals CPU smoke (12 min, 32x2): vs random 86.8 / 83.0 / 77.5%, vs rules 14.8 / 22.5 / 23.0%. The 80% gate was missed at the last check.

## Round 4: the tactics exam (`exam*.txt`)
| Claim | By | Check | Verdict |
|---|---|---|---|
| Contact positions mark non-Scouts as having made a long move | Neon | 15% of them | confirmed, fixed, tested |
| `flee_the_stronger` has rows without an answer | Neon | 10% | confirmed, fixed |
| Missing a certain Flag is an artefact of unrealistic boards | Neon | realistic endgames of at most 6 enemy pieces: still 70 to 90% for damped_1 | refuted |
| Belief is over-specialised to self-play | both | gain over counting on experts' positions 0.190 -> 0.078 -> 0.002 nats along the line of networks; 0.185 on its own games | confirmed |
| A certain Flag should be forced by the play-time filter | Claude | 16 of 38 chances missed in 1024 self-play games; 1 of those 5 games won | done, Python and browser |

For the next long run (agreed): 5 to 10% of games against older or scripted players and varied setups, against the over-specialisation.

## After round 4
- Belief by phase (`belief_by_phase.txt`): same setups for all games, equal gain at ply 0, at ply 20 +0.195 in its own games and -0.121 in the
  experts' games. So it misreads moves; Neon's setup explanation is refuted.
- Trainer: `--rivals` / `--p-rivals` (fixed outside opponents) for the next long run; evicted snapshots no longer swap opponents mid-game.
  Without rivals and snapshots the trained weights are bit-identical to before.
- Game of the Generals GPU trials: 4 min with few updates per game failed (53% vs random); 6 min with 32 updates per iteration
  reached 99.2% vs random and 27.4% vs rules. The second setting is used for the 30-minute run.

## Round 5: Neon's check of the review, the rivals code and Appendix C
Confirmed and corrected: e4_lam is a sibling, not a parent, of damped_1 (the true line, `exam_line.txt`, shows the same loss: 0.190, 0.088, 0.002); the exam's
smallest question has 59 positions; the open bias of the product of marginals was missing from Appendix C; "runs unchanged" was overstated; results
against snapshots and rivals are now counted separately. Not changed: a resumed run does not check that its options are the same as before (true of
every option).
