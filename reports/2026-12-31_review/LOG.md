# Overnight review with Gemini 4 Neon, 2026-12-31

Working rule: both reviewers state a position, claims are reproduced before they are accepted, and the
kill criterion is written down before an experiment starts. If no agreement: Sonnet 5.6 breaks the tie.
Branch: `next/damped-search-generality`. Times are local.

## State (update this first)
- 01:52 `damped_1` resumed at 3.84 h of 8 h (detached: `runs/damped_1/night.py`), due about 06:05. Its final tests follow
  automatically into `runs/damped_1/final_test.out`. Pause: create `runs/damped_1/STOP`.
- Next: Game of the Generals engine (CPU work), test suite, then mirror averaging.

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
| The network ignores the board's mirror symmetry | Claude | policy vs mirrored policy: total variation 0.33, same top move 64%. Averaging both, 2000 games each: sampled 52.5%, 53.3%; greedy 55.5% (first seed) | confirmed; fresh seeds to follow |
