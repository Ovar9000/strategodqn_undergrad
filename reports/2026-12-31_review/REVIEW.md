# Where the build stands, 2026-12-31

Reviewed by Claude and Gemini 4 Neon. Every claim below was measured or read in the source; the log of who claimed what and
which claims failed is in [LOG.md](LOG.md). "The paper" is Ataraxos (arXiv 2511.07312).

## 1. Short answers

- **Is the structure complete?** The pipeline is: rules engine, training, learned setups, belief, search, verification, a browser
  player, and now a second game. What is missing is evidence against people: no human has played it under test conditions.
- **How close to the paper?** Close in method, far in scale. The same family of algorithm runs, with about 1,000 times fewer
  decisions, and the two parts that made the paper's play-time search strong (a separate belief network, long observations) are small here.
- **Does it generalise?** The training algorithm does: Game of the Generals trains with the same trainer, setup pool and match code, through
  a small description of the game (`vec/games.py`). The input features had to be written anew, and the search, the search server and
  the browser page still know only Stratego.

## 2. Completeness

| Part | State | Evidence |
|---|---|---|
| Rules engine (batched, GPU) | done | parity tests with the thesis engine and the browser engine |
| Self-play trainer | done | `vec/damped.py`; resume repaired tonight |
| Learned setups | done, by sampling from the value | 56.9% for the pool against the old bank, same network |
| Hidden-piece belief | small: one layer on the shared trunk | good on its own games, fails on others (section 4) |
| Play-time search | works, no strength numbers since the repair | the order bias of the sampler was fixed tonight, the old gains were measured with it; confident beliefs are still exaggerated (0.80 becomes 0.94 in a two-square case) |
| Verification | done | `vec/verify.py`: fresh seeds, one primary comparison fixed beforehand |
| Qualitative tests | new tonight | `vec/exam.py`, positions checked against the rules |
| Browser player | done | plays the shipped network; the safety filter now takes a certain Flag |
| Test against people | **missing** | - |
| Second game | engine and trainer done; strength: see section 6 | parity with an independently written engine |

## 3. Distance to the paper

| | Paper | Here |
|---|---|---|
| Hardware for training | 16 H100 for a week, 4 H100 for 4 days for the belief | one laptop RTX 3060, 8 hours for the current run |
| Decisions in training | 208 billion | about 0.17 billion after 4.7 h of the current run, plus its ancestors |
| Move network | 14.7 M parameters, transformer | 3.5 M, convolutional |
| Setups | a 12.6 M network of its own | Metropolis samples from the value of the first position |
| Belief | a 57.1 M network of its own, predicts the pieces one after the other, dropout against unfamiliar opponents | one layer, each piece on its own |
| Observation | about 454 planes of facts and the last 32 moves | 59 planes, the last two moves |
| Policy update | reverse KL to old policy and to uniform, advantage filter, clipping, annealing | the same ingredients; longer horizon (lambda 0.85 / 0.95 against 0.5 / 0.8), which won 52.5% here |
| Search | 1,000 rollouts of 40 plies | 200 rollouts of 10 plies in the tests so far |
| Symmetry | setups in random left-right orientation | none; mirrored positions get different answers (section 4) |
| Value of a draw | not checked in this review | -0.5 for both sides, so the game is not zero-sum in training |
| Draw rule in training | 100 plies without a battle did better than 200 | 200 |
| Result | beat the strongest human player 15-1 with 4 draws | beats all its predecessors and the scripted players; never tested on strong people |

**Consequence.** No claim about human-level play can be made from what exists. The honest claim is that the paper's training
recipe, scaled down to one laptop, keeps improving for as long as it has been run.

## 4. What the network understands, and what it does not

From the tactics exam and its follow-ups:

- **Good:** values of the high pieces, refusing lost attacks (0.4% in its own games, but 1.9% in games of the scripted players), Spy against Marshal, Miner against Bomb.
- **Its belief only fits its own kind of player.** With the same setups, at ply 20: +0.195 nats over plain counting in its own games, -0.121 in
  games of the scripted players. The older networks, which trained against scripted players too, stay positive in both. The cause is the way the
  opponent moves, not the setups: at ply 0 there is no difference. The paper names the same risk for human opponents.
- **It does not always take a certain win.** 16 of 38 certain Flags in reach were passed up in 1,024 games. The play-time filter now takes them.
- **It does not know that the board is symmetric.** The best move changed in 36% of mirrored positions.

## 5. What to do next, in order

1. **Test against people.** The browser page saves games. Ten games by a few players say more about section 4 than any self-play number.
2. **Next long run: about 10% of games against rivals** (`--rivals`, new): older networks and scripted players. Accept only
   if the belief gain on the scripted games is back above 0.1 nats and the head-to-head does not drop. Normalise the value loss first (it is
   now multiplied by 4, an effective weight of 2.0).
3. Train a short exploiter against the final network with its setups (`vec/exploit.py`): how exploitable the learned setups are is unmeasured.
4. Settle the exaggerated beliefs (compare `belief_temp` values), then repeat the search tests with the repaired sampler and with the belief of a
   network that saw varied opponents.
5. Only then a larger network or longer observations: they multiply the training time.

Not worth doing: faster kernels (under 5% available, the forward pass is 87% of play time), ending decided games early (saves 0.7%).

## 6. Results of the night

_To be filled when the run and its tests finish (about 06:05 and 08:00)._
