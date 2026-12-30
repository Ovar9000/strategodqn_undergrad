# Where the build stands, 2026-12-31

Reviewed by Claude and Gemini 4 Neon. Every claim below was measured or read in the source; the log of who claimed what and
which claims failed is in [LOG.md](LOG.md). "The paper" is Ataraxos (arXiv 2511.07312).

## 1. Short answers

- **Is the structure complete?** The pipeline is: rules engine, training, learned setups, belief, search, verification, a browser
  player, and now a second game. What is missing is evidence against people: no human has played it under test conditions.
- **How close to the paper?** Close in method, far in scale. The same family of algorithm runs, with roughly 700 times fewer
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
| Browser player | done | plays the network of last night with its learned setups; takes a certain Flag; averages over the mirror |
| Test against people | **missing** | - |
| Second game | engine and training done, no search and no page | parity with an independently written engine; section 6 |

## 3. Distance to the paper

| | Paper | Here |
|---|---|---|
| Hardware for training | 16 H100 for a week, 4 H100 for 4 days for the belief | one laptop RTX 3060, 8 hours for the last run |
| Decisions in training | 208 billion | 0.3 billion in the 8-hour run, plus its ancestors |
| Move network | 14.7 M parameters, transformer | 3.5 M, convolutional |
| Setups | a 12.6 M network of its own | Metropolis samples from the value of the first position |
| Belief | a 57.1 M network of its own, predicts the pieces one after the other, dropout against unfamiliar opponents | one layer, each piece on its own |
| Observation | about 454 planes of facts and the last 32 moves | 59 planes, the last two moves |
| Policy update | reverse KL to old policy and to uniform, advantage filter, clipping, annealing | the same ingredients; longer horizon (lambda 0.85 / 0.95 against 0.5 / 0.8), which won 52.5% here |
| Search | 1,000 rollouts of 40 plies | 200 rollouts of 10 plies in the tests so far |
| Symmetry | setups in random left-right orientation | none in training; since tonight averaged at play time |
| Value of a draw | not checked in this review | -0.5 for both sides, so the game is not zero-sum in training |
| Draw rule in training | 100 plies without a battle did better than 200 | 200 |
| Result | beat the strongest human player 15-1 with 4 draws | beats all its predecessors and the scripted players; never tested on strong people |

**Consequence.** No claim about human-level play can be made from what exists. The honest claim is that the paper's training
recipe, scaled down to one laptop, keeps improving for as long as it has been run.

## 4. What the network understands, and what it does not

From the tactics exam and its follow-ups:

- **Good:** values of the high pieces, refusing lost attacks (0.3% in its own games, but 2.1% in games of the scripted players), Spy against Marshal, Miner against Bomb.
- **Its belief only fits its own kind of player.** With the same setups, at ply 20: +0.195 nats over plain counting in its own games, -0.121 in
  games of the scripted players. The older networks, which trained against scripted players too, stay positive in both. The cause is the way the
  opponent moves, not the setups: at ply 0 there is no difference. The paper names the same risk for human opponents.
  The finished network is at -0.015 over all phases. It still beats the scripted players more often than its predecessor did, so this is a risk for the search and
  against people, not a loss that has been measured.
- **It does not always take a certain win.** The network at 3.84 h passed up 16 of 38 certain Flags in 1,024 games; the finished one took all 14, but
  misses 14% in endgames built from its own games and 39% in those built from the scripted players' games. The play-time filter now takes them.
- **It does not know that the board is symmetric.** The best move changed in 36% of mirrored positions. Averaging both answers is worth 2 to 4 points.

## 5. What to do next, in order

1. **Test against people.** The browser page saves games. Ten games by a few players say more about section 4 than any self-play number.
2. **A short exploiter against the final network with its setups** (`vec/exploit.py`, under an hour): are the learned setups exploitable? Before
   another 8 hours are spent on them.
3. **Next long run: about 10% of games against rivals** (`--rivals`, new): older networks and scripted players. Accept only
   if the belief gain on the scripted games is back above 0.1 nats and the head-to-head does not drop. Normalise the value loss first (it is
   now multiplied by 4, an effective weight of 2.0).
4. Settle the exaggerated beliefs (compare `belief_temp` values), then repeat the search tests with the repaired sampler and with the belief of a
   network that saw varied opponents.
5. Only then a larger network or longer observations: they multiply the training time.

Not worth doing: faster kernels (under 5% available, the forward pass is 87% of play time), ending decided games early (saves 0.7%).

## 6. Results of the night

| Test, criteria fixed beforehand | Result | |
|---|---|---|
| Finished network with its setups against the shipped one (4,000 games) | 91.8% +-0.8 | passed, now on the web page |
| the same, both with learned setups / both with default setups | 89.2% / 73.3% | |
| against itself at 3.84 h | 66.7% +-2.0 | the second half of the run still paid |
| against the two scripted players (shipped network) | 98.0% (96.3%) and 96.4% (87.4%) | passed |
| Error of the predicted result | +0.003 +-0.009 | passed (limit 0.03) |
| Mirror average: sampled / greedy / against equal entropy | 52.0% / 53.9% / 54.0% | passed, sampled narrowly |
| Game of the Generals from random weights in 30 min: random / scripted player | 99.95% / 95.4% | passed (limits 95 and 70) |
| D2: the network taught its own mirror average in 15 min: greedy / sampled / disagreement | 51.7% / 51.2% / 0.325 to 0.200 | **failed** (needed 52% greedy and half the disagreement), not adopted |

Not measured: play against people, how exploitable the final player is, and the search with the repaired sampler.
