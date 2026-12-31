# Play test, 2026-12-31: two language models against the trained network

Three games on the text referee (`Modular Stratego/vec/referee.py`). The network (`damped_1`) played with the web page's
settings: learned setup, mirror averaging, safety filter. Its hidden pieces stayed in the server's memory.

| File | Against the network | Result | Plies |
|---|---|---|---|
| `opus1.json` | Claude Opus 5.6 alone | network won, Flag captured | 345 |
| `neon1.json` | Gemini 4 Neon alone | recorded as a network win by resignation, **see below** | 660 |
| `both1.json` | both, each proposing a move and then discussing it | network lost, Flag captured | 322 |

**The second result is not a real loss.** Neon had a Marshal and a Major against one movable Colonel, and the network's own value was
-0.59. Neon resigned because it was told, wrongly, that the game could not be won. Read it as unfinished, with Neon ahead.

These are three games with three different opponents, so they say nothing about a win rate. The referee also changed after game 2: a
queued plan now stops before it walks into contact. Game 3 was played with that help, and with what the first two games had taught.

## What the network did well
- It hid its high pieces: in game 1 both Colonels moved like weak pieces.
- When it walked up to a hidden piece in game 3, it was usually the stronger one.
- It chased known weaker pieces persistently, and won game 1 by one move in the race for the Flag.

## What it did badly
- **High pieces attacked hidden Bombs.** Seven pieces ranked 6 or higher died this way in three games, four of them in game 3:

  | Game | Ply | Piece | Probability of the move | Network's value |
  |---|---|---|---|---|
  | 1 | 114 | Colonel | 0.48 | +0.43 |
  | 2 | 141 | Captain | 0.94 | +0.40 |
  | 2 | 167 | Major | 0.88 | +0.48 |
  | 3 | 90 | Major | 0.76 | +0.56 |
  | 3 | 108 | Major | 1.00 | +0.42 |
  | 3 | 132 | Colonel | 1.00 | +0.16 |
  | 3 | 166 | Captain | 1.00 | -0.31 |

- It could be baited: in game 3 its Marshal walked into the Spy, and its General stopped beside a hidden Marshal.
- It left its Spy next to a known Major (game 3, ply 140).

## How the joint game was played
Both wrote a move and a reason without seeing the other's. If the first moves differed, they read the reasons and proposed again; if they
still differed, a casting vote alternated between them. Of 137 decisions, 103 were agreed at once, 12 after one discussion and 22 by casting vote.

Each file opens in `web/replay.html`. `both1.json` also holds every proposal and reason under `consultation`.
