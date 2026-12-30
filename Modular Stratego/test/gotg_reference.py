"""
Independent, pure-Python reference implementation of Game of the Generals (Salpakan).

Written directly from the rules for parity testing against a fast batched engine.

Board and frame conventions
---------------------------
- 8 rows x 9 columns (72 squares), row-major ``sq = row * 9 + col``.
- Absolute coordinates are Player +1's view:
    * Player +1 starts in rows 5..7 (squares 45..71) and moves "up" toward row 0.
    * Player -1 starts in rows 0..2 (squares 0..26) and moves "down" toward row 7.
- Player -1's canonical frame is the 180-degree rotation ``own_sq = 71 - abs_sq``.
- Setup inputs ``setup_plus`` and ``setup_minus`` are length-27 sequences of ranks
  (``0`` = empty) for squares 45..71 of each player's own canonical frame.
- Actions are ``own_sq * 4 + d`` in the mover's frame, with ``d`` in
  ``0=up (-1,0), 1=down (+1,0), 2=left (0,-1), 3=right (0,+1)``.

Ranks (21 pieces per side, 6 empty setup squares)
-------------------------------------------------
0: empty
1: Flag (x1)          2: Private (x6)      3: Sergeant (x1)     4: 2nd Lt (x1)
5: 1st Lt (x1)        6: Captain (x1)      7: Major (x1)        8: Lt Col (x1)
9: Colonel (x1)      10: 1-Star Gen (x1)  11: 2-Star Gen (x1)  12: 3-Star Gen (x1)
13: 4-Star Gen (x1)  14: 5-Star Gen (x1)  15: Spy (x2)

Rules decided explicitly by this reference
------------------------------------------
1. No two-square / oscillation repetition restriction (draws occur only via
   ``no_battle_plies`` or ``max_plies``).
2. ``self.end`` is ``None`` while the game is still running; once ``self.done``
   is ``True``, it is one of ``'flag'``, ``'back_row'``, ``'no_moves'``,
   ``'no_battle'``, or ``'limit'``.
3. Immediate back-row Flag win: if the mover's Flag moves onto the opponent's
   back row (row 0 for +1, row 7 for -1) and NO enemy piece occupies any
   orthogonally adjacent square, the mover wins immediately (``'back_row'``).
   Otherwise the opponent gets one reply; if the Flag is still on that row
   after the opponent's reply (not captured), the Flag's owner wins
   (``'back_row'``).
4. End-condition precedence on ``step(action)``:
   (a) ``'flag'``: a Flag is eliminated in the challenge on this ply.
   (b) ``'back_row'`` (mover): mover's Flag just reached the opponent's back
       row with no orthogonally adjacent enemy piece (wins immediately before
       the opponent's next turn starts).
   (c) ``'back_row'`` (opponent): opponent's Flag was already on its target
       back row and survived mover's reply (wins as opponent's turn begins).
   (d) Switch ``self.side = -mover``; ``'no_moves'`` if the new side to move
       has no legal moves (previous mover wins).
   (e) ``'no_battle'`` if ``no_battle_plies > 0`` and
       ``self.nb >= self.no_battle_plies`` (draw, ``winner = 0``).
   (f) ``'limit'`` if ``max_plies > 0`` and ``self.ply >= self.max_plies``
       (draw, ``winner = 0``).
5. ``self.nb`` resets to 0 on any challenge and increments by 1 on any quiet
   move; ``self.ply`` increments by 1 on every ``step``; ``self.side`` always
   flips to ``-mover`` on every ``step`` (including terminal plies).
6. ``candidates(viewer)`` tracks ONLY what ``viewer`` learns about each living
   enemy piece from the challenges that piece itself participated in (including
   the public fact that a non-terminal challenge rules out ``FLAG``, while a
   ``'flag'`` ending identifies the eliminated Flag as ``{FLAG}``). It does not
   perform cross-piece count deductions and does not eliminate ``FLAG`` on
   non-winning back-row arrivals.
7. ``exact_marginals(viewer)`` computes the exact rank probabilities
   ``{abs_sq: {rank: prob for rank in 1..15}}`` for each living enemy piece
   under a uniform distribution over all 21-piece arrangements (living and dead)
   consistent with every enemy piece's challenge-derived candidate set and the
   exact ``INITIAL_COUNTS`` multiset.
8. ``legal_actions()`` returns ``[]`` once ``self.done`` is ``True``; calling
   ``step()`` after game over or with an illegal action raises ``ValueError``.
"""

from collections import Counter
from dataclasses import dataclass, field
from math import factorial
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROWS = 8
COLS = 9
NUM_SQUARES = ROWS * COLS
NUM_RANKS = 15
NUM_PIECES = 21
SETUP_SLOTS = 27
DIRS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

EMPTY = 0
FLAG = 1
PRIVATE = 2
SERGEANT = 3
SECOND_LT = 4
FIRST_LT = 5
CAPTAIN = 6
MAJOR = 7
LT_COL = 8
COLONEL = 9
ONE_STAR = 10
TWO_STAR = 11
THREE_STAR = 12
FOUR_STAR = 13
FIVE_STAR = 14
SPY = 15

ALL_RANKS: Tuple[int, ...] = tuple(range(1, NUM_RANKS + 1))
INITIAL_COUNTS: Dict[int, int] = {
    FLAG: 1,
    PRIVATE: 6,
    SERGEANT: 1,
    SECOND_LT: 1,
    FIRST_LT: 1,
    CAPTAIN: 1,
    MAJOR: 1,
    LT_COL: 1,
    COLONEL: 1,
    ONE_STAR: 1,
    TWO_STAR: 1,
    THREE_STAR: 1,
    FOUR_STAR: 1,
    FIVE_STAR: 1,
    SPY: 2,
}


def resolve_battle(attacker_rank: int, defender_rank: int) -> int:
    """Return +1 if attacker wins, -1 if defender wins, 0 if both are eliminated."""
    if not (1 <= attacker_rank <= NUM_RANKS and 1 <= defender_rank <= NUM_RANKS):
        raise ValueError(f"invalid ranks: attacker={attacker_rank}, defender={defender_rank}")
    if attacker_rank == FLAG and defender_rank == FLAG:
        return 1
    if attacker_rank == FLAG:
        return -1
    if defender_rank == FLAG:
        return 1
    if attacker_rank == defender_rank:
        return 0
    if attacker_rank == SPY:
        return -1 if defender_rank == PRIVATE else 1
    if defender_rank == SPY:
        return 1 if attacker_rank == PRIVATE else -1
    return 1 if attacker_rank > defender_rank else -1


def _to_abs(own_sq: int, player: int) -> int:
    return own_sq if player == 1 else (NUM_SQUARES - 1 - own_sq)


def _to_own(abs_sq: int, player: int) -> int:
    return abs_sq if player == 1 else (NUM_SQUARES - 1 - abs_sq)


def _neighbors(abs_sq: int) -> List[int]:
    r, c = divmod(abs_sq, COLS)
    out = []
    for dr, dc in DIRS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < ROWS and 0 <= cc < COLS:
            out.append(rr * COLS + cc)
    return out


def _validate_setup(setup: Sequence[int], name: str) -> List[int]:
    vals = list(setup)
    if len(vals) != SETUP_SLOTS:
        raise ValueError(f"{name} must have length {SETUP_SLOTS}, got {len(vals)}")
    counts: Counter = Counter()
    for v in vals:
        if not isinstance(v, int) or not (0 <= v <= NUM_RANKS):
            raise ValueError(f"{name} contains invalid rank {v!r}")
        if v != EMPTY:
            counts[v] += 1
    if dict(counts) != INITIAL_COUNTS:
        raise ValueError(f"{name} piece counts do not match INITIAL_COUNTS: {dict(counts)}")
    return vals


@dataclass
class _Piece:
    owner: int
    rank: int
    sq: Optional[int]
    alive: bool = True
    # Ranks the opponent (-owner) considers possible for this piece from its own challenges.
    cand: Set[int] = field(default_factory=lambda: set(ALL_RANKS))


class Game:
    def __init__(
        self,
        setup_plus: Sequence[int],
        setup_minus: Sequence[int],
        starter: int,
        max_plies: int = 800,
        no_battle_plies: int = 100,
    ):
        if starter not in (1, -1):
            raise ValueError(f"starter must be +1 or -1, got {starter!r}")
        s_plus = _validate_setup(setup_plus, "setup_plus")
        s_minus = _validate_setup(setup_minus, "setup_minus")

        self.max_plies = max_plies
        self.no_battle_plies = no_battle_plies
        self.side: int = starter
        self.ply: int = 0
        self.nb: int = 0
        self.done: bool = False
        self.winner: int = 0
        self.end: Optional[str] = None

        self._grid: List[Optional[_Piece]] = [None] * NUM_SQUARES
        self._pieces: Dict[int, List[_Piece]] = {1: [], -1: []}

        for i, rank in enumerate(s_plus):
            if rank != EMPTY:
                sq = 45 + i
                p = _Piece(owner=1, rank=rank, sq=sq)
                self._grid[sq] = p
                self._pieces[1].append(p)

        for i, rank in enumerate(s_minus):
            if rank != EMPTY:
                sq = _to_abs(45 + i, -1)  # 71 - (45 + i) = 26 - i
                p = _Piece(owner=-1, rank=rank, sq=sq)
                self._grid[sq] = p
                self._pieces[-1].append(p)

    def board(self) -> List[Optional[Tuple[int, int]]]:
        """Length-72 list of (player, rank) or None in absolute square order."""
        return [None if p is None else (p.owner, p.rank) for p in self._grid]

    def _decode_action(self, action: int, player: int) -> Optional[Tuple[int, int]]:
        if not isinstance(action, int) or not (0 <= action < NUM_SQUARES * 4):
            return None
        own_src, d = divmod(action, 4)
        r, c = divmod(own_src, COLS)
        dr, dc = DIRS[d]
        rr, cc = r + dr, c + dc
        if not (0 <= rr < ROWS and 0 <= cc < COLS):
            return None
        own_dst = rr * COLS + cc
        return _to_abs(own_src, player), _to_abs(own_dst, player)

    def legal_actions(self) -> List[int]:
        """Sorted legal actions ``own_sq * 4 + d`` for ``self.side``."""
        if self.done:
            return []
        acts: List[int] = []
        player = self.side
        for p in self._pieces[player]:
            if not p.alive or p.sq is None:
                continue
            own_src = _to_own(p.sq, player)
            r, c = divmod(own_src, COLS)
            for d, (dr, dc) in enumerate(DIRS):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < ROWS and 0 <= cc < COLS):
                    continue
                abs_dst = _to_abs(rr * COLS + cc, player)
                target = self._grid[abs_dst]
                if target is None or target.owner != player:
                    acts.append(own_src * 4 + d)
        acts.sort()
        return acts

    def _flag_piece(self, player: int) -> _Piece:
        for p in self._pieces[player]:
            if p.rank == FLAG:
                return p
        raise RuntimeError(f"missing flag for player {player}")

    def _target_back_row(self, player: int) -> int:
        return 0 if player == 1 else ROWS - 1

    def _has_adjacent_enemy(self, abs_sq: int, owner: int) -> bool:
        for nb_sq in _neighbors(abs_sq):
            other = self._grid[nb_sq]
            if other is not None and other.owner != owner:
                return True
        return False

    def step(self, action: int) -> None:
        if self.done:
            raise ValueError("game is already over")
        decoded = self._decode_action(action, self.side)
        if decoded is None:
            raise ValueError(f"illegal action {action}")
        src, dst = decoded
        mover = self.side
        other = -mover
        att = self._grid[src]
        if att is None or att.owner != mover:
            raise ValueError(f"illegal action {action}: no piece of side {mover} at {src}")
        dfn = self._grid[dst]
        if dfn is not None and dfn.owner == mover:
            raise ValueError(f"illegal action {action}: destination {dst} occupied by own piece")

        self.ply += 1

        if dfn is None:
            # Quiet move
            self._grid[src] = None
            self._grid[dst] = att
            att.sq = dst
            self.nb += 1
        else:
            # Challenge
            self.nb = 0
            outcome = resolve_battle(att.rank, dfn.rank)

            # Update what each player learns about the opponent's piece from this challenge alone.
            # Mover knows att.rank; defender knows dfn.rank; both observe outcome and flag-end.
            flag_captured = (outcome == 1 and dfn.rank == FLAG) or (outcome == -1 and att.rank == FLAG)

            # What mover learns about dfn:
            dfn_poss = {r for r in ALL_RANKS if resolve_battle(att.rank, r) == outcome}
            if outcome == 1:
                if flag_captured:
                    dfn_poss &= {FLAG}
                else:
                    dfn_poss.discard(FLAG)
            dfn.cand &= dfn_poss

            # What defender learns about att:
            att_poss = {r for r in ALL_RANKS if resolve_battle(r, dfn.rank) == outcome}
            if outcome == -1:
                if flag_captured:
                    att_poss &= {FLAG}
                else:
                    att_poss.discard(FLAG)
            att.cand &= att_poss

            # Apply board result
            self._grid[src] = None
            if outcome == 1:
                dfn.alive = False
                dfn.sq = None
                self._grid[dst] = att
                att.sq = dst
                if dfn.rank == FLAG:
                    self.done = True
                    self.winner = mover
                    self.end = "flag"
                    self.side = other
                    return
            elif outcome == -1:
                att.alive = False
                att.sq = None
                if att.rank == FLAG:
                    self.done = True
                    self.winner = other
                    self.end = "flag"
                    self.side = other
                    return
            else:
                att.alive = False
                att.sq = None
                dfn.alive = False
                dfn.sq = None
                self._grid[dst] = None

        # Immediate back-row win for mover's Flag (if it just landed unchallenged on target back row)
        if att.alive and att.rank == FLAG and att.sq is not None:
            if att.sq // COLS == self._target_back_row(mover) and not self._has_adjacent_enemy(att.sq, mover):
                self.done = True
                self.winner = mover
                self.end = "back_row"
                self.side = other
                return

        # Surviving back-row win for opponent's Flag (it reached its target back row earlier and survived mover's reply)
        opp_flag = self._flag_piece(other)
        if opp_flag.alive and opp_flag.sq is not None and opp_flag.sq // COLS == self._target_back_row(other):
            self.done = True
            self.winner = other
            self.end = "back_row"
            self.side = other
            return

        # Advance turn and check remaining end conditions
        self.side = other
        if not self.legal_actions():
            self.done = True
            self.winner = mover
            self.end = "no_moves"
            return

        if self.no_battle_plies > 0 and self.nb >= self.no_battle_plies:
            self.done = True
            self.winner = 0
            self.end = "no_battle"
            return

        if self.max_plies > 0 and self.ply >= self.max_plies:
            self.done = True
            self.winner = 0
            self.end = "limit"
            return

    def candidates(self, viewer: int) -> Dict[int, Set[int]]:
        """Per-living-enemy-piece candidate rank sets from that piece's own challenges only."""
        if viewer not in (1, -1):
            raise ValueError(f"viewer must be +1 or -1, got {viewer!r}")
        enemy = -viewer
        return {p.sq: set(p.cand) for p in self._pieces[enemy] if p.alive and p.sq is not None}

    def exact_marginals(self, viewer: int) -> Dict[int, Dict[int, float]]:
        """Exact rank probabilities for each living enemy piece under a uniform prior over all
        21-piece arrangements (living and dead) consistent with every enemy piece's challenge
        candidate set and INITIAL_COUNTS.

        Intended for small cases (few constrained/battled enemy pieces): exact multinomial
        counting collapses all unconstrained pieces (cand == ALL_RANKS) analytically while
        backtracking over constrained pieces.
        """
        if viewer not in (1, -1):
            raise ValueError(f"viewer must be +1 or -1, got {viewer!r}")
        enemy = -viewer
        pieces = self._pieces[enemy]
        return _exact_marginals_from_cands(
            [p.cand for p in pieces],
            INITIAL_COUNTS,
            {i: p.sq for i, p in enumerate(pieces) if p.alive and p.sq is not None},
        )


def _exact_marginals_from_cands(
    cands: Sequence[Set[int]],
    initial_counts: Dict[int, int],
    living_sq_by_idx: Dict[int, int],
) -> Dict[int, Dict[int, float]]:
    """Exact uniform-arrangement marginals given per-piece candidate sets and total counts."""
    full_set = set(initial_counts.keys())
    rem = dict(initial_counts)
    constrained: List[Tuple[int, Tuple[int, ...]]] = []
    unconstrained: List[int] = []
    fixed: Dict[int, int] = {}

    for idx, c in enumerate(cands):
        if not c:
            raise ValueError(f"piece {idx} has empty candidate set")
        if len(c) == 1:
            r = next(iter(c))
            fixed[idx] = r
            rem[r] -= 1
            if rem[r] < 0:
                raise ValueError("inconsistent fixed piece counts")
        elif c == full_set:
            unconstrained.append(idx)
        else:
            constrained.append((idx, tuple(sorted(c))))

    # Order constrained pieces by fewest candidates first for fast pruning.
    constrained.sort(key=lambda item: len(item[1]))
    u_count = len(unconstrained)
    fact_u = factorial(u_count)
    fact_cache = [factorial(k) for k in range(u_count + 1)]

    # Exact integer weight accumulators for each constrained piece and for a generic unconstrained piece.
    con_weights: Dict[int, Dict[int, int]] = {
        idx: {r: 0 for r in initial_counts} for idx, _ in constrained
    }
    uncon_weights: Dict[int, int] = {r: 0 for r in initial_counts}
    total_weight = 0
    chosen: List[Tuple[int, int]] = []

    def backtrack(pos: int) -> None:
        nonlocal total_weight
        if pos == len(constrained):
            denom = 1
            for cnt in rem.values():
                denom *= fact_cache[cnt]
            w = fact_u // denom
            total_weight += w
            for idx, r in chosen:
                con_weights[idx][r] += w
            if u_count > 0:
                for r, cnt in rem.items():
                    if cnt > 0:
                        uncon_weights[r] += (w * cnt) // u_count
            return

        idx, opts = constrained[pos]
        for r in opts:
            if rem[r] > 0:
                rem[r] -= 1
                chosen.append((idx, r))
                backtrack(pos + 1)
                chosen.pop()
                rem[r] += 1

    backtrack(0)
    if total_weight == 0:
        raise ValueError("no consistent arrangement exists")

    out: Dict[int, Dict[int, float]] = {}
    for idx, sq in living_sq_by_idx.items():
        if idx in fixed:
            r_fix = fixed[idx]
            out[sq] = {r: (1.0 if r == r_fix else 0.0) for r in initial_counts}
        elif idx in con_weights:
            out[sq] = {r: con_weights[idx][r] / total_weight for r in initial_counts}
        else:
            out[sq] = {r: uncon_weights[r] / total_weight for r in initial_counts}
    return out


def random_setup(rng: random.Random) -> List[int]:
    """Random valid 27-slot setup (21 pieces + 6 zeros)."""
    slots = [r for r, c in INITIAL_COUNTS.items() for _ in range(c)] + [EMPTY] * (SETUP_SLOTS - NUM_PIECES)
    rng.shuffle(slots)
    return slots


def _self_check() -> None:
    # 1. Exhaustive battle-table checks
    assert resolve_battle(FLAG, FLAG) == 1
    for r in range(2, NUM_RANKS + 1):
        assert resolve_battle(FLAG, r) == -1
        assert resolve_battle(r, FLAG) == 1
        assert resolve_battle(r, r) == 0
    assert resolve_battle(SPY, PRIVATE) == -1
    assert resolve_battle(PRIVATE, SPY) == 1
    for r in range(SERGEANT, FIVE_STAR + 1):
        assert resolve_battle(SPY, r) == 1
        assert resolve_battle(r, SPY) == -1
        assert resolve_battle(r, PRIVATE) == 1
        assert resolve_battle(PRIVATE, r) == -1
    for a in range(2, NUM_RANKS + 1):
        for d in range(2, NUM_RANKS + 1):
            assert resolve_battle(a, d) == -resolve_battle(d, a)

    # 2. Exact marginals vs naive brute-force permutation check on a tiny 5-piece multiset
    tiny_counts = {1: 1, 2: 2, 3: 1, 4: 1}
    tiny_cands = [{1, 2, 3, 4}, {2, 3}, {3, 4}, {1, 2, 3, 4}, {1}]
    living = {0: 10, 1: 11, 2: 12, 3: 13}
    got = _exact_marginals_from_cands(tiny_cands, tiny_counts, living)
    # Brute force all 5! / 2! = 60 distinct placements
    from itertools import permutations

    items = [r for r, c in tiny_counts.items() for _ in range(c)]
    valid = [p for p in set(permutations(items)) if all(p[i] in tiny_cands[i] for i in range(len(items)))]
    for idx, sq in living.items():
        for r in tiny_counts:
            exact = sum(1 for p in valid if p[idx] == r) / len(valid)
            assert abs(got[sq][r] - exact) < 1e-12

    # 3. Back-row Flag win checks (immediate unchallenged vs challenged-then-survived vs captured)
    pieces_no_flag = [r for r, c in INITIAL_COUNTS.items() if r != FLAG for _ in range(c)]
    s_plus = [EMPTY] * SETUP_SLOTS
    s_plus[0] = FLAG  # abs sq 45 = (5, 0)
    for k, r in enumerate(pieces_no_flag):
        s_plus[7 + k] = r  # abs sq 52..71

    # For -1: own slot i maps to abs sq 26 - i.
    # Leave col 0 (abs 0, 9, 18 -> own slots 26, 17, 8) and abs 1 (own slot 25) empty, plus slots 24, 23.
    empty_slots_minus = {8, 17, 23, 24, 25, 26}
    fill_slots_minus = [i for i in range(SETUP_SLOTS) if i not in empty_slots_minus]
    assert len(fill_slots_minus) == NUM_PIECES
    s_minus = [EMPTY] * SETUP_SLOTS
    s_minus[fill_slots_minus[-1]] = FLAG  # own slot 22 -> abs 4 = (0, 4), safely tucked away
    for slot, r in zip(fill_slots_minus[:-1], pieces_no_flag):
        s_minus[slot] = r

    # Helper: shuttle a non-Flag piece in col 8 between row 2 (abs 26) and row 3 (abs 35) for -1,
    # or row 5 (abs 53) and row 4 (abs 44) for +1.
    m_toggle = [_to_own(26, -1) * 4 + 0, _to_own(35, -1) * 4 + 1]  # 26->35, 35->26

    # Case 3a: immediate unchallenged win for +1 on (0, 0) (neighbors abs 1 and abs 9 empty)
    g = Game(s_plus, s_minus, starter=1)
    assert g.board()[0] is None and g.board()[1] is None and g.board()[9] is None and g.board()[18] is None
    p1_path = [45, 36, 27, 18, 9]
    for step_i, sq in enumerate(p1_path):
        g.step(sq * 4 + 0)  # up
        if step_i < len(p1_path) - 1:
            assert not g.done
            g.step(m_toggle[step_i % 2])
            assert not g.done
    assert g.done and g.winner == 1 and g.end == "back_row"

    # Case 3b: challenged on (0, 0) by -1 piece at (0, 1)=abs 1 (own slot 25), then -1 fails to capture -> +1 wins
    s_minus_ch = list(s_minus)
    s_minus_ch[25], s_minus_ch[fill_slots_minus[-2]] = s_minus_ch[fill_slots_minus[-2]], EMPTY
    g2 = Game(s_plus, s_minus_ch, starter=1)
    for step_i, sq in enumerate(p1_path):
        g2.step(sq * 4 + 0)
        if step_i < len(p1_path) - 1:
            g2.step(m_toggle[step_i % 2])
    assert not g2.done  # enemy at (0, 1) is adjacent, so -1 gets one reply
    g2.step(m_toggle[0])
    assert g2.done and g2.winner == 1 and g2.end == "back_row"

    # Case 3c: same position, but -1 captures +1's Flag from (0, 1) -> (0, 0) -> -1 wins by 'flag'
    g3 = Game(s_plus, s_minus_ch, starter=1)
    for step_i, sq in enumerate(p1_path):
        g3.step(sq * 4 + 0)
        if step_i < len(p1_path) - 1:
            g3.step(m_toggle[step_i % 2])
    assert not g3.done
    cap_act = _to_own(1, -1) * 4 + 3  # in -1's frame, abs 1 = (7,7) -> abs 0 = (7,8) is right (d=3)
    assert cap_act in g3.legal_actions()
    g3.step(cap_act)
    assert g3.done and g3.winner == -1 and g3.end == "flag"

    # Case 3d: immediate unchallenged back-row win for Player -1 (symmetric check on row 7)
    p_toggle = [45 * 4 + 0, 36 * 4 + 1]  # for +1 using s_minus: abs 45 -> 36 -> 45
    g4 = Game(s_minus, s_plus, starter=-1)
    for step_i, own_sq in enumerate(p1_path):
        g4.step(own_sq * 4 + 0)  # up in -1's frame = down toward abs row 7
        if step_i < len(p1_path) - 1:
            assert not g4.done
            g4.step(p_toggle[step_i % 2])
            assert not g4.done
    assert g4.done and g4.winner == -1 and g4.end == "back_row"

    # 3e. Battle deduction checks: 5-Star loses to Spy -> viewer deduces {SPY}
    s_p = [EMPTY] * SETUP_SLOTS
    s_m = [EMPTY] * SETUP_SLOTS
    rem_p = [r for r, c in INITIAL_COUNTS.items() for _ in range(c)]
    rem_m = list(rem_p)
    rem_p.remove(FIVE_STAR)
    rem_m.remove(SPY)
    s_p[0] = FIVE_STAR  # abs 45 = (5, 0)
    for k, r in enumerate(rem_p):
        s_p[7 + k] = r
    s_m[8] = SPY  # own 53 -> abs 18 = (2, 0)
    idx_m = [i for i in range(SETUP_SLOTS) if i != 8]
    for slot, r in zip(idx_m, rem_m):
        s_m[slot] = r
    gb = Game(s_p, s_m, starter=1)
    gb.step(45 * 4 + 0)  # +1 5-Star 45 -> 36
    gb.step(_to_own(18, -1) * 4 + 0)  # -1 Spy 18 -> 27
    gb.step(36 * 4 + 0)  # +1 5-Star attacks -1 Spy at 27 -> 5-Star dies, Spy survives
    assert not gb.done
    assert gb.candidates(1)[27] == {SPY}  # +1 knows only Spy beats 5-Star
    dead_p = [p for p in gb._pieces[1] if not p.alive]
    assert len(dead_p) == 1 and dead_p[0].cand == set(range(SERGEANT, FIVE_STAR + 1))

    # 4. Random full games verifying invariants, candidates, and exact_marginals
    rng = random.Random(2026)
    end_counts: Counter = Counter()
    for gi in range(30):
        starter = 1 if gi % 2 == 0 else -1
        game = Game(random_setup(rng), random_setup(rng), starter=starter, max_plies=400, no_battle_plies=80)
        checked_marginals = False
        while not game.done:
            acts = game.legal_actions()
            assert acts == sorted(acts) and len(acts) > 0
            # Check candidates always contain true ranks for both viewers
            b = game.board()
            for v in (1, -1):
                cands = game.candidates(v)
                living_enemy = {sq: cell[1] for sq, cell in enumerate(b) if cell is not None and cell[0] == -v}
                assert set(cands.keys()) == set(living_enemy.keys())
                for sq, true_r in living_enemy.items():
                    assert true_r in cands[sq]
            # Check exact_marginals once early in the game when few pieces have battled
            if not checked_marginals and 2 <= sum(1 for p in game._pieces[-1] if len(p.cand) < NUM_RANKS) <= 5:
                m = game.exact_marginals(1)
                for sq, dist in m.items():
                    assert abs(sum(dist.values()) - 1.0) < 1e-9
                    true_r = b[sq][1]
                    assert dist[true_r] > 0.0
                checked_marginals = True
            game.step(rng.choice(acts))
        assert game.end in ("flag", "back_row", "no_moves", "no_battle", "limit")
        assert game.legal_actions() == []
        end_counts[game.end] += 1
    print(f"gotg_reference self-check passed: 30 random games, endings={dict(end_counts)}")


if __name__ == "__main__":
    _self_check()
