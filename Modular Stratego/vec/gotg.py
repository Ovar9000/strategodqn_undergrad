"""
VecGotG: N games of the Game of the Generals (Salpakan) as tensors on one device, stepped together.

Same interface and frame convention as vec/engine.py: the board is stored in the frame of the side to
move ("own" at the bottom, "up" = towards the enemy) and turns by 180 degrees after every ply.

Rules (https://en.wikipedia.org/wiki/Game_of_the_Generals), 8 rows x 9 columns, 21 pieces a side:
  * a side places its pieces on its three nearest rows (27 squares, 6 stay empty);
  * a piece moves one square up, down, left or right, onto an empty square or an enemy piece;
  * challenge: the higher officer wins; equal ranks both go; the Spy beats every officer, the Private
    beats the Spy, every officer beats the Private; any piece takes the Flag, and of two Flags the
    attacking one wins. Taking the Flag wins the game;
  * a Flag that reaches the enemy's back row wins at once if no enemy piece stands next to it, otherwise
    if it is still there after the enemy's next move;
  * the arbiter only says which piece leaves the board. No rank is ever shown, not even a dead one's.
Added for training, as in Stratego: a draw after `no_battle_plies` plies without a challenge or after
`max_plies`; a side that cannot move loses (the article does not cover it).

What a side knows. `know[g, k]` is the set of ranks the enemy's piece k can still have for the side to
move: a challenge between my rank a and the enemy piece removes every rank that would have ended it
differently. `rank_marginals` combines these sets with the known number of pieces of each rank.
The observation holds nothing derived from what the ENEMY knows about my pieces: that would depend on the
hidden ranks of the pieces they met. It shows only how many challenges each piece has survived, which
both players saw.
"""
from typing import Optional

import torch

ROWS, COLS = 8, 9
NUM_SQUARES = ROWS * COLS
MOVES = 4                                   # up, down, left, right
NUM_ACTIONS = NUM_SQUARES * MOVES
NUM_RANKS = 15
FLAG, PRIVATE, SERGEANT, FIVE_STAR, SPY = 1, 2, 3, 14, 15
RANK_NAMES = ['', 'Flag', 'Private', 'Sergeant', '2nd Lieutenant', '1st Lieutenant', 'Captain', 'Major',
              'Lt. Colonel', 'Colonel', '1-star General', '2-star General', '3-star General', '4-star General',
              '5-star General', 'Spy']
INITIAL_COUNTS = [0, 1, 6] + [1] * 12 + [2]  # by rank value, index 0 unused
NUM_PIECES = 21
SETUP_SQUARES = 27                          # the last three rows of a side's own frame
END_FLAG, END_NO_MOVES, END_NO_BATTLE, END_TURN_LIMIT, END_BACK_ROW = 1, 2, 3, 4, 5

# observation planes
P_OWN, P_ENEMY, P_LEFT = 0, 15, 30          # own rank (one-hot); enemy rank marginals; enemy pieces left per rank
P_PRESENT, P_OWN_MOVED, P_ENEMY_MOVED, P_OWN_WINS, P_ENEMY_WINS = 45, 46, 47, 48, 49
P_LAST, P_CLOCK, P_WIN, P_LOSE, P_THREAT = 50, 54, 56, 60, 64
NUM_OBS_PLANES = 65


def battle(a: int, d: int) -> int:
    """Rank a attacks rank d: 1 the attacker stays, -1 the defender stays, 0 both go."""
    if d == FLAG:
        return 1
    if a == FLAG:
        return -1
    if a == d:
        return 0
    if a == SPY:
        return -1 if d == PRIVATE else 1
    if d == SPY:
        return 1 if a == PRIVATE else -1
    return 1 if a > d else -1


class Tables:
    def __init__(self, dev):
        n = torch.full((NUM_SQUARES + 1, MOVES), NUM_SQUARES, dtype=torch.long)
        for s in range(NUM_SQUARES):
            r, c = divmod(s, COLS)
            for d, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                if 0 <= r + dr < ROWS and 0 <= c + dc < COLS:
                    n[s, d] = (r + dr) * COLS + c + dc
        self.neigh = n.to(dev)                                          # (73, 4), 72 = off the board
        b = torch.zeros(NUM_RANKS + 1, NUM_RANKS + 1, dtype=torch.long)
        for a in range(1, NUM_RANKS + 1):
            for d in range(1, NUM_RANKS + 1):
                b[a, d] = battle(a, d)
        self.battle = b.to(dev)
        # after "rank a attacks an unknown piece, outcome o" (o + 1 = 0, 1, 2): the ranks it can have
        self.if_attacks = torch.stack([(b[:, 1:] == o) for o in (-1, 0, 1)], 1).to(dev)              # (16, 3, 15)
        # after "an unknown piece attacks rank d, outcome o": the ranks it can have
        self.if_attacked = torch.stack([(b[1:, :].t() == o) for o in (-1, 0, 1)], 1).to(dev)         # (16, 3, 15)
        # a challenge with a Flag ends the game, so whoever was in one that did not is no Flag
        self.if_attacks[:, :, FLAG - 1] = self.if_attacked[:, :, FLAG - 1] = False
        self.counts = torch.tensor(INITIAL_COUNTS[1:], dtype=torch.float32, device=dev)
        self.win_by_attacker = (b[:, 1:] == 1).float().to(dev)          # (16, 15), row 0 = no piece
        self.lose_by_attacker = (b[:, 1:] == -1).float().to(dev)
        self.win_by_defender = (b[1:, :].t() == 1).float().to(dev)
        self.win_by_attacker[0] = self.lose_by_attacker[0] = self.win_by_defender[0] = 0.0


_tables = {}


def tables(device) -> Tables:
    if str(device) not in _tables:
        _tables[str(device)] = Tables(torch.device(device))
    return _tables[str(device)]


def propagate(know: torch.Tensor, counts: torch.Tensor, sweeps: int = 3) -> torch.Tensor:
    """Removes ranks that the piece counts rule out. Two rules: a rank whose pieces are all identified is
    impossible elsewhere, and if only as many pieces can have a rank as there are pieces of it, they have it
    (after 20 enemy pieces have been in a challenge, the last one is the Flag). It does not look for larger
    groups, such as two pieces that share the same two ranks; rank_marginals comes close to those."""
    k = know
    for _ in range(sweeps):
        single = k.sum(2, keepdim=True) == 1
        used_up = (k & single).sum(1, keepdim=True) >= counts
        k = k & (single | ~used_up)
        forced = k & (k.sum(1, keepdim=True) <= counts)
        k = torch.where(forced.any(2, keepdim=True), forced, k)
    return k


def rank_marginals(know: torch.Tensor, counts: torch.Tensor, sweeps: int = 12) -> torch.Tensor:
    """(B, 21, 15) bool possible ranks -> (B, 21, 15) probabilities: the table with these zeros whose rows
    sum to 1 and whose columns sum to the number of pieces of each rank, found by alternating
    normalisation from a flat start. Dead pieces take part, so a rank that is used up elsewhere vanishes."""
    p = propagate(know, counts).float() * counts
    for _ in range(sweeps):
        p = p / p.sum(2, keepdim=True).clamp_min(1e-9)
        p = p * (counts / p.sum(1, keepdim=True).clamp_min(1e-9))
    return p / p.sum(2, keepdim=True).clamp_min(1e-9)


# every tensor that makes up the state of a game, and what it is filled with at the start
STATE_FIELDS = ('own', 'opp', 'own_id', 'opp_id', 'own_mov', 'opp_mov', 'own_wins', 'opp_wins', 'know', 'know_other',
                'pending', 'side', 'ply', 'nb', 'done', 'winner', 'end_type', 'legal', 'last')


class VecGotG:
    rows, cols, moves_per_square, num_ranks, obs_planes = ROWS, COLS, MOVES, NUM_RANKS, NUM_OBS_PLANES
    num_actions, setup_squares = NUM_ACTIONS, SETUP_SQUARES

    def __init__(self, num_games: int, device, max_plies: int = 800, no_battle_plies: int = 100):
        self.n, self.device = num_games, torch.device(device)
        self.t = tables(self.device)
        self.max_plies, self.no_battle_plies = max_plies, no_battle_plies
        z = lambda *s, dt=torch.long: torch.zeros(num_games, *s, dtype=dt, device=self.device)
        self.own, self.opp = z(NUM_SQUARES), z(NUM_SQUARES)              # ranks 1..15, 0 = none
        self.own_id, self.opp_id = z(NUM_SQUARES), z(NUM_SQUARES)        # which of a side's pieces 1..21, 0 = none
        self.own_mov, self.opp_mov = z(NUM_SQUARES, dt=torch.bool), z(NUM_SQUARES, dt=torch.bool)
        self.own_wins, self.opp_wins = z(NUM_SQUARES), z(NUM_SQUARES)    # challenges survived
        self.know = z(NUM_PIECES, NUM_RANKS, dt=torch.bool)              # the mover about the enemy's pieces
        self.know_other = z(NUM_PIECES, NUM_RANKS, dt=torch.bool)        # the enemy about the mover's
        self.pending = z(dt=torch.bool)                                  # the enemy's Flag stands on the mover's back row
        self.side = torch.ones(num_games, dtype=torch.long, device=self.device)
        self.ply, self.nb = z(), z()
        self.done = torch.ones(num_games, dtype=torch.bool, device=self.device)
        self.winner, self.end_type = z(), z()
        self.legal = z(NUM_ACTIONS, dt=torch.bool)
        self.last = torch.full((num_games, 4), NUM_SQUARES, dtype=torch.long, device=self.device)
        self._arange = torch.arange(num_games, device=self.device)

    def reset(self, idx, mover_setup, other_setup, start_side: Optional[torch.Tensor] = None):
        """Deal new games into rows idx. Setups: (len(idx), 27) ranks, 0 = empty, for squares 45..71 of each
        side's own frame (front row first)."""
        m = idx.numel()
        if m == 0:
            return
        a, b = mover_setup.to(self.device).long(), other_setup.to(self.device).long()
        own = torch.zeros(m, NUM_SQUARES, dtype=torch.long, device=self.device)
        opp, own_id, opp_id = own.clone(), own.clone(), own.clone()
        number = lambda s: torch.where(s > 0, (s > 0).long().cumsum(1), 0)
        own[:, NUM_SQUARES - SETUP_SQUARES:], opp[:, :SETUP_SQUARES] = a, b.flip(1)
        own_id[:, NUM_SQUARES - SETUP_SQUARES:], opp_id[:, :SETUP_SQUARES] = number(a), number(b).flip(1)
        self.own[idx], self.opp[idx], self.own_id[idx], self.opp_id[idx] = own, opp, own_id, opp_id
        for f in (self.own_mov, self.opp_mov, self.pending, self.done):
            f[idx] = False
        for f in (self.own_wins, self.opp_wins, self.ply, self.nb, self.winner, self.end_type):
            f[idx] = 0
        self.know[idx] = self.know_other[idx] = True
        self.last[idx] = NUM_SQUARES
        self.side[idx] = 1 if start_side is None else start_side.to(self.device)
        self.legal[idx] = self._legal_mask(self.own[idx])

    def _legal_mask(self, own: torch.Tensor) -> torch.Tensor:
        blocked = torch.cat([own > 0, torch.ones(own.size(0), 1, dtype=torch.bool, device=own.device)], 1)
        to_blocked = blocked[:, self.t.neigh[:NUM_SQUARES]]              # (B, 72, 4)
        return ((own > 0)[:, :, None] & ~to_blocked).view(-1, NUM_ACTIONS)

    def step(self, actions: torch.Tensor):
        """As VecStratego.step: (done_now, result for the side that moved). Here a mover can also lose on its
        own move: it attacks with its Flag, or leaves an enemy Flag standing on its back row."""
        t, ar, live = self.t, self._arange, ~self.done
        a = torch.where(live, actions, torch.zeros_like(actions))
        src = a // MOVES
        dst = t.neigh[src, a % MOVES].clamp(max=NUM_SQUARES - 1)
        att, dfn = self.own[ar, src], self.opp[ar, dst]
        aid, did = self.own_id[ar, src], self.opp_id[ar, dst]
        fight = live & (dfn > 0)
        res = t.battle[att, dfn]
        stays, holds = live & (~fight | (res == 1)), fight & (res == -1)
        flag_taken, flag_lost = fight & (dfn == FLAG), fight & (att == FLAG) & (dfn != FLAG)

        # what each side learns: the mover about the defender, the defender about the attacker
        f = fight.nonzero().flatten()
        if f.numel():
            f = f[(att[f] != FLAG) & (dfn[f] != FLAG)]                  # a Flag's challenge ends the game
            self.know[f, did[f] - 1] &= t.if_attacks[att[f], res[f] + 1]
            self.know_other[f, aid[f] - 1] &= t.if_attacked[dfn[f], res[f] + 1]

        def move(own_x, opp_x, new):
            """The mover's value leaves src and `new` arrives on dst; a beaten defender's value goes."""
            own_x[ar, src] = torch.where(live, torch.zeros_like(own_x[ar, src]), own_x[ar, src])
            own_x[ar, dst] = torch.where(stays, new, own_x[ar, dst])
            opp_x[ar, dst] = torch.where(fight & ~holds, torch.zeros_like(opp_x[ar, dst]), opp_x[ar, dst])
        wins = self.own_wins[ar, src] + fight.long()
        move(self.own, self.opp, att)
        move(self.own_id, self.opp_id, aid)
        move(self.own_mov, self.opp_mov, torch.ones_like(live))
        move(self.own_wins, self.opp_wins, wins)
        self.opp_wins[ar, dst] += holds.long()

        # Flags on the back rows
        arrived = stays & (att == FLAG) & (dst < COLS)
        near = torch.cat([self.opp > 0, torch.zeros(self.n, 1, dtype=torch.bool, device=self.device)], 1)
        safe = ~near.gather(1, t.neigh[dst]).any(1)
        reached = arrived & safe & ~flag_taken
        missed = live & self.pending & ~flag_taken                      # the enemy's Flag is still there
        self.nb = torch.where(live, torch.where(fight, torch.zeros_like(self.nb), self.nb + 1), self.nb)
        self.ply = self.ply + live.long()

        # turn the board
        L = live[:, None]
        turn = lambda x, y: (torch.where(L, y.flip(1), x), torch.where(L, x.flip(1), y))
        self.own, self.opp = turn(self.own, self.opp)
        self.own_id, self.opp_id = turn(self.own_id, self.opp_id)
        self.own_mov, self.opp_mov = turn(self.own_mov, self.opp_mov)
        self.own_wins, self.opp_wins = turn(self.own_wins, self.opp_wins)
        self.know, self.know_other = (torch.where(L[:, None], self.know_other, self.know),
                                      torch.where(L[:, None], self.know, self.know_other))
        # a Flag that was already on the back row before this ply has won or been taken by now
        self.pending = torch.where(live, arrived & ~safe, self.pending)
        rot = lambda s: torch.where(s < NUM_SQUARES, NUM_SQUARES - 1 - s, s)
        new_last = torch.stack([rot(src), rot(dst), rot(self.last[:, 0]), rot(self.last[:, 1])], 1)
        self.last = torch.where(L, new_last, self.last)
        mover = self.side.clone()
        self.side = torch.where(live, -self.side, self.side)
        legal = self._legal_mask(self.own)
        self.legal = torch.where(L, legal, self.legal)

        back_row = (reached | missed) & ~flag_taken & ~flag_lost
        decided = flag_taken | flag_lost | back_row
        no_moves = live & ~decided & ~legal.any(1)
        decided = decided | no_moves
        no_battle = live & ~decided & (self.nb >= self.no_battle_plies) if self.no_battle_plies else torch.zeros_like(live)
        limit = live & ~decided & ~no_battle & (self.ply >= self.max_plies)
        # an enemy Flag on the mover's back row beats a Flag the mover has just brought home
        result = (flag_taken | no_moves | (reached & ~missed)).long() - (~flag_taken & (flag_lost | missed)).long()
        done_now = decided | no_battle | limit
        self.winner = torch.where(done_now, mover * result, self.winner)
        for hit, code in ((flag_taken | flag_lost, END_FLAG), (back_row, END_BACK_ROW), (no_moves, END_NO_MOVES),
                          (no_battle, END_NO_BATTLE), (limit, END_TURN_LIMIT)):
            self.end_type = torch.where(hit, torch.full_like(self.end_type, code), self.end_type)
        self.done = self.done | done_now
        return done_now, torch.where(done_now, result, torch.zeros_like(result))

    def observe(self, idx: Optional[torch.Tensor] = None):
        g = (lambda x: x) if idx is None else (lambda x: x[idx])
        return encode(g(self.own), g(self.opp_id), g(self.own_mov), g(self.opp_mov), g(self.own_wins), g(self.opp_wins),
                      g(self.know), g(self.last), g(self.nb), g(self.ply), self.no_battle_plies, self.max_plies, self.t)


def encode(own, opp_id, own_mov, opp_mov, own_wins, opp_wins, know, last, nb, ply, no_battle_plies, max_plies, t: Tables):
    """(B, 65, 8, 9) observation and (B, 21, 15) rank marginals of the enemy's pieces. The enemy's true ranks
    are not an argument, so they cannot leak."""
    B, dev = own.size(0), own.device
    obs = torch.zeros(B, NUM_OBS_PLANES, NUM_SQUARES, device=dev)
    marg = rank_marginals(know, t.counts)
    present = (opp_id > 0).float()
    padded = torch.cat([torch.zeros(B, 1, NUM_RANKS, device=dev), marg], 1)
    dist = padded.gather(1, opp_id[:, :, None].expand(-1, -1, NUM_RANKS))                            # (B, 72, 15)
    obs[:, P_OWN:P_ENEMY] = torch.nn.functional.one_hot(own, NUM_RANKS + 1)[..., 1:].transpose(1, 2).float()
    obs[:, P_ENEMY:P_LEFT] = dist.transpose(1, 2)
    obs[:, P_LEFT:P_PRESENT] = (dist.sum(1) / t.counts)[:, :, None]
    obs[:, P_PRESENT], obs[:, P_OWN_MOVED], obs[:, P_ENEMY_MOVED] = present, own_mov.float(), opp_mov.float()
    obs[:, P_OWN_WINS], obs[:, P_ENEMY_WINS] = own_wins.clamp(max=3) / 3.0, opp_wins.clamp(max=3) / 3.0
    obs[:, P_LAST:P_CLOCK] = torch.nn.functional.one_hot(last, NUM_SQUARES + 1)[..., :NUM_SQUARES].float()
    if no_battle_plies:
        obs[:, P_CLOCK] = (nb.float() / no_battle_plies).clamp(max=1.0)[:, None]
    obs[:, P_CLOCK + 1] = (ply.float() / max_plies).clamp(max=1.0)[:, None]
    # chance that each own piece wins / loses if it challenges its neighbour in each direction, and the
    # largest chance that a neighbour beats it
    around = torch.cat([dist, torch.zeros(B, 1, NUM_RANKS, device=dev)], 1)[:, t.neigh[:NUM_SQUARES]]  # (B, 72, 4, 15)
    obs[:, P_WIN:P_LOSE] = (around * t.win_by_attacker[own][:, :, None]).sum(-1).transpose(1, 2)
    obs[:, P_LOSE:P_THREAT] = (around * t.lose_by_attacker[own][:, :, None]).sum(-1).transpose(1, 2)
    obs[:, P_THREAT] = (around * t.win_by_defender[own][:, :, None]).sum(-1).amax(-1)
    return obs.view(B, NUM_OBS_PLANES, ROWS, COLS), marg


def random_setups(count: int, seed: int = 0) -> torch.Tensor:
    """(count, 27) uniformly random arrangements of the 21 pieces and the 6 empty squares."""
    base = torch.tensor([r for r, c in enumerate(INITIAL_COUNTS) for _ in range(c)] + [0] * 6)
    g = torch.Generator().manual_seed(seed)
    return base[torch.rand(count, SETUP_SQUARES, generator=g).argsort(1)]


class RandomPolicy:
    name = 'random'

    @torch.no_grad()
    def act(self, env, idx=None):
        legal = env.legal if idx is None else env.legal[idx]
        return torch.multinomial(legal.float(), 1).squeeze(1)


class RulePolicy:
    """A scripted opponent that sees only what a player sees: it challenges when the marginals favour it
    (weighing the pieces' values), protects a threatened valuable piece and otherwise advances."""
    name = 'rules'

    def __init__(self, noise: float = 0.05):
        self.noise = noise
        v = torch.arange(NUM_RANKS + 1).float() / 14.0 * 0.8 + 0.1       # value by rank
        v[0], v[FLAG], v[PRIVATE], v[SPY] = 0.0, 8.0, 0.25, 1.0
        self.value = v

    @torch.no_grad()
    def act(self, env, idx=None):
        g = (lambda x: x) if idx is None else (lambda x: x[idx])
        obs, marg = env.observe(idx)
        own, legal, t, B = g(env.own), g(env.legal), env.t, g(env.own).size(0)
        o, val = obs.view(B, NUM_OBS_PLANES, NUM_SQUARES), self.value.to(own.device)
        dist = o[:, P_ENEMY:P_LEFT].transpose(1, 2)
        enemy_value = torch.cat([(dist * val[1:]).sum(-1), torch.zeros(B, 1, device=own.device)], 1)
        there = torch.cat([o[:, P_PRESENT] > 0, torch.zeros(B, 1, dtype=torch.bool, device=own.device)], 1)
        nb = t.neigh[:NUM_SQUARES]
        target, tv = there[:, nb], enemy_value[:, nb]                                               # (B, 72, 4)
        win, lose = o[:, P_WIN:P_LOSE].transpose(1, 2), o[:, P_LOSE:P_THREAT].transpose(1, 2)
        mine = val[own][:, :, None]
        tie = (1 - win - lose).clamp_min(0)
        fight = win * tv - lose * mine + tie * (tv - mine)
        row = torch.arange(NUM_SQUARES, device=own.device) // COLS
        forward = torch.tensor([0.06, -0.06, 0.0, 0.0], device=own.device)
        quiet = forward.expand(B, NUM_SQUARES, -1) * (own != FLAG)[:, :, None]
        quiet = quiet + 0.5 * o[:, P_THREAT][:, :, None] * mine                                      # leave a threatened square
        near = torch.cat([there[:, nb].any(-1), torch.zeros(B, 1, dtype=torch.bool, device=own.device)], 1)[:, nb]
        quiet = quiet - 0.5 * near * (own == FLAG)[:, :, None]
        goal = (own == FLAG)[:, :, None] & (row[:, None] == 1) & (torch.arange(4, device=own.device) == 0) & ~near
        score = torch.where(target, fight, quiet) + 5.0 * goal + self.noise * torch.rand(B, NUM_SQUARES, 4, device=own.device)
        return score.view(B, -1).masked_fill(~legal, float('-inf')).argmax(1)
