"""Tests for the batched Game of the Generals (vec/gotg.py), on the CPU. The rules are checked against
test/gotg_reference.py, a plain-Python version written independently from the rule text."""
import pytest
import torch

from vec import gotg as G
from vec.games import GAMES, GameOfTheGenerals

DEV = torch.device('cpu')


def _position(own, opp, ply=0, **kw):
    """One game with the given {square: rank} dictionaries, the mover's frame."""
    env = G.VecGotG(1, DEV, **kw)
    env.reset(torch.tensor([0]), torch.zeros(1, 27), torch.zeros(1, 27))
    for board, ids, pieces in ((env.own, env.own_id, own), (env.opp, env.opp_id, opp)):
        for k, (s, r) in enumerate(pieces.items()):
            board[0, s], ids[0, s] = r, k + 1
    env.legal = env._legal_mask(env.own)
    env.ply[0] = ply
    return env


def _go(env, src, move):
    a = src * G.MOVES + 'udlr'.index(move)
    assert env.legal[0, a]
    done, res = env.step(torch.tensor([a]))
    return bool(done[0]), int(res[0]), int(env.end_type[0])


def _played(n=32, plies=60, seed=0):
    torch.manual_seed(seed)
    env, bank = G.VecGotG(n, DEV), G.random_setups(200, seed)
    deal = lambda i: env.reset(i, bank[torch.randint(0, 200, (i.numel(),))], bank[torch.randint(0, 200, (i.numel(),))])
    deal(torch.arange(n))
    pol = G.RulePolicy(noise=0.3)
    for _ in range(plies):
        env.step(pol.act(env))
        deal(env.done.nonzero().flatten())
    return env


# ------------------------------------------------------------------------------------ rules
def test_challenge_table():
    F, P, S, X = G.FLAG, G.PRIVATE, G.SERGEANT, G.SPY
    officers = range(S, X)
    for a in officers:
        for d in officers:
            assert G.battle(a, d) == (a > d) - (a < d)
        assert (G.battle(a, P), G.battle(P, a), G.battle(a, X), G.battle(X, a)) == (1, -1, -1, 1)
        assert (G.battle(a, F), G.battle(F, a)) == (1, -1)
    assert (G.battle(P, X), G.battle(X, P), G.battle(P, P), G.battle(X, X)) == (1, -1, 0, 0)
    assert all(G.battle(a, F) == 1 for a in range(1, 16)) and G.battle(F, P) == -1
    assert sum(G.INITIAL_COUNTS) == 21


def test_flag_captures_and_a_flag_that_attacks():
    assert _go(_position({40: G.PRIVATE, 71: G.FLAG}, {31: G.FLAG}), 40, 'u') == (True, 1, G.END_FLAG)
    assert _go(_position({40: G.FLAG}, {31: G.FLAG}), 40, 'u') == (True, 1, G.END_FLAG)
    assert _go(_position({40: G.FLAG}, {31: G.PRIVATE, 0: G.FLAG}), 40, 'u') == (True, -1, G.END_FLAG)


def test_flag_on_the_back_row():
    # nobody next to it: wins at once
    assert _go(_position({12: G.FLAG}, {8: G.SPY, 0: G.FLAG}), 12, 'u') == (True, 1, G.END_BACK_ROW)
    # an enemy next to it: the game goes on, and the enemy may take it
    env = _position({12: G.FLAG}, {4: G.SPY, 40: G.FLAG})
    assert _go(env, 12, 'u') == (False, 0, 0)
    env2 = _position({12: G.FLAG}, {4: G.SPY, 40: G.FLAG})
    _go(env2, 12, 'u')
    assert _go(env2, 71 - 4, 'r') == (True, 1, G.END_FLAG)            # taken (the enemy's own frame)
    assert _go(env, 71 - 40, 'u') == (True, -1, G.END_BACK_ROW)       # overlooked: the mover loses
    assert int(env.winner[0]) == 1


def test_draws_and_a_side_without_moves():
    env = _position({40: G.SPY, 71: G.FLAG}, {0: G.FLAG}, no_battle_plies=1)
    assert _go(env, 40, 'u') == (True, 0, G.END_NO_BATTLE)
    env = _position({40: G.SPY, 71: G.FLAG}, {0: G.FLAG}, ply=799)
    assert _go(env, 40, 'u') == (True, 0, G.END_TURN_LIMIT)
    env = _position({40: G.SPY, 71: G.FLAG}, {})                       # (cannot happen: an army always has its Flag)
    assert _go(env, 40, 'u') == (True, 1, G.END_NO_MOVES)


# ------------------------------------------------------------------------------------ hidden information
def test_hidden_ranks_do_not_reach_the_observation_or_the_legal_moves():
    """Give the enemy's living pieces other ranks that fit everything the mover knows: nothing it sees changes."""
    env = _played()
    before, legal, changed = env.observe()[0].clone(), env.legal.clone(), 0
    for g in range(env.n):
        sq = (env.opp[g] > 0).nonzero().flatten()
        for _ in range(200):
            i, j = sq[torch.randint(0, sq.numel(), (2,))]
            a, b = int(env.opp[g, i]), int(env.opp[g, j])
            ki, kj = env.know[g, env.opp_id[g, i] - 1], env.know[g, env.opp_id[g, j] - 1]
            if a != b and ki[b - 1] and kj[a - 1]:
                env.opp[g, i], env.opp[g, j] = b, a
                changed += 1
    assert changed > 100
    assert torch.equal(env.observe()[0], before) and torch.equal(env._legal_mask(env.own), legal)


def test_the_truth_is_never_ruled_out():
    for seed in range(3):
        env = _played(plies=40 + 60 * seed, seed=seed)
        k = G.propagate(env.know, env.t.counts)
        for g in range(env.n):
            sq = (env.opp[g] > 0).nonzero().flatten()
            assert k[g, env.opp_id[g, sq] - 1, env.opp[g, sq] - 1].all()


def test_count_deductions():
    know = torch.ones(1, 21, 15, dtype=torch.bool)
    know[0, 0] = False
    know[0, 0, G.FIVE_STAR - 1] = True                                 # one piece is the five-star General
    know[0, 1:, G.FLAG - 1] = False
    know[0, 5, G.FLAG - 1] = True                                      # everyone but piece 5 has been in a challenge
    k = G.propagate(know, G.tables(DEV).counts)
    assert not k[0, 1:, G.FIVE_STAR - 1].any()
    assert k[0, 5].nonzero().flatten().tolist() == [G.FLAG - 1]


def test_marginals_are_consistent():
    env = _played(plies=120)
    p = G.rank_marginals(env.know, env.t.counts)
    assert torch.allclose(p.sum(2), torch.ones(env.n, 21), atol=1e-4)
    assert torch.allclose(p.sum(1), env.t.counts.expand(env.n, -1), atol=0.06)
    assert (p[~G.propagate(env.know, env.t.counts)] == 0).all()


# ------------------------------------------------------------------------------------ against the reference
class _Mixed:
    """Random moves, scripted moves and Flag runs, so that every kind of ending is reached."""

    def act(self, env, idx):
        a = torch.where(torch.rand(idx.numel()) < 0.5, G.RulePolicy(noise=0.4).act(env, idx), G.RandomPolicy().act(env, idx))
        run = (env.own[idx] == G.FLAG).float().argmax(1) * G.MOVES          # the Flag one step up
        ok = env.legal[idx].gather(1, run[:, None]).squeeze(1) & (torch.rand(idx.numel()) < 0.5)
        return torch.where(ok, run, a)


@pytest.mark.parametrize('no_battle, max_plies, must_see', [(40, 260, {'flag', 'back_row'}), (9, 260, {'no_battle'}),
                                                            (40, 45, {'limit'})])
def test_parity_with_the_independent_reference(no_battle, max_plies, must_see):
    """Whole games on both engines: clocks, board, legal moves, what each side can deduce, and the result."""
    ref = pytest.importorskip('test.gotg_reference' if __package__ else 'gotg_reference')
    ends = {'flag': G.END_FLAG, 'back_row': G.END_BACK_ROW, 'no_moves': G.END_NO_MOVES, 'no_battle': G.END_NO_BATTLE,
            'limit': G.END_TURN_LIMIT}
    n, seen, walk = 40, set(), _Mixed()
    torch.manual_seed(7)
    bank = G.random_setups(2 * n, 7)
    env = G.VecGotG(n, DEV, max_plies=max_plies, no_battle_plies=no_battle)
    start = torch.where(torch.arange(n) % 2 == 0, 1, -1)
    first, second = bank[:n], bank[n:]
    env.reset(torch.arange(n), first, second, start)
    games = []
    for g in range(n):
        plus, minus = (first[g], second[g]) if start[g] == 1 else (second[g], first[g])
        games.append(ref.Game(plus.tolist(), minus.tolist(), int(start[g]), max_plies=max_plies, no_battle_plies=no_battle))
    for _ in range(262):
        live = ~env.done
        if not live.any():
            break
        for g in live.nonzero().flatten().tolist():
            game, side = games[g], int(env.side[g])
            assert (game.side, game.ply, game.nb) == (side, int(env.ply[g]), int(env.nb[g]))
            assert game.legal_actions() == env.legal[g].nonzero().flatten().tolist()
            own, opp = env.own[g].tolist(), env.opp[g].tolist()
            if side == -1:
                own, opp = own[::-1], opp[::-1]
            want = [None if x is None else tuple(x) for x in game.board()]
            assert want == [(side, a) if a else (-side, b) if b else None for a, b in zip(own, opp)]
            cand = game.candidates(side)
            for s in range(72):
                k = int(env.opp_id[g, s])
                if k:
                    mine = {r + 1 for r in env.know[g, k - 1].nonzero().flatten().tolist()}
                    assert mine == set(cand[s if side == 1 else 71 - s])
        i = live.nonzero().flatten()
        a = torch.zeros(n, dtype=torch.long)
        a[i] = walk.act(env, i)
        env.step(a)
        for g in live.nonzero().flatten().tolist():
            games[g].step(int(a[g]))
            assert games[g].done == bool(env.done[g])
            if games[g].done:
                assert (games[g].winner, ends[games[g].end]) == (int(env.winner[g]), int(env.end_type[g]))
                seen.add(games[g].end)
    assert env.done.all() and must_see <= seen, seen


def test_marginals_against_exact_counting():
    """rank_marginals is an approximation: compare it with the exact uniform count over all arrangements."""
    ref = pytest.importorskip('test.gotg_reference' if __package__ else 'gotg_reference')
    err, base, n = 0.0, 0.0, 0
    for plies in (15, 25, 35):
        env = _played(n=40, plies=plies, seed=plies)
        p = G.rank_marginals(env.know, env.t.counts)
        flat = env.t.counts / 21
        known = (env.know.sum(2) < 15).sum(1)                          # the exact count is exponential in this
        for g in ((known > 0) & (known <= 6)).nonzero().flatten().tolist():
            cands = [{r + 1 for r in row.nonzero().flatten().tolist()} for row in env.know[g]]
            exact = ref._exact_marginals_from_cands(cands, {r: c for r, c in enumerate(G.INITIAL_COUNTS) if r},
                                                    {i: i for i in range(21)})
            x = torch.tensor([[exact[i].get(r, 0.0) for r in range(1, 16)] for i in range(21)])
            hit = env.know[g].sum(1) < 15                              # pieces something is known about
            err += float((p[g] - x)[hit].abs().sum()) / 2
            base += float((flat - x)[hit].abs().sum()) / 2
            n += int(hit.sum())
    print(f'mean total variation to the exact marginals: {err / n:.3f} (ignoring what is known: {base / n:.3f}), {n} pieces')
    assert n > 100 and err / n < 0.05 and base / n > 0.3


# ------------------------------------------------------------------------------------ training pieces
def test_pack_and_unpack_give_the_same_position():
    env = _played(plies=90)
    obs, legal, hidden = GameOfTheGenerals.unpack(env, GameOfTheGenerals.pack(env))
    assert torch.equal(obs, env.observe()[0]) and torch.equal(legal, env.legal) and torch.equal(hidden, env.opp)


def test_the_board_can_be_mirrored():
    """Left and right are interchangeable: the mirrored position has the mirrored observation."""
    env = _played()
    m = torch.arange(72).view(8, 9).flip(1).reshape(-1)
    f = lambda x: x[:, m]
    last = torch.where(env.last < 72, m[env.last.clamp(max=71)], env.last)
    obs = G.encode(f(env.own), f(env.opp_id), f(env.own_mov), f(env.opp_mov), f(env.own_wins), f(env.opp_wins), env.know,
                   last, env.nb, env.ply, env.no_battle_plies, env.max_plies, env.t)[0]
    planes = list(range(G.NUM_OBS_PLANES))
    for p in (G.P_WIN, G.P_LOSE):
        planes[p + 2], planes[p + 3] = p + 3, p + 2
    assert torch.allclose(obs, env.observe()[0][:, planes].flip(3), atol=1e-6)


def test_scripted_opponent_beats_random_play():
    from vec.ladder import play_match_balanced
    torch.manual_seed(0)
    r = play_match_balanced(G.RulePolicy(), G.RandomPolicy(), 100, G.random_setups(300, 3), DEV, game=GameOfTheGenerals)
    assert r['score_rate'] > 0.9


def test_the_trainer_runs_on_both_games(tmp_path):
    from vec.damped import main
    from vec.net import load
    for name, shape in (('stratego', (10, 10, 36, 12)), ('gotg', (8, 9, 4, 15))):
        out = tmp_path / name
        main(['--game', name, '--out', str(out), '--channels', '8', '--blocks', '1', '--envs', '8', '--steps', '6',
              '--minibatch', '8', '--bank-size', '20', '--device', 'cpu', '--hours', '1', '--max-iters', '2', '--setup-pool',
              '8', '--setup-steps', '2', '--filter-q', '0', '--filter-min', '0'])
        net, (rows, cols, moves, ranks) = load(str(out / 'net_final.pt'), DEV), shape
        logits, value, belief = net(torch.zeros(2, net.config['in_planes'], rows, cols), with_belief=True)
        assert logits.shape == (2, rows * cols * moves) and belief.shape == (2, ranks, rows * cols)
        pool = torch.load(out / 'setups.pt', weights_only=True).long()
        assert torch.equal(pool.sort(1).values, GAMES[name].setup_bank(20, 0)[:1].sort(1).values.expand(8, -1))
