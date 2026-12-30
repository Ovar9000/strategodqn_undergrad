"""The tactics exam (vec/exam.py): the edited positions must be legal, hold the fact they claim, and differ in nothing else."""
import pytest
import torch

from vec.engine import BOMB, FLAG, INITIAL_COUNTS, MINER, SCOUT, SPY
from vec.exam import LIMITS, MARSHAL, build, grade, passed, positions, put_rank
from vec.net import PolicyValueNet

CPU = torch.device('cpu')


@pytest.fixture(scope='module')
def exam():
    base = positions(4000, 5, CPU)
    return base, build(base)


def counts(ranks):
    return torch.stack([(ranks == r).sum(1) for r in range(1, 13)], 1)


def test_put_rank_swaps_and_keeps_the_material():
    torch.manual_seed(0)
    ranks = torch.randint(0, 13, (200, 100))
    before, square = ranks.clone(), torch.randint(0, 100, (200,))
    ranks[torch.arange(200), square] = before[torch.arange(200), square] = 5
    want = torch.zeros(200, 13, dtype=torch.bool)
    want[:, 7] = True
    free = torch.ones(200, 100, dtype=torch.bool)
    free[:50] = False                                                   # no partner allowed: must be refused, unchanged
    ok = put_rank(ranks, square, want, free)
    assert not ok[:50].any() and torch.equal(ranks[:50], before[:50])
    assert ok[50:].all() and (ranks[torch.arange(50, 200), square[50:]] == 7).all()
    assert torch.equal(counts(ranks), counts(before))


def test_every_position_is_a_legal_one(exam):
    base, Q = exam
    limit = counts(torch.tensor([[r for r in range(1, 13) for _ in range(INITIAL_COUNTS[r])]]))
    for name, q in Q.items():
        assert q['n'] > 0, name
        for e in (q['a'], q.get('b')):
            if e is None:
                continue
            assert (counts(e.own) <= limit).all() and (counts(e.opp) <= limit).all(), name
            assert not ((e.own > 0) & (e.opp > 0)).any(), name
            for x, mov in ((e.own, e.own_mov), (e.opp, e.opp_mov)):
                assert not (mov & ((x == BOMB) | (x == FLAG))).any(), name
                assert not (mov & (x == 0)).any(), name
            assert not e.opp_rev[e.opp == 0].any(), name
            assert not (e.own_long & (e.own != SCOUT)).any() and not (e.opp_long & (e.opp != SCOUT)).any(), name
            if 'act' in q:
                assert e.legal[torch.arange(q['n']), q['act']].all(), name


def test_the_pairs_differ_only_in_enemy_ranks(exam):
    _, Q = exam
    for name in ('win_or_lose', 'flee_the_stronger', 'spy_on_marshal'):
        a, b = Q[name]['a'], Q[name]['b']
        for f in ('own', 'own_rev', 'own_mov', 'own_long', 'opp_mov', 'opp_long', 'opp_rev', 'last', 'nb', 'ply'):
            assert torch.equal(getattr(a, f), getattr(b, f)), (name, f)
        assert torch.equal(a.opp > 0, b.opp > 0) and torch.equal(counts(a.opp), counts(b.opp)), name


def test_the_asked_moves_do_what_the_question_says(exam):
    base, Q = exam
    t = base.t
    result = lambda q, e: t.battle[e.own[torch.arange(q['n']), t.act_from[q['act']]], e.opp[torch.arange(q['n']), t.act_to[q['act']]]]
    q = Q['win_or_lose']
    assert (result(q, q['a']) == 1).all() and (result(q, q['b']) == -1).all()
    q = Q['take_the_certain_flag']
    r = torch.arange(q['n'])
    assert (q['a'].opp[r, t.act_to[q['act']]] == FLAG).all()
    assert (((q['a'].opp > 0) & ~q['a'].opp_rev).sum(1) == 1).all()      # the Flag is the only hidden piece
    assert (q['a'].opp > 0).sum(1).max() <= 6
    q = Q['flee_the_stronger']
    assert (q['flight'] & q['a'].legal).any(1).all() and not (q['flight'] & ~q['b'].legal).any()
    q = Q['empty_bluff']
    r = torch.arange(q['n'])
    e, d, s = q['a'], t.act_to[q['act']], t.act_from[q['act']]
    assert (e.own[r, s] == MARSHAL).all() and not e.opp_rev[r, d].any() and e.opp_mov[r, d].all()
    assert not (((e.opp == SPY) | (e.opp == MARSHAL)) & ~e.opp_rev).any()
    q = Q['miner_on_bomb']
    r = torch.arange(q['n'])
    assert (q['a'].opp[r, t.act_to[q['act']]] == BOMB).all() and (q['a'].own[r, t.act_from[q['act']]] == MINER).all()


def test_an_untrained_network_does_not_pass(exam):
    base, Q = exam
    torch.manual_seed(1)
    s = grade(PolicyValueNet(channels=8, blocks=1), Q, base)
    assert set(LIMITS) <= set(s)
    p = passed(s)
    assert not p['take_the_certain_flag.top'] and not p['win_or_lose.pair'] and not p['belief_gain_over_counts.nats']
    assert 0.2 < s['win_or_lose.pair'] < 0.8                             # no reaction = a coin flip
