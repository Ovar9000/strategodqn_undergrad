"""The text referee (vec/referee.py): nothing hidden is shown, the record is a valid replay, two players consult."""
import random

import pytest
import torch

from vec.engine import INITIAL_COUNTS, NUM_OBS_PLANES
from vec.net import PolicyValueNet
from vec.record_games import verify_replay
from vec.referee import SYMBOLS, Game, NetworkPlayer, parse_move, parse_setup, square_name
from vec.setups import diverse_setup_bank

CPU = torch.device('cpu')
SETUP = """2 6 2 9 2 4 2 7 2 5
           8 4 10 5 S 7 2 6 8 2
           B 3 5 6 7 4 B 5 3 2
           3 B F B 3 6 4 B 3 B"""


@pytest.fixture(scope='module')
def bot():
    torch.manual_seed(0)
    return NetworkPlayer(PolicyValueNet(in_planes=NUM_OBS_PLANES, blocks=1, channels=8).eval(), diverse_setup_bank(20, 1), seed=3)


def play(game, plies, seed=0):
    rng = random.Random(seed)
    while not game.over and len(game.plies) < plies:
        a = rng.choice(game.env.legal[0].nonzero().flatten().tolist())
        game.plan([square_name(int(game.env.t.act_from[a])) + square_name(int(game.env.t.act_to[a]))])
    return game


def test_notation():
    assert parse_move('a4-a5') == (60, 50) and parse_move('J10J1') == (9, 99)
    assert square_name(60) == 'A4'
    with pytest.raises(ValueError):
        parse_move('K4K5')
    with pytest.raises(ValueError):
        parse_setup(SETUP.replace('10', '9'))


def test_view_does_not_depend_on_hidden_ranks(bot):
    g = play(Game('a', ['x'], parse_setup(SETUP), bot, CPU), 120)
    assert not g.over
    before = g.view()
    hidden = ((g.env.opp[0] > 0) & ~g.env.opp_rev[0]).nonzero().flatten()
    ranks = g.env.opp[0, hidden].clone()
    assert ranks.unique().numel() > 3
    g.env.opp[0, hidden] = ranks.roll(5)
    assert g.view() == before
    g.env.opp[0, hidden] = ranks
    counts = [INITIAL_COUNTS[r] - g.lost[-1][r] for r in range(13)]
    assert counts[1:] == torch.bincount(g.env.opp[0], minlength=13).tolist()[1:]


@pytest.mark.parametrize('seed', range(3))
def test_finished_game_is_a_valid_replay(bot, seed):
    g = play(Game('b', ['x'], parse_setup(SETUP), bot, CPU), 10 ** 6, seed)
    assert g.over and g.view().splitlines()[-1].startswith('GAME OVER')
    assert verify_replay(g.replay()) == []


def test_plan_stops_and_refuses(bot):
    g = Game('c', ['x'], parse_setup(SETUP), bot, CPU, start=1)
    with pytest.raises(ValueError, match='illegal'):
        g.plan(['A4A3'])
    assert not g.plies
    g.plan(['A4A5', 'A4A5'])
    assert len(g.plies) == 2 and 'plan stopped' in g.news[-1]


def test_plan_does_not_walk_into_contact(bot):
    g = Game('e', ['x'], parse_setup(SETUP), bot, CPU, start=1)
    g._bot_moves = lambda: g.env.step(g.env.legal.float().argmax(1)) and False
    g.plan(['E4E5', 'E5E6', 'E6E7'])                                  # E6 is beside the enemy's front row
    assert [p['move'] for p in g.plies] == [[64, 54]] and 'plan stopped before E5E6' in g.news[-1]
    g.plan(['E5E6'])                                                  # asked for on its own it is played
    assert g.plies[-1]['move'] == [54, 44]


def test_two_players_consult(bot):
    g = Game('d', ['x', 'y'], parse_setup(SETUP), bot, CPU, start=1)
    g.propose('x', ['A4A5', 'B4B5'], 'left')
    assert 'left' not in g.view()                                     # blind until both have spoken
    with pytest.raises(ValueError, match='already'):
        g.propose('x', ['A4A5'], '')
    g.propose('y', ['A4A5'], 'also left')
    assert len(g.plies) == 2 and 'agreed' in g.view()
    for expected in ('x', 'y'):                                       # the casting vote alternates
        n = len(g.plies)
        free = [square_name(int(g.env.t.act_from[a])) + square_name(int(g.env.t.act_to[a])) for a in g.env.legal[0].nonzero().flatten()]
        g.propose('x', free[:1], 'one')
        g.propose('y', free[1:2], 'two')
        assert len(g.plies) == n and 'one' in g.view() and 'two' in g.view()
        g.propose('x', free[:1], 'one')
        g.propose('y', free[1:2], 'two')
        assert f'casting vote of {expected}' in g.talk[-1]['decision'] and len(g.plies) == n + 2


def test_symbols_cover_every_rank():
    assert len(set(SYMBOLS)) == 13
