"""Mirror averaging (vec/symmetry.py): the reflection must be the exact symmetry of both games."""
import pytest
import torch

from vec import gotg
from vec.engine import encode
from vec.games import GAMES
from vec.net import NetPolicy, PolicyValueNet
from vec.symmetry import Mirrored, action_map, plane_map, square_map


def positions(name, n=64, plies=80):
    game = GAMES[name]
    torch.manual_seed(4)
    env, bank = game.make_env(n, torch.device('cpu')), game.setup_bank(200, 4)
    pick = lambda k: bank[torch.randint(0, 200, (k,))]
    env.reset(torch.arange(n), pick(n), pick(n))
    for _ in range(plies):
        env.step(torch.multinomial(env.legal.float(), 1).squeeze(1))
        i = env.done.nonzero().flatten()
        env.reset(i, pick(i.numel()), pick(i.numel()))
    return env


def reflected(name, e):
    """(observation, legal moves) of the reflected position, computed by the game itself."""
    if name == 'stratego':
        s, none = square_map(10, 10), 100
        g = lambda x: x[:, s]
        last = torch.where(e.last < none, s[e.last.clamp(max=99)], e.last)
        obs, _ = encode(g(e.own), g(e.opp), g(e.own_rev), g(e.opp_rev), g(e.opp_mov), g(e.opp_long), e.nb, e.ply, e.no_battle_plies,
                        e.max_plies, e.t, own_mov=g(e.own_mov), own_long=g(e.own_long), last=last)
        hist = torch.where(e.own_hist < none, s[e.own_hist.clamp(max=99)], e.own_hist)
        return obs, e._legal_mask(g(e.own), g(e.opp), hist)
    s, none = square_map(gotg.ROWS, gotg.COLS), gotg.NUM_SQUARES
    g = lambda x: x[:, s]
    last = torch.where(e.last < none, s[e.last.clamp(max=none - 1)], e.last)
    obs, _ = gotg.encode(g(e.own), g(e.opp_id), g(e.own_mov), g(e.opp_mov), g(e.own_wins), g(e.opp_wins), e.know, last, e.nb, e.ply,
                         e.no_battle_plies, e.max_plies, e.t)
    return obs, e._legal_mask(g(e.own))


def small_net(name):
    torch.manual_seed(0)
    net = PolicyValueNet(channels=8, blocks=1, **GAMES[name].net_config)
    for b in net.blocks:                                                 # not the identity it starts as
        torch.nn.init.normal_(b.c2.weight, std=0.1)
    return net.eval()


@pytest.mark.parametrize('name', ['stratego', 'gotg'])
def test_reflection_is_a_symmetry_and_the_average_respects_it(name):
    e, net = positions(name), small_net(name)
    m = Mirrored(net)
    obs, _ = e.observe()
    other, legal = reflected(name, e)
    assert torch.allclose(m.reflect(obs), other, atol=1e-5)
    assert torch.equal(legal[:, m.actions], e.legal)
    lg, v, b = m(obs, with_belief=True)
    lg2, v2, b2 = m(other, with_belief=True)
    assert torch.allclose(lg, lg2[:, m.actions], atol=1e-4) and torch.allclose(v, v2, atol=1e-5)
    assert torch.allclose(b, b2[:, :, m.squares], atol=1e-4)
    single, single2 = net(obs)[0], net(other)[0]
    assert not torch.allclose(single, single2[:, m.actions], atol=1e-2)      # the network alone is not symmetric


@pytest.mark.parametrize('rows,cols,moves,planes', [(10, 10, 36, 59), (8, 9, 4, gotg.NUM_OBS_PLANES)])
def test_the_maps_are_their_own_inverse(rows, cols, moves, planes):
    for m in (square_map(rows, cols), action_map(rows, cols, moves), plane_map(planes)):
        assert torch.equal(m[m], torch.arange(m.numel()))


def test_averaging_logits_is_the_geometric_mean_of_the_two_policies():
    e, net = positions('stratego', 16), small_net('stratego')
    m, (obs, _) = Mirrored(net), e.observe()
    lp = lambda lg: torch.log_softmax(lg.masked_fill(~e.legal, float('-inf')), 1)
    p, q = lp(net(obs)[0]), lp(net(m.reflect(obs))[0][:, m.actions])
    geo = torch.log_softmax((p + q) / 2, 1)
    assert torch.allclose(lp(m(obs)[0])[e.legal], geo[e.legal], atol=1e-4)


def test_it_plugs_into_the_players():
    from vec.search import SearchConfig, SearchPolicy
    e, net = positions('stratego', 4), small_net('stratego')
    for p in (NetPolicy(Mirrored(net), 0.0), SearchPolicy(Mirrored(net), SearchConfig(rollouts=16, depth=2), rollout_net=net)):
        a = p.act(e)
        assert e.legal[torch.arange(4), a].all()
