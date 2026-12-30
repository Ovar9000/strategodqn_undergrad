"""Tests for play-time search (vec/search.py) and the setup pool (vec/setup_pool.py), on the CPU."""
import torch

from vec.arena import deal
from vec.engine import BOMB, FLAG, SCOUT, VecStratego
from vec.net import PolicyValueNet
from vec.search import SearchConfig, SearchPolicy, copy_rows, sample_worlds
from vec.setup_pool import describe, mcmc_steps, setup_value
from vec.setups import diverse_setup_bank

DEV = torch.device('cpu')


def _played(n=6, plies=80, seed=3):
    torch.manual_seed(seed)
    env = VecStratego(n, DEV)
    bank = diverse_setup_bank(30, seed=seed)
    deal(env, torch.arange(n), bank)
    for _ in range(plies):
        env.step(torch.multinomial(env.legal.float(), 1).squeeze(1))
        deal(env, env.done.nonzero().flatten(), bank)
    return env


def test_worlds_respect_everything_public():
    env = _played(plies=150)
    W = 32
    w = sample_worlds(torch.randn(env.n, 12, 100) * 3, env.opp, env.opp_rev, env.opp_mov, env.opp_long, W)
    hidden = (env.opp > 0) & ~env.opp_rev
    for g in range(env.n):
        true_pool = env.opp[g][hidden[g]].sort().values
        for k in range(W):
            x = w[g, k]
            assert torch.equal(x > 0, env.opp[g] > 0)
            assert torch.equal(x[env.opp_rev[g]], env.opp[g][env.opp_rev[g]])
            assert torch.equal(x[hidden[g]].sort().values, true_pool)
            mv = hidden[g] & env.opp_mov[g]
            assert not ((x[mv] == BOMB) | (x[mv] == FLAG)).any()
            assert (x[hidden[g] & env.opp_long[g]] == SCOUT).all()


def test_worlds_follow_the_belief():
    """Two hidden squares, two ranks, belief 0.8 / 0.2 and flat: P(first arrangement) = 0.8."""
    opp = torch.zeros(1, 100, dtype=torch.long)
    opp[0, 5], opp[0, 6] = 4, 11
    no = torch.zeros(1, 100, dtype=torch.bool)
    b = torch.zeros(1, 12, 100)
    b[0, 3, 5], b[0, 10, 5] = 0.0, -1.3863                   # 4 : 1 on square 5, equal on square 6
    torch.manual_seed(0)
    w = sample_worlds(b, opp, no, no, no, 4000, swaps=20)[0]
    share = float((w[:, 5] == 4).float().mean())
    assert abs(share - 0.8) < 0.03


def test_search_never_reads_hidden_ranks():
    """Permuting the true ranks of hidden, unmoved enemy pieces must not change the decision."""
    env = _played(plies=60)
    net = PolicyValueNet(channels=8, blocks=1).eval()
    torch.nn.init.normal_(net.policy[2].weight, std=0.3)
    pol = SearchPolicy(net, SearchConfig(rollouts=24, depth=4, candidates=6, swaps=10))
    other = copy_rows(env, torch.arange(env.n))
    for g in range(env.n):
        sq = ((other.opp[g] > 0) & ~other.opp_rev[g] & ~other.opp_mov[g]).nonzero().flatten()
        other.opp[g, sq] = other.opp[g, sq[torch.randperm(sq.numel())]]
    assert not torch.equal(env.opp, other.opp)
    torch.manual_seed(5)
    a1 = pol.act(env)
    q1 = pol.last['q'].clone()
    torch.manual_seed(5)
    a2 = pol.act(other)
    assert torch.equal(a1, a2) and torch.allclose(q1, pol.last['q'])


def test_search_leaves_the_real_game_alone_and_plays_legal_moves():
    env = _played()
    before = {f: getattr(env, f).clone() for f in ('own', 'opp', 'side', 'ply', 'legal', 'done')}
    net = PolicyValueNet(channels=8, blocks=1).eval()
    idx = torch.tensor([0, 2, 5])
    a = SearchPolicy(net, SearchConfig(rollouts=20, depth=3, candidates=5, max_rows=40)).act(env, idx)
    assert env.legal[idx, a].all()
    for f, x in before.items():
        assert torch.equal(getattr(env, f), x)


def test_search_takes_a_flag_it_can_see():
    """A revealed Flag next to our Miner: the winning move has q = gamma and is chosen."""
    env = VecStratego(1, DEV)
    env.own[0, 55], env.opp[0, 45], env.opp[0, 0], env.own[0, 99] = 4, FLAG, 11, FLAG
    env.opp_rev[0, 45] = True
    env.done[0] = False
    env.legal = env._legal_mask(env.own, env.opp, env.own_hist)
    net = PolicyValueNet(channels=8, blocks=1).eval()
    pol = SearchPolicy(net, SearchConfig(rollouts=40, depth=4, candidates=8, min_prob=0.0), temperature=0.0)
    a = int(pol.act(env)[0])
    assert int(env.t.act_from[a]) == 55 and int(env.t.act_to[a]) == 45
    assert abs(float(pol.last['q'].max()) - 0.998) < 1e-5


def test_setup_chain_keeps_the_pieces_and_climbs():
    torch.manual_seed(0)
    net = PolicyValueNet(channels=8, blocks=1).eval()
    s = diverse_setup_bank(16, seed=1)
    v = setup_value(net, s)
    s2, v2, acc = mcmc_steps(net, s, v, 60, tau=1e-4)
    assert torch.equal(s.sort(1).values, s2.sort(1).values)
    assert torch.allclose(setup_value(net, s2), v2, atol=1e-5)
    assert float(v2.mean()) > float(v.mean()) and 0 < acc < 1
    assert 0 <= describe(s2)['flag_sealed_by_bombs'] <= 1
