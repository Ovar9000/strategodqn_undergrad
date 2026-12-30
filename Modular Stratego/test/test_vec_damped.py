"""Tests for the dynamically damped self-play trainer (vec/damped.py)."""
import json
import math

import torch

from vec.arena import deal
from vec.damped import (NEG, StateBuffer, advantage_filter, anneal, magnet_log_probs, main, policy_loss, value_loss)
from vec.engine import VecStratego
from vec.setups import diverse_setup_bank

DEV = torch.device('cpu')


def _env(n=6, plies=40, seed=0):
    torch.manual_seed(seed)
    env = VecStratego(n, DEV)
    bank = diverse_setup_bank(20, seed=seed)
    deal(env, torch.arange(n), bank)
    return env, bank


def test_anneal_hits_both_ends_and_is_monotone():
    xs = [anneal(p / 20, 1e-4, 1e-5, 1.1) for p in range(21)]
    assert math.isclose(xs[0], 1e-4, rel_tol=1e-6) and math.isclose(xs[-1], 1e-5, rel_tol=1e-6)
    assert all(a > b for a, b in zip(xs, xs[1:]))


def test_magnet_is_uniform_over_pieces_then_moves():
    env, _ = _env()
    lp = magnet_log_probs(env.legal)
    p = lp.exp().masked_fill(~env.legal, 0)
    assert torch.allclose(p.sum(1), torch.ones(env.n), atol=1e-5)
    per_piece = p.view(env.n, 100, 36).sum(-1)
    for g in range(env.n):
        q = per_piece[g][per_piece[g] > 0]
        assert torch.allclose(q, q[0].expand_as(q), atol=1e-6)
    assert (lp[~env.legal] == NEG).all()


def test_advantage_filter_keeps_the_large_ones_only():
    adv = torch.tensor([[0.0, 0.5, -0.4, 0.02], [0.3, -0.005, 0.001, 0.2]])
    valid = torch.ones_like(adv, dtype=torch.bool)
    valid[0, 1] = False                                   # never selected, however large
    idx, thr = advantage_filter(adv, valid, 0.5, 0.01)
    assert 1 not in idx.tolist() and 2 in idx.tolist() and 4 in idx.tolist()
    assert (adv.reshape(-1)[idx].abs() >= thr).all()
    idx, _ = advantage_filter(adv, valid, 0.0, 0.01)
    assert sorted(idx.tolist()) == [2, 3, 4, 7]


def test_buffer_rebuilds_exactly_what_the_player_saw():
    env, bank = _env(n=5)
    T = 60
    buf = StateBuffer(T, env.n, env)
    obs_all, legal_all, hid_all = [], [], []
    for t in range(T):
        obs, _ = env.observe()
        obs_all.append(obs.clone())
        legal_all.append(env.legal.clone())
        hid_all.append(torch.where(env.opp_rev, torch.zeros_like(env.opp), env.opp))
        buf.store_state(t)
        env.step(torch.multinomial(env.legal.float(), 1).squeeze(1))
        deal(env, env.done.nonzero().flatten(), bank)
    b = torch.randperm(T * env.n)[:120]
    obs, legal, hidden = buf.positions(b)
    assert torch.equal(obs, torch.cat(obs_all)[b])
    assert torch.equal(legal, torch.cat(legal_all)[b])
    assert torch.equal(hidden, torch.cat(hid_all)[b])


def test_stored_policy_matches_and_loss_is_zero_kl_at_the_data_policy():
    env, _ = _env(n=8)
    logits = torch.randn(env.n, 3600) * 2
    lp = torch.log_softmax(logits.masked_fill(~env.legal, float('-inf')), 1)
    buf = StateBuffer(1, env.n, env, topk=64)
    buf.store_state(0)
    top = lp.topk(64, 1)
    buf.old_idx[0], buf.old_lp[0] = top.indices.to(torch.int16), top.values.clamp_min(-65000).half()
    b = torch.arange(env.n)
    old = buf.old_log_probs(b, env.legal)
    assert torch.allclose(old[env.legal], lp[env.legal], atol=1e-2)
    act = lp.argmax(1)
    adv = torch.linspace(-1, 1, env.n)
    logits.requires_grad_(True)
    loss, st = policy_loss(logits, env.legal, act, lp.gather(1, act[:, None]).squeeze(1), old,
                           magnet_log_probs(env.legal), adv, 0.2, 0.1, 0.01)
    assert abs(float(st['kl_old'])) < 1e-2 and float(st['kl_mag']) > 0 and float(st['clip']) == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad[~env.legal] == 0).all()


def test_value_loss_with_a_sample_of_the_filtered_out_decisions_is_unbiased():
    """97% wins, V = 0.95: the filtered decisions alone pull V down, the weighted loss finds the mean 0.94."""
    ret = torch.cat([torch.ones(970), -torch.ones(30)])
    v0 = 0.95
    adv = ret - v0
    sel, rest = (adv.abs() >= 0.1).nonzero().flatten(), (adv.abs() < 0.1).nonzero().flatten()
    share = sel.numel() / ret.numel()
    v = torch.tensor(v0, requires_grad=True)
    value_loss(v.expand(sel.numel()), ret[sel], sel.numel(), 1.0).backward()
    assert float(v.grad) > 3                                  # towards -1: only the losses are seen
    v = torch.tensor(v0, requires_grad=True)
    b = torch.cat([sel, rest])
    value_loss(v.expand(b.numel()), ret[b], sel.numel(), share).backward()
    assert math.isclose(float(v.grad) * share, 2 * (v0 - float(ret.mean())), abs_tol=1e-4)


def test_trainer_smoke_and_resume(tmp_path):
    base = ['--out', str(tmp_path), '--channels', '8', '--blocks', '1', '--envs', '8', '--steps', '6', '--minibatch',
            '8', '--bank-size', '20', '--device', 'cpu', '--p-snapshot', '0.5', '--snapshot-every', '1',
            '--league-size', '2', '--hours', '1', '--eval-games', '4', '--setup-pool', '12', '--setup-steps', '2', '--filter-q', '0', '--filter-min', '0']
    (tmp_path / 'STOP').touch()                          # a pause: saves after one iteration and can go on
    main(base + ['--max-iters', '3'])
    assert torch.load(tmp_path / 'state.pt', weights_only=False)['iteration'] == 1
    assert not (tmp_path / 'STOP').exists() and not (tmp_path / 'net_final.pt').exists()
    main(base + ['--max-iters', '3'])
    assert (tmp_path / 'net_final.pt').exists()
    main(base + ['--max-iters', '5', '--eval-ref', f"old={tmp_path / 'net_final.pt'}"])
    main(base + ['--max-iters', '6', '--filter-q', '0.75', '--value-extra', '0.25', '--burn-in', '5'])
    ck = torch.load(tmp_path / 'state.pt', weights_only=False)
    assert json.loads((tmp_path / 'history.json').read_text())[-2]['old']['games'] == 4
    assert ck['iteration'] == 6 and len(ck['league']) == 2
    assert len(list(tmp_path.glob('net_[0-9]*.pt'))) <= 2
    pool = torch.load(tmp_path / 'setups.pt', weights_only=True).long()
    assert torch.equal(pool.sort(1).values, diverse_setup_bank(20)[:1].sort(1).values.expand(12, -1))


def test_games_against_rivals(tmp_path, monkeypatch):
    """The rivals play only the side that is not learning, those moves are not trained on, and the log counts the games."""
    import vec.damped as damped
    asked, real = [], damped.outside_player

    def spy(spec, dev):
        p = real(spec, dev)
        act = p.act
        p.act = lambda env, idx=None: (asked.append(idx.numel()), act(env, idx))[1]
        return p
    monkeypatch.setattr(damped, 'outside_player', spy)
    learners, gae = [], damped.side_gae
    monkeypatch.setattr(damped, 'side_gae', lambda val, learner, *a, **k: (learners.append(learner.clone()), gae(val, learner, *a, **k))[1])
    main(['--out', str(tmp_path), '--channels', '8', '--blocks', '1', '--envs', '16', '--steps', '6', '--minibatch', '8', '--bank-size', '20',
          '--device', 'cpu', '--hours', '1', '--max-iters', '1', '--filter-q', '0', '--filter-min', '0', '--rivals', 'expert', '--p-rivals', '1',
          '--eval-games', '4'])
    assert sum(asked) > 0
    assert (learners[0].float().mean() - 0.5).abs() < 0.01                 # every game: one learning side, one rival
    assert sum(asked) >= int((~learners[0]).sum())


def test_a_resumed_run_keeps_its_evaluation_clock():
    from vec.damped import since_last_eval
    assert since_last_eval(7200.0, []) == 0.0
    assert math.isclose(since_last_eval(3.84 * 3600, [{'hours': 0.76}, {'hours': 3.09}]), 0.75 * 3600)


def test_a_resumed_run_does_not_replay_its_first_random_numbers(tmp_path, monkeypatch):
    import vec.damped as damped
    seeds, real = [], torch.manual_seed
    monkeypatch.setattr(damped.torch, 'manual_seed', lambda s: (seeds.append(s), real(s))[1])
    base = ['--out', str(tmp_path), '--channels', '8', '--blocks', '1', '--envs', '4', '--steps', '4', '--minibatch', '4',
            '--bank-size', '20', '--device', 'cpu', '--hours', '1', '--filter-q', '0', '--filter-min', '0', '--seed', '9']
    main(base + ['--max-iters', '1'])
    first = seeds[-1]
    main(base + ['--max-iters', '2'])
    assert first == 9 and seeds[-1] != first
