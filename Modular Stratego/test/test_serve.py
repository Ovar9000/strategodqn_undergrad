"""Tests for the local player server's position reader (vec/serve.py)."""
import pytest
import torch

from vec.arena import deal
from vec.engine import NUM_SQUARES, VecStratego
from vec.net import PolicyValueNet, save
from vec.serve import HIDDEN, Player, env_from_view
from vec.setups import diverse_setup_bank

DEV = torch.device('cpu')


def view_of(env, g):
    hidden = (env.opp[g] > 0) & ~env.opp_rev[g]
    pool = [int(((env.opp[g] == r) & hidden).sum()) for r in range(1, 13)]
    v = {f: getattr(env, f)[g].long().tolist() for f in ('own', 'own_rev', 'own_mov', 'own_long', 'opp_mov', 'opp_long',
                                                          'last', 'own_hist', 'opp_hist')}
    v['opp'] = torch.where(hidden, HIDDEN, env.opp[g]).tolist()
    v.update(pool=pool, clock=[int(env.ply[g]), int(env.nb[g])])
    return v


def _played(n=4, plies=70):
    torch.manual_seed(1)
    env = VecStratego(n, DEV)
    bank = diverse_setup_bank(20, seed=4)
    deal(env, torch.arange(n), bank)
    for _ in range(plies):
        env.step(torch.multinomial(env.legal.float(), 1).squeeze(1))
        deal(env, env.done.nonzero().flatten(), bank)
    return env


def test_view_round_trip_gives_the_same_observation_and_moves():
    env = _played()
    for g in range(env.n):
        e = env_from_view(view_of(env, g), DEV)
        assert torch.equal(e.observe()[0][0], env.observe(torch.tensor([g]))[0][0])
        assert torch.equal(e.legal[0], env.legal[g])


def test_bad_views_are_refused():
    env = _played(1)
    good = view_of(env, 0)
    for change in ({'own': [0] * 99}, {'pool': [0] * 12}, {'opp': [14] * NUM_SQUARES}, {'last': ['x'] * 4}):
        with pytest.raises(ValueError):
            env_from_view({**good, **change}, DEV)


def test_player_answers_with_a_legal_move(tmp_path, monkeypatch):
    import vec.serve as serve
    monkeypatch.setitem(serve.LEVELS, 'quick', dict(rollouts=20, depth=2))
    path = tmp_path / 'net.pt'
    save(PolicyValueNet(channels=8, blocks=1), str(path))
    p = Player(str(path), None, DEV)
    env = _played(1)
    r = p.move({'view': view_of(env, 0), 'level': 'quick'})
    assert bool(env.legal[0, r['action']])
    assert abs(sum(m['prob'] for m in r['moves']) - 1) < 1e-4
    with pytest.raises(ValueError):
        p.move({'view': view_of(env, 0), 'level': 'nope'})


def test_server_hands_out_its_setups_and_refuses_other_hosts(tmp_path):
    import http.client
    import json
    import threading
    from functools import partial
    from http.server import ThreadingHTTPServer
    from vec.serve import Handler
    path, bank = tmp_path / 'net.pt', tmp_path / 'setups.pt'
    save(PolicyValueNet(channels=8, blocks=1), str(path))
    torch.save(diverse_setup_bank(20, seed=2)[:3].to(torch.uint8), bank)
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, player=Player(str(path), str(bank), DEV)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def ask(method, url, body=None, **headers):
        c = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
        c.request(method, url, body=body, headers=headers)
        r = c.getresponse()
        return r.status, r.read()
    try:
        status, body = ask('GET', '/setups.json')
        assert status == 200 and json.loads(body) == diverse_setup_bank(20, seed=2)[:3].tolist()
        assert ask('GET', '/api/info')[0] == 200
        evil = f'evil.example:{port}'
        assert ask('GET', '/api/info', Host=evil)[0] == 403
        assert ask('POST', '/api/move', body='{}', Host=evil, Origin=f'http://{evil}')[0] == 403
        assert ask('POST', '/api/move', body='{}', Origin='http://other.example')[0] == 403
        assert ask('POST', '/api/move', body='{}', Origin=f'http://127.0.0.1:{port}')[0] == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
