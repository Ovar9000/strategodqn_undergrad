"""
The browser player with play-time search, on this computer only.

    python -m vec.serve --net ../runs/<run>/net_final.pt [--setups ../runs/<run>/setups.pt]

then open http://127.0.0.1:8770/play.html . The page notices the server and lets the bot think with
vec/search.py on the GPU; without the server it falls back to the ONNX network in the browser. The
page also gets the learned setups (--setups) from the server as setups.json. It sends only the bot's own view of the board (hidden pieces as "hidden", plus the public count of
which ranks are still hidden), so the search cannot see the human's pieces.
"""
import argparse
import json
import os
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional

import torch

from vec.engine import BOMB, FLAG, INITIAL_COUNTS, NUM_SQUARES, SCOUT, VecStratego
from vec.net import load
from vec.search import SearchConfig, SearchPolicy

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'web')
HIDDEN = 13
LEVELS = {'quick': dict(rollouts=200, depth=10), 'strong': dict(rollouts=600, depth=20),
          'max': dict(rollouts=1000, depth=40)}


def env_from_view(view: Dict, device) -> VecStratego:
    """A one-game environment from the mover's canonical view. Raises ValueError on malformed input.
    Hidden enemy squares get the public pool of hidden ranks in an arbitrary order: the search only
    uses how many of each rank are hidden, never which square holds which."""
    def grid(name, lo, hi):
        x = view[name]
        if not (isinstance(x, list) and len(x) == NUM_SQUARES and all(isinstance(v, int) and lo <= v <= hi for v in x)):
            raise ValueError(f'bad field {name}')
        return torch.tensor(x, dtype=torch.long, device=device)

    def ints(name, n, lo, hi):
        x = view[name]
        if not (isinstance(x, list) and len(x) == n and all(isinstance(v, int) and lo <= v <= hi for v in x)):
            raise ValueError(f'bad field {name}')
        return x

    own, opp = grid('own', 0, 12), grid('opp', 0, HIDDEN)
    pool = ints('pool', 12, 0, 8)
    if any(p > INITIAL_COUNTS[i + 1] for i, p in enumerate(pool)) or sum(pool) != int((opp == HIDDEN).sum()):
        raise ValueError('the pool does not match the hidden squares')
    env = VecStratego(1, device)
    ranks = torch.tensor([r + 1 for r, c in enumerate(pool) for _ in range(c)], dtype=torch.long, device=device)
    hidden = opp == HIDDEN
    filled = opp.clone()
    filled[hidden] = ranks
    env.own[0], env.opp[0] = own, filled
    env.opp_rev[0] = (opp > 0) & ~hidden
    for f in ('own_rev', 'own_mov', 'own_long', 'opp_mov', 'opp_long'):
        getattr(env, f)[0] = grid(f, 0, 1).bool()
    env.ply[0], env.nb[0] = ints('clock', 2, 0, 100000)
    env.last[0] = torch.tensor(ints('last', 4, 0, 100), device=device)
    env.own_hist[0] = torch.tensor(ints('own_hist', 4, 0, 100), device=device)
    env.opp_hist[0] = torch.tensor(ints('opp_hist', 4, 0, 100), device=device)
    moved = hidden & (env.opp_mov[0] | env.opp_long[0])
    if int((hidden & env.opp_long[0]).sum()) > pool[SCOUT - 1] or int(moved.sum()) > sum(pool) - pool[FLAG - 1] - pool[BOMB - 1]:
        raise ValueError('more moved pieces than the pool allows')
    env.done[0] = False
    env.legal = env._legal_mask(env.own, env.opp, env.own_hist)
    if not bool(env.legal.any()):
        raise ValueError('no legal move')
    return env


class Player:
    def __init__(self, net_path: str, setups_path: Optional[str], device):
        self.device, self.name = device, os.path.basename(os.path.dirname(os.path.abspath(net_path)))
        self.net = load(net_path, device).eval()
        self.setups = torch.load(setups_path, weights_only=True).long() if setups_path else None
        self.lock = threading.Lock()

    def info(self) -> Dict:
        return {'name': self.name, 'device': str(self.device), 'levels': list(LEVELS), 'setups': self.setups is not None}

    def move(self, req: Dict) -> Dict:
        level = req.get('level', 'quick')
        if level not in LEVELS:
            raise ValueError('unknown level')
        env = env_from_view(req['view'], self.device)
        t0 = time.time()
        with self.lock:
            pol = SearchPolicy(self.net, SearchConfig(**LEVELS[level]), temperature=1.0 if req.get('varied', True) else 0.0,
                               safe=bool(req.get('safe', True)))
            action = int(pol.act(env)[0])
        d = {k: v[0].tolist() for k, v in pol.last.items() if k != 'value'}
        moves = [{'action': a, 'prior': p, 'q': q, 'se': s, 'prob': z}
                 for a, p, q, s, z, c in zip(d['actions'], d['prior'], d['q'], d['se'], d['post'], d['cand']) if c]
        moves.sort(key=lambda m: -m['prob'])
        return {'action': action, 'moves': moves, 'value': float(pol.last['value'][0]), 'seconds': time.time() - t0}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, player: Player = None, **k):
        self.player = player
        super().__init__(*a, directory=WEB_DIR, **k)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self) -> bool:
        """Only this computer's own names: a site that points its DNS name at 127.0.0.1 is refused."""
        port = self.server.server_address[1]
        return self.headers.get('Host') in (f'127.0.0.1:{port}', f'localhost:{port}')

    def do_GET(self):
        if self.path == '/api/info':
            return self._json(self.player.info()) if self._host_ok() else self._json({'error': 'unknown host'}, 403)
        if self.path == '/setups.json' and self.player.setups is not None:
            return self._json(self.player.setups.tolist()) if self._host_ok() else self._json({'error': 'unknown host'}, 403)
        return super().do_GET()

    def do_POST(self):
        if self.path != '/api/move':
            return self._json({'error': 'not found'}, 404)
        # a page on another site must not be able to use this server
        origin = self.headers.get('Origin')
        if not self._host_ok() or (origin and origin.split('//')[-1] != self.headers.get('Host')):
            return self._json({'error': 'cross-origin request refused'}, 403)
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n <= 20000:
                raise ValueError('bad request size')
            return self._json(self.player.move(json.loads(self.rfile.read(n))))
        except (ValueError, KeyError, TypeError) as e:
            return self._json({'error': str(e)}, 400)

    def log_message(self, fmt, *args):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--net', required=True)
    ap.add_argument('--setups', default=None)
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--device', default=None)
    args = ap.parse_args(argv)
    dev = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    player = Player(args.net, args.setups, dev)
    httpd = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, player=player))
    print(f'playing {player.name} on {dev}: http://127.0.0.1:{args.port}/play.html', flush=True)
    httpd.serve_forever()


if __name__ == '__main__':
    main()
