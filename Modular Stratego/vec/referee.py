"""
A text referee: a person or a language model plays the network from a terminal.

    python -m vec.referee serve --net ../runs/damped_1/net_final.pt --setups ../runs/damped_1/setups.pt --out ../runs/referee
    python -m vec.referee new     GAME --players NAME[,NAME] --setup FILE     (4 lines of 10, front row first)
    python -m vec.referee show    GAME
    python -m vec.referee move    GAME D4D5 [E4E5 ...] [--why TEXT]           (one player)
    python -m vec.referee propose GAME D4D5 [E4E5 ...] --me NAME --why TEXT   (two players, one side)
    python -m vec.referee wait    GAME --me NAME
    python -m vec.referee resign  GAME

The player is Red, at the bottom, and is told what a person at the board sees: its own pieces, the enemy squares,
the ranks battles have revealed, which pieces have moved and how many of each rank are still hidden. The hidden
ranks stay in the server's memory until the game is over; then OUT/GAME.json is written, a replay for
web/replay.html. The network plays as web/play.html does with its default settings: a learned setup, the mirror
average, the safety filter, and its policy sharpened to temperature 1/2 among moves of at least 3%.

A list of moves is a plan. It is played move by move and stops at the first battle, at an enemy piece arriving next
to one of the player's, at an illegal move, and before a later move that attacks or ends beside an enemy piece.

Two players of one side propose without seeing each other's proposal. If the first moves agree, the common part of
the two plans is played. If not, both read the other's reasons and propose again; if they still differ, one of them
has the casting vote, which alternates.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

import torch

from vec.arena import END_NAMES
from vec.engine import INITIAL_COUNTS, LAKES, VecStratego

PORT = 8771
FLOOR, SHARPEN = 0.03, 2.0                       # play.html: moves of at least 3%, probabilities squared
SYMBOLS = ['.', 'F', 'S', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'B']   # by rank value; numbers beat lower ones
NAMES = ['', 'Flag', 'Spy', 'Scout 2', 'Miner 3', 'Sergeant 4', 'Lieutenant 5', 'Captain 6', 'Major 7', 'Colonel 8',
         'General 9', 'Marshal 10', 'Bomb']
LAKE_SQUARES = {r * 10 + c for r, c in LAKES}
ALONE = 'the player'


def square_name(sq: int) -> str:
    return 'ABCDEFGHIJ'[sq % 10] + str(10 - sq // 10)


def parse_square(s: str) -> int:
    col, row = 'ABCDEFGHIJ'.find(s[:1].upper()), s[1:]
    if len(s) < 2 or col < 0 or not row.isdigit() or not 1 <= int(row) <= 10:
        raise ValueError(f'bad square {s!r}')
    return (10 - int(row)) * 10 + col


def parse_move(s: str):
    s = s.replace('-', '').replace('x', '').strip()
    cut = next((i for i in range(1, len(s)) if s[i].isalpha()), None)
    if cut is None:
        raise ValueError(f'bad move {s!r}: write it like D4D5')
    return parse_square(s[:cut]), parse_square(s[cut:])


def parse_setup(text: str) -> List[int]:
    cells = text.upper().split()
    bad = [c for c in cells if c not in SYMBOLS[1:]]
    if bad:
        raise ValueError(f'unknown pieces {bad}; use {" ".join(SYMBOLS[1:])}')
    ranks = [SYMBOLS.index(c) for c in cells]
    counts = [ranks.count(r) for r in range(13)]
    if counts != INITIAL_COUNTS:
        wrong = [f'{NAMES[r]}: {counts[r]} instead of {INITIAL_COUNTS[r]}' for r in range(1, 13) if counts[r] != INITIAL_COUNTS[r]]
        raise ValueError('wrong pieces: ' + ', '.join(wrong))
    return ranks


class NetworkPlayer:
    def __init__(self, net, setups: torch.Tensor, seed: Optional[int] = None):
        self.net, self.setups = net, setups
        self.rng = random.Random(seed)

    def setup(self) -> torch.Tensor:
        return self.setups[self.rng.randrange(self.setups.size(0))].long().cpu()

    @torch.no_grad()
    def choose(self, env: VecStratego) -> Dict:
        from vec.net import masked_logits
        from vec.safety import safe_mask_for_env
        obs, _ = env.observe()
        logits, value = self.net(obs.contiguous(memory_format=torch.channels_last))
        p = torch.softmax(masked_logits(logits.float(), safe_mask_for_env(env)), 1)[0].cpu()
        w = torch.where(p >= FLOOR, p ** SHARPEN, torch.zeros_like(p))
        if float(w.sum()) <= 0:
            w = p
        a = self.rng.choices(range(p.numel()), weights=w.tolist())[0]
        top = p.topk(5)
        return {'action': a, 'prob': float(p[a]), 'value': float(value.reshape(-1)[0]),
                'top5': [(int(i), float(v)) for v, i in zip(top.values, top.indices) if v > 0]}


class Game:
    """One game; Red (+1) is the player, Blue (-1) the network. Squares are absolute, Red at the bottom, which
    is the engine's frame whenever Red is to move."""

    def __init__(self, name: str, players: List[str], setup: List[int], bot: NetworkPlayer, device, start: Optional[int] = None):
        self.name, self.players, self.bot = name, players, bot
        self.env = VecStratego(1, device)
        self.start = start or bot.rng.choice((1, -1))
        blue = bot.setup()
        red = torch.tensor(setup)
        first, second = (red, blue) if self.start == 1 else (blue, red)
        self.env.reset(torch.tensor([0], device=self.env.device), first[None], second[None],
                       torch.tensor([self.start], device=self.env.device))
        self.setups = {'red': red.tolist(), 'blue': blue.flip(0).tolist()}
        self.plies, self.news, self.talk = [], [], []
        self.resigned = False
        self.lost = {1: [0] * 13, -1: [0] * 13}
        self.round, self.turn, self.proposals, self.first_round, self.casting = 1, 0, {}, {}, 0
        self.lock = threading.RLock()
        if self.start == -1:
            self._bot_moves()

    # ------------------------------------------------------------------ play
    @property
    def over(self) -> bool:
        return self.resigned or bool(self.env.done[0])

    def _play(self, action: int, meta: Optional[Dict] = None) -> Optional[Dict]:
        """One ply. Returns the battle, if there was one."""
        e, side = self.env, int(self.env.side[0])
        s, d = int(e.t.act_from[action]), int(e.t.act_to[action])
        ab = lambda q: q if side == 1 else 99 - q
        att, dfn = int(e.own[0, s]), int(e.opp[0, d])
        drev, arev = bool(e.opp_rev[0, d]), bool(e.own_rev[0, s])
        battle = None
        if dfn:
            res = int(e.t.battle[att, dfn])
            battle = {'attacker': att, 'defender': dfn, 'result': res, 'defender_was_revealed': drev, 'attacker_was_revealed': arev,
                      'reveals': [{'sq': ab(d), 'side': side if res == 1 else -side, 'rank': att if res == 1 else dfn}] if res else []}
            if res <= 0:
                self.lost[side][att] += 1
            if res >= 0:
                self.lost[-side][dfn] += 1
        sure = bool(battle and drev and battle['result'] == -1)
        move = lambda a: [ab(int(e.t.act_from[a])), ab(int(e.t.act_to[a]))]
        self.plies.append({
            'ply': len(self.plies), 'side': side, 'move': [ab(s), ab(d)], 'piece': att, 'battle': battle,
            'top5': [{'move': move(a), 'prob': round(p, 4)} for a, p in meta['top5']] if meta else None,
            'played_prob': round(meta['prob'], 4) if meta else None, 'value': round(meta['value'], 4) if meta else None,
            'belief': None, 'sure_loss': sure, 'sure_loss_non_scout': sure and SYMBOLS[att] != '2'})
        who = 'You' if side == 1 else 'Enemy'
        text = f'{who}: {square_name(ab(s))}{square_name(ab(d))}'
        if battle:
            end = {1: 'the attacker wins', -1: 'the defender wins', 0: 'both are lost'}[battle['result']]
            text += f' BATTLE {NAMES[att]} attacks {NAMES[dfn]}: {end}'
        self.news.append(text)
        e.step(torch.tensor([action], device=e.device))
        return battle

    def _bot_moves(self) -> bool:
        """The network's ply. True if a plan of the player should stop here."""
        meta = self.bot.choose(self.env)
        battle = self._play(meta['action'], meta)
        if battle or self.over:
            return True
        d = self.plies[-1]['move'][1]
        own = self.env.own[0]
        return any(0 <= q < 100 and int(own[q]) for q in self._neighbours(d))

    def _contact(self, action: int) -> bool:
        """The player's move attacks, or ends beside an enemy piece that is not a known Bomb."""
        e, d = self.env, int(self.env.t.act_to[action])
        enemy = lambda q: int(e.opp[0, q]) > 0 and not (bool(e.opp_rev[0, q]) and SYMBOLS[int(e.opp[0, q])] == 'B')
        return int(e.opp[0, d]) > 0 or any(enemy(q) for q in self._neighbours(d))

    @staticmethod
    def _neighbours(q: int) -> List[int]:
        r, c = divmod(q, 10)
        return [rr * 10 + cc for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= rr < 10 and 0 <= cc < 10]

    def action(self, move: str) -> int:
        s, d = parse_move(move)
        a = int(self.env.t.pair_to_action[s, d])
        if a < 0 or not bool(self.env.legal[0, a]):
            piece = int(self.env.own[0, s])
            raise ValueError(f'illegal move {move}: ' + (f'{square_name(s)} holds your {NAMES[piece]}' if piece else f'you have no piece on {square_name(s)}'))
        return a

    def plan(self, moves: List[str]) -> None:
        if self.over:
            raise ValueError('the game is over')
        if not moves:
            raise ValueError('no move given')
        self.action(moves[0])                       # an illegal first move is the caller's error
        self.news = []
        for i, m in enumerate(moves):
            try:
                a = self.action(m)
            except ValueError as e:
                self.news.append(f'plan stopped: {e}')
                return
            if i and self._contact(a):
                self.news.append(f'plan stopped before {m}: it ends next to an enemy piece or attacks one')
                return
            battle = self._play(a)
            stop = self.over or self._bot_moves()
            if (battle or stop) and i + 1 < len(moves):
                self.news.append(f'plan stopped before {moves[i + 1]}')
            if battle or stop:
                return

    # ------------------------------------------------------------------ two players
    def propose(self, who: str, moves: List[str], why: str) -> None:
        if who not in self.players:
            raise ValueError(f'unknown player {who}; players: {self.players}')
        if self.over:
            raise ValueError('the game is over')
        if who in self.proposals:
            raise ValueError('you have already proposed in this round; use wait')
        if not moves:
            raise ValueError('no move given')
        self.action(moves[0])
        self.proposals[who] = {'moves': [m.upper().replace('-', '') for m in moves], 'why': why}
        if len(self.proposals) < len(self.players):
            return
        given = [self.proposals[p] for p in self.players]
        agreed = 0
        for pair in zip(*(g['moves'] for g in given)):
            if len({parse_move(m) for m in pair}) > 1:
                break
            agreed += 1
        entry = {'turn': self.turn, 'ply': len(self.plies), 'round': self.round, 'proposals': dict(self.proposals)}
        self.talk.append(entry)
        if agreed:
            entry['decision'] = f'agreed on {" ".join(given[0]["moves"][:agreed])}'
            play = given[0]['moves'][:agreed]
        elif self.round == 1:
            entry['decision'] = 'different first moves: read the reasons and propose again'
            self.first_round, self.proposals, self.round = self.proposals, {}, 2
            return
        else:
            chooser = self.players[self.casting % len(self.players)]
            self.casting += 1
            play = self.proposals[chooser]['moves'][:1]
            entry['decision'] = f'still different: casting vote of {chooser}, {play[0]}'
        self.proposals, self.first_round, self.round = {}, {}, 1
        self.turn += 1
        self.plan(play)

    # ------------------------------------------------------------------ what the player sees
    def view(self) -> str:
        e = self.env
        out = list(self.news)
        if self.talk:
            last = self.talk[-1]
            said = [f'  {p}: {" ".join(x["moves"])} -- {x["why"]}' for p, x in last['proposals'].items()]
            out = [f'[consultation, round {last["round"]}] {last["decision"]}'] + said + out
        if self.over:
            return '\n'.join(out + [self.result()])
        # Red is to move whenever this is called, so own = Red in the absolute frame
        own, opp, oprev = e.own[0].tolist(), e.opp[0].tolist(), e.opp_rev[0].tolist()
        orev, omov, olong = e.own_rev[0].tolist(), e.opp_mov[0].tolist(), e.opp_long[0].tolist()

        def enemy(q):
            return '[' + (SYMBOLS[opp[q]] if oprev[q] else '2' if olong[q] else 'm' if omov[q] else '?') + ']'

        def cell(q):
            if q in LAKE_SQUARES:
                return '~~'
            return enemy(q) if opp[q] else SYMBOLS[own[q]] + ('*' if orev[q] else '') if own[q] else '.'
        out.append(f'Ply {int(e.ply[0])}, {int(e.nb[0])} plies since the last battle (200 is a draw). You are at the bottom.')
        head = '     ' + ''.join(f'{c:^5}' for c in 'ABCDEFGHIJ')
        out.append(head)
        out += [f'{10 - r:>3}  ' + ''.join(f'{cell(r * 10 + c):^5}' for c in range(10)) + f' {10 - r}' for r in range(10)]
        out.append(head)
        hidden = [INITIAL_COUNTS[r] - self.lost[-1][r] - sum(1 for q in range(100) if opp[q] == r and oprev[q]) for r in range(13)]
        left = lambda counts: ', '.join(f'{NAMES[r]} x{counts[r]}' for r in range(12, 0, -1) if counts[r]) or 'none'
        out.append('Enemy ranks still hidden: ' + left(hidden))
        out.append('Your losses: ' + left(self.lost[1]))
        attacks = [int(a) for a in e.legal[0].nonzero().flatten() if opp[int(e.t.act_to[a])]]
        say = lambda s, d: f'{square_name(s)}{square_name(d)} ({SYMBOLS[own[s]]} on {enemy(d)})'
        out.append('Attacks you can make: ' + (', '.join(say(int(e.t.act_from[a]), int(e.t.act_to[a])) for a in attacks) or 'none'))
        return '\n'.join(out)

    def result(self) -> str:
        w = 0 if not self.over else -1 if self.resigned else int(self.env.winner[0])
        how = 'resignation' if self.resigned else END_NAMES.get(int(self.env.end_type[0]), '?')
        return f'GAME OVER after {len(self.plies)} plies: ' + {1: 'YOU WIN', -1: 'THE NETWORK WINS', 0: 'DRAW'}[w] + f' ({how})'

    def replay(self) -> Dict:
        bad = [p['ply'] for p in self.plies if p['side'] == -1 and p['sure_loss']]
        bad_ns = [p['ply'] for p in self.plies if p['side'] == -1 and p['sure_loss_non_scout']]
        end = 'resigned' if self.resigned else END_NAMES.get(int(self.env.end_type[0]), 'in_progress')
        return {'schema_version': 1, 'setups': self.setups, 'plies': self.plies, 'consultation': self.talk, 'meta': {
            'source': 'vec.referee', 'created_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'model': 'network', 'opponent': ' + '.join(self.players), 'red': ' + '.join(self.players), 'blue': 'network',
            'net_side': -1, 'starting_side': self.start, 'temperature': 0.5, 'seed': None, 'max_plies': self.env.max_plies,
            'no_battle_plies': self.env.no_battle_plies, 'winner': -1 if self.resigned else int(self.env.winner[0]), 'end_type': end,
            'num_plies': len(self.plies), 'blunders': {'sure_loss_total': len(bad), 'sure_loss_non_scout': len(bad_ns),
                                                       'sure_loss_plies': bad_ns, 'sure_loss_all_plies': bad}}}


class Referee:
    def __init__(self, bot: NetworkPlayer, out: str, device):
        self.bot, self.out, self.device, self.games = bot, out, device, {}
        self.lock = threading.Lock()                # one network, one game step at a time
        os.makedirs(out, exist_ok=True)

    def handle(self, cmd: str, r: Dict) -> Dict:
        with self.lock:
            name = r['game']
            if not name.replace('_', '').replace('-', '').isalnum():
                raise ValueError('game names are letters, digits, - and _')
            if cmd == 'new':
                if name in self.games or os.path.exists(os.path.join(self.out, name + '.json')):
                    raise ValueError(f'game {name} exists')
                self.games[name] = Game(name, r['players'], parse_setup(r['setup']), self.bot, self.device)
            if name not in self.games:
                raise ValueError(f'no game {name}')
            g = self.games[name]
            was_over = g.over
            if cmd == 'move':
                if len(g.players) > 1:
                    raise ValueError('this game has two players: use propose')
                g.plan(r['moves'])
                if r.get('why'):
                    g.talk.append({'ply': len(g.plies), 'proposals': {g.players[0]: {'moves': r['moves'], 'why': r['why']}},
                                   'round': 1, 'turn': g.turn, 'decision': 'played'})
            elif cmd == 'propose':
                g.propose(r['me'], r['moves'], r.get('why') or '')
            elif cmd == 'resign':
                if len(g.players) > 1 or g.over:
                    raise ValueError('not possible in this game')
                g.resigned = True
            if g.over and not was_over:
                with open(os.path.join(self.out, name + '.json'), 'w', encoding='utf-8') as f:
                    json.dump(g.replay(), f)
            who = r.get('me')
            waiting = len(g.players) > 1 and who in g.proposals
            solo_talk, g.talk = g.talk, g.talk if len(g.players) > 1 else []
            text = 'waiting for the other player' if waiting else g.view()
            g.talk = solo_talk
            return {'text': text, 'waiting': waiting, 'over': g.over}


def serve(args) -> None:
    from vec.symmetry import load_player
    dev = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    ref = Referee(NetworkPlayer(load_player('mirror:' + args.net, dev), torch.load(args.setups, weights_only=True)), args.out, dev)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                if self.headers.get('Host') != f'127.0.0.1:{args.port}' or self.headers.get('Origin'):
                    raise ValueError('local command-line clients only')
                body = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 100000)))
                out, code = ref.handle(self.path.strip('/'), body), 200
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                out, code = {'error': str(e)}, 400
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *a):
            pass
    print(f'referee on 127.0.0.1:{args.port} ({dev})', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


def call(port: int, cmd: str, **body) -> Dict:
    req = urllib.request.Request(f'http://127.0.0.1:{port}/{cmd}', json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit('ERROR: ' + json.loads(e.read())['error'])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('serve', 'new', 'show', 'move', 'propose', 'wait', 'resign'))
    ap.add_argument('game', nargs='?')
    ap.add_argument('moves', nargs='*')
    ap.add_argument('--net')
    ap.add_argument('--setups')
    ap.add_argument('--out', default='../runs/referee')
    ap.add_argument('--device')
    ap.add_argument('--port', type=int, default=PORT)
    ap.add_argument('--players', default=ALONE)
    ap.add_argument('--setup')
    ap.add_argument('--me')
    ap.add_argument('--why', default='')
    ap.add_argument('--patience', type=float, default=90, help='seconds to wait for the other player')
    args = ap.parse_intermixed_args(argv)
    if args.command == 'serve':
        return serve(args)
    body = {'game': args.game, 'moves': args.moves, 'why': args.why, 'me': args.me}
    if args.command == 'new':
        with open(args.setup, encoding='utf-8') as f:
            body.update(players=args.players.split(','), setup=f.read())
    r = call(args.port, 'show' if args.command == 'wait' else args.command, **body)
    end = time.time() + args.patience
    while r['waiting'] and time.time() < end:
        time.sleep(1)
        r = call(args.port, 'show', game=args.game, me=args.me)
    print(r['text'] + (' (run wait again)' if r['waiting'] else ''))


if __name__ == '__main__':
    main()
