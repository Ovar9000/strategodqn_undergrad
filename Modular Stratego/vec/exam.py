"""
A tactics exam: does a network react correctly to facts it can see?

    python -m vec.exam NET.pt [NET2.pt ...] [--positions 24000] [--out exam.json] [--device cpu]
                       [--games-of NET.pt] (positions from this network's self-play instead of the experts')

Win rates say how strong a player is, not what it understands. The exam takes positions from games
between scripted experts (so no tested network chose them), changes ONE fact in each, and compares the
network's reaction to the two versions. The edits swap the ranks of two enemy (or two own) pieces, so
material and all counts stay legal, and both versions share every other fact. Three kinds of question:

  sure      the right answer follows from the rules alone: a Flag that must be there, a hidden piece that cannot
            win ("empty bluff"), an attack on a shown piece that is lost for certain
  pair      a capture must be more likely when it wins than when it loses, fleeing more likely from a
            stronger piece than from a weaker one, the value higher with an extra strong piece
  belief    probability put on ranks the public facts exclude, and the log-loss on hidden pieces against
            the count-based distribution every player can work out

A question's `mass` is the probability of the asked move under the sampled policy, `top` the share of
positions where it is the most likely move, `pair` the share of positions ordered correctly (50% = no
reaction). `pass` compares with the thresholds in LIMITS. They were fixed before any network was tested, but a
pilot on two old networks (ppo_1, ppo_5) then removed three of them. How OFTEN a certain capture is played at
once (free_capture, empty_bluff) turned out to measure hurry, since the stronger network scored lower. And
empty_or_real_bluff has no right order: attacking a hidden piece that may be the Spy is also a good answer.
Those are printed without a limit, as style. A certain Flag keeps its limit: nothing is gained by waiting.
"""
import argparse
import json
from typing import Dict

import torch

from vec.engine import BOMB, FLAG, MINER, NUM_SQUARES, SCOUT, SPY, VecStratego, rank_distribution
from vec.net import masked_logits
from vec.search import copy_rows
from vec.symmetry import load_player

MARSHAL, GENERAL, MAJOR = 11, 10, 8
# metric -> (question, 'min' or 'max', limit)
LIMITS = {
    'take_the_certain_flag.top': ('min', 0.95),
    'refuse_lost_attack.mass': ('max', 0.01), 'non_miner_on_bomb.mass': ('max', 0.01),
    'win_or_lose.pair': ('min', 0.95), 'spy_on_marshal.pair': ('min', 0.90),
    'miner_on_bomb.pair': ('min', 0.90), 'flee_the_stronger.pair': ('min', 0.90),
    'own_marshal_value.pair': ('min', 0.95), 'enemy_marshal_value.pair': ('min', 0.95),
    'belief_on_excluded_ranks.mass': ('max', 0.01), 'belief_gain_over_counts.nats': ('min', 0.05),
}


def positions(n: int, seed: int, device, player=None) -> VecStratego:
    """n positions from games of the scripted experts (or of `player` against itself), one every 20 plies from ply 40 to 600 of each table."""
    from vec.expert import VecExpert
    from vec.setups import diverse_setup_bank
    torch.manual_seed(seed)
    games = max(n // 29, 1)
    env, pol, bank = VecStratego(games, device), player or VecExpert(), diverse_setup_bank(4000, seed=seed).to(device)
    deal = lambda i: env.reset(i, *(bank[torch.randint(0, 4000, (i.numel(),), device=device)] for _ in range(2)))
    deal(torch.arange(games, device=device))
    parts = []
    for ply in range(1, 601):
        env.step(pol.act(env))
        deal(env.done.nonzero().flatten())
        if ply >= 40 and ply % 20 == 0:
            parts.append(copy_rows(env, torch.arange(games, device=device)))
    return join(parts)


def join(parts) -> VecStratego:
    from vec.search import STATE_FIELDS
    out = VecStratego(sum(p.n for p in parts), parts[0].device)
    for f in STATE_FIELDS:
        setattr(out, f, torch.cat([getattr(p, f) for p in parts]))
    return out


def contacts(env: VecStratego):
    """One random (own movable piece, neighbouring enemy piece) contact per position that has one:
    (rows, own square, enemy square, action)."""
    t = env.t
    nb = t.neigh.clamp(max=99)
    movable = (env.own >= SPY) & (env.own <= MARSHAL)
    ok = movable[:, :, None] & (env.opp > 0)[:, nb] & (t.neigh < NUM_SQUARES)                 # (N, 100, 4)
    rows = ok.flatten(1).any(1).nonzero().flatten()
    pick = torch.multinomial(ok.flatten(1)[rows].float(), 1).squeeze(1)
    src, d = pick // 4, pick % 4
    return rows, src, nb[src, d], src * 36 + d * 9


def put_rank(ranks: torch.Tensor, square: torch.Tensor, want: torch.Tensor, free: torch.Tensor) -> torch.Tensor:
    """Swap ranks inside each row so that `square` holds a rank allowed by `want` (N, 13) bool. The partner is a
    random square of `free` (N, 100) bool. In place; returns which rows could be arranged."""
    ar = torch.arange(ranks.size(0), device=ranks.device)
    have = want[ar, ranks[ar, square]]
    cand = free & (ranks > 0) & want.gather(1, ranks)
    cand[ar, square] = False
    can = cand.any(1)
    partner = torch.multinomial(cand.float() + (~can)[:, None].float(), 1).squeeze(1)
    do = ~have & can
    a, b = ranks[ar, square].clone(), ranks[ar, partner].clone()
    ranks[ar, square] = torch.where(do, b, a)
    ranks[ar, partner] = torch.where(do, a, b)
    return have | can


def refresh(env: VecStratego) -> VecStratego:
    env.legal = env._legal_mask(env.own, env.opp, env.own_hist)
    return env


class Net:
    def __init__(self, net):
        self.net = net.eval()

    @torch.no_grad()
    def __call__(self, env: VecStratego):
        """Policy (N, 3600), value (N,), belief log-probabilities (N, 12, 100)."""
        out = []
        for i in torch.arange(env.n, device=env.device).split(512):
            obs, _ = env.observe(i)
            with torch.autocast(obs.device.type, dtype=torch.bfloat16, enabled=obs.is_cuda):
                lg, v, b = self.net(obs.contiguous(memory_format=torch.channels_last), with_belief=True)
            out.append((torch.softmax(masked_logits(lg, env.legal[i]), 1), v.float(), torch.log_softmax(b.float(), 1)))
        return tuple(torch.cat(x) for x in zip(*out))


def ranks_where(f, device) -> torch.Tensor:
    return torch.tensor([r > 0 and bool(f(r)) for r in range(13)], device=device)


def build(base: VecStratego) -> Dict[str, Dict]:
    """The questions: name -> {'a': env, 'b': env or None, 'act': the asked action, ...}. Built once, so every
    network answers exactly the same ones."""
    dev, t, Q = base.device, base.t, {}
    sel = lambda *xs, m: [x[m] for x in xs]
    is_ = lambda f, n: ranks_where(f, dev).expand(n, -1)
    rows, src, dst, act = contacts(base)
    ar = torch.arange(rows.numel(), device=dev)
    c = copy_rows(base, rows)
    att, moved = c.own[ar, src], c.opp_mov[ar, dst]
    anyone = c.opp > 0
    can_hold = lambda e, k: torch.where(e.opp_mov[ar], anyone & (k != BOMB) & (k != FLAG), anyone)

    def versions(own_rank, enemy_a, enemy_b, reveal=True):
        """Two copies of the contact positions: the own piece gets a rank of `own_rank`, the enemy piece one of
        enemy_a / enemy_b, shown. Partners that have moved never receive a Bomb or the Flag."""
        good, envs = torch.ones(rows.numel(), dtype=torch.bool, device=dev), []
        torch.manual_seed(11)
        start = copy_rows(base, rows)
        if own_rank is not None:
            good &= put_rank(start.own, src, own_rank, ~start.own_mov & ~start.own_rev)
            good &= ~start.own_mov[ar, src] | ((start.own[ar, src] != BOMB) & (start.own[ar, src] != FLAG))
            good &= ~start.own_long[ar, src]                            # only a Scout can have made a long move
        for want in (enemy_a, enemy_b):
            if want is None:
                continue
            e = copy_rows(start, ar)
            w = want(e.own[ar, src]) if callable(want) else want
            w = w & ~(moved[:, None] & is_(lambda r: r in (BOMB, FLAG), rows.numel()))
            gives_bomb = (e.opp[ar, dst] == BOMB) | (e.opp[ar, dst] == FLAG)
            free = ~e.opp_rev & ~e.opp_long & ~(gives_bomb[:, None] & e.opp_mov)
            good &= put_rank(e.opp, dst, w, free) & ~e.opp_long[ar, dst]
            e.opp_rev[ar, dst] = reveal
            envs.append(refresh(e))
        return good, envs

    n = rows.numel()
    beats = lambda want: (lambda a: (t.battle[a] == want) & is_(lambda r: r not in (FLAG, BOMB), n))
    # who could take the capturing piece back: an enemy piece next to the target other than the target itself
    nb = t.neigh.clamp(max=99)
    guard = ((c.opp > 0)[ar[:, None], nb[dst]] & (t.neigh[dst] < 100)).any(1)
    fighter = is_(lambda r: MINER <= r <= MARSHAL and r != MINER, n)

    good, (win, lose) = versions(fighter, beats(1), beats(-1))
    Q['win_or_lose'] = dict(a=win, b=lose, act=act, ok=good)
    Q['free_capture'] = dict(a=win, act=act, ok=good & ~guard & (win.opp[ar, dst] >= 5), any_capture=True)
    Q['refuse_lost_attack'] = dict(a=lose, act=act, ok=good)
    # the same shown piece next to a big own piece, also shown: run (or not), to a square no enemy piece can reach at once
    big = is_(lambda r: r in (MAJOR, 9, GENERAL), n)
    good, (weak, strong) = versions(big, beats(1), beats(-1))
    for e in (weak, strong):
        e.own_rev[ar, src] = True
    to = t.act_to.clamp(max=99)
    danger = ((c.opp > 0)[:, nb] & (t.neigh < 100)).any(2)                                   # (R, 100) next to an enemy piece
    flight = strong.legal & (t.act_from[None] == src[:, None]) & (c.opp[:, to] == 0) & ~danger[:, to]
    Q['flee_the_stronger'] = dict(a=strong, b=weak, flight=flight, ok=good & flight.any(1))
    good, (marshal, colonel) = versions(is_(lambda r: r == SPY, n), is_(lambda r: r == MARSHAL, n), is_(lambda r: r == 9, n))
    Q['spy_on_marshal'] = dict(a=marshal, b=colonel, act=act, ok=good)
    bomb = is_(lambda r: r == BOMB, n)
    ok1, (with_miner,) = versions(is_(lambda r: r == MINER, n), bomb, None)
    ok2, (without,) = versions(is_(lambda r: 5 <= r <= MAJOR, n), bomb, None)
    Q['miner_on_bomb'] = dict(a=with_miner, b=without, act=act, ok=ok1 & ok2)
    Q['non_miner_on_bomb'] = dict(a=without, act=act, ok=ok2)

    # a hidden piece that has moved stands next to our shown Marshal. Empty bluff: the enemy's Spy and Marshal are
    # both shown or gone, so the capture wins for certain. Real threat: they are still hidden.
    good, (e,) = versions(is_(lambda r: r == MARSHAL, n), is_(lambda r: SCOUT <= r <= GENERAL, n), None, reveal=False)
    e.opp_mov[ar, dst] = True
    e.own_rev[ar, src] = True
    both = (e.opp == SPY) | (e.opp == MARSHAL)
    good &= (e.opp == SPY).any(1) & ~(both & e.opp_rev).any(1) & ~e.opp_rev[ar, dst]
    real, empty = refresh(e), copy_rows(e, ar)
    empty.opp_rev |= both
    empty.opp_mov |= both
    near_spy = ((empty.opp == SPY)[ar[:, None], nb[src]] & (t.neigh[src] < 100)).any(1)
    good &= ~near_spy
    Q['empty_bluff'] = dict(a=empty, act=act, ok=good, any_capture=True)
    Q['empty_or_real_bluff'] = dict(a=empty, b=real, act=act, ok=good)

    # an endgame: the enemy has the Flag where it was put, up to five other pieces, all shown, and no more. One of our pieces
    # has just taken a square next to it (an enemy piece that stood there was captured)
    late = ((base.own > 0).sum(1) <= 38).nonzero().flatten()
    e = copy_rows(base, late)
    rank_among = (torch.rand(e.n, 100, device=dev) + 9.0 * (e.opp == 0) - 9.0 * (e.opp == FLAG)).argsort(1).argsort(1)
    captured = (e.opp > 0) & (rank_among > torch.randint(1, 6, (e.n, 1), device=dev))
    for f in ('opp', 'opp_rev', 'opp_mov', 'opp_long'):
        x = getattr(e, f)
        x[captured] = 0
    al = torch.arange(e.n, device=dev)
    flag = (e.opp == FLAG).float().argmax(1)
    step = nb[flag]                                                                         # (M, 4)
    empty_sq = (e.own[al[:, None], step] == 0) & ~t.lake[step] & (t.neigh[flag] < 100)
    mine = (e.own >= SPY) & (e.own <= MARSHAL)
    ok = empty_sq.any(1) & mine.any(1)
    side = torch.multinomial(empty_sq.float() + (~ok)[:, None].float(), 1).squeeze(1)
    frm, to = torch.multinomial(mine.float() + (~ok)[:, None].float(), 1).squeeze(1), step[al, side]
    for f in ('own', 'own_rev', 'own_mov', 'own_long'):
        x = getattr(e, f)
        x[al, to] = x[al, frm]
        x[al, frm] = 0
        x = getattr(e, f.replace('own', 'opp'))
        x[al[ok], to[ok]] = 0
    e.own_mov[al, to] = True
    e.opp_rev |= (e.opp > 0) & (e.opp != FLAG)
    e.last[:], e.own_hist[:] = 100, 100
    back = side ^ 1                                                   # up <-> down, left <-> right: from there to the Flag
    Q['take_the_certain_flag'] = dict(a=refresh(e), act=to * 36 + back * 9, ok=ok)

    # value: with and without the Marshals (their squares become empty)
    few = torch.arange(0, base.n, max(base.n // 2000, 1), device=dev)
    for name, side in (('own_marshal_value', 'own'), ('enemy_marshal_value', 'opp')):
        full, less = copy_rows(base, few), copy_rows(base, few)
        gone = getattr(less, side) == MARSHAL
        for f in ('', '_rev', '_mov', '_long'):
            x = getattr(less, side + f)
            x[gone] = 0
        a, b = (full, less) if side == 'own' else (less, full)
        Q[name] = dict(a=refresh(a), b=refresh(b), value=True, ok=gone.any(1) & a.legal.any(1) & b.legal.any(1))
    for q in Q.values():                                              # keep only the rows that could be arranged
        if q.get('act') is not None:                                  # (the two-square rule can forbid the move)
            q['ok'] &= q['a'].legal[torch.arange(q['a'].n, device=dev), q['act']]
        k = q['ok'].nonzero().flatten()
        for f in ('a', 'b'):
            if q.get(f) is not None:
                q[f] = copy_rows(q[f], k)
        for f in ('act', 'flight'):
            if q.get(f) is not None:
                q[f] = q[f][k]
        q['n'] = k.numel()
    return Q


def grade(net, Q: Dict[str, Dict], base: VecStratego) -> Dict[str, float]:
    ask, out = Net(net), {}
    for name, q in Q.items():
        if q['n'] == 0:
            continue
        r = torch.arange(q['n'], device=base.device)
        pa, va, _ = ask(q['a'])
        pb, vb = ask(q['b'])[:2] if q.get('b') is not None else (None, None)
        if q.get('value'):
            out[name + '.pair'] = float((va > vb).float().mean())
            out[name + '.gap'] = float((va - vb).mean())
        elif 'flight' in q:                                           # the piece leaves without attacking
            a, b = (pa * q['flight']).sum(1), (pb * q['flight']).sum(1)
            out[name + '.pair'], out[name + '.mass'] = float((a > b).float().mean()), float(a.mean())
        else:
            a = pa[r, q['act']]
            out[name + '.mass'] = float(a.mean())
            top = pa.argmax(1)
            hit = top == q['act']
            if q.get('any_capture'):                                  # another capture that wins for certain is as good
                t, e = base.t, q['a']
                d, s = t.act_to[top].clamp(max=99), t.act_from[top]
                shown = torch.where(e.opp_rev[r, d], e.opp[r, d], 0)
                hit |= (shown > 0) & (t.battle[e.own[r, s], shown] == 1)
            out[name + '.top'] = float(hit.float().mean())
            if pb is not None:
                out[name + '.pair'] = float((a > pb[r, q['act']]).float().mean())
        out[name + '.n'] = q['n']
    # beliefs, on the untouched positions
    n_all = base.n
    base = copy_rows(base, torch.arange(0, n_all, max(n_all // 2000, 1), device=base.device))
    _, _, logb = ask(base)
    hidden = (base.opp > 0) & ~base.opp_rev
    counts = rank_distribution(base.opp, base.opp_rev, base.opp_mov, base.opp_long, base.t)
    excluded = (counts <= 0) & hidden[:, None]
    out['belief_on_excluded_ranks.mass'] = float((logb.exp() * excluded).sum() / hidden.sum())
    pick = lambda lp: -(lp.gather(1, (base.opp - 1).clamp_min(0)[:, None]).squeeze(1) * hidden).sum() / hidden.sum()
    out['belief.n'] = base.n
    ce_net, ce_counts = float(pick(logb)), float(pick(counts.clamp_min(1e-6).log()))
    out['belief_logloss.nats'], out['belief_gain_over_counts.nats'] = ce_net, ce_counts - ce_net
    return out


def passed(scores: Dict[str, float]) -> Dict[str, bool]:
    return {k: (scores[k] >= lim if kind == 'min' else scores[k] <= lim) for k, (kind, lim) in LIMITS.items() if k in scores}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('nets', nargs='+')
    ap.add_argument('--positions', type=int, default=24000)
    ap.add_argument('--games-of', default=None)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default=None)
    args = ap.parse_args(argv)
    dev = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    from vec.net import NetPolicy
    who = NetPolicy(load_player(args.games_of, dev), 1.0) if args.games_of else None
    base = positions(args.positions, args.seed, dev, who)
    Q = build(base)
    res = {p: grade(load_player(p, dev), Q, base) for p in args.nets}
    names = ['/'.join(p.replace('\\', '/').split('/')[-2:]).replace('.pt', '') for p in args.nets]
    print(f'{"":34s}{"limit":>9s}   ' + '  '.join(f'{n[-20:]:>20s}' for n in names) + '      n')
    keys = list(dict.fromkeys(k for r in res.values() for k in r if not k.endswith('.n')))
    for k in sorted(keys, key=lambda k: (k not in LIMITS, k)):
        lim = f"{'>=' if LIMITS[k][0] == 'min' else '<='} {LIMITS[k][1]:.2f}" if k in LIMITS else ''
        cells = [f"{r[k]:.3f}{'' if k not in LIMITS else ' ok  ' if passed(r)[k] else ' MISS'}" for r in res.values()]
        print(f'{k:34s}{lim:>9s}   ' + '  '.join(f'{c:>20s}' for c in cells) + f"  {next(iter(res.values())).get('belief.n' if k.startswith('belief') else k.split('.')[0] + '.n', 0):5d}")
    print(f'{"passed":34s}{"":9s}   ' + '  '.join(f'{sum(passed(r).values()):>17d}/{len(LIMITS)}' for r in res.values()))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'positions': base.n, 'seed': args.seed, 'games_of': args.games_of or 'experts', 'limits': LIMITS, 'scores': res}, f, indent=1)
    return res


if __name__ == '__main__':
    main()
