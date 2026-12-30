"""
What a trainer or a match needs to know about a game, so that vec/damped.py, vec/setup_pool.py and
vec/ladder.py work for more than one. A game gives

    name, moves_per_square      an action is square * moves_per_square + move
    net_config                  arguments of PolicyValueNet that depend on the game
    make_env(n, device, **kw)   a batched engine: reset, step, observe, legal, done, winner, side, ply, end_type
    setup_bank(size, seed)      (size, squares) starting setups; 0 = an empty square
    pack(env) / unpack(env, p)  the position to move in a few bytes, and back to (observation, legal moves,
                                true rank of each hidden enemy piece: the target of the belief head)

`game_of(env)` finds the game an engine belongs to.
"""
from typing import Dict, Tuple

import torch

from vec import gotg
from vec.engine import NUM_ACTIONS, NUM_OBS_PLANES, NUM_SQUARES, VecStratego, encode
from vec.setups import diverse_setup_bank

FLAG_FIELDS = ('own_rev', 'opp_rev', 'own_mov', 'opp_mov', 'own_long', 'opp_long')


def _bits(env, fields) -> torch.Tensor:
    out = torch.zeros_like(env.own, dtype=torch.uint8)
    for i, f in enumerate(fields):
        out |= getattr(env, f).to(torch.uint8) << i
    return out


class Stratego:
    name, moves_per_square, num_actions = 'stratego', NUM_ACTIONS // NUM_SQUARES, NUM_ACTIONS
    net_config: Dict[str, int] = {}                                     # PolicyValueNet's defaults

    @staticmethod
    def make_env(n: int, device, **kw) -> VecStratego:
        return VecStratego(n, device, **kw)

    @staticmethod
    def setup_bank(size: int, seed: int) -> torch.Tensor:
        return diverse_setup_bank(size, seed=seed)

    @staticmethod
    def pack(e: VecStratego) -> Dict[str, torch.Tensor]:
        return {'own': e.own.to(torch.uint8), 'opp': e.opp.to(torch.uint8), 'flags': _bits(e, FLAG_FIELDS),
                'last': e.last.to(torch.uint8), 'hist': e.own_hist.to(torch.uint8), 'nb': e.nb.to(torch.int16),
                'ply': e.ply.to(torch.int16)}

    @staticmethod
    def unpack(e: VecStratego, p: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        own, opp = p['own'].long(), p['opp'].long()
        f = {name: ((p['flags'] >> i) & 1).bool() for i, name in enumerate(FLAG_FIELDS)}
        obs, _ = encode(own, opp, f['own_rev'], f['opp_rev'], f['opp_mov'], f['opp_long'], p['nb'].long(), p['ply'].long(),
                        e.no_battle_plies, e.max_plies, e.t, own_mov=f['own_mov'], own_long=f['own_long'],
                        last=p['last'].long())
        legal = e._legal_mask(own, opp, p['hist'].long())
        return obs, legal, torch.where(f['opp_rev'], torch.zeros_like(opp), opp)


class GameOfTheGenerals:
    name, moves_per_square, num_actions = 'gotg', gotg.MOVES, gotg.NUM_ACTIONS
    net_config = dict(in_planes=gotg.NUM_OBS_PLANES, rows=gotg.ROWS, cols=gotg.COLS, moves=gotg.MOVES, ranks=gotg.NUM_RANKS)

    @staticmethod
    def make_env(n: int, device, **kw) -> gotg.VecGotG:
        return gotg.VecGotG(n, device, **kw)

    @staticmethod
    def setup_bank(size: int, seed: int) -> torch.Tensor:
        return gotg.random_setups(size, seed)

    @staticmethod
    def pack(e: gotg.VecGotG) -> Dict[str, torch.Tensor]:
        weights = 1 << torch.arange(gotg.NUM_RANKS, device=e.device)
        return {'own': e.own.to(torch.uint8), 'opp': e.opp.to(torch.uint8), 'opp_id': e.opp_id.to(torch.uint8),
                'flags': _bits(e, ('own_mov', 'opp_mov')), 'own_wins': e.own_wins.clamp(max=3).to(torch.uint8),
                'opp_wins': e.opp_wins.clamp(max=3).to(torch.uint8), 'know': (e.know * weights).sum(2).to(torch.int16),
                'last': e.last.to(torch.uint8), 'nb': e.nb.to(torch.int16), 'ply': e.ply.to(torch.int16)}

    @staticmethod
    def unpack(e: gotg.VecGotG, p: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        own = p['own'].long()
        know = ((p['know'].long()[:, :, None] >> torch.arange(gotg.NUM_RANKS, device=own.device)) & 1).bool()
        obs, _ = gotg.encode(own, p['opp_id'].long(), (p['flags'] & 1).bool(), ((p['flags'] >> 1) & 1).bool(),
                             p['own_wins'].long(), p['opp_wins'].long(), know, p['last'].long(), p['nb'].long(),
                             p['ply'].long(), e.no_battle_plies, e.max_plies, e.t)
        return obs, e._legal_mask(own), p['opp'].long()


GAMES = {g.name: g for g in (Stratego, GameOfTheGenerals)}


def game_of(env):
    return GameOfTheGenerals if isinstance(env, gotg.VecGotG) else Stratego
