"""
Left-right symmetry of the board, used at play time.

Both games look the same in a mirror: if a position, its history and the setups are reflected, the best move
is the reflected move and the value is unchanged. A network without that built in gives two slightly different
answers. `Mirrored(net)` asks it twice (the position and its reflection) and averages: policy and belief logits
(which is the normalised geometric mean of the two distributions, whatever the legal-move mask) and values. It
has the interface of PolicyValueNet, so NetPolicy and SearchPolicy take it as it is; `make_player` in vec.verify
and the exam accept `mirror:NET.pt`.

It costs a second forward pass and no training. It cannot help a network that is already symmetric.
"""
import torch
import torch.nn as nn

from vec import gotg
from vec.engine import NUM_OBS_PLANES

# planes that say something about the left or the right neighbour, by the number of planes of the game
SWAP_PLANES = {
    NUM_OBS_PLANES: ((34, 35), (38, 39)),                                    # chance to win / to lose an attack, by direction
    gotg.NUM_OBS_PLANES: ((gotg.P_WIN + 2, gotg.P_WIN + 3), (gotg.P_LOSE + 2, gotg.P_LOSE + 3)),
}


def square_map(rows: int, cols: int) -> torch.Tensor:
    """Square s of the mirrored board shows square map[s] of the original (its own inverse)."""
    return torch.arange(rows * cols).view(rows, cols).flip(1).reshape(-1)


def action_map(rows: int, cols: int, moves: int) -> torch.Tensor:
    """logits_of_mirrored_position[:, action_map] is indexed by the original actions. An action is
    square * moves + direction * (moves // 4) + step, directions up, down, left, right."""
    a, per = torch.arange(rows * cols * moves), moves // 4
    s, m = a // moves, a % moves
    d = torch.tensor([0, 1, 3, 2])[m // per]
    return square_map(rows, cols)[s] * moves + d * per + m % per


def plane_map(planes: int) -> torch.Tensor:
    p = torch.arange(planes)
    for a, b in SWAP_PLANES[planes]:
        p[a], p[b] = b, a
    return p


class Mirrored(nn.Module):
    """A PolicyValueNet averaged over a position and its reflection."""

    def __init__(self, net):
        super().__init__()
        c = net.config
        rows, cols, moves = c.get('rows', 10), c.get('cols', 10), c.get('moves', 36)
        self.net, self.config = net, c
        dev = next(net.parameters()).device
        self.register_buffer('actions', action_map(rows, cols, moves).to(dev))
        self.register_buffer('planes', plane_map(c['in_planes']).to(dev))
        self.register_buffer('squares', square_map(rows, cols).to(dev))

    def reflect(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, self.planes].flip(3)

    def forward(self, obs, with_belief: bool = False):
        a = self.net(obs, with_belief=with_belief)
        b = self.net(self.reflect(obs).contiguous(memory_format=torch.channels_last), with_belief=with_belief)
        # .float(): half precision would round the logits before they are averaged
        lg = (a[0].float() + b[0].float()[:, self.actions]) / 2
        v = (a[1].float() + b[1].float()) / 2
        if with_belief:
            la, lb = torch.log_softmax(a[2].float(), 1), torch.log_softmax(b[2].float()[:, :, self.squares], 1)
            return lg, v, (la + lb) / 2
        return lg, v


def load_player(spec: str, device):
    """A network file, or `mirror:` + a network file for its mirror average."""
    from vec.net import load
    if spec.startswith('mirror:'):
        return Mirrored(load(spec[7:], device)).eval()
    return load(spec, device).eval()
