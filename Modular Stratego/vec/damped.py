"""
Dynamically damped self-play on one GPU (after Sokota et al., "Ataraxos", arXiv 2511.07312).

Still a clipped policy gradient, like vec/ppo.py, but arranged so that the GPU spends its time on
new games instead of on re-training uninformative samples:

  * pure self-play: both sides of every game are training data and there is one network to run
    (an optional share of games against frozen snapshots is available, --p-snapshot);
  * one pass over the data, and only over the decisions whose estimated advantage is large (the top
    quarter by magnitude); a move whose outcome matched the value estimate teaches nothing;
  * advantages are used raw (not normalised), so the regularisation has a fixed meaning: a reverse KL
    to a uniform "magnet" policy (uniform over movable pieces, then over that piece's moves) whose
    coefficient is annealed together with the learning rate, plus a reverse KL to the policy that
    played the data;
  * separate lambda-returns for the advantage (0.5) and for the value target (0.8);
  * an exponential moving average of the weights is what gets evaluated and saved.

The rollout stores the compact board state (about 0.6 kB per decision, not 9.5 kB) and re-encodes the
observation only for the decisions that are trained on.

    python -m vec.damped --out ../runs/damped_1 --init ../runs/ppo_5_10x128/net_final.pt --hours 1

Resumes from <out>/state.pt when it exists (saved every --save-every-min). To pause a run, create an
empty file <out>/STOP: it finishes the iteration, saves and exits. Disk: net_final.pt, state.pt (overwritten in place) and
at most --keep numbered checkpoints.
"""

import argparse
import copy
import glob
import json
import os
import re
import time
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from vec.engine import NUM_ACTIONS, NUM_SQUARES, VecStratego, encode
from vec.ladder import play_match_balanced
from vec.net import NetPolicy, PolicyValueNet, belief_loss, load, masked_logits, save
from vec.ppo import side_gae
from vec.setup_pool import describe, mcmc_steps, setup_value
from vec.setups import diverse_setup_bank

FLAG_FIELDS = ('own_rev', 'opp_rev', 'own_mov', 'opp_mov', 'own_long', 'opp_long')
NEG = -1e9


# ------------------------------------------------------------------------------------ pure pieces
def anneal(progress: float, start: float, end: float, power: float = 1.0) -> float:
    """Power-law annealing from `start` (progress 0) to `end` (progress 1): x = start * s**(-power),
    s growing linearly. A small power spends most of the run near `end`, as in the paper."""
    p = min(max(float(progress), 0.0), 1.0)
    if start <= 0 or end <= 0 or start == end:
        return start + (end - start) * p
    s_end = (start / end) ** (1.0 / power)
    return start * (1.0 + p * (s_end - 1.0)) ** (-power)


def magnet_log_probs(legal: torch.Tensor) -> torch.Tensor:
    """(B, 3600) log-probabilities of the magnet policy: a movable piece uniformly at random, then one
    of its legal moves uniformly at random. Illegal moves get NEG."""
    per_piece = legal.view(-1, NUM_SQUARES, 36).sum(-1)                        # (B, 100)
    pieces = (per_piece > 0).sum(1, keepdim=True).clamp_min(1)
    lp = -(per_piece.clamp_min(1).float().log() + pieces.float().log())        # (B, 100)
    return lp[:, :, None].expand(-1, -1, 36).reshape(-1, NUM_ACTIONS).masked_fill(~legal, NEG)


def advantage_filter(adv: torch.Tensor, valid: torch.Tensor, quantile: float, floor: float):
    """Indices (flat) of the valid decisions with |adv| >= max(floor, the given quantile of |adv|)."""
    flat = adv.reshape(-1).abs()
    ok = valid.reshape(-1)
    vals = flat[ok]
    if vals.numel() == 0:
        return ok.nonzero().flatten(), 0.0
    thr = floor
    if quantile > 0:
        k = min(max(int(quantile * vals.numel()), 1), vals.numel())
        thr = max(floor, float(vals.kthvalue(k).values))
    return (ok & (flat >= thr)).nonzero().flatten(), thr


class StateBuffer:
    """T x N compact positions; `positions(flat_idx)` rebuilds (obs, legal, hidden ranks)."""

    def __init__(self, T: int, N: int, env: VecStratego, topk: int = 64):
        dev = env.device
        z = lambda *s, dt=torch.uint8: torch.zeros(T, N, *s, dtype=dt, device=dev)
        self.T, self.N, self.env, self.topk = T, N, env, topk
        self.own, self.opp, self.flags = z(100), z(100), z(100)
        self.last, self.hist = z(4), z(4)
        self.nb, self.ply = z(dt=torch.int16), z(dt=torch.int16)
        self.act = z(dt=torch.int16)
        self.logp, self.val = z(dt=torch.float32), z(dt=torch.float32)
        self.old_idx = z(topk, dt=torch.int16)            # the data policy's most likely moves ...
        self.old_lp = z(topk, dt=torch.float16)           # ... and their log-probabilities
        self.side = z(dt=torch.long)
        self.learner, self.done = z(dt=torch.bool), z(dt=torch.bool)
        self.res = z(dt=torch.float32)

    def store_state(self, t: int):
        e = self.env
        self.own[t], self.opp[t] = e.own.to(torch.uint8), e.opp.to(torch.uint8)
        bits = torch.zeros_like(self.flags[t])
        for i, f in enumerate(FLAG_FIELDS):
            bits |= getattr(e, f).to(torch.uint8) << i
        self.flags[t] = bits
        self.last[t], self.hist[t] = e.last.to(torch.uint8), e.own_hist.to(torch.uint8)
        self.nb[t], self.ply[t] = e.nb.to(torch.int16), e.ply.to(torch.int16)
        self.side[t] = (e.side < 0).long()

    def positions(self, b: torch.Tensor):
        """b: flat indices into T*N. Returns obs (B, 59, 10, 10), legal (B, 3600), hidden (B, 100)."""
        e = self.env
        g = lambda x: x.view(self.T * self.N, *x.shape[2:])[b]
        own, opp, flags = g(self.own).long(), g(self.opp).long(), g(self.flags)
        f = {name: ((flags >> i) & 1).bool() for i, name in enumerate(FLAG_FIELDS)}
        obs, _ = encode(own, opp, f['own_rev'], f['opp_rev'], f['opp_mov'], f['opp_long'], g(self.nb).long(),
                        g(self.ply).long(), e.no_battle_plies, e.max_plies, e.t, own_mov=f['own_mov'],
                        own_long=f['own_long'], last=g(self.last).long())
        legal = e._legal_mask(own, opp, g(self.hist).long())
        hidden = torch.where(f['opp_rev'], torch.zeros_like(opp), opp)
        return obs, legal, hidden

    def old_log_probs(self, b: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """(B, 3600) log-probabilities of the data policy. Legal moves outside its stored top-k (each
        less likely than all stored ones) get the smallest stored value; illegal moves NEG."""
        idx = self.old_idx.view(-1, self.topk)[b].long()
        lp = self.old_lp.view(-1, self.topk)[b].float()
        floor = lp.masked_fill(lp <= -60, 0.0).amin(1, keepdim=True).clamp(max=-10.0)
        out = floor.expand(-1, NUM_ACTIONS).clone()
        keep = lp > -60                                   # unused slots carry -65000
        safe_lp = torch.where(keep, lp, out.gather(1, idx))
        out.scatter_(1, idx, safe_lp)
        return out.masked_fill(~legal, NEG)


def value_loss(v: torch.Tensor, ret: torch.Tensor, n_sel: int, share_sel: float) -> torch.Tensor:
    """Squared error of the value on a batch whose first n_sel decisions passed the advantage filter and
    whose rest is a random sample of those that did not. The weights make the gradient that of the mean
    over ALL decisions (times 1 / share_sel): with the filtered decisions alone, results that agree with
    the estimate are never seen, and the estimate drifts."""
    se = (v - ret) ** 2
    if se.numel() == n_sel:
        return se.mean()
    return se[:n_sel].mean() + (1.0 - share_sel) / share_sel * se[n_sel:].mean()


def policy_loss(logits: torch.Tensor, legal: torch.Tensor, act: torch.Tensor, old_logp: torch.Tensor,
                old_all: torch.Tensor, magnet_lp: torch.Tensor, adv: torch.Tensor, clip: float,
                kl_old_coef: float, alpha: float):
    """Clipped policy gradient on raw advantages + reverse KL to the data policy + alpha * reverse KL
    to the magnet. Returns (loss, stats dict of detached scalars)."""
    logp_all = F.log_softmax(logits.float().masked_fill(~legal, NEG), 1)
    p = logp_all.exp().masked_fill(~legal, 0.0)
    lp0 = logp_all.masked_fill(~legal, 0.0)
    logp = logp_all.gather(1, act[:, None]).squeeze(1)
    ratio = (logp - old_logp).exp()
    pg = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    kl_old = (p * (lp0 - old_all.masked_fill(~legal, 0.0))).sum(1).mean()
    kl_mag = (p * (lp0 - magnet_lp.masked_fill(~legal, 0.0))).sum(1).mean()
    loss = pg + kl_old_coef * kl_old + alpha * kl_mag
    with torch.no_grad():
        st = {'pg': pg.detach(), 'ent': -(p * lp0).sum(1).mean(), 'kl_old': kl_old.detach(),
              'kl_mag': kl_mag.detach(), 'clip': ((ratio - 1).abs() > clip).float().mean()}
    return loss, st


def since_last_eval(elapsed: float, history: list) -> float:
    """Seconds of the run since its last evaluation, so that a resumed run keeps its evaluation times."""
    return elapsed - 3600 * history[-1]['hours'] if history else 0.0


# ------------------------------------------------------------------------------------ trainer
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default=None)
    ap.add_argument('--channels', type=int, default=128)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--hours', type=float, default=1.0)
    ap.add_argument('--max-iters', type=int, default=0)
    ap.add_argument('--envs', type=int, default=4096)
    ap.add_argument('--steps', type=int, default=64)
    ap.add_argument('--minibatch', type=int, default=2048, help='decisions per update, after filtering')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--filter-q', type=float, default=0.75, help='train on |advantage| above this quantile (0 = all)')
    ap.add_argument('--filter-min', type=float, default=0.01)
    ap.add_argument('--lam-adv', type=float, default=0.5)
    ap.add_argument('--lam-val', type=float, default=0.8)
    ap.add_argument('--gamma', type=float, default=0.998)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--kl-old', type=float, default=0.1)
    ap.add_argument('--alpha', type=float, default=0.01, help='initial magnet coefficient')
    ap.add_argument('--alpha-end', type=float, default=0.002)
    ap.add_argument('--alpha-power', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lr-end', type=float, default=1e-5)
    ap.add_argument('--lr-power', type=float, default=1.0)
    ap.add_argument('--grad-norm', type=float, default=0.5)
    ap.add_argument('--value-coef', type=float, default=0.5)
    ap.add_argument('--value-extra', type=float, default=0.0, help='filtered-out decisions added to the value loss, '
                    'as a share of the minibatch (0 = the value sees only the filtered ones, which biases it)')
    ap.add_argument('--belief-coef', type=float, default=0.05)
    ap.add_argument('--draw', type=float, default=-0.5)
    ap.add_argument('--ema', type=float, default=0.99, help='per-iteration decay of the averaged weights')
    ap.add_argument('--p-snapshot', type=float, default=0.0, help='share of games against a frozen snapshot')
    ap.add_argument('--snapshot-every', type=int, default=40)
    ap.add_argument('--league-size', type=int, default=6)
    ap.add_argument('--no-battle', type=int, default=200, help='plies without a battle before a training draw')
    ap.add_argument('--bank', default=None, help='setup bank .pt ((M, 40) ranks); default: diverse_setup_bank')
    ap.add_argument('--bank-size', type=int, default=20000)
    ap.add_argument('--setup-pool', type=int, default=0, help='size of the co-trained setup pool (0 = off; vec/setup_pool.py)')
    ap.add_argument('--setup-share', type=float, default=0.7, help='share of the dealt setups that come from the pool')
    ap.add_argument('--setup-tau', type=float, default=0.03)
    ap.add_argument('--setup-tau-end', type=float, default=0.01)
    ap.add_argument('--setup-steps', type=int, default=4, help='Metropolis swaps per chain and iteration')
    ap.add_argument('--setup-init', default=None, help='a saved pool to start from')
    ap.add_argument('--eval-every-min', type=float, default=10.0)
    ap.add_argument('--eval-games', type=int, default=400)
    ap.add_argument('--save-every-min', type=float, default=10.0, help='how much training a crash can cost')
    ap.add_argument('--eval-ref', nargs='*', default=[], help='name=path of frozen reference networks')
    ap.add_argument('--keep', type=int, default=2, help='numbered checkpoints kept on disk')
    ap.add_argument('--burn-in', type=int, default=0, help='plies played without training before the first iteration '
                    '(also after a resume), so that the games in progress are of all ages and not all at ply 0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default=None)
    return ap


def load_bank(path: Optional[str], size: int, seed: int, dev) -> torch.Tensor:
    if path is None:
        return diverse_setup_bank(size, seed=seed).to(dev)
    return torch.load(path, map_location=dev, weights_only=True).long()


def draw_setups(m: int, bank: torch.Tensor, pool: Optional[torch.Tensor], share: float) -> torch.Tensor:
    """(m, 40) setups, each from the pool with probability `share`, otherwise from the fixed bank."""
    s = bank[torch.randint(0, bank.size(0), (m,), device=bank.device)]
    if pool is None:
        return s
    p = pool[torch.randint(0, pool.size(0), (m,), device=bank.device)]
    return torch.where(torch.rand(m, 1, device=bank.device) < share, p, s)


@torch.no_grad()
def ema_update(ema: PolicyValueNet, net: PolicyValueNet, decay: float):
    for a, b in zip(ema.parameters(), net.parameters()):
        a.lerp_(b, 1.0 - decay)


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp = dev.type == 'cuda'
    if amp:
        torch.backends.cudnn.benchmark = True
    log = open(os.path.join(args.out, 'log.txt'), 'a')

    def say(msg):
        print(msg, flush=True)
        log.write(msg + '\n')
        log.flush()

    def autocast():
        return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp)

    new_net = lambda cfg: PolicyValueNet(**cfg).to(dev).to(memory_format=torch.channels_last)
    state_path = os.path.join(args.out, 'state.pt')
    iteration, decisions, elapsed0, history, league = 0, 0, 0.0, [], []
    if os.path.exists(state_path):
        ck = torch.load(state_path, map_location=dev, weights_only=False)
        net, ema = new_net(ck['config']), new_net(ck['config'])
        net.load_state_dict(ck['state_dict'])
        ema.load_state_dict(ck['ema'])
        for sd in ck['league']:
            s = new_net(ck['config'])
            s.load_state_dict(sd)
            league.append(s.eval())
        iteration, decisions, elapsed0, history = ck['iteration'], ck['decisions'], ck['elapsed'], ck['history']
    else:
        ck = None
        net = load(args.init, dev) if args.init else new_net(dict(channels=args.channels, blocks=args.blocks))
        ema = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5, fused=amp)
    if ck is not None:
        opt.load_state_dict(ck['opt'])
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    refs = {}
    for spec in args.eval_ref:
        name, path = spec.split('=', 1)
        refs[name] = load(path, dev).eval()
    if ck is not None:                          # not the random numbers of iteration 0 again (the banks keep their own seed)
        torch.manual_seed(args.seed + 1_000_003 * iteration)
    say(f'[damped] {args}' + (f' (resumed at iteration {iteration})' if ck is not None else ''))

    N, T = args.envs, args.steps
    bank = load_bank(args.bank, args.bank_size, args.seed, dev)
    eval_bank = diverse_setup_bank(args.bank_size, seed=10_000 + args.seed).to(dev)
    pool, pool_v = None, None
    if args.setup_pool:
        pool = ck['pool'].to(dev).long() if ck is not None and ck.get('pool') is not None else \
            (load_bank(args.setup_init, args.setup_pool, args.seed, dev))[:args.setup_pool]
    env = VecStratego(N, dev, no_battle_plies=args.no_battle)
    ar = torch.arange(N, device=dev)
    buf = StateBuffer(T, N, env)
    opponent = torch.full((N,), -1, dtype=torch.long, device=dev)     # -1 self-play, j = snapshot j
    learner_side = torch.ones(N, dtype=torch.long, device=dev)
    ends = torch.zeros(5, device=dev)
    tally = torch.zeros(3, device=dev)                                # vs snapshots: win / loss / draw
    count = {'plies': 0.0, 'games': 0}

    def assign(idx):
        m = idx.numel()
        opponent[idx] = -1
        if league and args.p_snapshot > 0:
            use = torch.rand(m, device=dev) < args.p_snapshot
            opponent[idx] = torch.where(use, torch.randint(0, len(league), (m,), device=dev), -1)
        learner_side[idx] = torch.randint(0, 2, (m,), device=dev) * 2 - 1
        if m:
            env.reset(idx, draw_setups(m, bank, pool, args.setup_share), draw_setups(m, bank, pool, args.setup_share),
                      torch.randint(0, 2, (m,), device=dev) * 2 - 1)

    def forward(model, obs, legal):
        with autocast():
            lg, v = model(obs.contiguous(memory_format=torch.channels_last))
        return F.log_softmax(masked_logits(lg, legal), 1), v.float()

    def choose(t: Optional[int]):
        """Moves for every game; at ply t (None = the lookahead ply) also records the decision."""
        obs, _ = env.observe()
        is_learner = (opponent < 0) | (env.side == learner_side)
        lp, v = forward(net, obs, env.legal)
        actions = torch.multinomial(lp.exp(), 1).squeeze(1)
        if t is not None:
            buf.store_state(t)
            buf.logp[t] = lp.gather(1, actions[:, None]).squeeze(1)
            buf.val[t], buf.act[t], buf.learner[t] = v, actions.to(torch.int16), is_learner
            top = lp.topk(buf.topk, 1)
            buf.old_idx[t], buf.old_lp[t] = top.indices.to(torch.int16), top.values.clamp_min(-65000).half()
        if league and args.p_snapshot > 0:
            for j, snap in enumerate(league):
                ij = ((opponent == j) & ~is_learner).nonzero().flatten()
                if ij.numel():
                    lpj, _ = forward(snap, obs[ij], env.legal[ij])
                    actions[ij] = torch.multinomial(lpj.exp(), 1).squeeze(1)
                    if t is not None:
                        buf.act[t, ij] = actions[ij].to(torch.int16)
        return actions, v, is_learner

    def finish(done, res, mover_side):
        idx = done.nonzero().flatten()
        if idx.numel() == 0:
            return
        ends.add_(torch.bincount(env.end_type[idx], minlength=5).float())
        count['plies'] += float(env.ply[idx].sum())
        count['games'] += idx.numel()
        sn = idx[opponent[idx] >= 0]
        if sn.numel():
            r = res[sn] * torch.where(mover_side[sn] == learner_side[sn], 1, -1)
            tally.add_(torch.stack([(r > 0).sum(), (r < 0).sum(), (r == 0).sum()]).float())
        assign(idx)

    def save_state(elapsed, checkpoint=True):
        torch.save({'config': net.config, 'state_dict': net.state_dict(), 'ema': ema.state_dict(),
                    'opt': opt.state_dict(), 'league': [s.state_dict() for s in league], 'iteration': iteration,
                    'decisions': decisions, 'elapsed': elapsed, 'history': history,
                    'pool': None if pool is None else pool.to(torch.uint8).cpu()}, state_path + '.tmp')
        os.replace(state_path + '.tmp', state_path)
        if not checkpoint:
            return
        save(ema, os.path.join(args.out, f'net_{iteration}.pt'), iteration=iteration, args=vars(args))
        nets = sorted(glob.glob(os.path.join(args.out, 'net_[0-9]*.pt')),
                      key=lambda p: int(re.findall(r'net_(\d+)\.pt', p)[0]))
        for p in nets[:-args.keep] if args.keep > 0 else nets:
            os.remove(p)

    def evaluate(elapsed):
        entry: Dict[str, object] = {'iteration': iteration, 'decisions': decisions, 'hours': elapsed / 3600}
        for name, ref in refs.items():
            # with a setup pool the complete player is judged: its own setups against the reference on the fixed bank
            r = play_match_balanced(NetPolicy(ema, 1.0), NetPolicy(ref, 1.0), args.eval_games,
                                    eval_bank if pool is None else pool, dev, bank_b=eval_bank)
            entry[name] = r
            say(f"[eval] it {iteration} {elapsed / 3600:.2f}h vs {name}: {r['wins']}/{r['losses']}/{r['draws']} "
                f"score {100 * r['score_rate']:.1f}% plies {r['plies']:.0f}")
        history.append(entry)
        with open(os.path.join(args.out, 'history.json'), 'w') as f:
            json.dump(history, f, indent=1)

    assign(ar)
    if args.burn_in:
        net.eval()
        restart = torch.randint(0, args.burn_in, (N,), device=dev)     # ages end up spread over 0 .. burn_in
        with torch.no_grad():
            for t in range(args.burn_in):
                assign((restart == t).nonzero().flatten())
                actions, _, _ = choose(None)
                mover = env.side.clone()
                finish(*env.step(actions), mover)
        ends.zero_()
        tally.zero_()
        count.update(plies=0.0, games=0)
    start = time.time() - elapsed0
    last_save = time.time()
    last_eval = last_save - since_last_eval(elapsed0, history)
    stop_path = os.path.join(args.out, 'STOP')
    while time.time() - start < args.hours * 3600 and (args.max_iters <= 0 or iteration < args.max_iters):
        progress = iteration / args.max_iters if args.max_iters > 0 else (time.time() - start) / (args.hours * 3600)
        lr = anneal(progress, args.lr, args.lr_end, args.lr_power)
        alpha = anneal(progress, args.alpha, args.alpha_end, args.alpha_power)
        for g in opt.param_groups:
            g['lr'] = lr
        # ------------------------------------------------------------ play
        t0 = time.time()
        net.eval()
        with torch.no_grad():
            for t in range(T):
                actions, _, _ = choose(t)
                mover = env.side.clone()
                done, res = env.step(actions)
                buf.done[t], buf.res[t] = done, res.float()
                finish(done, res, mover)
            # bootstrap both sides with one lookahead ply (see vec/ppo.py)
            last_side = (env.side < 0).long()
            actions, v_last, _ = choose(None)
            mover = env.side.clone()
            done, res = env.step(actions)
            rf = res.float()
            other_tr = torch.where(done, torch.where(res == 0, torch.full_like(rf, args.draw), -rf), torch.zeros_like(rf))
            obs, _ = env.observe()
            _, v_next = forward(net, obs, env.legal | ~env.legal.any(1, keepdim=True))
            v_other = torch.where(done, torch.zeros_like(v_next), v_next)
            finish(done, res, mover)
            gae = lambda lam: side_gae(buf.val, buf.learner, buf.side, buf.done, buf.res, v_last, last_side,
                                       args.gamma, lam, args.draw, v_other=v_other, other_tr=other_tr)
            adv = gae(args.lam_adv)
            ret = (gae(args.lam_val) + buf.val).clamp(-1.0, 1.0)
            sel, thr = advantage_filter(adv, buf.learner, args.filter_q, args.filter_min)
            lv, lr_ = buf.val[buf.learner], ret[buf.learner]
            ev = 1 - (lr_ - lv).var() / lr_.var().clamp_min(1e-8)
        t_roll = time.time() - t0

        # ------------------------------------------------------------ learn
        t0 = time.time()
        net.train()
        f_act, f_logp, f_adv, f_ret = (x.reshape(-1) for x in (buf.act, buf.logp, adv, ret))
        sums, n_mb = {}, 0
        n_extra = int(args.value_extra * args.minibatch) if args.filter_q > 0 else 0
        if n_extra:
            out = buf.learner.reshape(-1).clone()
            out[sel] = False
            rest, share_sel = out.nonzero().flatten(), sel.numel() / max(int(buf.learner.sum()), 1)
            n_extra = min(n_extra, rest.numel())
        for _ in range(args.epochs):
            perm = sel[torch.randperm(sel.numel(), device=dev)]
            mb = min(args.minibatch, max(perm.numel(), 1))
            for i in range(0, perm.numel() - mb + 1, mb):
                b_sel = b = perm[i:i + mb]
                if n_extra:
                    b = torch.cat([b_sel, rest[torch.randint(0, rest.numel(), (n_extra,), device=dev)]])
                with torch.no_grad():
                    obs, legal, hidden = buf.positions(b)
                    leg = legal[:mb]
                    old_all, mag = buf.old_log_probs(b_sel, leg), magnet_log_probs(leg)
                with autocast():
                    lg, v, bel = net(obs.contiguous(memory_format=torch.channels_last), with_belief=True)
                p_loss, st = policy_loss(lg[:mb], leg, f_act[b_sel].long(), f_logp[b_sel], old_all, mag, f_adv[b_sel],
                                         args.clip, args.kl_old, alpha)
                v_loss = value_loss(v.float(), f_ret[b], mb, share_sel if n_extra else 1.0)
                b_loss, b_acc = belief_loss(bel, hidden, hidden > 0)
                loss = p_loss + args.value_coef * v_loss + args.belief_coef * b_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_norm)
                opt.step()
                st.update(v=v_loss.detach(), belief=b_acc, gn=gn.detach())
                for k, x in st.items():
                    sums[k] = sums.get(k, 0.0) + x
                n_mb += 1
        iteration += 1
        decisions += int(buf.learner.sum())
        ema_update(ema, net, min(args.ema, iteration / (iteration + 10.0)))
        t_train = time.time() - t0
        if pool is not None:
            tau = anneal(progress, args.setup_tau, args.setup_tau_end)
            pool, pool_v, pool_acc = mcmc_steps(ema, pool, setup_value(ema, pool), args.setup_steps, tau)
        if args.p_snapshot > 0 and iteration % args.snapshot_every == 0:
            league.append(copy.deepcopy(ema).eval())
            if len(league) > args.league_size:                       # keep the oldest and the newest ones
                league.pop(1)
                opponent[opponent >= 1] -= 1
        if iteration == 1 or iteration % 10 == 0:
            s = {k: float(x) / max(n_mb, 1) for k, x in sums.items()}
            say(f"[damped] it {iteration} {(time.time() - start) / 3600:.2f}h dec {decisions / 1e6:.1f}M roll {t_roll:.1f}s "
                f"train {t_train:.1f}s lr {lr:.1e} alpha {alpha:.4f} ups {n_mb} thr {thr:.3f} pg {s.get('pg', 0):.4f} "
                f"v {s.get('v', 0):.4f} ent {s.get('ent', 0):.3f} klold {s.get('kl_old', 0):.4f} klmag {s.get('kl_mag', 0):.3f} "
                f"clip {s.get('clip', 0):.2f} gn {s.get('gn', 0):.2f} ev {float(ev):.2f} belief {s.get('belief', 0):.3f} | "
                f"games {count['games']} len {count['plies'] / max(count['games'], 1):.0f} ends flag {int(ends[1])} "
                f"nomove {int(ends[2])} nobattle {int(ends[3])} limit {int(ends[4])}"
                + (f" | snap {int(tally[0])}/{int(tally[1])}/{int(tally[2])}" if league else '')
                + (f" | pool V {float(pool_v.mean()):+.3f} sd {float(pool_v.std()):.3f} acc {pool_acc:.2f} tau {tau:.3f}"
                   if pool is not None else ''))
            if pool is not None and iteration % 100 == 0:
                say('[pool] ' + ' '.join(f'{k} {v:.2f}' for k, v in describe(pool).items()))
            ends.zero_()
            tally.zero_()
            count.update(plies=0.0, games=0)
        if os.path.exists(stop_path):
            save_state(time.time() - start, checkpoint=False)
            os.remove(stop_path)
            say(f'[damped] paused at iteration {iteration}; run the same command to continue')
            log.close()
            return
        if time.time() - last_eval > args.eval_every_min * 60:
            save_state(time.time() - start, checkpoint=False)        # an evaluation takes minutes
            evaluate(time.time() - start)
            save_state(time.time() - start)
            last_eval = last_save = time.time()
        elif time.time() - last_save > args.save_every_min * 60:
            save_state(time.time() - start, checkpoint=False)
            last_save = time.time()
    save_state(time.time() - start)
    save(ema, os.path.join(args.out, 'net_final.pt'), iteration=iteration, args=vars(args))
    if pool is not None:
        torch.save(pool.to(torch.uint8).cpu(), os.path.join(args.out, 'setups.pt'))
    evaluate(time.time() - start)
    save_state(time.time() - start, checkpoint=False)            # with the last evaluation in its history
    say(f'[damped] stopped at iteration {iteration}, {decisions / 1e6:.1f}M decisions')
    log.close()


if __name__ == '__main__':
    main()
