# Phase B5 Design: Play-Time Belief-Conditioned Determinized Search (1–2 Ply)

**Status:** Design & cost estimate only (per `runs/BRIEF_next_phase.md` §B5; not yet implemented).
**Context:** Synthesizes Phase A (memory probe, Elo ladder) and Phase B1–B4 (safety filter, strong exploiter, `ppo_5` 6×64 vs `ppo_5_10x128` 10×128).

---

## 1. Why Play-Time Search — and Why Now?

Phase A and Phase B narrowed the remaining bottlenecks of our Stratego agent to a very specific gap:
1. **History/memory is not the bottleneck (Phase A2):** Three independent memory architectures (hand-made history planes, AAREN, GRU) added only `+0.4 pp` overall belief accuracy (`31.6% → 32.0%`) and `0.000` AUC on unmoved Bombs (`0.743` for all), because an unmoved piece has no history.
2. **Shallow tactical blunders on *revealed* pieces are solved (Phase B1):** The play-time safety filter eliminates non-Scout sure-loss blunders (`0.22 → 0.00/game`) at zero strength cost (`+1.95 pp` sampled).
3. **The policy is already near an approximate local equilibrium (Phase B2):** A 45-min strong exploiter initialized from `ppo_4` itself gained only `+3.4 pp` (`53.35%` sampled, `53.38%` greedy) against frozen `ppo_4+safe` while regressing against `expert3` (`86.7% → 82.5%`).
4. **What remains unfixed even after B3 & B4:**
   - **High-piece Bomb deaths & Spy traps:** Even `ppo_5` and `ppo_5_10x128` still lose their Marshal `0.39–0.46/game` (`20–28%` attacking into Bombs, `28–39%` taken by the enemy Spy) and General `0.35–0.47/game` (`32–42%` into Bombs).
   - **One-ply tactical myopia:** A single forward pass of `PolicyValueNet` cannot explicitly roll out: *"If my Marshal attacks this hidden square and it is a Bomb, I lose immediately; if it is a Captain, my Marshal becomes revealed and the enemy's adjacent unmoved piece (which the belief head rates 35% Spy) captures it on the very next ply."*
   - **Literature alignment:** DeepNash (Perolat et al., 2022) bypassed search using massive R-NaD compute (~40M-parameter U-Net), whereas **Ataraxos (2025/2026)** achieved superhuman Stratego at a fraction of the compute by pairing a policy-value network with a **belief model generating plausible hidden-state realizations + test-time search regularized by reverse-KL Magnetic Mirror Descent (MMD)**.

We already have **every neural component needed** inside our existing `PolicyValueNet`:
- `policy(obs)` → strong prior $\pi_0(a \mid I)$ over top-$K$ candidate moves (prunes ~35–60 legal moves down to $K = 6\text{–}10$ covering >95% of probability mass).
- `value(obs)` → well-calibrated information-set value $V(I) \in [-1, 1]$ (`EV = 0.85–0.87` in `ppo_5` / `ppo_5_10x128`).
- `belief(obs)` → calibrated per-square rank distribution $b(r \mid s, I)$ matching a dedicated supervised belief network (`31.4%` vs `31.6%` in Phase A2).

---

## 2. Core Algorithmic Design

### 2.1 Constrained Hidden-State Determinization (Sampling $M$ Plausible Worlds)
Naive independent per-square sampling from `softmax(belief)` violates Stratego's **exact hidden piece counts** (e.g., sampling 3 Marshals or 0 Flags!). Instead, sample $M$ valid worlds $w_1, \dots, w_M$ consistent with all public information:

1. **Public constraints (exact from `env` / `game.vis`):**
   - Exact multiset of remaining hidden enemy ranks $C = \{c_1, \dots, c_{12}\}$ (`hidden_pool`, total $H = \sum_r c_r$ hidden squares).
   - Hard zero masks per square $s$:
     - If `opp_long[s]` → rank must be `SCOUT` (exact; assign first, decrement $c_{\text{SCOUT}}$).
     - If `opp_mov[s]` and not `opp_long[s]` → `FLAG` and `BOMB` probabilities set to `0`.
2. **Sequential importance-weighted sampling (without replacement) for each world $w_m$:**
   - Order remaining hidden squares by **descending belief confidence** (lowest entropy first, or `FLAG`/`BOMB`/`MARSHAL`/`SPY` peak-probability squares first so rare high-impact pieces are placed cleanly).
   - For each hidden square $s$, multiply `p_s = softmax(belief[:, s])` by the remaining count mask `(c_r > 0)` and hard movement masks, renormalize, sample rank $r_s$, and decrement $c_{r_s}$.
   - *Degenerate fallback:* If hard constraints create a zero-sum row (rare late-game corner case), draw uniformly from remaining legal ranks for that square or restart the sample (expected restarts < 0.1%).
   - **Fast batched implementation:** Vectorizable in PyTorch across all $M$ worlds simultaneously (`H <= 40` iterations of a `(M, 12)` multinomial draw takes `< 0.5 ms` on CPU or GPU).

### 2.2 Candidate Action Pruning & Safety Filter
At root information set $I$:
1. Run one forward pass of `PolicyValueNet(obs)` → `(logits_0, V_0, belief_0)`.
2. Apply Phase B1 play-time safety mask `safe_legal_mask` to `logits_0` → prior policy $\pi_0$.
3. Select the top-$K$ candidate moves $\mathcal{A}_K = \{a_1, \dots, a_K\}$ by $\pi_0(a)$ (default $K = 8$, or smallest $K \le 12$ reaching 97% cumulative probability mass; always include all legal moves if $|\mathcal{A}_{\text{legal}}| \le K$).

### 2.3 Option A — 1-Ply Belief-Averaged Lookahead (Fast, Zero Strategy Fusion)
For every candidate move $a \in \mathcal{A}_K$ and every sampled world $w_m$ ($m = 1, \dots, M$):
1. Step a cloned world $w_m$ with action $a$ → $(s'_{m,a}, \text{done}_{m,a}, z_{m,a})$.
   - Note: for **quiet moves** (non-attacks), the next board state does *not* depend on the hidden ranks in $w_m$! So a quiet move produces **only 1 unique next observation** (not $M$) — evaluated once and reused across all $M$ worlds!
   - Only **attacks on hidden pieces** branch across the $M$ worlds (typically 2–4 of the top-$K$ moves are hidden attacks). Even better: for an attack on a *single* hidden square $d$, the immediate battle outcome depends **only on the 12 possible ranks of square $d$** (exact 12-way expectation using `belief[:, d]`, zero Monte Carlo variance!!).
2. Evaluate each resulting non-terminal position from the *opponent's* canonical view with the value head:
   $$v(s'_{m,a}) = \begin{cases} +1 & \text{if Flag captured or opponent immobilized} \\ -0.5 & \text{if no-battle or turn-limit draw} \\ -V_{\text{net}}(\text{obs}_{\text{opp}}(s'_{m,a})) & \text{otherwise (negating opponent POV; draw-adjusted if needed)} \end{cases}$$
   *(Important observation subtlety from Appendix C §sec:ppo3: since a draw pays $-0.5$ to both sides, $V_{\text{me}} \approx -V_{\text{opp}}$ holds closely whenever $P(\text{draw})$ is tiny, which is >98% of games under the two-square rule; alternatively, a 2-ply step evaluates directly from our own POV without sign negation!)*
3. Average across worlds (or exact 12-rank weights for single hidden attacks) to get $\hat{Q}_1(I, a)$.
4. **KL-regularized (MMD-style) move selection** (following Ataraxos rather than pure greedy $\arg\max \hat{Q}$, which prevents over-exploiting value-head noise):
   $$\pi^*(a \mid I) \propto \pi_0(a \mid I) \cdot \exp\!\left(\frac{\hat{Q}_1(I, a)}{\tau}\right)$$
   where $\tau \in [0.05, 0.20]$ controls trust in search vs prior (tuned on a validation ladder; $\tau \to \infty$ recovers pure $\pi_0$, $\tau \to 0$ recovers greedy $\arg\max \hat{Q}$).

### 2.4 Option B — 2-Ply Belief-Averaged Minimax / Policy-Weighted Search (Catches Spy Traps & Recaptures)
1-ply lookahead evaluates the position immediately after our move using $-V_{\text{opp}}(s')$, which catches immediate Bomb hits and losing attacks *immediately*, **provided** the value head sees the enemy's reply. A **2-ply** search explicitly simulates the opponent's counter-move:
1. For each $(a \in \mathcal{A}_K, w_m)$ that is non-terminal, query the network on $s'_{m,a}$ (opponent's view, where the opponent sees *their* own true pieces in $w_m$, and our piece only if it was revealed!).
2. Take the opponent's top-$K_{\text{opp}}$ replies ($K_{\text{opp}} = 3\text{–}4$, weighted by $\pi_{\text{opp}}$ or worst-case $\min_b$ — **policy-weighted expectation avoids PIMC strategy fusion**, because we use the opponent's *information-set* policy $\pi_{\text{net}}(\text{obs}_{\text{opp}})$ rather than letting the opponent peek at our hidden pieces!).
   - **CRITICAL ANTI-STRATEGY-FUSION INSIGHT:** Because `PolicyValueNet` takes an *imperfect-information* observation (`obs`), evaluating the opponent on their *own* canonical fog-of-war observation inside world $w_m$ prevents the opponent from cheating with our hidden ranks! Only the battle resolution uses $w_m$'s ground truth.
3. Step each reply $b$ → $s''_{m,a,b}$ (back to **our own POV** — no $-V$ draw-asymmetry bias!), evaluate $V_{\text{net}}(\text{obs}_{\text{me}}(s''_{m,a,b}))$, average over opponent replies $b$ and worlds $w_m$ → $\hat{Q}_2(I, a)$, and apply the same MMD-style update $\pi^*(a) \propto \pi_0(a)\exp(\hat{Q}_2(I,a)/\tau)$.

---

## 3. Exact Cost Estimate (Batch Sizes & Latency)

Let $K$ = root candidate moves, $K_{\text{atk}} \le K$ = hidden-attack candidates, $K_{\text{q}} = K - K_{\text{atk}}$ = quiet/revealed-attack candidates, $M$ = sampled worlds (or up to 12 exact defender ranks for 1-ply hidden attacks).

| Search Variant | Network Evals per Move | Typical Batch Size ($K=8, K_{\text{atk}}=3, M=16$) | RTX 3060 GPU Latency (`6×64` / `10×128`) | Browser WASM Latency (`6×64` / `10×128`, CPU) |
|---|---:|---:|---:|---:|
| **0-ply (current baseline)** | $1$ | $1$ | `< 1 ms` / `< 2 ms` | `~15 ms` / `~55 ms` |
| **1-ply exact-branch (Option A)** | $1 + K_{\text{q}} + 12\,K_{\text{atk}}$ (exact ranks, zero MC variance!) | **~42 states** (1 single batched forward!) | **`~2 ms` / `~4 ms`** | **`~180 ms` / `~650 ms`** |
| **1-ply Monte Carlo ($M=16$)** | $1 + K_{\text{q}} + M\,K_{\text{atk}}$ | ~54 states (1 batched forward) | `~2 ms` / `~5 ms` | `~220 ms` / `~800 ms` |
| **2-ply sampled ($M=8, K_{\text{opp}}=3$)** | $1 + (K_{\text{q}} + M K_{\text{atk}})(1 + K_{\text{opp}})$ | ~116 states (2 batched forwards) | **`~5 ms` / `~12 ms`** | `~500 ms` / `~1.8 s` |
| **2-ply heavy ($M=16, K_{\text{opp}}=4$)** | $1 + (K_{\text{q}} + M K_{\text{atk}})(1 + K_{\text{opp}})$ | ~270 states (2 batched forwards) | `~9 ms` / `~22 ms` | `~1.1 s` / `~4.0 s` |

*(Latency figures derived from measured GPU throughput: `6×64` AMP processes 1,024 boards in ~10 ms, `10×128` in ~25 ms; browser ONNX WASM single-thread costs ~15–20 ms for `B=1` on `6×64` with ~2–3× batching amortization on `B=32–64`.)*

### Recommendation for Phase C Implementation Order
1. **Start with Option A (1-ply exact-branch search) in Python (`vec/search.py`) FIRST:**
   - Zero Monte Carlo variance for hidden attacks (exact sum over the $\le 12$ possible defender ranks weighted by `belief[:, dst]`, masked by public movement/count constraints!).
   - Costs only **~42 batched evaluations = ~2–4 ms/move on RTX 3060**, fast enough to run **full 2×1000-game H2H matches and add `ppo_5+search1` to the Elo ladder in ~5–10 minutes**!
   - Also completely feasible in **`web/play.html` (~180 ms/move on `6×64` WASM)** with a user toggle, keeping human play snappy (< 0.25 s/move)!
2. **Test Option B (2-ply, $M=8, K_{\text{opp}}=3$) second on GPU** specifically to test whether explicit opponent-reply simulation catches Spy-vs-Marshal traps that 1-ply misses, comparing `search2` vs `search1` vs `0-ply` on the Elo ladder and `vec.diagnose` (Marshal/General Bomb & Spy death rates).
3. **Failure modes & guardrails to test before accepting:**
   - *Value-head calibration under hypothetical battles:* `V(s')` was trained on on-policy games; aggressive moves outside the training distribution can exploit value-head overoptimism. The MMD reverse-KL penalty $\pi_0(a)\exp(\hat{Q}/\tau)$ is essential — ablate $\tau \in \{0.05, 0.1, 0.2, 0.5\}$!
   - *Belief calibration on unmoved squares:* Verify Brier score / ECE of `belief(obs)` before using it as search weights; apply temperature scaling to `belief` logits if overconfident.
   - *Acceptance rule (Rule #1):* `net + search` must beat `net + safe` by $\ge 53\%$ over 2×1000 fresh-seed games (both sampled and greedy) and measurably lower Marshal/General Bomb or Spy deaths in `vec.diagnose`.
