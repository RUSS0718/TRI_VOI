# Related Work Capability Matrix, Source-to-Code Mapping & Novelty Boundary (`Tri-VoI-MDP`)

> **Scope & Transparency Statement:** This document compares seven peer-reviewed / preprint works closely related to three-party collaborative human-AI routing, clarification Value-of-Information (`VoI`), and queue-aware Learning-to-Defer (`L2D`), maps our external baseline implementations line-by-line to their primary sources, and explicitly separates adopted primitives from novel contributions. Where an attribute is absent from a work's public formulation, it is marked `N/A`. We describe `KL-PBD` and `ACL-2026-VoI` accurately as **source-aligned adaptations** rather than claiming untouched end-to-end equivalence to their original benchmark pipelines.

---

## 1. Seven-Paper Capability Matrix

| Paper / Method | Venue / Source ID | Action Space | Uncertainty / Information Source Disentanglement | User Clarification (`ASK`) & Lookahead Policy | Specialist Queue / Congestion Pricing | Online Expert Reliability Tracking | Calibration / Feedback Regime |
|:---|:---|:---|:---|:---|:---|:---|:---|
| **`ACL-2026-VoI`** (Dong et al.) | ACL 2026 (`2026.acl-long.1987` / `arXiv:2601.06407`) | `{ACT, ASK}` | Latent user state $\theta \in \Theta$ only (no specialist policy vs. user-spec split) | **Yes**: 1-step lookahead NetVoI over candidate questions & answer likelihoods | **None** (`N/A`; linear question cost $c(H)$ only) | **None** (`N/A`) | Inference-time zero-shot LLM belief $b(\theta)$ + posterior simulation |
| **`KL-PBD / KL-PBD+`** (Saketos et al.) | Preprint 2026 (`arXiv:2610.15128`) | `{ACT, DEFER}` | Scalar/discrete LLM confidence bin $J_t \in [K]$ (`N/A` user `ASK`) | **None** (`N/A`) | **Yes**: Finite buffer $\bar{B}$, i.i.d. service $C_t \sim \rho_C$, holding cost $c_{\mathrm{hold}} B_t$, backward Bellman marginal cost $M_t^{\underline h_t}(B_t)$ | Fixed perfect oracle expert assumed ($R_t^\star$ on defer; `N/A` reliability drift tracking) | Online KL-LCB $\underline h_{j,t}$ on delayed selective completion labels (`ACT` gives no label) |
| **`Lykouris & Weng`** | arXiv 2024 (`arXiv:2402.12237`) | `{ACT_0, ACT_1, DEFER}` (classify or admit to review queue) | General context $x_t$ (binary classification + queue admission/scheduling; no user clarification channel) | **None** (`N/A`) | **Yes**: Endogenous finite-capacity human moderation queue & delay cost | Fixed/unknown human review correction vs. contextual risk | Contextual online selective sampling with queue-delayed human labels |
| **`Montreuil et al.`** | AISTATS 2026 (`PMLR v300` / `arXiv:2505.xxxxx`) | `{ACT, DEFER_1..E}` (routing across varying experts) | Static context $x_t$ across multiclass prediction & expert-specific error | **None** (`N/A`) | **No queueing dynamics / backlog MDP** (`N/A`; models expert availability & shifting reliability) | **Yes**: Tracks time-varying / drifting expert pool via bandit feedback | Online queried-action bandit feedback ($\mathcal{H}$-consistency + OCO) |
| **`Zhang & Choi`** (`IntentSim`) | NAACL 2025 Findings (`2025.findings-naacl.306`) | `{ACT, ASK}` | User intent ambiguity via simulated intent distribution entropy (`IntentSim`); no specialist/policy split | **Yes**: Binary clarify-vs-respond via intent entropy threshold (`N/A` multi-branch defer lookahead) | **None** (`N/A`) | **None** (`N/A`) | Inference-time intent sampling / prompt uncertainty estimation |
| **`Mozannar & Sontag`** | ICML 2020 (`PMLR 119:7076-7087`) | `{ACT, DEFER}` | Single-step input feature $x$; Bayes-consistent surrogate loss $L_{CE}^\alpha$ (`N/A` source disentanglement) | **None** (`N/A`) | **None** (`N/A`; constant per-deferral cost) | Stationary batch expert accuracy in training set | Batch supervised joint loss over predictor + rejector |
| **`Tri-VoI-MDP`** (`Deploy-Self`, **Ours**) | IJCAI 2027 (Target) | **`{ACT, ASK, DEFER}`** (two-stage coupled control) | **Explicit source disentanglement**: `(obs_missing, obs_pot_ovr)` separates Requester omissions from Specialist policy overrides | **Yes**: Calibrated 3-outcome post-`ASK` partition (`clear`, `ovr_after`, `no_info`) with zero-oracle LLM `post_missing` + Stage-2 congestion-priced lookahead | **Yes**: Finite-horizon periodic-drain 3-action Bellman DP shadow prices $\Delta V_h(\phi, q)$ with 4-branch saturation threshold $Q_{\max}^{\text{defer}} + (h-1)C$ (**Theorem 4**) | **Yes**: Online Discounted Beta-Bernoulli tracker ($\lambda=0.92$) + multi-pool support | Held-out Empirical-Bayes prior calibration on `cal_probed` + online delayed/immediate specialist completion updates |

---

## 2. Full Repository Method Resource Manifest

> **Canonical Disclosure:** In Sections 0–10 of `results/ijcai2027_canonical_tables.md`, `Tri-VoI-MDP` always denotes the **100% Zero-Oracle `Deploy-Self`** controller. `MDP (Oracle-NoInfo Diag)` is strictly isolated to diagnostic ablation columns. Equal-budget `2C-Self` baselines (`CC+MDP`, `JG+MDP`, `ACL+FD+MDP`, `KL-PBD+ (Warm, 2C)`) share identical `2`-Call turn-1 observation structures while differing only in decision rule / token lazy evaluation / congestion pricing.

| Method ID (Code) | Action Space | Turn-1 Observations Used | Post-`ASK` State Signal | Calibration Labels Used (`cal_probed`) | Queue Congestion Model | Nominal Call Budget (Generalist) |
|:---|:---|:---|:---|:---|:---|:---|
| `Direct-ACT` | `{ACT}` | `greedy_ans` only | N/A | None | None | **1-Call** (`greedy_act`) |
| `KL-PBD` / `KL-PBD+` | `{ACT, DEFER}` | 8 levels: `(obs_missing, obs_pot_ovr, maj_count==3)` | N/A (no `ASK`) | None (cold start; delayed completion `greedy_ans==gold and not require_defer_for_ok`) | 25-step capped backward DP marginal cost $M_t^{\underline h_t}(q)$ | **5-Call** (`3*probe + greedy + diag`) |
| `KL-PBD+ (Warm)` | `{ACT, DEFER}` | Same 8 levels | N/A (no `ASK`) | Warm-seeded `O, N, S` counts per level from `cal_probed` (`greedy_ans==gold and not require_defer_for_ok`) | Same as `KL-PBD+` | **5-Call** |
| **`KL-PBD+ (Warm, 2C)`** *(New, #31)* | `{ACT, DEFER}` | **4 levels**: strictly `(obs_missing, obs_pot_ovr)` (`two_call=True`, zero `samples`/`maj_count`) | N/A (no `ASK`) | Warm-seeded `O, N, S` over exact 4 `(obs_missing, obs_pot_ovr)` buckets from `cal_probed` | Same as `KL-PBD+` | **2-Call** (`diag + greedy`; eager=lazy since delayed label checks `greedy_ans`) |
| `KL-PBD+ (SC-Only)` | `{ACT, DEFER}` | 3 levels: `maj_count in {1,2,3}` (`sc_only=True`) | N/A | Warm-seeded `O, N, S` on 3 SC buckets | Same as `KL-PBD+` | **4-Call** (`3*probe + greedy`) |
| `ACL-2026-VoI (Calib)` / `(Live)` | `{ACT, ASK}` | `(obs_missing, obs_pot_ovr)` (+ `acl_voi_belief` if `Live`) | Commit `post_ans` after `ASK` | Empirical action/post-ASK priors (or LLM prior/posterior belief prompt in `Live`) | None | `Calib`: 2C+post; `Live`: 3C+post |
| `ACL-2026-VoI+Post-Defer` | `{ACT, ASK, DEFER}` (post-ASK only) | Same + Stage-2 defer | Non-self or self | Same + `cal_probed` post-ASK rates | Myopic / unexternality `q`-wait (`use_ext=False`) | 2C+post (`Calib`) / 3C+post (`Live`) |
| `ACL-2026-VoI+Full-Defer+Naor` / `+MDP` `(2C-Self)` | `{ACT, ASK, DEFER}` | `(obs_missing, obs_pot_ovr)` (+ `acl_voi_belief` if `Live`); Stage-1 `ASK` ruled by `acl_voi_calib_decision` / `NetVoI` | Self `post_missing` (`(2C-Self)`) or `oracle_revealed` (5C/non-self) | Coarse `(obs_missing, obs_pot_ovr)` EB + `post_missing` stats for `(2C-Self)` | Naor cutoff or **shared Bellman DP** (`+MDP`) | 2C+post (`Calib`) / 3C+post (`Live`, eager or lazy) |
| `Joint-Greedy+Naor` / `+MDP` / `+OwnDP` `(2C-Self)` | `{ACT, ASK, DEFER}` | Coarse `(obs_missing, obs_pot_ovr)` (`(2C-Self)`) vs. 8-bucket `(obs_m, obs_p, unanimous)` (standard) | Self `post_missing` (`(2C-Self)`) vs. `oracle_revealed` | Coarse EB (`(2C-Self)`) vs. fine EB (standard) | Static Naor / shared Bellman DP / own-mode Bellman DP (`_jg` no Stage-2 lookahead) | **2-Call** + `post_ask` when `ASK` (eager or lazy) |
| `Calibrated-Cascade+Naor` / `+MDP` / `+OwnDP` `(2C-Self)` | `{ACT, ASK, DEFER}` (fixed order) | Same (`(2C-Self)` vs. standard) | Self `post_missing` (`(2C-Self)`) vs. `oracle_revealed` | Same | Static Naor / shared Bellman DP / own-mode Bellman DP (`_cc` sequential heuristic) | **2-Call** + `post_ask` when `ASK` (eager or lazy) |
| `Naive-Cascade` | `{ACT, ASK, DEFER}` | `entropy(samples) > 0.45` + `post_s1` disagreement | Disagreement `post_ans != post_s1` or `post_ovr_conf` | Heuristic thresholds | Static queue threshold | **5-Call** + `2` post-`ASK` calls |
| `Tri-VoI-L2D` / `(2-Call)` / `(2C-Self)` | `{ACT, ASK, DEFER}` | `L2D`: 5-Call `(obs_m, obs_p, unanimous)`; `(2C-Self)`: 2-Call `(obs_m, obs_p)` | `L2D`: `oracle_revealed`; `(2C-Self)`: `post_missing` | Fine EB (`5C`) vs. Coarse EB (`2C-Self`) | Congestion-gated static Naor cutoff (`use_mdp=False`) | `5C+post` (`L2D`) / `2C+post` (`2C-Self`) |
| **`Tri-VoI-MDP` (`Deploy-Self`, Primary)** | **`{ACT, ASK, DEFER}`** | **2-Call** coarse `(obs_missing, obs_pot_ovr)` | **Strictly local `post_missing`** (fallback `obs_missing`, **zero** `oracle_revealed`) | Coarse `(obs_missing, obs_pot_ovr)` EB + self `post_missing` partition (`p_post_ovr_self`, `p_post_no_info_self`, `p_post_clear_self`) | **Finite-horizon periodic-drain 3-action Bellman DP** (`solve_3action_mdp_shadow_prices`, **Theorem 4**) | **2-Call** + `post_ask` if `ASK` (lazy skips `greedy_act` on `ASK`/`DEFER`) |
| `MDP (Oracle-NoInfo Diag)` *(Diag Only)* | `{ACT, ASK, DEFER}` | 2-Call `(obs_missing, obs_pot_ovr)` | Reads simulator `not oracle_revealed` | Simulator `oracle_revealed` post-`ASK` stats | Same Bellman DP | 2-Call + `post_ask` if `ASK` |
| `Oracle` *(Upper Bound)* | `{ACT, ASK, DEFER}` | True latent quadrant & true current specialist rate $p_e$ | Perfect true missing resolution | Exact ground truth | Exact known marginal queue penalty | Diagnostic ceiling only |

---

## 3. Source-Aligned Adaptation Map & Implementation Deltas

### 3.1 `KL-PBD` / `KL-PBD+` (`arXiv:2610.15128`, Saketos et al., 2026)

Since no public GitHub repository accompanied `arXiv:2610.15128v1` at audit time, `KLPBDController` implements Algorithm 1 and Appendices B.5 / F from its LaTeX specification as a **source-aligned adaptation**:

| Formula / Component in `arXiv:2610.15128` | Exact Code Location in Repo | Source-Aligned Adaptation Details & Differences |
|:---|:---|:---|
| Bernoulli KL $\mathrm{kl}(p,q)$ & lower confidence bound $\underline h_{j,t} = \inf\{q \le \widehat h_{j,N_{j,t}} : N_{j,t}\mathrm{kl}(\widehat h_{j,N_{j,t}}, q) \le \beta\}$ | `external_baselines.py:8-40` (`bernoulli_kl`, `kl_lcb`), `:122-137` (`lower_bounds`) | Exact 50-step bisection inversion with $\phi(T) = \log T + \log\log T$ (`KL-PBD`) and $\log\max(1, O_{j,t}/N_{j,t})$ (`KL-PBD+`). |
| Terminal draining cost $D(b) = c_{\mathrm{hold}} b + \mathbb{E}[D((b-C)^+)]$ | `external_baselines.py:89-99` | Uses repository deterministic periodic service $p_{\text{serve}} = 1/\text{drain\_interval}$ with capacity $C$: $D(b) = \frac{c_{\mathrm{hold}} b}{p_{\text{serve}}} + D((b-C)^+)$. |
| Confidence bins $J_t \in [K]$ & arrival frequencies $\widehat\omega_{j,t}$ | `external_baselines.py:50-69`, `:101-115`, `:139-143` | Uses $K=8$ `(obs_m, obs_p, maj_count==3)`, **$K=4$ `(obs_m, obs_p)`** (`KL-PBD+ (Warm, 2C)`, `two_call=True`), or $K=3$ (`SC-Only`) instead of paper's $G=20, K=21$ self-consistency grid. |
| Warm-start extension (`KL-PBD+ (Warm)` / `(Warm, 2C)`) | `external_baselines.py:84-90` | **Repository adaptation** (not in untouched paper): pre-seeds `O, N, S, t_arrivals` from `cal_probed` using `_is_self_act_correct` (`greedy_ans == gold and not require_defer_for_ok`) so warm variants share supervised calibration parity with supervised baselines. Cold `KL-PBD` / `KL-PBD+` have zero warm labels. |
| Bellman marginal defer cost $M_t^{\underline h_t}(b)$ & cutoff rule $\underline h_{J_t, t} < 1 - M_t^{\underline h_t}(b)/c_e$ | `external_baselines.py:145-202` (`marginal_defer_cost`, `should_defer`), `controller.py:1140-1145` | Horizon capped at $\min(\text{rem\_steps}, 25)$ and $\bar{B} = \max(12, 6C)$ (vs. $\bar{B}=8$ in paper); accounts for imperfect tracked specialist $\hat{p}_e$ via $c_{\mathrm{exp}} = c_{\mathrm{defer}} + (1 - \hat{p}_e)(r_{\mathrm{ok}} - r_{\mathrm{err}})$. |
| Delayed selective feedback $Y_t$ on deferred service completion | `controller.py:864, 883-890, 1612` (`pending_kl_fb`) | Exact delayed-feedback invariant: deferred jobs push completion at $t + \lceil q/\mu \rceil$, revealing `_is_self_act_correct(greedy_ans)` **only** upon completion (and therefore requiring `greedy_act` to remain evaluated even under eager/lazy accounting). |

### 3.2 `ACL-2026-VoI` (`2026.acl-long.1987` / `arXiv:2601.06407`, Dong et al., ACL 2026)

| Formula / Component in `ACL 2026 VoI` | Exact Code Location in Repo | Source-Aligned Adaptation Details & Differences |
|:---|:---|:---|
| One-step lookahead $\text{NetVoI}(q) = V_{\text{post}}(b, q) - V(b) - c_{\text{ask}}$ | `external_baselines.py:205-224` (`acl_voi_calib_decision`), `:227-322` (`build_acl_voi_belief_prompt`, `parse_and_compute_acl_voi`) | Computes exact Eq. 3–5 expected utility difference using zero-shot prior + 2–3 hypothetical requester answer posteriors with `0.01/n` probability floor smoothing (matching `VOI_communication/mixed_20q/voi_strategy.py`). |
| Candidate question & multi-turn stopping | `probe_profiles.py:227-235`, `controller.py:1146-1231` | Evaluates the single generated diagnostic clarification question (`|Q| = 1`, `max_turns = 1`) rather than multi-turn `Best-of-3` question synthesis across up to $K_{\max}=10..20$ turns (matches single-clarification setting of our benchmark). |
| Repository-added `{DEFER}` / Queue Extensions | `controller.py:1176-1231` (`+Post-Defer`, `+Full-Defer+Naor`, `+Full-Defer+MDP`) | **Explicitly separated** in tables/manifests: base `ACL-2026-VoI (Calib)` / `(Live)` remain pure `{ACT, ASK}`; queue-aware `Full-Defer+Naor` / `+MDP (2C-Self)` extensions add our deferral and Bellman pricing machinery onto ACL's Stage-1 `ASK` rule to enable matched three-action comparisons. |

---

## 4. Explicit Novelty Boundary vs. Prior Work

1. **What is adopted from prior literature (NOT claimed as novel)**:
   - Cost-sensitive 0/1/defer formulation (`Mozannar & Sontag, 2020`).
   - One-step `VoI = post-utility - pre-utility - c_ask` principle (`Dong et al., ACL 2026`) and intent/ambiguity clarification framing (`Zhang & Choi, 2025`).
   - Delayed selective feedback & congested human-queue deferral framing (`Lykouris & Weng, 2024`; `Saketos et al., 2026`) and online varying-expert motivation (`Montreuil et al., 2026`).
   - Discounted Beta-Bernoulli expert reliability tracking (`lambda=0.92`) and Empirical-Bayes shrinkage calibration.

2. **What is specifically new in `Tri-VoI-MDP` (Defensible Core Contribution)**:
   - **Information-Source Disentanglement as a Three-Way Decision Primitive**: Explicitly factorizing turn-1 uncertainty into `(obs_missing, obs_pot_ovr)` coupled to a 3-outcome post-clarification state transition (`clear`, `ovr_after`, `no_info`) evaluated via strictly zero-oracle LLM `post_missing` (`Deploy-Self`).
   - **Coupled Three-Action Periodic-Drain Bellman Congestion Pricing (`Theorem 4`)**: Jointly pricing Stage-1 `DEFER`, Stage-1 `ASK` (whose inner continuation incorporates Stage-2 `DEFER` shadow price $\Delta V$), and Stage-1 `ACT` under periodic capacity-constrained service, proving $0 \le \Delta V_h(\phi, q) \le \gamma(h-1)$ and the four-branch abandonment threshold $Q_{\max}^{\text{defer}} + (h-1)C$ beyond which `DEFER` is dominated on Stage-1 *and* all three Stage-2 post-`ASK` branches.
   - **Congestion-Dependent Stage-2 Override Misdiagnosis Threshold (`Proposition 5B`)**: Proving and empirically verifying (8/8 sign match) how queue starvation $\Delta V_{\text{starve}}(q)$ strictly raises the Stage-2 override precision requirement $\eta^*(q)$, explaining precisely when two-stage escalation helps or harms relative to matched `Joint-Greedy+MDP (2C-Self)` and yielding the lowest cross-regime empirical worst-case regret (`0.718` across 96 cells vs. `1.171–1.685` for all matched `2C-Self` baselines).
