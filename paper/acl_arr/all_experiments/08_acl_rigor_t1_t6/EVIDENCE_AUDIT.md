# Independent Evidence & Claim Audit: T1–T7 Rigor Upgrade (`08_acl_rigor_t1_t6`)

> **Integrity, Freeze & Budget Verification**
> - **Frozen Core Protection (`0` edits)**: `controller.py`, `external_baselines.py`, `probe_profiles.py`, `paper/acl_arr/covoi_unified.py`, `anonymized_release/*`, root `tests/*`, and `00_ijcai2027_frozen_core/*` remain byte-identical.
> - **Exp 4 Freeze Lock**: [`exp4_freeze_lock.json`](../07_acl_reinforcement/exp4_freeze_lock.json) SHA-256 verification passed 100% (`CoVoI`: `HEB kappa=8.0`, `Guard lam=0.90/a=2/b=1/min_obs=4`, `Pi lam=0.94/w=8.0`).
> - **T7 Frozen Main Method Rule**: Zero modifications made to `CoVoI` algorithm, Guard, Pi, or pricing rules during T1–T7.
> - **Live API Spend**: **`RMB 0.00`** across T1–T6 (100% offline cached-trajectory re-simulation).

---

## 1. Independent Acceptance Audit Across the Three Core Claims

### Claim 1: *Clarification and downstream specialist deferral benefit from joint optimization (Coupled VoI + OwnDP)*
- **Supporting Evidence**:
  - [`exp1_factorial.md`](../07_acl_reinforcement/exp1_factorial.md) (`3×2` matched OwnDP factorial) & **T4** [`t4_t5_t6_frontiers.md`](./t4_t5_t6_frontiers.md) (`Controlled Full` vs `Pure Core` across `1/1..1/5`, `B=1000` re-simulated CIs).
  - Under **low-to-moderate congestion** (`Cap=1/1`, `2/2`): `Controlled Full CoVoI` significantly beats `Controlled Full Cascade+OwnDP` (`1/1`: **`+0.480`**, 95% CI `[0.139, 0.789]`; `2/2`: **`+0.353`**, 95% CI `[0.056, 0.662]`) and beats `Controlled Full Joint-Greedy+OwnDP` (`2/2`: `+0.222`). Under moderate congestion (`1/3`), `CoVoI` beats `Controlled Full JG+OwnDP` by `+0.454`.
  - Under **service-interval variation at fixed mean rate** ($\mu=1.0$: `1/1` vs `2/2`), batch interval lag reduces `CoVoI` modestly (`4.840 -> 4.631`, `-0.209`).
- **Scope Boundary & Required Downgrade**:
  - Under **high-to-extreme congestion (`1/2`, `1/3`, `1/4`, `1/5`)**, `CoVoI` and `Controlled Full Cascade+OwnDP` statistically converge (`+0.109 [-0.036, +0.319]`, `+0.030 [-0.064, +0.137]`, `+0.017 [-0.064, +0.087]`, `-0.003 [-0.050, +0.063]`), matching Proposition 5(1) ($\mathrm{Regret}_{\mathrm{Casc}} = [-\mathrm{EVOI}_{\mathrm{DP}}]_+$ when queue shadow prices suppress unnecessary deferrals).
  - In **Pure Core** (online modules OFF) at `1/5`, unguarded `CoVoI` (`1.935`) trails static `JG+OwnDP` (`2.026`).
  - **Approved phrasing**: State that joint Coupled VoI yields significant gains over Cascade under ample-to-moderate specialist capacity (pruning redundant `ASK`) and beats Joint-Greedy under congestion (retaining Stage-2 escalation routing), while converging with guard-equipped Cascade at extreme capacity bottlenecks. **Forbidden**: Claiming universal synergy across all 6 capacities or attributing End-to-End `1/5` gains (`2.064 vs 1.808`) to Coupled VoI alone.

### Claim 2: *Stage-2 diagnostic value depends on specialist congestion and reverses sign under severe bottlenecks*
- **Supporting Evidence**:
  - **T1 Pre-Locked Prediction** ([`t1_prediction_lock.json`](./t1_prediction_lock.json) locked `2026-12-03T03:59:06Z`, SHA-256 `1c2c894794fac5e9...`, zero test reads) + **T2 Self-Consistent OFF** ([`t1_t2_prop5b_verification.md`](./t1_t2_prop5b_verification.md), `7/7` unit-test invariance verified with `max_abs_diff = 0.0`).
  - **Independent Entity-Disjoint Primary Holdout (`ShARC_Blind` + `TauBench_Blind`, 50 cells, Clean-Cal)**: Pre-locked 3-class direction accuracy = **`74.0%`** (`[60.5%, 84.1%]`) and **Decisive-only accuracy = `80.0%` (`n=35`)**, vs Queue-Blind `q=0` (`42.0%`) and Always-POS (`42.0%`), with interior zero-crossing `MAE = 4.7 pp` (`0.65 pp` on `ShARC_Blind`, `8.65 pp` on `TauBench_Blind`).
  - **Paired Counterfactual Roll-Forward Local Verification**: `TauBench_Blind` (`177` shared checkpoints): **`77.4%`** local sign accuracy (`[70.7%, 82.9%]`, $r=0.495$); `ShARC_B`: `62.0%` ($r=0.452$); `ContractNLI`: `61.7%` ($r=0.335$); `ShARC_Blind`: `56.1%` ($r=0.188$). Unclipped out-of-`[0,1]` threshold cases (`7` in `ShARC_Blind`, `10` in `TauBench_Blind`) confirm raw theoretical boundaries without silent clipping.
  - **T2 Mechanism Disentanglement**: `Self-Consistent OFF` cleanly separates execution suppression from 2-branch Bellman replanning (e.g., `TauBench_Blind 2/2 Replan Δ = +1.095`; `ContractNLI 2/2 Replan Δ = +0.803`). Under `50%` noisy Stage-2 + congestion (`1/3`, `1/5`), Online Guard provides `+0.732` (`ShARC_Blind 1/5`), `+0.797` (`TauBench_Blind 1/3`), `+1.910` (`ContractNLI 1/3`), and `+1.492` (`ShARC_B 1/5`) gains over `CoVoI w/o Guard`.
- **Failure Modes, Scope Limits & Required Downgrade**:
  - Under **`Matched-Cal`** on small calibration sets (`TauBench_Blind N_cal=36`), independent 3-class accuracy drops to **`50.0%`** (`Decisive 71.4%`, `MAE = 17.6 pp`).
  - Under **Conditional Historical** Clean-Cal (`ContractNLI` + `ShARC_B` + `TauBench_B`), 3-class accuracy is `57.3%` (`Decisive 67.2%`); `MediQ` / `MediQ_Blind` (`TP=3`) and `ContractNLI_Blind` (`TP=6`) remain **exploratory / discrete small-TP domains** and cannot independently validate 2D phase transitions.
  - Under noisy 50% precision + severe `1/3–1/5` congestion, Online Guard **mitigates** damage vs unguarded Stage-2 ON, but **still trails Static Self-Consistent OFF** (`TauBench_Blind 1/3`: `-1.075`, `1/5`: `-0.910`; `ContractNLI 1/5`: `-0.198`; `ShARC_B 1/5`: `-0.143`).
  - **Approved phrasing**: State that pre-locked Prop 5B predictors demonstrate out-of-sample directional skill under clean calibration on `ShARC_Blind` and `TauBench_Blind` (outperforming queue-blind heuristics by `+32 pp`) and capture paired counterfactual local sign changes, while conditional `Matched-Cal`, `MediQ` (`TP=3`), and extreme-bottleneck residual Guard gaps remain clear boundary conditions. **Forbidden**: Claiming Online Guard eliminates all reversal losses or claiming `Matched-Cal` high-accuracy global prediction.

### Claim 3: *`CoVoI` improves resource-constrained three-party collaborative decision making across domains & budgets*
- **Supporting Evidence**:
  - **Two-Block Main Benchmark** ([`main_native_vs_dp_benchmark.md`](../07_acl_reinforcement/main_native_vs_dp_benchmark.md)): Against Block-A published native baselines (`Direct-ACT`, `Entropy-ASK (Proxy)`, `Consensus-DEFER (Proxy)`, `Naive-Cascade`, `ACL-2026-VoI`, `Calibrated-Cascade`, `Joint-Greedy`, `KL-PBD+`, `SC-Naor (5C)`), `CoVoI` leads Macro-4 utility across `Public-4` (`4.073` vs best native `3.829`), `Blind Setup B` (`3.189` vs `2.950`), and `Blind Setup A` (`2.501` vs `2.004`).
  - **T3 Unified Equal-Weight Macro Re-Simulated Cluster Bootstrap** ([`t3_resim_bootstrap.md`](./t3_resim_bootstrap.md), `B_pub=1000, B_blind=2000`, finite-sample $p \ge 1/(B+1)$, zero `0.0000`):
    - On **`Public-4` (`N=960`)**: `CoVoI` significantly beats **all 5** controlled/strong baselines under Holm–Bonferroni in both `Main {2/2, 1/3}` ($p_{\mathrm{Holm}} \in [0.0050, 0.0260]$) and `All 3 Caps` ($p_{\mathrm{Holm}} \in [0.0050, 0.0130]$), AND passes simultaneous max-baseline margin (`+0.244`, Simultaneous CI `[+0.008, +0.331]`).
    - On **`Blind Setup A All 3 Caps` (`424` test items / `322` clusters)**: `CoVoI` significantly beats `Cascade+OwnDP` (`+0.393, p_Holm=0.0350`), `NetVoI+DP` (`+0.630, p_Holm=0.0045`), `SC-Naor` (`+0.648, p_Holm=0.0025`), and `KL-PBD+` (`+1.139, p_Holm=0.0025`), while statistically tying `JG+OwnDP` (`+0.133, p_Holm=0.3643`).
  - **T5 Hard-Budget & T6 Pareto (`B=300` re-simulated)**: Under `0` hard-cap violations, `CoVoI` matches `Cascade+OwnDP` under **Matched Actual Consumption** (`10–35/100`: `80.76% vs 81.08%`) and escapes `JG+OwnDP`'s `66.5%` ceiling. Inside `[0.32, 13.75]`, `CoVoI` achieves `+0.71` higher AU-SEF (`[-0.82, +1.54]`), passes pre-specified **non-inferiority vs `Cascade+OwnDP`** (`margin=-1.5 pp`, `CI_low=-0.816 pp`, `p_NI=0.0100`), and significantly leads `JG+OwnDP` (`+12.88 [+8.66, +15.38]`), `NetVoI+DP` (`+2.27 [+0.35, +4.29]`), and `KL-PBD+` (`+12.59 [+7.34, +16.55]`).
- **Scope Limits, Non-Significant Findings & Failure Audit**:
  - On **`Blind Setup B`** (`322` test clusters) under full queue re-simulation from `q_0=0`, `CoVoI` maintains positive point margins over all baselines (`Main +0.161..+0.368`; `All 3 Caps +0.166..+0.324`), but Holm-adjusted re-simulated CIs vs `Cascade+OwnDP`, `NetVoI+DP`, `JG+OwnDP`, and `SC-Naor` span `0` (`p_Holm = 0.066..0.357`; only `KL-PBD+` is Holm-significant at `p_Holm=0.0025`).
  - Specific negative cells: weak `Qwen3-8B` `ShARC_Blind 2/2` (`1.109 vs KL-PBD+ 2.742 / 2.574`, `MandMiss 36.6% vs 1.9%` due to weak-front-end FNR); `MediQ_Blind` (`-1.7%` test ASK lift); `T5 B=30` cal grid search under-utilization (`52%` vs Cascade `65%`).
  - **External Validity Proxy Caveat**: Setup A uses `deepseek-v4.1-flash-1017` as an LLM specialist proxy and Setup B uses simulated Oracle (`p_e=0.90`); neither equals human clinical/legal deployment.
  - **Approved phrasing**: Report `Public-4` Holm significance, `Blind Setup A` (`All 3 Caps`) Holm significance vs `Cascade/NetVoI/SC-Naor/KL-PBD+`, Setup B positive point estimates with non-significant re-simulated CIs against `+OwnDP` baselines, non-inferiority (`-1.5 pp`) rather than strict equivalence vs `Cascade+OwnDP` on Pareto safety, and full failure/proxy caveats.

---

## 2. T7 Frozen-Method Boundary Log (No Changes Implemented)

Per protocol T7, frozen **`CoVoI`** (`HEB kappa=8.0`, `Guard lam=0.90, alpha0=2.0, beta0=1.0, min_obs=4`, `Pi lam=0.94, w=8.0`) was left **unchanged**. Three concrete engineering boundaries were recorded for any future `CoVoI-v2` release (which would require separate re-freezing and independent test data):
1. **Severe-congestion Guard lag**: `Guard` waits `min_obs=4` delayed feedbacks before discounting `p_ovr`, yielding positive `Guard` gain vs `w/o Guard` (`+0.73` to `+1.91`) yet trailing `Static Self-Consistent OFF` in `TauBench_Blind 1/3, 1/5` (`-1.075, -0.910`).
2. **Medium hard-budget under-utilization (`T5`)**: Multi-seed calibration grid search reduced low-budget under-utilization at `B=10, 20` (`76%, 66%`), but `B=30` remains conservative (`52%` realized `15.7/100`), lowering same-cap recall vs `Cascade+OwnDP` (`37.1% vs 45.7%`), though matched-actual-consumption curves coincide (`47.02% vs 47.10%` at `20/100`).
3. **Weak-8B low-congestion FNR (`ShARC_Blind Setup A 2/2`)**: When a small open-weight front-end has high missed-escalation rate (`36.6%`) under ample specialist service (`2/2`), aggressive early deferral (`KL-PBD+`) dominates (`-1.465`).

---

## 4. Baseline Reproduction Fidelity & 0-API Sensitivity Audit ([`baseline_fidelity_audit.md`](./baseline_fidelity_audit.md))

| Baseline | Fidelity Status | Exact Scope / Adaptation Verified | Quantitative Sensitivity Impact (Before -> After, 20 Seeds) |
| :--- | :--- | :--- | :--- |
| `Entropy-ASK (Proxy)` & `Consensus-DEFER (Proxy)` | Heuristic Proxy (Fixed `ent>0.45` / `maj<3`; shared `clarify_q` gating) | Renamed cleanly from `ADEPT`/`DREAM` in two-block main table; `Entropy-ASK` blocked on empty `clarify_q` (`38/58` MediQ, `10/20` MediQ_Blind). | Tuning thresholds strictly on `cal_probed`: `Entropy-ASK` `-1.850 -> -1.850` (`+0.000` Public-4); `Consensus-DEFER` `-0.998 -> +1.201` (Public-4, still `-2.872` below `CoVoI 4.073`). |
| `ACL-2026-VoI (Live)` & `NetVoI+DP` | Adapted 1-candidate 1-step baseline (`100%` parse rate); `NetVoI+DP` uses `SharedDP` | Table label corrected from `+OwnDP` to `+SharedDP`. Tested true self-consistent `NetVoI+OwnDP` (Bellman backup following 1-step NetVoI ASK). | `NetVoI+DP`: `3.708 -> 3.702` (`-0.006` Public-4); `3.028 -> 3.002` (`-0.026` Blind B); `1.961 -> 1.935` (`-0.026` Blind A). Macro ranking completely invariant. |
| `KL-PBD / KL-PBD+ (Warm, 2C)` | High-fidelity paper implementation (`arXiv:2610.15128` KL-LCB + delayed feedback) | Paper assumes geometric service DP (`p_serve=1/I, b_max=max(12, 6C)`). Tested exact deterministic periodic-drain phase DP (`b_max=22`). | Periodic DP lifts `KL-PBD+` slightly (`2.446 -> 2.524` Public-4 Main, `+0.078`; `1.766 -> 1.825` Blind B; `1.845 -> 1.914` Blind A), leaving `CoVoI` margins `+1.36` to `+1.55` intact. |
| `Queue-Aware CoT` (`E1-1`) | Live API prompting (`100%` parse rate, 2 domains, 1 order) | Corrected `main_native_vs_dp_benchmark.md` §3 to compare `Qwen/Qwen3-8B` strictly vs same-backbone `E1-3` `CoVoI` (no cross-backbone `Qwen3.5` subtraction). | Same-backbone `Qwen3-8B` `CoVoI` leads `Queue-CoT` on `MediQ` (`+5.286` at `2/2`, `+1.055` at `1/3`) and `ContractNLI` (`+5.736` at `2/2`, `+0.684` at `1/3`). |

---

## 3. Summary of Key Methodological Upgrades: `07_acl_reinforcement` vs. `08_acl_rigor_t1_t6`

| Dimension | Prior Archive (`07_acl_reinforcement`) | Upgraded Rigor Archive (`08_acl_rigor_t1_t6`) | Verified Empirical Difference |
| :--- | :--- | :--- | :--- |
| **Exp 4 Split Accounting** | Referred broadly to `628` formal blind samples in text | Explicit decomposition: `72` Smoke (`56e`), **`204` Cal (`155e`)**, **`424` Test (`322` independent clusters)** | Zero ambiguity between Cal vs Test denominators |
| **T3 Bootstrap Estimator** | Fixed-trace item-weighted pooled (`p=0.0000` possible) | Full stream re-simulation from `q_0=0` under stratified cluster resampling + CRN, equal-weight Macro-4 estimand, finite $p \ge 1/(B+1)$ + MC SE | Properly captures sequential queue spillover variance: `Blind Setup B vs Casc+OwnDP` CI widens from `[+0.067, +0.355]` (`p=0.013`) to `[-0.055, +0.389]` (`p_Holm=0.3028`), while `Public-4` remains Holm-significant vs all 5 (`p_Holm <= 0.0260`) |
| **T1 Prediction Hygiene** | Post-hoc `_prop5b_local_threshold` used test accuracy & realized mean $Q$; only `ContractNLI` & `MediQ` (`TP=3`) | Strictly cal-only & SHA-256 locked (`t1_prediction_lock.json`) BEFORE test evaluation; extended to independent `ShARC_Blind` (`TP=13`) & `TauBench_Blind` (`TP=16`) + paired CF checkpoints | Independent Clean-Cal 3-class Acc `74.0%` (`Decisive 80.0%` vs Queue-Blind `42.0%`), `TauBench_Blind` Local CF Acc `77.4%` (`177` pts) |
| **T2 Stage-2 OFF Counterfactual** | `Branch-only OFF` (`s2_off=True`) masked `post_ovr_conf` only at execution | `Self-Consistent OFF` reconstructs merged 2-branch calibration, DP, pre-ASK VOI, execution & 2-bin Pi (`max_abs_diff = 0.0` invariance) | Separates replanning gain (`+1.095` on `TauBench_Blind 2/2`) from execution gain & Guard gain |
| **T4–T6 Frontier Rigor** | Single-order E2-B bisection; fixed-env E2-C point estimates without CI or `KL-PBD+` overlap | T4 `Controlled Full` & `Pure Core` + `B=1000` re-sim CIs (`1/5` reconciled); T5 37-pt cal grid + matched-consumption overlap; T6 `B=300` frontier re-sim CIs + 6-method (`KL-PBD+`) overlap + `-1.5 pp` non-inferiority test | Reconciles `1/5` (`CtrlFull 2.064 vs 2.067` from Guard+HEB); confirms T6 non-inferiority vs `Cascade+OwnDP` (`CI_low = -0.816 > -1.5 pp, p_NI=0.0100`) |
