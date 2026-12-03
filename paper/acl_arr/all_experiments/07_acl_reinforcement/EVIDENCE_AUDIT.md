# Evidence & Claim Audit: ACL ARR Core Reinforcement Suite (Exp 1–4)

> [!NOTE]
> **Superseded Rigor & Statistical Audit (`08_acl_rigor_t1_t6`)**: An independent methodological reinforcement (T1–T7: pre-locked calibration-only Prop 5B prediction & counterfactual verification, Self-Consistent Stage-2 OFF, re-simulated equal-weight macro cluster bootstrap preserving queue dependence with finite $p \ge 1/(B+1)$, Controlled Full vs Pure Core capacity sweep, multi-seed budget grid search + matched actual consumption, and Pareto CIs/non-inferiority) is archived in [`08_acl_rigor_t1_t6/EVIDENCE_AUDIT.md`](../08_acl_rigor_t1_t6/EVIDENCE_AUDIT.md). This historical file is preserved intact for old-vs-new traceability.

> **Scope & Integrity Verification**
> - **Frozen Core Protection**: Zero edits to `controller.py`, `external_baselines.py`, `probe_profiles.py`, `anonymized_release/*`, root `tests/*`, or `00_ijcai2027_frozen_core/*`.
> - **Method Freezing**: All blind experiments verified SHA-256 lock [`exp4_freeze_lock.json`](./exp4_freeze_lock.json) (`CoVoI`: `HEB kappa=8.0`, `Online Guard lam=0.90/a=2/b=1/min_obs=4`, `Online Pi lam=0.94/w=8.0`, `c_ask=1.5, c_defer=2.0, gamma=0.85`).
> - **Approved API Models Only**: `deepseek-v4.1-flash-1017` (TokenRhythm) and `Qwen/Qwen3-8B` (SiliconFlow); `0` calls to excluded models.
> - **Full Negative-Result Preservation**: Every negative/tie cell, weak-LM failure mode, calibration utilization mismatch, and theory-vs-empirical boundary gap is reported below verbatim.

---

## Claim 1: Coupled VoI & Bellman DP Provide Distinct, Attributable Gains Without Auxiliary Confounding (**Exp 1**)

- **Evidence File**: [`exp1_factorial.md`](./exp1_factorial.md) (`exp1_factorial.json`), [`tab_exp1_factorial.tex`](../../tables/tab_exp1_factorial.tex)
- **Attribution Protocol**:
  - Every strategy uses its **own self-consistent Bellman DP** (`OwnDP`: `policy_mode='cascade' / 'joint_greedy' / 'tri_voi'`) rather than borrowing `CoVoI`'s DP table (`SharedDP` logged separately in JSON).
  - Auxiliary modules are strictly separated into **Table 1A (Pure Core 3×2: shared HEB $\kappa=8$, online modules OFF)** and **Table 1B (Controlled Full 3×2: shared HEB $\kappa=8$, structurally applicable online modules enabled symmetrically for all strategies)**.
- **Verified Findings (Macro-4 Mean Across `MediQ`, `ContractNLI`, `ShARC_B`, `TauBench_B`; 20 paired seeds)**:
  1. **Strategy advantage (`Coupled VoI` vs `Calibrated Cascade`, under `OwnDP`)**:
     - Under low congestion (`Cap=2/2`), `VoI+DP` outperforms `Casc+OwnDP` by **`+0.384`** (`4.662 vs 4.278`) at `c_ask=1.5` and **`+0.971`** (`4.388 vs 3.418`) at `c_ask=3.0` in Pure Core (`+0.353` and `+0.982` in Controlled Full), because Cascade unconditionally clarifies `obs_missing=True` items whereas Coupled VoI prunes redundant `ASK` queries via pre-ASK EVOI screening.
  2. **Strategy advantage (`Coupled VoI` vs `Joint-Greedy`, under `OwnDP`)**:
     - Under moderate-high congestion (`Cap=1/3`), `VoI+DP` beats `JG+OwnDP` by **`+0.327`** (`3.462 vs 3.135`, `c_ask=1.5`) and **`+0.232`** (`2.659 vs 2.427`, `c_ask=3.0`) in Pure Core, expanding to **`+0.454`** and **`+0.418`** in Controlled Full, because Joint-Greedy lacks Stage-2 post-ASK escalation routing.
  3. **Bellman DP pricing effect (`OwnDP` vs `Naor`) & interaction**:
     - Under `Cap=1/3`, `OwnDP` lifts `Coupled VoI` by **`+0.286`** (`c_ask=1.5`) and **`+0.469`** (`c_ask=3.0`) in Pure Core (`+0.304` / `+0.454` in Controlled Full), with positive strategy×pricing DiD interaction (`+0.076` / `+0.259` Pure Core; `+0.062` / `+0.212` Controlled Full).
  4. **Honest Boundary / Negative Finding in `Pure Core` (`Cap=1/5`)**:
     - With all online modules OFF (`Table 1A`), `JG+OwnDP` (`2.026` at `c=1.5`, `1.228` at `c=3.0`) beats static `VoI+DP` (`1.935`, `1.075`) and `Casc+OwnDP` (`1.937`, `1.076`) because unguarded Stage-2 false positives trigger downstream queue starvation under severe capacity scarcity (`1/5`).
     - In `Table 1B (Controlled Full)` with Online Guard enabled for both `Cascade` and `CoVoI`, both recover **`+0.129–0.130`** (`VoI+DP=2.064`, `Casc+OwnDP=2.067`) and surpass `JG+OwnDP` (`1.953`) by **`+0.111`** (`+0.213` at `c_ask=3.0`). Under `1/5`, `VoI+DP` and `Casc+OwnDP` essentially tie (`-0.003`), as extreme queue costs push both toward the same Stage-2-guarded clarification regime.

---

## Claim 2: `CoVoI` Dominates Resource-Constrained Performance Frontiers & Matches Cascade Recall at Fixed Queue (**Exp 2, Upgraded Figure 3**)

- **Evidence File**: [`exp2_frontiers.md`](./exp2_frontiers.md) (`exp2_frontiers.json`), [`fig3_decision_frontiers.pdf`](../../figs/fig3_decision_frontiers.pdf), [`figS_frontiers_per_domain.pdf`](../../figs/figS_frontiers_per_domain.pdf), [`tab_exp2_frontiers.tex`](../../tables/tab_exp2_frontiers.tex)
- **Verified Findings**:
  1. **E2-A `Capacity–Utility` (20 paired seeds)**:
     - **`CoVoI` ranks #1 at ALL 6 service schedules**: `1/1: 4.840`, `2/2: 4.631`, `1/2: 4.313`, `1/3: 3.515`, `1/4: 2.650`, `1/5: 2.064`.
     - Explains the static `Cap=1/3` optical illusion: `1/3` is the narrow crossover where `Cascade+OwnDP` comes closest (`-0.169`), whereas at `1/1` & `2/2` `CoVoI` leads by **`+0.479`** / **`+0.353`** (with higher Recall: `92.2%/91.4%` vs `87.1%/86.3%`) and at `1/4` & `1/5` `CoVoI` leads `Cascade+OwnDP` by **`+0.257`** / **`+0.256`** while keeping queues **`~33–35%`** shorter (`3.16 vs 4.89`; `4.21 vs 6.25`).
     - Comparing `1/1` vs `2/2` (identical mean rate $\mu=1.0$, batch interval $I=1$ vs $I=2$): batch lag drops `CoVoI` slightly (`4.840 -> 4.631`), less than `JG+OwnDP` (`-0.240`) or `KL-PBD+` (`-0.287`).
  2. **E2-B `Budget–Quality` (Zero-leakage calibration bisection, 10 seeds)**:
     - At `B=40–50/100`, `CoVoI` routes Stage-2 escalations (`Mand Recall 75.0% -> 84.6%`, `True U=4.04 -> 4.43`), escaping `JG+OwnDP`'s **`68.0%`** recall ceiling and beating `Cascade+OwnDP` utility at `B=50` (`4.43 vs 4.16`).
     - **Honest Resource Accounting Caveat**: At tight budgets (`B=10, 20, 30 / 100`), zero-leakage calibration bisection yields lower realized utilization on `CoVoI` (`34%, 47%, 76%` of $B_{\mathrm{cap}}$) than `JG+OwnDP` (`64%, 73%, 91%`), which gives `JG` higher raw recall at `B=10–30` (`13.9% / 30.9% / 55.8%` vs `7.7% / 22.2% / 52.2%`). Both target budget $B$ and actual deferral consumption are reported side-by-side.
  3. **E2-C `Safety–Efficiency Frontier` (`Cap=1/3`, Strict Common-Overlap AU-SEF, No Extrapolation)**:
     - Inside the strict global 5-method common overlap `Mean Q in [0.400, 13.753]`, **`CoVoI` achieves #1 AU-SEF = `82.21%`** (`Cascade+OwnDP 81.50%`, `SC-Naor 80.11%`, `NetVoI+DP 79.12%`, `JG+OwnDP 69.71%`).
     - **Direct Answer to Queue-vs-Recall Critique**: Against `Cascade+OwnDP` across pairwise overlap `[0.320, 13.753]`, `CoVoI` achieves **`+0.70%` higher overall AU-SEF** and **statistically indistinguishable `Mandatory Recall` at every matched queue point `Q in {0.5, 1.0, 2.0, 3.0}`** (`+0.06%, -0.10%, -0.13%, +0.08%`), while dominating `JG+OwnDP` by **`+3.59%` to `+8.88%`** (`+12.87%` AU-SEF). `CoVoI` reduces queue without sacrificing matched-queue safety.

---

## Claim 3: Stage-2 Reliability × Congestion Exhibits a 2D Phase Transition Mitigated by Online Guard (**Exp 3**)

- **Evidence File**: [`exp3_2d_intervention.md`](./exp3_2d_intervention.md) (`exp3_2d_intervention.json`), [`fig_exp3_2d_phase_transition.pdf`](../../figs/fig_exp3_2d_phase_transition.pdf), [`tab_exp3_2d_intervention.tex`](../../tables/tab_exp3_2d_intervention.tex)
- **Engineering & Theoretical Precision**:
  - `EXACT_S2OFF_SIM` verified by unit test `test_exact_s2off_zero_stage2_override_deferrals` (`0` Stage-2 override deferrals).
  - Stage-2 precision and recall are reported strictly on Stage-2 ASK-eligible candidates (`obs_missing=True, post_missing=False`).
  - **Prop. 5B Local Theoretical Threshold vs Global Empirical Reversal (No Forced Alignment)**:
    - On `ContractNLI (Clean-Cal -> Noisy-Test)`: local Bellman threshold $\eta_{\mathrm{local}}^*(q)$ rises monotonically with congestion (`2/2: 14.2% -> 1/2: 37.8% -> 1/3: 82.9% -> 1/4: 88.0% -> 1/5: 88.9%`). Globally, $\Delta U = U(\text{S2-ON}) - U(\text{S2-OFF})$ is all-positive at `2/2` (`+0.80..+0.88`) and `1/2` (`+0.10..+1.10`), crosses zero empirically at **`eta*_emp = 77.4%`** under `Cap=1/3` (`-1.84` at `50%` to `+0.51` at `89.4%`), and turns all-negative at `1/4` (`-2.39..-0.37`) and `1/5` (`-2.23..-0.49`). The ~5.5 pp gap (`77.4%` vs `82.9%`) reflects stream-level endogenous queue dynamics beyond single-step state pricing.
    - On `MediQ (Clean-Cal -> Noisy-Test)`: because only `3` test items satisfy `obs_missing=True, post_missing=False, mandatory=True`, absolute Stage-2 swings are much smaller (`-0.02..+0.17`), though `Cap=1/3` still crosses zero at **`53.7%`** (`eta_local* = 61.6%`).
  - **Online Guard Protection**: At `ContractNLI Cap=1/3, 50% prec`, `CoVoI` maintains **`2.776`** utility vs `Stage-2 ON = 0.858`, `CoVoI w/o Guard = 0.858`, `Cascade+OwnDP = 0.858`, and `Stage-2 OFF = 2.695` (`+1.918` over unguarded Stage-2). Under `Matched Noisy-Cal` (in JSON), both `Stage-2 ON` and `CoVoI` adapt via calibrated `p_ovr`, leaving smaller incremental guard delta.

---

## Claim 4: Generalization Under Frozen Pre-Registered Holdout & Scope Boundaries (**Exp 4 Tier-0 + Tier-1**)

### 4A. Exp 4 Tier-0 (`0 API`, 30 Non-20-Cell Trajectory Cells, 20 Paired Seeds)
- **Evidence File**: [`exp4_tier0_offline.md`](./exp4_tier0_offline.md)
- **Overall Pooled (`ALL`, 30 cells, Holm–Bonferroni `B=5,000` Cluster Bootstrap)**:
  - **`CoVoI = 3.334`** beats **all 5 baselines at `p_holm = 0.0000`**: vs `Cascade+OwnDP` **`+0.149`** `[+0.077, +0.221]`, `JG+OwnDP` **`+0.302`** `[+0.229, +0.376]`, `NetVoI+DP` **`+0.243`** `[+0.163, +0.327]`, `SC-Naor` **`+0.306`** `[+0.232, +0.381]`, `KL-PBD+` **`+0.783`** `[+0.663, +0.902]`.
- **Single-Cell Wins & Explicit Failures**: `13/30` single-cell wins (`Mean Pos Regret = 0.128`, `Worst Regret = 1.417`). Losses cluster cleanly on (i) weak `Qwen3-8B` Setup A trajectories (`ShARC_SetupA Qwen8B 1/3: -1.417, 2/2: -0.527`; `ContractNLI_SetupA Qwen8B 1/3: -0.276`) and (ii) legacy high-noise `MediQ_Holdout` (`-0.13` to `-0.46`).

### 4B. Exp 4 Tier-1 Frozen Entity-Disjoint Blind Holdout (Phase C Smoke -> Phase D Full)
- **Evidence Files**: [`exp4_smoke_report.md`](./exp4_smoke_report.md), [`exp4_blind_holdout.md`](./exp4_blind_holdout.md), [`fig_exp4_blind_ci.pdf`](../../figs/fig_exp4_blind_ci.pdf), [`tab_exp4_blind_holdout.tex`](../../tables/tab_exp4_blind_holdout.tex)
- **Data Integrity & Smoke**: `0` historical overlap, `0` smoke-vs-blind overlap, `0` cal-vs-test overlap, `0` Q4 upfront leaks across all 4 domains (`MediQ_Blind` `20/60/120`, `ContractNLI_Blind` `16/48/108`, `ShARC_Blind` `20/60/120`, `TauBench_Blind` `16/36/76`). Smoke passed 5/5 engineering/budget gates (`100.0%/100.0%` parse, `0.0%` 451). Full blind Phase D also hit **`100.0%/100.0%`** parse and `0.0%` 451 (`¥5.95` incremental API spend, `< ¥9.50` cap).
- **Setup B (`deepseek-v4.1-flash-1017 -> Senior Oracle`, 20 paired seeds, 322 entity clusters)**:
  - **Highest Macro Mean Utility**: **`3.189`** (`{2/2, 1/3}`) vs `NetVoI+DP 3.028`, `Cascade+OwnDP 2.983`, `SC-Naor 2.950`, `JG+OwnDP 2.821`, `KL-PBD+ 1.766` (**`2.589`** across `{2/2, 1/3, 1/5}`, `7/12` cell wins, `Mean Pos Regret = 0.088`, `Worst Regret = 0.358`).
  - **Pooled Cluster Bootstrap (`All 3 Caps`, Holm–Bonferroni)**: `CoVoI` significantly beats `Cascade+OwnDP` (`+0.208, p_holm=0.0132`), `JG+OwnDP` (`+0.304, p_holm=0.0016`), `KL-PBD+` (`+1.656, p_holm=0.0000`), and leads `SC-Naor` (`+0.237, p_raw=0.0272, p_holm=0.0544`) and `NetVoI+DP` (`+0.169, p_raw=0.0724, p_holm=0.0724`) directionally.
  - **Setup B Failure Analysis**: `MediQ_Blind` had `-1.7%` test ASK lift (`71.7% -> 70.0%`), so clarification barely helps and early-defer `KL-PBD+` edges `CoVoI` (`-0.148` at `2/2`, `-0.298` at `1/3`); `TauBench_Blind 2/2` (`4.767 vs 4.953`) lost slightly (`0.0%` MandMiss for both) due to minor cal-to-test over-ASK (`36` cal items).
- **Setup A (`Qwen/Qwen3-8B -> deepseek-v4.1-flash-1017`, 20 paired seeds, 322 entity clusters)**:
  - **Highest Macro Mean Utility**: **`2.501`** (`{2/2, 1/3}`) / **`1.745`** (`All 3 Caps`, `8/12` cell wins — winning `3/4` at `Cap=1/3` and **`4/4` at `Cap=1/5`**).
  - **Pooled Cluster Bootstrap (`All 3 Caps`, Holm–Bonferroni)**: `CoVoI` beats `Cascade+OwnDP` (**`+0.423, p_holm=0.0000`**), `NetVoI+DP` (**`+0.588, p_holm=0.0000`**), `SC-Naor` (**`+0.661, p_holm=0.0000`**), and `KL-PBD+` (**`+0.954, p_holm=0.0008`**), while matching `JG+OwnDP` (`+0.110, p=0.420`).
  - **Setup A Failure Analysis**: `ShARC_Blind 2/2` (`1.109 vs KL-PBD+ 2.574`, `delta=-1.465`, `MandMiss 36.6% vs 1.9%`) drives the overall tie vs `JG+OwnDP` and confirms the **weak-8B low-congestion boundary**: when `Qwen3-8B` has high diagnostic FNR under zero congestion (`2/2`), aggressive SC-threshold deferral (`KL-PBD+`) captures safety cleanly, whereas under congestion (`1/3`, `1/5`), `KL-PBD+` collapses (`-1.627`, `-2.485`) and `CoVoI` regains #1 (`-0.165`, `-0.838`).

---

## Summary Verdict for ACL ARR Submission

1. **Ready & Strongly Supported Claims**:
   - Coupled VoI + Bellman DP mechanisms are cleanly disentangled from auxiliary modules (`Exp 1` Table 1A & 1B).
   - `CoVoI` is #1 across the entire `1/1 -> 1/5` capacity spectrum, leads strict no-extrapolation common-overlap AU-SEF (`82.21%`), and matches `Cascade+OwnDP` recall at equal queue lengths while pruning redundant clarifications (`Exp 2`).
   - Stage-2 precision × congestion phase transition and Online Guard protection are causally verified across two domains with explicit separation of Prop. 5B local threshold and global stream reversal (`Exp 3`).
   - Under frozen SHA-256 lock on 628 entity-disjoint unseen items across 4 domains and both Setup A & B, `CoVoI` achieves highest overall macro utility, tiny regret (`0.088` in Setup B), and significant pooled gains (`Exp 4`).
2. **Explicit Scope Boundaries (Include in Limitations / Analysis §6)**:
   - Gains require non-negative ASK lift (`MediQ_Blind` `-1.7%` test ASK lift favors early-defer heuristics).
   - Weak 8B front-ends under zero congestion (`2/2`) with high diagnostic FNR suffer missed escalations relative to aggressive deferral (`KL-PBD+`), whereas `CoVoI`'s advantage dominates once capacity tightens (`Cap <= 1/3`).
   - Calibration-only bisection yields imperfect budget utilization matching under very tight budgets (`B=10–20/100`).
