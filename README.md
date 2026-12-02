# CoVoI: Queue-Coupled Value-of-Information Control for Three-Party Collaborative Decision Making

**English** | [简体中文](./README_zh.md)

**Active Branch**: `acl-arr-jan` — **ACL January ARR Long Paper Workspace** (`acl.sty`, 8-page main body; frozen IJCAI 2027 submission artifacts are preserved separately on branch `archive/ijcai2027-submission` and tag `v2026-ijcai2027-final`).

**Single Source of Truth for All Experiments**: [`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)

---

## Unified `CoVoI` Framework (Zero-Oracle Deployment)

`CoVoI` coordinates three parties in real-time human-AI / multi-model triage streams:
1. A **Requester** (patient, legal submitter, policy applicant, or retail customer) whose upfront ticket may lack decisive facts;
2. A **Front-End LLM** (e.g., `Qwen3.5-35B`, `DeepSeek-V3.2`, `deepseek-v4.1-flash-1017`, or `Qwen/Qwen3-8B`) choosing among three coupled actions `{ACT, ASK, DEFER}`;
3. A **Capacity-Constrained Specialist / Escalation Server** draining at periodic rate $C / I$ under finite-horizon Bellman shadow pricing ($\Delta V(q)$).

`CoVoI` operates as a **single unified algorithm** combining four mechanisms (100% oracle-free at test time, implemented canonically in [`paper/acl_arr/covoi_unified.py`](./paper/acl_arr/covoi_unified.py)):
- **`2C-Self` Coarse Diagnostic**: Replaces 5-call probing with a 2-call sufficient statistic (cutting lazy tokens by `2.18x–2.70x` vs. `SC-Naor`) and strictly local `post_missing` self-signals.
- **Hierarchical Empirical-Bayes (HEB, $\kappa=8.0$) Calibration**: Smoothly shrinks 2D `(obs_missing, obs_pot_ovr)` calibration probabilities toward their parent 1D `(obs_missing or obs_pot_ovr, False)` estimates with weight $w_b = n_b / (n_b + \kappa)$, stabilizing small-sample buckets without cross-validation overhead.
- **Online Delayed-Feedback Proposition 5B Soft Guard** (`lam=0.90, alpha0=2.0, beta0=1.0, min_obs=4`): Under congestion ($C/I < 1$), updates a discounted Beta posterior $\hat{\eta}_{\mathrm{ovr}}(t)$ strictly at exact drained Stage-2 completion steps and softens Stage-2 override trust toward $p_{\mathrm{clear}}$ ($p_{\mathrm{ovr}}^{\mathrm{eff}} = \hat{\eta}_{\mathrm{ovr}} p_{\mathrm{ovr}} + (1 - \hat{\eta}_{\mathrm{ovr}}) p_{\mathrm{clear}}$).
- **Online Zero-Delay Self-Branch Update** (`pi_lam=0.94, w=8.0`) + **Periodic-Drain Bellman DP**: Tracks post-clarification outcome branches `(p_res, p_ovra, p_no)` online from local self-signals and prices queue externalities via $\Delta V(q)$.

Across the full 20-cell benchmark matrix (4 Public Domains + 3 Cross-Family Personas + 4 High-FPR Stress Suites), unified **`CoVoI`** achieves the highest 20-cell mean utility (`3.515` vs. `3.329` w/o Online & HEB) and slashes worst-case regret vs. the best external baseline by **over 5x** (`0.144` vs. `0.774`), without requiring any extra LLM API calls (`¥0.00`).

---

## Verified 4-Domain & Diagnostic Experiment Catalog

All experimental logs, tables, figures, manifests, and trajectories live under [`paper/acl_arr/`](./paper/acl_arr/):

| Folder | Scope | Key Verified Findings (Unified `CoVoI`) |
| :--- | :--- | :--- |
| [`paper/acl_arr/all_experiments/01_acl_0api_diagnostics/`](./paper/acl_arr/all_experiments/01_acl_0api_diagnostics/acl_0api_report.md) | 0-API Deep Diagnostics (`E0-1`..`E0-5`) + 20-Cell Ablation & $\kappa$ (`covoi_ablation_and_kappa`) | Under `Cap=1/3`, Protocol I: `ContractNLI CoVoI = 2.947` (beats all baselines, `Miss%` `47.3% -> 22.3%`, `Waste%` `22.0% -> 8.0%`, `2.18x` token speedup); `MediQ CoVoI = 3.548` (`2.70x` speedup); wins all 4 bursty arrival regimes; `20-cell` mean `3.515`, worst regret `0.144`. |
| [`paper/acl_arr/all_experiments/02_e1_1_queue_cot/`](./paper/acl_arr/all_experiments/02_e1_1_queue_cot/e1_1_queue_cot.md) | `E1-1`: Queue-Aware CoT baseline (`MediQ` & `ContractNLI`) | `100.0%` parse rate across 8 tracks, yet explicit queue prompting collapses under `Cap=1/3` congestion (`ContractNLI` `Q=17.01, U=-2.552` vs `CoVoI +2.947`; `MediQ` `Q=9.26, U=+0.867` vs `+3.548`). |
| [`paper/acl_arr/all_experiments/03_e1_2_sharc/`](./paper/acl_arr/all_experiments/03_e1_2_sharc/e1_2_sharc_eval.md) | `E1-2`: **ShARC** policy-rule conversational triage (3rd public domain, tree-disjoint `60/240`, 0 leakage) | Human follow-up yields `+54.2%` (`DS-v4.1`) / `+51.7%` (`Qwen3-8B`) ASK lift. Setup B leads (`Cap=2/2 CoVoI = 3.762` rank 1 vs `JG+DP 3.631`, `SC-Naor 3.403`; `Cap=1/3 CoVoI = 2.290` vs `KL-PBD+ -0.574`). |
| [`paper/acl_arr/all_experiments/04_e1_3_qwen8b_public/`](./paper/acl_arr/all_experiments/04_e1_3_qwen8b_public/e1_3_qwen8b_public.md) | `E1-3`: Small-LM front-end (`Qwen/Qwen3-8B → DeepSeek-V3.2`) | `100.0%` parse across 600 items; `MediQ Cap=2/2 CoVoI = 3.575` (rank 1); `ContractNLI Cap=2/2 = 4.442`, `Cap=1/3 = -0.849` (vs `KL-PBD+ -0.894`, `SC-Naor -1.364`); reveals weak-front-end `shared_handoff` lower bounds. |
| [`paper/acl_arr/all_experiments/05_e1_4_user_personas/`](./paper/acl_arr/all_experiments/05_e1_4_user_personas/e1_4_strong_personas.md) | `E1-4` & `E1-4-Strong`: Cross-family user personas (`glm-5.3-flash` → `DS-v4.1` & `Qwen3-8B`) | `verbose_hedged` / `evasive` degrade Stage-2 signal systematically (`PostAcc` drops `52.7% -> 26.0%` on `8B`, `72.0% -> 38.7%` on `DS-v4.1`), while unified **`CoVoI`** dominates `Cap=1/3`: `cooperative = 2.038` (`+0.460` over `JG+DP 1.578`) and `evasive = 0.727` (`+0.359` over `JG+DP 0.368`). |
| [`paper/acl_arr/all_experiments/06_e1_5_taubench/`](./paper/acl_arr/all_experiments/06_e1_5_taubench/e1_5_taubench_eval.md) | `E1-5`: **τ-bench Retail** customer-service triage (4th public domain, user-disjoint `60/240`, 0 leakage) | Test ASK lift `+73.3%` (`DS`) / `+65.8%` (`8B`), `Q4` recall `100%`. Setup B `Cap=1/3 CoVoI = 5.461` (**beats all baselines**, `Cascade+DP 5.281`, `NetVoI+DP 5.233`, `KL-PBD+ 0.362`); Setup A `shared Cap=2/2 CoVoI = 7.685` (`+7.249` over `KL-PBD+ 0.436`). |
| [`paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/`](./paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/README.md) | Historical Read-Only Frozen IJCAI Snapshot | Preserves upstream frozen `Qwen3.5-35B` / `DeepSeek-V3.2` trajectories, `Prop. 5B` intervention curves, and parity baseline JSONs. |

---

## Repository Map & Quick Commands

- **Master Experiment Index**: [`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)
- **ACL Workspace Guide**: [`paper/acl_arr/README.md`](./paper/acl_arr/README.md)
- **Theorem Proofs & Glossary**: [`docs/theory/ijcai2027_three_theorem_proofs.md`](./docs/theory/ijcai2027_three_theorem_proofs.md), [`GLOSSARY.md`](./GLOSSARY.md), [`docs/related_work_and_baseline_matrix.md`](./docs/related_work_and_baseline_matrix.md)
- **Re-run Unified 0-API Suite, Ablation, and Morandi Figures/Tables (offline, ¥0.00)**:
  ```bash
  python paper/acl_arr/run_acl_0api_suite.py
  python paper/acl_arr/run_covoi_ablation_suite.py
  python paper/acl_arr/generate_acl_0api_assets.py
  ```
- **Run Unified `CoVoI` & Manifest Invariant Tests** (note: legacy IJCAI root `tests/` validates the archived snapshot on `archive/ijcai2027-submission`):
  ```bash
  pytest paper/acl_arr/test_covoi_unified.py
  ```
