# CoVoI: Queue-Coupled Value-of-Information Control for Three-Party Collaborative Decision Making

**English** | [简体中文](./README_zh.md)

**Active Branch**: `acl-arr-jan` — **ACL January ARR Long Paper Workspace** (`acl.sty`, 8-page main body; frozen IJCAI 2027 submission artifacts are preserved separately on branch `archive/ijcai2027-submission` and tag `v2026-ijcai2027-final`).

**Single Source of Truth for All Experiments**: [`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)

---

## Core Framework & Positioning (`CoVoI` / `CoVoI-Guard` / `CoVoI-Full`)

`CoVoI` coordinates three parties in real-time human-AI / multi-model triage streams:
1. A **Requester** (patient, legal submitter, policy applicant, or retail customer) whose upfront ticket may lack decisive facts;
2. A **Front-End LLM** (e.g., `Qwen3.5-35B`, `DeepSeek-V3.2`, `deepseek-v4.1-flash-1017`, or small `Qwen/Qwen3-8B`) selecting among three actions `{ACT, ASK, DEFER}`;
3. A **Capacity-Constrained Specialist / Escalation Server** (frontier LLM or senior human officer) draining at periodic rate $C / I$ under finite-horizon Bellman shadow pricing ($\Delta V(q)$).

Key algorithmic modules (100% Zero-Oracle at deployment):
- **`CoVoI`** (`2C-Self + Bellman DP`): Replaces 5-call probing (`Tri-VoI-L2D`) with a 2-call coarse sufficient statistic (cutting lazy tokens by **53.7%–66.3%** across `v1-Clean`/`v2`/`MediQ`/`ContractNLI`), uses strictly local `post_missing` self-signals, and computes finite-horizon periodic-drain shadow prices $\Delta V(q)$.
- **`CoVoI-Guard`**: Congestion-gated out-of-bootstrap (OOB) Stage-2 deferral safety switch checking whether post-clarification override precision $\eta_{\mathrm{ovr}}$ exceeds the starvation threshold $\eta^*(q)$ (**Proposition 5B**).
- **`CoVoI-Full`**: Zero-leakage OOF 1D/2D granularity selector + OOB `CoVoI-Guard`.

---

## Verified 4-Domain & Diagnostic Experiment Catalog

All experimental logs, tables, figures, manifests, and trajectories live under [`paper/acl_arr/`](./paper/acl_arr/):

| Folder | Scope | Key Verified Findings |
| :--- | :--- | :--- |
| [`paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/`](./paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/) | Frozen IJCAI-27 core (`MediQ`, `ContractNLI`, `v1`–`v3`, theory) | Under `Cap=1/3`, Protocol I: `MediQ CoVoI-Full = 3.611`, `ContractNLI CoVoI-Full = 3.241` (`+0.763` over best external baseline). |
| [`paper/acl_arr/all_experiments/01_acl_0api_diagnostics/`](./paper/acl_arr/all_experiments/01_acl_0api_diagnostics/acl_0api_report.md) | Issue #34 0-API diagnostics (`E0-1`..`E0-5`) | Decomposed safety/miss/token ledger (`2.18x–2.74x` lazy token speedup), risk-asymmetry sweep (`+1.623` at `|R-|/R+=3.0`), bursty arrival streams (wins all 4), and 5-model `CoVoI-Guard` audit. |
| [`paper/acl_arr/all_experiments/02_e1_1_queue_cot/`](./paper/acl_arr/all_experiments/02_e1_1_queue_cot/e1_1_queue_cot.md) | `E1-1`: Queue-Aware CoT baseline (`MediQ` & `ContractNLI`) | `100.0%` parse rate across 8 tracks, yet explicit queue prompting collapses under `Cap=1/3` congestion (`ContractNLI` `Q=17.01, U=-2.552` vs `CoVoI-Full +3.241`; `MediQ` `Q=9.26, U=+0.867` vs `+3.611`). |
| [`paper/acl_arr/all_experiments/03_e1_2_sharc/`](./paper/acl_arr/all_experiments/03_e1_2_sharc/e1_2_sharc_eval.md) | `E1-2`: **ShARC** policy-rule conversational triage (3rd public domain, tree-disjoint `60/240`, 0 leakage) | Human follow-up yields `+54.2%` (`DS-v4.1`) / `+51.7%` (`Qwen3-8B`) ASK lift. Setup B leads across Protocols I–III (`Cap=2/2` `3.767/3.780`; `Cap=1/3` `2.312/2.407` vs `KL-PBD+ -0.574`). |
| [`paper/acl_arr/all_experiments/04_e1_3_qwen8b_public/`](./paper/acl_arr/all_experiments/04_e1_3_qwen8b_public/e1_3_qwen8b_public.md) | `E1-3`: Small-LM front-end (`Qwen/Qwen3-8B → DeepSeek-V3.2`) | `100.0%` parse across 600 items; `MediQ Cap=2/2` `CoVoI-Full = 3.575` (OOF `1D`, rank 1); reveals weak-front-end calibration lower bounds under `Cap=1/3`. |
| [`paper/acl_arr/all_experiments/05_e1_4_user_personas/`](./paper/acl_arr/all_experiments/05_e1_4_user_personas/e1_4_strong_personas.md) | `E1-4` & `E1-4-Strong`: Cross-family user personas (`glm-5.3-flash` → `DS-v4.1` & `Qwen3-8B`) | `cooperative` / `verbose_hedged` / `evasive` degrade Stage-2 signal systematically (`PostAcc` drops `52.7% -> 26.0%` on `8B`, `72.0% -> 38.7%` on `DS-v4.1`), while `CoVoI` / `CoVoI-Full` keep queues controlled (`Cap=1/3` `cooperative` `1.332` vs `KL-PBD+ 0.204`). |
| [`paper/acl_arr/all_experiments/06_e1_5_taubench/`](./paper/acl_arr/all_experiments/06_e1_5_taubench/e1_5_taubench_eval.md) | `E1-5`: **τ-bench Retail** customer-service triage (4th public domain, user-disjoint `60/240`, 0 leakage) | Test ASK lift `+73.3%` (`DS`) / `+65.8%` (`8B`), `Q4` recall `100%`. Setup B `Cap=1/3` `CoVoI = 5.281` beats all baselines (`KL-PBD+ 0.362`); Setup A `shared Cap=2/2` `CoVoI = 7.685` beats `KL-PBD+` (`0.436`) by `+7.249`. |

---

## Repository Map & Quick Commands

- **Master Experiment Index**: [`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)
- **ACL Workspace Guide**: [`paper/acl_arr/README.md`](./paper/acl_arr/README.md)
- **Theorem Proofs & Glossary**: [`docs/theory/ijcai2027_three_theorem_proofs.md`](./docs/theory/ijcai2027_three_theorem_proofs.md), [`GLOSSARY.md`](./GLOSSARY.md), [`docs/related_work_and_baseline_matrix.md`](./docs/related_work_and_baseline_matrix.md)
- **Re-run 0-API Suite & Morandi Figures/Tables (offline)**:
  ```bash
  python paper/acl_arr/run_acl_0api_suite.py
  python paper/acl_arr/generate_acl_0api_assets.py
  ```
- **Run Unit & Invariant Tests**:
  ```bash
  pytest tests/
  ```
