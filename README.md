# Tri-VoI-MDP: Two-Stage Value-of-Information Control and Bellman Congestion Pricing for Three-Party Collaborative Decision Making

**English** | [简体中文](./README_zh.md)

**Unified Primary Method (IJCAI 2027)**: **`Tri-VoI-MDP` (`Deploy-Self`, 100% Zero-Oracle)** — a deployable two-stage sequential control and queueing framework coordinating a **Requester**, a fast LLM **Generalist**, and a capacity-constrained **Specialist** (`LLM Specialist` or simulated override model).

Compared with its pre-registered 5-call static predecessor (`Tri-VoI-L2D`, preserved intact on `archive/v1-tri-voi-l2d` and as the `L2D` baseline in canonical comparisons), `Tri-VoI-MDP`:
1. Replaces 5-call self-consistency probing with a **2-Call coarse sufficient statistic**, cutting realized LLM token usage by **53.7%–57.8%** across `Benchmark v1-Clean` and `Benchmark v2`.
2. Replaces simulator `oracle_revealed` post-clarification feedback with a strictly local deployable **`post_missing` self-signal** (falling back exclusively to `obs_missing`, never reading simulator ground truth).
3. Replaces myopic Naor static queue cutoffs with **finite-horizon periodic-drain Bellman dynamic programming shadow prices** ($\Delta V(q)$) under server congestion (**Theorem 4**).

---

## Method Lineage & 1-to-1 Theorem Mapping

Full formal statements, proofs, and machine-checked numerical companions are maintained in [ijcai2027_three_theorem_proofs.md](./docs/theory/ijcai2027_three_theorem_proofs.md), [theory_verification.md](./results/theory/theory_verification.md), and [GLOSSARY.md](./GLOSSARY.md). Every claim in the manuscript maps 1-to-1 to a verified proposition:

| Theoretical Result | Exact Mathematical Claim & Scope | Offline Numerical Companion (`live=0`) |
|:---|:---|:---|
| **Theorem 1** | Three-outcome piecewise-linear `EVOI(ASK; Q)` slopes (`+p_res*γ`, `-p_ovr_after*γ`, `0`) across Regimes I–III. | R1/R2/R3 slopes match exact analytical values (`0.4675 / -0.3825 / 0.0`; `0.425 / -0.2975 / 0.0`). |
| **Corollary 1** | Full-domain $Q \ge 0$ rework shift ($Q_1^{*,\text{rw}} < Q_1^*$), strictly increasing EVOI on Piece 2 ($\max(0, Q_1^{*,\text{rw}}) < Q < Q_1^*$) even when $Q_1^{*,\text{rw}} < 0$. | Exact across both $Q_1^{*,\text{rw}} < 0$ (`-1.047`) and $Q_1^{*,\text{rw}} > 0$ (`4.547`) regimes (max err `≤ 8.88e-16`). |
| **Theorem 2 & Cor. 2** | Single-step fixed-state miscalibration bound $2\Delta R(\epsilon_p+\epsilon_e) + \frac{\text{Span}+\text{Span}_{\text{exec}}}{2}\epsilon_\pi$ and $O(\sqrt{\log(1/\delta)/n_b} + k/(n_b+k))$ Empirical-Bayes scaling. | Verified across `GLM-4.5-Air` (`n_cal ∈ [32..240]`) & `Qwen3-8B` F1 floor. |
| **Theorem 3 (Parts A & B)** | **Existence** of accuracy-constrained $\Pi_{\text{acc}}$ capacity expansion ($\lambda_{\text{Tri}}^* > \lambda_{\text{base}}^*$) via Foster-Lyapunov drift under conditional independence, plus $\tau_{\text{ask}}$ delay penalty bound. | `2.0x` $\Pi_{\text{acc}}$ ceiling expansion (`0.667 -> 1.333`) + MC $\tau_{\text{ask}}$ check ($\tau^{\max}=1.38$). |
| **Theorem 4** | Finite-horizon periodic-drain 3-action Bellman optimality, bounds $0 \le \Delta V \le \gamma(h-1)$, and 4-branch abandonment saturation $Q_{\max}^{\text{defer}} + (h-1)C$ (idealized single-pool MDP). | Independent NumPy cross-check max err `8.53e-14`; `Cap=2/2` & `Cap=1/3` truncation audit + 2-pool `H=20` joint DP audit. |
| **Proposition 5** | Exact fixed-state single-step Bellman regret decomposition (`Regret_CC`, `Delta_opt`) strictly within matched `2C-Self` controllers under true parameters. | Verified to `< 1e-9` across $(c_{\text{ask}}, Q)$; empirically motivates cross-regime minimax stability (does **not** prove a distribution-free minimax bound). |
| **Proposition 5B** | Congestion-dependent precision threshold $\eta^*(q)$ (strictly increasing in $q$ and starvation $\Delta V_{\text{starve}}$) explaining when Stage-2 override false positives underperform `JG+MDP (2C-S)`. | Identity error `8.88e-16`; **8/8** exact sign prediction across focal `Cap=1/3` losing & winning cells. |

- **`Tri-VoI-L2D`** (`Theorems 1–3`): Frozen 5-call + Naor predecessor baseline (`[5.220, 5.142, 3.792]` on `v1-Clean / Qwen3.5`).
- **`Tri-VoI-MDP`** (**Sole Primary Method**, `Deploy-Self`, Zero-Oracle, `Theorem 4 & Props. 5–5B`): 2-call coarse sufficient statistic + strictly local `post_missing` + periodic-drain Bellman DP.
- **`MDP (Oracle-NoInfo Diag)`**: Diagnostic ablation reading `not oracle_revealed` (`Sections 9A, 9B, 10` only; excluded from primary claims).

---

## Key Empirical Findings (100% Zero-Oracle, Strictly Deduplicated 12 Unique Suites)

All headline figures are automatically compiled into [ijcai2027_canonical_tables.md](./results/ijcai2027_canonical_tables.md) and [ijcai2027_canonical_tables.tex](./results/ijcai2027_canonical_tables.tex):

1. **Strictly Single-Factor `+MDP` Mechanism Gains (`Section 0A`, `2C-Self: +Naor -> +MDP`, `Cap=1/3, c_ask=1.5`, 12 Unique Suites)**:
   Upgrading static Naor thresholds to Bellman DP shadow pricing **at fixed 2-Call Zero-Oracle information structure** yields strictly positive gains across **12/12** unique suites for `Tri-VoI (2C-Self)` (`min +0.030, median +0.351, mean +0.362, max +0.613`) and `CC (2C-Self)` (`12/12`, `mean +0.321`), and **11/12** for `JG (2C-Self)` (`mean +0.336`) and `ACL+FD (2C-Self)` (`mean +0.349`). End-to-end package gain (`Tri-VoI-L2D 5C+Naor -> Tri-VoI-MDP 2C-Self+MDP`) is positive in **11/12** unique suites (`mean +0.355`).
2. **Lowest Empirical Cross-Regime Regret Over Matched `2C-Self` Baselines (`Section 0B`, `Table 3`)**:
   - Across **24 matched `2C-Self` cells** (`12 unique suites × {Cap=2, Cap=1/3}`, `c_ask=1.5`): `Tri-VoI-MDP` achieves the highest mean utility (**3.711**), most wins (**13/24** Shared-DP; **12/24** OwnDP), lowest mean regret (**0.094** Shared-DP / **0.088** OwnDP), and lowest worst-case regret (**0.705** Shared-DP / **0.768** OwnDP).
   - Across all **96 `(suite, cap, c_ask)` cells** (`12 suites × 2 caps × 4 c_ask ∈ {0.5, 1.5, 3.0, 4.5}`): `Tri-VoI-MDP` leads in mean utility (**3.467**), wins (**43/96** Shared-DP; **44/96** OwnDP), mean regret (**0.125** / **0.121**), and cuts worst-case regret to **0.718** (vs. `JG+MDP (2C-S)` **1.685**, `CC+MDP (2C-S)` **1.549**, `ACL+FD+MDP (2C-S)` **1.171**; OwnDP worst regret **0.774** vs. `JG 1.547` / `CC 1.600`).
   - Across **all 8 56-cell 2D sensitivity grids (`Table 3`)**: `Tri-VoI-MDP` ranks `#1` Mean in **5/8** grids and `#1` Worst-Case Regret in **6/8** grids (including `Public-Tri / Qwen3.5 c_def=4.0` worst regret **0.626** vs. `JG+Naor 0.728`).
3. **System Token Ledger & Equal-Budget `KL-PBD+ (Warm, 2C)` (`Sections 6, 9H, 10`)**:
   - **Apples-to-Apples Generalist Reduction**: `Eager -> Eager` cuts realized SQLite tokens **53.7%–57.8%** (`4952 -> 2111` on `v1-Clean Qwen3.5`; `4967 -> 2097` on `v2 Qwen3.5`); deployment `Lazy -> Lazy` execution (skipping `greedy_act` when Stage-1 picks `ASK`/`DEFER`) cuts tokens **62.5%–66.3%** (`4282 -> 1455` / `4316 -> 1454`). Full offline collection tokens (`e.g. 2,258,227` on `v1-Clean`; `2,066,385` on `MediQ-Test-Disjoint`) and real specialist tokens (`339` tok/item on Setup A) are reported side-by-side in Sections 6 & 10.
   - **Matched 2-Call `KL-PBD+ (Warm, 2C)`**: Beats or matches equal-budget `KL-PBD+ (Warm, 2C)` in **21/24** `(suite, cap)` cells at `c_ask=1.5` (including `+1.285` on `Public-Tri Cap=1/3` and `+2.204` on `v3/DeepSeek Cap=1/3`). Unlike `Tri-VoI-MDP`, `KL-PBD+ (Warm, 2C)` must retain `greedy_act` for delayed selective feedback (`1701–1897` vs. `Tri-VoI-MDP Lazy 1380–1499`).
4. **Prospective Organ-System-Disjoint Scope-of-Practice Triage Evaluation (`MediQ-Test-Disjoint`, `Section 10`)**:
   Pre-registered prospectively at `prereg-mediq-test-disjoint` (`N_cal=60, N_test=180`, `PY_DIFF_LEN=0`, `0` unparsed fallbacks, live API spend `¥3.55`). Adapted as a **scope-of-practice / regulatory governance triage benchmark from `MediQ`** (`CC-BY-4.0`, zero patient interventions, simulated queues/costs) under **three explicit Setup A Specialist protocols** (`deterministic_specialist=true, n_seeds=1`, plus `30` stream-order permutations) and Setup B (`5` stochastic seeds):
   - **Protocol I (`independent_clarify`)**: `Tri-VoI-MDP` achieves `#1` at `Cap=2, c=1.5` (**4.331**, `81.7%` acc / `86.6%` escalation recall; `1804` eager / `1290` lazy generalist + `339` specialist = `2142` total eager tokens) and `#1` among three-action policies at `Cap=1/3, c=1.5` (**3.626**, Family A vs `L2D`: `+0.700`, **Holm `p=0.0060`**; at `c=3.0`: `+0.806`, **Holm `p=0.0020`**, global Holm `p=0.0187`), whereas binary `KL-PBD+ (Warm, 2C)` reaches `3.708` (`2098` total tokens) by avoiding `c_ask` when specialists independently clarify.
   - **Protocol II (`shared_handoff`)**: Under low congestion (`Cap=2, c=1.5`), skipping `ASK` hurts specialist accuracy (`3.734`, behind `CC+Naor 4.118`); under high congestion (`Cap=1/3, c=1.5`), `Tri-VoI-MDP` leads `#1` overall (**3.626**, Holm `p=0.0300` vs `L2D`; ahead of `KL-PBD+ (Warm, 2C)` `3.279`).
   - **Protocol III (`rework_charged`)**: `Tri-VoI-MDP` leads `#1` at `Cap=2` (`4.081 / 3.441`), and `3/4` Family B families achieve Holm `p < 0.05` (`0.0360–0.0440`) at `Cap=1/3, c=1.5`.
5. **Honest Empirical, Provenance & Theoretical Boundaries (`Sections 5, 8, 9D–F, 10`, [PAPER_STORY_AND_STATUS.md](./PAPER_STORY_AND_STATUS.md))**:
   - Under matched `Calibrator` on 20 resplits (`Section 5`), adding `CC+MDP (2C-S)` and `JG+MDP (2C-S)` leaves `Tri-VoI-MDP` winning **3/10** cells outright; on `Setup A` 30 permutations at `Cap=2`, `JG+MDP` averages higher (`4.355 vs 4.117`), while `Tri-VoI-MDP` leads at `Cap=1/3` (`3.306`).
   - **Prospective vs. Retrospective & Template Reuse Ledger**: Only `MediQ-Test-Disjoint` (`Section 10`) is a true prospective pre-registered blind evaluation of `Deploy-Self`; `Section 8` (`Benchmark v3`, `MediQ-Holdout`, frozen at `prereg-blind-v3`) is retrospective `Deploy-Self` replay. De-numbered prose overlap across `v1-Clean`, `v1-Noisy` (literal), `v2`, `v3` (`45.0% / 4.2% / 49.4% / 50.0%`) is disclosed in full.
   - **Stage-2 Misdiagnosis Under Congestion (`Proposition 5B`, [prop5_paradox_audit.md](./results/prop5_paradox_audit.md))**: Whenever `Cap=1/3` pushes $\eta^*(q)$ above Stage-2 `post_ovr_conf` precision (`v3/DeepSeek`, `Public-Tri`), false-positive Stage-2 deferrals starve `Q3` items and invert single-step Proposition 5 (**8/8** predicted sign alignment). Opt-in `stratify_post_ovr=True` calibration confirms variance trade-offs (`96`-cell mean `+0.081` yet worst regret `0.718 -> 0.783`, MediQ `Cap=1/3` `-0.072` to `-0.094`) and is kept strictly as a diagnostic ablation.
   - **Online & 2-Pool DP Approximations (`theory_verification.md`)**: `H=25` matches exact `q_max=80` DP to `0.0028` MAE at `Cap=2/2`, but underestimates `Cap=1/3` long-horizon shadow prices (`1.542` MAE, `-0.318` utility gap, `94.99%` action agreement); marginal 2-pool DP shows `0.236` pre-drift / `0.085` post-drift operating-grid value gaps.

---

## IJCAI 2027 Paper Figure & Table Map

| Asset (`results/`) | Content & Role in Paper |
|:---|:---|
| [`figs/fig1_mdp_mechanism_and_regret.pdf`](./results/figs/fig1_mdp_mechanism_and_regret.pdf) | **Fig. 1**: Single-factor `2C-Self (+Naor -> +MDP)` gains across 12 unique suites + `24`-cell / `96`-cell empirical regret frontier (`c_ask=1.5`). |
| [`figs/fig2_theory_verification.pdf`](./results/figs/fig2_theory_verification.pdf) | **Fig. 2**: 4-panel offline numerical verification of Theorem 1/Cor. 1 ($Q \ge 0$), Theorem 3 ($\Pi_{\text{acc}}$), Theorem 4 shadow prices, and Proposition 5 one-step regret. |
| [`figs/fig3_efficiency_and_c_ask_phase.pdf`](./results/figs/fig3_efficiency_and_c_ask_phase.pdf) | **Fig. 3**: Measured SQLite `-53.7%` to `-57.8%` token reduction (`Section 6`) + matched `2C-Self` `c_ask` phase curves (`Section 9F`). |
| [`figs/fig4_mediq_disjoint_clinical_blind.pdf`](./results/figs/fig4_mediq_disjoint_clinical_blind.pdf) | **Fig. 4**: `MediQ-Test-Disjoint` Scope-of-Practice Triage Setup A Protocols I–III (`4.331 / 3.626`), Holm-corrected comparisons, and Setup B (`Section 10`). |
| [`ijcai2027_canonical_tables.md`](./results/ijcai2027_canonical_tables.md) | **Canonical Tables (`Sections 0–10`)**: Single source of truth (paired LaTeX with Full-8 Table 3 in [`ijcai2027_canonical_tables.tex`](./results/ijcai2027_canonical_tables.tex)). |
| [`docs/related_work_and_baseline_matrix.md`](./docs/related_work_and_baseline_matrix.md) | **Related-Work Capability Matrix & Adaptation Map**: 7-paper matrix, method resource manifest, `KL-PBD` / `ACL-2026-VoI` line-by-line delta ledger, and novelty boundary. |
| [`prop5_paradox_audit.md`](./results/prop5_paradox_audit.md) | **Proposition 5B & Calibrator Audit**: Per-quadrant `Cap=1/3` queue-starvation attribution + zero-leakage `stratify_post_ovr` ablation (`96` cells + `20` resplits + `MediQ`). |

---

## Branch & Archive Policy

Historical experiment iterations are cleanly separated onto read-only archive branches so `main` stays focused on the latest IJCAI 2027 submission:

| Branch / Tag | Contents |
|:---|:---|
| **`main`** (Active) | Latest Zero-Oracle `Tri-VoI-MDP` (`Deploy-Self`) codebase, 4 core paper figures, canonical Tables 0–10, Proposition 5B & exact DP audits, and regression test suite (`tests/`). |
| `archive/v1-tri-voi-l2d` | Pre-MDP `Tri-VoI-L2D` release (`76bd911`: v1/v2/Public-Tri, legacy sweeps & figures). |
| `archive/v2-mdp-oracle-diag` | Intermediate `Tri-VoI-MDP` Oracle-NoInfo + `Benchmark v3` snapshot (`8fcfbf8`). |
| `archive/full-history-snapshot` | Full pre-cleanup superset snapshot (`9b7ea8c`). |
| `prereg-blind-v3` / `prereg-mediq-test-disjoint` | Frozen pre-registration Git tags for single-shot blind evaluation runs. |

---

## Repository Structure

```text
.
├── controller.py                        # Core Tri-VoI-MDP (Deploy-Self), 2C-Self baselines, HeldOutCalibrator, 3 specialist protocols
├── canonical_suites.py                  # Deduplicated canonical 12 unique (dataset, model) suite manifest
├── external_baselines.py                # Matched 2C-Self & 5C external baselines (KL-PBD+, ACL-2026-VoI, JG, CC)
├── probe_profiles.py                    # Cached/live LLM Generalized Probing & post_missing self-signal extractor
├── llm_client.py                        # OpenAI-compatible client, cost tracker & pooled SQLite cache
├── benchmark.py / public_tri.py         # Benchmark v1-Clean/v1-Noisy, v2, and Public-Tri (MediQ Scope Triage)
├── benchmark_v3.py / mediq_test_disjoint.py  # Unseen template domains (v3), MediQ-Holdout, and organ-disjoint MediQ-Test-Disjoint
├── verify_theory_package.py             # Zero-API verification of Theorems 1–4 & Props. 5–5B + exact DP & 2-pool audits (Fig. 2)
├── export_anonymous_artifact.py         # Exports Linux-clean, text-stripped anonymized_release/ & checks 0 PII/SQLite hits
├── reproduce_ijcai2027.py               # Standalone key-free, network-free end-to-end reproducer (--verify-hashes)
├── run_deploy_self_canonical_upgrade.py # Offline zero-Oracle upgrade across Sections 0–8 (Full-8 Table 3, Section 5 shared calibrator)
├── run_attribution_and_dedup_audit.py   # Offline Section 9 (12-suite single-factor 2C-S, 96-cell map & Part H KL-PBD 2C ledger)
├── run_mediq_test_disjoint_eval.py      # Section 10 runner (MediQ-Test-Disjoint Protocols I–III, 30 perms, Holm-Bonferroni)
├── run_prop5_paradox_audit.py           # Offline Prop. 5B 8-cell queue-starvation attribution & zero-leakage stratify_post_ovr ablation
├── generate_ijcai_tables.py             # Generates verified results/ijcai2027_canonical_tables.{md,tex}
├── generate_ijcai_figures.py            # Generates figs 1, 3, 4 (PDF + 300 dpi PNG) from verified JSONs
├── tests/                               # Invariant, fairness, protocol, theory, parity & offline-repro tests
├── docs/                                # Theory proofs & 7-paper capability matrix / novelty boundary
├── anonymized_release/                  # Anonymous key-free reproducibility package with SHA-256 manifest
└── results/                             # Canonical tables, figures, theory ledger, Prop. 5B & attribution audits
```

---

## Reproducing Offline Verification, Tests, Figures & Tables (`live=0`, `¥0.00`)

### Clean Anonymous End-to-End Reproduction (Zero SQLite, Zero Network, Zero API Keys)
```bash
pip install -r requirements.txt
python reproduce_ijcai2027.py --block-network --verify-hashes
```

### Full Local Cache Verification & Unit Tests (`live=0`, `¥0.00`)
```bash
python -m unittest discover -s tests -v
python run_prop5_paradox_audit.py
python verify_theory_package.py
python run_deploy_self_canonical_upgrade.py
python run_attribution_and_dedup_audit.py
python run_mediq_test_disjoint_eval.py --max-budget-rmb 0.01
python generate_ijcai_tables.py
python generate_ijcai_figures.py
python export_anonymous_artifact.py
```
