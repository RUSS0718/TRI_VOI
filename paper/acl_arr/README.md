# CoVoI — ACL January ARR Submission Workspace

- **Branch**: `acl-arr-jan` (frozen IJCAI 2027 state preserved separately on `archive/ijcai2027-submission` / `v2026-ijcai2027-final`).
- **Format**: ACL ARR Long Paper (`acl.sty`, 11pt double-column, **8-page main body**; unlimited Limitations, Ethics Statement, References, and Appendix).
- **Single Unified Method**: **`CoVoI`** (`2C-Self + HEB κ=8.0 Calibration + Online Delayed-Feedback Prop. 5B Soft Guard + Online Zero-Delay π + Periodic-Drain Bellman DP`), implemented cleanly in [`covoi_unified.py`](./covoi_unified.py) without modifying frozen `controller.py`.
- **Single Source of Truth**: [`all_experiments/README.md`](./all_experiments/README.md) — indexes all verified experiment packages (`01`–`06` plus historical frozen `00`), exact metrics, cumulative API spend audit (`¥14.8537`, `16,950` live calls across `Qwen/Qwen3-8B`, `deepseek-v4.1-flash-1017`, `glm-5.3-flash`), and main-paper table placement recommendations.

## Workspace Layout

- `covoi_unified.py` — Canonical single-method `CoVoI` simulator factory & HEB calibrator (zero edits to root `controller.py`).
- `run_covoi_ablation_suite.py` — 0-API 20-cell component ablation, $\kappa \in \{2,4,8,16,32\}$ sensitivity, and $N_{\mathrm{cal}}$ scaling benchmark.
- `all_experiments/` — Organized experiment archive (`01_acl_0api_diagnostics` through `07_acl_reinforcement`, historical read-only `00_ijcai2027_frozen_core`, and `manifests/`).
- `figs/` & `tables/` — Morandi-styled vector PDF/SVG/PNG figures (`fig3_decision_frontiers`, `figS_frontiers_per_domain`, `fig_exp3_2d_phase_transition`, `fig_exp4_blind_ci`, plus `fig3_pareto_breakdown_sweep`, `fig4_reversal_ablation_scaling`, `figS_sensitivity_bursty`) and Booktabs LaTeX tables (`tab_exp1_factorial`, `tab_exp2_frontiers`, `tab_exp3_2d_intervention`, `tab_exp4_blind_holdout`, etc.).
- `data/` — Frozen pre-registered public manifests (`sharc_triage_manifest.json`, `taubench_triage_manifest.json`; blind manifests under `all_experiments/07_acl_reinforcement/manifests/`).
- `results/trajectories/` — Probed LLM trajectories for `ShARC`, `tau-bench`, `Qwen/Qwen3-8B` public domains, `E1-4` / `E1-4-Strong` cross-family personas, and `Exp 4` blind holdout trajectories (raw `.sqlite` caches and `acl_calls.jsonl` are local & gitignored).
- Runner & Utility Scripts:
  - `acl_llm_client.py` (dual-provider router + SQLite cache + budget tracker + 29 RPM pacing)
  - `run_acl_0api_suite.py`, `run_covoi_ablation_suite.py`, `generate_acl_0api_assets.py` (0-API diagnostics, ablation, figures & LaTeX tables)
  - `acl_reinforce_common.py`, `run_exp1_factorial.py`, `run_exp2_frontiers.py`, `run_exp3_2d_intervention.py`, `run_exp4_tier0_offline.py`, `build_exp4_blind_manifests.py`, `run_exp4_blind_holdout.py`, `generate_acl_reinforcement_assets.py` (Issue #38 reinforcement suite)
  - `sharc_triage.py`, `taubench_triage.py` (manifest builders)
  - `run_e1_1_queue_cot.py`, `run_e1_2_sharc.py`, `run_e1_3_qwen8b_public.py`, `run_e1_4_user_personas.py`, `run_e1_4_strong_personas.py`, `run_e1_5_taubench.py` (all evaluation suites reading cached trajectories with `--eval-only`)
