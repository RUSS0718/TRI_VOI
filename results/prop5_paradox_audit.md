# Proposition 5 Paradox Attribution & Calibrator-Only Hardening Audit (`live=0`, `¥0.00`)

Generated automatically by `run_prop5_paradox_audit.py`. Explains why fixed-state single-step optimality (**Proposition 5**) can invert under severe congestion (`Cap=1/3`) due to multi-step Stage-2 override misdiagnosis (**Proposition 5B**), and evaluates strictly calibrator-only `obs_pot_ovr`-stratified `p_post_ovr_self` without any test-set tuning.

## 1. Per-Quadrant Queue-Starvation Attribution (5 Losing + 3 Winning `Cap=1/3` Cells)
| Role | Suite & Regime | `MDP` | `JG+MDP` | `Delta` | `meanQ` (MDP vs JG) | `Q2` S2-Defer% (`post_ovr` FP) | `Q3` Defer Drop | `Q3` Starvation Contrib | `Q4_res` Contrib | Prop 5B (`eta_ovr` vs `eta*` -> Pred / Actual) |
|:---|:---|---:|---:|---:|:---:|---:|---:|---:|---:|:---|
| losing | v2 / DeepSeek-V3.2 (`Cap=1/3, c_ask=3.0`) | 3.551 | 3.474 | +0.077 | 1.63 vs 1.21 | 0.0% (0.00) | +0.0pp | -0.108 | -0.024 | `1.000` vs `0.868` -> MDP / MDP |
| losing | v3 / DeepSeek-V3.2 (`Cap=1/3, c_ask=1.5`) | 3.595 | 3.966 | -0.371 | 0.73 vs 0.57 | 15.0% (0.50) | -3.3pp | -0.051 | +0.001 | `0.486` vs `0.557` -> JG / JG |
| losing | Public-Tri / Qwen3.5 (`Cap=1/3, c_ask=1.5`) | 1.774 | 2.037 | -0.263 | 1.04 vs 0.88 | 8.3% (0.09) | -6.0pp | -0.328 | -0.174 | `0.431` vs `0.657` -> JG / JG |
| losing | Public-Tri / DeepSeek-V3.2 (`Cap=1/3, c_ask=1.5`) | 1.381 | 2.086 | -0.705 | 1.44 vs 0.83 | 14.7% (0.12) | -16.7pp | -0.735 | -0.106 | `0.400` vs `0.708` -> JG / JG |
| losing | MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) (`Cap=1/3, c_ask=4.5`) | 2.176 | 1.990 | +0.187 | 2.12 vs 2.18 | 2.2% (0.12) | +0.5pp | +0.077 | -0.005 | `0.667` vs `-6.259` -> MDP / MDP |
| winning | v1-Clean / Qwen3.5 (`Cap=1/3, c_ask=1.5`) | 4.048 | 3.558 | +0.490 | 2.37 vs 1.40 | 0.0% (0.00) | -15.7pp | -0.220 | +0.145 | `1.000` vs `0.761` -> MDP / MDP |
| winning | MediQ-Holdout / Q3.5->RealDS (`Cap=1/3, c_ask=1.5`) | 0.810 | 0.377 | +0.433 | 0.98 vs 0.62 | 6.2% (0.19) | +3.1pp | +0.083 | -0.004 | `0.750` vs `0.312` -> MDP / MDP |
| winning | MediQ-Test-Disjoint Setup A (Q3.5->RealDS) (`Cap=1/3, c_ask=1.5`) | 3.626 | 3.562 | +0.063 | 1.39 vs 1.57 | 0.0% (0.04) | +2.2pp | +0.123 | +0.003 | `0.667` vs `-10.132` -> MDP / MDP |

- **Proposition 5B Threshold Sign Alignment**: **8/8** focal cells correctly separated (`eta_ovr >= eta*(q)` vs empirical `MDP >= JG+MDP`).

## 2. Calibrator-Only `stratify_post_ovr=True` Ablation (Zero Test Leakage, 96 Cells + 20 Resplits + MediQ-Test-Disjoint)
- **Verdict (`adopt_as_default=False`)**: Retained strictly as an opt-in diagnostic ablation (`stratify_post_ovr=False` remains frozen primary default): stratifying `p_post_ovr` on small `cal_probed` buckets trades off gains on some synthetic suites against variance/degradation elsewhere, cleanly confirming Proposition 5B as a mechanism diagnosis rather than post-hoc tuning.
- **Full 96-Cell 2C-Self Frontier (`Tri-VoI-MDP`)**: Mean `3.467 -> 3.548` (`mean delta=+0.0809`), Wins `43/96 -> 42/96`, Worst Regret `0.718 -> 0.783` (`24` improved / `52` tied / `20` degraded).

### 2A. 20 Stratified Resplits (All 10 Cells, `cal_s` Only)
| Suite & Regime | `MDP` (Base) | `MDP` (`stratify_post_ovr=True`) | `Delta` | Beats Base (/20) | `CC+MDP (Strat)` | `JG+MDP (Strat)` | MDP Wins vs CC / JG / L2D |
|:---|---:|---:|---:|---:|---:|---:|:---:|
| v1-Clean (Qwen3.5) (`Cap=2, c=1.5`) | 4.924±0.39 | 4.924±0.39 | +0.000 | 0/20 | 4.860 | 4.809 | 12/14/11 |
| v1-Clean (Qwen3.5) (`Cap=1/3, c=1.5`) | 4.034±0.57 | 4.034±0.57 | +0.000 | 0/20 | 4.261 | 3.791 | 9/18/16 |
| v2 (Qwen3.5) (`Cap=2, c=1.5`) | 4.685±0.39 | 4.685±0.39 | +0.000 | 0/20 | 4.772 | 4.515 | 8/15/8 |
| v2 (Qwen3.5) (`Cap=1/3, c=1.5`) | 4.117±0.34 | 4.117±0.34 | +0.000 | 0/20 | 4.059 | 3.554 | 9/20/18 |
| v2 (DeepSeek-V3.2) (`Cap=2, c=1.5`) | 4.986±0.30 | 4.986±0.30 | +0.000 | 0/20 | 4.784 | 4.839 | 16/15/10 |
| v2 (DeepSeek-V3.2) (`Cap=1/3, c=1.5`) | 4.230±0.66 | 4.240±0.68 | +0.010 | 3/20 | 4.298 | 3.976 | 14/17/12 |
| Public-Tri (Qwen3.5) (`Cap=2, c=1.5`) | 3.480±0.43 | 3.488±0.42 | +0.008 | 12/20 | 3.039 | 3.448 | 19/11/14 |
| Public-Tri (Qwen3.5) (`Cap=1/3, c=1.5`) | 1.570±0.52 | 1.493±0.47 | -0.078 | 6/20 | 1.655 | 1.656 | 10/6/20 |
| Public-Tri (DeepSeek-V3.2) (`Cap=2, c=1.5`) | 3.356±0.34 | 3.362±0.34 | +0.006 | 4/20 | 2.957 | 3.355 | 19/12/13 |
| Public-Tri (DeepSeek-V3.2) (`Cap=1/3, c=1.5`) | 1.547±0.47 | 1.561±0.51 | +0.014 | 7/20 | 1.621 | 1.663 | 10/8/20 |

### 2B. `MediQ-Test-Disjoint` Blind Ablation (All 16 Protocol × Regime Cells)
| Setup | Regime | `MDP` (Base) | `MDP` (`stratify_post_ovr=True`) | `Delta` | `JG+MDP` (Base) | `JG+MDP` (Strat) |
|:---|:---|---:|---:|---:|---:|---:|
| Setup A Proto I (independent_clarify) | Cap=2, c=1.5 | 4.331 | 4.331 | +0.000 | 4.211 | 4.204 |
| Setup A Proto I (independent_clarify) | Cap=2, c=3.0 | 4.091 | 4.091 | +0.000 | 4.026 | 4.026 |
| Setup A Proto I (independent_clarify) | Cap=1/3, c=1.5 | 3.626 | 3.531 | -0.094 | 3.562 | 3.461 |
| Setup A Proto I (independent_clarify) | Cap=1/3, c=3.0 | 3.298 | 3.210 | -0.088 | 3.342 | 3.280 |
| Setup A Proto II (shared_handoff) | Cap=2, c=1.5 | 3.734 | 3.734 | +0.000 | 3.828 | 3.714 |
| Setup A Proto II (shared_handoff) | Cap=2, c=3.0 | 3.460 | 3.460 | +0.000 | 3.378 | 3.378 |
| Setup A Proto II (shared_handoff) | Cap=1/3, c=1.5 | 3.626 | 3.531 | -0.094 | 3.362 | 3.277 |
| Setup A Proto II (shared_handoff) | Cap=1/3, c=3.0 | 3.196 | 3.102 | -0.093 | 2.948 | 2.886 |
| Setup A Proto III (rework_charged) | Cap=2, c=1.5 | 4.081 | 4.081 | +0.000 | 3.911 | 3.896 |
| Setup A Proto III (rework_charged) | Cap=2, c=3.0 | 3.441 | 3.441 | +0.000 | 3.276 | 3.276 |
| Setup A Proto III (rework_charged) | Cap=1/3, c=1.5 | 3.517 | 3.431 | -0.086 | 3.429 | 3.327 |
| Setup A Proto III (rework_charged) | Cap=1/3, c=3.0 | 3.048 | 2.976 | -0.072 | 3.042 | 2.980 |
| Setup B (DeepSeek-V3.2 Generalist) | Cap=2, c=1.5 | 3.684 | 3.684 | +0.000 | 3.586 | 3.586 |
| Setup B (DeepSeek-V3.2 Generalist) | Cap=2, c=3.0 | 3.642 | 3.642 | +0.000 | 3.705 | 3.705 |
| Setup B (DeepSeek-V3.2 Generalist) | Cap=1/3, c=1.5 | 2.911 | 2.911 | +0.000 | 2.684 | 2.684 |
| Setup B (DeepSeek-V3.2 Generalist) | Cap=1/3, c=3.0 | 2.609 | 2.609 | +0.000 | 2.387 | 2.387 |
