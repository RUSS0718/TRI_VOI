# T4 + T5 + T6: Resource-Constrained Frontier Rigor Upgrade (0-API)

- **Generated**: `2026-12-03 12:52:09` | **Elapsed**: `1666.5s` | **Live API Spend**: `RMB 0.00`
- **Compute Counts**: T4 `B=1000` re-simulated CIs; T6 `B=300` full 16-pt frontier re-simulations.

## 1. T4: Capacity-Utility Spectrum (`Controlled Full` vs `Pure Core` vs `End-to-End`)
- **1/5 Reconciliation Note**: At Cap=1/5, End-to-End CoVoI=2.064 vs Cascade+OwnDP=1.808 (Cascade uses standard calibration and static post-ASK); when Cascade is equipped with matching HEB(k=8) and Online Guard in Controlled Full, Cascade rises to 2.067 vs CoVoI=2.064 (and Pure Core: CoVoI=1.935 vs Cascade=1.937). This confirms that End-to-End 1/5 gains come from Online Guard + HEB rather than Coupled VoI alone under extreme queue starvation.

| Cap | E2E CoVoI | E2E Casc+OwnDP | CtrlFull CoVoI | CtrlFull Casc+OwnDP | CtrlFull JG+OwnDP | CtrlFull dU (CoVoI-Casc) [95% CI] | PureCore CoVoI | PureCore Casc+OwnDP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1/1 | 4.840 | 4.361 | 4.840 | 4.360 | 4.634 | +0.480 [0.1392, 0.7893] | 4.825 | 4.360 |
| 2/2 | 4.631 | 4.278 | 4.631 | 4.278 | 4.408 | +0.353 [0.0562, 0.6624] | 4.662 | 4.278 |
| 1/2 | 4.313 | 4.213 | 4.313 | 4.204 | 3.656 | +0.109 [-0.0362, 0.3193] | 4.321 | 4.207 |
| 1/3 | 3.515 | 3.346 | 3.515 | 3.485 | 3.061 | +0.030 [-0.0641, 0.1368] | 3.462 | 3.426 |
| 1/4 | 2.650 | 2.393 | 2.650 | 2.633 | 2.500 | +0.017 [-0.0637, 0.087] | 2.557 | 2.553 |
| 1/5 | 2.064 | 1.808 | 2.064 | 2.067 | 1.953 | -0.003 [-0.0495, 0.0625] | 1.935 | 1.937 |

## 2. T5: Multi-Seed Cal Grid Search (`pure_hard_budget`, Zero Test Leakage) & Matched Actual Consumption
- **Hard Cap Violations Across All Seeds/Methods**: `0` (pure), `0` (Cap=1/3).

| Budget/100 | CoVoI MR% (Act/Util%) | Casc+OwnDP MR% (Act/Util%) | JG+OwnDP MR% (Act/Util%) | NetVoI+DP MR% (Act) | SC-Naor MR% (Act) | KL-PBD+ MR% (Act) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 10/100 | 17.7% (7.6/76%) | 19.6% (8.4/84%) | 17.6% (7.6/76%) | 19.4% (8.4) | 21.0% (9.0) | 16.2% (9.1) |
| 20/100 | 31.4% (13.3/66%) | 36.5% (15.6/78%) | 30.9% (13.4/67%) | 35.8% (15.6) | 37.8% (16.1) | 29.0% (16.8) |
| 30/100 | 37.1% (15.7/52%) | 45.7% (19.4/65%) | 39.0% (17.7/59%) | 44.6% (19.6) | 47.2% (20.0) | 39.1% (23.0) |
| 40/100 | 78.9% (33.8/85%) | 79.0% (33.9/85%) | 61.9% (30.7/77%) | 66.3% (29.9) | 83.3% (37.1) | 42.8% (25.3) |
| 50/100 | 85.2% (37.8/76%) | 84.0% (36.6/73%) | 66.5% (35.2/70%) | 84.8% (41.3) | 86.9% (39.7) | 48.4% (30.1) |

### T5 Matched Actual Deferral Rate Interpolation (Zero Extrapolation)
| Actual Defers/100 | CoVoI MR% | Casc+OwnDP MR% | JG+OwnDP MR% | NetVoI+DP MR% | SC-Naor MR% | KL-PBD+ MR% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 10/100 | 23.46% | 23.30% | 23.07% | 22.91% | 23.42% | 17.73% |
| 15/100 | 35.44% | 35.16% | 33.84% | 34.36% | 35.24% | 26.00% |
| 20/100 | 47.02% | 47.10% | 43.02% | 45.49% | 47.22% | 34.17% |
| 25/100 | 58.55% | 58.63% | 51.87% | 56.01% | 57.80% | 42.28% |
| 30/100 | 70.08% | 70.15% | 60.72% | 66.47% | 68.38% | 48.26% |
| 35/100 | 80.76% | 81.08% | 66.24% | 74.57% | 78.95% | NA |

## 3. T6: Safety–Efficiency Pareto Frontier (`B=300` Re-Simulated CIs, 5-Method & 6-Method Overlap)
- **5-Method Common Q Overlap**: `[0.4, 13.753]` -> `{'CoVoI': 82.21, 'Cascade+OwnDP': 81.5, 'Joint-Greedy+OwnDP': 69.71, 'NetVoI+DP': 79.12, 'SC-Naor (5C)': 80.11}`
- **6-Method Common Q Overlap (incl. `KL-PBD+`)**: `[0.4, 7.069]` -> `{'CoVoI': 78.07, 'Cascade+OwnDP': 78.11, 'Joint-Greedy+OwnDP': 68.05, 'NetVoI+DP': 75.02, 'SC-Naor (5C)': 75.46, 'KL-PBD+': 65.59}`

| Baseline | Pairwise Q Overlap | CoVoI AU-SEF | Base AU-SEF | dAU-SEF [95% Re-Sim CI] | dMR @ Q=0.5 | dMR @ Q=1.0 | dMR @ Q=2.0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | [0.32, 13.753] | 82.08 | 81.38 | 0.706 [-0.816, 1.54] | +0.06 [-1.617, 2.25] | -0.09 [-2.474, 1.704] | -0.14 [-1.656, 1.756] |
| Joint-Greedy+OwnDP | [0.304, 31.286] | 86.02 | 73.15 | 12.875 [8.665, 15.384] | +3.59 [0.228, 7.625] | +5.73 [1.703, 9.654] | +6.44 [2.078, 12.202] |
| NetVoI+DP | [0.343, 20.744] | 84.14 | 81.87 | 2.273 [0.351, 4.291] | +1.93 [-0.583, 5.2] | +1.89 [-1.272, 3.978] | +1.15 [-0.62, 4.308] |
| SC-Naor (5C) | [0.4, 22.16] | 84.51 | 83.23 | 1.282 [-0.63, 2.89] | +3.04 [1.035, 7.339] | +2.21 [-1.089, 5.256] | +1.38 [-1.539, 3.641] |
| KL-PBD+ | [0.304, 7.069] | 77.81 | 65.22 | 12.59 [7.342, 16.549] | +15.98 [11.416, 22.252] | +12.54 [7.102, 15.62] | +9.77 [5.662, 14.761] |

- **Non-Inferiority vs `Cascade+OwnDP` (`margin=-1.5 pp`)**: `CI_low=-0.816 pp`, `non_inferior=True`, `p_NI=0.0100`. (Non-inferiority (CI_low > -1.5 pp) does NOT imply exact statistical equivalence.)
