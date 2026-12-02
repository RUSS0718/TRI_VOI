# Exp 1: Core Mechanism 3 x 2 Factorial Ablation (0-API, OwnDP, 20 Paired Seeds)

- **Elapsed**: 2505.5s | **Domains (Macro-4)**: MediQ, ContractNLI, ShARC_B, TauBench_B | **Appendix**: TauBench_A
- **Strict attribution design**: All cells use each policy's self-consistent `OwnDP` (`policy_mode='cascade'/'joint_greedy'/'tri_voi'`) and shared `HEB (kappa=8.0)`. `Table 1A (Pure Core)` disables all online updates; `Table 1B (Controlled Full)` enables all structurally applicable online modules (`Online Guard` on Cascade & VoI, `Online Pi` on JG & VoI).

## Table 1A: Pure Core 3x2 (Shared HEB k=8, Online OFF)

| Regime | Casc+Naor | Casc+OwnDP | JG+Naor | JG+OwnDP | VoI+Naor | **VoI+DP** | dStrat(vs Casc\|DP) | dStrat(vs JG\|DP) | dPrice(VoI) | DiD(vs Casc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cap=2/2, c_ask=1.5 | 4.284 | 4.278 | 4.388 | 4.395 | 4.599 | **4.662** | +0.384 | +0.268 | +0.063 | +0.069 |
| Cap=1/3, c_ask=1.5 | 3.216 | 3.426 | 2.576 | 3.135 | 3.176 | **3.462** | +0.036 | +0.327 | +0.286 | +0.076 |
| Cap=1/5, c_ask=1.5 | 1.795 | 1.937 | 1.709 | 2.026 | 1.782 | **1.935** | -0.002 | -0.091 | +0.153 | +0.012 |
| Cap=2/2, c_ask=3.0 | 3.423 | 3.418 | 4.216 | 4.198 | 4.356 | **4.388** | +0.971 | +0.190 | +0.033 | +0.039 |
| Cap=1/3, c_ask=3.0 | 2.356 | 2.565 | 1.655 | 2.427 | 2.189 | **2.659** | +0.093 | +0.232 | +0.469 | +0.259 |
| Cap=1/5, c_ask=3.0 | 0.935 | 1.076 | 0.809 | 1.228 | 0.899 | **1.075** | -0.002 | -0.153 | +0.175 | +0.034 |

### Full Decomposed Metrics (Macro-4 Mean Across `c_ask=1.5`)
| Regime | Strategy | Utility | Acc% | Mand Miss% | Waste Defer% | Mean Q | Lazy Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cap=2/2, c_ask=1.5 | A1_Casc_Naor | 4.284 | 80.57 | 13.46 | 11.84 | 0.236 | 1719.5 |
| Cap=2/2, c_ask=1.5 | A2_Casc_OwnDP | 4.278 | 80.57 | 13.66 | 12.19 | 0.217 | 1723.0 |
| Cap=2/2, c_ask=1.5 | B1_JG_Naor | 4.388 | 81.15 | 10.02 | 37.84 | 0.372 | 1456.2 |
| Cap=2/2, c_ask=1.5 | B2_JG_OwnDP | 4.395 | 81.37 | 9.41 | 39.25 | 0.363 | 1452.2 |
| Cap=2/2, c_ask=1.5 | C1_VoI_Naor | 4.599 | 81.98 | 9.27 | 21.40 | 0.304 | 1594.9 |
| Cap=2/2, c_ask=1.5 | C2_VoI_OwnDP | 4.662 | 82.50 | 8.27 | 24.27 | 0.288 | 1579.8 |
| Cap=1/3, c_ask=1.5 | A1_Casc_Naor | 3.216 | 77.99 | 23.15 | 4.98 | 3.245 | 1693.2 |
| Cap=1/3, c_ask=1.5 | A2_Casc_OwnDP | 3.426 | 77.46 | 25.32 | 4.63 | 2.193 | 1694.4 |
| Cap=1/3, c_ask=1.5 | B1_JG_Naor | 2.576 | 73.69 | 35.33 | 9.56 | 3.185 | 1584.6 |
| Cap=1/3, c_ask=1.5 | B2_JG_OwnDP | 3.135 | 73.65 | 35.67 | 9.06 | 1.081 | 1588.3 |
| Cap=1/3, c_ask=1.5 | C1_VoI_Naor | 3.176 | 78.03 | 22.92 | 5.30 | 3.486 | 1684.1 |
| Cap=1/3, c_ask=1.5 | C2_VoI_OwnDP | 3.462 | 77.58 | 25.03 | 5.10 | 2.171 | 1687.2 |
| Cap=1/5, c_ask=1.5 | A1_Casc_Naor | 1.795 | 70.30 | 48.70 | 2.93 | 5.780 | 1699.5 |
| Cap=1/5, c_ask=1.5 | A2_Casc_OwnDP | 1.937 | 70.63 | 47.07 | 2.87 | 4.989 | 1705.8 |
| Cap=1/5, c_ask=1.5 | B1_JG_Naor | 1.709 | 68.61 | 53.11 | 4.22 | 4.893 | 1627.7 |
| Cap=1/5, c_ask=1.5 | B2_JG_OwnDP | 2.026 | 69.58 | 49.68 | 3.62 | 3.659 | 1627.6 |
| Cap=1/5, c_ask=1.5 | C1_VoI_Naor | 1.782 | 70.25 | 48.88 | 3.06 | 5.835 | 1697.1 |
| Cap=1/5, c_ask=1.5 | C2_VoI_OwnDP | 1.935 | 70.61 | 47.10 | 2.92 | 4.981 | 1705.2 |

## Table 1B: Controlled Full 3x2 (Shared HEB k=8, Applicable Online ON)

| Regime | Casc+Naor | Casc+OwnDP | JG+Naor | JG+OwnDP | VoI+Naor | **VoI+DP** | dStrat(vs Casc\|DP) | dStrat(vs JG\|DP) | dPrice(VoI) | DiD(vs Casc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cap=2/2, c_ask=1.5 | 4.284 | 4.278 | 4.369 | 4.408 | 4.622 | **4.631** | +0.353 | +0.222 | +0.009 | +0.015 |
| Cap=1/3, c_ask=1.5 | 3.243 | 3.485 | 2.671 | 3.061 | 3.211 | **3.515** | +0.030 | +0.454 | +0.304 | +0.062 |
| Cap=1/5, c_ask=1.5 | 1.842 | 2.067 | 1.722 | 1.953 | 1.818 | **2.064** | -0.003 | +0.111 | +0.246 | +0.021 |
| Cap=2/2, c_ask=3.0 | 3.423 | 3.418 | 4.216 | 4.216 | 4.357 | **4.399** | +0.982 | +0.184 | +0.043 | +0.049 |
| Cap=1/3, c_ask=3.0 | 2.383 | 2.624 | 1.706 | 2.292 | 2.257 | **2.711** | +0.087 | +0.418 | +0.454 | +0.212 |
| Cap=1/5, c_ask=3.0 | 0.982 | 1.207 | 0.723 | 0.992 | 0.944 | **1.204** | -0.002 | +0.213 | +0.261 | +0.036 |

### Full Decomposed Metrics (Macro-4 Mean Across `c_ask=1.5`)
| Regime | Strategy | Utility | Acc% | Mand Miss% | Waste Defer% | Mean Q | Lazy Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cap=2/2, c_ask=1.5 | A1_Casc_Naor | 4.284 | 80.57 | 13.46 | 11.84 | 0.236 | 1719.5 |
| Cap=2/2, c_ask=1.5 | A2_Casc_OwnDP | 4.278 | 80.57 | 13.66 | 12.19 | 0.217 | 1723.0 |
| Cap=2/2, c_ask=1.5 | B1_JG_Naor | 4.369 | 80.96 | 10.84 | 36.33 | 0.362 | 1461.4 |
| Cap=2/2, c_ask=1.5 | B2_JG_OwnDP | 4.408 | 81.36 | 9.87 | 37.95 | 0.356 | 1458.3 |
| Cap=2/2, c_ask=1.5 | C1_VoI_Naor | 4.622 | 82.07 | 9.42 | 20.34 | 0.298 | 1603.0 |
| Cap=2/2, c_ask=1.5 | C2_VoI_OwnDP | 4.631 | 82.31 | 8.61 | 23.19 | 0.283 | 1586.4 |
| Cap=1/3, c_ask=1.5 | A1_Casc_Naor | 3.243 | 77.89 | 23.62 | 5.01 | 3.099 | 1687.7 |
| Cap=1/3, c_ask=1.5 | A2_Casc_OwnDP | 3.485 | 77.15 | 26.60 | 4.71 | 1.805 | 1686.3 |
| Cap=1/3, c_ask=1.5 | B1_JG_Naor | 2.671 | 73.75 | 35.08 | 9.07 | 2.886 | 1586.2 |
| Cap=1/3, c_ask=1.5 | B2_JG_OwnDP | 3.061 | 73.39 | 36.33 | 8.69 | 1.162 | 1591.1 |
| Cap=1/3, c_ask=1.5 | C1_VoI_Naor | 3.211 | 77.90 | 23.39 | 5.37 | 3.283 | 1678.8 |
| Cap=1/3, c_ask=1.5 | C2_VoI_OwnDP | 3.515 | 77.21 | 26.48 | 5.18 | 1.770 | 1677.2 |
| Cap=1/5, c_ask=1.5 | A1_Casc_Naor | 1.842 | 70.15 | 49.43 | 3.00 | 5.392 | 1685.6 |
| Cap=1/5, c_ask=1.5 | A2_Casc_OwnDP | 2.067 | 70.49 | 48.20 | 2.81 | 4.217 | 1676.6 |
| Cap=1/5, c_ask=1.5 | B1_JG_Naor | 1.722 | 68.61 | 53.05 | 4.12 | 4.816 | 1628.2 |
| Cap=1/5, c_ask=1.5 | B2_JG_OwnDP | 1.953 | 69.54 | 50.07 | 3.74 | 4.049 | 1626.9 |
| Cap=1/5, c_ask=1.5 | C1_VoI_Naor | 1.818 | 70.04 | 49.72 | 3.15 | 5.438 | 1683.8 |
| Cap=1/5, c_ask=1.5 | C2_VoI_OwnDP | 2.064 | 70.46 | 48.20 | 2.88 | 4.205 | 1675.6 |
