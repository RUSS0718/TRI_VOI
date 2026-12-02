# CoVoI 20-Cell Component Ablation, Kappa Sensitivity, and N_cal Scaling

- Zero live API calls (`¥0.00`); zero edits to frozen `controller.py`.
- Single unified method **`CoVoI`**: HEB Calibration (`kappa=8.0`) + Online Prop. 5B Soft Guard (`lam=0.90, min_obs=4`) + Online Zero-Delay Self-Branch `pi` (`lam=0.94, w=8.0`).

## 1. 20-Cell Component Ablation Summary

| Variant | 20-Cell Mean Util | Wins vs Best Ext | Mean Delta vs Ext | Worst Regret vs Ext |
| --- | ---: | ---: | ---: | ---: |
| CoVoI | 3.515 | 9/20 | +0.051 | 0.144 |
| w/o HEB | 3.468 | 11/20 | +0.004 | 0.380 |
| w/o Online Guard | 3.407 | 7/20 | -0.057 | 0.529 |
| w/o Online Pi | 3.497 | 9/20 | +0.033 | 0.232 |
| w/o Online & HEB | 3.329 | 5/20 | -0.136 | 0.774 |

## 2. HEB Prior Strength (`kappa`) Sensitivity across 20 Cells

| Prior Strength | 20-Cell Mean Util | Wins vs Best Ext | Mean Delta vs Ext | Worst Regret vs Ext |
| --- | ---: | ---: | ---: | ---: |
| kappa=2 | 3.470 | 8/20 | +0.005 | 0.348 |
| kappa=4 | 3.499 | 10/20 | +0.035 | 0.316 |
| kappa=8 | 3.515 | 9/20 | +0.051 | 0.144 |
| kappa=16 | 3.535 | 9/20 | +0.070 | 0.131 |
| kappa=32 | 3.517 | 9/20 | +0.053 | 0.372 |

## 3. 20-Cell Breakdown Table

| Group | Suite | CoVoI | w/o HEB | w/o Guard | w/o Pi | w/o Online & HEB | Best Ext (Name) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Public-4 | MediQ_Q35->DS_2/2 | 4.246 | 4.246 | 4.246 | 4.290 | 4.246 | 4.211 (Joint-Greedy+DP) |
| Public-4 | ContractNLI_Q35->DS_2/2 | 4.452 | 4.471 | 4.452 | 4.416 | 4.343 | 4.483 (SC-Naor (5C)) |
| Public-4 | ShARC_SetupB_DS_2/2 | 3.762 | 3.751 | 3.762 | 3.784 | 3.767 | 3.631 (Joint-Greedy+DP) |
| Public-4 | TauBench_SetupA_2/2 | 7.766 | 7.766 | 7.766 | 7.778 | 7.766 | 7.829 (KL-PBD+) |
| Public-4 | TauBench_SetupB_2/2 | 6.507 | 6.520 | 6.507 | 6.468 | 6.502 | 6.520 (Cascade+DP) |
| Public-4 | MediQ_Q35->DS_1/3 | 3.548 | 3.611 | 3.548 | 3.541 | 3.611 | 3.611 (Cascade+DP) |
| Public-4 | ContractNLI_Q35->DS_1/3 | 2.947 | 2.893 | 2.984 | 2.946 | 2.919 | 2.916 (Cascade+DP) |
| Public-4 | ShARC_SetupB_DS_1/3 | 2.290 | 2.227 | 2.375 | 2.274 | 2.312 | 2.348 (SC-Naor (5C)) |
| Public-4 | TauBench_SetupA_1/3 | 5.919 | 5.842 | 5.877 | 5.919 | 5.782 | 6.043 (SC-Naor (5C)) |
| Public-4 | TauBench_SetupB_1/3 | 5.461 | 5.365 | 5.421 | 5.431 | 5.281 | 5.281 (Cascade+DP) |
| Persona | cooperative_2/2 | 3.605 | 3.563 | 3.605 | 3.552 | 3.566 | 3.667 (SC-Naor (5C)) |
| Persona | cooperative_1/3 | 2.038 | 1.899 | 1.049 | 2.040 | 0.992 | 1.578 (Joint-Greedy+DP) |
| Persona | verbose_hedged_2/2 | 3.542 | 3.566 | 3.542 | 3.505 | 3.468 | 3.556 (Joint-Greedy+DP) |
| Persona | verbose_hedged_1/3 | 0.060 | 0.301 | 0.059 | -0.028 | 0.027 | 0.204 (KL-PBD+) |
| Persona | evasive_2/2 | 3.554 | 3.527 | 3.554 | 3.485 | 3.456 | 3.470 (Joint-Greedy+DP) |
| Persona | evasive_1/3 | 0.727 | 0.670 | 0.348 | 0.706 | 0.291 | 0.368 (Joint-Greedy+DP) |
| Stress-Guard | v1_Noisy_Q35_1/3 | 2.316 | 1.854 | 2.249 | 2.359 | 1.910 | 1.958 (Joint-Greedy+DP) |
| Stress-Guard | v3_Stress_DS_1/3 | 3.689 | 3.447 | 3.558 | 3.663 | 3.448 | 3.827 (Joint-Greedy+DP) |
| Stress-Guard | PublicTri_Q35->DS_1/3 | 1.842 | 1.821 | 1.658 | 1.759 | 1.544 | 1.679 (Joint-Greedy+DP) |
| Stress-Guard | PublicTri_DS_1/3 | 2.038 | 2.026 | 1.589 | 2.057 | 1.340 | 2.114 (Joint-Greedy+DP) |
