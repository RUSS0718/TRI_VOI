# Exp 2: Resource-Constrained Decision Performance Frontiers (0-API, 4 Public Domains)

- **Elapsed**: 2516.8s | **E2-A Seeds**: 20 | **E2-B/C Seeds**: 10

## E2-A: Capacity-Utility Sweep (Macro-4 Mean Utility / Mean Q / Mand Recall%)
| Cap | CoVoI | Cascade+OwnDP | JG+OwnDP | NetVoI+DP | SC-Naor (5C) | KL-PBD+ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1/1 | **4.840** (0.00, 92.2%) | 4.361 (0.00, 87.1%) | 4.636 | 4.487 | 4.821 | 4.364 |
| 2/2 | **4.631** (0.28, 91.4%) | 4.278 (0.22, 86.3%) | 4.396 | 4.358 | 4.608 | 4.077 |
| 1/2 | **4.313** (0.55, 85.0%) | 4.213 (0.61, 84.8%) | 3.704 | 4.067 | 4.102 | 2.129 |
| 1/3 | **3.515** (1.77, 73.5%) | 3.346 (2.78, 76.4%) | 3.131 | 3.058 | 3.050 | 0.815 |
| 1/4 | **2.650** (3.16, 60.8%) | 2.393 (4.89, 63.9%) | 2.536 | 2.115 | 2.201 | -0.017 |
| 1/5 | **2.064** (4.21, 51.8%) | 1.808 (6.25, 54.6%) | 1.987 | 1.514 | 1.714 | -0.553 |

## E2-B: Matched Expert Budget (`pure_hard_budget`, Mand Recall% / Budget Util% / True Utility)
| Budget/100 | CoVoI | Cascade+OwnDP | JG+OwnDP | NetVoI+DP | SC-Naor (5C) | KL-PBD+ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 10/100 | **7.7%** (34%, U=0.43) | 6.8% (30%, U=0.38) | 13.9% (64%) | 6.7% | 7.6% | 11.9% |
| 20/100 | **22.2%** (47%, U=1.29) | 24.9% (53%, U=1.48) | 30.9% (73%) | 23.7% | 21.7% | 24.6% |
| 30/100 | **52.2%** (76%, U=2.95) | 49.5% (71%, U=2.90) | 55.8% (91%) | 50.4% | 50.6% | 39.8% |
| 40/100 | **75.0%** (93%, U=4.04) | 78.0% (94%, U=4.07) | 65.5% (93%) | 79.0% | 80.2% | 48.8% |
| 50/100 | **84.6%** (92%, U=4.43) | 83.2% (91%, U=4.16) | 68.0% (91%) | 85.4% | 84.9% | 65.9% |

## E2-C: Safety-Efficiency Frontier (Strict Common Overlap AU-SEF, No Extrapolation)
- Realized Global 5-Method Common `Mean Q` Overlap: **[0.4, 13.753]**
- Global Common-Overlap AU-SEF (%): {'CoVoI': 82.21, 'Cascade+OwnDP': 81.5, 'Joint-Greedy+OwnDP': 69.71, 'NetVoI+DP': 79.12, 'SC-Naor (5C)': 80.11}

| Baseline | Pairwise Overlap [Q_lo, Q_hi] | CoVoI AU-SEF | Baseline AU-SEF | Delta AU-SEF |
| :--- | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | [0.32, 13.753] | 82.08 | 81.38 | +0.70 |
| Joint-Greedy+OwnDP | [0.304, 31.286] | 86.02 | 73.15 | +12.87 |
| NetVoI+DP | [0.343, 20.744] | 84.14 | 81.87 | +2.27 |
| SC-Naor (5C) | [0.4, 22.16] | 84.51 | 83.23 | +1.28 |
| KL-PBD+ | [0.304, 7.069] | 77.81 | 65.22 | +12.59 |
| Cascade+SharedDP | [0.32, 13.355] | 81.92 | 81.28 | +0.64 |