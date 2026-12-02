# Exp 4 Phase D: Frozen Blind Holdout Validation (Setup A + Setup B, 4 Entity-Disjoint Domains)

- **Elapsed**: 9272.4s | **Spend**: RMB 5.9502 | **Seeds**: 20
- **Frozen Parameters Verified**: `exp4_freeze_lock.json` SHA-256 matched 100% (`HEB kappa=8`, `Guard lam=0.90`, `Pi lam=0.94`).

## Setup B: deepseek-v4.1-flash-1017 -> Senior Oracle (p_e=0.90)
- **Main (2/2 & 1/3) Wins**: `4/8` | **Mean Pos Regret**: `0.087` | **Worst Regret**: `0.298`
- **Macro Mean Utilities**: {'CoVoI': 3.189, 'Cascade+OwnDP': 2.983, 'Joint-Greedy+OwnDP': 2.821, 'NetVoI+DP': 3.028, 'SC-Naor (5C)': 2.95, 'KL-PBD+': 1.766, 'Direct-ACT': -3.136, 'Cascade+SharedDP': 2.993}

| Domain | Cap | CoVoI | Casc+OwnDP | JG+OwnDP | NetVoI+DP | SC-Naor | KL-PBD+ | dU vs Best (95% Cluster CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MediQ_Blind | 2/2 | **3.526** | 3.214 | 3.521 | 3.372 | 3.613 | 3.674 | -0.148 [-0.607, +0.313] |
| MediQ_Blind | 1/3 | **2.060** | 1.971 | 2.075 | 2.347 | 2.084 | 2.358 | -0.298 [-1.043, +0.408] |
| MediQ_Blind | 1/5 | **1.217** | 1.116 | 1.176 | 1.524 | 1.434 | 1.575 | -0.358 [-1.133, +0.401] |
| ContractNLI_Blind | 2/2 | **4.672** | 4.518 | 4.301 | 4.449 | 4.261 | 3.749 | +0.154 [-0.398, +0.724] |
| ContractNLI_Blind | 1/3 | **4.172** | 3.814 | 3.273 | 3.460 | 3.515 | 0.641 | +0.358 [-0.178, +0.867] |
| ContractNLI_Blind | 1/5 | **3.544** | 3.157 | 3.058 | 2.828 | 2.959 | -0.255 | +0.387 [-0.007, +0.824] |
| ShARC_Blind | 2/2 | **3.058** | 2.300 | 2.819 | 2.500 | 2.995 | 2.481 | +0.063 [-0.201, +0.344] |
| ShARC_Blind | 1/3 | **1.643** | 1.659 | 1.375 | 1.704 | 1.034 | -0.583 | -0.061 [-0.496, +0.425] |
| ShARC_Blind | 1/5 | **0.683** | 0.589 | 0.425 | 0.495 | 0.204 | -2.022 | +0.094 [-0.212, +0.387] |
| TauBench_Blind | 2/2 | **4.767** | 4.953 | 3.924 | 4.953 | 4.920 | 3.952 | -0.186 [-0.859, +0.521] |
| TauBench_Blind | 1/3 | **1.612** | 1.437 | 1.280 | 1.437 | 1.181 | -2.146 | +0.175 [-0.351, +0.722] |
| TauBench_Blind | 1/5 | **0.109** | 0.005 | -0.048 | 0.005 | 0.077 | -3.878 | +0.032 [-0.495, +0.561] |

### Pooled Cluster Bootstrap vs 5 Baselines (Main 2/2 & 1/3, Holm-Bonferroni Adjusted)
| Baseline | Pooled dU (CoVoI - Base) | 95% Cluster Boot CI | Raw p | Holm p |
| :--- | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.226 | [+0.037, +0.418] | 0.0208 | 0.0624 |
| Joint-Greedy+OwnDP | +0.337 | [+0.132, +0.543] | 0.0016 | 0.0064 |
| NetVoI+DP | +0.170 | [-0.025, +0.373] | 0.0872 | 0.0872 |
| SC-Naor (5C) | +0.240 | [+0.023, +0.468] | 0.0344 | 0.0688 |
| KL-PBD+ | +1.311 | [+0.869, +1.747] | 0.0000 | 0.0000 |

## Setup A: Qwen/Qwen3-8B -> deepseek-v4.1-flash-1017 Specialist
- **Main (2/2 & 1/3) Wins**: `4/8` | **Mean Pos Regret**: `0.229` | **Worst Regret**: `1.465`
- **Macro Mean Utilities**: {'CoVoI': 2.501, 'Cascade+OwnDP': 2.022, 'Joint-Greedy+OwnDP': 2.441, 'NetVoI+DP': 1.961, 'SC-Naor (5C)': 2.004, 'KL-PBD+': 1.845, 'Direct-ACT': -3.882, 'Cascade+SharedDP': 2.022}

| Domain | Cap | CoVoI | Casc+OwnDP | JG+OwnDP | NetVoI+DP | SC-Naor | KL-PBD+ | dU vs Best (95% Cluster CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MediQ_Blind | 2/2 | **3.022** | 2.027 | 3.022 | 2.099 | 2.796 | 3.040 | -0.018 [-0.100, +0.037] |
| MediQ_Blind | 1/3 | **-0.247** | -0.736 | -0.253 | -0.667 | -1.191 | -0.490 | +0.006 [-0.232, +0.272] |
| MediQ_Blind | 1/5 | **-1.101** | -1.441 | -1.189 | -1.299 | -1.915 | -1.600 | +0.088 [-0.149, +0.336] |
| ContractNLI_Blind | 2/2 | **3.066** | 1.931 | 3.166 | 2.700 | 3.304 | 3.387 | -0.321 [-0.955, +0.142] |
| ContractNLI_Blind | 1/3 | **1.279** | 0.929 | 0.724 | 0.831 | 0.059 | 0.197 | +0.350 [-0.303, +0.946] |
| ContractNLI_Blind | 1/5 | **0.719** | 0.561 | 0.312 | -0.145 | -0.217 | -0.710 | +0.158 [-0.398, +0.644] |
| ShARC_Blind | 2/2 | **1.109** | 0.558 | 1.745 | 0.791 | 1.227 | 2.574 | -1.465 [-2.811, -0.190] |
| ShARC_Blind | 1/3 | **-0.165** | -0.339 | -0.259 | -0.419 | -1.297 | -1.627 | +0.094 [-0.580, +0.869] |
| ShARC_Blind | 1/5 | **-0.838** | -1.179 | -1.074 | -1.426 | -2.108 | -2.485 | +0.236 [-0.575, +1.115] |
| TauBench_Blind | 2/2 | **7.976** | 7.942 | 7.978 | 7.984 | 8.004 | 7.946 | -0.028 [-0.109, +0.048] |
| TauBench_Blind | 1/3 | **3.970** | 3.868 | 3.405 | 2.370 | 3.133 | -0.263 | +0.102 [-0.454, +0.652] |
| TauBench_Blind | 1/5 | **2.152** | 2.102 | 1.773 | 0.563 | 1.367 | -2.696 | +0.050 [-0.375, +0.536] |

### Pooled Cluster Bootstrap vs 5 Baselines (Main 2/2 & 1/3, Holm-Bonferroni Adjusted)
| Baseline | Pooled dU (CoVoI - Base) | 95% Cluster Boot CI | Raw p | Holm p |
| :--- | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.514 | [+0.337, +0.704] | 0.0000 | 0.0000 |
| Joint-Greedy+OwnDP | +0.033 | [-0.244, +0.305] | 0.8248 | 0.8248 |
| NetVoI+DP | +0.517 | [+0.281, +0.762] | 0.0000 | 0.0000 |
| SC-Naor (5C) | +0.507 | [+0.232, +0.786] | 0.0004 | 0.0012 |
| KL-PBD+ | +0.510 | [+0.059, +0.926] | 0.0240 | 0.0480 |

## Failure & Negative-Delta Cell Audit (Transparent Preservation)

- `Setup_B_DSv41_Oracle | MediQ_Blind | 2/2`: CoVoI `3.526` vs `KL-PBD+` `3.674` (`delta=-0.148`, `MandMiss CoVoI=10.6%` vs `11.2%`, `Q CoVoI=0.38` vs `0.39`)
- `Setup_B_DSv41_Oracle | MediQ_Blind | 1/3`: CoVoI `2.060` vs `KL-PBD+` `2.358` (`delta=-0.298`, `MandMiss CoVoI=38.8%` vs `49.8%`, `Q CoVoI=1.32` vs `0.79`)
- `Setup_B_DSv41_Oracle | MediQ_Blind | 1/5`: CoVoI `1.217` vs `KL-PBD+` `1.575` (`delta=-0.358`, `MandMiss CoVoI=54.4%` vs `71.5%`, `Q CoVoI=3.05` vs `0.64`)
- `Setup_B_DSv41_Oracle | ShARC_Blind | 1/3`: CoVoI `1.643` vs `NetVoI+DP` `1.704` (`delta=-0.061`, `MandMiss CoVoI=36.5%` vs `33.4%`, `Q CoVoI=1.08` vs `1.59`)
- `Setup_B_DSv41_Oracle | TauBench_Blind | 2/2`: CoVoI `4.767` vs `Cascade+OwnDP` `4.953` (`delta=-0.186`, `MandMiss CoVoI=0.0%` vs `0.0%`, `Q CoVoI=0.34` vs `0.32`)
- `Setup_A_Qwen8B_DSv41 | MediQ_Blind | 2/2`: CoVoI `3.022` vs `KL-PBD+` `3.040` (`delta=-0.018`, `MandMiss CoVoI=0.8%` vs `0.4%`, `Q CoVoI=0.49` vs `0.50`)
- `Setup_A_Qwen8B_DSv41 | ContractNLI_Blind | 2/2`: CoVoI `3.066` vs `KL-PBD+` `3.387` (`delta=-0.321`, `MandMiss CoVoI=9.3%` vs `4.5%`, `Q CoVoI=0.45` vs `0.49`)
- `Setup_A_Qwen8B_DSv41 | ShARC_Blind | 2/2`: CoVoI `1.109` vs `KL-PBD+` `2.574` (`delta=-1.465`, `MandMiss CoVoI=36.6%` vs `1.9%`, `Q CoVoI=0.25` vs `0.49`)
- `Setup_A_Qwen8B_DSv41 | TauBench_Blind | 2/2`: CoVoI `7.976` vs `SC-Naor (5C)` `8.004` (`delta=-0.028`, `MandMiss CoVoI=0.0%` vs `0.0%`, `Q CoVoI=0.40` vs `0.41`)