# Two-Block Main Benchmark: Native Original-Paper Baselines vs. Controlled DP Competitors vs. CoVoI

- **Generated (UTC/Local)**: `2026-12-03 23:59:29` | **Elapsed**: `506.5s` | **Live API Spend**: `RMB 0.00` | **Seeds**: `20`
- **Block A (Native Baselines & Heuristic Proxies)**: Published methods executed without borrowing our Bellman DP or `2C-Self` (`Entropy-ASK (Proxy)` & `Consensus-DEFER (Proxy)` are single-action heuristic proxies with `Entropy-ASK` gated by shared candidate questions; `ACL-2026-VoI` is a 1-candidate 1-step adaptation; `KL-PBD+ (Warm, 2C)` uses warm-start priors and its paper's memoryless-service DP; `SC-Naor (5C)` uses static Naor pricing + 5-call SC).
- **Block B (Controlled DP-Equipped Competitors)**: `NetVoI+DP` (*+2C-Self, +SharedDP*), `Joint-Greedy+OwnDP` (*+2C-Self, +OwnDP*), and `Cascade+OwnDP` (*+2C-Self, +OwnDP*).

## 1. Cross-Suite Macro-4 Summary (`Cap in {2/2, 1/3}` Main Regime & `Cap=1/5` Stress)

| Block | Method | Public-4 U (`2/2,1/3`) | Public-4 Acc% | Public-4 Rec% | Public-4 Q | Public-4 U (`1/5`) | Blind-B U (`2/2,1/3`) | Blind-B Rec% | Blind-A U (`2/2,1/3`) | Blind-A Rec% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A (Native) | Direct-ACT | -2.471 | 37.6 | 0.0 | 0.00 | -2.471 | -3.136 | 0.0 | -3.882 | 0.0 |
| A (Native) | Entropy-ASK (Proxy) | -1.850 | 41.9 | 0.0 | 0.00 | -1.850 | -2.425 | 0.0 | -3.216 | 0.0 |
| A (Native) | Consensus-DEFER (Proxy) | -0.998 | 47.8 | 21.7 | 0.55 | -2.370 | -1.679 | 13.0 | -2.337 | 17.1 |
| A (Native) | Naive-Cascade | 0.570 | 64.2 | 71.4 | 3.62 | -4.275 | 0.404 | 62.2 | -0.581 | 36.5 |
| A (Native) | ACL-2026-VoI (Native) | -0.284 | 52.0 | 0.0 | 0.00 | -0.284 | -0.859 | 0.0 | -2.658 | 0.0 |
| A (Native) | ACL-2026-VoI+PostDefer | 0.819 | 58.7 | 20.2 | 0.13 | 0.775 | 0.258 | 23.2 | -1.737 | 21.9 |
| A (Native) | Calibrated-Cascade (Native) | 3.257 | 79.9 | 84.2 | 3.41 | 0.815 | 2.426 | 82.3 | 1.409 | 73.8 |
| A (Native) | Joint-Greedy (Native) | 2.883 | 77.8 | 79.1 | 3.95 | 0.697 | 1.913 | 79.8 | 1.492 | 75.3 |
| A (Native) | KL-PBD (Native) | 1.925 | 67.0 | 68.2 | 0.56 | -1.010 | 1.182 | 68.2 | 1.764 | 68.5 |
| A (Native) | KL-PBD+ (Warm, 2C) | 2.446 | 69.0 | 75.6 | 0.66 | -0.553 | 1.766 | 73.3 | 1.845 | 68.2 |
| A (Native) | SC-Naor (5C) | 3.829 | 80.0 | 84.3 | 2.10 | 1.714 | 2.950 | 80.5 | 2.004 | 71.3 |
| B (+OwnDP) | NetVoI+DP | 3.708 | 78.3 | 81.8 | 1.51 | 1.514 | 3.028 | 82.0 | 1.961 | 68.4 |
| B (+OwnDP) | Joint-Greedy+OwnDP | 3.764 | 77.5 | 77.0 | 0.76 | 1.987 | 2.821 | 75.5 | 2.441 | 70.5 |
| B (+OwnDP) | Cascade+OwnDP | 3.812 | 79.3 | 81.4 | 1.50 | 1.808 | 2.983 | 81.5 | 2.022 | 70.3 |
| **Ours** | CoVoI | 4.073 | 79.8 | 82.5 | 1.03 | 2.064 | 3.189 | 79.9 | 2.501 | 70.8 |

## 2. CoVoI Win Counts & Pooled Two-Stage Cluster Bootstrap (`All 3 Caps`, Holm–Bonferroni across all 14 baselines)

### Public_4: 4 Canonical Public Domains (MediQ, ContractNLI, ShARC_B, TauBench_B)
- **Main (`2/2, 1/3`) Macro U**: `CoVoI = 4.073` vs Best Block-A Native (`SC-Naor (5C) = 3.829`, `d=+0.244`) vs Best Block-B (`Cascade+OwnDP = 3.812`, `d=+0.261`).
- **Cell Wins (`CoVoI` vs Best Block-A Native)**: `5/8` (`Main`), `9/12` (`All 3 Caps`).
- **Cell Wins (`CoVoI` vs Best Block-B `+OwnDP`)**: `5/8` (`Main`), `7/12` (`All 3 Caps`).

| Baseline | Block | Mean dU (`Main 2/2,1/3`) | 95% CI (`Main`) | p_holm (`Main`) | Mean dU (`All 3 Caps`) | 95% CI (`All 3`) | p_holm (`All 3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct-ACT | A | +6.787 | [+6.208, +7.369] | 0.0000 | +6.100 | [+5.545, +6.649] | 0.0000 |
| Entropy-ASK (Proxy) | A | +6.095 | [+5.542, +6.638] | 0.0000 | +5.408 | [+4.897, +5.911] | 0.0000 |
| Consensus-DEFER (Proxy) | A | +5.300 | [+4.749, +5.849] | 0.0000 | +5.062 | [+4.539, +5.582] | 0.0000 |
| Naive-Cascade | A | +3.492 | [+3.020, +3.957] | 0.0000 | +4.426 | [+3.942, +4.914] | 0.0000 |
| ACL-2026-VoI (Native) | A | +4.497 | [+4.011, +4.994] | 0.0000 | +3.810 | [+3.388, +4.247] | 0.0000 |
| ACL-2026-VoI+PostDefer | A | +3.322 | [+2.886, +3.790] | 0.0000 | +2.652 | [+2.251, +3.089] | 0.0000 |
| Calibrated-Cascade (Native) | A | +0.852 | [+0.707, +1.004] | 0.0000 | +0.991 | [+0.855, +1.129] | 0.0000 |
| Joint-Greedy (Native) | A | +1.237 | [+1.047, +1.429] | 0.0000 | +1.277 | [+1.108, +1.449] | 0.0000 |
| KL-PBD (Native) | A | +2.212 | [+1.891, +2.519] | 0.0000 | +2.549 | [+2.199, +2.883] | 0.0000 |
| KL-PBD+ (Warm, 2C) | A | +1.702 | [+1.379, +2.007] | 0.0000 | +2.065 | [+1.702, +2.407] | 0.0000 |
| SC-Naor (5C) | A | +0.250 | [+0.145, +0.359] | 0.0000 | +0.284 | [+0.193, +0.380] | 0.0000 |
| NetVoI+DP | B | +0.397 | [+0.250, +0.539] | 0.0000 | +0.470 | [+0.314, +0.623] | 0.0000 |
| Joint-Greedy+OwnDP | B | +0.330 | [+0.155, +0.501] | 0.0000 | +0.237 | [+0.079, +0.394] | 0.0032 |
| Cascade+OwnDP | B | +0.272 | [+0.161, +0.382] | 0.0000 | +0.274 | [+0.190, +0.359] | 0.0000 |

### Blind_Setup_B: Exp 4 Entity-Disjoint Blind Holdout — Setup B (DS-v4.1-Flash -> Oracle)
- **Main (`2/2, 1/3`) Macro U**: `CoVoI = 3.189` vs Best Block-A Native (`SC-Naor (5C) = 2.950`, `d=+0.239`) vs Best Block-B (`NetVoI+DP = 3.028`, `d=+0.161`).
- **Cell Wins (`CoVoI` vs Best Block-A Native)**: `5/8` (`Main`), `8/12` (`All 3 Caps`).
- **Cell Wins (`CoVoI` vs Best Block-B `+OwnDP`)**: `5/8` (`Main`), `8/12` (`All 3 Caps`).

| Baseline | Block | Mean dU (`Main 2/2,1/3`) | 95% CI (`Main`) | p_holm (`Main`) | Mean dU (`All 3 Caps`) | 95% CI (`All 3`) | p_holm (`All 3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct-ACT | A | +5.937 | [+5.117, +6.729] | 0.0000 | +5.372 | [+4.574, +6.131] | 0.0000 |
| Entropy-ASK (Proxy) | A | +5.267 | [+4.501, +6.000] | 0.0000 | +4.702 | [+3.991, +5.376] | 0.0000 |
| Consensus-DEFER (Proxy) | A | +4.443 | [+3.642, +5.231] | 0.0000 | +3.985 | [+3.197, +4.741] | 0.0000 |
| Naive-Cascade | A | +2.594 | [+1.907, +3.284] | 0.0000 | +2.665 | [+2.026, +3.318] | 0.0000 |
| ACL-2026-VoI (Native) | A | +3.876 | [+3.260, +4.511] | 0.0000 | +3.311 | [+2.765, +3.866] | 0.0000 |
| ACL-2026-VoI+PostDefer | A | +2.915 | [+2.306, +3.539] | 0.0000 | +2.417 | [+1.842, +2.998] | 0.0000 |
| Calibrated-Cascade (Native) | A | +0.761 | [+0.485, +1.048] | 0.0000 | +0.806 | [+0.562, +1.063] | 0.0000 |
| Joint-Greedy (Native) | A | +1.229 | [+0.899, +1.554] | 0.0000 | +1.269 | [+0.934, +1.600] | 0.0000 |
| KL-PBD (Native) | A | +1.876 | [+1.366, +2.354] | 0.0000 | +2.224 | [+1.674, +2.761] | 0.0000 |
| KL-PBD+ (Warm, 2C) | A | +1.311 | [+0.869, +1.747] | 0.0000 | +1.656 | [+1.141, +2.159] | 0.0000 |
| SC-Naor (5C) | A | +0.240 | [+0.023, +0.468] | 0.0688 | +0.237 | [+0.030, +0.450] | 0.0544 |
| NetVoI+DP | B | +0.170 | [-0.025, +0.373] | 0.0872 | +0.169 | [-0.016, +0.358] | 0.0724 |
| Joint-Greedy+OwnDP | B | +0.337 | [+0.132, +0.543] | 0.0064 | +0.304 | [+0.125, +0.482] | 0.0016 |
| Cascade+OwnDP | B | +0.226 | [+0.037, +0.418] | 0.0624 | +0.208 | [+0.067, +0.355] | 0.0132 |

### Blind_Setup_A: Exp 4 Entity-Disjoint Blind Holdout — Setup A (Qwen3-8B -> DS-v4.1-Flash)
- **Main (`2/2, 1/3`) Macro U**: `CoVoI = 2.501` vs Best Block-A Native (`SC-Naor (5C) = 2.004`, `d=+0.497`) vs Best Block-B (`Joint-Greedy+OwnDP = 2.441`, `d=+0.060`).
- **Cell Wins (`CoVoI` vs Best Block-A Native)**: `4/8` (`Main`), `8/12` (`All 3 Caps`).
- **Cell Wins (`CoVoI` vs Best Block-B `+OwnDP`)**: `5/8` (`Main`), `9/12` (`All 3 Caps`).

| Baseline | Block | Mean dU (`Main 2/2,1/3`) | 95% CI (`Main`) | p_holm (`Main`) | Mean dU (`All 3 Caps`) | 95% CI (`All 3`) | p_holm (`All 3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct-ACT | A | +5.782 | [+4.835, +6.715] | 0.0000 | +5.072 | [+4.192, +5.951] | 0.0000 |
| Entropy-ASK (Proxy) | A | +5.081 | [+4.134, +6.038] | 0.0000 | +4.371 | [+3.489, +5.252] | 0.0000 |
| Consensus-DEFER (Proxy) | A | +4.158 | [+3.164, +5.141] | 0.0000 | +3.531 | [+2.595, +4.467] | 0.0000 |
| Naive-Cascade | A | +2.782 | [+1.942, +3.608] | 0.0000 | +2.370 | [+1.562, +3.141] | 0.0000 |
| ACL-2026-VoI (Native) | A | +4.805 | [+4.015, +5.595] | 0.0000 | +4.095 | [+3.394, +4.779] | 0.0000 |
| ACL-2026-VoI+PostDefer | A | +3.982 | [+3.237, +4.703] | 0.0000 | +3.415 | [+2.733, +4.077] | 0.0000 |
| Calibrated-Cascade (Native) | A | +1.136 | [+0.862, +1.414] | 0.0000 | +1.200 | [+0.919, +1.491] | 0.0000 |
| Joint-Greedy (Native) | A | +0.972 | [+0.663, +1.275] | 0.0000 | +1.257 | [+0.935, +1.567] | 0.0000 |
| KL-PBD (Native) | A | +0.540 | [+0.085, +0.981] | 0.0612 | +0.987 | [+0.483, +1.483] | 0.0000 |
| KL-PBD+ (Warm, 2C) | A | +0.510 | [+0.059, +0.926] | 0.0612 | +0.954 | [+0.463, +1.430] | 0.0008 |
| SC-Naor (5C) | A | +0.507 | [+0.232, +0.786] | 0.0016 | +0.661 | [+0.384, +0.949] | 0.0000 |
| NetVoI+DP | B | +0.517 | [+0.281, +0.762] | 0.0000 | +0.588 | [+0.343, +0.846] | 0.0000 |
| Joint-Greedy+OwnDP | B | +0.033 | [-0.244, +0.305] | 0.8248 | +0.110 | [-0.149, +0.376] | 0.4204 |
| Cascade+OwnDP | B | +0.514 | [+0.337, +0.704] | 0.0000 | +0.423 | [+0.263, +0.595] | 0.0000 |

## 3. External Prompting Baseline Reference (`Queue-Aware CoT` from E1-1, Live API Evaluated on MediQ & ContractNLI)

> **Backbone Alignment Note**: Same-backbone `Delta` is reported ONLY for `Qwen/Qwen3-8B` vs. `E1-3` `Qwen/Qwen3-8B CoVoI` (`independent_clarify`). `deepseek-v4.1-flash-1017` Queue-CoT is listed purely as a reference (`NA` for cross-backbone subtraction vs `Qwen3.5-35B`).

| Domain | Cap | Backbone | Queue-CoT U | Same-Backbone CoVoI U | Same-Backbone Delta | Queue-CoT Mean Q |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| MediQ-Test-Disjoint | 2/2 | Qwen/Qwen3-8B | -1.711 | 3.575 | +5.286 | 0.07 |
| MediQ-Test-Disjoint | 2/2 | deepseek-v4.1-flash-1017 | 3.702 | NA (diff. backbone) | NA | 0.19 |
| MediQ-Test-Disjoint | 1/3 | Qwen/Qwen3-8B | -1.277 | -0.222 | +1.055 | 0.27 |
| MediQ-Test-Disjoint | 1/3 | deepseek-v4.1-flash-1017 | 0.867 | NA (diff. backbone) | NA | 9.26 |
| ContractNLI-Triage | 2/2 | Qwen/Qwen3-8B | -1.294 | 4.442 | +5.736 | 0.13 |
| ContractNLI-Triage | 2/2 | deepseek-v4.1-flash-1017 | 4.217 | NA (diff. backbone) | NA | 0.24 |
| ContractNLI-Triage | 1/3 | Qwen/Qwen3-8B | -1.533 | -0.849 | +0.684 | 1.01 |
| ContractNLI-Triage | 1/3 | deepseek-v4.1-flash-1017 | -2.552 | NA (diff. backbone) | NA | 17.01 |

