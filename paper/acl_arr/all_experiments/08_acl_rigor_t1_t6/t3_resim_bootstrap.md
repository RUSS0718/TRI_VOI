# T3: Unified Equal-Weight Macro Re-Simulated Stratified Cluster Bootstrap (0-API)

- **Generated**: `2026-12-03 11:58:38` | **Total Elapsed**: `1417.7s` | **Replicates**: `B_blind=2000` (finite $p_{\min}=0.0005$), `B_public=1000` (finite $p_{\min}=0.0010$) | **CRN**: Paired entity-cluster resampling + full stream re-simulation from `q_0=0` (adjusted below the 5,000 target due to 14-core CPU budget, with exact Monte Carlo SEs reported).
- **Exp 4 Manifest Audit (Zero Overlap & SHA-256 Lock=`True`)**: Smoke `72` items (`56` entities), Calibration **`204`** items (`155` entities), Test **`424`** items (**`322` independent entity clusters**: ContractNLI 108, MediQ 120, ShARC 40, TauBench 54); Formal Cal+Test = `628` items.
- **Proxy External Validity Caveat**: Setup A uses `DS-v4.1-Flash` as an LLM specialist proxy and Setup B uses simulated Oracle (`p_e=0.90`); neither equals live human clinician or lawyer deployment.

## Blind Holdout Setup B (`DS-v4.1-Flash -> Simulated Oracle`)
### Slice `Main_22_13` (`n_cells=8`)
- **Equal-Weight Macro Mean Utility**: `CoVoI=3.189`, `Casc+OwnDP=2.983`, `JG+OwnDP=2.821`, `NetVoI+DP=3.028`, `SC-Naor=2.950`, `KL-PBD+=1.766`.
- **Simultaneous Margin vs Macro-Best (`NetVoI+DP`)**: `pt=+0.161`, 95% Simultaneous CI `[-0.158, +0.339]`, `p_raw=0.4153`.
- **Post-Hoc Cell Wins / Positive Regret**: `4/8` | `Mean Pos Regret=0.087` (Simultaneous 95% CI `[0.0736, 0.4248]`). *(Note: per-cell best baseline is post-hoc selected; primary claims rely strictly on the fixed 5-baseline Holm family below.)*

| Baseline (Pre-Fixed Family) | Macro dU (20-Seed) | Re-Sim Boot Mean | Re-Sim 95% CI | MC SE (CI) | p_raw (Finite) | p_holm | [Sensitivity] Old Fixed-Trace Item dU | [Sens] Old p_holm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.205 | +0.182 | [-0.085, +0.453] | ±0.012/±0.015 | 0.1784 | 0.3568 | +0.226 | 0.0270 |
| Joint-Greedy+OwnDP | +0.368 | +0.371 | [+0.061, +0.683] | ±0.015/±0.015 | 0.0265 | 0.1060 | +0.337 | 0.0025 |
| NetVoI+DP | +0.161 | +0.155 | [-0.138, +0.437] | ±0.012/±0.016 | 0.2964 | 0.3568 | +0.170 | 0.0740 |
| SC-Naor (5C) | +0.238 | +0.240 | [-0.048, +0.523] | ±0.012/±0.012 | 0.1055 | 0.3164 | +0.240 | 0.0680 |
| KL-PBD+ | +1.423 | +1.388 | [+0.839, +1.969] | ±0.023/±0.022 | 0.0005 | 0.0025 | +1.311 | 0.0025 |

### Slice `All_3_Caps` (`n_cells=12`)
- **Equal-Weight Macro Mean Utility**: `CoVoI=2.589`, `Casc+OwnDP=2.394`, `JG+OwnDP=2.265`, `NetVoI+DP=2.423`, `SC-Naor=2.356`, `KL-PBD+=0.795`.
- **Simultaneous Margin vs Macro-Best (`NetVoI+DP`)**: `pt=+0.166`, 95% Simultaneous CI `[-0.127, +0.303]`, `p_raw=0.3683`.
- **Post-Hoc Cell Wins / Positive Regret**: `7/12` | `Mean Pos Regret=0.088` (Simultaneous 95% CI `[0.0966, 0.4109]`). *(Note: per-cell best baseline is post-hoc selected; primary claims rely strictly on the fixed 5-baseline Holm family below.)*

| Baseline (Pre-Fixed Family) | Macro dU (20-Seed) | Re-Sim Boot Mean | Re-Sim 95% CI | MC SE (CI) | p_raw (Finite) | p_holm | [Sensitivity] Old Fixed-Trace Item dU | [Sens] Old p_holm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.194 | +0.166 | [-0.055, +0.389] | ±0.012/±0.014 | 0.1514 | 0.3028 | +0.208 | 0.0150 |
| Joint-Greedy+OwnDP | +0.324 | +0.319 | [+0.074, +0.568] | ±0.012/±0.010 | 0.0165 | 0.0660 | +0.304 | 0.0025 |
| NetVoI+DP | +0.166 | +0.157 | [-0.120, +0.424] | ±0.013/±0.014 | 0.2514 | 0.3028 | +0.169 | 0.0560 |
| SC-Naor (5C) | +0.232 | +0.224 | [-0.041, +0.493] | ±0.012/±0.012 | 0.0945 | 0.2833 | +0.237 | 0.0460 |
| KL-PBD+ | +1.793 | +1.755 | [+1.153, +2.361] | ±0.023/±0.025 | 0.0005 | 0.0025 | +1.656 | 0.0025 |

- **Negative / Loss Cells vs Post-Hoc Best (5)**: `MediQ_Blind__2/2` (-0.148 vs KL-PBD+, MandMiss 10.6% vs 11.2%), `MediQ_Blind__1/3` (-0.298 vs KL-PBD+, MandMiss 38.8% vs 49.8%), `MediQ_Blind__1/5` (-0.358 vs KL-PBD+, MandMiss 54.4% vs 71.5%), `ShARC_Blind__1/3` (-0.061 vs NetVoI+DP, MandMiss 36.5% vs 33.4%), `TauBench_Blind__2/2` (-0.186 vs Cascade+OwnDP, MandMiss 0.0% vs 0.0%)

## Blind Holdout Setup A (`Qwen3-8B -> DS-v4.1-Flash LLM Specialist Proxy`)
### Slice `Main_22_13` (`n_cells=8`)
- **Equal-Weight Macro Mean Utility**: `CoVoI=2.501`, `Casc+OwnDP=2.022`, `JG+OwnDP=2.441`, `NetVoI+DP=1.961`, `SC-Naor=2.004`, `KL-PBD+=1.845`.
- **Simultaneous Margin vs Macro-Best (`Joint-Greedy+OwnDP`)**: `pt=+0.060`, 95% Simultaneous CI `[-0.384, +0.516]`, `p_raw=0.7091`.
- **Post-Hoc Cell Wins / Positive Regret**: `4/8` | `Mean Pos Regret=0.229` (Simultaneous 95% CI `[0.0646, 0.7833]`). *(Note: per-cell best baseline is post-hoc selected; primary claims rely strictly on the fixed 5-baseline Holm family below.)*

| Baseline (Pre-Fixed Family) | Macro dU (20-Seed) | Re-Sim Boot Mean | Re-Sim 95% CI | MC SE (CI) | p_raw (Finite) | p_holm | [Sensitivity] Old Fixed-Trace Item dU | [Sens] Old p_holm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.479 | +0.481 | [+0.103, +0.823] | ±0.020/±0.016 | 0.0265 | 0.1060 | +0.514 | 0.0025 |
| Joint-Greedy+OwnDP | +0.060 | +0.126 | [-0.370, +0.715] | ±0.022/±0.025 | 0.6702 | 0.6702 | +0.033 | 0.8140 |
| NetVoI+DP | +0.540 | +0.594 | [+0.145, +0.986] | ±0.023/±0.024 | 0.0145 | 0.0725 | +0.517 | 0.0025 |
| SC-Naor (5C) | +0.497 | +0.538 | [+0.020, +0.986] | ±0.023/±0.026 | 0.0415 | 0.1060 | +0.507 | 0.0025 |
| KL-PBD+ | +0.656 | +0.669 | [+0.066, +1.242] | ±0.029/±0.024 | 0.0325 | 0.1060 | +0.510 | 0.0380 |

### Slice `All_3_Caps` (`n_cells=12`)
- **Equal-Weight Macro Mean Utility**: `CoVoI=1.745`, `Casc+OwnDP=1.352`, `JG+OwnDP=1.613`, `NetVoI+DP=1.115`, `SC-Naor=1.097`, `KL-PBD+=0.606`.
- **Simultaneous Margin vs Macro-Best (`Joint-Greedy+OwnDP`)**: `pt=+0.133`, 95% Simultaneous CI `[-0.207, +0.472]`, `p_raw=0.3753`.
- **Post-Hoc Cell Wins / Positive Regret**: `8/12` | `Mean Pos Regret=0.153` (Simultaneous 95% CI `[0.0713, 0.5918]`). *(Note: per-cell best baseline is post-hoc selected; primary claims rely strictly on the fixed 5-baseline Holm family below.)*

| Baseline (Pre-Fixed Family) | Macro dU (20-Seed) | Re-Sim Boot Mean | Re-Sim 95% CI | MC SE (CI) | p_raw (Finite) | p_holm | [Sensitivity] Old Fixed-Trace Item dU | [Sens] Old p_holm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.393 | +0.389 | [+0.092, +0.648] | ±0.017/±0.010 | 0.0175 | 0.0350 | +0.423 | 0.0025 |
| Joint-Greedy+OwnDP | +0.133 | +0.189 | [-0.206, +0.651] | ±0.017/±0.025 | 0.3643 | 0.3643 | +0.110 | 0.4130 |
| NetVoI+DP | +0.630 | +0.663 | [+0.262, +1.045] | ±0.018/±0.016 | 0.0015 | 0.0045 | +0.588 | 0.0025 |
| SC-Naor (5C) | +0.648 | +0.685 | [+0.285, +1.084] | ±0.018/±0.022 | 0.0005 | 0.0025 | +0.661 | 0.0025 |
| KL-PBD+ | +1.139 | +1.150 | [+0.583, +1.732] | ±0.027/±0.029 | 0.0005 | 0.0025 | +0.954 | 0.0025 |

- **Negative / Loss Cells vs Post-Hoc Best (4)**: `MediQ_Blind__2/2` (-0.018 vs KL-PBD+, MandMiss 0.8% vs 0.4%), `ContractNLI_Blind__2/2` (-0.321 vs KL-PBD+, MandMiss 9.3% vs 4.5%), `ShARC_Blind__2/2` (-1.465 vs KL-PBD+, MandMiss 36.6% vs 1.9%), `TauBench_Blind__2/2` (-0.028 vs SC-Naor (5C), MandMiss 0.0% vs 0.0%)

## Canonical Public-4 (`MediQ`, `ContractNLI`, `ShARC_B`, `TauBench_B`)
### Slice `Main_22_13` (`n_cells=8`)
- **Equal-Weight Macro Mean Utility**: `CoVoI=4.073`, `Casc+OwnDP=3.812`, `JG+OwnDP=3.764`, `NetVoI+DP=3.708`, `SC-Naor=3.829`, `KL-PBD+=2.446`.
- **Simultaneous Margin vs Macro-Best (`SC-Naor (5C)`)**: `pt=+0.244`, 95% Simultaneous CI `[+0.008, +0.331]`, `p_raw=0.0390`.
- **Post-Hoc Cell Wins / Positive Regret**: `4/8` | `Mean Pos Regret=0.042` (Simultaneous 95% CI `[0.0371, 0.3023]`). *(Note: per-cell best baseline is post-hoc selected; primary claims rely strictly on the fixed 5-baseline Holm family below.)*

| Baseline (Pre-Fixed Family) | Macro dU (20-Seed) | Re-Sim Boot Mean | Re-Sim 95% CI | MC SE (CI) | p_raw (Finite) | p_holm | [Sensitivity] Old Fixed-Trace Item dU | [Sens] Old p_holm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.261 | +0.249 | [+0.069, +0.436] | ±0.013/±0.014 | 0.0050 | 0.0200 | +0.272 | 0.0050 |
| Joint-Greedy+OwnDP | +0.309 | +0.308 | [+0.062, +0.535] | ±0.013/±0.019 | 0.0130 | 0.0260 | +0.330 | 0.0050 |
| NetVoI+DP | +0.365 | +0.338 | [+0.114, +0.542] | ±0.021/±0.016 | 0.0070 | 0.0210 | +0.397 | 0.0050 |
| SC-Naor (5C) | +0.244 | +0.219 | [+0.048, +0.398] | ±0.010/±0.017 | 0.0190 | 0.0260 | +0.250 | 0.0050 |
| KL-PBD+ | +1.627 | +1.603 | [+1.209, +1.995] | ±0.027/±0.021 | 0.0010 | 0.0050 | +1.702 | 0.0050 |

### Slice `All_3_Caps` (`n_cells=12`)
- **Equal-Weight Macro Mean Utility**: `CoVoI=3.403`, `Casc+OwnDP=3.144`, `JG+OwnDP=3.171`, `NetVoI+DP=2.977`, `SC-Naor=3.124`, `KL-PBD+=1.446`.
- **Simultaneous Margin vs Macro-Best (`Joint-Greedy+OwnDP`)**: `pt=+0.232`, 95% Simultaneous CI `[+0.046, +0.302]`, `p_raw=0.0170`.
- **Post-Hoc Cell Wins / Positive Regret**: `6/12` | `Mean Pos Regret=0.044` (Simultaneous 95% CI `[0.0512, 0.2857]`). *(Note: per-cell best baseline is post-hoc selected; primary claims rely strictly on the fixed 5-baseline Holm family below.)*

| Baseline (Pre-Fixed Family) | Macro dU (20-Seed) | Re-Sim Boot Mean | Re-Sim 95% CI | MC SE (CI) | p_raw (Finite) | p_holm | [Sensitivity] Old Fixed-Trace Item dU | [Sens] Old p_holm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.260 | +0.247 | [+0.103, +0.393] | ±0.017/±0.009 | 0.0050 | 0.0100 | +0.274 | 0.0050 |
| Joint-Greedy+OwnDP | +0.232 | +0.232 | [+0.049, +0.401] | ±0.009/±0.013 | 0.0130 | 0.0130 | +0.237 | 0.0050 |
| NetVoI+DP | +0.427 | +0.408 | [+0.211, +0.601] | ±0.017/±0.011 | 0.0010 | 0.0050 | +0.470 | 0.0050 |
| SC-Naor (5C) | +0.279 | +0.249 | [+0.100, +0.400] | ±0.007/±0.011 | 0.0010 | 0.0050 | +0.284 | 0.0050 |
| KL-PBD+ | +1.957 | +1.918 | [+1.518, +2.305] | ±0.025/±0.025 | 0.0010 | 0.0050 | +2.065 | 0.0050 |

- **Negative / Loss Cells vs Post-Hoc Best (6)**: `MediQ__2/2` (-0.196 vs Joint-Greedy+OwnDP, MandMiss 14.3% vs 11.9%), `ContractNLI__2/2` (-0.077 vs SC-Naor (5C), MandMiss 2.5% vs 2.6%), `ContractNLI__1/5` (-0.179 vs Joint-Greedy+OwnDP, MandMiss 45.7% vs 48.4%), `ShARC_B__2/2` (-0.043 vs Joint-Greedy+OwnDP, MandMiss 17.6% vs 11.6%), `TauBench_B__2/2` (-0.017 vs Cascade+OwnDP, MandMiss 0.0% vs 0.0%), `TauBench_B__1/5` (-0.014 vs Joint-Greedy+OwnDP, MandMiss 41.2% vs 39.8%)

