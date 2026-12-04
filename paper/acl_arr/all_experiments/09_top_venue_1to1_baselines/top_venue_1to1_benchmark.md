# Top-Venue 1:1 Baseline Reproduction Benchmark (Plan B, Issue #39)

- **Generated**: `2026-12-04 13:40:35` | **Elapsed**: `1174.24s` | **Seeds**: `20` | **Re-Sim Bootstrap**: `B=1000`
- **Cumulative API Budget**: `{"tokenrhythm": {"live_calls": 7485, "prompt_tokens": 5487277, "completion_tokens": 866190, "estimated_rmb": 17.9038}, "siliconflow": {"live_calls": 15111, "prompt_tokens": 11047103, "completion_tokens": 1874084, "estimated_rmb": 3.3706}}`

## 1. Cross-Suite Macro-4 Comparison (`Main {2/2, 1/3}` + `Cap=1/5` Stress)

| Block | Method | Blind-B U | Blind-B Rec% | Blind-B Q | Blind-B U(1/5) | Blind-A U | Blind-A Rec% | Public-4(8B) U | Public-4(8B) Rec% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A (Native) | Direct-ACT | -3.136 | 0.0 | 0.00 | -3.136 | -3.882 | 0.0 | -3.647 | 0.0 |
| A (Native) | L2D-Surrogate (ICML 2020) | -8.280 | 98.3 | 15.39 | -25.305 | -8.121 | 96.1 | -22.381 | 98.3 |
| A (Native) | L2D-Surrogate+Naor | 1.187 | 71.8 | 2.94 | -1.358 | 1.403 | 71.1 | 1.593 | 70.9 |
| A (Native) | IntentSim (NAACL 2025) | -0.870 | 0.0 | 0.00 | -0.871 | -2.780 | 0.0 | -2.652 | 0.0 |
| A (Native) | ACL-2026-VoI (1:1 Best-of-3) | -0.864 | 0.0 | 0.00 | -0.864 | -2.873 | 0.0 | -2.119 | 0.0 |
| A (Native) | KL-PBD (Native) | 1.182 | 68.2 | 0.59 | -1.724 | 1.764 | 68.5 | 2.096 | 67.9 |
| A (Native) | KL-PBD+ (Warm, 2C) | 1.766 | 73.3 | 0.60 | -1.145 | 1.845 | 68.2 | 2.154 | 71.8 |
| A (Native) | SC-Naor (5C) | 2.950 | 80.5 | 2.06 | 1.168 | 2.004 | 71.3 | 2.348 | 76.6 |
| A (Native) | Calibrated-Cascade (Native) | 2.426 | 82.3 | 3.12 | 0.506 | 1.409 | 73.8 | 1.729 | 76.8 |
| A (Native) | Joint-Greedy (Native) | 1.913 | 79.8 | 4.47 | 0.010 | 1.492 | 75.3 | 1.688 | 74.7 |
| B (+OwnDP) | ACL-2026-VoI (1:1)+Full-Defer+OwnDP | 2.816 | 77.4 | 0.79 | 1.152 | 1.208 | 61.5 | 2.141 | 77.3 |
| B (+OwnDP) | Joint-Greedy+OwnDP | 2.821 | 75.5 | 1.00 | 1.153 | 2.441 | 70.5 | 2.516 | 71.3 |
| B (+OwnDP) | Cascade+OwnDP | 2.983 | 81.5 | 1.22 | 1.217 | 2.022 | 70.3 | 2.561 | 77.6 |
| **Ours** | CoVoI | 3.189 | 79.9 | 0.89 | 1.388 | 2.501 | 70.8 | 2.689 | 75.7 |

## 2. Re-Simulated Entity-Cluster Bootstrap & Holm–Bonferroni Inference (`CoVoI - Baseline`)

### Blind_Setup_B (`CoVoI Wins`: Main Best-A `5/8`, Best-B `5/8` | All-3 Best-A `8/12`, Best-B `9/12`)

| Baseline | Main dU (Boot Mean) | Main 95% CI | p_holm (Main) | All-3 dU (Boot Mean) | All-3 95% CI | p_holm (All-3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| IntentSim (NAACL 2025) | +4.014 | [+3.077, +4.927] | 0.0160 | +3.397 | [+2.575, +4.198] | 0.0160 |
| L2D-Surrogate+Naor | +2.002 | [+1.395, +2.592] | 0.0160 | +2.269 | [+1.663, +2.888] | 0.0160 |
| ACL-2026-VoI (1:1 Best-of-3) | +3.994 | [+3.054, +4.934] | 0.0160 | +3.376 | [+2.537, +4.202] | 0.0160 |
| KL-PBD+ (Warm, 2C) | +1.396 | [+0.873, +1.947] | 0.0160 | +1.767 | [+1.186, +2.351] | 0.0160 |
| SC-Naor (5C) | +0.233 | [-0.070, +0.513] | 0.2877 | +0.222 | [-0.073, +0.497] | 0.3297 |
| ACL-2026-VoI (1:1)+Full-Defer+OwnDP | +0.334 | [-0.055, +0.742] | 0.2877 | +0.301 | [-0.058, +0.652] | 0.3297 |
| Joint-Greedy+OwnDP | +0.371 | [+0.058, +0.705] | 0.1279 | +0.318 | [+0.054, +0.584] | 0.1039 |
| Cascade+OwnDP | +0.174 | [-0.103, +0.436] | 0.2877 | +0.159 | [-0.073, +0.393] | 0.3297 |

### Blind_Setup_A (`CoVoI Wins`: Main Best-A `4/8`, Best-B `5/8` | All-3 Best-A `8/12`, Best-B `8/12`)

| Baseline | Main dU (Boot Mean) | Main 95% CI | p_holm (Main) | All-3 dU (Boot Mean) | All-3 95% CI | p_holm (All-3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| IntentSim (NAACL 2025) | +5.264 | [+4.410, +6.082] | 0.0160 | +4.506 | [+3.782, +5.201] | 0.0160 |
| L2D-Surrogate+Naor | +1.129 | [+0.486, +1.699] | 0.0160 | +1.538 | [+0.901, +2.086] | 0.0160 |
| ACL-2026-VoI (1:1 Best-of-3) | +5.366 | [+4.572, +6.109] | 0.0160 | +4.607 | [+3.983, +5.220] | 0.0160 |
| KL-PBD+ (Warm, 2C) | +0.672 | [-0.021, +1.218] | 0.1439 | +1.145 | [+0.536, +1.704] | 0.0160 |
| SC-Naor (5C) | +0.535 | [+0.003, +0.981] | 0.1439 | +0.680 | [+0.278, +1.070] | 0.0300 |
| ACL-2026-VoI (1:1)+Full-Defer+OwnDP | +1.330 | [+0.835, +1.885] | 0.0160 | +1.177 | [+0.732, +1.655] | 0.0160 |
| Joint-Greedy+OwnDP | +0.124 | [-0.373, +0.708] | 0.6553 | +0.185 | [-0.235, +0.683] | 0.3776 |
| Cascade+OwnDP | +0.490 | [+0.089, +0.850] | 0.1039 | +0.394 | [+0.086, +0.667] | 0.0360 |

### Public_4_Qwen8B (`CoVoI Wins`: Main Best-A `2/8`, Best-B `4/8` | All-3 Best-A `4/12`, Best-B `4/12`)

| Baseline | Main dU (Boot Mean) | Main 95% CI | p_holm (Main) | All-3 dU (Boot Mean) | All-3 95% CI | p_holm (All-3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| IntentSim (NAACL 2025) | +5.214 | [+4.217, +5.881] | 0.0160 | +4.204 | [+3.448, +4.751] | 0.0160 |
| L2D-Surrogate+Naor | +0.948 | [+0.109, +1.376] | 0.1439 | +1.230 | [+0.622, +1.645] | 0.0160 |
| ACL-2026-VoI (1:1 Best-of-3) | +4.682 | [+3.697, +5.357] | 0.0160 | +3.672 | [+2.906, +4.250] | 0.0160 |
| KL-PBD+ (Warm, 2C) | +0.385 | [-0.359, +0.820] | 1.0000 | +0.703 | [+0.145, +1.096] | 0.0799 |
| SC-Naor (5C) | +0.278 | [-0.522, +0.637] | 1.0000 | +0.331 | [-0.260, +0.634] | 0.8152 |
| ACL-2026-VoI (1:1)+Full-Defer+OwnDP | +0.432 | [-0.406, +0.922] | 1.0000 | +0.185 | [-0.439, +0.636] | 1.0000 |
| Joint-Greedy+OwnDP | +0.103 | [-0.324, +0.660] | 1.0000 | +0.087 | [-0.228, +0.498] | 1.0000 |
| Cascade+OwnDP | +0.022 | [-0.780, +0.404] | 1.0000 | -0.185 | [-0.781, +0.186] | 1.0000 |

## 3. Same-Backbone `Queue-Aware CoT` vs Matched-Seed `CoVoI` (`Blind_Setup_A` & `Blind_Setup_B`)

| Suite | Backbone | Domain | Cap | Seeds | Queue-CoT U | Matched CoVoI U | Delta | S1/S2 Parse% |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | MediQ_Blind | 2/2 | [0, 1, 2] | 3.876 | **3.852** | `-0.024` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | MediQ_Blind | 1/3 | [0, 1, 2] | 0.556 | **2.205** | `+1.649` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ContractNLI_Blind | 2/2 | [0, 1, 2] | 3.929 | **5.132** | `+1.203` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ContractNLI_Blind | 1/3 | [0, 1, 2] | 3.309 | **4.077** | `+0.768` | 100.0%/99.4% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ShARC_Blind | 2/2 | [0, 1, 2] | 2.308 | **3.263** | `+0.955` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ShARC_Blind | 1/3 | [0, 1, 2] | 1.680 | **1.682** | `+0.002` | 99.7%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | TauBench_Blind | 2/2 | [0, 1, 2] | 6.383 | **5.764** | `-0.619` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | TauBench_Blind | 1/3 | [0, 1, 2] | 1.098 | **1.369** | `+0.271` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | MediQ_Blind | 2/2 | [0, 1, 2] | -1.679 | **3.027** | `+4.706` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | MediQ_Blind | 1/3 | [0, 1, 2] | -1.733 | **-0.189** | `+1.544` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ContractNLI_Blind | 2/2 | [0, 1, 2] | -0.625 | **2.156** | `+2.781` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ContractNLI_Blind | 1/3 | [0, 1, 2] | -1.701 | **1.236** | `+2.937` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ShARC_Blind | 2/2 | [0, 1, 2] | 0.362 | **1.304** | `+0.942` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ShARC_Blind | 1/3 | [0, 1, 2] | -0.044 | **-0.056** | `-0.012` | 99.7%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | TauBench_Blind | 2/2 | [0, 1, 2] | 6.910 | **7.978** | `+1.068` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | TauBench_Blind | 1/3 | [0, 1, 2] | 2.942 | **4.151** | `+1.209` | 100.0%/100.0% |
