# IJCAI 2027 Canonical Tables (Zero-Oracle Unified Single Source of Truth)

Generated automatically by `generate_ijcai_tables.py` using canonical terminology (`Requester`, `Specialist`, `Benchmark v1-Clean`, `Benchmark v1-Noisy`, `Benchmark v2 (Implicit-Override)`, `Public-Tri`, `Benchmark v3`, `MediQ-Holdout`, `MediQ-Test-Disjoint`). **Primary Method across Sections 0–10: `Tri-VoI-MDP` (`Deploy-Self`, 100% Zero-Oracle)** — 2-Call coarse sufficient statistic + strictly local `post_missing` self-signal (zero access to simulator `oracle_revealed`) + finite-horizon periodic-drain Bellman DP shadow prices (**Theorem 4 & Propositions 5–5B**). All cross-suite summaries aggregate strictly over the **12 deduplicated unique `(dataset, generalist_model)` suites** (including `Public-Tri / DeepSeek-V3.2`; supplementary ablations are separated into Section 9G). **Ethics & Simulation Scope**: MediQ-derived suites (`Public-Tri`, `MediQ-Holdout`, `MediQ-Test-Disjoint`) evaluate *scope-of-practice / regulatory governance triage adapted from MediQ* with simulated specialist queues and utility/cost parameters (no real patient interventions or human-subject trials). **Bolding marks true row/column best non-Oracle metric.**

## Section 0: Cross-Suite Quantitative Robustness Summary (12 Canonical Unique Suites, 100% Zero-Oracle)

### 0A. Strictly Single-Factor Severe-Congestion (`Cap=1/3, c_ask=1.5`) Bellman Shadow-Pricing Gains (`2C-Self: +Naor -> +MDP`, 12 Unique Suites)
| Policy Family (Matched `2C-Self` Zero-Oracle) | Positive Suites | Min Gain | Median Gain | Mean Gain | Max Gain |
|:---|:---:|---:|---:|---:|---:|
| `Tri-VoI (2C-Self)`: `+Naor -> +MDP` | **12/12** | +0.030 | +0.351 | +0.362 | +0.613 |
| `Calibrated-Cascade (2C-Self)`: `+Naor -> +MDP` | **12/12** | +0.054 | +0.330 | +0.321 | +0.754 |
| `Joint-Greedy (2C-Self)`: `+Naor -> +MDP` | **11/12** | -0.423 | +0.325 | +0.336 | +0.713 |
| `ACL+FD (2C-Self)`: `+Naor -> +MDP` | **11/12** | -0.122 | +0.387 | +0.349 | +0.702 |
| *End-to-End Package Gain*: `Tri-VoI-L2D (5C+Naor) -> Tri-VoI-MDP (2C-Self+MDP)` | **11/12** | -0.116 | +0.304 | +0.355 | +0.737 |

### 0B. Strictly Matched 2-Call Zero-Oracle Minimax Regret (`24` Cells at `c_ask=1.5` & Full `96`-Cell `c_ask` Sweep across All 12 Unique Suites)
| Frontier & Policy (`2C-Self`, Zero-Oracle) | 24-Cell Mean | 24-Cell Wins | 24-Cell Mean Reg | 24-Cell Worst Reg | 96-Cell Mean | 96-Cell Wins | 96-Cell Mean Reg | 96-Cell Worst Reg | 96-Cell Worst-Regret Cell |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| `Shared-DP: CC+MDP (2C-S)` | 3.630 | 3/24 | 0.175 | 0.584 | 3.246 | 15/96 | 0.346 | 1.549 | Public-Tri / Qwen3.5 (Cap=2, c_ask=4.5) |
| `Shared-DP: JG+MDP (2C-S)` | 3.528 | 6/24 | 0.277 | 1.039 | 3.383 | 38/96 | 0.209 | 1.685 | MediQ-Holdout / Q3.5->RealDS (Cap=2, c_ask=0.5) |
| `Shared-DP: ACL+FD+MDP (2C-S)` | 3.590 | 4/24 | 0.214 | 0.723 | 3.299 | 21/96 | 0.294 | 1.171 | v2 / Hy4-preview (Cap=1/3, c_ask=3.0) |
| `Shared-DP: Tri-VoI-MDP (Zero-Oracle)` | 3.711 | 13/24 | 0.094 | 0.705 | 3.467 | 43/96 | 0.125 | 0.718 | Public-Tri / DeepSeek-V3.2 (Cap=1/3, c_ask=0.5) |
| `OwnDP: CC+OwnDP (2C-S)` | 3.631 | 3/24 | 0.168 | 0.802 | 3.244 | 18/96 | 0.345 | 1.600 | Public-Tri / Qwen3.5 (Cap=2, c_ask=4.5) |
| `OwnDP: JG+OwnDP (2C-S)` | 3.532 | 6/24 | 0.266 | 0.897 | 3.378 | 35/96 | 0.211 | 1.547 | MediQ-Holdout / Q3.5->RealDS (Cap=2, c_ask=0.5) |
| `OwnDP: ACL+FD+MDP (2C-S)` | 3.590 | 4/24 | 0.209 | 0.786 | 3.299 | 23/96 | 0.290 | 1.171 | v2 / Hy4-preview (Cap=1/3, c_ask=3.0) |
| `OwnDP: Tri-VoI-MDP (Zero-Oracle)` | 3.711 | 12/24 | 0.088 | 0.768 | 3.467 | 44/96 | 0.121 | 0.774 | Public-Tri / DeepSeek-V3.2 (Cap=1/3, c_ask=3.0) |

## Table 1: `Benchmark v1-Clean` & `Benchmark v1-Noisy` Main Comparison (`Qwen/Qwen3.5-35B-A3B`, `N=360`)
| Method | v1-Clean (Cap=2, c=1.5) | v1-Clean (Cap=2, c=2.5) | v1-Clean (Cap=1/3, c=1.5) | v1-Noisy (Cap=2, c=1.5) | v1-Noisy (Cap=2, c=2.5) | v1-Noisy (Cap=1/3, c=1.5) |
|:---|---:|---:|---:|---:|---:|---:|
| `Direct-ACT` | 2.000 | 2.000 | 2.000 | 0.556 | 0.556 | 0.556 |
| `KL-PBD` | 4.061 | 4.061 | 2.621 | 3.389 | 3.389 | 1.268 |
| `KL-PBD+ (Warm)` | 4.450 | 4.450 | 3.106 | 3.665 | **3.665** | 1.517 |
| `ACL-2026-VoI (Calib)` | 2.182 | 2.333 | 2.182 | 1.142 | 0.715 | 1.142 |
| `ACL-2026-VoI+Post-Defer` | 3.633 | 2.800 | 3.609 | 2.081 | 1.071 | **2.031** |
| `Joint-Greedy+Naor` | 5.190 | 5.015 | 3.188 | **3.887** | 3.618 | 1.295 |
| `Calibrated-Cascade+Naor` | 4.867 | 4.470 | 3.798 | 3.413 | 2.952 | 1.614 |
| `Tri-VoI-L2D` | 5.220 | 5.142 | 3.792 | 3.503 | 3.511 | 1.525 |
| `Tri-VoI-MDP` | **5.343** | **5.196** | **4.048** | 3.755 | 3.463 | 1.946 |

## Table 2: Cross-Benchmark Generalization on `Benchmark v2 (Implicit-Override)` & `Public-Tri (MediQ Scope-of-Practice Triage)`
> **Transparency Note (`Public-Tri`)**: `Public-Tri` models **Scope-of-Practice / Regulatory Governance Triage** adapted from MediQ (`require_defer_for_ok=True` on high-acuity/multi-specialty `Q3`/`Q4_escalate`), alongside raw medical accuracy reported separately in Section 7. `Tri-VoI-MDP` reports strictly Zero-Oracle `Deploy-Self`. Bold marks true row-wise best at `Cap=2, c=1.5`.

| Suite & Model | Miss-F1 / Collapse% | `KL-PBD+ (Warm)` | `ACL-2026-VoI (Live)` | `Joint-Greedy+Naor` | `Calib-Cascade+Naor` | `Tri-VoI-L2D` (Cap=2) | `Tri-VoI-MDP` (Cap=2) | `Tri-VoI-L2D` (1/3) | `Tri-VoI-MDP` (1/3) |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 / `Qwen3.5-35B-A3B` | 0.870 / 78.9% | 3.366 | 2.203 | 4.421 | **4.996** | 4.657 | 4.699 | 3.847 | 4.041 |
| v2 / `DeepSeek-V3.2` | 0.935 / 86.7% | 3.620 | 2.550 | 4.850 | 4.754 | 5.031 | **5.138** | 4.334 | 4.456 |
| v2 / `Hy4-preview` | 1.000 / 91.1% | 3.426 | 3.006 | 5.408 | **6.271** | 6.053 | 6.085 | 5.313 | 5.518 |
| v2 / `Qwen3-8B` | 0.178 / 87.8% | **3.600** | 0.131 | 3.551 | 3.508 | 3.571 | — | 1.163 | — |
| Public-Tri / `Qwen3.5-35B-A3B` | 0.932 / 81.7% | 3.533 | -0.400 | **3.723** | 3.067 | 3.612 | 3.479 | 1.259 | 1.774 |
| Public-Tri / `DeepSeek-V3.2` | 0.831 / 72.5% | 3.443 | -0.792 | 3.331 | 2.769 | 3.327 | **3.598** | 0.417 | 1.381 |
| Public-Tri / `Qwen3-8B` | 0.802 / 91.7% | **3.133** | -3.402 | 2.809 | 2.013 | 2.809 | — | -1.611 | — |

## Table 3: Full-8 56-Cell 2D Minimax Regret (`Tri-VoI-MDP` = Zero-Oracle `Deploy-Self`, Descriptive Sensitivity Envelope — All 8 Grids Included)
| Suite | Method | Mean Util (56) | $\Delta$ vs MDP | Worst-Case Regret | MDP W / T / L |
|:---|:---|---:|---:|---:|:---:|
| v1-Clean (Qwen3.5) | `Tri-VoI-MDP` | **4.623** | — | **0.404** | — |
| v1-Clean (Qwen3.5) | `Tri-VoI-L2D` | 4.470 | -0.153 | 0.616 | 55/0/1 |
| v1-Clean (Qwen3.5) | `Calibrated-Cascade+Naor` | 4.096 | -0.527 | 1.529 | 56/0/0 |
| v1-Clean (Qwen3.5) | `Joint-Greedy+Naor` | 4.329 | -0.295 | 0.987 | 56/0/0 |
| v1-Clean (Qwen3.5) | `KL-PBD+ (Warm)` | 4.049 | -0.574 | 1.388 | 52/0/4 |
| v1-Clean (Qwen3.5) | `ACL-2026-VoI+Full-Defer+Naor` | 4.276 | -0.347 | 0.827 | 55/0/1 |
| v1-Clean (Qwen3.5) | `w/o Queue-Externality` | 4.120 | -0.503 | 1.786 | 54/0/2 |
| v2 (DeepSeek-V3.2) | `Tri-VoI-MDP` | **4.456** | — | **0.254** | — |
| v2 (DeepSeek-V3.2) | `Tri-VoI-L2D` | 4.240 | -0.216 | 1.237 | 37/0/19 |
| v2 (DeepSeek-V3.2) | `Calibrated-Cascade+Naor` | 4.116 | -0.339 | 1.453 | 41/0/15 |
| v2 (DeepSeek-V3.2) | `Joint-Greedy+Naor` | 4.155 | -0.300 | 1.093 | 48/0/8 |
| v2 (DeepSeek-V3.2) | `KL-PBD+ (Warm)` | 3.301 | -1.155 | 2.323 | 56/0/0 |
| v2 (DeepSeek-V3.2) | `ACL-2026-VoI (Live)+Full-Defer+Naor` | 4.192 | -0.263 | 1.063 | 46/0/10 |
| v2 (DeepSeek-V3.2) | `w/o Queue-Externality` | 3.997 | -0.459 | 2.137 | 46/0/10 |
| v2 (Qwen3.5) | `Tri-VoI-MDP` | 4.150 | — | 0.451 | — |
| v2 (Qwen3.5) | `Tri-VoI-L2D` | 4.125 | -0.025 | 0.511 | 30/0/26 |
| v2 (Qwen3.5) | `Calibrated-Cascade+Naor` | 4.230 | +0.080 | 0.554 | 20/0/36 |
| v2 (Qwen3.5) | `Joint-Greedy+Naor` | 3.901 | -0.249 | 0.948 | 45/0/11 |
| v2 (Qwen3.5) | `KL-PBD+ (Warm)` | 3.144 | -1.006 | 2.086 | 55/0/1 |
| v2 (Qwen3.5) | `ACL-2026-VoI (Live)+Full-Defer+Naor` | **4.291** | +0.141 | **0.296** | 15/0/41 |
| v2 (Qwen3.5) | `w/o Queue-Externality` | 3.764 | -0.386 | 1.446 | 35/0/21 |
| v2 (Hy4-preview) | `Tri-VoI-MDP` | 5.239 | — | 1.307 | — |
| v2 (Hy4-preview) | `Tri-VoI-L2D` | 5.154 | -0.085 | 1.410 | 32/12/12 |
| v2 (Hy4-preview) | `Calibrated-Cascade+Naor` | **5.461** | +0.222 | **0.593** | 10/4/42 |
| v2 (Hy4-preview) | `Joint-Greedy+Naor` | 4.695 | -0.544 | 1.410 | 55/0/1 |
| v2 (Hy4-preview) | `KL-PBD+ (Warm)` | 3.255 | -1.983 | 3.354 | 50/0/6 |
| v2 (Hy4-preview) | `ACL-2026-VoI (Live)+Full-Defer+Naor` | 4.995 | -0.244 | 1.426 | 38/0/18 |
| v2 (Hy4-preview) | `w/o Queue-Externality` | 4.907 | -0.331 | 2.276 | 43/13/0 |
| Public-Tri (Qwen3.5, c_def=2.0) | `Tri-VoI-MDP` | **2.478** | — | **0.347** | — |
| Public-Tri (Qwen3.5, c_def=2.0) | `Tri-VoI-L2D` | 2.378 | -0.101 | 0.769 | 40/0/16 |
| Public-Tri (Qwen3.5, c_def=2.0) | `Calibrated-Cascade+Naor` | 1.937 | -0.541 | 2.171 | 55/0/1 |
| Public-Tri (Qwen3.5, c_def=2.0) | `Joint-Greedy+Naor` | 2.407 | -0.072 | 0.766 | 29/0/27 |
| Public-Tri (Qwen3.5, c_def=2.0) | `KL-PBD+ (Warm)` | 2.189 | -0.289 | 1.650 | 31/0/25 |
| Public-Tri (Qwen3.5, c_def=2.0) | `ACL-2026-VoI (Live)+Full-Defer+Naor` | 2.035 | -0.444 | 1.336 | 56/0/0 |
| Public-Tri (Qwen3.5, c_def=2.0) | `w/o Queue-Externality` | 1.810 | -0.668 | 2.119 | 46/0/10 |
| Public-Tri (Qwen3.5, c_def=4.0) | `Tri-VoI-MDP` | 1.321 | — | **0.626** | — |
| Public-Tri (Qwen3.5, c_def=4.0) | `Tri-VoI-L2D` | 1.429 | +0.108 | 0.728 | 18/0/38 |
| Public-Tri (Qwen3.5, c_def=4.0) | `Calibrated-Cascade+Naor` | 1.104 | -0.216 | 1.641 | 39/0/17 |
| Public-Tri (Qwen3.5, c_def=4.0) | `Joint-Greedy+Naor` | **1.475** | +0.154 | 0.728 | 19/0/37 |
| Public-Tri (Qwen3.5, c_def=4.0) | `KL-PBD+ (Warm)` | 0.977 | -0.344 | 1.871 | 38/0/18 |
| Public-Tri (Qwen3.5, c_def=4.0) | `ACL-2026-VoI (Live)+Full-Defer+Naor` | 1.201 | -0.120 | 1.098 | 38/0/18 |
| Public-Tri (Qwen3.5, c_def=4.0) | `w/o Queue-Externality` | 1.044 | -0.277 | 1.761 | 32/0/24 |
| Public-Tri (DeepSeek, c_def=2.0) | `Tri-VoI-MDP` | **2.435** | — | **0.602** | — |
| Public-Tri (DeepSeek, c_def=2.0) | `Tri-VoI-L2D` | 2.086 | -0.349 | 1.290 | 53/0/3 |
| Public-Tri (DeepSeek, c_def=2.0) | `Calibrated-Cascade+Naor` | 1.629 | -0.806 | 2.310 | 56/0/0 |
| Public-Tri (DeepSeek, c_def=2.0) | `Joint-Greedy+Naor` | 2.078 | -0.357 | 1.201 | 53/0/3 |
| Public-Tri (DeepSeek, c_def=2.0) | `KL-PBD+ (Warm)` | 2.184 | -0.252 | 1.773 | 42/0/14 |
| Public-Tri (DeepSeek, c_def=2.0) | `ACL-2026-VoI (Live)+Full-Defer+Naor` | 1.795 | -0.640 | 1.292 | 56/0/0 |
| Public-Tri (DeepSeek, c_def=2.0) | `w/o Queue-Externality` | 1.527 | -0.908 | 2.364 | 51/0/5 |
| Public-Tri (DeepSeek, c_def=4.0) | `Tri-VoI-MDP` | **1.156** | — | **0.760** | — |
| Public-Tri (DeepSeek, c_def=4.0) | `Tri-VoI-L2D` | 0.973 | -0.182 | 0.877 | 40/0/16 |
| Public-Tri (DeepSeek, c_def=4.0) | `Calibrated-Cascade+Naor` | 0.625 | -0.531 | 2.023 | 56/0/0 |
| Public-Tri (DeepSeek, c_def=4.0) | `Joint-Greedy+Naor` | 0.962 | -0.194 | 0.926 | 40/0/16 |
| Public-Tri (DeepSeek, c_def=4.0) | `KL-PBD+ (Warm)` | 0.985 | -0.170 | 1.575 | 32/0/24 |
| Public-Tri (DeepSeek, c_def=4.0) | `ACL-2026-VoI (Live)+Full-Defer+Naor` | 0.812 | -0.343 | 1.144 | 52/0/4 |
| Public-Tri (DeepSeek, c_def=4.0) | `w/o Queue-Externality` | 0.487 | -0.669 | 1.921 | 45/0/11 |

## Section 4: Explicit 2x2 Decomposition (`±EVOI × ±Naor`) & Exact Bellman Shadow Pricing (`Tri-VoI-MDP`, Zero-Oracle)
| Suite / Model | Regime | `JG` | `JG+N` | `CC` | `CC+N` | `ACL+FD+N` | `w/o Ext` | `Tri-VoI-L2D` | `Smooth-Naor` | `Tri-VoI-MDP` | MDP vs L2D | MDP vs CC+N |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1-Clean / Qwen3.5 | Cap=2, c=1.5 | 5.142 | 5.190 | 4.877 | 4.867 | 4.867 | 5.274 | 5.220 | 5.249 | **5.343** | +0.123 | +0.476 |
| v1-Clean / Qwen3.5 | Cap=1/3, c=1.5 | 2.212 | 3.188 | 3.152 | 3.798 | 3.798 | 2.732 | 3.792 | 3.792 | **4.048** | +0.256 | +0.250 |
| v2 / Qwen3.5 | Cap=2, c=1.5 | 4.294 | 4.421 | **4.996** | **4.996** | 4.993 | 4.615 | 4.657 | 4.829 | 4.699 | +0.042 | -0.297 |
| v2 / Qwen3.5 | Cap=1/3, c=1.5 | 2.321 | 3.169 | 3.580 | 3.808 | 3.805 | 2.931 | 3.847 | 3.847 | **4.041** | +0.194 | +0.233 |
| v2 / DeepSeek-V3.2 | Cap=2, c=1.5 | 4.841 | 4.850 | 4.754 | 4.754 | 4.754 | 5.020 | 5.031 | 5.028 | **5.138** | +0.107 | +0.384 |
| v2 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 3.182 | 4.014 | 4.333 | **4.509** | **4.509** | 3.957 | 4.334 | 4.334 | 4.456 | +0.122 | -0.053 |
| v2 / Hy4-preview | Cap=2, c=1.5 | 5.390 | 5.408 | **6.271** | **6.271** | 5.986 | 6.024 | 6.053 | 6.194 | 6.085 | +0.032 | -0.186 |
| v2 / Hy4-preview | Cap=1/3, c=1.5 | 3.860 | 4.711 | 5.378 | 5.512 | 5.021 | 5.252 | 5.313 | 5.313 | **5.518** | +0.205 | +0.006 |
| Public-Tri / Qwen3.5 (c_def=2) | Cap=2, c=1.5 | 3.693 | **3.723** | 3.140 | 3.067 | 3.105 | 3.545 | 3.612 | 3.673 | 3.479 | -0.133 | +0.412 |
| Public-Tri / Qwen3.5 (c_def=2) | Cap=1/3, c=1.5 | 0.224 | 1.450 | 0.053 | 1.347 | 1.251 | -0.057 | 1.259 | 1.259 | **1.774** | +0.515 | +0.427 |
| Public-Tri / Qwen3.5 (c_def=4) | Cap=2, c=1.5 | 2.229 | **2.237** | 1.626 | 1.684 | 1.797 | 1.966 | 1.999 | 1.935 | 2.098 | +0.099 | +0.414 |
| Public-Tri / Qwen3.5 (c_def=4) | Cap=1/3, c=1.5 | 0.187 | **1.082** | -0.017 | 0.853 | 0.784 | -0.247 | 0.780 | 0.764 | 1.023 | +0.243 | +0.170 |
| Public-Tri / DeepSeek (c_def=2) | Cap=2, c=1.5 | 3.520 | 3.331 | 2.905 | 2.769 | 2.871 | 3.505 | 3.327 | 3.288 | **3.598** | +0.271 | +0.829 |
| Public-Tri / DeepSeek (c_def=2) | Cap=1/3, c=1.5 | -0.908 | 0.444 | -0.444 | 0.752 | 0.784 | -0.755 | 0.417 | 0.417 | **1.381** | +0.964 | +0.629 |

## Section 5: 20 Stratified Random `(cal, test)` Resplits (Shared `HeldOutCalibrator(stratify_post_clear=False)` Across ALL Methods)
| Suite | Regime | `Tri-VoI-MDP` (mean±sd) | `Tri-VoI-L2D` | `CC+MDP (2C-S)` | `JG+MDP (2C-S)` | `KL-PBD+(W)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | MDP Wins/20 (L2D/CC2C/JG2C/KL/ACL/JG/CC) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| v1-Clean (Qwen3.5) | Cap=2, c=1.5 | **4.924**±0.39 | 4.871 | 4.860 | 4.800 | 4.424 | 4.680 | 4.707 | 4.830 | 11/12/14/20/17/15/12 |
| v1-Clean (Qwen3.5) | Cap=1/3, c=1.5 | 4.034±0.57 | 3.786 | **4.261** | 3.742 | 3.240 | 3.663 | 3.509 | 4.102 | 16/9/18/19/17/19/12 |
| v2 (Qwen3.5) | Cap=2, c=1.5 | 4.685±0.39 | 4.627 | **4.772** | 4.506 | 3.840 | 4.749 | 4.431 | 4.737 | 8/8/16/20/11/14/11 |
| v2 (Qwen3.5) | Cap=1/3, c=1.5 | **4.117**±0.34 | 3.709 | 4.059 | 3.511 | 2.333 | 3.898 | 3.196 | 3.926 | 18/9/20/20/17/20/16 |
| v2 (DeepSeek-V3.2) | Cap=2, c=1.5 | **4.986**±0.30 | 4.979 | 4.774 | 4.830 | 4.097 | 4.744 | 4.923 | 4.744 | 10/16/16/20/17/12/17 |
| v2 (DeepSeek-V3.2) | Cap=1/3, c=1.5 | 4.230±0.66 | 4.092 | **4.282** | 4.007 | 2.535 | 4.246 | 3.803 | 4.246 | 11/14/15/19/11/18/11 |
| Public-Tri (Qwen3.5) | Cap=2, c=1.5 | 3.480±0.43 | 3.427 | 3.017 | **3.522** | 3.332 | 3.091 | 3.419 | 3.035 | 12/18/8/12/19/12/20 |
| Public-Tri (Qwen3.5) | Cap=1/3, c=1.5 | 1.570±0.52 | 0.903 | **1.725** | 1.703 | 0.649 | 1.149 | 0.968 | 1.188 | 19/8/5/20/17/19/18 |
| Public-Tri (DeepSeek-V3.2) | Cap=2, c=1.5 | 3.356±0.34 | 3.276 | 2.984 | **3.357** | 3.283 | 2.934 | 3.235 | 2.900 | 11/19/10/11/19/13/19 |
| Public-Tri (DeepSeek-V3.2) | Cap=1/3, c=1.5 | 1.547±0.47 | 0.820 | 1.625 | **1.659** | 0.484 | 1.089 | 0.763 | 1.099 | 20/10/7/20/18/20/19 |

## Section 6: Measured SQLite System Token Ledger & Equal-Budget `KL-PBD+ (Warm, 2C)` Parity
> **Token Ledger & Collection-Scope Note**: Per-item columns separate **cached-replay marginal generalist tokens** under `Eager` (computing `diag_init + greedy_act` upfront) vs. deployment `Lazy` execution (skipping `greedy_act` unless Stage-1 chooses `ACT`; note `KL-PBD` requires `greedy_act` for selective delayed-feedback completion checking so `Eager == Lazy`), from **offline benchmark collection total tokens** (`Total Collect`). Both apples-to-apples comparisons (`Eager->Eager` and `Lazy->Lazy`) are shown explicitly.
| Suite | Model | `Tri-VoI` Full (5C) | `Tri-VoI` 2-Call | `Tri-VoI-MDP` | `KL-PBD+ (W, 5C)` | `KL-PBD+ (W, 2C)` | `KL-PBD+ (SC)` | Gen Tok `Full->MDP` Eager (`-E%`) / Lazy (`-L%`) | `KL-2C` Tok | Offline Collect Tot |
|:---|:---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| v1-Clean | Qwen3.5-35B-A3B | 5.220 | **5.416** | 5.343 | 4.450 | 4.557 | 3.767 | 4952->2111 (`-57.4%`) / 4282->1455 (`-66.0%`) | 1895 | 2,258,227 |
| v1-Clean | DeepSeek-V3.2 | **5.506** | **5.506** | 5.504 | 4.553 | 4.545 | 3.654 | 4441->2056 (`-53.7%`) / 3811->1425 (`-62.6%`) | 1706 | 2,032,691 |
| v1-Clean | Hy4-preview | 5.844 | 5.844 | **5.864** | 4.570 | 4.632 | 3.645 | 4622->2125 (`-54.0%`) / 3996->1499 (`-62.5%`) | 1753 | 2,117,437 |
| v2 | Qwen3.5-35B-A3B | 4.657 | **4.750** | 4.699 | 3.366 | 3.355 | 3.221 | 4967->2097 (`-57.8%`) / 4316->1454 (`-66.3%`) | 1897 | 1,293,960 |
| v2 | DeepSeek-V3.2 | 5.031 | 5.031 | **5.138** | 3.620 | 3.708 | 2.965 | 4373->2014 (`-53.9%`) / 3739->1380 (`-63.1%`) | 1701 | 1,174,218 |
| v2 | Hy4-preview | 6.053 | 6.053 | **6.085** | 3.426 | 3.378 | 2.788 | 4562->2076 (`-54.5%`) / 3933->1446 (`-63.2%`) | 1755 | 1,210,682 |

## Section 7: Real-LLM Specialist (`Public-Tri` Scope-of-Practice Triage adapted from MediQ) vs. Semi-Synthetic (`v1/v2`)
| Setup | Regime | `KL-PBD+ (Warm)` | `ACL+FD+Naor` | `Calib-Casc+Naor` | `Joint-Greedy+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` (Zero-Oracle) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Real Scope `Public-Tri`: `Q3.5` -> `DeepSeek` (Stat.) | Cap=2, c_def=2.0, c=1.5 | 3.020 | 2.635 | 2.680 | **3.127** | 3.124 | 3.042 |
| Real Scope `Public-Tri`: `Q3.5` -> `DeepSeek` (Stat.) | Cap=2, c_def=4.0, c=1.5 | 1.471 | **1.963** | 1.785 | 1.355 | 1.477 | 1.855 |
| Real Scope `Public-Tri`: `Q3.5` -> `DeepSeek` (Stat.) | Cap=1/3, c_def=2.0, c=1.5 | 0.279 | 1.276 | 1.367 | 1.420 | 0.960 | **1.591** |
| Real Scope `Public-Tri`: `Q3.5` -> `DS->Q8B` (Shift) | Cap=2, c_def=2.0, c=1.5 | 1.581 | 1.827 | 1.888 | **2.121** | 2.057 | 2.009 |
| Real Scope `Public-Tri`: `Q3.5` -> `DS->Q8B` (Shift) | Cap=2, c_def=4.0, c=1.5 | 0.245 | **1.428** | 1.373 | 1.322 | 1.094 | 1.286 |
| Real Scope `Public-Tri`: `Q3.5` -> `DS->Q8B` (Shift) | Cap=1/3, c_def=2.0, c=1.5 | -0.449 | 0.636 | 0.499 | **0.870** | 0.367 | 0.618 |
| Real Scope `Public-Tri`: `Q8B` -> `DeepSeek` (Floor) | Cap=2, c_def=4.0, c=1.5 | **0.773** | -1.172 | -1.269 | 0.147 | 0.234 | -0.140 |
| Real Scope `Public-Tri`: `Q8B` -> `DeepSeek` (Floor) | Cap=1/3, c_def=2.0, c=1.5 | -1.226 | -1.369 | -1.309 | -1.329 | -1.444 | **-0.354** |
| Pure Cap-Gap `Public-Tri`: `Q8B` -> `Q3.5` | Cap=2, c_def=2.0, c=1.5 | **3.679** | 2.997 | 2.642 | 3.641 | 3.641 | 3.485 |
| Pure Cap-Gap `Public-Tri`: `Q8B` -> `Q3.5` | Cap=1/3, c_def=2.0, c=1.5 | 1.866 | 1.389 | 1.290 | 1.455 | 1.134 | **2.190** |
| Pure Cap-Gap `Public-Tri`: `Q8B` -> `DeepSeek` | Cap=2, c_def=2.0, c=1.5 | **3.046** | 1.108 | 0.679 | 2.794 | 2.794 | 1.160 |
| Pure Cap-Gap `Public-Tri`: `Q8B` -> `DeepSeek` | Cap=1/3, c_def=2.0, c=1.5 | 1.336 | 1.208 | 1.092 | **1.557** | **1.557** | 1.546 |
| Semi-Synth `v1`: `Q3.5` -> `Hy4` + Sim Override | Cap=2, c=1.5 | 5.592 | 5.662 | 5.662 | **6.060** | 5.893 | 5.851 |
| Semi-Synth `v1`: `Q3.5` -> `Hy4` + Sim Override | Cap=1/3, c=1.5 | 3.633 | 4.216 | 4.216 | 3.602 | 4.175 | **4.309** |
| Semi-Synth `v2`: `Q3.5` -> `Hy4` + Sim Override | Cap=2, c=1.5 | 4.652 | 4.789 | 4.772 | **5.044** | 4.795 | 4.659 |
| Semi-Synth `v2`: `Q3.5` -> `Hy4` + Sim Override | Cap=1/3, c=1.5 | 2.563 | **4.062** | 3.906 | 3.525 | 3.908 | 3.930 |

### Section 7b: Split Medical Accuracy vs. Mandatory Scope-Escalation Recall & System Token Ledger (`Public-Tri`, `Q3.5` -> `DeepSeek`)
| Regime | `KL-PBD+ (W)` (Util / RawAcc / EscRec) | `ACL+FD+N` | `CC+Naor` | `JG+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` (Zero-Oracle) | `MDP` Tokens (GenE/GenL/Spec/Tot) |
|:---|---:|---:|---:|---:|---:|---:|:---:|
| Cap=2, c_def=2.0, c=1.5 | 3.020 / 77.9% / 92.2% | 2.635 / 77.5% / 86.7% | 2.680 / 77.9% / 86.7% | **3.127** / 77.9% / 91.1% | 3.124 / 77.9% / 91.1% | 3.042 / 77.5% / 91.1% | 1544/978/578/2122 |
| Cap=2, c_def=4.0, c=1.5 | 1.471 / 77.1% / 92.2% | **1.963** / 79.2% / 85.6% | 1.785 / 79.2% / 82.2% | 1.355 / 79.2% / 72.2% | 1.477 / 78.8% / 77.8% | 1.855 / 78.8% / 85.6% | 1679/1116/475/2154 |
| Cap=1/3, c_def=2.0, c=1.5 | 0.279 / 72.1% / 38.9% | 1.276 / 80.0% / 55.6% | 1.367 / 80.0% / 57.8% | 1.420 / 80.8% / 53.3% | 0.960 / 80.4% / 50.0% | **1.591** / 79.6% / 55.6% | 1921/1421/257/2178 |

## Section 8: Retrospective Zero-Oracle Replay on Frozen `Benchmark v3` & `MediQ-Holdout` (Data Freeze Tag `prereg-blind-v3`, Spend `¥3.32`)

> **Provenance & Synthetic Template-Overlap Disclosure**: Data splits were frozen at `prereg-blind-v3` (when legacy Oracle-NoInfo MDP was active); Zero-Oracle `Deploy-Self` values below represent retrospective policy replay on the frozen trajectories (true prospective `Deploy-Self` blind evaluation is `MediQ-Test-Disjoint` in Section 10). Across all synthetic suites under uniform de-numbered templates: `v1-Clean`=162/360 (45.0% prose, 128/360 triple), `v1-Noisy`=15/360 (4.2% literal rewritten prose over identical underlying tasks), `v2`=89/180 (49.4% prose, 76/180 triple), and `v3`=72/144 (50.0% prose, 51/144 triple; zero-overlap slices in Section 9D).

### Suite A: `Benchmark v3` (4 Unseen Length-Matched Domains, Zero Protocol Code IDs, `N_cal=48, N_test=144`)
| Model & Regime | `Direct-ACT` | `KL-PBD+ (Warm)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` | Realized Tok (`L2D` -> `MDP`) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3` / `Qwen3.5-35B-A3B` (Cap=2, c=1.5) | -0.556 | 3.401 | **4.599** | 4.416 | **4.599** | 4.364 | 4.588 | 4734 -> 2091 |
| `v3` / `Qwen3.5-35B-A3B` (Cap=2, c=2.5) | -0.556 | 3.401 | 4.149 | **4.176** | 4.162 | 4.139 | 4.133 | 4640 -> 2002 |
| `v3` / `Qwen3.5-35B-A3B` (Cap=1/3, c=1.5) | -0.556 | 2.657 | **3.458** | 3.417 | **3.458** | **3.458** | 3.384 | 4815 -> 2187 |
| `v3` / `DeepSeek-V3.2` (Cap=2, c=1.5) | 0.000 | 3.216 | 4.411 | 4.204 | 4.528 | 4.558 | **4.744** | 4466 -> 2036 |
| `v3` / `DeepSeek-V3.2` (Cap=2, c=2.5) | 0.000 | 3.216 | 3.939 | 4.007 | 4.028 | 4.058 | **4.251** | 4350 -> 1928 |
| `v3` / `DeepSeek-V3.2` (Cap=1/3, c=1.5) | 0.000 | 1.413 | 2.612 | 3.469 | 2.695 | 2.695 | **3.595** | 4545 -> 2133 |

### Suite B: `MediQ-Holdout` Real-LLM Specialist (Scope-Compliance + Pure Capability-Gap, `N_cal=48, N_test=128`)
| Setup & Regime | `KL-PBD+ (Warm)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` | Split `MDP` (RawMedAcc% / EscRec%) |
|:---|---:|---:|---:|---:|---:|---:|:---:|
| Scope `Q3.5`->`DS` (Cap=2, c_def=2.0, c=1.5) | 1.694 | 1.530 | 1.244 | 1.718 | 1.676 | **2.130** | 75.8% / 83.3% |
| Scope `Q3.5`->`DS` (Cap=2, c_def=4.0, c=1.5) | -1.006 | 0.229 | -0.321 | **0.950** | 0.817 | 0.212 | 74.2% / 60.4% |
| Scope `Q3.5`->`DS` (Cap=1/3, c_def=2.0, c=1.5) | **1.035** | 0.222 | 0.191 | 0.882 | 0.434 | 0.810 | 76.6% / 58.3% |
| Pure Cap-Gap `Q8B`->`Q3.5` (Cap=2, c_def=2.0, c=1.5) | **2.247** | 0.637 | 0.895 | 0.266 | 0.827 | 0.445 | 57.8% / N/A |
| Pure Cap-Gap `Q8B`->`Q3.5` (Cap=1/3, c_def=2.0, c=1.5) | **0.892** | 0.476 | 0.419 | 0.455 | 0.148 | 0.375 | 57.0% / N/A |
| Pure Cap-Gap `Q8B`->`DS` (Cap=2, c_def=2.0, c=1.5) | **2.068** | 0.340 | 0.546 | 0.266 | 0.414 | 0.597 | 58.6% / N/A |
| Pure Cap-Gap `Q8B`->`DS` (Cap=1/3, c_def=2.0, c=1.5) | **1.388** | 0.217 | 0.344 | 0.330 | 0.148 | **1.388** | 63.3% / N/A |

### Historical Pre-MDP Zero-Touch Reference (`zero_touch_holdout.json`, `Tri-VoI-L2D` Legacy Series)
| Suite / Model | Miss-F1 / Scope-F1 | `KL-PBD+ (Warm)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | `Tri-VoI-L2D` | `2-Call` | `Smooth-Naor` |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|
| MediQ-Holdout / `Qwen3.5-35B-A3B` (Cap=2, c=1.5) | 0.797 / 0.583 | 3.632 | 3.529 | **3.843** | 3.453 | 3.690 | 3.497 | 3.698 |
| MediQ-Holdout / `Qwen3.5-35B-A3B` (Cap=2, c_def=4.0, c=1.5) | 0.797 / 0.583 | 2.397 | 2.188 | 2.351 | 2.114 | 2.325 | 2.480 | **2.518** |
| MediQ-Holdout / `Qwen3.5-35B-A3B` (Cap=1/3, c=1.5) | 0.797 / 0.583 | 1.129 | 0.460 | 1.169 | 0.995 | 0.924 | **1.346** | 0.924 |
| MediQ-Holdout / `DeepSeek-V3.2` (Cap=2, c=1.5) | 0.725 / 0.671 | 3.563 | 3.444 | 3.728 | 3.320 | 4.064 | 4.007 | **4.089** |
| MediQ-Holdout / `DeepSeek-V3.2` (Cap=2, c_def=4.0, c=1.5) | 0.725 / 0.671 | 2.201 | 2.102 | 2.476 | 2.071 | 2.728 | 2.785 | **2.847** |
| MediQ-Holdout / `DeepSeek-V3.2` (Cap=1/3, c=1.5) | 0.725 / 0.671 | 0.839 | 1.209 | 1.662 | 1.615 | **1.814** | 1.721 | 1.811 |
| v2-UnseenIDs / `Qwen3.5` (Cap=2, c=1.5) | 0.838 / 0.929 | 2.711 | 4.418 | 4.193 | **4.434** | 4.121 | 3.989 | 4.157 |
| v2-UnseenIDs / `Qwen3.5` (Cap=1/3, c=1.5) | 0.838 / 0.929 | 1.286 | 2.902 | 2.566 | **2.994** | 2.757 | 2.701 | 2.757 |

## Section 9: Controlled Attribution (`±EVOI`, Single-Factor `+MDP`), Deployable `post_missing` Signal, `v3` Zero-Overlap Slices & Full 96-Cell `c_ask` Map (`live=0`, `¥0.00`)

### 9A. Step-by-Step Controlled Ablation (12 Unique Suites: `L2D` -> `+2-Call` -> `+2C+NoInfo` -> `MDP (5C, Oracle Diag)` -> `MDP (Oracle-NoInfo Diag)` -> **`Tri-VoI-MDP` (Zero-Oracle)**)
| Suite | Regime | `L2D (5C)` | `+2-Call` | `+2C+NoInfo` | `MDP (5C, Oracle Diag)` | `MDP (Oracle-NoInfo Diag)` | `Tri-VoI-MDP` (Zero-Oracle) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| v1-Clean / Qwen3.5 | Cap=2, c=1.5 | 5.220 | **5.416** | 5.401 | 5.199 | 5.341 | 5.343 |
| v1-Clean / Qwen3.5 | Cap=1/3, c=1.5 | 3.804 | 3.690 | 3.690 | 4.026 | 4.048 | **4.048** |
| v1-Noisy / Qwen3.5 | Cap=2, c=1.5 | 3.560 | 3.563 | **3.785** | 3.912 | 3.880 | 3.755 |
| v1-Noisy / Qwen3.5 | Cap=1/3, c=1.5 | 1.452 | 1.485 | 1.457 | 1.843 | 1.883 | **1.946** |
| v2 / Qwen3.5 | Cap=2, c=1.5 | 4.657 | **4.750** | 4.728 | 4.703 | 4.690 | 4.699 |
| v2 / Qwen3.5 | Cap=1/3, c=1.5 | 3.854 | 3.795 | 3.795 | 4.016 | 4.041 | **4.041** |
| v2 / DeepSeek-V3.2 | Cap=2, c=1.5 | 5.031 | 5.031 | 5.035 | 5.135 | 5.135 | **5.138** |
| v2 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 4.384 | 4.311 | 4.311 | 4.518 | 4.389 | **4.456** |
| v2 / Hy4-preview | Cap=2, c=1.5 | 6.053 | 6.053 | 6.053 | 6.085 | 6.085 | **6.085** |
| v2 / Hy4-preview | Cap=1/3, c=1.5 | 5.338 | 5.174 | 5.174 | 5.741 | 5.518 | **5.518** |
| Public-Tri / Qwen3.5 | Cap=2, c=1.5 | 3.419 | 3.468 | 3.468 | 3.437 | 3.413 | **3.479** |
| Public-Tri / Qwen3.5 | Cap=1/3, c=1.5 | 1.410 | 1.446 | 1.417 | 1.855 | 1.951 | **1.774** |
| Public-Tri / DeepSeek-V3.2 | Cap=2, c=1.5 | 3.364 | 3.394 | 3.450 | 3.427 | 3.426 | **3.598** |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 0.644 | 0.573 | 1.029 | 1.505 | 1.514 | **1.381** |
| v3 / Qwen3.5 | Cap=2, c=1.5 | 4.479 | 4.486 | 4.486 | 4.560 | 4.588 | **4.588** |
| v3 / Qwen3.5 | Cap=1/3, c=1.5 | **3.500** | 3.055 | 3.055 | 3.653 | 3.384 | 3.384 |
| v3 / DeepSeek-V3.2 | Cap=2, c=1.5 | 4.486 | 4.559 | 4.559 | 4.712 | 4.744 | **4.744** |
| v3 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 2.985 | 3.130 | 3.130 | 3.441 | 3.595 | **3.595** |
| MediQ-Holdout / Q3.5->RealDS | Cap=2, c=1.5 | 1.709 | 2.104 | 2.036 | 1.266 | 1.776 | **2.130** |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3, c=1.5 | 0.575 | **0.840** | 0.578 | 0.357 | 0.813 | 0.810 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2, c=1.5 | 3.878 | 4.009 | 4.153 | 3.940 | 3.978 | **4.331** |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3, c=1.5 | 2.925 | 3.309 | 3.165 | 3.139 | 3.536 | **3.626** |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2, c=1.5 | **4.182** | 3.749 | 3.670 | 4.010 | 3.688 | 3.684 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3, c=1.5 | 2.359 | 2.357 | 2.382 | 2.983 | 2.989 | **2.911** |

### 9B. Cross-Call `Baseline+MDP` vs. `Tri-VoI-MDP` (5C `Base+MDP` vs 2C `Tri-VoI-MDP`; Single-Factor `2C-Self` in 9B-SF & 9E)
| Suite | Regime | `CC+N` | `CC+MDP` | `JG+N` | `JG+MDP` | `ACL+FD+N` | `ACL+FD+MDP` | `MDP (Oracle Diag)` | `Tri-VoI-MDP` (Zero-Oracle) | EVOI Net (Zero-Oracle vs Best 5C+MDP) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1-Clean / Qwen3.5 | Cap=2, c=1.5 | 4.867 | 4.878 | 5.191 | 5.147 | 4.867 | 4.878 | 5.341 | **5.343** | +0.196 |
| v1-Clean / Qwen3.5 | Cap=1/3, c=1.5 | 3.814 | **4.064** | 3.190 | 3.594 | 3.814 | **4.064** | 4.048 | 4.048 | -0.016 |
| v1-Noisy / Qwen3.5 | Cap=2, c=1.5 | 3.443 | 3.418 | 3.835 | **3.879** | 3.443 | 3.418 | 3.880 | 3.755 | -0.124 |
| v1-Noisy / Qwen3.5 | Cap=1/3, c=1.5 | 1.524 | 1.844 | 1.373 | 1.930 | 1.524 | 1.844 | 1.883 | **1.946** | +0.016 |
| v2 / Qwen3.5 | Cap=2, c=1.5 | **4.996** | 4.977 | 4.424 | 4.346 | 4.993 | 4.974 | 4.690 | 4.699 | -0.278 |
| v2 / Qwen3.5 | Cap=1/3, c=1.5 | 3.790 | **4.056** | 3.201 | 3.469 | 3.788 | 4.043 | 4.041 | 4.041 | -0.015 |
| v2 / DeepSeek-V3.2 | Cap=2, c=1.5 | 4.754 | 4.754 | 4.780 | 4.744 | 4.754 | 4.754 | 5.135 | **5.138** | +0.384 |
| v2 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 4.531 | **4.562** | 4.021 | 4.196 | 4.531 | **4.562** | 4.389 | 4.456 | -0.106 |
| v2 / Hy4-preview | Cap=2, c=1.5 | **6.271** | **6.271** | 5.361 | 5.433 | 5.986 | 6.007 | 6.085 | 6.085 | -0.186 |
| v2 / Hy4-preview | Cap=1/3, c=1.5 | 5.479 | **5.733** | 4.732 | 5.029 | 5.000 | 5.448 | 5.518 | 5.518 | -0.215 |
| Public-Tri / Qwen3.5 | Cap=2, c=1.5 | 3.085 | 3.130 | **3.537** | 3.517 | 3.205 | 3.219 | 3.413 | 3.479 | -0.038 |
| Public-Tri / Qwen3.5 | Cap=1/3, c=1.5 | 1.583 | 1.848 | 1.605 | **1.930** | 1.456 | 1.833 | 1.951 | 1.774 | -0.156 |
| Public-Tri / DeepSeek-V3.2 | Cap=2, c=1.5 | 2.933 | 2.881 | 3.421 | 3.430 | 2.934 | 2.943 | 3.426 | **3.598** | +0.168 |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 0.871 | **1.510** | 0.602 | 1.440 | 0.795 | 1.372 | 1.514 | 1.381 | -0.129 |
| v3 / Qwen3.5 | Cap=2, c=1.5 | 4.524 | **4.592** | 4.446 | 4.510 | 4.524 | **4.592** | 4.588 | 4.588 | -0.004 |
| v3 / Qwen3.5 | Cap=1/3, c=1.5 | 3.500 | 3.643 | 3.627 | **3.896** | 3.500 | 3.643 | 3.384 | 3.384 | -0.512 |
| v3 / DeepSeek-V3.2 | Cap=2, c=1.5 | 4.701 | **4.781** | 4.390 | 4.169 | 4.531 | 4.580 | 4.744 | 4.744 | -0.037 |
| v3 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 2.985 | 3.420 | 3.294 | **3.942** | 2.778 | 3.299 | 3.595 | 3.595 | -0.347 |
| MediQ-Holdout / Q3.5->RealDS | Cap=2, c=1.5 | 0.900 | 0.781 | 0.774 | 0.774 | 1.408 | 1.245 | 1.776 | **2.130** | +0.885 |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3, c=1.5 | 0.712 | **0.907** | 0.057 | 0.009 | 0.310 | 0.206 | 0.813 | 0.810 | -0.097 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2, c=1.5 | 4.007 | 4.007 | 4.330 | 4.216 | 4.014 | 4.014 | 3.978 | **4.331** | +0.115 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3, c=1.5 | 2.925 | 3.131 | 2.759 | 3.167 | 2.611 | 3.109 | 3.536 | **3.626** | +0.459 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2, c=1.5 | 3.809 | 3.684 | **4.052** | 3.963 | 3.894 | 3.933 | 3.688 | 3.684 | -0.279 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3, c=1.5 | 2.363 | 2.848 | 2.251 | 2.806 | 2.491 | **3.019** | 2.989 | 2.911 | -0.108 |

### 9B-SF. Strictly Single-Factor `+MDP` vs `+Naor` Under Matched `2C-Self` Observations (All 12 Unique Suites)
| Suite | Regime | `Tri-VoI (2C-S)` | `CC (2C-S)` | `JG (2C-S)` | `ACL+FD (2C-S)` | End-to-End (`L2D 5C->Self`) |
|:---|:---|---:|---:|---:|---:|---:|
| v1-Clean / Qwen3.5 | Cap=2, c=1.5 | -0.073 | +0.044 | -0.071 | +0.044 | +0.123 |
| v1-Clean / Qwen3.5 | Cap=1/3, c=1.5 | +0.358 | +0.330 | +0.340 | +0.330 | +0.244 |
| v1-Noisy / Qwen3.5 | Cap=2, c=1.5 | +0.141 | -0.125 | +0.016 | -0.125 | +0.195 |
| v1-Noisy / Qwen3.5 | Cap=1/3, c=1.5 | +0.447 | +0.443 | +0.541 | +0.443 | +0.494 |
| v2 / Qwen3.5 | Cap=2, c=1.5 | -0.051 | +0.185 | +0.014 | +0.186 | +0.042 |
| v2 / Qwen3.5 | Cap=1/3, c=1.5 | +0.246 | +0.151 | +0.288 | +0.136 | +0.187 |
| v2 / DeepSeek-V3.2 | Cap=2, c=1.5 | +0.010 | +0.000 | -0.027 | +0.000 | +0.107 |
| v2 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | +0.145 | +0.054 | +0.189 | +0.054 | +0.072 |
| v2 / Hy4-preview | Cap=2, c=1.5 | +0.032 | +0.000 | +0.026 | +0.000 | +0.032 |
| v2 / Hy4-preview | Cap=1/3, c=1.5 | +0.344 | +0.159 | +0.280 | +0.558 | +0.180 |
| Public-Tri / Qwen3.5 | Cap=2, c=1.5 | -0.001 | -0.020 | -0.066 | +0.016 | +0.060 |
| Public-Tri / Qwen3.5 | Cap=1/3, c=1.5 | +0.613 | +0.422 | +0.522 | +0.674 | +0.364 |
| Public-Tri / DeepSeek-V3.2 | Cap=2, c=1.5 | +0.036 | +0.146 | +0.085 | +0.162 | +0.234 |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3, c=1.5 | +0.539 | +0.754 | +0.713 | +0.591 | +0.737 |
| v3 / Qwen3.5 | Cap=2, c=1.5 | +0.102 | +0.095 | +0.023 | +0.095 | +0.109 |
| v3 / Qwen3.5 | Cap=1/3, c=1.5 | +0.329 | +0.329 | +0.310 | +0.329 | -0.116 |
| v3 / DeepSeek-V3.2 | Cap=2, c=1.5 | +0.185 | +0.087 | -0.052 | +0.100 | +0.258 |
| v3 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | +0.465 | +0.454 | +0.641 | +0.702 | +0.610 |
| MediQ-Holdout / Q3.5->RealDS | Cap=2, c=1.5 | -0.169 | +0.000 | -0.578 | -0.007 | +0.421 |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3, c=1.5 | +0.030 | +0.058 | -0.423 | -0.122 | +0.235 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2, c=1.5 | +0.188 | -0.096 | +0.108 | +0.016 | +0.453 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3, c=1.5 | +0.279 | +0.278 | +0.359 | +0.022 | +0.701 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2, c=1.5 | -0.096 | -0.070 | -0.097 | -0.058 | -0.498 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3, c=1.5 | +0.554 | +0.424 | +0.273 | +0.473 | +0.552 |

### 9C. Deployable LLM `post_missing` vs. Simulator `not oracle_revealed` (`obs_missing=True` Test Items)
- **Zero-Oracle Audit**: Across `5131` cached `post_ask_combined*` calls, `5` lacked `missing_user_info` (truncated JSON). Primary `Tri-VoI-MDP` (`Deploy-Self`) falls back strictly to `obs_missing` and never reads `oracle_revealed`.

| Suite | `obs_missing` N | True NoInfo | Pred `post_missing` | Unparsed (`obs_missing` Fallback) | Agreement% | Precision | Recall | F1 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1-Clean / Qwen3.5 | 143 | 6 | 0 | 0 | 95.80% | 0.000 | 0.000 | 0.000 |
| v1-Noisy / Qwen3.5 | 166 | 32 | 24 | 0 | 95.18% | 1.000 | 0.750 | 0.857 |
| v2 / Qwen3.5 | 71 | 1 | 0 | 0 | 98.59% | 0.000 | 0.000 | 0.000 |
| v2 / DeepSeek-V3.2 | 94 | 8 | 0 | 0 | 91.49% | 0.000 | 0.000 | 0.000 |
| v2 / Hy4-preview | 90 | 0 | 0 | 0 | 100.00% | 0.000 | 0.000 | 0.000 |
| Public-Tri / Qwen3.5 | 116 | 10 | 18 | 3 | 82.76% | 0.222 | 0.400 | 0.286 |
| Public-Tri / DeepSeek-V3.2 | 123 | 26 | 11 | 0 | 81.30% | 0.636 | 0.269 | 0.378 |
| v3 / Qwen3.5 | 63 | 1 | 0 | 0 | 98.41% | 0.000 | 0.000 | 0.000 |
| v3 / DeepSeek-V3.2 | 72 | 0 | 0 | 0 | 100.00% | 0.000 | 0.000 | 0.000 |
| MediQ-Holdout / Q3.5->RealDS | 64 | 16 | 14 | 0 | 65.62% | 0.286 | 0.250 | 0.267 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | 54 | 8 | 9 | 0 | 87.04% | 0.556 | 0.625 | 0.588 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | 71 | 16 | 4 | 0 | 80.28% | 0.750 | 0.188 | 0.300 |

### 9D. `Benchmark v3` Strict Zero-Overlap Slices (`Zero-Cal-Prose-Overlap (72)` & `Unique-Prose (40)`)
| Model | Slice | Regime | `ACL+FD+MDP (2C-S)` | `JG+MDP (2C-S)` | `CC+MDP (2C-S)` | `CC+MDP (5C)` | `JG+MDP (5C)` | `Tri-VoI-MDP` (Zero-Oracle) | p (Zero-Oracle vs Best 2C-S) |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-35B-A3B | Full (144) | Cap=2, c=1.5 | **4.628** | 4.464 | **4.628** | 4.592 | 4.510 | 4.588 | 0.9077 |
| Qwen3.5-35B-A3B | Full (144) | Cap=1/3, c=1.5 | 3.384 | 3.518 | 3.384 | 3.643 | **3.896** | 3.384 | 0.2309 |
| Qwen3.5-35B-A3B | Zero-Cal-Prose-Overlap (72) | Cap=2, c=1.5 | **5.530** | 5.389 | **5.530** | **5.530** | 5.389 | 5.410 | 0.6984 |
| Qwen3.5-35B-A3B | Zero-Cal-Prose-Overlap (72) | Cap=1/3, c=1.5 | 4.404 | 4.042 | 4.404 | **4.435** | 4.351 | 4.404 | 1.0000 |
| Qwen3.5-35B-A3B | Zero-Overlap-Unique-Prose (40) | Cap=2, c=1.5 | 4.949 | **5.111** | 4.949 | 4.864 | 5.025 | 4.911 | 0.5645 |
| Qwen3.5-35B-A3B | Zero-Overlap-Unique-Prose (40) | Cap=1/3, c=1.5 | 3.434 | 2.971 | 3.434 | **4.248** | 3.817 | 3.434 | 1.0000 |
| DeepSeek-V3.2 | Full (144) | Cap=2, c=1.5 | 4.610 | 4.361 | 4.741 | **4.781** | 4.169 | 4.744 | 0.9897 |
| DeepSeek-V3.2 | Full (144) | Cap=1/3, c=1.5 | 3.632 | **3.966** | 3.584 | 3.420 | 3.942 | 3.595 | 0.1063 |
| DeepSeek-V3.2 | Zero-Cal-Prose-Overlap (72) | Cap=2, c=1.5 | 5.019 | 5.041 | 5.466 | **5.473** | 5.046 | 5.140 | 0.4605 |
| DeepSeek-V3.2 | Zero-Cal-Prose-Overlap (72) | Cap=1/3, c=1.5 | 3.705 | 3.576 | **3.882** | 3.622 | 3.260 | **3.882** | 1.0000 |
| DeepSeek-V3.2 | Zero-Overlap-Unique-Prose (40) | Cap=2, c=1.5 | 4.573 | 4.771 | **4.941** | 4.775 | 4.771 | 4.903 | 0.8960 |
| DeepSeek-V3.2 | Zero-Overlap-Unique-Prose (40) | Cap=1/3, c=1.5 | 2.780 | 3.282 | 3.522 | **3.780** | 3.640 | 3.560 | 0.6001 |

### 9E. Strictly Matched 2-Call Zero-Oracle Attribution (All 12 Unique Suites, 24 Cells)
| Suite | Regime | `CC+MDP (2C-S)` | `CC+OwnDP` | `JG+MDP (2C-S)` | `JG+OwnDP` | `ACL+FD+MDP (2C-S)` | `Tri-VoI-MDP` (Zero-Oracle) | Net vs Shared (`p`) | Net vs OwnDP (`p`) | Tok (`CC/JG/MDP`) |
|:---|:---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| v1-Clean / Qwen3.5 | Cap=2, c=1.5 | 4.933 | 4.921 | 5.165 | 5.165 | 4.933 | **5.343** | +0.178 (`0.3152`) | +0.178 (`0.3152`) | 2250/2029/2111 |
| v1-Clean / Qwen3.5 | Cap=1/3, c=1.5 | **4.121** | 4.097 | 3.558 | 3.502 | **4.121** | 4.048 | -0.073 (`0.4668`) | -0.073 (`0.4668`) | 2250/2216/2245 |
| v1-Noisy / Qwen3.5 | Cap=2, c=1.5 | 3.556 | 3.589 | 3.781 | **3.787** | 3.556 | 3.755 | -0.026 (`0.9127`) | -0.032 (`0.9004`) | 2833/2548/2714 |
| v1-Noisy / Qwen3.5 | Cap=1/3, c=1.5 | 1.942 | 1.942 | 1.964 | **1.973** | 1.942 | 1.946 | -0.018 (`0.8907`) | -0.027 (`0.8304`) | 2833/2827/2830 |
| v2 / Qwen3.5 | Cap=2, c=1.5 | 4.993 | 4.928 | 4.311 | 4.311 | **5.010** | 4.699 | -0.311 (`0.2036`) | -0.311 (`0.2036`) | 2249/2021/2097 |
| v2 / Qwen3.5 | Cap=1/3, c=1.5 | 4.003 | 4.003 | 3.478 | 3.539 | 3.992 | **4.041** | +0.038 (`0.8251`) | +0.038 (`0.8251`) | 2249/2201/2244 |
| v2 / DeepSeek-V3.2 | Cap=2, c=1.5 | 4.754 | 4.754 | 4.954 | 4.976 | 4.754 | **5.138** | +0.184 (`0.4702`) | +0.162 (`0.5052`) | 2137/1969/2014 |
| v2 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 4.447 | 4.447 | 4.143 | 4.124 | 4.447 | **4.456** | +0.009 (`0.6161`) | +0.009 (`0.6161`) | 2137/2094/2132 |
| v2 / Hy4-preview | Cap=2, c=1.5 | **6.271** | **6.271** | 5.433 | 5.433 | 5.986 | 6.085 | -0.186 (`0.4695`) | -0.186 (`0.4695`) | 2181/2000/2076 |
| v2 / Hy4-preview | Cap=1/3, c=1.5 | 5.510 | 5.510 | 4.963 | 4.926 | 5.401 | **5.518** | +0.008 (`0.6161`) | +0.008 (`0.6161`) | 2181/2122/2176 |
| Public-Tri / Qwen3.5 | Cap=2, c=1.5 | 3.201 | 3.150 | 3.465 | 3.465 | 3.299 | **3.479** | +0.014 (`0.9044`) | +0.014 (`0.9044`) | 1959/1563/1583 |
| Public-Tri / Qwen3.5 | Cap=1/3, c=1.5 | 1.713 | 1.824 | **2.037** | 2.014 | 1.649 | 1.774 | -0.263 (`0.4219`) | -0.240 (`0.4722`) | 1959/1880/1927 |
| Public-Tri / DeepSeek-V3.2 | Cap=2, c=1.5 | 3.381 | 3.379 | 3.515 | 3.532 | 3.384 | **3.598** | +0.083 (`0.6188`) | +0.066 (`0.7144`) | 1749/1391/1439 |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 1.502 | 1.347 | 2.086 | **2.149** | 1.363 | 1.381 | -0.705 (`0.0563`) | -0.768 (`0.0270`) | 1749/1671/1734 |
| v3 / Qwen3.5 | Cap=2, c=1.5 | **4.628** | **4.628** | 4.464 | 4.464 | **4.628** | 4.588 | -0.040 (`0.9077`) | -0.040 (`0.9077`) | 2187/2000/2091 |
| v3 / Qwen3.5 | Cap=1/3, c=1.5 | 3.384 | 3.384 | **3.518** | 3.473 | 3.384 | 3.384 | -0.134 (`0.2309`) | -0.089 (`0.4875`) | 2187/2186/2187 |
| v3 / DeepSeek-V3.2 | Cap=2, c=1.5 | 4.741 | 4.741 | 4.361 | 4.361 | 4.610 | **4.744** | +0.003 (`0.9897`) | +0.003 (`0.9897`) | 2139/1922/2036 |
| v3 / DeepSeek-V3.2 | Cap=1/3, c=1.5 | 3.584 | 3.489 | **3.966** | 3.662 | 3.632 | 3.595 | -0.371 (`0.1063`) | -0.067 (`0.7641`) | 2139/2119/2133 |
| MediQ-Holdout / Q3.5->RealDS | Cap=2, c=1.5 | 1.985 | 1.985 | 1.091 | 1.233 | 1.707 | **2.130** | +0.145 (`0.4379`) | +0.145 (`0.4379`) | 1969/1827/1878 |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3, c=1.5 | 0.802 | **0.965** | 0.377 | 0.527 | 0.400 | 0.810 | +0.008 (`0.6411`) | -0.155 (`0.3735`) | 1969/1916/1955 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2, c=1.5 | 3.862 | 3.862 | 4.211 | 4.211 | 3.975 | **4.331** | +0.120 (`0.4885`) | +0.120 (`0.4885`) | 1906/1772/1804 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3, c=1.5 | 3.625 | 3.625 | 3.562 | 3.413 | 3.441 | **3.626** | +0.001 (`0.8984`) | +0.001 (`0.8984`) | 1906/1879/1896 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2, c=1.5 | 3.284 | 3.318 | 3.586 | 3.588 | 3.520 | **3.684** | +0.098 (`0.4985`) | +0.096 (`0.4862`) | 1761/1540/1555 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3, c=1.5 | 2.894 | 2.977 | 2.684 | 2.947 | **3.029** | 2.911 | -0.118 (`0.4545`) | -0.118 (`0.4545`) | 1761/1745/1752 |

### 9F. Full 96-Cell Clarification-Cost `c_ask` Regime Map Under Matched 2-Call Zero-Oracle Pricing (All 12 Unique Suites)
| Suite | Cap | `c_ask` | `CC+MDP (2C-S)` | `JG+MDP (2C-S)` | `ACL+FD+MDP (2C-S)` | `Tri-VoI-MDP` (Zero-Oracle) | Net vs Shared | Net vs OwnDP |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| v1-Clean / Qwen3.5 | Cap=2 | 0.5 | 5.330 | 5.286 | 5.330 | **5.401** | +0.071 | +0.071 |
| v1-Clean / Qwen3.5 | Cap=2 | 1.5 | 4.933 | 5.165 | 4.933 | **5.343** | +0.178 | +0.178 |
| v1-Clean / Qwen3.5 | Cap=2 | 3.0 | 4.337 | **5.109** | 4.871 | 5.107 | -0.002 | -0.002 |
| v1-Clean / Qwen3.5 | Cap=2 | 4.5 | 3.741 | **4.908** | 4.588 | 4.893 | -0.015 | -0.037 |
| v1-Clean / Qwen3.5 | Cap=1/3 | 0.5 | **4.494** | 3.895 | **4.494** | **4.494** | +0.000 | +0.000 |
| v1-Clean / Qwen3.5 | Cap=1/3 | 1.5 | **4.121** | 3.558 | **4.121** | 4.048 | -0.073 | -0.073 |
| v1-Clean / Qwen3.5 | Cap=1/3 | 3.0 | 3.549 | 3.099 | **3.856** | 3.449 | -0.407 | -0.407 |
| v1-Clean / Qwen3.5 | Cap=1/3 | 4.5 | 2.971 | 3.534 | **3.597** | 3.257 | -0.340 | -0.340 |
| v1-Noisy / Qwen3.5 | Cap=2 | 0.5 | **4.050** | 3.943 | **4.050** | **4.050** | +0.000 | +0.000 |
| v1-Noisy / Qwen3.5 | Cap=2 | 1.5 | 3.556 | **3.781** | 3.556 | 3.755 | -0.026 | -0.032 |
| v1-Noisy / Qwen3.5 | Cap=2 | 3.0 | 2.935 | 3.347 | 2.935 | **3.409** | +0.062 | +0.041 |
| v1-Noisy / Qwen3.5 | Cap=2 | 4.5 | 2.243 | **3.541** | 3.439 | 3.444 | -0.097 | -0.101 |
| v1-Noisy / Qwen3.5 | Cap=1/3 | 0.5 | 2.403 | **2.431** | 2.403 | 2.403 | -0.028 | +0.000 |
| v1-Noisy / Qwen3.5 | Cap=1/3 | 1.5 | 1.942 | **1.964** | 1.942 | 1.946 | -0.018 | -0.027 |
| v1-Noisy / Qwen3.5 | Cap=1/3 | 3.0 | 1.250 | 1.244 | 1.250 | **1.258** | +0.008 | -0.009 |
| v1-Noisy / Qwen3.5 | Cap=1/3 | 4.5 | 0.539 | 1.326 | 1.326 | **1.383** | +0.057 | +0.057 |
| v2 / Qwen3.5 | Cap=2 | 0.5 | 5.357 | 4.587 | **5.362** | 5.270 | -0.092 | -0.092 |
| v2 / Qwen3.5 | Cap=2 | 1.5 | 4.993 | 4.311 | **5.010** | 4.699 | -0.311 | -0.311 |
| v2 / Qwen3.5 | Cap=2 | 3.0 | 4.402 | 3.941 | **4.411** | 4.086 | -0.325 | -0.325 |
| v2 / Qwen3.5 | Cap=2 | 4.5 | 3.810 | 3.957 | **3.968** | 3.900 | -0.068 | -0.068 |
| v2 / Qwen3.5 | Cap=1/3 | 0.5 | **4.398** | 3.865 | 4.375 | **4.398** | +0.000 | +0.000 |
| v2 / Qwen3.5 | Cap=1/3 | 1.5 | 4.003 | 3.478 | 3.992 | **4.041** | +0.038 | +0.038 |
| v2 / Qwen3.5 | Cap=1/3 | 3.0 | 3.397 | 2.942 | **3.559** | 3.443 | -0.116 | -0.116 |
| v2 / Qwen3.5 | Cap=1/3 | 4.5 | 2.816 | **3.569** | 3.178 | 2.896 | -0.673 | -0.695 |
| v2 / DeepSeek-V3.2 | Cap=2 | 0.5 | 5.276 | 5.376 | 5.276 | **5.420** | +0.044 | +0.044 |
| v2 / DeepSeek-V3.2 | Cap=2 | 1.5 | 4.754 | 4.954 | 4.754 | **5.138** | +0.184 | +0.162 |
| v2 / DeepSeek-V3.2 | Cap=2 | 3.0 | 3.970 | **4.308** | 4.109 | **4.308** | +0.000 | +0.000 |
| v2 / DeepSeek-V3.2 | Cap=2 | 4.5 | 3.187 | **4.285** | 3.567 | 4.235 | -0.050 | -0.050 |
| v2 / DeepSeek-V3.2 | Cap=1/3 | 0.5 | **4.970** | 4.752 | **4.970** | **4.970** | +0.000 | +0.000 |
| v2 / DeepSeek-V3.2 | Cap=1/3 | 1.5 | 4.447 | 4.143 | 4.447 | **4.456** | +0.009 | +0.009 |
| v2 / DeepSeek-V3.2 | Cap=1/3 | 3.0 | **3.680** | 3.474 | 3.561 | 3.551 | -0.129 | -0.113 |
| v2 / DeepSeek-V3.2 | Cap=1/3 | 4.5 | 2.961 | **3.736** | 2.983 | 3.472 | -0.264 | -0.254 |
| v2 / Hy4-preview | Cap=2 | 0.5 | **6.771** | 5.692 | 6.352 | **6.771** | +0.000 | +0.000 |
| v2 / Hy4-preview | Cap=2 | 1.5 | **6.271** | 5.433 | 5.986 | 6.085 | -0.186 | -0.186 |
| v2 / Hy4-preview | Cap=2 | 3.0 | **5.521** | 4.839 | 4.524 | 5.122 | -0.399 | -0.399 |
| v2 / Hy4-preview | Cap=2 | 4.5 | **4.771** | 4.507 | 4.168 | 4.455 | -0.316 | -0.316 |
| v2 / Hy4-preview | Cap=1/3 | 0.5 | **6.010** | 5.568 | 5.768 | **6.010** | +0.000 | +0.000 |
| v2 / Hy4-preview | Cap=1/3 | 1.5 | 5.510 | 4.963 | 5.401 | **5.518** | +0.008 | +0.008 |
| v2 / Hy4-preview | Cap=1/3 | 3.0 | 4.763 | 4.640 | 3.759 | **4.930** | +0.167 | +0.170 |
| v2 / Hy4-preview | Cap=1/3 | 4.5 | 3.996 | 4.312 | 3.450 | **4.353** | +0.041 | +0.041 |
| Public-Tri / Qwen3.5 | Cap=2 | 0.5 | 3.621 | **3.789** | 3.636 | 3.711 | -0.078 | -0.078 |
| Public-Tri / Qwen3.5 | Cap=2 | 1.5 | 3.201 | 3.465 | 3.299 | **3.479** | +0.014 | +0.014 |
| Public-Tri / Qwen3.5 | Cap=2 | 3.0 | 2.495 | **3.379** | 2.722 | 3.313 | -0.066 | -0.068 |
| Public-Tri / Qwen3.5 | Cap=2 | 4.5 | 1.789 | **3.338** | 2.323 | 3.264 | -0.074 | -0.074 |
| Public-Tri / Qwen3.5 | Cap=1/3 | 0.5 | 2.229 | **2.339** | 2.110 | 2.169 | -0.170 | -0.198 |
| Public-Tri / Qwen3.5 | Cap=1/3 | 1.5 | 1.713 | **2.037** | 1.649 | 1.774 | -0.263 | -0.240 |
| Public-Tri / Qwen3.5 | Cap=1/3 | 3.0 | 0.869 | **1.328** | 0.801 | 0.851 | -0.477 | -0.552 |
| Public-Tri / Qwen3.5 | Cap=1/3 | 4.5 | 0.284 | **0.985** | 0.411 | 0.712 | -0.273 | -0.273 |
| Public-Tri / DeepSeek-V3.2 | Cap=2 | 0.5 | 3.865 | 3.670 | 3.811 | **3.954** | +0.089 | +0.092 |
| Public-Tri / DeepSeek-V3.2 | Cap=2 | 1.5 | 3.381 | 3.515 | 3.384 | **3.598** | +0.083 | +0.066 |
| Public-Tri / DeepSeek-V3.2 | Cap=2 | 3.0 | 2.656 | 3.301 | 2.810 | **3.422** | +0.121 | +0.121 |
| Public-Tri / DeepSeek-V3.2 | Cap=2 | 4.5 | 1.931 | 3.383 | 2.619 | **3.449** | +0.066 | +0.066 |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3 | 0.5 | 1.855 | **2.577** | 1.708 | 1.859 | -0.718 | -0.660 |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3 | 1.5 | 1.502 | **2.086** | 1.363 | 1.381 | -0.705 | -0.768 |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3 | 3.0 | 0.748 | **1.267** | 0.610 | 0.656 | -0.611 | -0.774 |
| Public-Tri / DeepSeek-V3.2 | Cap=1/3 | 4.5 | -0.030 | **0.577** | 0.186 | 0.044 | -0.533 | -0.535 |
| v3 / Qwen3.5 | Cap=2 | 0.5 | **5.066** | 4.835 | **5.066** | **5.066** | +0.000 | +0.000 |
| v3 / Qwen3.5 | Cap=2 | 1.5 | **4.628** | 4.464 | **4.628** | 4.588 | -0.040 | -0.040 |
| v3 / Qwen3.5 | Cap=2 | 3.0 | 3.972 | 4.065 | 3.841 | **4.133** | +0.068 | +0.068 |
| v3 / Qwen3.5 | Cap=2 | 4.5 | 3.316 | **3.795** | 3.345 | **3.795** | +0.000 | +0.000 |
| v3 / Qwen3.5 | Cap=1/3 | 0.5 | 3.822 | **3.960** | 3.822 | 3.822 | -0.138 | +0.000 |
| v3 / Qwen3.5 | Cap=1/3 | 1.5 | 3.384 | **3.518** | 3.384 | 3.384 | -0.134 | -0.089 |
| v3 / Qwen3.5 | Cap=1/3 | 3.0 | 2.664 | **2.774** | 2.602 | 2.762 | -0.012 | -0.028 |
| v3 / Qwen3.5 | Cap=1/3 | 4.5 | 2.141 | **2.174** | 1.927 | **2.174** | +0.000 | +0.000 |
| v3 / DeepSeek-V3.2 | Cap=2 | 0.5 | **5.241** | 4.665 | 5.083 | **5.241** | +0.000 | +0.000 |
| v3 / DeepSeek-V3.2 | Cap=2 | 1.5 | 4.741 | 4.361 | 4.610 | **4.744** | +0.003 | +0.003 |
| v3 / DeepSeek-V3.2 | Cap=2 | 3.0 | 3.991 | 3.949 | 3.902 | **4.040** | +0.049 | +0.049 |
| v3 / DeepSeek-V3.2 | Cap=2 | 4.5 | 3.213 | **3.695** | 3.310 | **3.695** | +0.000 | +0.000 |
| v3 / DeepSeek-V3.2 | Cap=1/3 | 0.5 | 3.989 | **4.267** | 4.010 | 3.989 | -0.278 | -0.231 |
| v3 / DeepSeek-V3.2 | Cap=1/3 | 1.5 | 3.584 | **3.966** | 3.632 | 3.595 | -0.371 | -0.067 |
| v3 / DeepSeek-V3.2 | Cap=1/3 | 3.0 | 2.768 | **3.313** | 2.858 | 2.825 | -0.488 | -0.546 |
| v3 / DeepSeek-V3.2 | Cap=1/3 | 4.5 | 2.199 | 2.213 | **2.401** | 2.213 | -0.188 | -0.188 |
| MediQ-Holdout / Q3.5->RealDS | Cap=2 | 0.5 | 2.461 | 0.780 | 2.280 | **2.465** | +0.004 | +0.004 |
| MediQ-Holdout / Q3.5->RealDS | Cap=2 | 1.5 | 1.985 | 1.091 | 1.707 | **2.130** | +0.145 | +0.145 |
| MediQ-Holdout / Q3.5->RealDS | Cap=2 | 3.0 | 1.270 | **1.384** | 0.662 | 1.097 | -0.287 | -0.173 |
| MediQ-Holdout / Q3.5->RealDS | Cap=2 | 4.5 | 0.555 | **1.345** | 0.524 | **1.345** | +0.000 | +0.000 |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3 | 0.5 | **1.442** | 0.678 | 0.852 | **1.442** | +0.000 | +0.000 |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3 | 1.5 | 0.802 | 0.377 | 0.400 | **0.810** | +0.008 | -0.155 |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3 | 3.0 | 0.244 | 0.244 | -0.051 | **0.478** | +0.234 | +0.228 |
| MediQ-Holdout / Q3.5->RealDS | Cap=1/3 | 4.5 | -0.524 | **0.369** | -0.286 | **0.369** | +0.000 | +0.000 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2 | 0.5 | 4.151 | **4.552** | 4.247 | 4.116 | -0.436 | -0.436 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2 | 1.5 | 3.862 | 4.211 | 3.975 | **4.331** | +0.120 | +0.120 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2 | 3.0 | 3.429 | 4.026 | 3.671 | **4.091** | +0.065 | +0.065 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=2 | 4.5 | 2.996 | 3.826 | **3.966** | 3.801 | -0.165 | -0.165 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3 | 0.5 | 3.914 | **4.127** | 3.781 | 3.916 | -0.211 | -0.031 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3 | 1.5 | 3.625 | 3.562 | 3.441 | **3.626** | +0.001 | +0.001 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3 | 3.0 | 3.191 | 3.342 | **3.439** | 3.298 | -0.141 | -0.141 |
| MediQ-Test-Disjoint Setup A (Q3.5->RealDS) | Cap=1/3 | 4.5 | 2.701 | 2.886 | **3.206** | 2.866 | -0.340 | -0.340 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2 | 0.5 | 3.695 | **3.825** | 3.787 | 3.801 | -0.024 | -0.006 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2 | 1.5 | 3.284 | 3.586 | 3.520 | **3.684** | +0.098 | +0.096 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2 | 3.0 | 2.717 | **3.705** | 3.160 | 3.642 | -0.063 | -0.063 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=2 | 4.5 | 2.150 | **3.644** | 3.066 | 3.639 | -0.005 | +0.018 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3 | 0.5 | 3.355 | 3.335 | **3.480** | 3.358 | -0.122 | -0.122 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3 | 1.5 | 2.894 | 2.684 | **3.029** | 2.911 | -0.118 | -0.118 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3 | 3.0 | 2.364 | 2.387 | **2.711** | 2.609 | -0.102 | -0.102 |
| MediQ-Test-Disjoint Setup B (DeepSeek-V3.2) | Cap=1/3 | 4.5 | 1.803 | 1.990 | **2.611** | 2.176 | -0.435 | -0.435 |

### 9G. Supplementary Calibration/Real-Spec Variant Rows (Excluded from Canonical 12-Suite Summaries)
| Variant | Regime | `CC+Naor (2C-S)` | `CC+MDP (2C-S)` | `JG+Naor (2C-S)` | `JG+MDP (2C-S)` | `ACL+MDP (2C-S)` | `Tri-VoI-L2D (2C-S)` | `Tri-VoI-MDP (Deploy-Self)` |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Public-Tri / Qwen3.5 (strat=True) | Cap=2, c=1.5 | 3.202 | 3.203 | 3.670 | 3.644 | 3.189 | 3.528 | 3.544 |
| Public-Tri / Qwen3.5 (strat=True) | Cap=1/3, c=1.5 | 1.323 | 1.718 | 1.666 | 1.801 | 1.657 | 1.181 | 1.595 |
| Public-Tri / Q3.5->RealDS (strat=False) | Cap=2, c=1.5 | 2.479 | 2.513 | 3.297 | 3.086 | 2.686 | 3.256 | 3.042 |
| Public-Tri / Q3.5->RealDS (strat=False) | Cap=1/3, c=1.5 | 1.381 | 1.531 | 1.416 | 1.726 | 1.434 | 1.181 | 1.591 |

## Section 10: Pre-Registered Organ-System-Disjoint `MediQ-Test-Disjoint` Scope-of-Practice Triage (`prereg-mediq-test-disjoint`, `N_cal=60, N_test=180`, Spend `¥0.00`)
> **Protocol, Scope & Token-Ledger Disclosure**: Setup A pairs `Qwen3.5-35B-A3B` with a deterministic real `DeepSeek-V3.2` specialist (`deterministic_specialist=true`, `n_seeds=1`) on our **scope-of-practice / regulatory governance triage benchmark adapted from MediQ** (no patient interventions; simulated queues/costs) and reports **all three explicit specialist handoff protocols** side-by-side (`Protocol I: independent_clarify`, `Protocol II: shared_handoff`, `Protocol III: rework_charged`) plus **30 random arrival-order permutations** and equal-budget **`KL-PBD+ (Warm, 2C)`**. Multiplicity is controlled via pre-defined **Family A** (`size=3`/regime) and **Family B** (`size=4`/regime, single-factor `2C-Self +MDP vs +Naor`) Holm-Bonferroni corrections (plus global `size=28` sensitivity). Token column reports **cached-replay marginal tokens/item** (`Gen Eager / Gen Lazy / Real Specialist / Total System = Eager + Spec`); offline collection across the full `240`-item `Qwen3.5` + `DeepSeek-V3.2` probe corpus totaled `2,066,385` cached tokens.

### 10A-I. Setup A — Protocol I (`independent_clarify`, Deterministic Specialist + 30 Permutations)
| Method | Cap=2, c=1.5 | Cap=2, c=3.0 | Cap=1/3, c=1.5 | Cap=1/3, c=3.0 | System Tokens Cap=2 (`GenE / GenL / Spec / Tot`) |
|:---|---:|---:|---:|---:|:---:|
| `Direct-ACT` | 0.667 (77.8%/0.0%) | 0.667 | 0.667 (77.8%/0.0%) | 0.667 | 806 / 806 / 0 / 806 |
| `KL-PBD+ (Warm)` | 4.260 (81.1%/92.5%) | **4.260** | 3.196 (80.0%/59.7%) | 3.196 | 4118 / 4118 / 496 / 4614 |
| `KL-PBD+ (Warm, 2C)` | 4.121 (80.0%/91.0%) | 4.121 | **3.708** (81.1%/64.2%) | **3.708** | 1634 / 1634 / 465 / 2098 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor` | 4.014 (81.1%/89.5%) | 3.710 | 2.611 (79.4%/73.1%) | 2.616 | 2206 / 1629 / 332 / 2539 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)` | 3.959 (80.6%/85.1%) | 3.656 | 3.419 (81.1%/79.1%) | 3.034 | 2206 / 1702 / 278 / 2484 |
| `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` | 3.975 (80.6%/85.1%) | 3.671 | 3.441 (80.0%/73.1%) | 3.439 | 2206 / 1706 / 274 / 2480 |
| `Joint-Greedy+Naor` | 4.330 (82.2%/89.5%) | 4.217 | 2.759 (80.0%/74.6%) | 2.231 | 4288 / 3710 / 374 / 4661 |
| `Joint-Greedy+Naor (2C-Self)` | 4.103 (80.6%/86.6%) | 4.025 | 3.203 (81.1%/74.6%) | 2.772 | 1776 / 1268 / 356 / 2132 |
| `Joint-Greedy+MDP (2C-Self)` | 4.211 (81.1%/86.6%) | 4.026 | 3.562 (80.6%/73.1%) | 3.342 | 1772 / 1258 / 358 / 2130 |
| `Joint-Greedy+OwnDP (2C-Self)` | 4.211 (81.1%/86.6%) | 4.026 | 3.413 (80.6%/73.1%) | 3.240 | 1772 / 1258 / 358 / 2130 |
| `Calibrated-Cascade+Naor` | 4.007 (81.1%/88.1%) | 3.574 | 2.925 (80.6%/77.6%) | 2.492 | 4391 / 3814 / 310 / 4701 |
| `Calibrated-Cascade+Naor (2C-Self)` | 3.958 (80.6%/82.1%) | 3.524 | 3.347 (81.1%/79.1%) | 2.913 | 1906 / 1402 / 257 / 2164 |
| `Calibrated-Cascade+MDP (2C-Self)` | 3.862 (80.0%/82.1%) | 3.429 | 3.625 (80.6%/74.6%) | 3.191 | 1906 / 1406 / 252 / 2158 |
| `Calibrated-Cascade+OwnDP (2C-Self)` | 3.862 (80.0%/82.1%) | 3.429 | 3.625 (80.6%/74.6%) | 3.191 | 1906 / 1406 / 252 / 2158 |
| `Tri-VoI-L2D` | 3.878 (80.6%/88.1%) | 3.781 | 2.925 (80.6%/77.6%) | 2.492 | 4354 / 3777 / 339 / 4693 |
| `Tri-VoI-L2D (2C-Self)` | 4.143 (81.1%/85.1%) | 4.091 | 3.347 (81.1%/79.1%) | 2.974 | 1839 / 1334 / 310 / 2148 |
| `MDP (Oracle-NoInfo Diag)` | 3.978 (81.1%/85.1%) | 3.940 | 3.536 (81.1%/74.6%) | 3.099 | 1853 / 1344 / 321 / 2174 |
| `Tri-VoI-MDP (Zero-Oracle)` | **4.331** (81.7%/86.6%) | 4.091 | 3.626 (80.6%/74.6%) | 3.298 | 1804 / 1290 / 339 / 2142 |

- **Cap=2, c=1.5**: vs `Joint-Greedy+MDP (2C-Self)` = +0.120 `[-0.223,+0.476]` (holm=`0.9770`); vs `Tri-VoI-L2D` = +0.453 `[-0.357,+1.382]` (holm=`0.9297`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.189 (holm=`1.0000`).
- **Cap=2, c=3.0**: vs `Joint-Greedy+MDP (2C-Self)` = +0.065 `[-0.064,+0.282]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.310 `[-0.371,+1.080]` (holm=`1.0000`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.000 (holm=`1.0000`).
- **Cap=1/3, c=1.5**: vs `Calibrated-Cascade+MDP (2C-Self)` = +0.001 `[-0.020,+0.025]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.700 `[+0.293,+1.120]` (holm=`0.0060`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.279 (holm=`0.0546`).
- **Cap=1/3, c=3.0**: vs `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` = -0.141 `[-0.703,+0.359]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.806 `[+0.359,+1.256]` (holm=`0.0020`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.324 (holm=`0.1020`).
- **30-Permutation Summary (`Deploy-Self`)**: `Cap=2` `4.117±0.30` `[3.609,4.535]`; `Cap=1/3` `3.306±0.15` `[3.078,3.533]`.

### 10A-II. Setup A — Protocol II (`shared_handoff`, Specialist Sees `greedy_ans` Without Prior `ASK`)
| Method | Cap=2, c=1.5 | Cap=2, c=3.0 | Cap=1/3, c=1.5 | Cap=1/3, c=3.0 | System Tokens Cap=2 (`GenE / GenL / Spec / Tot`) |
|:---|---:|---:|---:|---:|:---:|
| `Direct-ACT` | 0.667 (77.8%/0.0%) | 0.667 | 0.667 (77.8%/0.0%) | 0.667 | 806 / 806 / 0 / 806 |
| `KL-PBD+ (Warm)` | 3.668 (77.8%/91.0%) | 3.668 | 2.791 (77.8%/58.2%) | 2.791 | 4118 / 4118 / 423 / 4541 |
| `KL-PBD+ (Warm, 2C)` | 3.455 (76.7%/89.5%) | 3.455 | 3.279 (78.3%/65.7%) | 3.279 | 1634 / 1634 / 384 / 2018 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor` | 4.014 (81.1%/89.5%) | **3.732** | 2.722 (80.0%/73.1%) | 2.752 | 2206 / 1629 / 323 / 2529 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)` | 3.848 (80.0%/85.1%) | 3.433 | 3.308 (80.6%/79.1%) | 2.842 | 2206 / 1702 / 271 / 2478 |
| `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` | 3.864 (80.0%/85.1%) | 3.460 | 3.330 (79.4%/73.1%) | **3.328** | 2206 / 1706 / 268 / 2474 |
| `Joint-Greedy+Naor` | 3.789 (79.4%/89.5%) | 3.649 | 2.871 (80.6%/74.6%) | 2.342 | 4297 / 3720 / 340 / 4637 |
| `Joint-Greedy+Naor (2C-Self)` | 3.812 (78.9%/86.6%) | 3.483 | 3.092 (80.6%/74.6%) | 2.661 | 1808 / 1304 / 301 / 2109 |
| `Joint-Greedy+MDP (2C-Self)` | 3.828 (78.9%/86.6%) | 3.378 | 3.362 (79.4%/73.1%) | 2.948 | 1808 / 1308 / 298 / 2106 |
| `Joint-Greedy+OwnDP (2C-Self)` | 3.828 (78.9%/86.6%) | 3.378 | 3.301 (80.0%/73.1%) | 2.929 | 1808 / 1308 / 298 / 2106 |
| `Calibrated-Cascade+Naor` | **4.118** (81.7%/88.1%) | 3.685 | 3.036 (81.1%/77.6%) | 2.603 | 4391 / 3814 / 306 / 4697 |
| `Calibrated-Cascade+Naor (2C-Self)` | 3.958 (80.6%/82.1%) | 3.524 | 3.347 (81.1%/79.1%) | 2.913 | 1906 / 1402 / 256 / 2163 |
| `Calibrated-Cascade+MDP (2C-Self)` | 3.862 (80.0%/82.1%) | 3.429 | 3.625 (80.6%/74.6%) | 3.191 | 1906 / 1406 / 251 / 2157 |
| `Calibrated-Cascade+OwnDP (2C-Self)` | 3.862 (80.0%/82.1%) | 3.429 | 3.625 (80.6%/74.6%) | 3.191 | 1906 / 1406 / 251 / 2157 |
| `Tri-VoI-L2D` | 3.876 (80.0%/89.5%) | 3.457 | 3.036 (81.1%/77.6%) | 2.603 | 4370 / 3793 / 321 / 4690 |
| `Tri-VoI-L2D (2C-Self)` | 3.841 (79.4%/83.6%) | 3.460 | 3.347 (81.1%/79.1%) | 2.862 | 1839 / 1338 / 286 / 2125 |
| `MDP (Oracle-NoInfo Diag)` | 3.776 (80.0%/85.1%) | 3.341 | 3.536 (81.1%/74.6%) | 3.099 | 1895 / 1395 / 285 / 2181 |
| `Tri-VoI-MDP (Zero-Oracle)` | 3.734 (78.9%/85.1%) | 3.460 | **3.626** (80.6%/74.6%) | 3.196 | 1859 / 1359 / 275 / 2134 |

- **Cap=2, c=1.5**: vs `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` = -0.130 `[-0.382,+0.018]` (holm=`0.6638`); vs `Tri-VoI-L2D` = -0.141 `[-0.732,+0.461]` (holm=`0.6638`); `Tri-VoI 2C-S +MDP vs +Naor` = -0.106 (holm=`1.0000`).
- **Cap=2, c=3.0**: vs `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` = -0.001 `[-0.587,+0.606]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.003 `[-0.675,+0.749]` (holm=`1.0000`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.000 (holm=`1.0000`).
- **Cap=1/3, c=1.5**: vs `Calibrated-Cascade+MDP (2C-Self)` = +0.001 `[-0.020,+0.025]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.589 `[+0.166,+1.020]` (holm=`0.0300`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.279 (holm=`0.0546`).
- **Cap=1/3, c=3.0**: vs `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` = -0.132 `[-0.568,+0.304]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.593 `[+0.164,+1.026]` (holm=`0.0310`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.333 (holm=`0.0187`).
- **30-Permutation Summary (`Deploy-Self`)**: `Cap=2` `3.894±0.23` `[3.498,4.269]`; `Cap=1/3` `3.281±0.15` `[3.006,3.486]`.

### 10A-III. Setup A — Protocol III (`rework_charged`, Unclarified Underspecified Deferral Pays Rework Cost `c_ask`)
| Method | Cap=2, c=1.5 | Cap=2, c=3.0 | Cap=1/3, c=1.5 | Cap=1/3, c=3.0 | System Tokens Cap=2 (`GenE / GenL / Spec / Tot`) |
|:---|---:|---:|---:|---:|:---:|
| `Direct-ACT` | 0.667 (77.8%/0.0%) | 0.667 | 0.667 (77.8%/0.0%) | 0.667 | 806 / 806 / 0 / 806 |
| `KL-PBD+ (Warm)` | 3.760 (81.1%/92.5%) | 3.260 | 3.012 (80.0%/59.7%) | 2.829 | 4118 / 4118 / 496 / 4614 |
| `KL-PBD+ (Warm, 2C)` | 3.654 (80.0%/91.0%) | 3.187 | 3.516 (81.1%/64.2%) | **3.324** | 1634 / 1634 / 465 / 2098 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor` | 3.805 (81.1%/89.5%) | 3.143 | 2.469 (79.4%/73.1%) | 2.316 | 2206 / 1629 / 332 / 2539 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)` | 3.801 (80.6%/85.1%) | 3.189 | 3.286 (81.1%/79.1%) | 2.751 | 2206 / 1702 / 278 / 2484 |
| `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` | 3.817 (80.6%/85.1%) | 3.205 | 3.316 (80.0%/73.1%) | 3.156 | 2206 / 1706 / 274 / 2480 |
| `Joint-Greedy+Naor` | 4.021 (82.2%/89.5%) | 3.417 | 2.634 (80.0%/74.6%) | 1.964 | 4288 / 3710 / 374 / 4661 |
| `Joint-Greedy+Naor (2C-Self)` | 3.803 (80.6%/86.6%) | 3.292 | 3.069 (81.1%/74.6%) | 2.506 | 1776 / 1268 / 356 / 2132 |
| `Joint-Greedy+MDP (2C-Self)` | 3.911 (81.1%/86.6%) | 3.276 | 3.429 (80.6%/73.1%) | 3.042 | 1772 / 1258 / 358 / 2130 |
| `Joint-Greedy+OwnDP (2C-Self)` | 3.911 (81.1%/86.6%) | 3.276 | 3.296 (80.6%/73.1%) | 2.957 | 1772 / 1258 / 358 / 2130 |
| `Calibrated-Cascade+Naor` | 3.857 (81.1%/88.1%) | 3.274 | 2.809 (80.6%/77.6%) | 2.259 | 4391 / 3814 / 310 / 4701 |
| `Calibrated-Cascade+Naor (2C-Self)` | 3.858 (80.6%/82.1%) | 3.324 | 3.255 (81.1%/79.1%) | 2.730 | 1906 / 1402 / 257 / 2164 |
| `Calibrated-Cascade+MDP (2C-Self)` | 3.763 (80.0%/82.1%) | 3.229 | **3.533** (80.6%/74.6%) | 3.008 | 1906 / 1406 / 252 / 2158 |
| `Calibrated-Cascade+OwnDP (2C-Self)` | 3.763 (80.0%/82.1%) | 3.229 | **3.533** (80.6%/74.6%) | 3.008 | 1906 / 1406 / 252 / 2158 |
| `Tri-VoI-L2D` | 3.670 (80.6%/88.1%) | 3.181 | 2.809 (80.6%/77.6%) | 2.259 | 4354 / 3777 / 339 / 4693 |
| `Tri-VoI-L2D (2C-Self)` | 3.934 (81.1%/85.1%) | **3.441** | 3.255 (81.1%/79.1%) | 2.724 | 1839 / 1334 / 310 / 2148 |
| `MDP (Oracle-NoInfo Diag)` | 3.794 (81.1%/85.1%) | 3.323 | 3.445 (81.1%/74.6%) | 2.899 | 1853 / 1344 / 321 / 2174 |
| `Tri-VoI-MDP (Zero-Oracle)` | **4.081** (81.7%/86.6%) | **3.441** | 3.517 (80.6%/74.6%) | 3.048 | 1804 / 1290 / 339 / 2142 |

- **Cap=2, c=1.5**: vs `Joint-Greedy+MDP (2C-Self)` = +0.170 `[-0.191,+0.567]` (holm=`0.9607`); vs `Tri-VoI-L2D` = +0.411 `[-0.349,+1.275]` (holm=`0.9607`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.147 (holm=`1.0000`).
- **Cap=2, c=3.0**: vs `Joint-Greedy+MDP (2C-Self)` = +0.165 `[-0.002,+0.436]` (holm=`0.4059`); vs `Tri-VoI-L2D` = +0.260 `[-0.357,+0.950]` (holm=`0.4405`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.000 (holm=`1.0000`).
- **Cap=1/3, c=1.5**: vs `Calibrated-Cascade+MDP (2C-Self)` = -0.016 `[-0.047,+0.000]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.709 `[+0.308,+1.131]` (holm=`0.0070`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.262 (holm=`0.0440`).
- **Cap=1/3, c=3.0**: vs `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` = -0.108 `[-0.642,+0.400]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.789 `[+0.378,+1.230]` (holm=`0.0030`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.324 (holm=`0.1010`).
- **30-Permutation Summary (`Deploy-Self`)**: `Cap=2` `3.842±0.28` `[3.391,4.246]`; `Cap=1/3` `3.205±0.15` `[2.967,3.420]`.

### 10B. Setup B — Cross-Group Generalist (`DeepSeek-V3.2`, 5 Stochastic Seeds)
| Method | Cap=2, c=1.5 | Cap=2, c=3.0 | Cap=1/3, c=1.5 | Cap=1/3, c=3.0 | System Tokens Cap=2 (`GenE / GenL / Spec / Tot`) |
|:---|---:|---:|---:|---:|:---:|
| `Direct-ACT` | -0.111 (76.1%/0.0%) | -0.111 | -0.111 (76.1%/0.0%) | -0.111 | 659 / 659 / 0 / 659 |
| `KL-PBD+ (Warm)` | 3.901 (79.0%/97.3%) | 3.901 | 2.547 (77.0%/57.9%) | 2.547 | 3431 / 3431 / 0 / 3431 |
| `KL-PBD+ (Warm, 2C)` | 3.632 (79.0%/93.1%) | 3.632 | 2.899 (77.4%/62.4%) | **2.899** | 1436 / 1436 / 0 / 1436 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor` | 3.894 (82.4%/92.5%) | 3.479 | 2.491 (83.0%/71.3%) | 2.070 | 2105 / 1557 / 0 / 2105 |
| `ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)` | 3.578 (81.6%/90.7%) | 3.201 | 2.556 (83.8%/70.5%) | 2.307 | 2105 / 1556 / 0 / 2105 |
| `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` | 3.520 (82.0%/90.5%) | 3.160 | **3.029** (82.9%/70.5%) | 2.711 | 2105 / 1550 / 0 / 2105 |
| `Joint-Greedy+Naor` | 4.052 (82.1%/91.0%) | **3.960** | 2.251 (82.3%/67.5%) | 1.681 | 3532 / 2988 / 0 / 3532 |
| `Joint-Greedy+Naor (2C-Self)` | 3.683 (81.4%/88.4%) | 3.726 | 2.411 (82.6%/69.0%) | 1.923 | 1548 / 995 / 0 / 1548 |
| `Joint-Greedy+MDP (2C-Self)` | 3.586 (81.3%/87.8%) | 3.705 | 2.684 (81.2%/68.7%) | 2.387 | 1540 / 983 / 0 / 1540 |
| `Joint-Greedy+OwnDP (2C-Self)` | 3.588 (81.3%/87.8%) | 3.705 | 2.947 (81.8%/71.3%) | 2.336 | 1541 / 984 / 0 / 1541 |
| `Calibrated-Cascade+Naor` | 3.809 (82.3%/90.4%) | 3.243 | 2.363 (83.0%/71.0%) | 1.796 | 3757 / 3198 / 0 / 3757 |
| `Calibrated-Cascade+Naor (2C-Self)` | 3.354 (81.1%/88.1%) | 2.787 | 2.470 (83.3%/71.0%) | 1.904 | 1761 / 1200 / 0 / 1761 |
| `Calibrated-Cascade+MDP (2C-Self)` | 3.284 (81.6%/87.2%) | 2.717 | 2.894 (82.6%/70.5%) | 2.364 | 1761 / 1199 / 0 / 1761 |
| `Calibrated-Cascade+OwnDP (2C-Self)` | 3.318 (81.7%/87.5%) | 2.751 | 2.977 (83.1%/71.9%) | 2.410 | 1761 / 1198 / 0 / 1761 |
| `Tri-VoI-L2D` | **4.182** (82.6%/91.6%) | 3.788 | 2.359 (83.0%/69.8%) | 1.771 | 3545 / 3000 / 0 / 3545 |
| `Tri-VoI-L2D (2C-Self)` | 3.780 (81.8%/89.0%) | 3.641 | 2.357 (82.8%/70.2%) | 1.951 | 1566 / 1012 / 0 / 1566 |
| `MDP (Oracle-NoInfo Diag)` | 3.688 (81.9%/87.8%) | 3.545 | 2.989 (82.6%/71.6%) | 2.633 | 1556 / 999 / 0 / 1556 |
| `Tri-VoI-MDP (Zero-Oracle)` | 3.684 (81.6%/88.7%) | 3.642 | 2.911 (82.6%/70.5%) | 2.609 | 1555 / 998 / 0 / 1555 |

- **Cap=2, c=1.5**: vs `Joint-Greedy+MDP (2C-Self)` = +0.098 `[-0.186,+0.395]` (holm=`0.9723`); vs `Tri-VoI-L2D` = -0.498 `[-1.049,+0.080]` (holm=`0.2359`); `Tri-VoI 2C-S +MDP vs +Naor` = -0.096 (holm=`1.0000`).
- **Cap=2, c=3.0**: vs `Joint-Greedy+MDP (2C-Self)` = -0.063 `[-0.314,+0.157]` (holm=`1.0000`); vs `Tri-VoI-L2D` = -0.146 `[-0.744,+0.452]` (holm=`1.0000`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.001 (holm=`1.0000`).
- **Cap=1/3, c=1.5**: vs `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` = -0.118 `[-0.470,+0.131]` (holm=`0.9090`); vs `Tri-VoI-L2D` = +0.552 `[+0.089,+1.004]` (holm=`0.0760`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.554 (holm=`0.0866`).
- **Cap=1/3, c=3.0**: vs `ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)` = -0.103 `[-0.699,+0.436]` (holm=`1.0000`); vs `Tri-VoI-L2D` = +0.838 `[+0.208,+1.421]` (holm=`0.0280`); `Tri-VoI 2C-S +MDP vs +Naor` = +0.658 (holm=`0.0227`).

