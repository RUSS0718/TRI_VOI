# Figure 1 — Headline Overview: Discovery, Modular CoVoI Pipeline, and Gains (`fig1_teaser_coupling`)

- **英文图注 (Redesigned EN Main)**: **Overview of our core finding, modular CoVoI controller, and headline empirical gains.** **A (Discovery)**: The expected value of clarification ($\mathrm{EVOI}$) is non-monotonic in specialist queue length $Q$—appreciating in Regime I (blue shading, $Q < Q_1^*=5.32$) by resolving simple tickets locally for queue relief, then reversing in Regime II (rose shading) as post-clarification escalations face severe congestion. **B (CoVoI Framework)**: A lightweight `2-Call` probe disentangles missing premises ($m_t$) from out-of-scope risk ($o_t$), feeds periodic-drain Bellman shadow prices $\Delta V_r(\phi', q)$ (lazily skipping $\mathcal{P}_{\mathrm{act}}$ when escalating or asking) to couple Stage-1 actions and three-branch Stage-2 exits, and layers zero-leakage 5-fold `CoVoI-Adapt` and congestion-gated ($\mu<1$) `CoVoI-Guard` into `CoVoI-Full`. **C (Headline Result)**: Under unified exact periodic-drain selective feedback on severely congested `ContractNLI` ($\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$), **CoVoI** ($2.92$) and **CoVoI-Full** ($3.24$) substantially outperform all external queue-only baselines (e.g., `KL-PBD+` in dusty rose at $1.12$) while matching the ungated internal ablation `Cascade*` (hatched sage, $2.92$) and cutting generalist tokens by up to $66\%$ vs. `SC-Naor`.

## Panel A: Discovery Curve (Three-Regime Non-Monotonic EVOI)
- Closed-form EVOI calibrated on `v1-Clean` across $Q \in [0, 14.2]$ ($Q_1^* = 5.32$, $Q_2^* = 12.94$): rises with $+p_{\mathrm{res}}\gamma$ slope in Regime I, reverses past peak $Q_1^*$ with $-p_{\mathrm{ovra}}\gamma$ in Regime II.

## Panel B: Modular Flow
1. `Ticket x_t (q, phi_t)` $\rightarrow$ `1. 2-Call Disentangled Probe` (`m_t` vs. `o_t`)
2. $\rightarrow$ `2. Periodic-Drain Bellman Pricing` ($\Delta V_r(\phi', q)$, lazy $\mathcal{P}_{\mathrm{act}}$ skip)
3. $\rightarrow$ Three Exits (`ACT`, `ASK + S2 (Clear/OOS/No-Info)`, `DEFER C/I`)
4. $\rightarrow$ `3. Zero-Leakage CoVoI-Full: 5-Fold Adapt + OOB Guard (mu < 1)`

## Panel C: ContractNLI Severe Congestion (Exact Periodic Drain, Cap=1/3, c_ask=1.5)
| Method | Category | Mean Net Utility |
| --- | --- | --- |
| KL-PBD+ | External baseline (rose) | 1.117 |
| NetVoI+DP | External baseline (silver) | 1.858 |
| SC-Naor (5C) | External baseline (silver) | 2.478 |
| Cascade* (`Cascade+DP`) | Internal ablation (hatched sage) | 2.916 |
| **CoVoI** | Proposed framework (steel blue) | **2.919** |
| **CoVoI-Full** (`Adapt+Guard`) | Proposed integrated (deep indigo) | **3.241** |

- 徽标注释：`CoVoI-Full` 在高拥塞法律域领先 `KL-PBD+` 达 **+2.124**（`CoVoI` 领先 **+1.802**），且前端 Lazy Token 较 `SC-Naor` 削减达 **66%**（$4046 \to 1377$）。


---

# Figure 2 — Analytical Regimes, Bellman Shadow Price, and Queue Relief (`fig2_theory_regimes`)

- **英文图注**: Analytical regimes and periodic-drain shadow prices accurately predict queue dynamics. **a**, Proposition 1 three-regime EVOI matches 200-seed MC (MAE $=0.026$), with mild rework ($\Delta_{\mathrm{rw}}=2.0, Q_1^{*,\mathrm{rw}}=2.97$) exhibiting the full left-shifted three-regime curve. **b**, Theorem 1 shadow price over $q=0..46$ verifies sub-capacity positivity ($0.807$ at $q=1<C$) and exact saturation ($q\ge 41$, inside tight drain bound $40.47$ and sufficient bound $66.47$). **c**, As $\mu$ tightens, **CoVoI** relieves backlog $\bar{Q}$ and raises net utility $U$.
- **中文图注**: 理论相变与周期排空影子价格精确预测队列响应。**a**, 命题 1 三分支 EVOI 呈非单调相变，同参数 200 种子 MC 与闭式曲线一致（MAE $=0.026$），并以温和返工示例（$\Delta_{\mathrm{rw}}=2.0$，$Q_1^{*,\mathrm{rw}}=2.97$）完整展示三区间左移；**b**, 定理 1 影子价格在 $q=0..46$ 上验证亚容量非零（$q=1<C$ 为 $0.807$）与大队列精确归零（$q\ge 41$，位于排空紧界 $40.47$ 与充分界 $66.47$ 内）；**c**, 服务率 $\mu$ 下降时，**CoVoI** 显著压低积压并提升净效用 $U$。

## Panel a: Proposition 1 Three-Regime EVOI (v1-Clean Calibrated, Q1*=5.32, Q2*=12.94, Q1*,rw=2.97)
- 同参数 200 种子 MC 与闭式曲线 MAE = **0.0259**；温和返工 $\Delta_{\mathrm{rw}}=2.0$ 解析误差 $<1.11\times 10^{-15}$。
| Q | Closed-Form EVOI | 200-Seed MC Mean | MC SE | Mild Rework (Delta_rw=2.0) |
| --- | --- | --- | --- | --- |
| 0 | 0.7792 | 0.7662 | 0.0262 | 2.748416 |
| 1 | 1.2303 | 1.2707 | 0.0274 | 3.19957 |
| 2 | 1.6815 | 1.6342 | 0.0282 | 3.650724 |
| 3 | 2.1326 | 2.1413 | 0.0276 | 4.077894 |
| 4 | 2.5838 | 2.5717 | 0.0275 | 3.692124 |
| 5 | 3.035 | 3.0247 | 0.0289 | 3.306355 |
| 6 | 2.9206 | 2.8599 | 0.03 | 2.920586 |
| 7 | 2.5348 | 2.5776 | 0.0285 | 2.534817 |
| 8 | 2.149 | 2.1664 | 0.0313 | 2.149047 |
| 9 | 1.7633 | 1.7989 | 0.0307 | 1.763278 |
| 10 | 1.3775 | 1.3885 | 0.0327 | 1.377509 |
| 11 | 0.9917 | 0.9483 | 0.0324 | 0.99174 |
| 12 | 0.606 | 0.6007 | 0.0273 | 0.605971 |
| 13 | 0.2429 | 0.2255 | 0.0294 | 0.242894 |
| 14 | 0.2429 | 0.2198 | 0.0309 | 0.242894 |

## Panel b: Theorem 1 Bellman Shadow Price $\Delta V_{25}(1, q)$ ($C=2, I=2, \phi'=1$)
- 关键核验点：$q=0 \to 0.4911$, 亚容量 $q=1<C \to$ **0.8071**（严格非零），峰值 $q=15 \to$ **4.6862**，首次精确归零 $q=$ **41**；单步阈值 $Q_{\max}^{\mathrm{defer}}=16.47$，周期排空紧界 $= 40.47$（$D(25,1)=12$），无周期充分界 $= 66.47$。
- 完整 47 点序列见 `2_editable/data_csv/fig2b_shadow_price.csv`。

## Panel c: Service-Rate $\mu$ Queue Relief (`v1-Clean`)
| mu | Defer-Only Q | Defer-Only U | SC-Naor Q | SC-Naor U | CoVoI Q | CoVoI U |
| --- | --- | --- | --- | --- | --- | --- |
| 2.00 | 0.0 | 4.87 | 0.0 | 5.367 | 0.0 | 5.433 |
| 1.00 | 0.32 | 4.646 | 0.28 | 5.22 | 0.25 | 5.343 |
| 0.50 | 5.21 | 2.321 | 0.99 | 4.61 | 0.67 | 4.781 |
| 0.33 | 8.19 | 1.447 | 3.38 | 3.804 | 2.37 | 4.048 |


---

# Figure 3 — Dual Public Blind Domains Under Unified Exact Periodic-Drain Feedback (`fig3_public_domains`)

- **英文图注**: Unified exact periodic-drain selective feedback across both public blind domains ($c_{\mathrm{ask}}=1.5$). **a**, Clinical `MediQ-Test-Disjoint` ($N=180$, zero organ overlap). **b**, Legal `ContractNLI-Triage` ($N=300$, where **CoVoI** substantially outperforms queue-only baselines under severe congestion).
- **中文图注**: 统一精确周期排空选择性反馈下，**CoVoI** 在双公开域高拥塞场景均居帕累托前沿（$c_{\mathrm{ask}}=1.5$）。**a**, 临床 `MediQ-Test-Disjoint`（$N=180$，零器官重合）；**b**, 法律 `ContractNLI-Triage`（$N=300$，高拥塞大幅领先外部纯排队基线）。

## All 12 Symmetric Columns (6 Clinical + 6 Legal)
| Domain | Protocol (C/I) | KL-PBD+ | NetVoI+DP | Joint-Greedy+DP | Cascade+DP | SC-Naor (5C) | CoVoI (Ours) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MediQ-Test-Disjoint (N=180) | P-I (2/2) | 4.121 | 3.975 | 4.211 | 3.862 | 3.878 | 4.246 |
| MediQ-Test-Disjoint (N=180) | P-I (1/3) | 3.501 | 3.408 | 3.565 | 3.611 | 2.872 | 3.611 |
| MediQ-Test-Disjoint (N=180) | P-II (2/2) | 3.435 | 3.864 | 3.828 | 3.862 | 3.876 | 3.734 |
| MediQ-Test-Disjoint (N=180) | P-II (1/3) | 3.279 | 3.297 | 3.364 | 3.611 | 2.984 | 3.611 |
| MediQ-Test-Disjoint (N=180) | P-III (2/2) | 3.654 | 3.817 | 3.911 | 3.763 | 3.67 | 4.013 |
| MediQ-Test-Disjoint (N=180) | P-III (1/3) | 3.318 | 3.283 | 3.448 | 3.527 | 2.781 | 3.511 |
| ContractNLI-Triage (N=300) | P-I (2/2) | 4.461 | 4.332 | 4.365 | 4.202 | 4.483 | 4.343 |
| ContractNLI-Triage (N=300) | P-I (1/3) | 1.117 | 1.858 | 2.791 | 2.916 | 2.478 | 2.919 |
| ContractNLI-Triage (N=300) | P-II (2/2) | 0.616 | 3.398 | 1.637 | 4.211 | 3.067 | 3.565 |
| ContractNLI-Triage (N=300) | P-II (1/3) | 0.214 | 1.696 | 1.954 | 2.931 | 2.441 | 2.935 |
| ContractNLI-Triage (N=300) | P-III (2/2) | 3.716 | 4.097 | 3.615 | 4.187 | 3.823 | 3.758 |
| ContractNLI-Triage (N=300) | P-III (1/3) | 0.942 | 1.783 | 2.616 | 2.911 | 2.438 | 2.894 |


---

# Figure 4 — 2D Pareto Frontier, Clarification-Cost Sweep, and Stage-2 Reversal (`fig4_efficiency_and_phase`)

- **英文图注 (Redesigned EN Main)**: **Pareto dominance, adaptive cost backoff, and exact Stage-2 counterfactual reversal.** **a (2D Pareto Frontier)**: Plotting front-end generalist token speedup vs. `SC-Naor (5C)` against severely congested `ContractNLI` utility ($\mathrm{Cap}=1/3$), **CoVoI-Full** ($2.94\times$ speedup, $3.24$ utility) and **CoVoI** ($2.78\times$, $2.92$, blue stars) occupy the upper-right Pareto frontier (dashed envelope), strictly dominating `KL-PBD+` (rose), `NetVoI+DP` (lavender), and `Cascade+DP` (sage). **b (Clarification Cost Sweep)**: As $c_{\mathrm{ask}}$ rises under both ample ($2/2$, solid) and congested ($1/3$, dashed) `ContractNLI` Protocol I, **CoVoI** automatically backs off from asking to preserve $4.38$ at $c_{\mathrm{ask}}=4.5$, whereas ungated `Cascade+DP` collapses to $2.23$. **c (Controlled Stage-2 Reversal)**: Injecting Stage-2 FPR isolates Theorem 2's counterfactual switch $\Delta_{\mathrm{net}}^{\mathrm{S2}}$; severely congested `CNLI (1/3)` and `v1 (1/3)` cross from positive relief (blue zone) into negative starvation (rose zone) right at the dotted analytical thresholds $\eta^*_{\mathrm{CNLI}}=0.76$ and $\bar{\eta}^*_{\mathrm{v1}}=0.73$, while uncongested `CNLI (2/2)` remains positive across all FPR levels.

## Panel a: 2D Pareto Frontier (Legal Utility at Cap=1/3 vs. Token Speedup Over SC-Naor Lazy 4045.5)
- `CoVoI-Full`: Lazy Tokens = **1377.0** (**2.94×** speedup), Legal `Cap=1/3` Utility = **3.241**
- `CoVoI`: Lazy Tokens = **1453.9** (**2.78×** speedup), Legal `Cap=1/3` Utility = **2.919**
- `JG+DP`: Lazy Tokens = 1272.0 (3.18× speedup), Legal `Cap=1/3` Utility = 2.791
- `Cascade+DP`: Lazy Tokens = 2100.9 (1.93× speedup), Legal `Cap=1/3` Utility = 2.916

## Matched Generalist Token Reduction Reference Table (Tokens / Item)
| Dataset | SC-Naor Eager | SC-Naor Lazy | CoVoI Eager | CoVoI Lazy | Eager Cut % | Lazy Cut % |
| --- | --- | --- | --- | --- | --- | --- |
| v1-Clean | 4952.0 | 4282.2 | 2111.0 | 1455.4 | 57.4 | 66.0 |
| v2 (DS) | 4372.9 | 3738.9 | 2014.2 | 1380.3 | 53.9 | 63.1 |
| MediQ-Test-Disjoint | 4354.0 | 3777.0 | 1813.6 | 1304.1 | 58.3 | 65.5 |
| ContractNLI-Triage | 4873.5 | 4045.5 | 2313.5 | 1453.9 | 52.5 | 64.1 |

## Panel b: ContractNLI Protocol I Clarification-Cost $c_{\mathrm{ask}}$ Sweep (Exact Drain)
| Cap | c_ask | CoVoI | Cascade+DP | Joint-Greedy+DP | KL-PBD+ |
| --- | --- | --- | --- | --- | --- |
| Cap=1/3 | 0.5 | 3.626 | 3.622 | 3.344 | 1.117 |
| Cap=1/3 | 1.5 | 2.919 | 2.916 | 2.791 | 1.117 |
| Cap=1/3 | 3.0 | 1.97 | 1.937 | 1.927 | 1.117 |
| Cap=1/3 | 4.5 | 1.182 | 1.033 | 1.177 | 1.117 |
| Cap=2/2 | 0.5 | 5.16 | 4.862 | 4.198 | 4.461 |
| Cap=2/2 | 1.5 | 4.343 | 4.202 | 4.365 | 4.461 |
| Cap=2/2 | 3.0 | 4.364 | 3.218 | 4.384 | 4.461 |
| Cap=2/2 | 4.5 | 4.384 | 2.228 | 4.384 | 4.461 |

## Panel c: Controlled Stage-2 FPR Intervention (Counterfactual Stage-2 Switch $\Delta_{\mathrm{net}}^{\mathrm{S2}}$)
- 理论临界竖虚线：$\eta^*_{\mathrm{CNLI}} = 0.76$， $\bar{\eta}^*_{\mathrm{v1}} = 0.73$（置于上方空白区 $y=+0.62$，与图例零重叠）。
| Curve | Injected FPR | Realized eta_ovr | Delta_net^S2 | Theo eta* | Local eta* mean | End-to-End Delta_u |
| --- | --- | --- | --- | --- | --- | --- |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.0 | 0.84 | 0.116 | 0.6905 | 0.6116 | 0.106 |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.05 | 0.7302 | -0.371 | 0.7582 | 0.6819 | -0.381 |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.1 | 0.6991 | -0.504 | 0.7814 | 0.701 | -0.514 |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.15 | 0.618 | -0.913 | 0.8085 | 0.7173 | -0.923 |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.25 | 0.491 | -1.701 | 0.8778 | 0.7958 | -1.711 |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.35 | 0.4491 | -2.033 | 0.8836 | 0.812 | -2.043 |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.5 | 0.3775 | -2.893 | 0.9243 | 0.864 | -2.903 |
| ContractNLI (Q3.5->DS, Cap=1/3) | 0.7 | 0.3094 | -3.198 | 0.9169 | 0.8666 | -3.208 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.0 | 0.8333 | 0.533 | 0.0246 | -0.0039 | 0.173 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.05 | 0.7646 | 0.482 | 0.0875 | 0.061 | 0.122 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.1 | 0.7007 | 0.523 | 0.109 | 0.0806 | 0.163 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.15 | 0.635 | 0.424 | 0.067 | 0.0399 | 0.064 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.25 | 0.5962 | 0.417 | 0.0614 | 0.0358 | 0.057 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.35 | 0.4922 | 0.309 | 0.0858 | 0.0588 | -0.051 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.5 | 0.4613 | 0.291 | 0.126 | 0.1004 | -0.069 |
| ContractNLI (Q3.5->DS, Cap=2) | 0.7 | 0.3862 | 0.244 | 0.1087 | 0.0827 | -0.116 |
| v1-Clean (Q3.5, Cap=1/3) | 0.0 | 1.0 | 0.399 | 0.7729 | 0.7729 | 0.485 |
| v1-Clean (Q3.5, Cap=1/3) | 0.05 | 0.8685 | 0.282 | 0.7737 | 0.691 | 0.368 |
| v1-Clean (Q3.5, Cap=1/3) | 0.1 | 0.8218 | 0.206 | 0.7718 | 0.6929 | 0.292 |
| v1-Clean (Q3.5, Cap=1/3) | 0.15 | 0.6974 | -0.081 | 0.7948 | 0.7276 | 0.005 |
| v1-Clean (Q3.5, Cap=1/3) | 0.25 | 0.5438 | -0.55 | 0.7959 | 0.755 | -0.464 |
| v1-Clean (Q3.5, Cap=1/3) | 0.35 | 0.4942 | -0.729 | 0.7893 | 0.7512 | -0.643 |
| v1-Clean (Q3.5, Cap=1/3) | 0.5 | 0.424 | -1.301 | 0.8249 | 0.7869 | -1.215 |
| v1-Clean (Q3.5, Cap=1/3) | 0.7 | 0.3483 | -1.728 | 0.8316 | 0.8048 | -1.642 |


---

# Supplementary Figure S1 — 2x2 Disentanglement x Bellman Pricing Ablation (`figS1_ablation_2x2`)

- **英文图注**: Experiment B1: $2\times 2$ structured diagnosis $\times$ Bellman pricing ablation across 4 representative suites. **CoVoI (2D)** leads at $\mathrm{Cap}=2/2$ (4.85), while lower-variance `CoVoI-Merged` edges ahead at $\mathrm{Cap}=1/3$ (3.95 vs. 3.74).
- **中文图注**: 实验 B1：结构化诊断 $\times$ Bellman 动态定价的严格 $2\times 2$ 消融均值。`Cap=2/2` 下 **CoVoI (2D)** 居首（4.85）；`Cap=1/3` 下小样本校准降方差变体 `CoVoI-Merged` 略高（3.95 vs. 3.74）。

## 4-Suite Mean Net Utility
| Method | Cap=2/2 Mean | Cap=1/3 Mean |
| --- | --- | --- |
| 1D-SC (Naor) | 3.596 | 1.426 |
| CoVoI-Merged (Naor) | 4.742 | 3.589 |
| CoVoI-Merged (2-Bucket+DP) | 4.728 | 3.945 |
| CoVoI (Naor) | 4.768 | 3.512 |
| CoVoI (2D+DP) | 4.85 | 3.74 |


---

# Supplementary Figure S2 — Calibration Scaling & Zero-Leakage OOB Reversal ROC (`figS2_adapt_and_oob`)

- **英文图注**: Adaptive granularity and Theorem 2 OOB forward validation. **a**, $N_{\mathrm{cal}}\in\{24,36,48,60\}$ scaling under exact periodic drain: `CoVoI-Adapt` tracks 2D at $\mathrm{Cap}=2/2$ and 2-bucket Merged at $\mathrm{Cap}=1/3$. **b**, Zero-leakage reversal ROC across all 28 severe-congestion cells: Theorem-2 isolated `OOB_S2` reaches AUROC $0.877$ (S2 target) and $0.909$ (end-to-end JG target).
- **中文图注**: WP2 与 WP3 核心扩展验证。**a**, $N_{\mathrm{cal}}\in\{24,36,48,60\}$ 分层子采样缩放曲线（统一精确排空反馈，4 代表套件均值）；**b**, 全部 28 个高拥塞单元上的零泄漏前瞻反转 ROC 曲线。

## Panel a: Calibration Size $N_{\mathrm{cal}}$ Scaling (4-Suite Exact Drain Mean)
| Cap | N_cal | CoVoI (2D) | CoVoI-Merged (1D) | CoVoI-Adapt (OOF) |
| --- | --- | --- | --- | --- |
| Cap=2/2 | 24 | 4.688 | 4.684 | 4.696 |
| Cap=2/2 | 36 | 4.743 | 4.693 | 4.718 |
| Cap=2/2 | 48 | 4.716 | 4.72 | 4.733 |
| Cap=2/2 | 60 | 4.761 | 4.708 | 4.793 |
| Cap=1/3 | 24 | 3.823 | 3.899 | 3.854 |
| Cap=1/3 | 36 | 3.758 | 3.901 | 3.815 |
| Cap=1/3 | 48 | 3.727 | 3.919 | 3.803 |
| Cap=1/3 | 60 | 3.739 | 3.903 | 3.871 |

## Panel b: Zero-Leakage Forward Reversal ROC Summary (28 Severe-Congestion Cells)
- **Theorem-2 Isolated `OOB_S2 -> S2`**: Acc **23/28 (82.1%)**, BA **82.3%**, AUROC **0.877**
- **Theorem-2 Isolated `OOB_S2 -> JG`**: Acc **23/28 (82.1%)**, BA **83.7%**, AUROC **0.909**
- **Naive `OOB_JG -> JG`**: Acc 19/28 (67.9%), BA 70.3%, AUROC 0.754
- **Static Plug-in Operating Point**: Acc 17/28 (60.7%), BA 61.2%, AUROC 0.663
- 完整 ROC 坐标点见 `2_editable/data_csv/figS2b_oob_roc.csv`。
