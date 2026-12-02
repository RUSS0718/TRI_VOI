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
