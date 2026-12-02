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
