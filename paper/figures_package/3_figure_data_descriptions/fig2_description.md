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
