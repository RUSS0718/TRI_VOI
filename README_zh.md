# Tri-VoI-MDP：面向三方协作决策的两阶段信息价值控制与 Bellman 拥塞定价框架

[English](./README.md) | **简体中文**

**统一主方法（IJCAI 2027）**：**`Tri-VoI-MDP`（`Deploy-Self`，100% 零 Oracle）**——面向 **请求方（Requester）**、快速大语言模型**全科助手（Generalist）**与受队列容量约束的**领域专家（Specialist，`LLM Specialist` 或仿真接管模型）**的可部署两阶段序贯控制与排队决策框架。

相比于此前预注册的 5-Call 静态前代方法（`Tri-VoI-L2D`，完整历史归档于 `archive/v1-tri-voi-l2d` 分支并在主表中作为前代基线对比），`Tri-VoI-MDP` 实现了三项核心升级：
1. 将 5-Call 自洽性探测精简为 **2-Call 粗充分统计量（coarse sufficient statistic）**，在 `Benchmark v1-Clean` 与 `Benchmark v2` 上将实测 LLM Token 开销降低 **53.7%–57.8%**。
2. 将依赖模拟器真实反馈 `oracle_revealed` 的澄清后信号替换为严格本地可部署的 **`post_missing` 自监督信号**（解析失败时仅回退至 `obs_missing`，全程零访问模拟器真值）。
3. 将近视的静态 Naor 队列阈值替换为服务器拥塞条件下的**有限时域周期排空 Bellman 动态规划影子价格**（$\Delta V(q)$，见 **Theorem 4**）。

---

## 方法谱系与 1-to-1 定理映射表

完整形式化定理、证明、精确 DP 核验及机器检查数值伴随结果见 [ijcai2027_three_theorem_proofs.md](./docs/theory/ijcai2027_three_theorem_proofs.md)、[theory_verification.md](./results/theory/theory_verification.md)、[GLOSSARY.md](./GLOSSARY.md) 与 [PAPER_STORY_AND_STATUS.md](./PAPER_STORY_AND_STATUS.md)。

| 理论条目 | 真实数学陈述与严格假设边界 | 离线数值验证结论（`live=0`） |
|:---|:---|:---|
| **Theorem 1** | 三分支澄清结果的 `EVOI(ASK; Q)` 三段线性斜率（`+p_res*γ`, `-p_ovr_after*γ`, `0`）。 | Regime I/II/III 斜率精确匹配（`0.4675 / -0.3825 / 0.0` 与 `0.425 / -0.2975 / 0.0`）。 |
| **Corollary 1** | 全非负域 $Q \ge 0$ 返工边界左移（$Q_1^{*,\text{rw}} < Q_1^*$），证明即使 $Q_1^{*,\text{rw}} < 0$ 时中段 $\max(0, Q_1^{*,\text{rw}}) < Q < Q_1^*$ 仍严格扩大 `ASK`。 | 同时验证 $Q_1^{*,\text{rw}} < 0$（`-1.047`）与 $> 0$（`4.547`）双区间，$Q\in[0..15]$ 最大误差 `≤ 8.88e-16`。 |
| **Theorem 2 & Cor. 2** | 固定状态/分桶下的单步误校准效用上界 $2\Delta R(\epsilon_p+\epsilon_e) + \frac{\text{Span}+\text{Span}_{\text{exec}}}{2}\epsilon_\pi$ 与 $O(\sqrt{\log(1/\delta)/n_b} + k/(n_b+k))$ 经验贝叶斯收敛率。 | 已于 `GLM-4.5-Air`（`n_cal ∈ [32..240]`）及 `Qwen3-8B` 诊断下界验证。 |
| **Theorem 3 (Parts A & B)** | 给定条件独立假设，确立精度约束策略类 $\Pi_{\text{acc}}$ 下的 Foster-Lyapunov **容量域扩张存在性定理**（$\lambda_{\text{Tri}}^* > \lambda_{\text{base}}^*$），及非零响应延迟 $\tau_{\text{ask}}$ 惩罚界（实际有限惩罚控制器过载时以回落 `ACT` 换取有界队列）。 | 验证 $\Pi_{\text{acc}}$ 下 `2.0x` 容量上限提升（`0.667 -> 1.333`）与 MC 延迟容限（$\tau^{\max}=1.38$）。 |
| **Theorem 4** | 理想单池有限时域周期排空 3 动作 Bellman 最优性、影子价格双边耦合界 $0 \le \Delta V \le \gamma(h-1)$ 与四分支全放弃阈值 $Q_{\max}^{\text{defer}} + (h-1)C$。 | 独立 NumPy 精确 DP 交叉验证误差 `8.53e-14`；并如实审计 `Cap=1/3` 截断误差与双池联合 DP 差距。 |
| **Proposition 5** | 限定于严格配对 `2C-Self` 控制器族的固定状态**单步**精确遗憾分解（`Regret_CC`, `Delta_opt`）。经验上启发跨工况鲁棒性，并**不**证明分布无关跨场景 minimax 后悔数学界。 | $(c_{\text{ask}}, Q)$ 网格精确至 `< 1e-9`；多步拥塞反转由 Proposition 5B 刻画。 |
| **Proposition 5B** | 拥塞依赖的 Stage-2 越界精确率阈值 $\eta^*(q)$（随队列长度 $q$ 与下游挤占损失 $\Delta V_{\text{starve}}$ 严格递增）：当 $\eta_{\text{ovr}} < \eta^*(q)$ 时盲目开启 Stage-2 转交劣于 `JG+MDP (2C-S)`。 | 解析恒等式误差 `8.88e-16`；在 8 个代表性胜/负高拥塞格点取得 **8/8** 精确符号预测。 |

---

## 核心实证结论（100% 零 Oracle、严格去重 12 个唯一套件）

以下全部关键指标均自动汇总生成于 [ijcai2027_canonical_tables.md](./results/ijcai2027_canonical_tables.md) 与 [ijcai2027_canonical_tables.tex](./results/ijcai2027_canonical_tables.tex)：

1. **严格单因子 `+MDP` 高拥塞机制增益（`Section 0A`，同为 `2C-Self: +Naor -> +MDP`，`Cap=1/3, c_ask=1.5`，12 个唯一套件）**：
   在完全固定 2-Call 零 Oracle 信息结构下，仅将静态 Naor 阈值替换为 Bellman DP 影子价格，`Tri-VoI (2C-Self)`（均值 **`+0.362`**，最小 `+0.030`，中位 `+0.351`，最大 `+0.613`）与 `CC (2C-Self)`（均值 `+0.321`）在 **12/12** 个唯一套件上全部取得正增益，`JG (2C-Self)`（均值 `+0.336`）与 `ACL+FD (2C-Self)`（均值 `+0.349`）在 **11/12** 个套件上取得正增益。完整端到端升级（`L2D 5C+Naor -> Tri-VoI-MDP 2C-Self+MDP`）在 **11/12** 个套件为正（均值 `+0.355`）。
2. **配对 `2C-Self` 跨场景最低极小化极大经验后悔（`Section 0B`, `Table 3`）**：
   - 在 **24 个严格配对 `2C-Self` 单元**（`12 唯一套件 × {Cap=2, Cap=1/3}`、`c_ask=1.5`）中，`Tri-VoI-MDP` 取得最高平均效用（**3.711**）、最多胜场（`Shared-DP` **13/24**，`OwnDP` **12/24**）、最低平均后悔（**0.094** / **0.088**）与最低最坏后悔（**0.705** / **0.768**）。
   - 在**全量 96 格 `(suite, cap, c_ask)` 扫描**（`12 套件 × 2 容量 × 4 c_ask ∈ {0.5, 1.5, 3.0, 4.5}`）中，`Tri-VoI-MDP` 均值最高（**3.467**）、胜场最多（**43/96** Shared-DP；**44/96** OwnDP）、均后悔最低（**0.125** / **0.121**），并将最坏情况经验后悔压低至 **0.718**（对比 `JG+MDP (2C-S)` **1.685**、`CC+MDP (2C-S)` **1.549**、`ACL+FD+MDP (2C-S)` **1.171**；`OwnDP` 最坏后悔 **0.774** vs `JG 1.547` / `CC 1.600`）。
   - 在 **全部 8 张 56 格 2D 灵敏度网格（`Table 3`）**中，`Tri-VoI-MDP` 在 **5/8** 张网格拿均值 `#1`、在 **6/8** 张网格拿最坏情况后悔 `#1`（包括在 `Public-Tri / Qwen3.5 c_def=4.0` 以 **0.626** 反超 `JG+Naor` 的 `0.728`）。
3. **Token 效率提升（`Section 6`）**：
   相比 5-Call 完整探测，实测 SQLite Token 消耗下降 **53.7%–57.8%**（`v1-Clean Qwen3.5`：`4952 -> 2111` `-57.4%`；`v1-Clean DeepSeek-V3.2`：`4441 -> 2056` `-53.7%`；`v2 Qwen3.5`：`4967 -> 2097` `-57.8%`）。
4. **预注册跨器官系统盲测临床评估（`MediQ-Test-Disjoint`，`Section 10`）**：
   在 `prereg-mediq-test-disjoint` 预注册（`N_cal=60, N_test=180`，`PY_DIFF_LEN=0`，`0` 解析回退，在线 API 花费 `¥3.55`），完整报告 Setup A **三种显式专家协议**（`deterministic_specialist=true, n_seeds=1` 与 `30` 次到达顺序随机置换）及 Setup B（`5` 随机种子）：
   - **Protocol I（`independent_clarify`）**：`Cap=2, c=1.5` 达 **4.331**（`#1`，医学准确率 `81.7%` / 越界召回率 `86.6%`，`1804` Token）；`Cap=1/3, c=1.5` 达 **3.626**（`#1`，Family A vs `L2D` `+0.700`, **Holm `p=0.0060`**；`c=3.0` `+0.806`, **Holm `p=0.0020`**，全局 Holm `p=0.0187`）；Family B 单因子 `2C-Self` 在 `Cap=1/3, c=1.5` 上 `3/4` 家族原始 `p=0.0137–0.0150`（Holm 临界 `0.0546`）。
   - **Protocol II（`shared_handoff`）**：高拥塞 `Cap=1/3` 保持 `#1`（**3.626**, Holm `p=0.0300` vs `L2D`；`c=3.0` Family B Holm `p=0.0187`）；低拥塞 `Cap=2, c=1.5` 下因跳过 `ASK` 影响交接而回落至 **3.734**。
   - **Protocol III（`rework_charged`）**：`Cap=2` 双成本均居 `#1`（`4.081 / 3.441`），高拥塞 `Cap=1/3, c=1.5` 下 `3/4` 家族单因子 `+MDP` 通过 Holm `p < 0.05`（`0.0360–0.0440`）。
5. **诚实边界与近似误差审计（`Sections 5, 8, 9D–F, 10`、[prop5_paradox_audit.md](./results/prop5_paradox_audit.md)）**：
   - 在共享 `HeldOutCalibrator` 并补齐 `CC+MDP / JG+MDP (2C-S)` 后，`Section 5` 20 次重切分中 `Tri-VoI-MDP` 仅在 **3/10** 格居绝对 `#1`（其余格子稳居紧咬的 `#2`）；`Setup A` 30 次流顺序置换在 `Cap=1/3` 占优（**3.306**），而在 `Cap=2` 低于 `JG+MDP`（`4.117 vs 4.355`）。
   - **Proposition 5B 与零泄漏校准消融**：高拥塞下若 Stage-2 `post_ovr_conf` 精确率低于 $\eta^*(q)$，误转会挤占 `Q3`（**8/8** 精确解释高拥塞胜负反转）。严格在 `cal_probed` 上测试 `stratify_post_ovr=True` 显示跨套件权衡（96 格均值 `+0.081` 但最坏后悔略增至 `0.783`，`MediQ Cap=1/3` 下降 `-0.072` 至 `-0.094`），故仅作为诊断消融保留。
   - **在线与双池 DP 近似误差**：`H=25` 在 `Cap=2/2` 下与 `q_max=80` 精确 DP 近乎零误差（影子价格 MAE `0.0028`，动作一致率 `100.00%`），但在严重拥塞 `Cap=1/3` 下截断带来 `1.542` MAE、`-0.318` 效用差（动作一致率 `94.99%`）；独立 2-pool 联合 DP 审计同样揭示并如实报告 `multi_pool` 的跨池近似差距。

---

## IJCAI 2027 论文图表与资产索引

| 图表资产（`results/`） | 内容与论文对应定位 |
|:---|:---|
| [`figs/fig1_mdp_mechanism_and_regret.pdf`](./results/figs/fig1_mdp_mechanism_and_regret.pdf) | **Fig. 1**：跨 12 唯一套件单因子 `2C-Self (+Naor -> +MDP)` 增益 + `24` 格与全量 `96` 格经验后悔前沿（`c_ask=1.5`）。 |
| [`figs/fig2_theory_verification.pdf`](./results/figs/fig2_theory_verification.pdf) | **Fig. 2**：四联图离线数值验证（Theorem 1/Cor. 1 全域 $Q \ge 0$、Theorem 3 容量扩展、Theorem 4 Bellman 影子价格、Proposition 5 单步后悔）。 |
| [`figs/fig3_efficiency_and_c_ask_phase.pdf`](./results/figs/fig3_efficiency_and_c_ask_phase.pdf) | **Fig. 3**：实测 SQLite `-53.7%` 至 `-57.8%` Token 节省（`Section 6`）+ 配对 `2C-Self` 的 `c_ask` 相变曲线（`Section 9F`）。 |
| [`figs/fig4_mediq_disjoint_clinical_blind.pdf`](./results/figs/fig4_mediq_disjoint_clinical_blind.pdf) | **Fig. 4**：`MediQ-Test-Disjoint` Setup A Protocols I–III（`4.331 / 3.626`）、Holm 校正比较与 Setup B（`Section 10`）。 |
| [`ijcai2027_canonical_tables.md`](./results/ijcai2027_canonical_tables.md) | **主结果总表（`Sections 0–10`）**：单一事实源（对应完整 8 网格 Table 3 LaTeX 表格见 [`ijcai2027_canonical_tables.tex`](./results/ijcai2027_canonical_tables.tex)）。 |
| [`prop5_paradox_audit.md`](./results/prop5_paradox_audit.md) | **Proposition 5B 归因与零泄漏校准消融**：8 个代表高拥塞单元逐象限归因 + `96` 格 / `20` 重拆 / `MediQ` 全量 `stratify_post_ovr` 消融。 |

---

## 离线复现、单测与图表重生成（`live=0`, `¥0.00`）

```bash
python -m unittest discover -s tests -v
python run_prop5_paradox_audit.py
python verify_theory_package.py
python run_deploy_self_canonical_upgrade.py
python run_attribution_and_dedup_audit.py --offline-only
python run_mediq_test_disjoint_eval.py --max-budget-rmb 0.0
python generate_ijcai_tables.py
python generate_ijcai_figures.py
```
