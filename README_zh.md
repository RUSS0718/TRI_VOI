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
3. **全链路 Token 账本与等预算 `KL-PBD+ (Warm, 2C)` 对比（`Sections 6, 9H, 10`）**：
   - **同口径双视角节能**：`Eager -> Eager` 下实测全科 Token 下降 **53.7%–57.8%**（如 `v1-Clean Qwen3.5`: `4952 -> 2111`；`v2 Qwen3.5`: `4967 -> 2097`）；部署态 `Lazy -> Lazy`（Stage-1 选 `ASK`/`DEFER` 时跳过 `greedy_act`）降至 **`1380–1499`**（节省 **62.5%–66.3%**）。表中严格区分离线采集总 Token（如 `v1-Clean Qwen3.5` `2,258,227`、`MediQ-Test-Disjoint` `2,066,385`）与回放边际推理 Token，并单列真实专家 Token（Setup A `339` Token/题）。
   - **配对 2-Call `KL-PBD+ (Warm, 2C)`**：因选择性延迟反馈须在转交完成后核对 `greedy_ans`，该基线无法跳过 `greedy_act`（`1701–1897` vs. `Tri-VoI-MDP Lazy 1380–1499`）；在 12 唯一套件 × 2 容量的 **24 个格点**中，`Tri-VoI-MDP` 在 **21/24** 格占优（`Public-Tri Cap=1/3` 领先 `+1.162` 至 `+1.285`）。
4. **前瞻预注册跨器官 Scope-of-Practice Triage 盲测（`MediQ-Test-Disjoint`，`Section 10`）**：
   在 `prereg-mediq-test-disjoint` 前瞻预注册（`N_cal=60, N_test=180`，`PY_DIFF_LEN=0`，`0` 解析回退，花费 `¥3.55`），作为 **adapted from MediQ 的范围分流 / 治理基准**（不含真实患者干预，队列与成本为仿真参数），完整报告 Setup A **三种显式专家协议**及 Setup B：
   - **Protocol I（`independent_clarify`）**：`Cap=2, c=1.5` 达 **4.331**（`#1`，`81.7%` 准确率 / `86.6%` 越界召回，`1804` eager / `1290` lazy + `339` 专家 = `2142` 总 Token）；`Cap=1/3, c=1.5` 达 **3.626**（三动作 `#1`，vs `L2D` `+0.700`, **Holm `p=0.0060`**；`c=3.0` Holm `p=0.0020`），二元 `KL-PBD+ (Warm, 2C)` 因免付 `c_ask` 且专家可独立追问得 `3.708`（`2098` 总 Token）。
   - **Protocol II（`shared_handoff`）**：高拥塞 `Cap=1/3` 保持全局 **`#1`**（**3.626**, Holm `p=0.0300` vs `L2D`；领先 `KL-PBD+ (Warm, 2C)` `3.279`）；低拥塞回落至 **3.734**。
   - **Protocol III（`rework_charged`）**：`Cap=2` 双成本均居 `#1`（`4.081 / 3.441`），高拥塞 `Cap=1/3, c=1.5` 下 `3/4` 家族单因子 `+MDP` 通过 Holm `p < 0.05`（`0.0360–0.0440`）。
5. **诚实边界、溯源与近似误差审计（`Sections 5, 8, 9D–F, 10`、[PAPER_STORY_AND_STATUS.md](./PAPER_STORY_AND_STATUS.md)）**：
   - 在共享 `HeldOutCalibrator` 并补齐 `CC+MDP / JG+MDP (2C-S)` 后，`Section 5` 20 次重切分中 `Tri-VoI-MDP` 在 **3/10** 格居绝对 `#1`；`Setup A` 30 次置换在 `Cap=1/3` 占优（**3.306**），`Cap=2` 低于 `JG+MDP`（`4.117 vs 4.355`）。
   - **前瞻 vs 回顾与模板重合**：仅 `Section 10` 属 `Deploy-Self` 真前瞻预注册盲测；`Section 8`（`Benchmark v3` / `MediQ-Holdout`，`prereg-blind-v3`）属冻结基准回顾重放；全量披露 `v1-Clean / v1-Noisy / v2 / v3` 去编号模板重合度（`45.0% / 4.2% / 49.4% / 50.0%`）。
   - **Proposition 5B 与零泄漏校准消融**：解释 **8/8** 高拥塞胜负反转；无泄露 `stratify_post_ovr=True` 作为诊断消融保留（96 格均值 `+0.081`，但最坏后悔升至 `0.783`）。
   - **在线与双池 DP 近似误差**：`Cap=1/3` 下 `H=25` 存在 `1.542` MAE、`-0.318` 效用差；`multi_pool` 联合 DP 与分池 DP 的交叉差距已完整量化披露。

---

## IJCAI 2027 论文图表与资产索引

| 图表资产（`results/`） | 内容与论文对应定位 |
|:---|:---|
| [`figs/fig1_mdp_mechanism_and_regret.pdf`](./results/figs/fig1_mdp_mechanism_and_regret.pdf) | **Fig. 1**：跨 12 唯一套件单因子 `2C-Self (+Naor -> +MDP)` 增益 + `24` 格与全量 `96` 格经验后悔前沿（`c_ask=1.5`）。 |
| [`figs/fig2_theory_verification.pdf`](./results/figs/fig2_theory_verification.pdf) | **Fig. 2**：四联图离线数值验证（Theorem 1/Cor. 1 全域 $Q \ge 0$、Theorem 3 容量扩展、Theorem 4 Bellman 影子价格、Proposition 5 单步后悔）。 |
| [`figs/fig3_efficiency_and_c_ask_phase.pdf`](./results/figs/fig3_efficiency_and_c_ask_phase.pdf) | **Fig. 3**：实测 SQLite `-53.7%` 至 `-57.8%` Token 节省（`Section 6`）+ 配对 `2C-Self` 的 `c_ask` 相变曲线（`Section 9F`）。 |
| [`figs/fig4_mediq_disjoint_clinical_blind.pdf`](./results/figs/fig4_mediq_disjoint_clinical_blind.pdf) | **Fig. 4**：`MediQ-Test-Disjoint` Scope-of-Practice 分流盲测 Protocols I–III（`4.331 / 3.626`）、Holm 校正比较与 Setup B（`Section 10`）。 |
| [`ijcai2027_canonical_tables.md`](./results/ijcai2027_canonical_tables.md) | **主结果总表（`Sections 0–10`）**：单一事实源（对应完整 8 网格 Table 3 LaTeX 表格见 [`ijcai2027_canonical_tables.tex`](./results/ijcai2027_canonical_tables.tex)）。 |
| [`docs/related_work_and_baseline_matrix.md`](./docs/related_work_and_baseline_matrix.md) | **相关工作能力矩阵与源码映射**：7 篇核心文献能力对照、基线资源清单、`KL-PBD`/`ACL-2026-VoI` 行级适配差异与创新性边界。 |
| [`prop5_paradox_audit.md`](./results/prop5_paradox_audit.md) | **Proposition 5B 归因与零泄漏校准消融**：8 个代表高拥塞单元逐象限归因 + `96` 格 / `20` 重拆 / `MediQ` 全量 `stratify_post_ovr` 消融。 |

---

## 匿名离线一键复现与本地全量验证（`live=0`, `¥0.00`）

```bash
# 1. 干净无网络/无密钥匿名复现（anonymized_release/）
pip install -r requirements.txt
python reproduce_ijcai2027.py --block-network --verify-hashes

# 2. 基于本地 SQLite 缓存的全量验证与导出
python -m unittest discover -s tests -v
python run_prop5_paradox_audit.py
python verify_theory_package.py
python run_deploy_self_canonical_upgrade.py
python run_attribution_and_dedup_audit.py
python run_mediq_test_disjoint_eval.py --max-budget-rmb 0.01
python generate_ijcai_tables.py
python generate_ijcai_figures.py
python export_anonymous_artifact.py
```
