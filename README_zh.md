# CoVoI：面向三方协作决策的队列耦合信息价值控制框架

[English](./README.md) | **简体中文**

**当前工作分支**：`acl-arr-jan` —— **ACL 1月 ARR 长文工作区**（`acl.sty` 8 页正文，Limitations/References/Appendix 不限页）。历史冻结的 **IJCAI 2027 提交版** 完整保留在只读分支 `archive/ijcai2027-submission` 与标签 `v2026-ijcai2027-final`。

**全实验总索引入口（Single Source of Truth）**：[`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)

---

## 统一主方法 `CoVoI` 框架（全链路无 Oracle 部署）

`CoVoI` 在实时多方分诊流中协同调度 **请求方（Requester）**、**前端大模型（Generalist）** 与 **容量受限领域专家/高阶人工官（Specialist，周期排空速率 $C/I$）**，在 `{ACT, ASK, DEFER}` 三分支动作空间中联合定价信息收益与跨期排队外部性。

当前仓库采用 **单一统一主方法 `CoVoI`**（规范实现位于 [`paper/acl_arr/covoi_unified.py`](./paper/acl_arr/covoi_unified.py)，全程 **0 额外 API 调用 / `¥0.00`**），整合四大机制：
- **`2C-Self` 粗充分统计量诊断**：以 2-Call 探针替代 5-Call 探针（懒惰部署 Token 减少 **2.18x–2.70x**），并使用严格本地无泄露的 `post_missing` 自监督信号。
- **层级经验贝叶斯校准（HEB, $\kappa=8.0$）**：将 2D 桶 `(obs_missing, obs_pot_ovr)` 校准概率按权重 $w_b = n_b / (n_b + \kappa)$ 平滑收缩至父级 1D `(obs_missing or obs_pot_ovr, False)` 估计，在不依赖折外交叉验证的情况下消除小样本方差。
- **在线延迟反馈 Proposition 5B 软门控**（`lam=0.90, alpha0=2.0, beta0=1.0, min_obs=4`）：仅在拥塞流（$C/I < 1$）且严格在专家队列真实排空的 `ready_step` 更新折扣 Beta 后验 $\hat{\eta}_{\mathrm{ovr}}(t)$，并将 Stage-2 置信度软收缩至 $p_{\mathrm{ovr}}^{\mathrm{eff}} = \hat{\eta}_{\mathrm{ovr}} p_{\mathrm{ovr}} + (1 - \hat{\eta}_{\mathrm{ovr}}) p_{\mathrm{clear}}$。
- **在线零延迟局部分支追踪**（`pi_lam=0.94, w=8.0`）+ **有限时域周期排空 Bellman DP**：基于本地已执行 `ASK` 的自监督结果实时追踪 `(p_res, p_ovra, p_no)`，并通过 $\Delta V(q)$ 定价排队外部性。

在 **20-cell 全量跨场景评测**（4 公开域 + 3 跨家族 Persona + 4 高误报压力集）中，统一 **`CoVoI`** 取得最高均值（`3.515` vs 消融前 `3.329`），并将相对最佳外部基线的最坏遗憾压低 **5 倍以上**（`0.144` vs `0.774`）。

---

## 已核验 4 公开域与全量诊断实验一览

全部实验结果、清单、图表与论文选放建议已统一整理于 [`paper/acl_arr/all_experiments/`](./paper/acl_arr/all_experiments/README.md)（累计 16,950 次实调，总花销 `¥14.8537`，模型白名单审计 `forbidden=[]`）：

| 编号与目录 | 实验主题 | 核心核验结果（统一 `CoVoI`） |
| :--- | :--- | :--- |
| `01` [`01_acl_0api_diagnostics/`](./paper/acl_arr/all_experiments/01_acl_0api_diagnostics/acl_0api_report.md) | `E0-1`..`E0-5` 深度诊断 + 20-cell 组件消融与 $\kappa$ 扫描 | `Cap=1/3` P-I：`ContractNLI CoVoI=2.947`（胜全基线，`Miss% 47.3%→22.3%`，`Waste% 22.0%→8.0%`，Lazy Token `2.18x` 加速）；`MediQ CoVoI=3.548`（`2.70x` 加速）；4 种突发到达流全胜；20-cell 均值 `3.515`、最坏遗憾 `0.144`。 |
| `02` [`02_e1_1_queue_cot/`](./paper/acl_arr/all_experiments/02_e1_1_queue_cot/e1_1_queue_cot.md) | `E1-1` Queue-Aware CoT 基线对比 | 解析率 `100%`，但拥塞 `Cap=1/3` 下显式队列 Prompt 仍导致 `DS-v4.1` 队列雪崩（`ContractNLI Q=17.01, U=-2.552` vs `CoVoI +2.947`；`MediQ Q=9.26, U=+0.867` vs `+3.548`）。 |
| `03` [`03_e1_2_sharc/`](./paper/acl_arr/all_experiments/03_e1_2_sharc/e1_2_sharc_eval.md) | `E1-2` **ShARC** 公共政策多轮澄清（第 3 公开域，`60/240`） | 人类真实澄清带来 **`+54.2%`** (`DS`) / **`+51.7%`** (`8B`) 增益；Setup B 三协议领先（`Cap=2/2 CoVoI=3.762` 第一名；`Cap=1/3 CoVoI=2.290` vs `KL-PBD+ -0.574`）。 |
| `04` [`04_e1_3_qwen8b_public/`](./paper/acl_arr/all_experiments/04_e1_3_qwen8b_public/e1_3_qwen8b_public.md) | `E1-3` 弱小前端 `Qwen/Qwen3-8B → DS-V3.2` | 600 条全量解析 `100%`；`MediQ Cap=2/2` `CoVoI=3.575` 第一名（`rework Cap=2/2 2.825` 同第一）；`ContractNLI Cap=1/3 -0.849` 优于 `KL-PBD+ -0.894`、`SC-Naor -1.364`。 |
| `05` [`05_e1_4_user_personas/`](./paper/acl_arr/all_experiments/05_e1_4_user_personas/e1_4_strong_personas.md) | `E1-4` & `E1-4-Strong` 跨家族 3 风格用户压测 | `glm-5.3-flash` 生成 `cooperative / verbose_hedged / evasive`；强前端 `Cap=1/3` 全面大胜外基线：**`cooperative CoVoI=2.038`**（超 `JG+DP 1.578` 达 `+0.460`）、**`evasive CoVoI=0.727`**（超 `JG+DP 0.368` 达 `+0.359`）、`verbose_hedged Cap=2/2 3.542 / 1/3 0.060`（超 `SC-Naor -0.927`）。 |
| `06` [`06_e1_5_taubench/`](./paper/acl_arr/all_experiments/06_e1_5_taubench/e1_5_taubench_eval.md) | `E1-5` **τ-bench Retail** 零售客服分诊（第 4 公开域，`60/240`） | ASK 增益 `+73.3%` (`DS`) / `+65.8%` (`8B`)、`Q4` 召回 `100%`；Setup B `Cap=1/3 CoVoI=5.461` **全基线第一**（超 `Cascade+DP 5.281`、`KL-PBD+ 0.362`）；Setup A `shared Cap=2/2 CoVoI=7.685`（超 `KL-PBD+ 0.436` 达 `+7.249`）。 |
| `00` [`00_ijcai2027_frozen_core/`](./paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/README.md) | 历史只读 IJCAI 冻结轨迹与理论副本 | 保留只读上游 `Qwen3.5-35B`/`DeepSeek-V3.2` 轨迹、`Prop. 5B` 理论曲线与静态对照基线。 |

---

## 仓库核心导航

- **ACL 论文写作与出图工作区**：[`paper/acl_arr/README.md`](./paper/acl_arr/README.md)
- **全部实验汇总与选表建议**：[`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)
- **形式化定理与术语表**：[`docs/theory/ijcai2027_three_theorem_proofs.md`](./docs/theory/ijcai2027_three_theorem_proofs.md)、[`GLOSSARY.md`](./GLOSSARY.md)、[`docs/related_work_and_baseline_matrix.md`](./docs/related_work_and_baseline_matrix.md)
- **离线运行统一 `CoVoI` 校验测试与图表重生成（0 API、`¥0.00`）**（注：根目录旧 `tests/` 面向分支 `archive/ijcai2027-submission` 上的历史快照）：
  ```bash
  pytest paper/acl_arr/test_covoi_unified.py
  python paper/acl_arr/run_acl_0api_suite.py
  python paper/acl_arr/run_covoi_ablation_suite.py
  python paper/acl_arr/generate_acl_0api_assets.py
  ```
