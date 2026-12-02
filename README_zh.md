# CoVoI：面向三方协作决策的队列耦合信息价值控制框架

[English](./README.md) | **简体中文**

**当前工作分支**：`acl-arr-jan` —— **ACL 1月 ARR 长文工作区**（`acl.sty` 8 页正文，Limitations/References/Appendix 不限页）。历史冻结的 **IJCAI 2027 提交版** 完整保留在只读分支 `archive/ijcai2027-submission` 与标签 `v2026-ijcai2027-final`。

**全实验总索引入口（Single Source of Truth）**：[`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)

---

## 核心框架与方法族（`CoVoI` / `CoVoI-Guard` / `CoVoI-Full`）

`CoVoI` 在实时多方分诊流中协同调度 **请求方（Requester）**、**前端大模型（Generalist）** 与 **容量受限领域专家/高阶人工官（Specialist，周期排空速率 $C/I$）**，在 `{ACT, ASK, DEFER}` 三分支动作空间中联合定价信息收益与跨期排队外部性：

- **`CoVoI`**（`2C-Self + Bellman DP`）：以 2-Call 粗充分统计量替代 5-Call 探针（懒惰部署 Token 减少 **53.7%–66.3%**），使用严格本地无泄露的 `post_missing` 自监督信号，并通过有限时域周期排空 Bellman DP 计算队列影子价格 $\Delta V(q)$。
- **`CoVoI-Guard`**：基于拥塞门控的外推（OOB）Stage-2 防御开关，检验澄清后升级精确率 $\eta_{\mathrm{ovr}}$ 是否越过饥饿阈值 $\eta^*(q)$（**Proposition 5B**）。
- **`CoVoI-Full`**：零泄露折外（OOF）`1D/2D` 粒度自适应选择 + OOB `CoVoI-Guard` 组合。

---

## 已核验 4 公开域与全量诊断实验一览

全部实验结果、清单、图表与论文选放建议已统一整理于 [`paper/acl_arr/all_experiments/`](./paper/acl_arr/all_experiments/README.md)（累计 16,950 次实调，总花销 `¥14.8537`，模型白名单审计 `forbidden=[]`）：

| 编号与目录 | 实验主题 | 核心核验结果与正文作用 |
| :--- | :--- | :--- |
| `00` [`00_ijcai2027_frozen_core/`](./paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/) | IJCAI-27 冻结主实验（医疗 `MediQ` + 法律 `ContractNLI`） | `Cap=1/3` Protocol I：`MediQ CoVoI-Full=3.611`，`ContractNLI CoVoI-Full=3.241`（超最佳外基线 `+0.763`）。 |
| `01` [`01_acl_0api_diagnostics/`](./paper/acl_arr/all_experiments/01_acl_0api_diagnostics/acl_0api_report.md) | Issue #34 0-API 深度诊断（`E0-1`..`E0-5`） | 安全/误转/Lazy Token (`2.18x–2.74x`) 拆解；风险不对称 (`|R-|/R+=3.0` 胜出 `+1.623`)；4 种突发到达流全胜；5 底座 `CoVoI-Guard` 审计。 |
| `02` [`02_e1_1_queue_cot/`](./paper/acl_arr/all_experiments/02_e1_1_queue_cot/e1_1_queue_cot.md) | `E1-1` Queue-Aware CoT 基线对比 | 解析率 `100%`，但拥塞 `Cap=1/3` 下显式队列 Prompt 仍导致 `DS-v4.1` 队列雪崩（`ContractNLI Q=17.01, U=-2.552`；`MediQ Q=9.26, U=+0.867`），正面印证 Bellman 影子定价不可替代。 |
| `03` [`03_e1_2_sharc/`](./paper/acl_arr/all_experiments/03_e1_2_sharc/e1_2_sharc_eval.md) | `E1-2` **ShARC** 公共政策多轮澄清（第 3 公开域，`60/240`） | 人类真实澄清带来 **`+54.2%`** (`DS`) / **`+51.7%`** (`8B`) 增益；Setup B 三协议稳居前列（`Cap=2/2 3.767/3.780`；`Cap=1/3 2.312/2.407` vs `KL-PBD+ -0.574`）。 |
| `04` [`04_e1_3_qwen8b_public/`](./paper/acl_arr/all_experiments/04_e1_3_qwen8b_public/e1_3_qwen8b_public.md) | `E1-3` 弱小前端 `Qwen/Qwen3-8B → DS-V3.2` | 600 条全量解析 `100%`；`MediQ Cap=2/2` `CoVoI-Full=3.575` 第一名，并刻画极弱前端在拥塞下的下界与 `1D` 抗方差价值。 |
| `05` [`05_e1_4_user_personas/`](./paper/acl_arr/all_experiments/05_e1_4_user_personas/e1_4_strong_personas.md) | `E1-4` & `E1-4-Strong` 跨家族 3 风格用户压测 | 由 `glm-5.3-flash` 生成 `cooperative / verbose_hedged / evasive` 回复；强/弱前端一致刻画冗长委婉与回避对 Stage-2 的冲击，且 `CoVoI-Full` 在 `DS cooperative Cap=1/3` 达 `1.332`（超 `KL-PBD+ 0.204`、`SC-Naor 1.054`）。 |
| `06` [`06_e1_5_taubench/`](./paper/acl_arr/all_experiments/06_e1_5_taubench/e1_5_taubench_eval.md) | `E1-5` **τ-bench Retail** 零售客服分诊（第 4 公开域，`60/240`） | ASK 增益 `+73.3%` (`DS`) / `+65.8%` (`8B`)、`Q4` 召回 `100%`；Setup B `Cap=1/3` `CoVoI=5.281` 全基线第一；Setup A `shared Cap=2/2` `CoVoI=7.685`（超 `KL-PBD+ 0.436` 达 **`+7.249`**）。 |

---

## 仓库核心导航

- **ACL 论文写作与出图工作区**：[`paper/acl_arr/README.md`](./paper/acl_arr/README.md)
- **全部实验汇总与选表建议**：[`paper/acl_arr/all_experiments/README.md`](./paper/acl_arr/all_experiments/README.md)
- **形式化定理与术语表**：[`docs/theory/ijcai2027_three_theorem_proofs.md`](./docs/theory/ijcai2027_three_theorem_proofs.md)、[`GLOSSARY.md`](./GLOSSARY.md)、[`docs/related_work_and_baseline_matrix.md`](./docs/related_work_and_baseline_matrix.md)
- **离线运行单元测试与图表重生成**：
  ```bash
  pytest tests/
  python paper/acl_arr/run_acl_0api_suite.py
  python paper/acl_arr/generate_acl_0api_assets.py
  ```
