# CoVoI — ACL January ARR 全量实验总归档目录 (`all_experiments`)

本目录统一汇总了 **IJCAI 2027 冻结基线实验（`00`）**、**ACL 0-API 深度离线诊断套件（`01`，Issue #34）**，以及 **ACL API 增量实验 Phase 1 + Phase 2（`02`–`06`，Issue #35）** 的全部核验报告、原始 JSON 指标与预注册数据清单，便于筛选效果最强的证据进入 8 页 ACL 正文主表、分析节与附录。

> **合规与可复现审计**
> - **冻结核心零改动**：原 IJCAI 冻结代码与轨迹均采用只读复制（`git diff --name-only` 为空）。
> - **模型白名单审计**：全部 API 实验仅调用核准三模型（`Qwen/Qwen3-8B`、`deepseek-v4.1-flash-1017`、`glm-5.3-flash`），`forbidden=[]`。
> - **全量实耗汇总（`../results/acl_calls.jsonl`）**：共 **`16,950`** 次实时调用，总费用 **`¥14.8537`**（`Qwen/Qwen3-8B`: `10,157` calls / `¥1.7832`；`deepseek-v4.1-flash-1017`: `6,265` calls / `¥10.9783`；`glm-5.3-flash`: `528` calls / `¥2.0922`）。
> - **原始轨迹与缓存位置**：大体积轨迹 JSON 与 SQLite 缓存继续保留在 `../results/trajectories/` 与 `../results/caches/`（不重复占用空间，支持离线秒级重演）。

---

## 一、快速筛选总表（按 ACL 8 页论文编排建议）

| 目录 | 实验编号与名称 | 核心回答的问题 | 数据集 / 模型 | 代表性核心指标（核验值） | 正文选放建议 | 报告入口 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `00` | **IJCAI-27 冻结主实验** | 医疗 (`MediQ`) + 法律 (`ContractNLI`) 核心三元路由优势与 `CoVoI-Full` | `MediQ (180)` + `ContractNLI (300)`；`Qwen3.5-35B → DS-V3.2` 等 | `Cap=1/3` P-I：`MediQ CoVoI-Full=3.611`；`ContractNLI CoVoI-Full=3.241`（超最佳外基线 `+0.763`） | **主表必放（Table 1/2）** | [00_ijcai2027_frozen_core/README.md](00_ijcai2027_frozen_core/README.md) |
| `01` | **`E0-1`..`E0-5` 0-API 深度诊断** | 拆解安全/误转/队列/Token；不对称风险、非平稳突发、5 模型跨底座与定性案例 | `MediQ` + `ContractNLI` + `v1/v3/Public-Tri`（0 API） | `|R-|/R+=3.0` 优势扩至 `+1.623`；4 种突发流均领先；Lazy Token 省 `54%–64%` (`2.18x–2.74x`) | **主表补充 + Fig 2/3/4 + §5** | [01_acl_0api_diagnostics/acl_0api_report.md](01_acl_0api_diagnostics/acl_0api_report.md) |
| `02` | **`E1-1` Queue-Aware CoT 基线** | **为什么不能靠 Prompt 写明队列长度 $q_t$ 让 LLM 自己做拥塞路由？** | `MediQ (180)` + `ContractNLI (300)`；`DS-v4.1-Flash` & `Qwen3-8B` | 解析率 `100%`；但 `Cap=1/3` 下 `DS-v4.1` 队列雪崩：`ContractNLI Q=17.01, U=-2.552`（落后 `CoVoI-Full` **`-5.793`**），`MediQ Q=9.26, U=+0.867`（落后 **`-2.744`**） | **主表/引言必放（最强动机实证）** | [02_e1_1_queue_cot/e1_1_queue_cot.md](02_e1_1_queue_cot/e1_1_queue_cot.md) |
| `03` | **`E1-2` ShARC 公共政策多轮分诊** | 第 3 个独立真实公开域（人类真实追问，0% 人工摩擦）跨领域泛化 | `ShARC`（tree-disjoint `60/240`，0 泄露）；`DS-v4.1` & `Qwen3-8B` | Test ASK 增益 **`+54.2%`** (`DS`) / **`+51.7%`** (`8B`)；**Setup B** `Cap=2/2 CoVoI=3.767 / Merged=3.780`、`Cap=1/3 Merged=2.407 / CoVoI=2.312`（全面优于 `KL-PBD+ -0.574`、`NetVoI+DP 2.023`、`SC-Naor 2.348`） | **主表必放（Setup B 作为第 3 域）**；Setup A 进分析/附录 | [03_e1_2_sharc/e1_2_sharc_eval.md](03_e1_2_sharc/e1_2_sharc_eval.md) |
| `06` | **`E1-5` τ-bench 零售客服政策分诊** | 第 4 个独立公开域（Agent 客服工单与政策越权边界）泛化验证 | `tau-bench Retail`（user-disjoint `60/240`，0 泄露）；`DS-v4.1` & `Qwen3-8B` | Test ASK 增益 **`+73.3%`** (`DS`) / **`+65.8%`** (`8B`)、`Q4` 召回 `100%`；**Setup B** `Cap=1/3 CoVoI=5.281` **全基线第一**（`KL-PBD+ 0.362`, `SC-Naor 5.114`, `NetVoI+DP 5.233`）；**Setup A** `shared Cap=2/2 CoVoI=7.685`（超 `KL-PBD+ 0.436` **`+7.249`**） | **主表必放（第 4 域，Setup A & B 双优！）** | [06_e1_5_taubench/e1_5_taubench_eval.md](06_e1_5_taubench/e1_5_taubench_eval.md) |
| `05` | **`E1-4-Strong` 跨家族用户风格压测（强前端）** | 脱离规则摩擦模板，由 `glm-5.3-flash` 生成 3 类自然语言风格回复，测试语义鲁棒性 | `ContractNLI` 欠明项；`glm-5.3-flash → DS-v4.1-Flash` | `cooperative Cap=1/3 CoVoI-Full=1.332`（OOF 选 `1D`）大幅领先 `KL-PBD+ 0.204` & `SC-Naor 1.054`；`verbose_hedged` 下 `CoVoI` (`3.468 / 0.027`) 远超 `SC-Naor` (`3.295 / -0.927`)；`evasive Cap=1/3 CoVoI-Merged=0.421 / CoVoI=0.291` 胜全外基线 | **核心分析节必放（§5 鲁棒性分析）** | [05_e1_4_user_personas/e1_4_strong_personas.md](05_e1_4_user_personas/e1_4_strong_personas.md) |
| `05` | **`E1-4` 跨家族用户风格压测（弱 8B 前端）** | 揭示弱 8B 模型面对冗长/回避自然语言回复时的 Stage-2 信号崩塌机制 | `ContractNLI` 欠明项；`glm-5.3-flash → Qwen3-8B` | `cooperative → verbose_hedged → evasive`：`PostAcc` 从 `52.7%` 腰斩至 `26.0%`，`FPR` 翻倍至 `13.1%`，$\eta_{\mathrm{ovr}}$ 跌至 `10.8%`；`CoVoI` 仍将队列压在 `0.63–0.84`（vs `SC-Naor 4.47–4.91`） | **分析节对比 / 附录** | [05_e1_4_user_personas/e1_4_user_personas.md](05_e1_4_user_personas/e1_4_user_personas.md) |
| `04` | **`E1-3` 小前端 `Qwen3-8B` 公开域泛化** | 测试极弱 8B 模型作为前端时的能力下界与 `CoVoI-Full` 自适应表现 | `MediQ (240)` + `ContractNLI (360)`；`Qwen3-8B → DS-V3.2` | `MediQ Cap=2/2 CoVoI-Full=3.575`（OOF 选 `1D` 第一）；`Cap=1/3` 两域 `CoVoI/Merged` 均优于 `KL-PBD+`、`NetVoI+DP`、`SC-Naor`；同时揭示极弱前端在 `shared_handoff` 下的协同局限 | **分析节（能力下界）或附录** | [04_e1_3_qwen8b_public/e1_3_qwen8b_public.md](04_e1_3_qwen8b_public/e1_3_qwen8b_public.md) |

---

## 二、各目录文件详情

### `00_ijcai2027_frozen_core/` — 冻结基线与历史核心结果（只读副本）
- [README.md](00_ijcai2027_frozen_core/README.md) / [LICENSE_AND_ATTRIBUTION.md](00_ijcai2027_frozen_core/LICENSE_AND_ATTRIBUTION.md)
- 核心评测 JSON：`paper_v2_upgrades.json`、`paper_v3_polish.json`、`contractnli_triage_eval.json`、`public_tri_metrics.json`、`preregistered_blind_eval.json`、`reviewer_hardening_suite.json`、`prop5_paradox_audit.json`、`zero_touch_holdout.json` 等。

### `01_acl_0api_diagnostics/` — Issue #34 零成本离线深度诊断（`E0-1`..`E0-5`）
- [acl_0api_report.md](01_acl_0api_diagnostics/acl_0api_report.md) / [acl_0api_suite.json](01_acl_0api_diagnostics/acl_0api_suite.json)
- 包含：12 列安全/误转/队列/Token 拆解表（`E0-1`）、风险不对称度 $|R_-|/R_+ \in \{1.0, 1.5, 2.0, 3.0\}$ 与等待惩罚 $\gamma \in \{0.4, 0.85, 1.5\}$ 敏感性扫描（`E0-2`）、4 种非平稳突发到达流重演（`E0-3`）、5 底座模型跨骨干 `CoVoI-Guard` 审计（`E0-4`）、定性案例提取（`E0-5`）。

### `02_e1_1_queue_cot/` — Issue #35 `E1-1` Queue-Aware CoT 基线
- [e1_1_queue_cot.md](02_e1_1_queue_cot/e1_1_queue_cot.md) / [e1_1_queue_cot.json](02_e1_1_queue_cot/e1_1_queue_cot.json) / [e1_1_budget.json](02_e1_1_queue_cot/e1_1_budget.json)
- 实耗 `¥3.0562`，8 条 `(Domain × Cap × Model)` 轨迹解析率全部 `100.0%`，强有力地证明显式队列 Prompt 无法替代 Bellman 影子价格。

### `03_e1_2_sharc/` — Issue #35 `E1-2` ShARC 公共政策多轮澄清
- [e1_2_sharc_eval.md](03_e1_2_sharc/e1_2_sharc_eval.md) / [e1_2_sharc_eval.json](03_e1_2_sharc/e1_2_sharc_eval.json) / [e1_2_pilot.json](03_e1_2_sharc/e1_2_pilot.json)
- 数据清单：[manifests/sharc_triage_manifest.json](manifests/sharc_triage_manifest.json)（`cal=60` / 25 trees, `test=240` / 102 trees，0 重叠、0 泄露）。

### `04_e1_3_qwen8b_public/` — Issue #35 `E1-3` `Qwen/Qwen3-8B` 公开域前端泛化
- [e1_3_qwen8b_public.md](04_e1_3_qwen8b_public/e1_3_qwen8b_public.md) / [e1_3_qwen8b_public.json](04_e1_3_qwen8b_public/e1_3_qwen8b_public.json)
- 覆盖 `MediQ-Test-Disjoint (240)` 与 `ContractNLI-Triage (360)`，实耗 `¥0.5420`，全量解析率 `100.0%`。

### `05_e1_4_user_personas/` — Issue #35 `E1-4` & `E1-4-Strong` 跨家族用户 Persona 压测
- 强前端对照（推荐主分析）：[e1_4_strong_personas.md](05_e1_4_user_personas/e1_4_strong_personas.md) / [e1_4_strong_personas.json](05_e1_4_user_personas/e1_4_strong_personas.json)
- 弱 8B 前端对照：[e1_4_user_personas.md](05_e1_4_user_personas/e1_4_user_personas.md) / [e1_4_user_personas.json](05_e1_4_user_personas/e1_4_user_personas.json)
- 均基于 `glm-5.3-flash` 生成的 `cooperative`、`verbose_hedged`、`evasive` 三类真实自然语言回复，对比展示“自然语言风格退化如何影响 Stage-2 信号以及耦合 DP 如何防止队列失控”。

### `06_e1_5_taubench/` — Issue #35 Phase 2 `E1-5` τ-bench 零售客服政策分诊
- [e1_5_taubench_eval.md](06_e1_5_taubench/e1_5_taubench_eval.md) / [e1_5_taubench_eval.json](06_e1_5_taubench/e1_5_taubench_eval.json) / [e1_5_pilot.json](06_e1_5_taubench/e1_5_pilot.json)
- 数据清单：[manifests/taubench_triage_manifest.json](manifests/taubench_triage_manifest.json)（`cal=60` / 40 users, `test=240` / 148 users，0 用户重叠、0 触发词泄露）。

---

## 三、推荐的 ACL 8 页正文“黄金组合”

如果希望 8 页正文叙事最聚焦、最强有力，建议采用以下组合：
1. **4 域主实验矩阵（Main Table）**：`MediQ`（医疗）+ `ContractNLI`（法律）+ **`ShARC`（公共政策，Setup B）** + **`τ-bench Retail`（零售客服，Setup A & B）**；并在 `MediQ` / `ContractNLI` 中直接并列 **`E1-1` Queue-Aware CoT** 形成正面动机碾压。
2. **深度机制与鲁棒性验证（Section 5 + Figs）**：
   - `E0-1`（安全/误转/Lazy Token 2.2x–2.7x 加速拆解）
   - `E0-2`（风险不对称度 $|R_-|/R_+$ 与排队惩罚 $\gamma$ 敏感性）+ `E0-3`（突发非平稳流）
   - **`E1-4-Strong` + `E1-4`（跨家族 `glm-5.3-flash` 三种用户风格对比）**：直观展示自然语言冗余/回避如何拉低 Stage-2 信号，以及强/弱前端的鲁棒性差异。
3. **能力下界与诚实局限（Section 6 / Appendix）**：`E1-3` + `E1-2 Setup A`（弱 8B 前端与小样本 2D/1D 分桶方差权衡）+ `E0-4`（5 底座跨模型 `CoVoI-Guard` 审计）+ `E0-5`（定性案例）。
