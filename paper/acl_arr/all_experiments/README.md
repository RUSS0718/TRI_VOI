# CoVoI — ACL January ARR 全量实验总归档目录 (`all_experiments`)

本目录统一汇总了 **ACL 0-API 深度诊断与 20-cell 消融套件（`01`，Issue #34 + HEB/Online 消融）**、**ACL API 增量实验 Phase 1 + Phase 2（`02`–`06`，Issue #35）**，以及历史只读 **IJCAI 2027 冻结底层轨迹与理论曲线（`00`）**。所有主实验与分析节均已全面切换为单一统一方法 **`CoVoI`**（HEB $\kappa=8.0$ 校准 + 在线延迟反馈 Prop. 5B 软门控 + 在线零延迟自监督分支 $\pi$ + 周期排空 Bellman DP），**全程 0 额外 API 调用（`¥0.00`）**。

> **合规与可复现审计**
> - **冻结核心零改动**：原冻结引擎与轨迹零修改（`controller.py` / `external_baselines.py` / `anonymized_release/` 均保持只读）。
> - **模型白名单审计**：全部 API 实验仅调用核准三模型（`Qwen/Qwen3-8B`、`deepseek-v4.1-flash-1017`、`glm-5.3-flash`），`forbidden=[]`。
> - **全量实耗汇总（`../results/acl_calls.jsonl`）**：共 **`16,950`** 次实时调用，总费用 **`¥14.8537`**（`Qwen/Qwen3-8B`: `10,157` calls / `¥1.7832`；`deepseek-v4.1-flash-1017`: `6,265` calls / `¥10.9783`；`glm-5.3-flash`: `528` calls / `¥2.0922`）。
> - **规范代码入口**：[`../covoi_unified.py`](../covoi_unified.py) 与 [`../run_covoi_ablation_suite.py`](../run_covoi_ablation_suite.py)；大体积轨迹继续保存在 `../results/trajectories/`。

---

## 一、快速筛选总表（按 ACL 8 页论文编排建议）

| 目录 | 实验编号与名称 | 核心回答的问题 | 数据集 / 模型 | 代表性核心指标（统一 `CoVoI` 核验值） | 正文选放建议 | 报告入口 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01` | **`E0-1`..`E0-5` + 20-Cell 消融与 $\kappa$** | 四大公开域与高误报流下的安全/Token 拆解、突发到达流、组件消融与 $N_{\mathrm{cal}}$ 缩放 | `MediQ` + `ContractNLI` + `ShARC` + `τ-bench` + `Personas` + `v1/v3/Public-Tri`（0 API） | `Cap=1/3` P-I：`ContractNLI CoVoI=2.947`（胜全基线，`Miss% 47.3%→22.3%`，`Waste% 22.0%→8.0%`，`2.18x` 加速）；`MediQ CoVoI=3.548`（`2.70x` 加速）；20-cell 均值 `3.515`（最坏遗憾 `0.144` vs 消融前 `0.774`）；$\kappa \in [4,16]$ 稳居 `3.499–3.535` | **主表 + Fig 3/4 + §5** | [acl_0api_report.md](01_acl_0api_diagnostics/acl_0api_report.md) / [covoi_ablation_and_kappa.md](01_acl_0api_diagnostics/covoi_ablation_and_kappa.md) |
| `02` | **`E1-1` Queue-Aware CoT 基线** | **为什么不能靠 Prompt 写明队列长度 $q_t$ 让 LLM 自己做拥塞路由？** | `MediQ (180)` + `ContractNLI (300)`；`DS-v4.1-Flash` & `Qwen3-8B` | 解析率 `100%`；但 `Cap=1/3` 下 `DS-v4.1` 队列雪崩：`ContractNLI Q=17.01, U=-2.552`（落后 `CoVoI` **`-5.499`**），`MediQ Q=9.26, U=+0.867`（落后 **`-2.681`**） | **主表/引言必放（最强动机实证）** | [e1_1_queue_cot.md](02_e1_1_queue_cot/e1_1_queue_cot.md) |
| `03` | **`E1-2` ShARC 公共政策多轮分诊** | 第 3 个独立真实公开域（人类真实追问，0% 人工摩擦）跨领域泛化 | `ShARC`（tree-disjoint `60/240`，0 泄露）；`DS-v4.1` & `Qwen3-8B` | Test ASK 增益 **`+54.2%`** (`DS`) / **`+51.7%`** (`8B`)；**Setup B** `Cap=2/2 CoVoI=3.762`（全基线第一，`JG+DP 3.631`）、`Cap=1/3 CoVoI=2.290`（`Q=0.91` vs `KL-PBD+ -0.574`、`NetVoI+DP 2.023`、`Cascade+DP 2.277`） | **主表必放（Setup B 作为第 3 域）**；Setup A 进分析/附录 | [e1_2_sharc_eval.md](03_e1_2_sharc/e1_2_sharc_eval.md) |
| `06` | **`E1-5` τ-bench 零售客服政策分诊** | 第 4 个独立公开域（Agent 客服工单与政策越权边界）泛化验证 | `tau-bench Retail`（user-disjoint `60/240`，0 泄露）；`DS-v4.1` & `Qwen3-8B` | Test ASK 增益 **`+73.3%`** (`DS`) / **`+65.8%`** (`8B`)、`Q4` 召回 `100%`；**Setup B** `Cap=1/3 CoVoI=5.461` **全基线第一**（超 `Cascade+DP 5.281`、`NetVoI+DP 5.233`、`SC-Naor 5.114`、`KL-PBD+ 0.362`）；**Setup A** `shared Cap=2/2 CoVoI=7.685`（超 `KL-PBD+ 0.436` 达 `+7.249`） | **主表必放（第 4 域，Setup A & B 双优！）** | [e1_5_taubench_eval.md](06_e1_5_taubench/e1_5_taubench_eval.md) |
| `05` | **`E1-4-Strong` 跨家族用户风格压测（强前端）** | 脱离规则摩擦模板，由 `glm-5.3-flash` 生成 3 类自然语言风格回复，测试语义与在线自适应鲁棒性 | `ContractNLI` 欠明项；`glm-5.3-flash → DS-v4.1-Flash` | `Cap=1/3` 全面领先：`cooperative CoVoI=2.038`（超 `JG+DP 1.578` 达 **`+0.460`**，`SC-Naor 1.054`）；`evasive CoVoI=0.727`（超 `JG+DP 0.368` 达 **`+0.359`**，`Cap=2/2 3.554` 第一）；`verbose_hedged` `3.542 / 0.060`（超 `SC-Naor -0.927`） | **核心分析节必放（§5 鲁棒性与在线软门控增益）** | [e1_4_strong_personas.md](05_e1_4_user_personas/e1_4_strong_personas.md) |
| `05` | **`E1-4` 跨家族用户风格压测（弱 8B 前端）** | 揭示弱 8B 模型面对冗长/回避自然语言回复时的 Stage-2 信号崩塌机制 | `ContractNLI` 欠明项；`glm-5.3-flash → Qwen3-8B` | `cooperative → verbose_hedged → evasive`：`PostAcc` 从 `52.7%` 腰斩至 `26.0%`，`FPR` 翻倍至 `13.1%`，$\eta_{\mathrm{ovr}}$ 跌至 `10.8%`；`CoVoI` 仍将队列压在 `0.43–0.70`（vs `SC-Naor 4.47–4.91`） | **分析节对比 / 附录** | [e1_4_user_personas.md](05_e1_4_user_personas/e1_4_user_personas.md) |
| `04` | **`E1-3` 小前端 `Qwen3-8B` 公开域泛化** | 测试极弱 8B 模型作为前端时的能力下界与 HEB 自适应表现 | `MediQ (240)` + `ContractNLI (360)`；`Qwen3-8B → DS-V3.2` | `MediQ Cap=2/2 CoVoI=3.575`（`rework Cap=2/2 2.825` 均第一名）；`ContractNLI Cap=2/2 4.442`、`Cap=1/3 -0.849`（优于 `KL-PBD+ -0.894`、`SC-Naor -1.364`）；刻画极弱前端在 `shared_handoff` 下的下界 | **分析节（能力下界）或附录** | [e1_3_qwen8b_public.md](04_e1_3_qwen8b_public/e1_3_qwen8b_public.md) |
| `09` | **Plan B 顶会基线 1:1 复现升级 (`09_top_venue_1to1_baselines`, Issue #39)** | 同 Backbone 下诚实 1:1 复现顶会竞争者 (`L2D-Surrogate` ICML'20, `IntentSim` NAACL'25, `ACL-2026-VoI` Best-of-3 ACL'26, 盲测 `Queue-Aware CoT`) + T3 重仿真检验 | `Blind Setup B/A` + `Public-4 Qwen3-8B` | 解析率 `>=95%`；永久移除 `ADEPT/DREAM` 启发式挂名；冻结核心零改动 | **主表升级 & §4.2 基线声称规范** | [top_venue_1to1_benchmark.md](09_top_venue_1to1_baselines/top_venue_1to1_benchmark.md) / [PAPER_CLAIMS_ALIGNMENT.md](09_top_venue_1to1_baselines/PAPER_CLAIMS_ALIGNMENT.md) |
| `08` | **T1–T7 严格方法学审计与重仿真统计 (`08_acl_rigor_t1_t6`)** | 预锁定校准预测 (`Prop 5B`)、自洽 `Stage-2 OFF`、保留队列依赖的等权宏平均重仿真自助法及 `T4–T6` 前沿不确定性 | `Public-4` + `Blind` (`72 smoke / 204 cal / 424 test [322 clusters]`) | **T1**：独立 `ShARC/TauBench_Blind` Clean-Cal 方向预测 **`74.0%`**（Decisive **`80.0%`**, vs 队列盲测 `42.0%`）；**T3**：`Public-4` 全 5 基线 $p_{\mathrm{Holm}}\le 0.026$，Setup A `All 3 Caps` 胜 4 基线，Setup B 均值正向但 CI 跨零；**T6**：`AU-SEF` 相对 `Casc+OwnDP` `+0.71 [-0.82,+1.54]`，通过 `-1.5 pp` 非劣效 ($p_{\mathrm{NI}}=0.010$) | **主表统计、Fig 3/4 与独立声明边界基准** | [08/EVIDENCE_AUDIT.md](08_acl_rigor_t1_t6/EVIDENCE_AUDIT.md) / [t3_resim_bootstrap.md](08_acl_rigor_t1_t6/t3_resim_bootstrap.md) |
| `07` | **Issue #38 核心增强套件 (`Exp 1–4`)** | 同源 DP 因子归因 (`3×2` Pure Core vs Ctrl Full)、三决策前沿（升级 Fig 3）、Prop. 5B 2D 相变干预及冻结 SHA-256 实体零重叠盲测 (`Setup A/B`) | `MediQ` / `ContractNLI` / `ShARC` / `τ-bench` + 628 全新盲测实体（`204 cal / 424 test`） | **Exp 1**：Pure Core `2/2: 4.662`, `1/3: 3.462`, Ctrl Full `1/5: 2.064`；**Exp 2**：全 6 容量 (`1/1..1/5`) 均第 1，共同区间 AU-SEF `82.21%` 第 1；**Exp 3**：`ContractNLI 1/3` 在 `77.4%` 反转（局部理论 `82.9%`），Guard 兜底 `+1.92`；**Exp 4**：Setup B `3.189` (`Mean Regret 0.088`), Setup A `2.501`（重仿真口径见 `08`） | **历史存档与对照基准** | [EVIDENCE_AUDIT.md](07_acl_reinforcement/EVIDENCE_AUDIT.md) / [exp4_blind_holdout.md](07_acl_reinforcement/exp4_blind_holdout.md) |
| `00` | **历史只读 IJCAI 冻结快照** | 保留上游 `Qwen3.5-35B`/`DS-V3.2` 冻结轨迹与 Prop. 5B 理论验证数据（非当前 ACL 口径） | `MediQ` / `ContractNLI` / `v1`–`v3` 冻结副本 | 仅作上游冻结输入与 `Prop. 5B` 理论曲线数据源；ACL 主表与分析统一使用 `01` 刷新后的统一 `CoVoI` 指标 | **仅作只读数据源** | [00_ijcai2027_frozen_core/README.md](00_ijcai2027_frozen_core/README.md) |

---

## 二、20-Cell 组件消融与 $\kappa$ 敏感性核心摘要（详见 `01/covoi_ablation_and_kappa.md`）

| 消融配置 | 20-Cell Mean $U\uparrow$ | Wins vs Best Ext | Mean $\Delta$Ext$\uparrow$ | Worst Regret$\downarrow$ |
| --- | ---: | ---: | ---: | ---: |
| **`CoVoI`（统一主方法, $\kappa=8$）** | **3.515** | 9/20 | **+0.051** | **0.144** |
| `w/o HEB` (Raw 2D) | 3.468 | 11/20 | +0.004 | 0.380 |
| `w/o Online Prop. 5B Guard` | 3.407 | 7/20 | -0.057 | 0.529 |
| `w/o Online Self-Branch Pi` | 3.497 | 9/20 | +0.033 | 0.232 |
| `w/o Online & HEB` | 3.329 | 5/20 | -0.136 | 0.774 |

- **$\kappa$ 平滑稳定性**：$\kappa \in \{2, 4, 8, 16, 32\}$ 对应 20-cell 均值分别为 `3.470 / 3.499 / 3.515 / 3.535 / 3.517`，在 $\kappa \in [4, 16]$ 区间全面优于所有消融变体。

---

## 三、推荐的 ACL 8 页正文“黄金组合”

1. **4 域主实验矩阵（Main Table）**：`MediQ`（医疗 `Cap=2/2: 4.246, Cap=1/3: 3.548`）+ `ContractNLI`（法律 `Cap=2/2: 4.452, Cap=1/3: 2.947`）+ **`ShARC`（公共政策 Setup B: `3.762 / 2.290`）** + **`τ-bench Retail`（零售客服 Setup A & B: `5.919 / 5.461`）**；并列 **`E1-1` Queue-Aware CoT**（`ContractNLI Q=17.01, U=-2.552`）形成正面动机对比。
2. **深度机制、消融与鲁棒性验证（Section 5 + Fig 3 & Fig 4）**：
   - `E0-1`（安全/误转/Lazy Token `2.18x–2.70x` 加速拆解）与 `E0-2`/`E0-3`（$|R_-|/R_+$、$c_{\mathrm{ask}}$ 与 4 种非平稳突发流）；
   - **`covoi_ablation_and_kappa`**（20-cell 组件消融 + $\kappa \in [2,32]$ + $N_{\mathrm{cal}} \in [20,60]$ 缩放）；
   - **`E1-4-Strong` + `E1-4`**（`glm-5.3-flash` 三风格用户压测，统一 `CoVoI` 在 `cooperative / evasive` 拥塞下净胜所有外部基线 `+0.460` / `+0.359`）。
3. **能力下界与诚实局限（Section 6 / Appendix）**：`E1-3` + `E1-2 Setup A`（弱 8B 前端能力下界）、`E0-4`（5 底座高误报流增益 `+0.241..+0.698`）、`E0-5`（Verbatim 定性案例）。
