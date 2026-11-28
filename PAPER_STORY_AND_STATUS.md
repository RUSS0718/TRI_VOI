# IJCAI 2027 Paper Story, Contribution Positioning & Verification Ledger

**Primary Target**: IJCAI 2027  
**Unified Primary Method**: **`Tri-VoI-MDP` (`Deploy-Self`, 100% Zero-Oracle)**  
**Single Source of Truth**: [results/ijcai2027_canonical_tables.md](results/ijcai2027_canonical_tables.md), [docs/theory/ijcai2027_three_theorem_proofs.md](docs/theory/ijcai2027_three_theorem_proofs.md), [docs/related_work_and_baseline_matrix.md](docs/related_work_and_baseline_matrix.md), and [results/prop5_paradox_audit.md](results/prop5_paradox_audit.md)

> **Ethics & Simulation Scope Disclaimer**: All MediQ-derived experiments (`Public-Tri`, `MediQ-Holdout`, `MediQ-Test-Disjoint`) evaluate a **scope-of-practice / regulatory governance triage benchmark adapted from MediQ** (Li et al., NeurIPS 2024, `stellalisy/mediQ`, `CC-BY-4.0`) with simulated specialist queues, arrival streams, and decision-utility parameters. They involve zero real patient interventions and zero human-subject experiments.

---

## 1. 核心定位与 1-to-1 定理映射（为什么统一为 `Tri-VoI-MDP`）

为消除早期“方法命名分裂（`L2D` vs `MDP`）”、“Oracle 信号泄露”及文档过拟合宣称，当前 `main` 分支已与历史阶段彻底切割（只读归档分支 `archive/v1-tri-voi-l2d`、`archive/v2-mdp-oracle-diag`、`archive/full-history-snapshot`），叙事严格限定为**有机器核验支撑的精确结论**：

| 版本 / 标签 | 探测预算 | 澄清后信息信号 | 队列定价机制 | 在论文中的正式角色与精确理论依据 |
|:---|:---|:---|:---|:---|
| **`Tri-VoI-L2D`** | 5-Call | 5-call 观测信号 | 静态 Naor 阈值 | **前代基线（Theorems 1–3）**：确立三分支 EVOI 分段结构（Thm 1）、全非负域 $Q\ge 0$ 返工位移（Cor 1）、经验贝叶斯校准界（Thm 2 & Cor 2）及条件独立假设下 $\Pi_{\text{acc}}$ 吞吐容量存在性（Thm 3）；在 `v1-Clean / Qwen3.5` 冻结复现 `[5.220, 5.142, 3.792]`。 |
| **`Tri-VoI-MDP`** (`Deploy-Self`) | **2-Call 粗充分统计量** | **严格本地 LLM `post_missing`**（仅回退至 `obs_missing`，零访问 `oracle_revealed`） | **有限时域周期排空 Bellman DP 影子价格** ($\Delta V(q)$) | **本文唯一主方法（Theorem 4 & Propositions 5–5B）**：Thm 4 给出理想单池有界周期排空 Bellman 最优性与 4 分支饱和阈值（并在 Scope Audit 中量化在线截断及 `multi_pool` 近似误差）；Prop 5 刻画配对 `2C-Self` 单步后悔；Prop 5B 刻画高拥塞 Stage-2 误诊阈值 $\eta^*(q)$。 |
| `MDP (Oracle-NoInfo Diag)` | 2-Call | 读取模拟器 `not oracle_revealed` | Bellman DP | **仅限消融诊断列（Sections 9A/9B/10）**：用于量化模拟器信息边界，不作为任何主结论性能声明。 |

---

## 2. 论文三大核心贡献与硬核证据（100% 源自 Sections 0–10 与 Prop. 5B 审计）

我们**不**主张 `Tri-VoI-MDP` 在每一个孤立单格（single cell）上都碾压配对的 `2C-Self Base+MDP` 基线，也不宣称 Proposition 5 证明了分布无关的理论 minimax 界；相反，我们以**同信息结构单因子机制归因 + 全量 96 格经验最坏后悔压制 + Prop. 5B 机制自洽闭环 + 跨器官范围分流盲测**构筑审稿级证据链：

### 贡献一：三方信息获取中的动态 Bellman 拥塞定价机制（Theorem 4 + Section 0A + Fig. 1a / Fig. 2c）
- **理论**：Theorem 4 在严格限定范围（已知转移参数、单专家服务池、有限时域周期排空、`γ > 0`，四分支澄清后饱和阈值 $Q_{\max}^{\text{defer}}$）证明了最优放弃单调阈值结构与双边耦合上界 $0 \le \Delta V \le \gamma(h-1)$，同时通过独立精确 DP（`q_max=80, H=N-1-t`）与 2-Pool 联合 DP 如实量化在线近似误差（`Cap=2/2` MAE `0.0028`，`Cap=1/3` MAE `1.542`、效用差 `-0.318`、同态动作一致率 `94.99%`）。
- **严格单因子机制消融（Section 0A，高拥塞 `Cap=1/3, c=1.5`，12 个去重唯一套件，同为 `2C-Self: +Naor -> +MDP`）**：
  - `Tri-VoI (2C-Self)`：**12/12** 全正增益（`min=+0.030, median=+0.351, mean=+0.362, max=+0.613`）
  - `Calibrated-Cascade (2C-Self)`：**12/12** 全正增益（`mean=+0.321`）
  - `Joint-Greedy (2C-Self)`：**11/12** 正增益（`mean=+0.336`）
  - `ACL+FD (2C-Self)`：**11/12** 正增益（`mean=+0.349`）
  - 独立端到端包升级（`Tri-VoI-L2D 5C+Naor -> Tri-VoI-MDP 2C-Self+MDP`）：**11/12** 正增益（`mean=+0.355`）。

### 贡献二：低开销（2-Call）条件下的跨场景最坏后悔压制与等预算对比（Sections 0B, 3, 6, 9H + Fig. 1b / Fig. 3）
- **全链路 Token 账本与双口径节能（Section 6 / Fig. 3a）**：
  - 同口径 `Eager -> Eager`（预先执行 `diag_init + greedy_act`）：全科实测 SQLite Token 减少 **53.7%–57.8%**（如 `v1-Clean / Qwen3.5`：`4952 -> 2111`；`v2 / Qwen3.5`：`4967 -> 2097`）。
  - 部署态 `Lazy -> Lazy`（仅在 Stage-1 选择 `ACT` 时调用 `greedy_act`）：从 `3739–4316` 降至 **`1380–1499`**（减少 **62.5%–66.3%**）。注：离线实验全量采集共消耗总 Token（如 `v1-Clean / Qwen3.5` `2,258,227`、`MediQ-Test-Disjoint` `2,066,385`）与在缓存回放的边际推理 Token 在表中严格分列。
- **配对 2-Call `KL-PBD+ (Warm, 2C)` 对比（Sections 6, 9H, 10）**：
  - 由于 `KL-PBD+ (Warm, 2C)` 选择性延迟反馈需要在 `DEFER` 完成时核对 `greedy_ans` 正确性，其无法懒惰跳过 `greedy_act`（`1701–1897` vs `Tri-VoI-MDP Lazy 1380–1499`）。
  - 在 `12 唯一套件 × 2 容量 (c_ask=1.5)` 的 **24 个单元格**中，`Tri-VoI-MDP` 在 **21/24** 个单元格优于配对 `KL-PBD+ (Warm, 2C)`（在 `Public-Tri Cap=1/3` 领先 `+1.162` 至 `+1.285`，在 `v3/DeepSeek Cap=1/3` 领先 `+2.204`）。
- **全量去重 24 格与 96 格经验后悔前沿（Section 0B / Fig. 1b）**：
  - 在 **24 个严格配对 `2C-Self` 单元**中，`Tri-VoI-MDP` 取得最高均值 **3.711**、最多胜场（`Shared-DP` **13/24**，`OwnDP` **12/24**）与最低平均后悔（**0.094** / **0.088**）。
  - 在 **全量 96 格 `c_ask` 扫频**中，`Tri-VoI-MDP` 保持最高均值（**3.467**）、最多胜场（**43/96** Shared-DP；**44/96** OwnDP）、最低平均后悔（**0.125** / **0.121**）与最小最坏经验后悔 **0.718**（约 `JG+MDP` **1.685** 的 `0.43×`、`CC+MDP` **1.549** 的 `0.46×`、`ACL+FD+MDP` **1.171** 的 `0.61×`）。
  - 在 **全部 8 张 56 格 2D 灵敏度包络（`Table 3`）**中，`Tri-VoI-MDP` 在 **5/8** 个网格取得最高均值、在 **6/8** 个网格取得最低最坏后悔。
- **Proposition 5B 解释了为什么单一高拥塞格会反转（8/8 归因吻合）**：当 `Cap=1/3` 推高排队积占代价 $\Delta V_{\text{starve}}$ 时，Stage-2 `post_ovr_conf` 所需的最小精确率 $\eta^*(q)$ 严格升高；在 `v3/DeepSeek`、`Public-Tri` 上因精确率（`0.400–0.486`）低于 $\eta^*(q)$（`0.557–0.708`）导致 `Q3` 挤占反转，Proposition 5B 在 8 个代表单元上实现 **8/8** 精确阈值判别。

### 贡献三：前瞻预注册跨器官 Scope-of-Practice Triage 盲测与多协议真实 LLM 专家（Sections 8 & 10 + Fig. 4）
- **`MediQ-Test-Disjoint`（唯一前瞻预注册盲测 `prereg-mediq-test-disjoint`，`N_cal=60, N_test=180`，`PY_DIFF_LEN=0`，`Unparsed=0`，花费 `¥3.55`）**：
  在 Setup A（`Qwen3.5-35B-A3B -> DeepSeek-V3.2` 确定性真实专家，`n_seeds=1` + `30` 流顺序置换）的三种显式专家协议下：
  - **Protocol I (`independent_clarify`)**：`Cap=2, c=1.5` 达 **4.331**（`#1`，`81.7% / 86.6%`，全科 `1804` eager / `1290` lazy + 真实专家 `339` = **`2142` 总 Token**）；`Cap=1/3, c=1.5` 达 **3.626**（`Tri-action #1`，vs `L2D` `+0.700`, **Holm `p=0.0060`**；`c=3.0` 时 `+0.806`, **Holm `p=0.0020`**，全局 28 检验 Holm `p=0.0187`）；配对二元 `KL-PBD+ (Warm, 2C)` 在 `Cap=1/3`（因跳过 `c_ask` 且专家可独立追问）得 `3.708`（`2098` 总 Token）。
  - **Protocol II (`shared_handoff`)**：低拥塞 `Cap=2, c=1.5` 回落至 **3.734**（`CC+Naor` 领跑 `4.118`）；高拥塞 `Cap=1/3, c=1.5` 时 `Tri-VoI-MDP` 保持 **`#1`**（**3.626**, Holm `p=0.0300` vs `L2D`；显著领先无法主动澄清的 `KL-PBD+ (Warm, 2C)` `3.279`）。
  - **Protocol III (`rework_charged`)**：`Tri-VoI-MDP` 在 `Cap=2` 双代价居 `#1`（`4.081 / 3.441`），在 `Cap=1/3, c=1.5` 下 `3/4` 家族单因子 `+MDP` 通过 Holm `p < 0.05`（`0.0360–0.0440`）。
  - **Setup B（`DeepSeek-V3.2` 全科，5 随机种子）**：`Cap=1/3, c=3.0` 时 `Tri-VoI-MDP` 取得 Family B 单因子增益 `+0.658`（**Holm `p=0.0227`**）。

---

## 3. 预注册与数据暴露溯源账本（Pre-Registration & Data-Exposure Provenance Ledger）

为严格区分**真正的前瞻性预注册盲测**与**冻结基准上的回顾性策略重放**，下表逐套件披露首次数据暴露提交与方法冻结对应关系：

| 评估套件 | 首次数据暴露 Commit (UTC+8) | 对应预注册 / 冻结标签 | 主方法冻结状态 | 科学归类与证明角色 |
|:---|:---|:---|:---|:---|
| **`Benchmark v1-Clean` / `v1-Noisy`** | `d8b76ed` (`2026-11-27 13:18`) | 历史基线基准（归档分支） | 生成时尚为 `Tri-VoI-L2D` | **Retrospective Policy Replay on Frozen Benchmark**（开发/机制对照基准）。 |
| **`Benchmark v2 (Implicit-Override)`** | `1707b98` (`2026-11-27 14:15`) / `e4fb845` | `reviewer_hardening` 前身 | 生成时尚为 `Tri-VoI-L2D` | **Retrospective Policy Replay on Frozen Benchmark**（隐式越界难度与多模型对照）。 |
| **`Public-Tri` (MediQ Dev Scope Triage)** | `e4fb845` (`2026-11-27 19:19`) | `medqa_dev_convo.jsonl` 派生 | 生成时尚为 `Tri-VoI-L2D` | **Retrospective Policy Replay on Frozen Benchmark**（真实 LLM 专家与越界/能力差拆解）。 |
| **`MediQ-Holdout`** | 首次触达 `76bd911` (`2026-11-28 00:31`)；Section 8 重放 `aed5371` | `prereg-blind-v3`（二次复用） | `76bd911` 为 `L2D`；`Deploy-Self` 属事后重放 | **Retrospective Policy Replay on Frozen Benchmark**（样本隔离真实文本对照，非首次无触达前瞻）。 |
| **`Benchmark v3`** | `58a08d9` -> `aed5371` (`2026-11-28 11:00–12:06`) | `prereg-blind-v3` (`58a08d9`) | `58a08d9` 冻结的是旧版 Oracle-NoInfo MDP，**非 `Deploy-Self`** | **Retrospective Policy Replay on Frozen Benchmark**（`Section 8` 的 `Deploy-Self` 数值属冻结轨迹上的回顾性重算；不混标为 `Deploy-Self` 原预注册）。 |
| **`MediQ-Test-Disjoint`** (`Section 10`) | `bde747f` -> `117f51c` (`2026-11-28 15:34–16:57`) | **`prereg-mediq-test-disjoint`** (`bde747f`) | **运行前已包含零 Oracle `Deploy-Self` 与 30 置换清单** | **True Prospective Pre-Registered Blind Test**（官方 `medqa_test_convo.jsonl`，零器官重合、零 dev 重合）。 |

### 3.1 统一口径的合成基准去编号模板重合披露（`v1-Clean`, `v1-Noisy`, `v2`, `v3`）

使用统一去编号正则（替换 `Patient #\d+`, `TX-\d+`, `INC-\d+`, `SHP-\d+` 及 `v3` 的 `#\d+` 为固定占位符），全部 4 个合成基准的 `cal`/`test` 模板重合度如下（来自 `results/attribution_and_dedup_audit.json`）：

| 合成基准 | `N_cal` / `N_test` | 去编号 `uniq_cal` / `uniq_test` | 测试集去编号文本命中校准集 | `(prose, missing_val, gold)` 三元组完全重合 | 解释说明 |
|:---|---:|---:|---:|---:|:---|
| **`Benchmark v1-Clean`** | `60` / `360` | `43` / `133` | **`162/360` (`45.0%`)** | **`128/360` (`35.6%`)** | 评估同领域模板新实例化路由，不能孤立宣称新模板域外泛化。 |
| **`Benchmark v1-Noisy`** | `60` / `360` | `58` / `328` | **`15/360` (`4.2%`)** | **`8/360` (`2.2%`)** | LLM 职场噪声改写降低了字面模板命中（含 `6/60` cal & `48/360` test 确定性回退），但底层源任务仍对应 `v1-Clean`。 |
| **`Benchmark v2`** | `60` / `180` | `42` / `92` | **`89/180` (`49.4%`)** | **`76/180` (`42.2%`)** | 同上，测试隐式规则触发而非全新模板域。 |
| **`Benchmark v3`** | `48` / `144` | `37` / `73` | **`72/144` (`50.0%`)** | **`51/144` (`35.4%`)** | Section 9D 额外单列严格零重合切片 `Zero-Cal-Prose-Overlap (72)` 与 `Unique-Prose (40)`。 |

---

## 4. 诚实边界与审稿披露（Limitations — 必须正文保留）

1. **单格配对、`KL-PBD+ (Warm, 2C)` 与重切分边界（Sections 5, 9E & 10）**：
   在匹配同一 `HeldOutCalibrator(stratify_post_clear=False)` 并加入 `CC+MDP / JG+MDP (2C-S)` 后，`Section 5` 20 次重切分中 `Tri-VoI-MDP` 仅在 **3/10** 格拿绝对第一（其余格子稳居紧咬 `#2`）；Setup A `Cap=2` 30 次流序随机置换下 `JG+MDP` 均值高于 `Tri-VoI-MDP`（`4.355 vs 4.117`，高拥塞 `Cap=1/3` 下 `Tri-VoI-MDP` 领先 `3.306`）；Setup A Protocol I 高拥塞 `Cap=1/3` 下二元 `KL-PBD+ (Warm, 2C)` 因免付 `c_ask` 且专家独立追问取得 `3.708`（vs `3.626`），但在 Protocol II（`shared_handoff`）落回 `3.279`（vs `Tri-VoI-MDP 3.626`）。
2. **Proposition 5B 边界与零泄漏 `stratify_post_ovr` 校准权衡（`prop5_paradox_audit.md`）**：
   在严格仅依赖 `cal_probed` 分层校准 `p_post_ovr_by_pot_self` 的无泄露消融中，`stratify_post_ovr=True` 虽提升 96 格总体均值 `+0.0809`，但会使最坏后悔从 `0.718` 升至 `0.783` 且使 `MediQ-Test-Disjoint Cap=1/3` 下降 `-0.072` 至 `-0.094`，因此主控制器保持冻结 `stratify_post_ovr=False`。
3. **精确 DP 截断近似误差与 `post_missing` 信号稀疏度（`theory_verification.md`, Sections 7b, 9C）**：
   `H_cap=25` 在高拥塞 `Cap=1/3` 下相对无截断精确 DP 存在 `-0.318` 效用差与 `1.542` 影子价格 MAE；`post_missing` 在 `v1-Clean` / `MediQ-Holdout` 阳性稀疏且在弱模型 `Qwen3-8B` 面临诊断探测下界。

---

## 5. 论文图表、匿名复现包与分支归档索引

- 主结果总表：[results/ijcai2027_canonical_tables.md](results/ijcai2027_canonical_tables.md) | [results/ijcai2027_canonical_tables.tex](results/ijcai2027_canonical_tables.tex)
- 4 张核心论文配图（[generate_ijcai_figures.py](generate_ijcai_figures.py) & [verify_theory_package.py](verify_theory_package.py)）：
  - `Fig. 1`: [results/figs/fig1_mdp_mechanism_and_regret.pdf](results/figs/fig1_mdp_mechanism_and_regret.pdf)
  - `Fig. 2`: [results/figs/fig2_theory_verification.pdf](results/figs/fig2_theory_verification.pdf)
  - `Fig. 3`: [results/figs/fig3_efficiency_and_c_ask_phase.pdf](results/figs/fig3_efficiency_and_c_ask_phase.pdf)
  - `Fig. 4`: [results/figs/fig4_mediq_disjoint_clinical_blind.pdf](results/figs/fig4_mediq_disjoint_clinical_blind.pdf)
- 相关工作能力矩阵与源码适配映射：[docs/related_work_and_baseline_matrix.md](docs/related_work_and_baseline_matrix.md)
- 理论证明与数值伴随验证：[docs/theory/ijcai2027_three_theorem_proofs.md](docs/theory/ijcai2027_three_theorem_proofs.md) | [results/theory/theory_verification.md](results/theory/theory_verification.md)
- 离线归因、Prop. 5B 悖论审计与去重切片：[results/attribution_and_dedup_audit.md](results/attribution_and_dedup_audit.md) | [results/prop5_paradox_audit.md](results/prop5_paradox_audit.md)
- 匿名离线一键复现包（无 SQLite / 无网络 / 无密钥 / 哈希校验）：[export_anonymous_artifact.py](export_anonymous_artifact.py) -> `anonymized_release/` + [reproduce_ijcai2027.py](reproduce_ijcai2027.py)
- 预注册 Git Tags 与只读归档分支：`prereg-blind-v3`（仅冻结数据与旧版策略）、`prereg-mediq-test-disjoint`、`archive/v1-tri-voi-l2d` (`76bd911`)、`archive/v2-mdp-oracle-diag` (`8fcfbf8`)、`archive/full-history-snapshot` (`9b7ea8c`)
