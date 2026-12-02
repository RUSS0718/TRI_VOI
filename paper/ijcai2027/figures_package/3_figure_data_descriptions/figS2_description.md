# Supplementary Figure S2 — Calibration Scaling & Zero-Leakage OOB Reversal ROC (`figS2_adapt_and_oob`)

- **英文图注**: Adaptive granularity and Theorem 2 OOB forward validation. **a**, $N_{\mathrm{cal}}\in\{24,36,48,60\}$ scaling under exact periodic drain: `CoVoI-Adapt` tracks 2D at $\mathrm{Cap}=2/2$ and 2-bucket Merged at $\mathrm{Cap}=1/3$. **b**, Zero-leakage reversal ROC across all 28 severe-congestion cells: Theorem-2 isolated `OOB_S2` reaches AUROC $0.877$ (S2 target) and $0.909$ (end-to-end JG target).
- **中文图注**: WP2 与 WP3 核心扩展验证。**a**, $N_{\mathrm{cal}}\in\{24,36,48,60\}$ 分层子采样缩放曲线（统一精确排空反馈，4 代表套件均值）；**b**, 全部 28 个高拥塞单元上的零泄漏前瞻反转 ROC 曲线。

## Panel a: Calibration Size $N_{\mathrm{cal}}$ Scaling (4-Suite Exact Drain Mean)
| Cap | N_cal | CoVoI (2D) | CoVoI-Merged (1D) | CoVoI-Adapt (OOF) |
| --- | --- | --- | --- | --- |
| Cap=2/2 | 24 | 4.688 | 4.684 | 4.696 |
| Cap=2/2 | 36 | 4.743 | 4.693 | 4.718 |
| Cap=2/2 | 48 | 4.716 | 4.72 | 4.733 |
| Cap=2/2 | 60 | 4.761 | 4.708 | 4.793 |
| Cap=1/3 | 24 | 3.823 | 3.899 | 3.854 |
| Cap=1/3 | 36 | 3.758 | 3.901 | 3.815 |
| Cap=1/3 | 48 | 3.727 | 3.919 | 3.803 |
| Cap=1/3 | 60 | 3.739 | 3.903 | 3.871 |

## Panel b: Zero-Leakage Forward Reversal ROC Summary (28 Severe-Congestion Cells)
- **Theorem-2 Isolated `OOB_S2 -> S2`**: Acc **23/28 (82.1%)**, BA **82.3%**, AUROC **0.877**
- **Theorem-2 Isolated `OOB_S2 -> JG`**: Acc **23/28 (82.1%)**, BA **83.7%**, AUROC **0.909**
- **Naive `OOB_JG -> JG`**: Acc 19/28 (67.9%), BA 70.3%, AUROC 0.754
- **Static Plug-in Operating Point**: Acc 17/28 (60.7%), BA 61.2%, AUROC 0.663
- 完整 ROC 坐标点见 `2_editable/data_csv/figS2b_oob_roc.csv`。
