# Supplementary Figure S1 — 2x2 Disentanglement x Bellman Pricing Ablation (`figS1_ablation_2x2`)

- **英文图注**: Experiment B1: $2\times 2$ structured diagnosis $\times$ Bellman pricing ablation across 4 representative suites. **CoVoI (2D)** leads at $\mathrm{Cap}=2/2$ (4.85), while lower-variance `CoVoI-Merged` edges ahead at $\mathrm{Cap}=1/3$ (3.95 vs. 3.74).
- **中文图注**: 实验 B1：结构化诊断 $\times$ Bellman 动态定价的严格 $2\times 2$ 消融均值。`Cap=2/2` 下 **CoVoI (2D)** 居首（4.85）；`Cap=1/3` 下小样本校准降方差变体 `CoVoI-Merged` 略高（3.95 vs. 3.74）。

## 4-Suite Mean Net Utility
| Method | Cap=2/2 Mean | Cap=1/3 Mean |
| --- | --- | --- |
| 1D-SC (Naor) | 3.596 | 1.426 |
| CoVoI-Merged (Naor) | 4.742 | 3.589 |
| CoVoI-Merged (2-Bucket+DP) | 4.728 | 3.945 |
| CoVoI (Naor) | 4.768 | 3.512 |
| CoVoI (2D+DP) | 4.85 | 3.74 |
