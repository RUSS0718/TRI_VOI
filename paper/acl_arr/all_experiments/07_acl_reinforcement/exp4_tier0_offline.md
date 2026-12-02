# Exp 4 Tier-0 (0-API): Independent Offline Validation Across Non-20-Cell Trajectories

- **Elapsed**: 717.3s | **Total Cells**: 30 (15 trajectories x {2/2, 1/3}) | **Seeds**: 20

## Overall & Per-Capacity Pooled Summary (Cluster Bootstrap B=5,000 + Holm-Bonferroni)
### Subset `ALL` (`13/30` wins vs best baseline | Mean Pos Regret `0.128` | Worst Regret `1.417`)
- Mean Utilities: {'CoVoI': 3.334, 'Cascade+OwnDP': 3.171, 'Joint-Greedy+OwnDP': 3.086, 'NetVoI+DP': 3.091, 'SC-Naor (5C)': 3.068, 'KL-PBD+': 2.584}
| Baseline | Pooled dU (CoVoI - Base) | 95% Cluster Boot CI | Raw p | Holm p |
| :--- | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.149 | [+0.077, +0.221] | 0.0000 | 0.0000 |
| Joint-Greedy+OwnDP | +0.302 | [+0.229, +0.376] | 0.0000 | 0.0000 |
| NetVoI+DP | +0.243 | [+0.163, +0.327] | 0.0000 | 0.0000 |
| SC-Naor (5C) | +0.306 | [+0.232, +0.381] | 0.0000 | 0.0000 |
| KL-PBD+ | +0.783 | [+0.663, +0.902] | 0.0000 | 0.0000 |
- **Losses (preserved transparently)**: [{'cell': 'MediQ_Holdout__Qwen35 (2/2)', 'covoi': 3.399, 'best': 'SC-Naor (5C)', 'best_u': 3.618, 'delta': -0.219}, {'cell': 'MediQ_Holdout__DeepSeek (2/2)', 'covoi': 3.428, 'best': 'SC-Naor (5C)', 'best_u': 3.571, 'delta': -0.143}, {'cell': 'MediQ_Holdout__DeepSeek (1/3)', 'covoi': 1.566, 'best': 'Joint-Greedy+OwnDP', 'best_u': 1.74, 'delta': -0.174}, {'cell': 'MediQ_Holdout__Qwen8B (2/2)', 'covoi': 2.453, 'best': 'KL-PBD+', 'best_u': 2.91, 'delta': -0.457}, {'cell': 'MediQ_Holdout__Qwen8B (1/3)', 'covoi': -0.415, 'best': 'Joint-Greedy+OwnDP', 'best_u': -0.288, 'delta': -0.127}, {'cell': 'v1_Clean__HY4 (2/2)', 'covoi': 5.873, 'best': 'SC-Naor (5C)', 'best_u': 5.874, 'delta': -0.001}, {'cell': 'v1_Clean__Qwen8B (2/2)', 'covoi': 3.827, 'best': 'Cascade+OwnDP', 'best_u': 3.841, 'delta': -0.014}, {'cell': 'v1_Clean__Qwen8B (1/3)', 'covoi': 2.655, 'best': 'Cascade+OwnDP', 'best_u': 2.69, 'delta': -0.035}, {'cell': 'v2_Holdout__DeepSeek (2/2)', 'covoi': 4.94, 'best': 'SC-Naor (5C)', 'best_u': 4.946, 'delta': -0.006}, {'cell': 'v2_Holdout__HY4 (2/2)', 'covoi': 5.987, 'best': 'Cascade+OwnDP', 'best_u': 6.086, 'delta': -0.099}, {'cell': 'v2_Holdout__Qwen35 (2/2)', 'covoi': 4.652, 'best': 'NetVoI+DP', 'best_u': 4.764, 'delta': -0.112}, {'cell': 'v3_Stress__Qwen35 (2/2)', 'covoi': 4.284, 'best': 'Cascade+OwnDP', 'best_u': 4.394, 'delta': -0.11}, {'cell': 'v3_Stress__Qwen35 (1/3)', 'covoi': 3.077, 'best': 'NetVoI+DP', 'best_u': 3.089, 'delta': -0.012}, {'cell': 'MediQ_SetupA__Qwen8B_to_DS (1/3)', 'covoi': -0.467, 'best': 'Cascade+OwnDP', 'best_u': -0.346, 'delta': -0.121}, {'cell': 'ContractNLI_SetupA__Qwen8B_to_DS (1/3)', 'covoi': -0.643, 'best': 'Cascade+OwnDP', 'best_u': -0.367, 'delta': -0.276}, {'cell': 'ShARC_SetupA__Qwen8B_to_DSv41 (2/2)', 'covoi': 2.449, 'best': 'KL-PBD+', 'best_u': 2.976, 'delta': -0.527}, {'cell': 'ShARC_SetupA__Qwen8B_to_DSv41 (1/3)', 'covoi': -1.727, 'best': 'Cascade+OwnDP', 'best_u': -0.31, 'delta': -1.417}]

### Subset `2/2` (`5/15` wins vs best baseline | Mean Pos Regret `0.113` | Worst Regret `0.527`)
- Mean Utilities: {'CoVoI': 4.296, 'Cascade+OwnDP': 3.931, 'Joint-Greedy+OwnDP': 4.054, 'NetVoI+DP': 3.939, 'SC-Naor (5C)': 4.262, 'KL-PBD+': 3.766}
| Baseline | Pooled dU (CoVoI - Base) | 95% Cluster Boot CI | Raw p | Holm p |
| :--- | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | +0.333 | [+0.249, +0.415] | 0.0000 | 0.0000 |
| Joint-Greedy+OwnDP | +0.274 | [+0.180, +0.369] | 0.0000 | 0.0000 |
| NetVoI+DP | +0.330 | [+0.237, +0.423] | 0.0000 | 0.0000 |
| SC-Naor (5C) | +0.057 | [-0.033, +0.146] | 0.2224 | 0.2224 |
| KL-PBD+ | +0.577 | [+0.444, +0.710] | 0.0000 | 0.0000 |
- **Losses (preserved transparently)**: [{'cell': 'MediQ_Holdout__Qwen35 (2/2)', 'covoi': 3.399, 'best': 'SC-Naor (5C)', 'best_u': 3.618, 'delta': -0.219}, {'cell': 'MediQ_Holdout__DeepSeek (2/2)', 'covoi': 3.428, 'best': 'SC-Naor (5C)', 'best_u': 3.571, 'delta': -0.143}, {'cell': 'MediQ_Holdout__Qwen8B (2/2)', 'covoi': 2.453, 'best': 'KL-PBD+', 'best_u': 2.91, 'delta': -0.457}, {'cell': 'v1_Clean__HY4 (2/2)', 'covoi': 5.873, 'best': 'SC-Naor (5C)', 'best_u': 5.874, 'delta': -0.001}, {'cell': 'v1_Clean__Qwen8B (2/2)', 'covoi': 3.827, 'best': 'Cascade+OwnDP', 'best_u': 3.841, 'delta': -0.014}, {'cell': 'v2_Holdout__DeepSeek (2/2)', 'covoi': 4.94, 'best': 'SC-Naor (5C)', 'best_u': 4.946, 'delta': -0.006}, {'cell': 'v2_Holdout__HY4 (2/2)', 'covoi': 5.987, 'best': 'Cascade+OwnDP', 'best_u': 6.086, 'delta': -0.099}, {'cell': 'v2_Holdout__Qwen35 (2/2)', 'covoi': 4.652, 'best': 'NetVoI+DP', 'best_u': 4.764, 'delta': -0.112}, {'cell': 'v3_Stress__Qwen35 (2/2)', 'covoi': 4.284, 'best': 'Cascade+OwnDP', 'best_u': 4.394, 'delta': -0.11}, {'cell': 'ShARC_SetupA__Qwen8B_to_DSv41 (2/2)', 'covoi': 2.449, 'best': 'KL-PBD+', 'best_u': 2.976, 'delta': -0.527}]

### Subset `1/3` (`8/15` wins vs best baseline | Mean Pos Regret `0.144` | Worst Regret `1.417`)
- Mean Utilities: {'CoVoI': 2.373, 'Cascade+OwnDP': 2.411, 'Joint-Greedy+OwnDP': 2.117, 'NetVoI+DP': 2.242, 'SC-Naor (5C)': 1.875, 'KL-PBD+': 1.402}
| Baseline | Pooled dU (CoVoI - Base) | 95% Cluster Boot CI | Raw p | Holm p |
| :--- | :---: | :---: | :---: | :---: |
| Cascade+OwnDP | -0.034 | [-0.149, +0.081] | 0.5324 | 0.5324 |
| Joint-Greedy+OwnDP | +0.330 | [+0.211, +0.445] | 0.0000 | 0.0000 |
| NetVoI+DP | +0.157 | [+0.020, +0.291] | 0.0268 | 0.0536 |
| SC-Naor (5C) | +0.556 | [+0.439, +0.673] | 0.0000 | 0.0000 |
| KL-PBD+ | +0.989 | [+0.786, +1.184] | 0.0000 | 0.0000 |
- **Losses (preserved transparently)**: [{'cell': 'MediQ_Holdout__DeepSeek (1/3)', 'covoi': 1.566, 'best': 'Joint-Greedy+OwnDP', 'best_u': 1.74, 'delta': -0.174}, {'cell': 'MediQ_Holdout__Qwen8B (1/3)', 'covoi': -0.415, 'best': 'Joint-Greedy+OwnDP', 'best_u': -0.288, 'delta': -0.127}, {'cell': 'v1_Clean__Qwen8B (1/3)', 'covoi': 2.655, 'best': 'Cascade+OwnDP', 'best_u': 2.69, 'delta': -0.035}, {'cell': 'v3_Stress__Qwen35 (1/3)', 'covoi': 3.077, 'best': 'NetVoI+DP', 'best_u': 3.089, 'delta': -0.012}, {'cell': 'MediQ_SetupA__Qwen8B_to_DS (1/3)', 'covoi': -0.467, 'best': 'Cascade+OwnDP', 'best_u': -0.346, 'delta': -0.121}, {'cell': 'ContractNLI_SetupA__Qwen8B_to_DS (1/3)', 'covoi': -0.643, 'best': 'Cascade+OwnDP', 'best_u': -0.367, 'delta': -0.276}, {'cell': 'ShARC_SetupA__Qwen8B_to_DSv41 (1/3)', 'covoi': -1.727, 'best': 'Cascade+OwnDP', 'best_u': -0.31, 'delta': -1.417}]

## Per-Cell Breakdown
| Suite | Cap | CoVoI | Best Baseline | Delta (CoVoI - Best) | 95% Cluster CI |
| :--- | :---: | :---: | :--- | :---: | :---: |
| MediQ_Holdout__Qwen35 | 2/2 | 3.399 | SC-Naor (5C) (3.618) | -0.219 | [-0.823, +0.363] |
| MediQ_Holdout__Qwen35 | 1/3 | 1.292 | Cascade+OwnDP (1.231) | +0.061 | [-0.294, +0.449] |
| MediQ_Holdout__DeepSeek | 2/2 | 3.428 | SC-Naor (5C) (3.571) | -0.143 | [-0.650, +0.334] |
| MediQ_Holdout__DeepSeek | 1/3 | 1.566 | Joint-Greedy+OwnDP (1.740) | -0.174 | [-0.680, +0.297] |
| MediQ_Holdout__Qwen8B | 2/2 | 2.453 | KL-PBD+ (2.910) | -0.457 | [-1.065, +0.110] |
| MediQ_Holdout__Qwen8B | 1/3 | -0.415 | Joint-Greedy+OwnDP (-0.288) | -0.127 | [-0.672, +0.412] |
| v1_Clean__DeepSeek | 2/2 | 5.571 | SC-Naor (5C) (5.562) | +0.009 | [-0.209, +0.220] |
| v1_Clean__DeepSeek | 1/3 | 4.459 | Cascade+OwnDP (4.353) | +0.106 | [-0.112, +0.324] |
| v1_Clean__GLM45Air | 2/2 | 4.421 | SC-Naor (5C) (4.064) | +0.357 | [+0.004, +0.733] |
| v1_Clean__GLM45Air | 1/3 | 3.451 | Cascade+OwnDP (3.254) | +0.197 | [-0.022, +0.420] |
| v1_Clean__HY4 | 2/2 | 5.873 | SC-Naor (5C) (5.874) | -0.001 | [-0.224, +0.221] |
| v1_Clean__HY4 | 1/3 | 4.896 | Cascade+OwnDP (4.730) | +0.166 | [-0.065, +0.388] |
| v1_Clean__Qwen35 | 2/2 | 5.178 | SC-Naor (5C) (5.141) | +0.037 | [-0.215, +0.277] |
| v1_Clean__Qwen35 | 1/3 | 4.280 | NetVoI+DP (4.089) | +0.191 | [-0.008, +0.398] |
| v1_Clean__Qwen8B | 2/2 | 3.827 | Cascade+OwnDP (3.841) | -0.014 | [-0.168, +0.142] |
| v1_Clean__Qwen8B | 1/3 | 2.655 | Cascade+OwnDP (2.690) | -0.035 | [-0.195, +0.109] |
| v2_Holdout__DeepSeek | 2/2 | 4.940 | SC-Naor (5C) (4.946) | -0.006 | [-0.349, +0.324] |
| v2_Holdout__DeepSeek | 1/3 | 4.006 | SC-Naor (5C) (4.003) | +0.003 | [-0.311, +0.327] |
| v2_Holdout__HY4 | 2/2 | 5.987 | Cascade+OwnDP (6.086) | -0.099 | [-0.423, +0.227] |
| v2_Holdout__HY4 | 1/3 | 5.122 | Cascade+OwnDP (5.017) | +0.105 | [-0.186, +0.405] |
| v2_Holdout__Qwen35 | 2/2 | 4.652 | NetVoI+DP (4.764) | -0.112 | [-0.539, +0.328] |
| v2_Holdout__Qwen35 | 1/3 | 4.037 | Cascade+OwnDP (3.818) | +0.219 | [-0.038, +0.492] |
| v3_Stress__Qwen35 | 2/2 | 4.284 | Cascade+OwnDP (4.394) | -0.110 | [-0.513, +0.286] |
| v3_Stress__Qwen35 | 1/3 | 3.077 | NetVoI+DP (3.089) | -0.012 | [-0.203, +0.177] |
| MediQ_SetupA__Qwen8B_to_DS | 2/2 | 3.538 | Joint-Greedy+OwnDP (3.530) | +0.008 | [-0.042, +0.057] |
| MediQ_SetupA__Qwen8B_to_DS | 1/3 | -0.467 | Cascade+OwnDP (-0.346) | -0.121 | [-0.966, +0.711] |
| ContractNLI_SetupA__Qwen8B_to_DS | 2/2 | 4.436 | KL-PBD+ (4.431) | +0.005 | [-0.022, +0.032] |
| ContractNLI_SetupA__Qwen8B_to_DS | 1/3 | -0.643 | Cascade+OwnDP (-0.367) | -0.276 | [-0.930, +0.374] |
| ShARC_SetupA__Qwen8B_to_DSv41 | 2/2 | 2.449 | KL-PBD+ (2.976) | -0.527 | [-0.942, -0.174] |
| ShARC_SetupA__Qwen8B_to_DSv41 | 1/3 | -1.727 | Cascade+OwnDP (-0.310) | -1.417 | [-2.358, -0.468] |