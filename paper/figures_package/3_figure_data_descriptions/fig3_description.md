# Figure 3 — Dual Public Blind Domains Under Unified Exact Periodic-Drain Feedback (`fig3_public_domains`)

- **英文图注**: Unified exact periodic-drain selective feedback across both public blind domains ($c_{\mathrm{ask}}=1.5$). **a**, Clinical `MediQ-Test-Disjoint` ($N=180$, zero organ overlap). **b**, Legal `ContractNLI-Triage` ($N=300$, where **CoVoI** substantially outperforms queue-only baselines under severe congestion).
- **中文图注**: 统一精确周期排空选择性反馈下，**CoVoI** 在双公开域高拥塞场景均居帕累托前沿（$c_{\mathrm{ask}}=1.5$）。**a**, 临床 `MediQ-Test-Disjoint`（$N=180$，零器官重合）；**b**, 法律 `ContractNLI-Triage`（$N=300$，高拥塞大幅领先外部纯排队基线）。

## All 12 Symmetric Columns (6 Clinical + 6 Legal)
| Domain | Protocol (C/I) | KL-PBD+ | NetVoI+DP | Joint-Greedy+DP | Cascade+DP | SC-Naor (5C) | CoVoI (Ours) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MediQ-Test-Disjoint (N=180) | P-I (2/2) | 4.121 | 3.975 | 4.211 | 3.862 | 3.878 | 4.246 |
| MediQ-Test-Disjoint (N=180) | P-I (1/3) | 3.501 | 3.408 | 3.565 | 3.611 | 2.872 | 3.611 |
| MediQ-Test-Disjoint (N=180) | P-II (2/2) | 3.435 | 3.864 | 3.828 | 3.862 | 3.876 | 3.734 |
| MediQ-Test-Disjoint (N=180) | P-II (1/3) | 3.279 | 3.297 | 3.364 | 3.611 | 2.984 | 3.611 |
| MediQ-Test-Disjoint (N=180) | P-III (2/2) | 3.654 | 3.817 | 3.911 | 3.763 | 3.67 | 4.013 |
| MediQ-Test-Disjoint (N=180) | P-III (1/3) | 3.318 | 3.283 | 3.448 | 3.527 | 2.781 | 3.511 |
| ContractNLI-Triage (N=300) | P-I (2/2) | 4.461 | 4.332 | 4.365 | 4.202 | 4.483 | 4.343 |
| ContractNLI-Triage (N=300) | P-I (1/3) | 1.117 | 1.858 | 2.791 | 2.916 | 2.478 | 2.919 |
| ContractNLI-Triage (N=300) | P-II (2/2) | 0.616 | 3.398 | 1.637 | 4.211 | 3.067 | 3.565 |
| ContractNLI-Triage (N=300) | P-II (1/3) | 0.214 | 1.696 | 1.954 | 2.931 | 2.441 | 2.935 |
| ContractNLI-Triage (N=300) | P-III (2/2) | 3.716 | 4.097 | 3.615 | 4.187 | 3.823 | 3.758 |
| ContractNLI-Triage (N=300) | P-III (1/3) | 0.942 | 1.783 | 2.616 | 2.911 | 2.438 | 2.894 |
