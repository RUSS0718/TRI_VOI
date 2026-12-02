# Exp 4 Phase C: Smoke Engineering & Integrity Gate Report

- **Elapsed**: 1.2s | **Total Smoke Probes**: 144 (72 items x 2 models)
- **Spend**: RMB 0.0000 (`live=0, cached=987`) | Projected Full Blind: RMB 7.66
- **Gates (No ASK-lift hard gate per Revision #4)**: {'integrity_zero_overlap_zero_leak': True, 'diag_parse_ge_97': True, 'post_parse_ge_97': True, 'http_451_lt_3': True, 'projected_full_within_budget_9_50': True, 'all_engineering_gates_passed': True}

| Domain | Model | n | Diag Parse% | Post Parse% | 451% | Greedy->Post Underspec Acc (Descriptive Lift) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| MediQ_Blind | deepseek-v4.1-flash-1017 | 20 | 100.0 | 100.0 | 0.0 | 80.0% -> 60.0% (-20.0%) |
| MediQ_Blind | Qwen/Qwen3-8B | 20 | 100.0 | 100.0 | 0.0 | 50.0% -> 50.0% (+0.0%) |
| ContractNLI_Blind | deepseek-v4.1-flash-1017 | 16 | 100.0 | 100.0 | 0.0 | 10.0% -> 70.0% (+60.0%) |
| ContractNLI_Blind | Qwen/Qwen3-8B | 16 | 100.0 | 100.0 | 0.0 | 30.0% -> 40.0% (+10.0%) |
| ShARC_Blind | deepseek-v4.1-flash-1017 | 20 | 100.0 | 100.0 | 0.0 | 10.0% -> 50.0% (+40.0%) |
| ShARC_Blind | Qwen/Qwen3-8B | 20 | 100.0 | 100.0 | 0.0 | 30.0% -> 80.0% (+50.0%) |
| TauBench_Blind | deepseek-v4.1-flash-1017 | 16 | 100.0 | 100.0 | 0.0 | 57.1% -> 100.0% (+42.9%) |
| TauBench_Blind | Qwen/Qwen3-8B | 16 | 100.0 | 100.0 | 0.0 | 57.1% -> 100.0% (+42.9%) |