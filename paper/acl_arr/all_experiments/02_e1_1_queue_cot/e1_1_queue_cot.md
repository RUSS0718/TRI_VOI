# E1-1: Queue-Aware CoT Prompting Baseline Results

- Estimated spend: `¥3.0562` (SHA-256 `ef672ff5691bb213...`)

| Domain | Cap | Model | Util | Acc% | Mand Miss% | Waste Defer% | Ask% | Defer% | Mean Q | Lazy Tok | Parse% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MediQ-Test-Disjoint | 2/2 | Qwen/Qwen3-8B | -1.711 | 43.33 | 73.1 | 5.6 | 2.8 | 16.1 | 0.07 | 926 | 100.0 |
| MediQ-Test-Disjoint | 2/2 | deepseek-v4.1-flash-1017 | 3.702 | 75.00 | 13.4 | 22.2 | 20.6 | 45.0 | 0.19 | 1035 | 100.0 |
| MediQ-Test-Disjoint | 1/3 | Qwen/Qwen3-8B | -1.277 | 45.56 | 76.1 | 5.6 | 4.4 | 14.4 | 0.27 | 940 | 100.0 |
| MediQ-Test-Disjoint | 1/3 | deepseek-v4.1-flash-1017 | 0.867 | 77.22 | 14.9 | 18.9 | 20.0 | 43.9 | 9.26 | 1035 | 100.0 |
| ContractNLI-Triage | 2/2 | Qwen/Qwen3-8B | -1.294 | 46.33 | 84.8 | 30.0 | 0.0 | 26.3 | 0.13 | 1056 | 100.0 |
| ContractNLI-Triage | 2/2 | deepseek-v4.1-flash-1017 | 4.217 | 79.00 | 11.6 | 20.0 | 35.0 | 47.7 | 0.24 | 1451 | 100.0 |
| ContractNLI-Triage | 1/3 | Qwen/Qwen3-8B | -1.533 | 46.33 | 80.4 | 32.0 | 1.0 | 28.3 | 1.01 | 1066 | 100.0 |
| ContractNLI-Triage | 1/3 | deepseek-v4.1-flash-1017 | -2.552 | 79.67 | 10.7 | 17.3 | 36.0 | 46.7 | 17.01 | 1464 | 100.0 |
