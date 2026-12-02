# E1-4: Cross-Family User Persona Stress Test (`glm-5.3-flash` -> `Qwen/Qwen3-8B`)

## Stage-2 Signal Integrity by Persona (Test Split Underspecified Items)

| Persona | Asked Under | Post Parse % | Post Acc % | eta_ovr (Q4_esc) % | FPR_ovr (NonEsc) % | PostMiss % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cooperative` | 144/150 | 100.0 | 52.7 | 18.9 | 6.5 | 18.1 |
| `verbose_hedged` | 144/150 | 100.0 | 26.0 | 16.2 | 13.1 | 38.9 |
| `evasive` | 144/150 | 100.0 | 39.3 | 10.8 | 7.5 | 30.6 |

## Protocol I Coupled Triage Performance (`ContractNLI-Triage`)

| Persona | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cooperative` | Cap=2/2 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `cooperative` | Cap=2/2 | KL-PBD+ | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `cooperative` | Cap=2/2 | NetVoI+DP | 3.902 | 84.3 | 0.0 | 36.0 | 100.0 | 0.50 |
| `cooperative` | Cap=2/2 | SC-Naor (5C) | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `cooperative` | Cap=2/2 | Joint-Greedy+DP | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `cooperative` | Cap=2/2 | Cascade+DP | 3.392 | 84.3 | 0.0 | 70.0 | 100.0 | 0.50 |
| `cooperative` | Cap=2/2 | CoVoI | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `cooperative` | Cap=1/3 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `cooperative` | Cap=1/3 | KL-PBD+ | -0.894 | 49.0 | 67.9 | 0.0 | 34.0 | 0.67 |
| `cooperative` | Cap=1/3 | NetVoI+DP | -0.593 | 54.0 | 64.3 | 36.0 | 35.0 | 0.66 |
| `cooperative` | Cap=1/3 | SC-Naor (5C) | -2.093 | 52.0 | 70.5 | 33.7 | 34.7 | 4.91 |
| `cooperative` | Cap=1/3 | Joint-Greedy+DP | -1.150 | 50.7 | 69.6 | 30.7 | 35.7 | 0.64 |
| `cooperative` | Cap=1/3 | Cascade+DP | -0.268 | 58.0 | 58.9 | 70.0 | 35.7 | 0.18 |
| `cooperative` | Cap=1/3 | CoVoI | -1.097 | 51.3 | 68.8 | 36.0 | 35.7 | 0.43 |
| `verbose_hedged` | Cap=2/2 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `verbose_hedged` | Cap=2/2 | KL-PBD+ | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `verbose_hedged` | Cap=2/2 | NetVoI+DP | 3.902 | 84.3 | 0.0 | 36.0 | 100.0 | 0.50 |
| `verbose_hedged` | Cap=2/2 | SC-Naor (5C) | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `verbose_hedged` | Cap=2/2 | Joint-Greedy+DP | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `verbose_hedged` | Cap=2/2 | Cascade+DP | 3.392 | 84.3 | 0.0 | 70.0 | 100.0 | 0.50 |
| `verbose_hedged` | Cap=2/2 | CoVoI | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `verbose_hedged` | Cap=1/3 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `verbose_hedged` | Cap=1/3 | KL-PBD+ | -0.894 | 49.0 | 67.9 | 0.0 | 34.0 | 0.67 |
| `verbose_hedged` | Cap=1/3 | NetVoI+DP | -1.161 | 51.3 | 63.4 | 36.0 | 35.3 | 0.73 |
| `verbose_hedged` | Cap=1/3 | SC-Naor (5C) | -2.850 | 48.0 | 72.3 | 32.7 | 34.7 | 4.81 |
| `verbose_hedged` | Cap=1/3 | Joint-Greedy+DP | -1.617 | 48.3 | 69.6 | 30.7 | 35.7 | 0.64 |
| `verbose_hedged` | Cap=1/3 | Cascade+DP | -1.836 | 50.0 | 67.0 | 70.0 | 35.3 | 0.25 |
| `verbose_hedged` | Cap=1/3 | CoVoI | -1.502 | 49.3 | 70.5 | 36.3 | 35.7 | 0.48 |
| `evasive` | Cap=2/2 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `evasive` | Cap=2/2 | KL-PBD+ | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `evasive` | Cap=2/2 | NetVoI+DP | 3.902 | 84.3 | 0.0 | 36.0 | 100.0 | 0.50 |
| `evasive` | Cap=2/2 | SC-Naor (5C) | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `evasive` | Cap=2/2 | Joint-Greedy+DP | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `evasive` | Cap=2/2 | Cascade+DP | 3.392 | 84.3 | 0.0 | 70.0 | 100.0 | 0.50 |
| `evasive` | Cap=2/2 | CoVoI | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `evasive` | Cap=1/3 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `evasive` | Cap=1/3 | KL-PBD+ | -0.894 | 49.0 | 67.9 | 0.0 | 34.0 | 0.67 |
| `evasive` | Cap=1/3 | NetVoI+DP | -1.120 | 51.7 | 66.1 | 36.0 | 35.3 | 0.83 |
| `evasive` | Cap=1/3 | SC-Naor (5C) | -2.686 | 48.3 | 74.1 | 34.0 | 34.3 | 4.47 |
| `evasive` | Cap=1/3 | Joint-Greedy+DP | -1.217 | 50.3 | 69.6 | 30.7 | 35.7 | 0.64 |
| `evasive` | Cap=1/3 | Cascade+DP | -1.142 | 53.7 | 73.2 | 70.0 | 35.3 | 0.41 |
| `evasive` | Cap=1/3 | CoVoI | -0.953 | 52.7 | 74.1 | 40.0 | 35.7 | 0.70 |
