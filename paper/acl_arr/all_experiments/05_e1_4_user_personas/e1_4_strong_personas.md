# E1-4-Strong: Cross-Family User Persona Stress Test (`glm-5.3-flash` -> `deepseek-v4.1-flash-1017` Stage-2)

## Stage-2 Signal Integrity by Persona (Test Split Underspecified Items)

| Persona | Asked Under | Post Parse % | Post Acc % | eta_ovr (Q4_esc) % | FPR_ovr (NonEsc) % | PostMiss % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cooperative` | 143/150 | 100.0 | 72.0 | 75.0 | 27.1 | 16.8 |
| `verbose_hedged` | 143/150 | 100.0 | 38.7 | 19.4 | 21.5 | 75.5 |
| `evasive` | 143/150 | 100.0 | 59.3 | 55.6 | 22.4 | 38.5 |

## Protocol I Setup B Coupled Triage Performance (`ContractNLI-Triage` -> Senior Counsel Oracle)

| Persona | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cooperative` | Cap=2/2 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 |
| `cooperative` | Cap=2/2 | KL-PBD+ | 3.370 | 76.1 | 14.1 | 0.0 | 78.5 | 0.40 |
| `cooperative` | Cap=2/2 | NetVoI+DP | 3.431 | 77.0 | 14.8 | 32.0 | 64.9 | 0.32 |
| `cooperative` | Cap=2/2 | SC-Naor (5C) | 3.667 | 78.1 | 15.4 | 29.2 | 65.6 | 0.37 |
| `cooperative` | Cap=2/2 | Joint-Greedy+DP | 3.516 | 77.0 | 18.0 | 10.6 | 73.4 | 0.36 |
| `cooperative` | Cap=2/2 | Cascade+DP | 3.058 | 75.5 | 17.3 | 53.3 | 54.9 | 0.27 |
| `cooperative` | Cap=2/2 | CoVoI | 3.605 | 78.1 | 13.8 | 22.9 | 71.1 | 0.35 |
| `cooperative` | Cap=1/3 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 |
| `cooperative` | Cap=1/3 | KL-PBD+ | 0.204 | 54.7 | 50.2 | 0.0 | 31.9 | 0.78 |
| `cooperative` | Cap=1/3 | NetVoI+DP | 0.320 | 62.3 | 42.7 | 32.0 | 33.9 | 3.77 |
| `cooperative` | Cap=1/3 | SC-Naor (5C) | 1.054 | 68.3 | 36.8 | 50.7 | 34.2 | 4.43 |
| `cooperative` | Cap=1/3 | Joint-Greedy+DP | 1.578 | 65.2 | 46.4 | 41.7 | 31.2 | 1.04 |
| `cooperative` | Cap=1/3 | Cascade+DP | 0.930 | 66.9 | 38.0 | 53.3 | 33.2 | 3.78 |
| `cooperative` | Cap=1/3 | CoVoI | 2.038 | 68.1 | 39.1 | 50.9 | 31.3 | 0.93 |
| `verbose_hedged` | Cap=2/2 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 |
| `verbose_hedged` | Cap=2/2 | KL-PBD+ | 3.370 | 76.1 | 14.1 | 0.0 | 78.5 | 0.40 |
| `verbose_hedged` | Cap=2/2 | NetVoI+DP | 3.025 | 76.9 | 12.0 | 32.0 | 79.1 | 0.39 |
| `verbose_hedged` | Cap=2/2 | SC-Naor (5C) | 3.295 | 75.9 | 13.6 | 0.5 | 79.5 | 0.41 |
| `verbose_hedged` | Cap=2/2 | Joint-Greedy+DP | 3.556 | 77.7 | 10.4 | 1.3 | 82.7 | 0.40 |
| `verbose_hedged` | Cap=2/2 | Cascade+DP | 2.600 | 76.1 | 14.5 | 53.3 | 77.0 | 0.38 |
| `verbose_hedged` | Cap=2/2 | CoVoI | 3.542 | 77.7 | 9.8 | 2.2 | 83.3 | 0.41 |
| `verbose_hedged` | Cap=1/3 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 |
| `verbose_hedged` | Cap=1/3 | KL-PBD+ | 0.204 | 54.7 | 50.2 | 0.0 | 31.9 | 0.78 |
| `verbose_hedged` | Cap=1/3 | NetVoI+DP | 0.183 | 57.6 | 44.6 | 32.0 | 33.5 | 0.98 |
| `verbose_hedged` | Cap=1/3 | SC-Naor (5C) | -0.927 | 56.5 | 47.5 | 12.7 | 33.7 | 5.11 |
| `verbose_hedged` | Cap=1/3 | Joint-Greedy+DP | -0.507 | 54.5 | 44.6 | 39.1 | 33.2 | 0.90 |
| `verbose_hedged` | Cap=1/3 | Cascade+DP | 0.057 | 58.5 | 44.8 | 53.3 | 33.5 | 0.93 |
| `verbose_hedged` | Cap=1/3 | CoVoI | 0.060 | 57.1 | 43.8 | 35.9 | 33.5 | 0.84 |
| `evasive` | Cap=2/2 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 |
| `evasive` | Cap=2/2 | KL-PBD+ | 3.370 | 76.1 | 14.1 | 0.0 | 78.5 | 0.40 |
| `evasive` | Cap=2/2 | NetVoI+DP | 3.217 | 77.3 | 14.3 | 32.0 | 75.0 | 0.37 |
| `evasive` | Cap=2/2 | SC-Naor (5C) | 3.438 | 76.7 | 14.8 | 8.1 | 76.2 | 0.39 |
| `evasive` | Cap=2/2 | Joint-Greedy+DP | 3.470 | 77.1 | 13.2 | 4.9 | 79.1 | 0.39 |
| `evasive` | Cap=2/2 | Cascade+DP | 2.882 | 76.8 | 17.7 | 53.3 | 71.7 | 0.35 |
| `evasive` | Cap=2/2 | CoVoI | 3.554 | 77.9 | 12.5 | 12.8 | 78.0 | 0.38 |
| `evasive` | Cap=1/3 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 |
| `evasive` | Cap=1/3 | KL-PBD+ | 0.204 | 54.7 | 50.2 | 0.0 | 31.9 | 0.78 |
| `evasive` | Cap=1/3 | NetVoI+DP | 0.113 | 58.9 | 41.2 | 32.0 | 33.5 | 2.16 |
| `evasive` | Cap=1/3 | SC-Naor (5C) | -0.223 | 61.3 | 40.4 | 46.9 | 33.3 | 4.27 |
| `evasive` | Cap=1/3 | Joint-Greedy+DP | 0.368 | 58.9 | 45.2 | 40.9 | 32.1 | 0.87 |
| `evasive` | Cap=1/3 | Cascade+DP | 0.269 | 61.0 | 39.5 | 53.3 | 32.1 | 2.02 |
| `evasive` | Cap=1/3 | CoVoI | 0.727 | 61.3 | 42.7 | 50.3 | 31.5 | 0.78 |
