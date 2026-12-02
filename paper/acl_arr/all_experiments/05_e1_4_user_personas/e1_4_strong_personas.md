# E1-4-Strong: Cross-Family User Persona Stress Test (`glm-5.3-flash` -> `deepseek-v4.1-flash-1017` Stage-2)

## Stage-2 Signal Integrity by Persona (Test Split Underspecified Items)

| Persona | Asked Under | Post Parse % | Post Acc % | eta_ovr (Q4_esc) % | FPR_ovr (NonEsc) % | PostMiss % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cooperative` | 143/150 | 100.0 | 72.0 | 75.0 | 27.1 | 16.8 |
| `verbose_hedged` | 143/150 | 100.0 | 38.7 | 19.4 | 21.5 | 75.5 |
| `evasive` | 143/150 | 100.0 | 59.3 | 55.6 | 22.4 | 38.5 |

## Protocol I Setup B Coupled Triage Performance (`ContractNLI-Triage` -> Senior Counsel Oracle)

| Persona | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q | Guard Trig (OOB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cooperative` | Cap=2/2 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 | - |
| `cooperative` | Cap=2/2 | KL-PBD+ | 3.370 | 76.1 | 14.1 | 0.0 | 78.5 | 0.40 | - |
| `cooperative` | Cap=2/2 | NetVoI+DP | 3.431 | 77.0 | 14.8 | 32.0 | 64.9 | 0.32 | - |
| `cooperative` | Cap=2/2 | SC-Naor (5C) | 3.667 | 78.1 | 15.4 | 29.2 | 65.6 | 0.37 | - |
| `cooperative` | Cap=2/2 | Joint-Greedy+DP | 3.516 | 77.0 | 18.0 | 10.6 | 73.4 | 0.36 | - |
| `cooperative` | Cap=2/2 | Cascade+DP | 3.058 | 75.5 | 17.3 | 53.3 | 54.9 | 0.27 | - |
| `cooperative` | Cap=2/2 | CoVoI | 3.566 | 77.8 | 14.8 | 24.0 | 69.9 | 0.34 | - |
| `cooperative` | Cap=2/2 | CoVoI-Merged | 3.631 | 78.2 | 14.1 | 22.3 | 71.4 | 0.35 | - |
| `cooperative` | Cap=2/2 | CoVoI-Guard | 3.566 | 77.8 | 14.8 | 24.0 | 69.9 | 0.34 | False (None) |
| `cooperative` | Cap=2/2 | CoVoI-Full | 3.566 | 77.8 | 14.8 | 24.0 | 69.9 | 0.34 | False (None) |
| `cooperative` | Cap=1/3 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 | - |
| `cooperative` | Cap=1/3 | KL-PBD+ | 0.204 | 54.7 | 50.2 | 0.0 | 31.9 | 0.78 | - |
| `cooperative` | Cap=1/3 | NetVoI+DP | 0.320 | 62.3 | 42.7 | 32.0 | 33.9 | 3.77 | - |
| `cooperative` | Cap=1/3 | SC-Naor (5C) | 1.054 | 68.3 | 36.8 | 50.7 | 34.2 | 4.43 | - |
| `cooperative` | Cap=1/3 | Joint-Greedy+DP | 1.578 | 65.2 | 46.4 | 41.7 | 31.2 | 1.04 | - |
| `cooperative` | Cap=1/3 | Cascade+DP | 0.930 | 66.9 | 38.0 | 53.3 | 33.2 | 3.78 | - |
| `cooperative` | Cap=1/3 | CoVoI | 0.992 | 67.1 | 38.4 | 51.7 | 33.8 | 3.71 | - |
| `cooperative` | Cap=1/3 | CoVoI-Merged | 1.332 | 66.9 | 39.5 | 51.6 | 33.1 | 2.42 | - |
| `cooperative` | Cap=1/3 | CoVoI-Guard | 0.992 | 67.1 | 38.4 | 51.7 | 33.8 | 3.71 | False (0.8716) |
| `cooperative` | Cap=1/3 | CoVoI-Full | 1.332 | 66.9 | 39.5 | 51.6 | 33.1 | 2.42 | False (0.7673) |
| `verbose_hedged` | Cap=2/2 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 | - |
| `verbose_hedged` | Cap=2/2 | KL-PBD+ | 3.370 | 76.1 | 14.1 | 0.0 | 78.5 | 0.40 | - |
| `verbose_hedged` | Cap=2/2 | NetVoI+DP | 3.025 | 76.9 | 12.0 | 32.0 | 79.1 | 0.39 | - |
| `verbose_hedged` | Cap=2/2 | SC-Naor (5C) | 3.295 | 75.9 | 13.6 | 0.5 | 79.5 | 0.41 | - |
| `verbose_hedged` | Cap=2/2 | Joint-Greedy+DP | 3.556 | 77.7 | 10.4 | 1.3 | 82.7 | 0.40 | - |
| `verbose_hedged` | Cap=2/2 | Cascade+DP | 2.600 | 76.1 | 14.5 | 53.3 | 77.0 | 0.38 | - |
| `verbose_hedged` | Cap=2/2 | CoVoI | 3.468 | 77.5 | 10.7 | 5.2 | 82.9 | 0.41 | - |
| `verbose_hedged` | Cap=2/2 | CoVoI-Merged | 3.461 | 77.2 | 11.8 | 2.4 | 82.0 | 0.40 | - |
| `verbose_hedged` | Cap=2/2 | CoVoI-Guard | 3.468 | 77.5 | 10.7 | 5.2 | 82.9 | 0.41 | False (None) |
| `verbose_hedged` | Cap=2/2 | CoVoI-Full | 3.461 | 77.2 | 11.8 | 2.4 | 82.0 | 0.40 | False (None) |
| `verbose_hedged` | Cap=1/3 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 | - |
| `verbose_hedged` | Cap=1/3 | KL-PBD+ | 0.204 | 54.7 | 50.2 | 0.0 | 31.9 | 0.78 | - |
| `verbose_hedged` | Cap=1/3 | NetVoI+DP | 0.183 | 57.6 | 44.6 | 32.0 | 33.5 | 0.98 | - |
| `verbose_hedged` | Cap=1/3 | SC-Naor (5C) | -0.927 | 56.5 | 47.5 | 12.7 | 33.7 | 5.11 | - |
| `verbose_hedged` | Cap=1/3 | Joint-Greedy+DP | -0.507 | 54.5 | 44.6 | 39.1 | 33.2 | 0.90 | - |
| `verbose_hedged` | Cap=1/3 | Cascade+DP | 0.057 | 58.5 | 44.8 | 53.3 | 33.5 | 0.93 | - |
| `verbose_hedged` | Cap=1/3 | CoVoI | 0.027 | 58.2 | 44.8 | 50.5 | 33.5 | 0.95 | - |
| `verbose_hedged` | Cap=1/3 | CoVoI-Merged | -0.240 | 56.0 | 56.2 | 47.0 | 32.9 | 0.64 | - |
| `verbose_hedged` | Cap=1/3 | CoVoI-Guard | 0.027 | 58.2 | 44.8 | 50.5 | 33.5 | 0.95 | False (0.1717) |
| `verbose_hedged` | Cap=1/3 | CoVoI-Full | -0.240 | 56.0 | 56.2 | 47.0 | 32.9 | 0.64 | False (0.1812) |
| `evasive` | Cap=2/2 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 | - |
| `evasive` | Cap=2/2 | KL-PBD+ | 3.370 | 76.1 | 14.1 | 0.0 | 78.5 | 0.40 | - |
| `evasive` | Cap=2/2 | NetVoI+DP | 3.217 | 77.3 | 14.3 | 32.0 | 75.0 | 0.37 | - |
| `evasive` | Cap=2/2 | SC-Naor (5C) | 3.438 | 76.7 | 14.8 | 8.1 | 76.2 | 0.39 | - |
| `evasive` | Cap=2/2 | Joint-Greedy+DP | 3.470 | 77.1 | 13.2 | 4.9 | 79.1 | 0.39 | - |
| `evasive` | Cap=2/2 | Cascade+DP | 2.882 | 76.8 | 17.7 | 53.3 | 71.7 | 0.35 | - |
| `evasive` | Cap=2/2 | CoVoI | 3.456 | 77.5 | 14.5 | 17.2 | 76.1 | 0.37 | - |
| `evasive` | Cap=2/2 | CoVoI-Merged | 3.479 | 77.5 | 13.6 | 11.5 | 78.6 | 0.39 | - |
| `evasive` | Cap=2/2 | CoVoI-Guard | 3.456 | 77.5 | 14.5 | 17.2 | 76.1 | 0.37 | False (None) |
| `evasive` | Cap=2/2 | CoVoI-Full | 3.456 | 77.5 | 14.5 | 17.2 | 76.1 | 0.37 | False (None) |
| `evasive` | Cap=1/3 | Direct-ACT | -2.600 | 37.0 | 100.0 | 0.0 | 0.0 | 0.00 | - |
| `evasive` | Cap=1/3 | KL-PBD+ | 0.204 | 54.7 | 50.2 | 0.0 | 31.9 | 0.78 | - |
| `evasive` | Cap=1/3 | NetVoI+DP | 0.113 | 58.9 | 41.2 | 32.0 | 33.5 | 2.16 | - |
| `evasive` | Cap=1/3 | SC-Naor (5C) | -0.223 | 61.3 | 40.4 | 46.9 | 33.3 | 4.27 | - |
| `evasive` | Cap=1/3 | Joint-Greedy+DP | 0.368 | 58.9 | 45.2 | 40.9 | 32.1 | 0.87 | - |
| `evasive` | Cap=1/3 | Cascade+DP | 0.269 | 61.0 | 39.5 | 53.3 | 32.1 | 2.02 | - |
| `evasive` | Cap=1/3 | CoVoI | 0.291 | 61.0 | 39.5 | 52.3 | 32.2 | 2.00 | - |
| `evasive` | Cap=1/3 | CoVoI-Merged | 0.421 | 60.6 | 41.4 | 51.2 | 32.1 | 1.31 | - |
| `evasive` | Cap=1/3 | CoVoI-Guard | 0.291 | 61.0 | 39.5 | 52.3 | 32.2 | 2.00 | False (0.0623) |
| `evasive` | Cap=1/3 | CoVoI-Full | 0.291 | 61.0 | 39.5 | 52.3 | 32.2 | 2.00 | False (0.0623) |
