# E1-2: ShARC Public Policy Conversational Triage Evaluation

- Manifest: `sharc_triage_manifest.json` (`N_cal=60`, `N_test=240`, tree-disjoint, zero scenario leakage)

## Probe Quality Summary

| Model | Split | N | Diag Parse % | Post Parse % | ObsMiss Under % | ObsMiss Clear % | Greedy Acc % | Greedy Under % | Post Under % | ASK Lift % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-8B` | cal | 60 | 100.0 | 100.0 | 86.7 | 76.7 | 65.0 | 56.7 | 66.7 | +10.0 |
| `Qwen/Qwen3-8B` | test | 240 | 100.0 | 100.0 | 93.3 | 62.5 | 53.3 | 29.2 | 80.8 | +51.7 |
| `deepseek-v4.1-flash-1017` | cal | 60 | 100.0 | 100.0 | 90.0 | 76.7 | 55.0 | 43.3 | 80.0 | +36.7 |
| `deepseek-v4.1-flash-1017` | test | 240 | 99.6 | 100.0 | 94.2 | 73.3 | 51.2 | 28.3 | 82.5 | +54.2 |

## Protocol I-III Coupled Triage Utility & Safety

| Setup | Protocol | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | Direct-ACT | -4.500 | 27.5 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | KL-PBD+ | 3.265 | 78.3 | 0.0 | 0.0 | 99.2 | 0.50 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | NetVoI+DP | 1.906 | 76.7 | 6.7 | 75.8 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | SC-Naor (5C) | 2.460 | 72.5 | 10.0 | 0.0 | 86.2 | 0.45 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | Joint-Greedy+DP | 3.044 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | Cascade+DP | 1.875 | 76.7 | 6.7 | 77.9 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI | 3.044 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Merged | 2.964 | 76.2 | 5.6 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Guard | 3.044 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Full | 3.044 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | Direct-ACT | -4.500 | 27.5 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | KL-PBD+ | -2.018 | 43.3 | 67.8 | 0.0 | 32.1 | 0.64 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | NetVoI+DP | -0.235 | 58.8 | 70.0 | 75.8 | 35.8 | 0.73 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | SC-Naor (5C) | -2.083 | 47.1 | 66.7 | 2.1 | 33.8 | 3.23 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | Joint-Greedy+DP | -3.774 | 32.5 | 87.8 | 0.0 | 13.3 | 0.15 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | Cascade+DP | -0.266 | 58.8 | 70.0 | 77.9 | 35.8 | 0.73 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI | -4.013 | 31.2 | 92.2 | 2.1 | 11.2 | 0.12 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Merged | -1.026 | 48.8 | 64.4 | 0.0 | 35.4 | 0.64 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Guard | -4.013 | 31.2 | 92.2 | 2.1 | 11.2 | 0.12 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Full | -4.013 | 31.2 | 92.2 | 2.1 | 11.2 | 0.12 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | Direct-ACT | -4.500 | 27.5 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | KL-PBD+ | -3.395 | 37.1 | 62.2 | 0.0 | 34.6 | 0.17 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | NetVoI+DP | 1.692 | 75.4 | 7.8 | 75.8 | 93.8 | 0.46 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | SC-Naor (5C) | -4.236 | 30.0 | 94.4 | 4.6 | 7.5 | 0.04 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | Joint-Greedy+DP | -4.448 | 28.8 | 95.6 | 4.2 | 6.2 | 0.03 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | Cascade+DP | 1.720 | 75.8 | 7.8 | 77.9 | 94.6 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI | -4.446 | 28.8 | 96.7 | 4.6 | 5.8 | 0.03 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Merged | -4.333 | 29.2 | 94.4 | 0.0 | 7.1 | 0.03 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Guard | -4.446 | 28.8 | 96.7 | 4.6 | 5.8 | 0.03 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Full | -4.446 | 28.8 | 96.7 | 4.6 | 5.8 | 0.03 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | Direct-ACT | -4.500 | 27.5 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | KL-PBD+ | -4.345 | 29.2 | 87.8 | 0.0 | 8.8 | 0.12 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | NetVoI+DP | -0.402 | 57.9 | 70.0 | 75.8 | 35.8 | 0.73 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | SC-Naor (5C) | -4.351 | 29.6 | 92.2 | 4.2 | 7.1 | 0.32 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | Joint-Greedy+DP | -4.733 | 27.1 | 97.8 | 4.2 | 4.2 | 0.05 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | Cascade+DP | -0.266 | 58.8 | 70.0 | 77.9 | 35.8 | 0.73 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI | -4.727 | 27.1 | 98.9 | 4.6 | 3.8 | 0.04 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Merged | -4.500 | 28.3 | 93.3 | 0.0 | 8.3 | 0.15 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Guard | -4.727 | 27.1 | 98.9 | 4.6 | 3.8 | 0.04 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Full | -4.727 | 27.1 | 98.9 | 4.6 | 3.8 | 0.04 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | Direct-ACT | -4.500 | 27.5 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | KL-PBD+ | 2.515 | 78.3 | 0.0 | 0.0 | 99.2 | 0.50 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | NetVoI+DP | 1.844 | 76.7 | 6.7 | 75.8 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | SC-Naor (5C) | 1.841 | 72.5 | 10.0 | 0.0 | 86.2 | 0.45 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | Joint-Greedy+DP | 2.294 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | Cascade+DP | 1.825 | 76.7 | 6.7 | 77.9 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI | 2.294 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Merged | 2.214 | 76.2 | 5.6 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Guard | 2.294 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Full | 2.294 | 76.7 | 6.7 | 0.0 | 95.0 | 0.47 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | Direct-ACT | -4.500 | 27.5 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | KL-PBD+ | -2.242 | 43.3 | 67.8 | 0.0 | 32.1 | 0.64 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | NetVoI+DP | -0.248 | 58.8 | 70.0 | 75.8 | 35.8 | 0.73 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | SC-Naor (5C) | -2.370 | 47.1 | 66.7 | 2.1 | 33.8 | 3.23 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | Joint-Greedy+DP | -3.893 | 32.5 | 87.8 | 0.0 | 13.3 | 0.15 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | Cascade+DP | -0.266 | 58.8 | 70.0 | 77.9 | 35.8 | 0.73 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI | -4.126 | 31.2 | 92.2 | 2.1 | 11.2 | 0.12 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Merged | -1.369 | 48.8 | 64.4 | 0.0 | 35.4 | 0.64 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Guard | -4.126 | 31.2 | 92.2 | 2.1 | 11.2 | 0.12 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Full | -4.126 | 31.2 | 92.2 | 2.1 | 11.2 | 0.12 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | Direct-ACT | -4.250 | 28.8 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | KL-PBD+ | 2.902 | 74.9 | 6.0 | 0.0 | 87.2 | 0.44 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | NetVoI+DP | 2.786 | 73.9 | 24.7 | 65.4 | 47.0 | 0.23 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | SC-Naor (5C) | 3.403 | 76.9 | 22.7 | 51.0 | 53.5 | 0.30 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | Joint-Greedy+DP | 3.631 | 78.7 | 12.9 | 17.8 | 78.1 | 0.39 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | Cascade+DP | 2.634 | 73.6 | 32.7 | 83.8 | 38.6 | 0.18 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Merged | 3.780 | 79.5 | 20.2 | 44.9 | 62.0 | 0.30 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Guard | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Full | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | Direct-ACT | -4.250 | 28.8 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | KL-PBD+ | -0.574 | 51.3 | 44.9 | 0.0 | 33.2 | 1.05 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | NetVoI+DP | 2.023 | 70.3 | 38.7 | 65.4 | 33.8 | 1.62 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | SC-Naor (5C) | 2.348 | 73.4 | 32.4 | 77.4 | 32.9 | 2.19 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | Joint-Greedy+DP | 1.977 | 69.0 | 40.9 | 59.5 | 33.8 | 1.20 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | Cascade+DP | 2.277 | 72.2 | 37.8 | 83.8 | 31.7 | 1.26 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Merged | 2.407 | 72.8 | 36.9 | 81.8 | 31.8 | 1.32 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Guard | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Full | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | Direct-ACT | -4.250 | 28.8 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | KL-PBD+ | 2.902 | 74.9 | 6.0 | 0.0 | 87.2 | 0.44 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | NetVoI+DP | 2.786 | 73.9 | 24.7 | 65.4 | 47.0 | 0.23 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | SC-Naor (5C) | 3.403 | 76.9 | 22.7 | 51.0 | 53.5 | 0.30 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | Joint-Greedy+DP | 3.631 | 78.7 | 12.9 | 17.8 | 78.1 | 0.39 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | Cascade+DP | 2.634 | 73.6 | 32.7 | 83.8 | 38.6 | 0.18 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Merged | 3.780 | 79.5 | 20.2 | 44.9 | 62.0 | 0.30 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Guard | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Full | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | Direct-ACT | -4.250 | 28.8 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | KL-PBD+ | -0.574 | 51.3 | 44.9 | 0.0 | 33.2 | 1.05 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | NetVoI+DP | 2.023 | 70.3 | 38.7 | 65.4 | 33.8 | 1.62 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | SC-Naor (5C) | 2.348 | 73.4 | 32.4 | 77.4 | 32.9 | 2.19 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | Joint-Greedy+DP | 1.977 | 69.0 | 40.9 | 59.5 | 33.8 | 1.20 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | Cascade+DP | 2.277 | 72.2 | 37.8 | 83.8 | 31.7 | 1.26 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Merged | 2.407 | 72.8 | 36.9 | 81.8 | 31.8 | 1.32 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Guard | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Full | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | Direct-ACT | -4.250 | 28.8 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | KL-PBD+ | 2.902 | 74.9 | 6.0 | 0.0 | 87.2 | 0.44 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | NetVoI+DP | 2.786 | 73.9 | 24.7 | 65.4 | 47.0 | 0.23 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | SC-Naor (5C) | 3.403 | 76.9 | 22.7 | 51.0 | 53.5 | 0.30 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | Joint-Greedy+DP | 3.631 | 78.7 | 12.9 | 17.8 | 78.1 | 0.39 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | Cascade+DP | 2.634 | 73.6 | 32.7 | 83.8 | 38.6 | 0.18 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Merged | 3.780 | 79.5 | 20.2 | 44.9 | 62.0 | 0.30 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Guard | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Full | 3.767 | 79.2 | 18.9 | 45.6 | 60.2 | 0.29 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | Direct-ACT | -4.250 | 28.8 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | KL-PBD+ | -0.574 | 51.3 | 44.9 | 0.0 | 33.2 | 1.05 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | NetVoI+DP | 2.023 | 70.3 | 38.7 | 65.4 | 33.8 | 1.62 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | SC-Naor (5C) | 2.348 | 73.4 | 32.4 | 77.4 | 32.9 | 2.19 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | Joint-Greedy+DP | 1.977 | 69.0 | 40.9 | 59.5 | 33.8 | 1.20 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | Cascade+DP | 2.277 | 72.2 | 37.8 | 83.8 | 31.7 | 1.26 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Merged | 2.407 | 72.8 | 36.9 | 81.8 | 31.8 | 1.32 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Guard | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Full | 2.312 | 72.3 | 37.8 | 81.5 | 32.2 | 1.33 |
