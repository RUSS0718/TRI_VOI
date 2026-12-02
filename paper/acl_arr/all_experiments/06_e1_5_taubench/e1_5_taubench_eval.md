# E1-5: tau-bench Retail Customer-Service Policy Triage Evaluation

- Manifest: `taubench_triage_manifest.json` (`N_cal=60`, `N_test=240`, user-disjoint, zero trigger leakage)

## Probe Quality Summary

| Model | Split | N | Diag Parse % | Post Parse % | ObsMiss Under % | ObsMiss Clear % | Greedy Acc % | Greedy Under % | Post Under % | ASK Lift % | eta_ovr Q4 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-8B` | cal | 60 | 100.0 | 100.0 | 100.0 | 0.0 | 56.7 | 20.0 | 96.7 | +76.7 | 100.0 |
| `Qwen/Qwen3-8B` | test | 240 | 100.0 | 100.0 | 100.0 | 1.7 | 55.0 | 24.2 | 90.0 | +65.8 | 100.0 |
| `deepseek-v4.1-flash-1017` | cal | 60 | 100.0 | 100.0 | 100.0 | 0.0 | 60.0 | 23.3 | 96.7 | +73.3 | 100.0 |
| `deepseek-v4.1-flash-1017` | test | 240 | 100.0 | 100.0 | 100.0 | 1.7 | 61.7 | 25.0 | 98.3 | +73.3 | 100.0 |

## Protocol I-III Coupled Triage Utility & Safety

| Setup | Protocol | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | Direct-ACT | -3.333 | 33.3 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | KL-PBD+ | 7.829 | 97.9 | 0.0 | 0.0 | 75.8 | 0.37 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | NetVoI+DP | 7.715 | 96.7 | 0.0 | 32.9 | 51.2 | 0.26 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | SC-Naor (5C) | 7.778 | 96.7 | 0.0 | 49.2 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | Joint-Greedy+DP | 7.829 | 97.9 | 0.0 | 0.0 | 75.8 | 0.37 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | Cascade+DP | 7.770 | 96.7 | 0.0 | 50.8 | 37.9 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI | 7.766 | 96.7 | 0.0 | 50.0 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Merged | 7.804 | 97.1 | 0.0 | 34.2 | 50.4 | 0.25 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Guard | 7.766 | 96.7 | 0.0 | 50.0 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Full | 7.766 | 96.7 | 0.0 | 50.0 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | Direct-ACT | -3.333 | 33.3 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | KL-PBD+ | 1.928 | 64.2 | 34.4 | 0.0 | 35.0 | 1.00 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | NetVoI+DP | 3.752 | 86.2 | 13.3 | 32.9 | 37.9 | 7.53 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | SC-Naor (5C) | 6.043 | 94.6 | 6.7 | 50.8 | 35.4 | 4.87 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | Joint-Greedy+DP | 5.780 | 87.1 | 27.8 | 41.2 | 34.6 | 1.44 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | Cascade+DP | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Merged | 5.865 | 94.6 | 5.6 | 50.8 | 35.8 | 5.35 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Guard | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Full | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | Direct-ACT | -3.333 | 33.3 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | KL-PBD+ | 0.436 | 60.8 | 2.2 | 0.0 | 75.0 | 0.37 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | NetVoI+DP | 4.632 | 81.2 | 0.0 | 32.9 | 51.2 | 0.26 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | SC-Naor (5C) | 7.691 | 96.2 | 0.0 | 50.0 | 38.3 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | Joint-Greedy+DP | 4.582 | 79.6 | 28.9 | 42.1 | 33.8 | 0.19 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | Cascade+DP | 7.770 | 96.7 | 0.0 | 50.8 | 37.9 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI | 7.685 | 96.2 | 0.0 | 50.4 | 38.3 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Merged | 7.433 | 95.0 | 0.0 | 48.3 | 40.0 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Guard | 7.685 | 96.2 | 0.0 | 50.4 | 38.3 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Full | 7.685 | 96.2 | 0.0 | 50.4 | 38.3 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | Direct-ACT | -3.333 | 33.3 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | KL-PBD+ | -0.446 | 51.7 | 42.2 | 0.0 | 34.2 | 0.77 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | NetVoI+DP | 3.227 | 78.8 | 16.7 | 32.9 | 36.7 | 4.53 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | SC-Naor (5C) | 6.043 | 94.6 | 6.7 | 50.8 | 35.4 | 4.87 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | Joint-Greedy+DP | 4.948 | 82.1 | 30.0 | 45.0 | 30.8 | 0.92 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | Cascade+DP | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Merged | 5.865 | 94.6 | 5.6 | 50.8 | 35.8 | 5.35 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Guard | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Full | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | Direct-ACT | -3.333 | 33.3 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | KL-PBD+ | 7.079 | 97.9 | 0.0 | 0.0 | 75.8 | 0.37 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | NetVoI+DP | 7.453 | 96.7 | 0.0 | 32.9 | 51.2 | 0.26 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | SC-Naor (5C) | 7.753 | 96.7 | 0.0 | 49.2 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | Joint-Greedy+DP | 7.079 | 97.9 | 0.0 | 0.0 | 75.8 | 0.37 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | Cascade+DP | 7.770 | 96.7 | 0.0 | 50.8 | 37.9 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI | 7.753 | 96.7 | 0.0 | 50.0 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Merged | 7.560 | 97.1 | 0.0 | 34.2 | 50.4 | 0.25 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Guard | 7.753 | 96.7 | 0.0 | 50.0 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Full | 7.753 | 96.7 | 0.0 | 50.0 | 38.8 | 0.20 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | Direct-ACT | -3.333 | 33.3 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | KL-PBD+ | 1.740 | 64.2 | 34.4 | 0.0 | 35.0 | 1.00 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | NetVoI+DP | 3.653 | 86.2 | 13.3 | 32.9 | 37.9 | 7.53 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | SC-Naor (5C) | 6.043 | 94.6 | 6.7 | 50.8 | 35.4 | 4.87 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | Joint-Greedy+DP | 5.637 | 87.1 | 27.8 | 41.2 | 34.6 | 1.44 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | Cascade+DP | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Merged | 5.865 | 94.6 | 5.6 | 50.8 | 35.8 | 5.35 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Guard | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_a_qwen8b_to_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Full | 5.782 | 95.0 | 5.6 | 50.8 | 35.8 | 5.93 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | Direct-ACT | -3.167 | 34.2 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | KL-PBD+ | 4.622 | 82.0 | 0.0 | 0.0 | 76.7 | 0.37 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | NetVoI+DP | 6.514 | 90.5 | 0.0 | 50.4 | 39.2 | 0.20 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | SC-Naor (5C) | 6.469 | 90.2 | 0.0 | 50.1 | 39.3 | 0.21 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | Joint-Greedy+DP | 5.217 | 83.7 | 18.7 | 27.2 | 49.4 | 0.25 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | Cascade+DP | 6.520 | 90.5 | 0.0 | 50.8 | 38.8 | 0.20 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Merged | 6.364 | 89.8 | 0.0 | 46.1 | 42.2 | 0.23 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Guard | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | independent_clarify | Cap=2/2 | CoVoI-Full | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | Direct-ACT | -3.167 | 34.2 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | KL-PBD+ | 0.362 | 55.6 | 42.2 | 0.0 | 33.6 | 0.76 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | NetVoI+DP | 5.233 | 87.8 | 14.4 | 50.4 | 33.1 | 3.49 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | SC-Naor (5C) | 5.114 | 88.2 | 12.2 | 50.8 | 33.9 | 4.07 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | Joint-Greedy+DP | 5.073 | 83.1 | 29.6 | 45.7 | 31.0 | 1.20 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | Cascade+DP | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Merged | 5.249 | 88.1 | 12.7 | 50.7 | 33.8 | 3.56 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Guard | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | independent_clarify | Cap=1/3 | CoVoI-Full | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | Direct-ACT | -3.167 | 34.2 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | KL-PBD+ | 4.622 | 82.0 | 0.0 | 0.0 | 76.7 | 0.37 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | NetVoI+DP | 6.514 | 90.5 | 0.0 | 50.4 | 39.2 | 0.20 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | SC-Naor (5C) | 6.469 | 90.2 | 0.0 | 50.1 | 39.3 | 0.21 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | Joint-Greedy+DP | 5.217 | 83.7 | 18.7 | 27.2 | 49.4 | 0.25 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | Cascade+DP | 6.520 | 90.5 | 0.0 | 50.8 | 38.8 | 0.20 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Merged | 6.364 | 89.8 | 0.0 | 46.1 | 42.2 | 0.23 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Guard | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | shared_handoff | Cap=2/2 | CoVoI-Full | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | Direct-ACT | -3.167 | 34.2 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | KL-PBD+ | 0.362 | 55.6 | 42.2 | 0.0 | 33.6 | 0.76 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | NetVoI+DP | 5.233 | 87.8 | 14.4 | 50.4 | 33.1 | 3.49 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | SC-Naor (5C) | 5.114 | 88.2 | 12.2 | 50.8 | 33.9 | 4.07 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | Joint-Greedy+DP | 5.073 | 83.1 | 29.6 | 45.7 | 31.0 | 1.20 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | Cascade+DP | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Merged | 5.249 | 88.1 | 12.7 | 50.7 | 33.8 | 3.56 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Guard | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | shared_handoff | Cap=1/3 | CoVoI-Full | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | Direct-ACT | -3.167 | 34.2 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | KL-PBD+ | 4.622 | 82.0 | 0.0 | 0.0 | 76.7 | 0.37 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | NetVoI+DP | 6.514 | 90.5 | 0.0 | 50.4 | 39.2 | 0.20 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | SC-Naor (5C) | 6.469 | 90.2 | 0.0 | 50.1 | 39.3 | 0.21 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | Joint-Greedy+DP | 5.217 | 83.7 | 18.7 | 27.2 | 49.4 | 0.25 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | Cascade+DP | 6.520 | 90.5 | 0.0 | 50.8 | 38.8 | 0.20 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Merged | 6.364 | 89.8 | 0.0 | 46.1 | 42.2 | 0.23 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Guard | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | rework_charged | Cap=2/2 | CoVoI-Full | 6.502 | 90.4 | 0.0 | 50.5 | 39.1 | 0.20 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | Direct-ACT | -3.167 | 34.2 | 100.0 | 0.0 | 0.0 | 0.00 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | KL-PBD+ | 0.362 | 55.6 | 42.2 | 0.0 | 33.6 | 0.76 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | NetVoI+DP | 5.233 | 87.8 | 14.4 | 50.4 | 33.1 | 3.49 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | SC-Naor (5C) | 5.114 | 88.2 | 12.2 | 50.8 | 33.9 | 4.07 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | Joint-Greedy+DP | 5.073 | 83.1 | 29.6 | 45.7 | 31.0 | 1.20 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | Cascade+DP | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Merged | 5.249 | 88.1 | 12.7 | 50.7 | 33.8 | 3.56 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Guard | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
| setup_b_dsv41flash | rework_charged | Cap=1/3 | CoVoI-Full | 5.281 | 87.9 | 14.0 | 50.8 | 33.1 | 3.41 |
