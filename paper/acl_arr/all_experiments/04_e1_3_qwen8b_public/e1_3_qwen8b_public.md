# E1-3: Qwen/Qwen3-8B -> DeepSeek-V3.2 Public Domain Evaluation

## Probe Quality Summary (`Qwen/Qwen3-8B`)

| Domain | Split | N | Diag Parse % | Post Parse % | ObsMiss Under % | ObsMiss Clear % | Greedy Acc % | Greedy Under % | Post Under % | ASK Lift % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mediq_test_disjoint` | cal | 60 | 100.0 | 100.0 | 90.0 | 33.3 | 46.7 | 46.7 | 50.0 | +3.3 |
| `mediq_test_disjoint` | test | 180 | 100.0 | 100.0 | 84.4 | 37.8 | 53.9 | 48.9 | 54.4 | +5.6 |
| `contractnli_triage` | cal | 60 | 100.0 | 100.0 | 86.7 | 46.7 | 55.0 | 30.0 | 56.7 | +26.7 |
| `contractnli_triage` | test | 300 | 100.0 | 100.0 | 95.3 | 44.7 | 57.0 | 28.7 | 56.0 | +27.3 |

## Setup A Results (`Qwen/Qwen3-8B` Front-End -> Cached `DeepSeek-V3.2` Specialist)

| Domain | Protocol | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | Direct-ACT | -2.889 | 35.6 | 100.0 | 0.0 | 0.0 | 0.00 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | KL-PBD+ | 3.527 | 79.4 | 0.0 | 0.0 | 97.8 | 0.50 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | NetVoI+DP | 2.603 | 78.3 | 3.0 | 48.9 | 96.7 | 0.48 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | SC-Naor (5C) | 3.400 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | Joint-Greedy+DP | 3.400 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | Cascade+DP | 2.436 | 78.3 | 3.0 | 61.1 | 96.1 | 0.48 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | CoVoI | 3.400 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | CoVoI-Merged | 3.575 | 80.0 | 0.0 | 0.0 | 100.0 | 0.50 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | CoVoI-Guard | 3.400 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | independent_clarify | Cap=2/2 | CoVoI-Full | 3.575 | 80.0 | 0.0 | 0.0 | 100.0 | 0.50 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | Direct-ACT | -2.889 | 35.6 | 100.0 | 0.0 | 0.0 | 0.00 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | KL-PBD+ | -0.656 | 50.6 | 47.8 | 0.0 | 32.2 | 0.84 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | NetVoI+DP | -0.126 | 57.2 | 35.8 | 48.9 | 35.0 | 0.71 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | SC-Naor (5C) | -1.150 | 53.9 | 38.8 | 7.8 | 35.6 | 4.11 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | Joint-Greedy+DP | 0.060 | 56.1 | 38.8 | 12.2 | 36.7 | 0.84 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | Cascade+DP | -0.001 | 58.9 | 37.3 | 61.1 | 35.6 | 0.73 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | CoVoI | -0.123 | 55.0 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | CoVoI-Merged | 0.308 | 59.4 | 46.3 | 50.0 | 36.1 | 0.42 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | CoVoI-Guard | -0.123 | 55.0 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | independent_clarify | Cap=1/3 | CoVoI-Full | -0.123 | 55.0 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | Direct-ACT | -2.889 | 35.6 | 100.0 | 0.0 | 0.0 | 0.00 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | KL-PBD+ | 2.908 | 76.1 | 0.0 | 0.0 | 96.1 | 0.50 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | NetVoI+DP | 2.302 | 76.7 | 4.5 | 48.9 | 95.6 | 0.48 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | SC-Naor (5C) | 2.861 | 76.1 | 1.5 | 0.0 | 97.8 | 0.49 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | Joint-Greedy+DP | 2.734 | 75.6 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | Cascade+DP | 2.436 | 78.3 | 3.0 | 61.1 | 96.1 | 0.48 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | CoVoI | 2.734 | 75.6 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | CoVoI-Merged | 2.797 | 76.1 | 0.0 | 0.0 | 100.0 | 0.50 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | CoVoI-Guard | 2.734 | 75.6 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | shared_handoff | Cap=2/2 | CoVoI-Full | 2.797 | 76.1 | 0.0 | 0.0 | 100.0 | 0.50 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | Direct-ACT | -2.889 | 35.6 | 100.0 | 0.0 | 0.0 | 0.00 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | KL-PBD+ | -0.656 | 50.6 | 47.8 | 0.0 | 32.2 | 0.84 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | NetVoI+DP | -0.126 | 57.2 | 35.8 | 48.9 | 35.0 | 0.71 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | SC-Naor (5C) | -1.228 | 53.3 | 38.8 | 7.8 | 35.6 | 3.99 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | Joint-Greedy+DP | -0.162 | 55.0 | 38.8 | 12.2 | 36.7 | 0.84 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | Cascade+DP | -0.001 | 58.9 | 37.3 | 61.1 | 35.6 | 0.73 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | CoVoI | -0.234 | 54.4 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | CoVoI-Merged | 0.086 | 58.3 | 46.3 | 50.0 | 36.1 | 0.42 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | CoVoI-Guard | -0.234 | 54.4 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | shared_handoff | Cap=1/3 | CoVoI-Full | -0.234 | 54.4 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | Direct-ACT | -2.889 | 35.6 | 100.0 | 0.0 | 0.0 | 0.00 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | KL-PBD+ | 2.794 | 79.4 | 0.0 | 0.0 | 97.8 | 0.50 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | NetVoI+DP | 2.353 | 78.3 | 3.0 | 48.9 | 96.7 | 0.48 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | SC-Naor (5C) | 2.675 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | Joint-Greedy+DP | 2.675 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | Cascade+DP | 2.319 | 78.3 | 3.0 | 61.1 | 96.1 | 0.48 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | CoVoI | 2.675 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | CoVoI-Merged | 2.825 | 80.0 | 0.0 | 0.0 | 100.0 | 0.50 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | CoVoI-Guard | 2.675 | 78.9 | 1.5 | 0.0 | 98.3 | 0.49 |
| `mediq_test_disjoint` | rework_charged | Cap=2/2 | CoVoI-Full | 2.825 | 80.0 | 0.0 | 0.0 | 100.0 | 0.50 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | Direct-ACT | -2.889 | 35.6 | 100.0 | 0.0 | 0.0 | 0.00 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | KL-PBD+ | -0.798 | 50.6 | 47.8 | 0.0 | 32.2 | 0.84 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | NetVoI+DP | -0.226 | 57.2 | 35.8 | 48.9 | 35.0 | 0.71 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | SC-Naor (5C) | -1.275 | 53.9 | 38.8 | 7.8 | 35.6 | 4.11 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | Joint-Greedy+DP | -0.123 | 56.1 | 38.8 | 12.2 | 36.7 | 0.84 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | Cascade+DP | -0.076 | 58.9 | 37.3 | 61.1 | 35.6 | 0.73 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | CoVoI | -0.298 | 55.0 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | CoVoI-Merged | 0.125 | 59.4 | 46.3 | 50.0 | 36.1 | 0.42 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | CoVoI-Guard | -0.298 | 55.0 | 38.8 | 14.4 | 36.1 | 0.77 |
| `mediq_test_disjoint` | rework_charged | Cap=1/3 | CoVoI-Full | -0.298 | 55.0 | 38.8 | 14.4 | 36.1 | 0.77 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | KL-PBD+ | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | NetVoI+DP | 3.902 | 84.3 | 0.0 | 36.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | SC-Naor (5C) | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | Joint-Greedy+DP | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | Cascade+DP | 3.392 | 84.3 | 0.0 | 70.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | CoVoI | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | CoVoI-Merged | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | CoVoI-Guard | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=2/2 | CoVoI-Full | 4.442 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | KL-PBD+ | -0.894 | 49.0 | 67.9 | 0.0 | 34.0 | 0.67 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | NetVoI+DP | -1.123 | 52.3 | 66.1 | 36.0 | 35.3 | 1.35 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | SC-Naor (5C) | -1.364 | 55.3 | 60.7 | 42.3 | 34.7 | 4.27 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | Joint-Greedy+DP | -0.915 | 51.7 | 70.5 | 31.0 | 35.3 | 0.59 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | Cascade+DP | -0.804 | 55.0 | 66.1 | 70.0 | 35.0 | 0.17 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | CoVoI | -0.829 | 52.3 | 69.6 | 33.0 | 35.3 | 0.63 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | CoVoI-Merged | -0.791 | 53.0 | 69.6 | 39.0 | 35.3 | 0.66 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | CoVoI-Guard | -0.829 | 52.3 | 69.6 | 33.0 | 35.3 | 0.63 |
| `contractnli_triage` | independent_clarify | Cap=1/3 | CoVoI-Full | -0.829 | 52.3 | 69.6 | 33.0 | 35.3 | 0.63 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | KL-PBD+ | -2.219 | 44.7 | 58.9 | 0.0 | 48.0 | 0.25 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | NetVoI+DP | 1.978 | 74.7 | 0.9 | 36.0 | 99.7 | 0.50 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | SC-Naor (5C) | 0.534 | 63.7 | 8.9 | 4.7 | 89.3 | 0.48 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | Joint-Greedy+DP | -1.978 | 48.0 | 58.9 | 31.3 | 46.3 | 0.23 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | Cascade+DP | 3.192 | 83.3 | 0.0 | 70.0 | 100.0 | 0.50 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | CoVoI | 0.345 | 62.7 | 11.6 | 4.7 | 88.3 | 0.44 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | CoVoI-Merged | 0.393 | 63.3 | 10.7 | 4.7 | 91.3 | 0.45 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | CoVoI-Guard | 0.345 | 62.7 | 11.6 | 4.7 | 88.3 | 0.44 |
| `contractnli_triage` | shared_handoff | Cap=2/2 | CoVoI-Full | 0.345 | 62.7 | 11.6 | 4.7 | 88.3 | 0.44 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | KL-PBD+ | -2.208 | 42.3 | 67.0 | 0.0 | 33.3 | 0.64 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | NetVoI+DP | -2.657 | 44.0 | 68.8 | 36.0 | 32.7 | 1.25 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | SC-Naor (5C) | -2.275 | 48.0 | 66.1 | 41.3 | 34.0 | 2.48 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | Joint-Greedy+DP | -3.135 | 39.7 | 88.4 | 49.0 | 16.7 | 0.26 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | Cascade+DP | -0.844 | 54.7 | 66.1 | 70.0 | 34.7 | 0.15 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | CoVoI | -2.390 | 44.3 | 73.2 | 35.3 | 33.7 | 0.59 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | CoVoI-Merged | -2.307 | 45.0 | 74.1 | 42.7 | 31.7 | 0.56 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | CoVoI-Guard | -2.390 | 44.3 | 73.2 | 35.3 | 33.7 | 0.59 |
| `contractnli_triage` | shared_handoff | Cap=1/3 | CoVoI-Full | -2.390 | 44.3 | 73.2 | 35.3 | 33.7 | 0.59 |
| `contractnli_triage` | rework_charged | Cap=2/2 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `contractnli_triage` | rework_charged | Cap=2/2 | KL-PBD+ | 3.692 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | NetVoI+DP | 3.467 | 84.3 | 0.0 | 36.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | SC-Naor (5C) | 3.692 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | Joint-Greedy+DP | 3.692 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | Cascade+DP | 3.357 | 84.3 | 0.0 | 70.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | CoVoI | 3.692 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | CoVoI-Merged | 3.692 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | CoVoI-Guard | 3.692 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=2/2 | CoVoI-Full | 3.692 | 84.3 | 0.0 | 0.0 | 100.0 | 0.50 |
| `contractnli_triage` | rework_charged | Cap=1/3 | Direct-ACT | -3.867 | 30.7 | 100.0 | 0.0 | 0.0 | 0.00 |
| `contractnli_triage` | rework_charged | Cap=1/3 | KL-PBD+ | -1.154 | 49.0 | 67.9 | 0.0 | 34.0 | 0.67 |
| `contractnli_triage` | rework_charged | Cap=1/3 | NetVoI+DP | -1.448 | 52.3 | 66.1 | 36.0 | 35.3 | 1.35 |
| `contractnli_triage` | rework_charged | Cap=1/3 | SC-Naor (5C) | -1.594 | 55.3 | 60.7 | 42.3 | 34.7 | 4.27 |
| `contractnli_triage` | rework_charged | Cap=1/3 | Joint-Greedy+DP | -1.265 | 51.7 | 70.5 | 31.0 | 35.3 | 0.59 |
| `contractnli_triage` | rework_charged | Cap=1/3 | Cascade+DP | -0.809 | 55.0 | 66.1 | 70.0 | 35.0 | 0.17 |
| `contractnli_triage` | rework_charged | Cap=1/3 | CoVoI | -1.163 | 52.3 | 69.6 | 33.0 | 35.3 | 0.63 |
| `contractnli_triage` | rework_charged | Cap=1/3 | CoVoI-Merged | -1.131 | 53.0 | 69.6 | 39.0 | 35.3 | 0.66 |
| `contractnli_triage` | rework_charged | Cap=1/3 | CoVoI-Guard | -1.163 | 52.3 | 69.6 | 33.0 | 35.3 | 0.63 |
| `contractnli_triage` | rework_charged | Cap=1/3 | CoVoI-Full | -1.163 | 52.3 | 69.6 | 33.0 | 35.3 | 0.63 |
