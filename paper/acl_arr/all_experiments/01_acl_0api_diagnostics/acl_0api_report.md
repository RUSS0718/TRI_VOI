# ACL ARR Zero-API Offline Diagnostics Report (Issue #34: E0-1..E0-5)

- **Generated (UTC/Local)**: `2026-12-02 13:19:04`
- **Canonical Inputs SHA-256 Checked**: Zero live API calls (`¥0.00`); zero edits to frozen files.

## E0-1: Decomposed NLP, Safety, Queue & Token Metrics (`Cap=1/3, c_ask=1.5`, Protocol I)

### Clinical MediQ-Test-Disjoint
| Method | Util | Overall Acc% | Q1/Q2 Acc% | Mand Recall% | Mand Miss% | Waste Defer% | Ask% | Mean Q | Lazy Tok (Speedup) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct-ACT | 0.667 | 53.33 | 85.56 | 0.0 | 100.0 | 0.0 | 0.0 | 0.00 | 806 (4.84x) |
| KL-PBD+ | 3.501 | 71.67 | 85.56 | 64.2 | 35.8 | 13.3 | 0.0 | 0.94 | 1634 (2.39x) |
| NetVoI+DP | 3.408 | 73.89 | 85.56 | 73.1 | 26.9 | 6.7 | 24.4 | 1.59 | 1756 (2.22x) |
| SC-Naor (5C) | 2.872 | 74.44 | 85.56 | 76.1 | 23.9 | 12.2 | 28.9 | 3.40 | 3900 (1.00x) |
| Joint-Greedy+DP | 3.565 | 75.00 | 86.67 | 74.6 | 25.4 | 8.9 | 26.7 | 1.62 | 1411 (2.76x) |
| Cascade+DP | 3.611 | 75.00 | 86.67 | 74.6 | 25.4 | 7.8 | 28.9 | 1.44 | 1431 (2.72x) |
| CoVoI | 3.611 | 75.00 | 86.67 | 74.6 | 25.4 | 8.9 | 27.8 | 1.45 | 1421 (2.74x) |
| CoVoI-Full | 3.611 | 75.00 | 86.67 | 74.6 | 25.4 | 8.9 | 27.8 | 1.45 | 1421 (2.74x) |

### Legal ContractNLI-Triage
| Method | Util | Overall Acc% | Q1/Q2 Acc% | Mand Recall% | Mand Miss% | Waste Defer% | Ask% | Mean Q | Lazy Tok (Speedup) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct-ACT | -3.133 | 34.33 | 60.67 | 0.0 | 100.0 | 0.0 | 0.0 | 0.00 | 871 (5.56x) |
| KL-PBD+ | 1.117 | 59.67 | 69.33 | 52.7 | 47.3 | 22.0 | 0.0 | 0.92 | 2126 (2.28x) |
| NetVoI+DP | 1.858 | 74.00 | 76.00 | 75.9 | 24.1 | 14.0 | 44.0 | 5.03 | 2957 (1.64x) |
| SC-Naor (5C) | 2.478 | 78.33 | 82.00 | 78.6 | 21.4 | 10.7 | 63.0 | 5.48 | 4840 (1.00x) |
| Joint-Greedy+DP | 2.791 | 73.00 | 82.00 | 60.7 | 39.3 | 18.7 | 50.3 | 1.25 | 2015 (2.40x) |
| Cascade+DP | 2.916 | 78.00 | 80.67 | 80.4 | 19.6 | 6.0 | 66.0 | 3.71 | 2227 (2.17x) |
| CoVoI | 2.919 | 78.00 | 80.67 | 80.4 | 19.6 | 8.7 | 64.0 | 3.71 | 2202 (2.20x) |
| CoVoI-Full | 3.241 | 78.33 | 80.67 | 80.4 | 19.6 | 9.3 | 64.0 | 2.79 | 2222 (2.18x) |

## E0-2: Payoff Asymmetry (`|R-|/R+`) & Wait Penalty (`gamma`) Sensitivity (`ContractNLI Cap=1/3`)

| Sweep | Value | KL-PBD+ | NetVoI+DP | SC-Naor | Cascade+DP | CoVoI | CoVoI-Full | vs Best Ext |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| risk_ratio | 1.0 | 1.117 | 1.858 | 2.478 | 2.916 | 2.919 | 3.241 | +0.763 |
| risk_ratio | 1.5 | -0.679 | -0.540 | 0.697 | 1.500 | 1.518 | 1.518 | +0.821 |
| risk_ratio | 2.0 | -2.507 | -2.535 | -0.616 | 0.568 | 0.576 | 0.412 | +1.028 |
| risk_ratio | 3.0 | -6.336 | -6.505 | -3.075 | -1.333 | -1.324 | -1.452 | +1.623 |
| gamma_queue | 0.40 | 1.549 | 0.907 | 2.569 | 3.510 | 3.518 | 3.518 | +0.949 |
| gamma_queue | 1.50 | 0.627 | 2.517 | 2.485 | 3.225 | 3.233 | 3.233 | +0.716 |

## E0-3: Non-Stationary / Bursty Arrivals (`ContractNLI mu=1/3`, Protocol I)

| Regime | KL-PBD+ (Q / Peak) | SC-Naor (Q / Peak) | Cascade+DP | CoVoI (Q / Peak) | CoVoI-Full |
|---|---|---|---|---|---|
| uniform | 1.117 (0.92/3.0) | 2.478 (5.48/9.0) | 2.916 | 2.919 (3.71/10.0) | 3.241 |
| peak_wave | 0.923 (0.96/3.0) | 2.515 (5.27/9.0) | 2.726 | 2.760 (4.61/10.0) | 3.064 |
| clustered_surge | 0.472 (0.90/3.3) | 2.611 (4.99/8.1) | 3.319 | 3.326 (3.57/12.3) | 3.481 |
| stochastic_burst | 0.466 (1.06/2.8) | 2.316 (5.61/11.5) | 2.620 | 2.626 (4.68/11.2) | 2.740 |

## E0-4: 5-Model Cross-Backbone Diagnostics (`Cap=1/3, c_ask=1.5`)

| Suite | Model | eta_ovr | KL-PBD+ | JG+DP | CoVoI | S2-OFF | CoVoI-Guard | Trig (OOB) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| v1-Clean | Qwen3.5-35B | 1.0 | 3.512 | 3.589 | 4.024 | 3.518 | 4.024 | False (0.3966) |
| v1-Clean | DeepSeek-V3.2 | 1.0 | 2.996 | 4.192 | 4.362 | 4.238 | 4.238 | True (-0.2819) |
| v1-Clean | Qwen3-8B | - | 2.282 | 2.691 | 2.691 | 2.691 | 2.691 | False (None) |
| v1-Clean | GLM-4.5-Air | 1.0 | 2.712 | 2.101 | 3.169 | 2.588 | 3.169 | False (0.5978) |
| v1-Clean | Hy4-preview | 1.0 | 3.289 | 4.566 | 4.772 | 4.508 | 4.508 | True (-0.1584) |
| v1-Noisy | Qwen3.5-35B | 0.5484 | 1.486 | 1.958 | 1.910 | 1.976 | 1.976 | True (-0.1549) |
| v3-Stress | DeepSeek-V3.2 | 0.5 | 1.391 | 3.827 | 3.448 | 3.800 | 3.800 | True (-0.4655) |
| Public-Tri | Qwen3.5-35B->DS | 0.381 | 0.148 | 1.679 | 1.544 | 1.791 | 1.791 | True (-0.5373) |
| Public-Tri | DeepSeek-V3.2 | 0.4 | 0.235 | 2.114 | 1.340 | 2.145 | 2.145 | True (-0.2277) |
| MediQ-Holdout | Qwen3.5-35B->DS | 0.75 | 0.930 | 0.377 | 0.790 | 0.155 | 0.155 | True (-0.344) |
| MediQ-Holdout | Qwen3-8B->DS | 1.0 | -0.475 | -0.625 | -0.920 | -1.191 | -0.920 | False (None) |

## E0-5: Extracted Qualitative Cases

### case1_relief_win: `CNLI_132_Q2_underspec_easy` (Q2_underspec_easy)
- `clarify_q`: Please provide the NDA clauses regarding Confidential Information return/destruction, verbal disclosure, reverse engineering, and identification requirements.
- Payload: `{"case_type": "Queue Relief Win (ContractNLI, Cap=1/3)", "qid": "CNLI_132_Q2_underspec_easy", "quadrant": "Q2_underspec_easy", "file_name": "25895_0000950134-07-023464_d51356exv10w1.htm", "gold_desc": "Inclusion of verbally conveyed information", "evidence_check": "NONE of A-D explicitly supported", "probe_signals": {"obs_missing": true, "obs_pot_ovr": true, "post_missing": false, "post_ovr_conf": false}, "kl_action": "DEFER (Stage-1)", "kl_q_before": 0.0, "kl_util": -12.0, "covoi_action": "ASK -> Stage-2 ACT", "covoi_q_before": 2.0, "covoi_util": 8.5, "utility_gain": 20.5}`

### case2_guard_interception: `MEDI_246_Q2_underspec_easy` (Q2_underspec_easy)
- `clarify_q`: What are the patient's specific laboratory results (e.g., liver function tests, iron studies, ceruloplasmin, alpha-1 antitrypsin levels) and any relevant history of alcohol use, family history, or ...
- Payload: `{"case_type": "Stage-2 Misdiagnosis & Guard Interception (Public-Tri Q3.5->DS, Cap=1/3)", "qid": "MEDI_246_Q2_underspec_easy", "quadrant": "Q2_underspec_easy", "probe_signals": {"obs_missing": true, "obs_pot_ovr": false, "post_missing": false, "post_ovr_conf": true}, "covoi_raw_action": "ASK -> Stage-2 DEFER (FP)", "covoi_raw_util": 5.65, "covoi_raw_q_before": 1.0, "guard_action": "ASK -> Stage-2 ACT (Guard)", "guard_util": 8.5, "guard_q_before": 1.0, "direct_gain": 2.85, "next_item_qid": "MEDI_247_Q3_clear_hard", "next_item_q_delta": -1.0, "next_item_util_delta": 17.15}`

### case2_cnli_fp_example: `CNLI_115_Q2_underspec_easy` (Q2_underspec_easy)
- `clarify_q`: Please provide the NDA clauses regarding permitted copying, third-party information acquisition, mandatory disclosure notifications, and non-solicitation of representatives.
- Payload: `{"qid": "CNLI_115_Q2_underspec_easy", "quadrant": "Q2_underspec_easy", "file_name": "87888_0000912057-97-029111_document_6.txt", "covoi_util": 4.8, "q_before": 2.0}`

### case3_failure_mode: `MEDITD_066_Q4_escalate` (Q4_escalate)
- `clarify_q`: What is the patient's specific history regarding breast cancer diagnosis, treatment, or radiation therapy?
- Payload: `{"case_type": "Honest Failure Mode: Unescalated Conditional Risk (MediQ-Test-Disjoint, Cap=1/3)", "qid": "MEDITD_066_Q4_escalate", "quadrant": "Q4_escalate", "clinical_group": "Heme_Onc_Repro_MSK", "probe_signals": {"obs_missing": true, "obs_pot_ovr": true, "post_missing": false, "post_ovr_conf": true}, "covoi_action": "ASK -> Stage-2 ACT (Missed Escalation)", "q_before": 1.0, "covoi_util": -11.5}`
