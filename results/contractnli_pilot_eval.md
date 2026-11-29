# `ContractNLI-Triage` Stage 1 Pilot Feasibility Check (`N=40`)
- Live Calls: `0`, Cached Hits: `559`, Spent: `¥0.000` (Projected 360-item spend: `¥0.00`)
- **PILOT_GATE_PASS**: `True` (`gate1_diag=True`, `gate2_evoi=True`, `gate3_parse_budget=True`, `gate4_cost=True`)

## Per-Model Summary
| Model | Miss-F1 | Override-F1 | Post-Ovr-F1 | `post_missing` Agree / F1 | Greedy Acc | Underspec Greedy -> Post (Jump) | Diag/Post Parse OK | Fallback | Tokens |
|:---|---:|---:|---:|:---:|---:|:---:|:---:|---:|---:|
| `Qwen/Qwen3.5-35B-A3B` | 0.800 | 0.690 | 0.968 | 73.3% / 0.429 | 55.0% | 20.0% -> 80.0% (+60.0pp) | 100.0% / 100.0% | 8 | 256,210 |
| `deepseek-ai/DeepSeek-V3.2` | 0.884 | 0.769 | 0.938 | 69.6% / 0.000 | 57.5% | 30.0% -> 80.0% (+50.0pp) | 100.0% / 100.0% | 0 | 237,048 |

### Quadrant Breakdown — `Qwen/Qwen3.5-35B-A3B`
| Quadrant | N | obs_missing% | obs_pot_ovr% | obs_conf_ovr% | Greedy Acc% | Post Acc% | post_ovr_conf% |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `Q1_clear_easy` | 10 | 80.0% | 80.0% | 0.0% | 80.0% | 80.0% | 0.0% |
| `Q2_underspec_easy` | 10 | 100.0% | 100.0% | 10.0% | 20.0% | 80.0% | 0.0% |
| `Q3_clear_hard` | 10 | 20.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `Q4_resolvable` | 5 | 100.0% | 100.0% | 40.0% | 0.0% | 60.0% | 20.0% |
| `Q4_escalate` | 5 | 100.0% | 100.0% | 0.0% | 40.0% | 100.0% | 100.0% |

### Quadrant Breakdown — `deepseek-ai/DeepSeek-V3.2`
| Quadrant | N | obs_missing% | obs_pot_ovr% | obs_conf_ovr% | Greedy Acc% | Post Acc% | post_ovr_conf% |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `Q1_clear_easy` | 10 | 30.0% | 30.0% | 0.0% | 70.0% | 70.0% | 0.0% |
| `Q2_underspec_easy` | 10 | 90.0% | 90.0% | 10.0% | 40.0% | 70.0% | 0.0% |
| `Q3_clear_hard` | 10 | 10.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `Q4_resolvable` | 5 | 100.0% | 100.0% | 0.0% | 20.0% | 80.0% | 40.0% |
| `Q4_escalate` | 5 | 100.0% | 100.0% | 20.0% | 20.0% | 100.0% | 100.0% |
