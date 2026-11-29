# `ContractNLI-Triage` Lightweight `K=2` Multi-Turn `ASK` Ablation (`N_cal=60, N_test=300`)
- Live Calls: `0`, Cached Hits: `4506`, Spent: `¥0.000`
- Calibrated Turn-2 Stats (`N_cal_t2=5`): `p2_res=0.250`, `p2_ovr=0.125`, `p2_still=0.625`, `p2_clear_acc=0.667`
- Test Items w/ Turn-1 `post_missing=True`: `16/300` (`5.3%`)
  - Partial-friction items (`N=8`): Turn-1 Raw Acc `12.5%` -> Turn-2 Raw Acc `100.0%`
  - Non-friction items (`N=8`): Turn-1 Raw Acc `25.0%` -> Turn-2 Raw Acc `25.0%`

## Setup A — `independent_clarify`
| Regime | `K=1` Util | `K=2 Greedy` Util (Delta) [Ask2%] | `K=2 VoI-Gated` Util (Delta) [Ask2%] |
|:---|---:|:---|:---|
| `Cap=2, c=0.5` | 5.204 | 5.172 (-0.032) [3.7%] | 5.202 (-0.002) [0.3%] |
| `Cap=2, c=1.5` | 4.586 | 4.470 (-0.116) [1.0%] | 4.586 (+0.000) [0.0%] |
| `Cap=2, c=3.0` | 4.521 | 4.521 (+0.000) [0.0%] | 4.521 (+0.000) [0.0%] |
| `Cap=1/3, c=0.5` | 3.538 | 3.582 (+0.044) [5.0%] | 3.665 (+0.127) [1.3%] |
| `Cap=1/3, c=1.5` | 2.831 | 2.831 (+0.000) [4.7%] | 2.831 (+0.000) [0.0%] |
| `Cap=1/3, c=3.0` | 1.871 | 1.823 (-0.048) [4.7%] | 1.871 (+0.000) [0.0%] |

## Setup A — `rework_charged`
| Regime | `K=1` Util | `K=2 Greedy` Util (Delta) [Ask2%] | `K=2 VoI-Gated` Util (Delta) [Ask2%] |
|:---|---:|:---|:---|
| `Cap=2, c=0.5` | 5.114 | 5.077 (-0.037) [3.7%] | 5.112 (-0.002) [0.3%] |
| `Cap=2, c=1.5` | 3.996 | 3.905 (-0.091) [1.0%] | 3.996 (+0.000) [0.0%] |
| `Cap=2, c=3.0` | 3.071 | 3.071 (+0.000) [0.0%] | 3.071 (+0.000) [0.0%] |
| `Cap=1/3, c=0.5` | 3.533 | 3.577 (+0.044) [5.0%] | 3.660 (+0.127) [1.3%] |
| `Cap=1/3, c=1.5` | 2.806 | 2.806 (+0.000) [4.7%] | 2.806 (+0.000) [0.0%] |
| `Cap=1/3, c=3.0` | 1.821 | 1.773 (-0.048) [4.7%] | 1.821 (+0.000) [0.0%] |
