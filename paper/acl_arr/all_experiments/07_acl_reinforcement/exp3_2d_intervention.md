# Exp 3: Stage-2 Reliability x Expert Congestion 2D Causal Intervention (0-API, 10 Paired Seeds)

- **Domains**: ContractNLI (`elig_s2 n_tp=42`), MediQ (`elig_s2 n_tp=3`)
- **Important distinction**: `Prop. 5B Local Threshold` is computed from per-state Bellman DP marginal shadow price at realized mean queue `Q`, whereas `Global Empirical Reversal` is the full-stream zero-crossing of `U(S2-ON) - U(S2-OFF)`. `Realized Prec / Rec` is measured strictly on Stage-2 ASK-eligible (`obs_missing=True, post_missing=False`) items.

## ContractNLI: Clean-Cal -> Noisy-Test
| Target Prec | Realized S2 Prec / Rec | Cap=2/2 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) | Cap=1/3 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) | Cap=1/5 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) |
| :--- | :---: | :---: | :---: | :---: |
| 50% | 50.0% / 87.5% | `+0.80` (4.35/4.33/3.53/3.94) | `-1.84` (2.78/0.86/2.69/0.86) | `-2.23` (1.37/-0.46/1.77/-0.46) |
| 60% | 60.0% / 87.5% | `+0.85` (4.33/4.37/3.53/4.04) | `-1.02` (2.94/1.67/2.69/1.67) | `-1.74` (1.45/0.04/1.77/0.04) |
| 70% | 70.0% / 87.5% | `+0.84` (4.39/4.37/3.53/4.14) | `-0.38` (3.09/2.32/2.69/2.32) | `-1.28` (1.48/0.49/1.77/0.49) |
| 80% | 80.8% / 87.5% | `+0.86` (4.39/4.39/3.53/4.19) | `+0.17` (3.20/2.87/2.69/2.88) | `-0.81` (1.49/0.96/1.77/0.96) |
| 90% | 89.4% / 87.5% | `+0.88` (4.44/4.41/3.53/4.23) | `+0.51` (3.27/3.20/2.69/3.21) | `-0.49` (1.53/1.28/1.77/1.28) |

| Capacity | Empirical Global Boundary | Prop. 5B Local Threshold `eta_local*` | Realized Mean Q (S2-ON) | Marginal dV_starve |
| :--- | :---: | :---: | :---: | :---: |
| 2/2 | all_positive(>0 across 50-90%) | 14.2% | 0.42 | 0.42 |
| 1/2 | all_positive(>0 across 50-90%) | 37.8% | 1.08 | 3.74 |
| 1/3 | crossing@77.4% | 82.9% | 4.41 | 8.31 |
| 1/4 | all_negative(<0 across 50-90%) | 88.0% | 6.05 | 7.76 |
| 1/5 | all_negative(<0 across 50-90%) | 88.9% | 6.88 | 7.20 |

## MediQ: Clean-Cal -> Noisy-Test
| Target Prec | Realized S2 Prec / Rec | Cap=2/2 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) | Cap=1/3 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) | Cap=1/5 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) |
| :--- | :---: | :---: | :---: | :---: |
| 50% | 50.0% / 50.0% | `+0.11` (4.09/4.15/4.04/3.81) | `-0.02` (3.27/3.27/3.29/3.26) | `+0.03` (2.20/2.20/2.18/2.20) |
| 60% | 60.0% / 50.0% | `+0.12` (4.09/4.15/4.04/3.84) | `+0.03` (3.31/3.31/3.29/3.29) | `+0.06` (2.23/2.23/2.18/2.23) |
| 70% | 75.0% / 50.0% | `+0.17` (4.12/4.21/4.04/3.87) | `+0.04` (3.33/3.33/3.29/3.32) | `+0.07` (2.24/2.24/2.18/2.24) |
| 80% | 75.0% / 50.0% | `+0.17` (4.12/4.21/4.04/3.87) | `+0.04` (3.33/3.33/3.29/3.32) | `+0.07` (2.24/2.24/2.18/2.24) |
| 90% | 100.0% / 50.0% | `+0.17` (4.12/4.20/4.04/3.88) | `+0.08` (3.37/3.36/3.29/3.35) | `+0.06` (2.24/2.24/2.18/2.24) |

| Capacity | Empirical Global Boundary | Prop. 5B Local Threshold `eta_local*` | Realized Mean Q (S2-ON) | Marginal dV_starve |
| :--- | :---: | :---: | :---: | :---: |
| 2/2 | all_positive(>0 across 50-90%) | 20.1% | 0.26 | 0.27 |
| 1/2 | all_positive(>0 across 50-90%) | 36.8% | 0.54 | 2.85 |
| 1/3 | crossing@53.7% | 61.6% | 1.30 | 6.39 |
| 1/4 | all_positive(>0 across 50-90%) | 78.2% | 2.13 | 8.50 |
| 1/5 | all_positive(>0 across 50-90%) | 80.4% | 2.96 | 8.17 |
