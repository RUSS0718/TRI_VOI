# Offline Verification Report: IJCAI 2027 Tri-VoI-MDP Theoretical Package (Theorems 1–4 & Propositions 5–5B)

## Theorem 1 & Corollary 1 (3-Outcome Three-Regime EVOI + Full-Domain Rework Shift $Q \ge 0$)
- Boundaries ($p_e=0.75$): $Q_1^* = 5.324$, $Q_2^* = 12.941$, Rework $Q_1^{*,rw} = -1.047$ ($\Delta_{rw} = 5.415$).
- **Corollary 1 Regime A ($Q_1^{*,rw}=-1.047 < 0$)**: Pieces `['piece2_between', 'piece3_ge_q1']`, $\Delta\text{EVOI}(0)=4.4560 > 0$, max err across $Q\in[0..15]$ = `2.22e-16`.
- **Corollary 1 Regime B ($Q_1^{*,rw}=4.547 > 0, Q_1^*=9.412$)**: Pieces `['piece1_le_q1_rw', 'piece2_between', 'piece3_ge_q1']`, max err across $Q\in[0..15]$ = `8.88e-16`.
- **Frictionless (p_no=0.00)**: R1 slope `0.4675` (theo `0.4675`), R2 slope `-0.3825` (theo `-0.3825`), R3 slope `0.0` (theo `0.0`)
- **With Friction (p_no=0.15)**: R1 slope `0.425` (theo `0.425`), R2 slope `-0.2975` (theo `-0.2975`), R3 slope `0.0` (theo `0.0`)

## Theorem 2 & Corollary 2 (GLM-4.5-Air Shrinkage & Miscalibration Bound)
- **k=2** (fixed $N_{test}=180$): `n_cal=60` Cap=1/3 `2.802±0.502` ($\epsilon_p=0.6261, \epsilon_\pi=0.3046$) -> `n_cal=240` Cap=1/3 `3.12±0.578` ($\epsilon_p=0.5248, \epsilon_\pi=0.1907$)
- **k=5** (fixed $N_{test}=180$): `n_cal=60` Cap=1/3 `2.835±0.506` ($\epsilon_p=0.6044, \epsilon_\pi=0.2824$) -> `n_cal=240` Cap=1/3 `3.128±0.593` ($\epsilon_p=0.538, \epsilon_\pi=0.1881$)
- **k=10** (fixed $N_{test}=180$): `n_cal=60` Cap=1/3 `2.969±0.612` ($\epsilon_p=0.5997, \epsilon_\pi=0.2672$) -> `n_cal=240` Cap=1/3 `3.141±0.634` ($\epsilon_p=0.5525, \epsilon_\pi=0.1868$)
- **Qwen3-8B F1 Floor Boundary**: Cap=2 `3.731`, Cap=1/3 `1.714`.

## Theorem 3 (Foster-Lyapunov Stability Expansion Inside $\Pi_{\mathrm{acc}}$ & Non-Zero ASK Latency)
- Stability Thresholds ($\mu=0.50$): `{ACT, DEFER}` $\lambda_{base}^* = 0.667$ vs `Tri-VoI-L2D` $\lambda_{Tri}^* = 1.333$ (2.0x capacity expansion).
- Latency Tolerance ($q_0=2$, $\bar{\delta}=0.35$, $\beta_{wait}=0.25$): Closed-form $\tau_{ask}^{\max} = 1.38$ slots.
| $\lambda_{tot}$ | `{ACT, DEFER}` Mean Q | `Tri-VoI-L2D` Mean Q | Lyapunov Bound $B/\varepsilon$ |
|---:|---:|---:|---:|
| 0.30 | 0.51 | 0.16 | 0.66 |
| 0.45 | 1.32 | 0.29 | 0.8 |
| 0.60 | 6.14 | 0.48 | 1.0 |
| 0.75 | 120.01 | 0.76 | 1.32 |
| 0.90 | 361.83 | 1.38 | 1.89 |
| 1.05 | 587.34 | 2.45 | 3.08 |
| 1.20 | 797.11 | 6.35 | 7.02 |
| 1.45 | 1185.86 | 96.96 | Unstable |

### Latency Sweep ($\tau_{ask}$)
| $\tau_{ask}$ | MC EVOI | Regime-I Linear Prediction |
|---:|---:|---:|
| 0 | 0.550 | 0.550 |
| 1 | 0.141 | 0.151 |
| 2 | -0.262 | -0.248 |
| 4 | -1.053 | -1.045 |
| 6 | -1.848 | -1.843 |
| 8 | -2.660 | -2.640 |

### Real `simulate_stream` Empirical Queue vs. Accuracy (`v1-Clean`, `Qwen3.5-35B-A3B`)
| Service Rate $\mu$ | `Congested-L2D-Only` $\bar{Q}$ (Acc%, Util) | `Tri-VoI-L2D` $\bar{Q}$ (Acc%, Util) | `Tri-VoI-MDP (Zero-Oracle)` $\bar{Q}$ (Acc%, Util) |
|---:|---:|---:|---:|
| 2.00 | 0.00 (80.72%, 4.870) | 0.00 (83.83%, 5.367) | 0.00 (84.28%, 5.433) |
| 1.00 | 0.32 (80.44%, 4.646) | 0.28 (83.67%, 5.220) | 0.25 (84.11%, 5.343) |
| 0.50 | 5.21 (77.06%, 2.321) | 0.99 (81.50%, 4.610) | 0.67 (81.61%, 4.781) |
| 0.33 | 8.19 (71.83%, 1.447) | 3.38 (79.61%, 3.804) | 2.37 (79.33%, 4.048) |

## Theorem 4 (Exact 3-Action Periodic-Drain Bellman Optimality, Online Truncation & 2-Pool Joint DP Audit)
- Phase-1 shadow prices $\Delta V_{25}(1, q)$ for $q=0..9$: `[0.4911, 0.8071, 1.4934, 1.9007, 2.4293, 2.9016, 3.4, 3.8862, 4.2466, 4.4452]` (sub-capacity $q=1 < C$: `0.8071` > 0).
- Non-negativity min $\Delta V$: `0.0`, $\gamma=0$ max $|\Delta V|$: `0.0`, Coupling bound ($h=4$): `1.3401 <= 3.4`.
- 4-branch abandonment threshold: $Q_{act}=13.557$, $Q_{\max}^{\text{defer}}=16.471$ (witness $q=14$ gap $\Delta V=0.5847>0$; above 4-branch bound $q=69$: `0.0`), Operating-queue diff ($q\le 7$): `9e-05`.
- **Independent Exact DP Cross-Check ($q_{max}=80, H=25$)**: max $|V_{\text{ctrl}} - V_{\text{indep}}| = `8.53e-14`.

### Online (`q_max=22, H=25`, Lazy Cache) vs. Uncached Exact (`q_max=80`, Full Horizon) Audit (`v1-Clean`)
| Regime | Online Util | Exact Util | `Online - Exact` | Visitation Mean $|\Delta\Delta V|$ | P95 | Max | Same-State Action Agree% | Max $Q$ | Solves (Onl vs Ex) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Cap=2/2 | 5.343 | 5.332 | +0.0111 | 0.00283 | 0.02419 | 0.06550 | 100.00% | 1 | 150 vs 359 |
| Cap=1/3 | 4.048 | 4.366 | -0.3178 | 1.54218 | 3.74105 | 3.99044 | 94.99% | 3 | 114 vs 359 |

### Independent Exact 2-Pool Joint DP `(q_S, q_J) ∈ [0..10]^2` vs. Marginal Per-Pool DP (`H=20`)
- **Pre-Drift (`p_S=0.9375, p_J=0.8696`)**: Joint $V_{20}(0,0,0) = `121.8642` vs Marginal $V_{20}^{\text{marg}}(0,0,0) = `121.8642` (gap `0.0000`, grid `(q_S,q_J)\in[0..5]^2` mean gap `0.2358`, max `1.3527`); Action agree `86.81%`; Shadow MAE S/J `3.8411` / `0.8171`.
- **Post-Drift (`p_S=0.9400, p_J=0.6000`)**: Joint $V_{20}(0,0,0) = `112.6583` vs Marginal $V_{20}^{\text{marg}}(0,0,0) = `112.6561` (gap `0.0022`, per-step `0.00011/step`, grid mean gap `0.0854`, max `0.6193`); Action agree `97.22%`; Shadow MAE S/J `1.1316` / `1.1218`.

## Proposition 5 (Matched `2C-Self` One-Step Regret Decomposition)
| $c_{\text{ask}}$ | $Q$ | $\widetilde{U}_{\text{def,eff}}$ | $\text{EVOI}_{\text{DP}}$ | $\text{Regret}_{\text{CC}}$ | $\Delta_{\text{opt}}$ | $\text{Regret}_{\text{JG}}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0 | 2.452 | +2.078 | 0.000 | 4.744 | 2.078 |
| 0.5 | 3 | -4.204 | +4.279 | 0.000 | 1.723 | 1.723 |
| 0.5 | 7 | -6.564 | +3.208 | 0.000 | 0.652 | 0.652 |
| 0.5 | 12 | -8.777 | +2.556 | 0.000 | 0.000 | 0.000 |
| 1.5 | 0 | 2.148 | +1.244 | 0.000 | 4.606 | 1.244 |
| 1.5 | 3 | -4.253 | +3.257 | 0.000 | 1.701 | 1.701 |
| 1.5 | 7 | -6.564 | +2.208 | 0.000 | 0.652 | 0.652 |
| 1.5 | 12 | -8.777 | +1.556 | 0.000 | 0.000 | 0.000 |
| 3.0 | 0 | 0.943 | +0.403 | 0.000 | 4.059 | 0.403 |
| 3.0 | 3 | -4.625 | +1.588 | 0.000 | 1.532 | 1.532 |
| 3.0 | 7 | -6.601 | +0.691 | 0.000 | 0.635 | 0.635 |
| 3.0 | 12 | -8.777 | +0.056 | 0.000 | 0.000 | 0.000 |
| 4.5 | 0 | -0.584 | -0.264 | 0.264 | 3.366 | 0.000 |
| 4.5 | 3 | -5.169 | -0.159 | 0.159 | 1.285 | 0.000 |
| 4.5 | 7 | -6.529 | -0.776 | 0.776 | 0.667 | 0.000 |
| 4.5 | 12 | -8.328 | -1.444 | 1.444 | 0.000 | 0.000 |

## Proposition 5B (Stage-2 Override Misdiagnosis Amplification Under Congestion)
- Analytical threshold identity max error across $(Q, \Delta V_{\text{starve}}, \eta_{\text{ovr}})$ grid: `8.88e-16`.
- Empirical 8-Cell Sign Match (`results/prop5_paradox_audit.json`): **8/8**.
