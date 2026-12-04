# Baseline Reproduction Fidelity & 0-API Sensitivity Audit

- **Generated**: `2026-12-03 23:54:43` | **Elapsed**: `221.7s` | **Live API Spend**: `RMB 0.00`

## 1. Quantitative Before-vs-After Impact on Macro-4 Mean Utility (`20` Paired Seeds)

| Suite & Regime | Entropy-ASK Fixed -> Cal-Tuned | Consensus-DEFER Fixed -> Cal-Tuned | NetVoI+DP SharedDP -> True OwnDP | KL-PBD+ Geom(b=12) -> Exact Periodic(b=22) | **CoVoI (Ref)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Public-4 Main {2/2,1/3} | -1.850 -> -1.850 (+0.000) | -0.998 -> 1.201 (+2.199) | 3.708 -> 3.702 (-0.006) | 2.446 -> 2.524 (+0.078) | **4.073** |
| Public-4 All 3 Caps | -1.850 -> -1.850 (+0.000) | -1.456 -> 0.010 (+1.466) | 2.977 -> 2.973 (-0.004) | 1.446 -> 1.611 (+0.165) | **3.403** |
| Blind Setup B Main {2/2,1/3} | -2.425 -> -2.536 (-0.111) | -1.679 -> -0.923 (+0.756) | 3.028 -> 3.002 (-0.026) | 1.766 -> 1.825 (+0.059) | **3.189** |
| Blind Setup B All 3 Caps | -2.425 -> -2.536 (-0.111) | -1.781 -> -2.647 (-0.866) | 2.423 -> 2.404 (-0.019) | 0.795 -> 0.921 (+0.126) | **2.589** |
| Blind Setup A Main {2/2,1/3} | -3.216 -> -3.427 (-0.211) | -2.337 -> 0.035 (+2.372) | 1.961 -> 1.935 (-0.026) | 1.845 -> 1.914 (+0.069) | **2.501** |
| Blind Setup A All 3 Caps | -3.216 -> -3.427 (-0.211) | -2.417 -> -1.791 (+0.626) | 1.115 -> 1.069 (-0.046) | 0.606 -> 0.702 (+0.096) | **1.745** |
