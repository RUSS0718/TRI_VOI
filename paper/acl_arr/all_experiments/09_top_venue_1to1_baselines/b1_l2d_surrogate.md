# B1: L2D-Surrogate (Mozannar & Sontag, ICML 2020 PMLR 119) [0-API]

- **Elapsed**: `16.73s` | **API Spend**: `RMB 0.00` | **Seeds**: `20`
- **Formulation**: Cost-sensitive Bayes-consistent $L_{\mathrm{CE}}^\alpha$ linear rejector over standardized legal Turn-1 features (`obs_missing`, `obs_pot_ovr`, `obs_conf_ovr`, `entropy`, `maj_frac`, `obs_m_x_p`, `prose_kchars`, `n_choices_norm`), with 5-fold CV $\lambda \in \{10^{-3},\dots,10\}$ strictly inside `cal_probed`. Also logs queue-aware diagnostic `L2D-Surrogate+Naor`.

| Suite | Main L2D-Surrogate | Main L2D+Naor | Main CoVoI | All-3 L2D-Surrogate | All-3 L2D+Naor | All-3 CoVoI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Blind_Setup_B | -8.280 | 1.187 | **3.189** | -13.955 | 0.339 | **2.589** |
| Blind_Setup_A | -8.121 | 1.403 | **2.501** | -13.929 | 0.244 | **1.745** |
| Public_4_Qwen8B | -22.381 | 1.593 | **2.689** | -35.490 | 0.313 | **1.648** |
| Public_4_Frozen | -20.889 | 1.653 | **4.073** | -33.164 | 0.632 | **3.403** |