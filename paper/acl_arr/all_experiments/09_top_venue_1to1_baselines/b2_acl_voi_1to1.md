# B2: ACL-2026-VoI (1:1 Ungated Best-of-3) Evaluation

- **Elapsed**: `14.75s` | **Seeds**: `20`
- **Cumulative Plan B Budget Snapshot**: `{"tokenrhythm": {"live_calls": 5460, "prompt_tokens": 3921348, "completion_tokens": 750344, "estimated_rmb": 13.845448}, "siliconflow": {"live_calls": 10480, "prompt_tokens": 7444470, "completion_tokens": 1465477, "estimated_rmb": 2.368161}}`

| Suite | Main Native 1:1 | Main +OwnDP 1:1 | Main CoVoI | All-3 Native 1:1 | All-3 +OwnDP 1:1 | All-3 CoVoI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Blind_Setup_B | -0.864 | 2.816 | **3.189** | -0.864 | 2.262 | **2.589** |
| Blind_Setup_A | -2.873 | 1.208 | **2.501** | -2.873 | 0.587 | **1.745** |
| Public_4_Qwen8B | -2.119 | 2.141 | **2.689** | -2.118 | 1.382 | **1.648** |

## Parse Rates & Ungated `non_obs_missing` Verification

| Suite | Domain | Gen3Q Parse% | Belief Parse% | Post Parse% | Test Asks | Non-`obs_m` Asks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Blind_Setup_B | MediQ_Blind | 100.0% | 100.0% | 100.0% | 81/120 | 48/76 |
| Blind_Setup_B | ContractNLI_Blind | 100.0% | 100.0% | 100.0% | 90/108 | 23/33 |
| Blind_Setup_B | ShARC_Blind | 100.0% | 100.0% | 100.0% | 93/120 | 11/28 |
| Blind_Setup_B | TauBench_Blind | 100.0% | 100.0% | 100.0% | 45/76 | 11/42 |
| Blind_Setup_A | MediQ_Blind | 100.0% | 100.0% | 100.0% | 120/120 | 51/51 |
| Blind_Setup_A | ContractNLI_Blind | 100.0% | 100.0% | 100.0% | 95/108 | 15/16 |
| Blind_Setup_A | ShARC_Blind | 100.0% | 100.0% | 100.0% | 120/120 | 29/29 |
| Blind_Setup_A | TauBench_Blind | 100.0% | 100.0% | 100.0% | 72/76 | 40/41 |
| Public_4_Qwen8B | MediQ | 100.0% | 99.2% | 100.0% | 178/180 | 68/70 |
| Public_4_Qwen8B | ContractNLI | 100.0% | 99.4% | 100.0% | 273/300 | 88/90 |
| Public_4_Qwen8B | ShARC | 100.0% | 100.0% | 100.0% | 240/240 | 53/53 |
| Public_4_Qwen8B | TauBench | 100.0% | 100.0% | 100.0% | 237/240 | 117/118 |