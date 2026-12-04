# B4: Same-Backbone Queue-Aware CoT on Blind Holdout 4 Domains

- **Elapsed**: `1.42s`

| Suite | Backbone | Domain | Cap | Seeds | Queue-CoT U | CoVoI U | Delta | S1/S2 Parse% |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | MediQ_Blind | 2/2 | [0, 1, 2] | 3.876 | **3.852** | `-0.024` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | MediQ_Blind | 1/3 | [0, 1, 2] | 0.556 | **2.205** | `+1.649` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ContractNLI_Blind | 2/2 | [0, 1, 2] | 3.929 | **5.132** | `+1.203` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ContractNLI_Blind | 1/3 | [0, 1, 2] | 3.309 | **4.077** | `+0.768` | 100.0%/99.4% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ShARC_Blind | 2/2 | [0, 1, 2] | 2.308 | **3.263** | `+0.955` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | ShARC_Blind | 1/3 | [0, 1, 2] | 1.680 | **1.682** | `+0.002` | 99.7%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | TauBench_Blind | 2/2 | [0, 1, 2] | 6.383 | **5.764** | `-0.619` | 100.0%/100.0% |
| Blind_Setup_B | deepseek-v4.1-flash-1017 | TauBench_Blind | 1/3 | [0, 1, 2] | 1.098 | **1.369** | `+0.271` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | MediQ_Blind | 2/2 | [0, 1, 2] | -1.679 | **3.027** | `+4.706` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | MediQ_Blind | 1/3 | [0, 1, 2] | -1.733 | **-0.189** | `+1.544` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ContractNLI_Blind | 2/2 | [0, 1, 2] | -0.625 | **2.156** | `+2.781` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ContractNLI_Blind | 1/3 | [0, 1, 2] | -1.701 | **1.236** | `+2.937` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ShARC_Blind | 2/2 | [0, 1, 2] | 0.362 | **1.304** | `+0.942` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | ShARC_Blind | 1/3 | [0, 1, 2] | -0.044 | **-0.056** | `-0.012` | 99.7%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | TauBench_Blind | 2/2 | [0, 1, 2] | 6.910 | **7.978** | `+1.068` | 100.0%/100.0% |
| Blind_Setup_A | Qwen/Qwen3-8B | TauBench_Blind | 1/3 | [0, 1, 2] | 2.942 | **4.151** | `+1.209` | 100.0%/100.0% |