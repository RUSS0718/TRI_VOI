# Tri-VoI-MDP — Anonymous IJCAI 2027 Reproducibility Package

**Release Version:** `2026-11-29.1` (`2026-11-29`)

This self-contained, Linux-clean artifact reproduces all canonical tables (`Sections 0-10`, Markdown + LaTeX), all 4 paper figures (`fig1..fig4` PDF & 300-dpi PNG), statistical intervals (`Holm-Bonferroni` + `30` stream permutations), and theoretical verification (`Theorems 1-4` & `Propositions 5-5B`) completely offline with zero network calls and zero provider keys.

In addition to the 12 canonical suites (`trajectories/`), release `2026-11-29.1` bundles stripped trajectories and scrubbed evaluation summaries for the cross-domain legal compliance extension **`ContractNLI-Triage`** (`N_cal=60, N_test=300`, `trajectories/contractnli_triage__*`) and the **`K=2` Multi-Turn `ASK` ablation** (`reference_inputs/contractnli_*.json`).

## Quickstart (Clean Environment, Offline)

```bash
pip install -r requirements.txt
python reproduce_ijcai2027.py --block-network --verify-hashes
```
