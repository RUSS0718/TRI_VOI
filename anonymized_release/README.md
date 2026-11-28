# Tri-VoI-MDP — Anonymous IJCAI 2027 Reproducibility Package

This self-contained, Linux-clean artifact reproduces all canonical tables (`Sections 0-10`, Markdown + LaTeX), all 4 paper figures (`fig1..fig4` PDF & 300-dpi PNG), statistical intervals (`Holm-Bonferroni` + `30` stream permutations), and theoretical verification (`Theorems 1-4` & `Propositions 5-5B`) completely offline with zero network calls and zero provider keys.

## Quickstart (Clean Environment, Offline)

```bash
pip install -r requirements.txt
python reproduce_ijcai2027.py --block-network --verify-hashes
```
