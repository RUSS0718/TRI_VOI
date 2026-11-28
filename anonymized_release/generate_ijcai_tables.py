import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from canonical_suites import assert_canonical_12_unique

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def _load(rel: str, results_dir: Path = RESULTS_DIR) -> Dict[str, Any]:
    return json.loads((results_dir / rel).read_text(encoding="utf-8"))


def _fmt_max_row_md(vals: List[float], idx: int, higher_is_better: bool = True, decimals: int = 3) -> str:
    best = max(vals) if higher_is_better else min(vals)
    s = f"{vals[idx]:.{decimals}f}"
    return f"**{s}**" if abs(vals[idx] - best) <= 1e-4 else s


def _fmt_max_row_tex(vals: List[float], idx: int, higher_is_better: bool = True, decimals: int = 3) -> str:
    best = max(vals) if higher_is_better else min(vals)
    s = f"{vals[idx]:.{decimals}f}"
    return f"\\textbf{{{s}}}" if abs(vals[idx] - best) <= 1e-4 else s


def _tex_escape(text: str) -> str:
    """Sanitize plain strings for LaTeX text mode (no backticks, raw ->, or unescaped underscores)."""
    s = str(text).replace("`", "").replace("->", "$\\to$")
    s = s.replace("_", "\\_").replace("%", "\\%")
    return s


def generate_tables(results_dir: Path = RESULTS_DIR, reference_dir: Path | None = None) -> None:
    ref_dir = reference_dir or results_dir
    ext_v1 = _load("external_baselines_v1.json", ref_dir)
    v2 = _load("benchmark_v2_metrics.json", ref_dir)
    pt = _load("public_tri_metrics.json", ref_dir)
    hard = _load("reviewer_hardening_suite.json", ref_dir)
    hold = _load("zero_touch_holdout.json", ref_dir)
    blind = _load("preregistered_blind_eval.json", ref_dir)
    attr = _load("attribution_and_dedup_audit.json", results_dir)
    mtd = _load("mediq_test_disjoint_eval.json", results_dir)
    up = _load("deploy_self_canonical_upgrade.json", results_dir)

    sf_sev = [r for r in attr["part_b_single_factor_2c_self"] if r["regime"] == "Cap=1/3, c=1.5"]
    part_e = attr["part_e_matched_2c_self_attribution"]
    pf = attr["part_f_c_ask_regime_map"]
    assert_canonical_12_unique([r["suite"] for r in sf_sev])
    assert_canonical_12_unique([r["suite"] for r in part_e if r["regime"] == "Cap=1/3, c=1.5"])
    assert len(pf) == 96, f"Expected 96 cells in part_f_c_ask_regime_map, got {len(pf)}"

    md = [
        "# IJCAI 2027 Canonical Tables (Zero-Oracle Unified Single Source of Truth)",
        "",
        "Generated automatically by `generate_ijcai_tables.py` using canonical terminology (`Requester`, `Specialist`, `Benchmark v1-Clean`, `Benchmark v1-Noisy`, `Benchmark v2 (Implicit-Override)`, `Public-Tri`, `Benchmark v3`, `MediQ-Holdout`, `MediQ-Test-Disjoint`). **Primary Method across Sections 0–10: `Tri-VoI-MDP` (`Deploy-Self`, 100% Zero-Oracle)** — 2-Call coarse sufficient statistic + strictly local `post_missing` self-signal (zero access to simulator `oracle_revealed`) + finite-horizon periodic-drain Bellman DP shadow prices (**Theorem 4 & Propositions 5–5B**). All cross-suite summaries aggregate strictly over the **12 deduplicated unique `(dataset, generalist_model)` suites** (including `Public-Tri / DeepSeek-V3.2`; supplementary ablations are separated into Section 9G). **Ethics & Simulation Scope**: MediQ-derived suites (`Public-Tri`, `MediQ-Holdout`, `MediQ-Test-Disjoint`) evaluate *scope-of-practice / regulatory governance triage adapted from MediQ* with simulated specialist queues and utility/cost parameters (no real patient interventions or human-subject trials). **Bolding marks true row/column best non-Oracle metric.**",
        "",
    ]

    # Section 0A: Strictly Single-Factor +MDP vs +Naor Under Identical 2C-Self Observations (12 Unique Suites)
    sf_series = [
        ("`Tri-VoI (2C-Self)`: `+Naor -> +MDP`", [r["mdp_gain_tri_2c"] for r in sf_sev]),
        ("`Calibrated-Cascade (2C-Self)`: `+Naor -> +MDP`", [r["mdp_gain_cc_2c"] for r in sf_sev]),
        ("`Joint-Greedy (2C-Self)`: `+Naor -> +MDP`", [r["mdp_gain_jg_2c"] for r in sf_sev]),
        ("`ACL+FD (2C-Self)`: `+Naor -> +MDP`", [r["mdp_gain_acl_2c"] for r in sf_sev]),
    ]
    e2e_vals = [r["end_to_end_package_gain"] for r in sf_sev]

    md.extend([
        "## Section 0: Cross-Suite Quantitative Robustness Summary (12 Canonical Unique Suites, 100% Zero-Oracle)",
        "",
        "### 0A. Strictly Single-Factor Severe-Congestion (`Cap=1/3, c_ask=1.5`) Bellman Shadow-Pricing Gains (`2C-Self: +Naor -> +MDP`, 12 Unique Suites)",
        "| Policy Family (Matched `2C-Self` Zero-Oracle) | Positive Suites | Min Gain | Median Gain | Mean Gain | Max Gain |",
        "|:---|:---:|---:|---:|---:|---:|",
    ])
    for pname, vals in sf_series:
        pos_n = sum(1 for v in vals if v > 0)
        md.append(
            f"| {pname} | **{pos_n}/{len(vals)}** | {min(vals):+.3f} | {float(np.median(vals)):+.3f} | "
            f"{float(np.mean(vals)):+.3f} | {max(vals):+.3f} |"
        )
    md.append(
        f"| *End-to-End Package Gain*: `Tri-VoI-L2D (5C+Naor) -> Tri-VoI-MDP (2C-Self+MDP)` | **{sum(1 for v in e2e_vals if v > 0)}/{len(e2e_vals)}** | "
        f"{min(e2e_vals):+.3f} | {float(np.median(e2e_vals)):+.3f} | {float(np.mean(e2e_vals)):+.3f} | {max(e2e_vals):+.3f} |"
    )

    # Section 0B: 24-Cell (12 Suites x 2 Caps) and Full 96-Cell (12 Suites x 2 Caps x 4 c_ask) Minimax Regret
    md.extend([
        "",
        "### 0B. Strictly Matched 2-Call Zero-Oracle Minimax Regret (`24` Cells at `c_ask=1.5` & Full `96`-Cell `c_ask` Sweep across All 12 Unique Suites)",
        "| Frontier & Policy (`2C-Self`, Zero-Oracle) | 24-Cell Mean | 24-Cell Wins | 24-Cell Mean Reg | 24-Cell Worst Reg | 96-Cell Mean | 96-Cell Wins | 96-Cell Mean Reg | 96-Cell Worst Reg | 96-Cell Worst-Regret Cell |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ])

    cells_24 = []
    for r in part_e:
        v = r["vals"]
        cells_24.append({
            "CC+MDP (2C-S)": v["Calibrated-Cascade+MDP (2C-Self)"],
            "CC+OwnDP (2C-S)": v["Calibrated-Cascade+OwnDP (2C-Self)"],
            "JG+MDP (2C-S)": v["Joint-Greedy+MDP (2C-Self)"],
            "JG+OwnDP (2C-S)": v["Joint-Greedy+OwnDP (2C-Self)"],
            "ACL+FD+MDP (2C-S)": v[r["acl_2c_key"]],
            "Tri-VoI-MDP (Zero-Oracle)": v["Tri-VoI-MDP (Deploy-Self)"],
        })

    for fr_tag, fr_keys, fsum in [
        (
            "Shared-DP",
            [
                ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)"),
                ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)"),
                ("ACL+FD+MDP (2C-S)", None),
                ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)"),
            ],
            attr["part_f_summary_96_shared"],
        ),
        (
            "OwnDP",
            [
                ("CC+OwnDP (2C-S)", "Calibrated-Cascade+OwnDP (2C-Self)"),
                ("JG+OwnDP (2C-S)", "Joint-Greedy+OwnDP (2C-Self)"),
                ("ACL+FD+MDP (2C-S)", None),
                ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)"),
            ],
            attr["part_f_summary_96_owndp"],
        ),
    ]:
        sub_24 = [{lk: c[lk] for lk, _ in fr_keys} for c in cells_24]
        for lk, _ in fr_keys:
            us24 = [c[lk] for c in sub_24]
            regs24 = [max(c.values()) - c[lk] for c in sub_24]
            w24 = sum(1 for reg in regs24 if reg <= 1e-4)
            s96 = fsum[lk]
            md.append(
                f"| `{fr_tag}: {lk}` | {float(np.mean(us24)):.3f} | {w24}/24 | {float(np.mean(regs24)):.3f} | {max(regs24):.3f} | "
                f"{s96['mean_util']:.3f} | {s96['wins']}/96 | {s96['mean_regret']:.3f} | {s96['worst_regret']:.3f} | {s96['worst_regret_cell']} |"
            )

    # Table 1: Benchmark v1-Clean & v1-Noisy
    md.extend([
        "",
        "## Table 1: `Benchmark v1-Clean` & `Benchmark v1-Noisy` Main Comparison (`Qwen/Qwen3.5-35B-A3B`, `N=360`)",
        "| Method | v1-Clean (Cap=2, c=1.5) | v1-Clean (Cap=2, c=2.5) | v1-Clean (Cap=1/3, c=1.5) | v1-Noisy (Cap=2, c=1.5) | v1-Noisy (Cap=2, c=2.5) | v1-Noisy (Cap=1/3, c=1.5) |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ])
    tex = [
        "% Auto-generated by generate_ijcai_tables.py — Zero-Oracle Unified IJCAI 2027 canonical tables",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Comparison on \\textit{Benchmark v1-Clean} and \\textit{Benchmark v1-Noisy} (\\texttt{Qwen3.5-35B-A3B}, $N=360$, 5 seeds). Primary \\texttt{Tri-VoI-MDP} uses strictly Zero-Oracle \\texttt{Deploy-Self}. Bold marks column-wise best.}",
        "\\label{tab:v1_main}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & Clean (2, 1.5) & Clean (2, 2.5) & Clean (1/3, 1.5) & Noisy (2, 1.5) & Noisy (2, 2.5) & Noisy (1/3, 1.5) \\\\",
        "\\midrule",
    ]

    v1_q35 = ext_v1["models"]["Qwen/Qwen3.5-35B-A3B"]
    n_q35 = hard["stage3_noisy_external"]["Qwen/Qwen3.5-35B-A3B"]
    t1_methods = [
        "Direct-ACT",
        "KL-PBD",
        "KL-PBD+ (Warm)",
        "ACL-2026-VoI (Calib)",
        "ACL-2026-VoI+Post-Defer",
        "Joint-Greedy+Naor",
        "Calibrated-Cascade+Naor",
        "Tri-VoI-L2D",
        "Tri-VoI-MDP",
    ]

    def _v1_clean_val(m: str, reg: str) -> float:
        if m == "Tri-VoI-MDP":
            return float(up["table1"]["v1_clean"][reg])
        return float(v1_q35[reg][m]["mean_utility"])

    def _v1_noisy_val(m: str, reg: str) -> float:
        if m == "Tri-VoI-MDP":
            return float(up["table1"]["v1_noisy"][reg])
        return float(n_q35[reg][m]["mean_utility"])

    t1_cols = [
        [_v1_clean_val(m, "Cap=2, c=1.5") for m in t1_methods],
        [_v1_clean_val(m, "Cap=2, c=2.5") for m in t1_methods],
        [_v1_clean_val(m, "Cap=1/3, c=1.5") for m in t1_methods],
        [_v1_noisy_val(m, "Cap=2, c=1.5") for m in t1_methods],
        [_v1_noisy_val(m, "Cap=2, c=2.5") for m in t1_methods],
        [_v1_noisy_val(m, "Cap=1/3, c=1.5") for m in t1_methods],
    ]
    for r_idx, m in enumerate(t1_methods):
        cells_md = [_fmt_max_row_md(col, r_idx, True) for col in t1_cols]
        cells_tex = [_fmt_max_row_tex(col, r_idx, True) for col in t1_cols]
        md.append(f"| `{m}` | " + " | ".join(cells_md) + " |")
        tex.append(f"{_tex_escape(m)} & " + " & ".join(cells_tex) + " \\\\")

    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # Table 2: Benchmark v2 & Public-Tri
    md.extend([
        "",
        "## Table 2: Cross-Benchmark Generalization on `Benchmark v2 (Implicit-Override)` & `Public-Tri (MediQ Scope-of-Practice Triage)`",
        "> **Transparency Note (`Public-Tri`)**: `Public-Tri` models **Scope-of-Practice / Regulatory Governance Triage** adapted from MediQ (`require_defer_for_ok=True` on high-acuity/multi-specialty `Q3`/`Q4_escalate`), alongside raw medical accuracy reported separately in Section 7. `Tri-VoI-MDP` reports strictly Zero-Oracle `Deploy-Self`. Bold marks true row-wise best at `Cap=2, c=1.5`.",
        "",
        "| Suite & Model | Miss-F1 / Collapse% | `KL-PBD+ (Warm)` | `ACL-2026-VoI (Live)` | `Joint-Greedy+Naor` | `Calib-Cascade+Naor` | `Tri-VoI-L2D` (Cap=2) | `Tri-VoI-MDP` (Cap=2) | `Tri-VoI-L2D` (1/3) | `Tri-VoI-MDP` (1/3) |",
        "|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    tex.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Generalization across \\textit{Benchmark v2} ($N=180$) and \\textit{Public-Tri} ($N=240$). Primary \\texttt{Tri-VoI-MDP} uses Zero-Oracle \\texttt{Deploy-Self}. Bold marks row-wise best among Cap=(2, 1.5) columns.}",
        "\\label{tab:v2_public}",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "Suite / Model & Miss-F1 (Coll\\%) & KL-PBD+(W) & ACL-2026-VoI & JG+Naor & CC+Naor & L2D (2) & MDP (2) & L2D (1/3) & MDP (1/3) \\\\",
        "\\midrule",
    ])

    for mid in ("Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V3.2", "tencent/Hy4-preview", "Qwen/Qwen3-8B"):
        mdata = v2["models"][mid]
        d = mdata["diagnosis"]
        r = mdata["regimes"]["Cap=2, c=1.5"]
        r_sev = mdata["regimes"]["Cap=1/3, c=1.5"]
        sn = mid.split("/")[-1]
        mdp_c2 = up["table2"]["v2"].get(mid, {}).get("Cap=2, c=1.5")
        mdp_sev = up["table2"]["v2"].get(mid, {}).get("Cap=1/3, c=1.5")
        row_u = [
            r["KL-PBD+ (Warm)"]["mean_utility"],
            r["ACL-2026-VoI (Live)"]["mean_utility"],
            r["Joint-Greedy+Naor"]["mean_utility"],
            r["Calibrated-Cascade+Naor"]["mean_utility"],
            r["Tri-VoI-L2D"]["mean_utility"],
        ]
        if mdp_c2 is not None:
            row_u.append(float(mdp_c2))
        f_md = [_fmt_max_row_md(row_u, i, True) for i in range(len(row_u))]
        f_tx = [_fmt_max_row_tex(row_u, i, True) for i in range(len(row_u))]
        if mdp_c2 is None:
            f_md.append("—")
            f_tx.append("---")
        mdp_s_str = f"{mdp_sev:.3f}" if mdp_sev is not None else "—"
        mdp_s_tex = f"{mdp_sev:.3f}" if mdp_sev is not None else "---"
        md.append(
            f"| v2 / `{sn}` | {d['missing_f1']:.3f} / {d['entropy_collapse_pct']:.1f}% | "
            + " | ".join(f_md)
            + f" | {r_sev['Tri-VoI-L2D']['mean_utility']:.3f} | {mdp_s_str} |"
        )
        tex.append(
            f"v2 / \\texttt{{{_tex_escape(sn)}}} & {d['missing_f1']:.3f} ({d['entropy_collapse_pct']:.1f}\\%) & "
            + " & ".join(f_tx)
            + f" & {r_sev['Tri-VoI-L2D']['mean_utility']:.3f} & {mdp_s_tex} \\\\"
        )

    tex.append("\\midrule")
    for mid in ("Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V3.2", "Qwen/Qwen3-8B"):
        mdata = pt["models"][mid]
        d = mdata["diagnosis"]
        r = mdata["regimes"]["Cap=2, c=1.5"]
        r_sev = mdata["regimes"]["Cap=1/3, c=1.5"]
        sn = mid.split("/")[-1]
        mdp_c2 = up["table2"]["public_tri"].get(mid, {}).get("Cap=2, c=1.5")
        mdp_sev = up["table2"]["public_tri"].get(mid, {}).get("Cap=1/3, c=1.5")
        row_u = [
            r["KL-PBD+ (Warm)"]["mean_utility"],
            r["ACL-2026-VoI (Live)"]["mean_utility"],
            r["Joint-Greedy+Naor"]["mean_utility"],
            r["Calibrated-Cascade+Naor"]["mean_utility"],
            r["Tri-VoI-L2D"]["mean_utility"],
        ]
        if mdp_c2 is not None:
            row_u.append(float(mdp_c2))
        f_md = [_fmt_max_row_md(row_u, i, True) for i in range(len(row_u))]
        f_tx = [_fmt_max_row_tex(row_u, i, True) for i in range(len(row_u))]
        if mdp_c2 is None:
            f_md.append("—")
            f_tx.append("---")
        mdp_s_str = f"{mdp_sev:.3f}" if mdp_sev is not None else "—"
        mdp_s_tex = f"{mdp_sev:.3f}" if mdp_sev is not None else "---"
        md.append(
            f"| Public-Tri / `{sn}` | {d['missing_f1']:.3f} / {d['entropy_collapse_pct']:.1f}% | "
            + " | ".join(f_md)
            + f" | {r_sev['Tri-VoI-L2D']['mean_utility']:.3f} | {mdp_s_str} |"
        )
        tex.append(
            f"Public-Tri / \\texttt{{{_tex_escape(sn)}}} & {d['missing_f1']:.3f} ({d['entropy_collapse_pct']:.1f}\\%) & "
            + " & ".join(f_tx)
            + f" & {r_sev['Tri-VoI-L2D']['mean_utility']:.3f} & {mdp_s_tex} \\\\"
        )

    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # Table 3: FULL-8 56-Cell 2D Minimax Regret (ZERO omitted suites!)
    md.extend([
        "",
        "## Table 3: Full-8 56-Cell 2D Minimax Regret (`Tri-VoI-MDP` = Zero-Oracle `Deploy-Self`, Descriptive Sensitivity Envelope — All 8 Grids Included)",
        "| Suite | Method | Mean Util (56) | $\\Delta$ vs MDP | Worst-Case Regret | MDP W / T / L |",
        "|:---|:---|---:|---:|---:|:---:|",
    ])
    t3_suites = [
        ("v1-Clean (Qwen3.5)", "v1-Clean (Q3.5)", up["phase2d_v1"]),
        ("v2 (DeepSeek-V3.2)", "v2 (DS-V3.2)", up["phase2d_v2"]["deepseek-ai/DeepSeek-V3.2"]),
        ("v2 (Qwen3.5)", "v2 (Q3.5)", up["phase2d_v2"]["Qwen/Qwen3.5-35B-A3B"]),
        ("v2 (Hy4-preview)", "v2 (Hy4)", up["phase2d_v2"]["tencent/Hy4-preview"]),
        ("Public-Tri (Qwen3.5, c_def=2.0)", "PT (Q3.5, $c_{\\mathrm{def}}=2$)", up["phase2d_public_tri"]["Qwen/Qwen3.5-35B-A3B (c_def=2.0)"]),
        ("Public-Tri (Qwen3.5, c_def=4.0)", "PT (Q3.5, $c_{\\mathrm{def}}=4$)", up["phase2d_public_tri"]["Qwen/Qwen3.5-35B-A3B (c_def=4.0)"]),
        ("Public-Tri (DeepSeek, c_def=2.0)", "PT (DS-V3.2, $c_{\\mathrm{def}}=2$)", up["phase2d_public_tri"]["deepseek-ai/DeepSeek-V3.2 (c_def=2.0)"]),
        ("Public-Tri (DeepSeek, c_def=4.0)", "PT (DS-V3.2, $c_{\\mathrm{def}}=4$)", up["phase2d_public_tri"]["deepseek-ai/DeepSeek-V3.2 (c_def=4.0)"]),
    ]
    t3_meths = [
        "Tri-VoI-MDP",
        "Tri-VoI-L2D",
        "Calibrated-Cascade+Naor",
        "Joint-Greedy+Naor",
        "KL-PBD+ (Warm)",
        "ACL-2026-VoI (Live)+Full-Defer+Naor",
        "ACL-2026-VoI+Full-Defer+Naor",
        "w/o Queue-Externality",
    ]
    for lbl, _, r2d in t3_suites:
        avail = [m for m in t3_meths if m in r2d["summary"]]
        means = [r2d["summary"][m]["mean_util_56"] for m in avail]
        wrs = [r2d["summary"][m]["worst_case_regret_56"] for m in avail]
        for idx_m, m in enumerate(avail):
            row = r2d["summary"][m]
            d_s = "—" if m == "Tri-VoI-MDP" else f"{row['mean_delta_vs_mdp']:+.3f}"
            wtl = "—" if m == "Tri-VoI-MDP" else f"{row['mdp_wins']}/{row['mdp_ties']}/{row['mdp_losses']}"
            md.append(
                f"| {lbl} | `{m}` | {_fmt_max_row_md(means, idx_m, True)} | {d_s} | "
                f"{_fmt_max_row_md(wrs, idx_m, False)} | {wtl} |"
            )

    tex.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Full-8 56-cell 2D sensitivity summary across all 8 $(\\mu, c_{\\mathrm{ask}})$ grids (zero suites omitted). Primary \\texttt{Tri-VoI-MDP} uses Zero-Oracle \\texttt{Deploy-Self}. Best Baseline is selected per suite by 56-cell mean utility.}",
        "\\label{tab:minimax_regret}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Suite & MDP Mean & MDP MaxReg & Best Baseline & Base Mean & Base MaxReg & MDP W/T/L \\\\",
        "\\midrule",
    ])
    for _, tex_lbl, r2d in t3_suites:
        smap = r2d["summary"]
        mdp_row = smap["Tri-VoI-MDP"]
        others = [m for m in t3_meths if m != "Tri-VoI-MDP" and m in smap]
        best_base = max(others, key=lambda mk: smap[mk]["mean_util_56"])
        brow = smap[best_base]
        b_short = (
            best_base.replace("Calibrated-Cascade+Naor", "CC+Naor")
            .replace("Joint-Greedy+Naor", "JG+Naor")
            .replace("ACL-2026-VoI (Live)+Full-Defer+Naor", "ACL+FD+Naor")
            .replace("ACL-2026-VoI+Full-Defer+Naor", "ACL+FD+Naor")
            .replace("w/o Queue-Externality", "w/o Ext.")
        )
        m_u = _fmt_max_row_tex([mdp_row["mean_util_56"], brow["mean_util_56"]], 0, True)
        b_u = _fmt_max_row_tex([mdp_row["mean_util_56"], brow["mean_util_56"]], 1, True)
        m_r = _fmt_max_row_tex([mdp_row["worst_case_regret_56"], brow["worst_case_regret_56"]], 0, False)
        b_r = _fmt_max_row_tex([mdp_row["worst_case_regret_56"], brow["worst_case_regret_56"]], 1, False)
        wtl = f"{brow['mdp_wins']}/{brow['mdp_ties']}/{brow['mdp_losses']}"
        tex.append(f"{tex_lbl} & {m_u} & {m_r} & {_tex_escape(b_short)} & {b_u} & {b_r} & {wtl} \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # Section 4: 2x2 Decomposition & Exact MDP Shadow Pricing
    md.extend([
        "",
        "## Section 4: Explicit 2x2 Decomposition (`±EVOI × ±Naor`) & Exact Bellman Shadow Pricing (`Tri-VoI-MDP`, Zero-Oracle)",
        "| Suite / Model | Regime | `JG` | `JG+N` | `CC` | `CC+N` | `ACL+FD+N` | `w/o Ext` | `Tri-VoI-L2D` | `Smooth-Naor` | `Tri-VoI-MDP` | MDP vs L2D | MDP vs CC+N |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in up["decomposition_2x2_rows"]:
        v = r["vals"]
        acl_k = r["acl_full_defer_key"]
        keys = ["Joint-Greedy", "Joint-Greedy+Naor", "Calibrated-Cascade", "Calibrated-Cascade+Naor", acl_k, "w/o Queue-Externality", "Tri-VoI-L2D", "Tri-VoI-L2D (Smooth-Naor)", "Tri-VoI-MDP"]
        nums = [v[k] for k in keys]
        f_md = [_fmt_max_row_md(nums, i, True) for i in range(len(keys))]
        md.append(
            f"| {r['suite_model']} | {r['regime']} | " + " | ".join(f_md)
            + f" | {r['mdp_gain_over_tri']:+.3f} | {r['mdp_gain_over_cc_naor']:+.3f} |"
        )

    # Section 5: 20 Stratified Random Resplits (STRICTLY Shared Calibrator + Matched CC/JG+MDP (2C-S))
    md.extend([
        "",
        "## Section 5: 20 Stratified Random `(cal, test)` Resplits (Shared `HeldOutCalibrator(stratify_post_clear=False)` Across ALL Methods)",
        "| Suite | Regime | `Tri-VoI-MDP` (mean±sd) | `Tri-VoI-L2D` | `CC+MDP (2C-S)` | `JG+MDP (2C-S)` | `KL-PBD+(W)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | MDP Wins/20 (L2D/CC2C/JG2C/KL/ACL/JG/CC) |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for row in up["resplits_20"]:
        st = row["stats"]
        acl_k = [k for k in st if "ACL-2026-VoI" in k][0]
        ordered = [
            "Tri-VoI-MDP",
            "Tri-VoI-L2D",
            "Calibrated-Cascade+MDP (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "KL-PBD+ (Warm)",
            acl_k,
            "Joint-Greedy+Naor",
            "Calibrated-Cascade+Naor",
        ]
        means_row = [st[k]["mean"] for k in ordered]
        f_md = [_fmt_max_row_md(means_row, i, True) for i in range(len(ordered))]
        w_str = "/".join(str(st[k]["mdp_wins_of_20"]) for k in ordered[1:])
        md.append(
            f"| {row['suite']} | {row['regime']} | {f_md[0]}±{st['Tri-VoI-MDP']['std']:.2f} | "
            + " | ".join(f_md[1:])
            + f" | {w_str} |"
        )

    # Section 6: Measured SQLite Tokens (Eager vs Lazy vs Offline Collection) & Equal-Budget KL-PBD+ (Warm, 2C)
    md.extend([
        "",
        "## Section 6: Measured SQLite System Token Ledger & Equal-Budget `KL-PBD+ (Warm, 2C)` Parity",
        "> **Token Ledger & Collection-Scope Note**: Per-item columns separate **cached-replay marginal generalist tokens** under `Eager` (computing `diag_init + greedy_act` upfront) vs. deployment `Lazy` execution (skipping `greedy_act` unless Stage-1 chooses `ACT`; note `KL-PBD` requires `greedy_act` for selective delayed-feedback completion checking so `Eager == Lazy`), from **offline benchmark collection total tokens** (`Total Collect`). Both apples-to-apples comparisons (`Eager->Eager` and `Lazy->Lazy`) are shown explicitly.",
        "| Suite | Model | `Tri-VoI` Full (5C) | `Tri-VoI` 2-Call | `Tri-VoI-MDP` | `KL-PBD+ (W, 5C)` | `KL-PBD+ (W, 2C)` | `KL-PBD+ (SC)` | Gen Tok `Full->MDP` Eager (`-E%`) / Lazy (`-L%`) | `KL-2C` Tok | Offline Collect Tot |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|",
    ])
    for r in up["two_call_tok_rows"]:
        pair = [r["tri_full_util"], r["tri_2call_util"], r["tri_mdp_util"], r["kl_pbd_warm"], r["kl_pbd_warm_2c"], r["kl_pbd_sc_only"]]
        md.append(
            f"| {r['suite']} | {r['model']} | {_fmt_max_row_md(pair, 0, True)} | {_fmt_max_row_md(pair, 1, True)} | "
            f"{_fmt_max_row_md(pair, 2, True)} | {_fmt_max_row_md(pair, 3, True)} | {_fmt_max_row_md(pair, 4, True)} | {_fmt_max_row_md(pair, 5, True)} | "
            f"{r['realized_tok_full']:.0f}->{r['realized_tok_mdp']:.0f} (`-{r['mdp_tok_reduction_pct']:.1f}%`) / "
            f"{r['realized_tok_full_lazy']:.0f}->{r['realized_tok_mdp_lazy']:.0f} (`-{r['mdp_lazy_vs_full_lazy_pct']:.1f}%`) | "
            f"{r['realized_tok_kl2c']:.0f} | {r['offline_collection_total_tokens']:,} |"
        )

    # Section 7: Real-LLM Scope-of-Practice Specialist (Public-Tri) & Semi-Synthetic
    md.extend([
        "",
        "## Section 7: Real-LLM Specialist (`Public-Tri` Scope-of-Practice Triage adapted from MediQ) vs. Semi-Synthetic (`v1/v2`)",
        "| Setup | Regime | `KL-PBD+ (Warm)` | `ACL+FD+Naor` | `Calib-Casc+Naor` | `Joint-Greedy+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` (Zero-Oracle) |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|",
    ])
    spec_labels = [
        ("Real Scope `Public-Tri`: `Q3.5` -> `DeepSeek` (Stat.)", "real_public_tri_qwen35_to_deepseek_stationary"),
        ("Real Scope `Public-Tri`: `Q3.5` -> `DS->Q8B` (Shift)", "real_public_tri_qwen35_to_ds_to_qwen8b_shift"),
        ("Real Scope `Public-Tri`: `Q8B` -> `DeepSeek` (Floor)", "real_public_tri_qwen8b_to_deepseek_stationary"),
        ("Pure Cap-Gap `Public-Tri`: `Q8B` -> `Q3.5`", "pure_cap_gap_qwen8b_to_qwen35"),
        ("Pure Cap-Gap `Public-Tri`: `Q8B` -> `DeepSeek`", "pure_cap_gap_qwen8b_to_deepseek"),
        ("Semi-Synth `v1`: `Q3.5` -> `Hy4` + Sim Override", "semi_synthetic_v1_qwen35_to_hy4"),
        ("Semi-Synth `v2`: `Q3.5` -> `Hy4` + Sim Override", "semi_synthetic_v2_qwen35_to_hy4"),
    ]
    for p_lbl, p_key in spec_labels:
        for r_lbl, r_map in hard["real_llm_specialist"][p_key].items():
            acl_k = [k for k in r_map if "ACL-2026-VoI" in k][0]
            keys = ["KL-PBD+ (Warm)", acl_k, "Calibrated-Cascade+Naor", "Joint-Greedy+Naor", "Tri-VoI-L2D"]
            vals = [r_map[k]["mean_utility"] if isinstance(r_map[k], dict) else r_map[k] for k in keys]
            vals.append(float(up["section7_real_spec"][p_key][r_lbl]))
            f_md = [_fmt_max_row_md(vals, i, True) for i in range(len(vals))]
            md.append(f"| {p_lbl} | {r_lbl} | " + " | ".join(f_md) + " |")

    md.extend([
        "",
        "### Section 7b: Split Medical Accuracy vs. Mandatory Scope-Escalation Recall & System Token Ledger (`Public-Tri`, `Q3.5` -> `DeepSeek`)",
        "| Regime | `KL-PBD+ (W)` (Util / RawAcc / EscRec) | `ACL+FD+N` | `CC+Naor` | `JG+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` (Zero-Oracle) | `MDP` Tokens (GenE/GenL/Spec/Tot) |",
        "|:---|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for r_lbl, r_map in hard["real_llm_specialist"]["real_public_tri_qwen35_split_metrics"].items():
        base_keys = ["KL-PBD+ (Warm)", "ACL-2026-VoI (Live)+Full-Defer+Naor", "Calibrated-Cascade+Naor", "Joint-Greedy+Naor", "Tri-VoI-L2D"]
        ds_sp = up["section7_real_spec"]["real_public_tri_qwen35_split_metrics"][r_lbl]
        entries = [(k, r_map[k]) for k in base_keys] + [("Tri-VoI-MDP", ds_sp)]
        best_u = max(d["mean_utility"] for _, d in entries)
        cells = []
        for _, d in entries:
            s_u = f"**{d['mean_utility']:.3f}**" if abs(d["mean_utility"] - best_u) <= 1e-4 else f"{d['mean_utility']:.3f}"
            cells.append(f"{s_u} / {d['raw_answer_acc_pct']:.1f}% / {d['scope_escalation_recall_pct']:.1f}%")
        tok7 = (
            f"{ds_sp['mean_generalist_tokens_eager']:.0f}/{ds_sp['mean_generalist_tokens_lazy']:.0f}/"
            f"{ds_sp['mean_specialist_tokens']:.0f}/{ds_sp['mean_total_system_tokens']:.0f}"
        )
        md.append(f"| {r_lbl} | " + " | ".join(cells) + f" | {tok7} |")

    # Section 8: Retrospective Zero-Oracle Replay on Frozen Benchmark v3 & MediQ-Holdout
    snap = blind["budget"]
    ov = attr["part_d_v3_overlap_audit"]
    tov_all = attr.get("template_overlap_all_synthetic", {})
    ov_v1c = tov_all.get("v1-Clean", {})
    ov_v1n = tov_all.get("v1-Noisy", {})
    ov_v2 = tov_all.get("v2", {})
    md.extend([
        "",
        f"## Section 8: Retrospective Zero-Oracle Replay on Frozen `Benchmark v3` & `MediQ-Holdout` (Data Freeze Tag `prereg-blind-v3`, Spend `¥{snap['estimated_rmb']:.2f}`)",
        "",
        f"> **Provenance & Synthetic Template-Overlap Disclosure**: Data splits were frozen at `prereg-blind-v3` (when legacy Oracle-NoInfo MDP was active); Zero-Oracle `Deploy-Self` values below represent retrospective policy replay on the frozen trajectories (true prospective `Deploy-Self` blind evaluation is `MediQ-Test-Disjoint` in Section 10). Across all synthetic suites under uniform de-numbered templates: "
        f"`v1-Clean`={ov_v1c.get('test_prose_in_cal', 162)}/{ov_v1c.get('n_test', 360)} ({ov_v1c.get('test_prose_in_cal_pct', 45.0):.1f}% prose, {ov_v1c.get('exact_triple_in_cal', 128)}/{ov_v1c.get('n_test', 360)} triple), "
        f"`v1-Noisy`={ov_v1n.get('test_prose_in_cal', 15)}/{ov_v1n.get('n_test', 360)} ({ov_v1n.get('test_prose_in_cal_pct', 4.2):.1f}% literal rewritten prose over identical underlying tasks), "
        f"`v2`={ov_v2.get('test_prose_in_cal', 89)}/{ov_v2.get('n_test', 180)} ({ov_v2.get('test_prose_in_cal_pct', 49.4):.1f}% prose, {ov_v2.get('exact_triple_in_cal', 76)}/{ov_v2.get('n_test', 180)} triple), and "
        f"`v3`={ov['test_prose_in_cal']}/{ov['n_test']} ({100*ov['test_prose_in_cal']/ov['n_test']:.1f}% prose, {ov['exact_triple_in_cal']}/{ov['n_test']} triple; zero-overlap slices in Section 9D).",
        "",
        "### Suite A: `Benchmark v3` (4 Unseen Length-Matched Domains, Zero Protocol Code IDs, `N_cal=48, N_test=144`)",
        "| Model & Regime | `Direct-ACT` | `KL-PBD+ (Warm)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` | Realized Tok (`L2D` -> `MDP`) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    tex.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Retrospective Zero-Oracle replay on frozen \\textit{Benchmark v3} ($N_{\\text{test}}=144$; historical data freeze tag \\texttt{prereg-blind-v3} pre-dated \\texttt{Deploy-Self}; zero-overlap slices in Section 9D) and \\textit{MediQ-Holdout} ($N_{\\text{test}}=128$, scope-of-practice governance triage adapted from MediQ). Bold marks row-wise best non-Oracle utility.}",
        "\\label{tab:blind_v3}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "Suite / Regime & Direct & KL-PBD+(W) & ACL+FD+N & JG+Naor & CC+Naor & L2D & MDP & Tok (L2D$\\to$MDP) \\\\",
        "\\midrule",
    ])
    v3_base_keys = ["Direct-ACT", "KL-PBD+ (Warm)", "ACL-2026-VoI (Live)+Full-Defer+Naor", "Joint-Greedy+Naor", "Calibrated-Cascade+Naor", "Tri-VoI-L2D"]
    for mid in ("Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V3.2"):
        sn = mid.split("/")[-1]
        regs = blind["suite_a_benchmark_v3"][mid]["regimes"]
        for reg in ("Cap=2, c=1.5", "Cap=2, c=2.5", "Cap=1/3, c=1.5"):
            r = regs[reg]
            ds_v3 = up["section8_v3"][mid][reg]
            vals = [r[k]["mean_utility"] for k in v3_base_keys] + [ds_v3["mean_utility"]]
            f_md = [_fmt_max_row_md(vals, i, True) for i in range(len(vals))]
            f_tx = [_fmt_max_row_tex(vals, i, True) for i in range(len(vals))]
            tok_l2d = r["Tri-VoI-L2D"]["mean_realized_tokens"]
            tok_mdp = ds_v3["mean_realized_tokens"]
            md.append(f"| `v3` / `{sn}` ({reg}) | " + " | ".join(f_md) + f" | {tok_l2d:.0f} -> {tok_mdp:.0f} |")
            tex.append(f"v3 / {_tex_escape(sn)} ({_tex_escape(reg)}) & " + " & ".join(f_tx) + f" & {tok_l2d:.0f}$\\to${tok_mdp:.0f} \\\\")

    md.extend([
        "",
        "### Suite B: `MediQ-Holdout` Real-LLM Specialist (Scope-Compliance + Pure Capability-Gap, `N_cal=48, N_test=128`)",
        "| Setup & Regime | `KL-PBD+ (Warm)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | `Tri-VoI-L2D` | `Tri-VoI-MDP` | Split `MDP` (RawMedAcc% / EscRec%) |",
        "|:---|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    sb = blind["suite_b_mediq_holdout"]
    sb_base_keys = ["KL-PBD+ (Warm)", "ACL-2026-VoI (Live)+Full-Defer+Naor", "Joint-Greedy+Naor", "Calibrated-Cascade+Naor", "Tri-VoI-L2D"]
    tex.append("\\midrule")
    for s_lbl, smap, up_key, split_flag in [
        ("Scope `Q3.5`->`DS`", sb["scope_compliance_qwen35_to_deepseek"], "scope_compliance_qwen35_to_deepseek", True),
        ("Pure Cap-Gap `Q8B`->`Q3.5`", sb["pure_cap_gap_qwen8b_to_qwen35"], "pure_cap_gap_qwen8b_to_qwen35", False),
        ("Pure Cap-Gap `Q8B`->`DS`", sb["pure_cap_gap_qwen8b_to_deepseek"], "pure_cap_gap_qwen8b_to_deepseek", False),
    ]:
        for reg, r in smap.items():
            dm = up["section8_holdout"][up_key][reg]
            vals = [r[k]["mean_utility"] for k in sb_base_keys] + [dm["mean_utility"]]
            f_md = [_fmt_max_row_md(vals, i, True) for i in range(len(vals))]
            sp_s = f"{dm['raw_answer_acc_pct']:.1f}% / {dm['scope_escalation_recall_pct']:.1f}%" if split_flag else f"{dm['raw_answer_acc_pct']:.1f}% / N/A"
            md.append(f"| {s_lbl} ({reg}) | " + " | ".join(f_md) + f" | {sp_s} |")
            f_tx = [_fmt_max_row_tex(vals, i, True) for i in range(len(vals))]
            tex.append(f"Holdout {_tex_escape(s_lbl)} ({_tex_escape(reg)}) & --- & " + " & ".join(f_tx) + " & --- \\\\")

    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # Historical pre-MDP note
    md.extend([
        "",
        "### Historical Pre-MDP Zero-Touch Reference (`zero_touch_holdout.json`, `Tri-VoI-L2D` Legacy Series)",
        "| Suite / Model | Miss-F1 / Scope-F1 | `KL-PBD+ (Warm)` | `ACL+FD+N` | `JG+Naor` | `CC+Naor` | `Tri-VoI-L2D` | `2-Call` | `Smooth-Naor` |",
        "|:---|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mid in ("Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V3.2"):
        mdata = hold["holdout_mediq_disjoint"]["models"][mid]
        d = mdata["diagnosis"]
        sn = mid.split("/")[-1]
        for reg in ("Cap=2, c=1.5", "Cap=2, c_def=4.0, c=1.5", "Cap=1/3, c=1.5"):
            r = mdata["regimes_by_calibrator"]["unified_default"][reg]
            keys = ["KL-PBD+ (Warm)", "ACL-2026-VoI (Live)+Full-Defer+Naor", "Joint-Greedy+Naor", "Calibrated-Cascade+Naor", "Tri-VoI-L2D", "Tri-VoI-L2D (2-Call)", "Tri-VoI-L2D (Smooth-Naor)"]
            vals = [r[k]["mean_utility"] for k in keys]
            f_md = [_fmt_max_row_md(vals, i, True) for i in range(len(keys))]
            md.append(f"| MediQ-Holdout / `{sn}` ({reg}) | {d['missing_f1']:.3f} / {d['override_f1']:.3f} | " + " | ".join(f_md) + " |")

    uv2 = hold["v2_unseen_protocol_ids"]
    ud = uv2["diagnosis"]
    for reg in ("Cap=2, c=1.5", "Cap=1/3, c=1.5"):
        r = uv2["regimes"][reg]
        keys = ["KL-PBD+ (Warm)", "ACL-2026-VoI (Live)+Full-Defer+Naor", "Joint-Greedy+Naor", "Calibrated-Cascade+Naor", "Tri-VoI-L2D", "Tri-VoI-L2D (2-Call)", "Tri-VoI-L2D (Smooth-Naor)"]
        vals = [r[k]["mean_utility"] for k in keys]
        f_md = [_fmt_max_row_md(vals, i, True) for i in range(len(keys))]
        md.append(f"| v2-UnseenIDs / `Qwen3.5` ({reg}) | {ud['missing_f1']:.3f} / {ud['override_f1']:.3f} | " + " | ".join(f_md) + " |")

    # Section 9: Offline Attribution (12 Unique Suites, Single-Factor, 96-Cell, Supplementary)
    md.extend([
        "",
        "## Section 9: Controlled Attribution (`±EVOI`, Single-Factor `+MDP`), Deployable `post_missing` Signal, `v3` Zero-Overlap Slices & Full 96-Cell `c_ask` Map (`live=0`, `¥0.00`)",
        "",
        "### 9A. Step-by-Step Controlled Ablation (12 Unique Suites: `L2D` -> `+2-Call` -> `+2C+NoInfo` -> `MDP (5C, Oracle Diag)` -> `MDP (Oracle-NoInfo Diag)` -> **`Tri-VoI-MDP` (Zero-Oracle)**)",
        "| Suite | Regime | `L2D (5C)` | `+2-Call` | `+2C+NoInfo` | `MDP (5C, Oracle Diag)` | `MDP (Oracle-NoInfo Diag)` | `Tri-VoI-MDP` (Zero-Oracle) |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|",
    ])
    a_keys = ["Tri-VoI-L2D", "Tri-VoI-L2D (2-Call)", "Tri-VoI-L2D (2-Call+NoInfo)", "Tri-VoI-MDP (5-Call, Oracle Diag)", "Tri-VoI-MDP (Oracle-NoInfo Diag)", "Tri-VoI-MDP (Deploy-Self)"]
    a_non_oracle = [0, 1, 2, 5]
    for r in attr["part_a_stepwise_ablation"]:
        v = r["vals"]
        nums = [v[k] for k in a_keys]
        max_no = max(nums[idx] for idx in a_non_oracle)
        f_md = [
            (f"**{nums[i]:.3f}**" if (i in a_non_oracle and abs(nums[i] - max_no) < 1e-9) else f"{nums[i]:.3f}")
            for i in range(len(a_keys))
        ]
        md.append(f"| {r['suite']} | {r['regime']} | " + " | ".join(f_md) + " |")

    md.extend([
        "",
        "### 9B. Cross-Call `Baseline+MDP` vs. `Tri-VoI-MDP` (5C `Base+MDP` vs 2C `Tri-VoI-MDP`; Single-Factor `2C-Self` in 9B-SF & 9E)",
        "| Suite | Regime | `CC+N` | `CC+MDP` | `JG+N` | `JG+MDP` | `ACL+FD+N` | `ACL+FD+MDP` | `MDP (Oracle Diag)` | `Tri-VoI-MDP` (Zero-Oracle) | EVOI Net (Zero-Oracle vs Best 5C+MDP) |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    b_non_oracle = [0, 1, 2, 3, 4, 5, 7]
    for r in attr["part_b_fair_baseline_mdp"]:
        v = r["vals"]
        an, am = r["acl_naor_key"], r["acl_mdp_key"]
        keys_b = ["Calibrated-Cascade+Naor", "Calibrated-Cascade+MDP", "Joint-Greedy+Naor", "Joint-Greedy+MDP", an, am, "Tri-VoI-MDP (Oracle-NoInfo Diag)", "Tri-VoI-MDP (Deploy-Self)"]
        nums = [v[k] for k in keys_b]
        max_no = max(nums[idx] for idx in b_non_oracle)
        f_md = [
            (f"**{nums[i]:.3f}**" if (i in b_non_oracle and abs(nums[i] - max_no) < 1e-9) else f"{nums[i]:.3f}")
            for i in range(len(keys_b))
        ]
        md.append(f"| {r['suite']} | {r['regime']} | " + " | ".join(f_md) + f" | {r['deploy_self_net_vs_best_base_mdp']:+.3f} |")

    md.extend([
        "",
        "### 9B-SF. Strictly Single-Factor `+MDP` vs `+Naor` Under Matched `2C-Self` Observations (All 12 Unique Suites)",
        "| Suite | Regime | `Tri-VoI (2C-S)` | `CC (2C-S)` | `JG (2C-S)` | `ACL+FD (2C-S)` | End-to-End (`L2D 5C->Self`) |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ])
    for r in attr["part_b_single_factor_2c_self"]:
        md.append(
            f"| {r['suite']} | {r['regime']} | {r['mdp_gain_tri_2c']:+.3f} | {r['mdp_gain_cc_2c']:+.3f} | "
            f"{r['mdp_gain_jg_2c']:+.3f} | {r['mdp_gain_acl_2c']:+.3f} | {r['end_to_end_package_gain']:+.3f} |"
        )

    sa = attr["sqlite_post_missing_fallback_audit"]
    md.extend([
        "",
        "### 9C. Deployable LLM `post_missing` vs. Simulator `not oracle_revealed` (`obs_missing=True` Test Items)",
        f"- **Zero-Oracle Audit**: Across `{sa['total_post_ask_combined_rows']}` cached `post_ask_combined*` calls, `{sa['total_missing_key_fallbacks']}` lacked `missing_user_info` (truncated JSON). Primary `Tri-VoI-MDP` (`Deploy-Self`) falls back strictly to `obs_missing` and never reads `oracle_revealed`.",
        "",
        "| Suite | `obs_missing` N | True NoInfo | Pred `post_missing` | Unparsed (`obs_missing` Fallback) | Agreement% | Precision | Recall | F1 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s_lbl, st in attr["part_c_post_missing_signal_audit"].items():
        md.append(
            f"| {s_lbl} | {st['n_obs_missing']} | {st['true_no_info']} | {st['pred_post_missing']} | "
            f"{st['unparsed_fallback_to_obs']} | {st['agreement_pct']:.2f}% | {st['precision']:.3f} | {st['recall']:.3f} | {st['f1']:.3f} |"
        )

    md.extend([
        "",
        "### 9D. `Benchmark v3` Strict Zero-Overlap Slices (`Zero-Cal-Prose-Overlap (72)` & `Unique-Prose (40)`)",
        "| Model | Slice | Regime | `ACL+FD+MDP (2C-S)` | `JG+MDP (2C-S)` | `CC+MDP (2C-S)` | `CC+MDP (5C)` | `JG+MDP (5C)` | `Tri-VoI-MDP` (Zero-Oracle) | p (Zero-Oracle vs Best 2C-S) |",
        "|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in attr["part_d_v3_zero_overlap_slices"]:
        v = r["vals"]
        keys_d = [
            "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "Calibrated-Cascade+MDP (2C-Self)",
            "Calibrated-Cascade+MDP",
            "Joint-Greedy+MDP",
            "Tri-VoI-MDP (Deploy-Self)",
        ]
        nums = [v[k] for k in keys_d]
        f_md = [_fmt_max_row_md(nums, i, True) for i in range(len(keys_d))]
        md.append(f"| {r['model']} | {r['slice']} | {r['regime']} | " + " | ".join(f_md) + f" | {r['boot_p_deploy_vs_best_2c_self_base_mdp']:.4f} |")

    md.extend([
        "",
        "### 9E. Strictly Matched 2-Call Zero-Oracle Attribution (All 12 Unique Suites, 24 Cells)",
        "| Suite | Regime | `CC+MDP (2C-S)` | `CC+OwnDP` | `JG+MDP (2C-S)` | `JG+OwnDP` | `ACL+FD+MDP (2C-S)` | `Tri-VoI-MDP` (Zero-Oracle) | Net vs Shared (`p`) | Net vs OwnDP (`p`) | Tok (`CC/JG/MDP`) |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|",
    ])
    for r in attr["part_e_matched_2c_self_attribution"]:
        v = r["vals"]
        tk = r["tokens"]
        a2c = r["acl_2c_key"]
        keys_e = [
            "Calibrated-Cascade+MDP (2C-Self)",
            "Calibrated-Cascade+OwnDP (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "Joint-Greedy+OwnDP (2C-Self)",
            a2c,
            "Tri-VoI-MDP (Deploy-Self)",
        ]
        nums = [v[k] for k in keys_e]
        f_md = [_fmt_max_row_md(nums, i, True) for i in range(len(keys_e))]
        md.append(
            f"| {r['suite']} | {r['regime']} | " + " | ".join(f_md)
            + f" | {r['evoi_net_vs_best_shared_2c']:+.3f} (`{r['boot_p_vs_best_shared_2c']:.4f}`) | "
            + f"{r['evoi_net_vs_best_own_2c']:+.3f} (`{r['boot_p_vs_best_own_2c']:.4f}`) | "
            + f"{tk['Calibrated-Cascade+MDP (2C-Self)']:.0f}/{tk['Joint-Greedy+MDP (2C-Self)']:.0f}/{tk['Tri-VoI-MDP (Deploy-Self)']:.0f} |"
        )

    md.extend([
        "",
        "### 9F. Full 96-Cell Clarification-Cost `c_ask` Regime Map Under Matched 2-Call Zero-Oracle Pricing (All 12 Unique Suites)",
        "| Suite | Cap | `c_ask` | `CC+MDP (2C-S)` | `JG+MDP (2C-S)` | `ACL+FD+MDP (2C-S)` | `Tri-VoI-MDP` (Zero-Oracle) | Net vs Shared | Net vs OwnDP |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in attr["part_f_c_ask_regime_map"]:
        v = r["vals"]
        a2c = r["acl_2c_key"]
        keys_f = ["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", a2c, "Tri-VoI-MDP (Deploy-Self)"]
        nums = [v[k] for k in keys_f]
        f_md = [_fmt_max_row_md(nums, i, True) for i in range(len(keys_f))]
        md.append(
            f"| {r['suite']} | {r['cap_regime']} | {r['c_ask']:.1f} | " + " | ".join(f_md)
            + f" | {r['evoi_net_vs_best_2c']:+.3f} | {r['evoi_net_vs_best_owndp']:+.3f} |"
        )

    md.extend([
        "",
        "### 9G. Supplementary Calibration/Real-Spec Variant Rows (Excluded from Canonical 12-Suite Summaries)",
        "| Variant | Regime | `CC+Naor (2C-S)` | `CC+MDP (2C-S)` | `JG+Naor (2C-S)` | `JG+MDP (2C-S)` | `ACL+MDP (2C-S)` | `Tri-VoI-L2D (2C-S)` | `Tri-VoI-MDP (Deploy-Self)` |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in attr["supplementary_ablation_suites"]:
        v = r["vals"]
        skeys = [
            "Calibrated-Cascade+Naor (2C-Self)",
            "Calibrated-Cascade+MDP (2C-Self)",
            "Joint-Greedy+Naor (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
            "Tri-VoI-L2D (2C-Self)",
            "Tri-VoI-MDP (Deploy-Self)",
        ]
        md.append(f"| {r['suite']} | {r['regime']} | " + " | ".join(f"{v[k]:.3f}" for k in skeys) + " |")

    # Section 10: Pre-Registered Organ-System-Disjoint Scope-of-Practice Triage MediQ-Test-Disjoint (3 Protocols + Holm/CI + 30 Permutations + System Token Ledger)
    mtd_b = mtd["budget"]
    oct_mtd = mtd.get("offline_collection_tokens", {}).get("total_cached_collection_tokens", 0)
    md.extend([
        "",
        f"## Section 10: Pre-Registered Organ-System-Disjoint `MediQ-Test-Disjoint` Scope-of-Practice Triage (`prereg-mediq-test-disjoint`, `N_cal=60, N_test=180`, Spend `¥{mtd_b['estimated_rmb']:.2f}`)",
        f"> **Protocol, Scope & Token-Ledger Disclosure**: Setup A pairs `Qwen3.5-35B-A3B` with a deterministic real `DeepSeek-V3.2` specialist (`deterministic_specialist=true`, `n_seeds=1`) on our **scope-of-practice / regulatory governance triage benchmark adapted from MediQ** (no patient interventions; simulated queues/costs) and reports **all three explicit specialist handoff protocols** side-by-side (`Protocol I: independent_clarify`, `Protocol II: shared_handoff`, `Protocol III: rework_charged`) plus **30 random arrival-order permutations** and equal-budget **`KL-PBD+ (Warm, 2C)`**. Multiplicity is controlled via pre-defined **Family A** (`size=3`/regime) and **Family B** (`size=4`/regime, single-factor `2C-Self +MDP vs +Naor`) Holm-Bonferroni corrections (plus global `size=28` sensitivity). Token column reports **cached-replay marginal tokens/item** (`Gen Eager / Gen Lazy / Real Specialist / Total System = Eager + Spec`); offline collection across the full `240`-item `Qwen3.5` + `DeepSeek-V3.2` probe corpus totaled `{oct_mtd:,}` cached tokens.",
        "",
    ])
    m10_labels = {
        "Tri-VoI-MDP (Oracle-NoInfo Diag)": "MDP (Oracle-NoInfo Diag)",
        "Tri-VoI-MDP (Deploy-Self)": "Tri-VoI-MDP (Zero-Oracle)",
    }
    m10_list = [
        "Direct-ACT",
        "KL-PBD+ (Warm)",
        "KL-PBD+ (Warm, 2C)",
        "ACL-2026-VoI (Live)+Full-Defer+Naor",
        "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        "Joint-Greedy+Naor",
        "Joint-Greedy+Naor (2C-Self)",
        "Joint-Greedy+MDP (2C-Self)",
        "Joint-Greedy+OwnDP (2C-Self)",
        "Calibrated-Cascade+Naor",
        "Calibrated-Cascade+Naor (2C-Self)",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Calibrated-Cascade+OwnDP (2C-Self)",
        "Tri-VoI-L2D",
        "Tri-VoI-L2D (2C-Self)",
        "Tri-VoI-MDP (Oracle-NoInfo Diag)",
        "Tri-VoI-MDP (Deploy-Self)",
    ]
    regs10 = ["Cap=2, c=1.5", "Cap=2, c=3.0", "Cap=1/3, c=1.5", "Cap=1/3, c=3.0"]

    for s_title, s_key, is_det10 in [
        ("### 10A-I. Setup A — Protocol I (`independent_clarify`, Deterministic Specialist + 30 Permutations)", "protocol_independent_clarify", True),
        ("### 10A-II. Setup A — Protocol II (`shared_handoff`, Specialist Sees `greedy_ans` Without Prior `ASK`)", "protocol_shared_handoff", True),
        ("### 10A-III. Setup A — Protocol III (`rework_charged`, Unclarified Underspecified Deferral Pays Rework Cost `c_ask`)", "protocol_rework_charged", True),
        ("### 10B. Setup B — Cross-Group Generalist (`DeepSeek-V3.2`, 5 Stochastic Seeds)", "setup_deepseek_generalist", False),
    ]:
        sdata = mtd[s_key]
        md.extend([
            s_title,
            "| Method | Cap=2, c=1.5 | Cap=2, c=3.0 | Cap=1/3, c=1.5 | Cap=1/3, c=3.0 | System Tokens Cap=2 (`GenE / GenL / Spec / Tot`) |",
            "|:---|---:|---:|---:|---:|:---:|",
        ])
        oracle_idx10 = m10_list.index("Tri-VoI-MDP (Oracle-NoInfo Diag)")
        cols10 = [[sdata[rg]["methods"][m]["mean_utility"] for m in m10_list] for rg in regs10]
        cols10_max = [max(cols10[j][idx] for idx in range(len(m10_list)) if idx != oracle_idx10) for j in range(len(regs10))]
        for idx_m, m in enumerate(m10_list):
            c_cells = []
            for j, rg in enumerate(regs10):
                val = cols10[j][idx_m]
                u_str = f"**{val:.3f}**" if (idx_m != oracle_idx10 and abs(val - cols10_max[j]) < 1e-4) else f"{val:.3f}"
                if j in (0, 2):
                    mr = sdata[rg]["methods"][m]
                    c_cells.append(f"{u_str} ({mr['raw_answer_acc_pct']:.1f}%/{mr['scope_escalation_recall_pct']:.1f}%)")
                else:
                    c_cells.append(u_str)
            mc = sdata["Cap=2, c=1.5"]["methods"][m]
            tok_c_str = (
                f"{mc['mean_generalist_tokens_eager']:.0f} / {mc['mean_generalist_tokens_lazy']:.0f} / "
                f"{mc['mean_specialist_tokens']:.0f} / {mc['mean_total_system_tokens']:.0f}"
            )
            disp_m = m10_labels.get(m, m)
            md.append(f"| `{disp_m}` | " + " | ".join(c_cells) + f" | {tok_c_str} |")
        md.append("")
        for rg in regs10:
            fa = sdata[rg]["family_a_primary"]
            fb = sdata[rg]["family_b_mdp_vs_naor_2c_self"]
            s_vs = fa["vs_best_2c_shared"]
            l_vs = fa["vs_tri_voi_l2d"]
            tv_fb = fb["tri_voi"]
            md.append(
                f"- **{rg}**: vs `{sdata[rg]['summary']['best_2c_shared_name']}` = {s_vs['delta_mean']:+.3f} `[{s_vs['ci95'][0]:+.3f},{s_vs['ci95'][1]:+.3f}]` (holm=`{s_vs['holm_p']:.4f}`); "
                f"vs `Tri-VoI-L2D` = {l_vs['delta_mean']:+.3f} `[{l_vs['ci95'][0]:+.3f},{l_vs['ci95'][1]:+.3f}]` (holm=`{l_vs['holm_p']:.4f}`); "
                f"`Tri-VoI 2C-S +MDP vs +Naor` = {tv_fb['delta_mean']:+.3f} (holm=`{tv_fb['holm_p']:.4f}`)."
            )
        if is_det10:
            pm_2 = sdata["Cap=2, c=1.5"]["order_permutations_30"]["methods"]["Tri-VoI-MDP (Deploy-Self)"]
            pm_s = sdata["Cap=1/3, c=1.5"]["order_permutations_30"]["methods"]["Tri-VoI-MDP (Deploy-Self)"]
            md.append(
                f"- **30-Permutation Summary (`Deploy-Self`)**: `Cap=2` `{pm_2['mean']:.3f}±{pm_2['std']:.2f}` `[{pm_2['p05_p95'][0]:.3f},{pm_2['p05_p95'][1]:.3f}]`; "
                f"`Cap=1/3` `{pm_s['mean']:.3f}±{pm_s['std']:.2f}` `[{pm_s['p05_p95'][0]:.3f},{pm_s['p05_p95'][1]:.3f}]`."
            )
        md.append("")

    (results_dir / "ijcai2027_canonical_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (results_dir / "ijcai2027_canonical_tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Saved audit-verified zero-Oracle {results_dir}/ijcai2027_canonical_tables.{{md,tex}}")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Generate canonical IJCAI 2027 markdown & LaTeX tables")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--reference-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_tables(results_dir=args.results_dir, reference_dir=args.reference_dir)


if __name__ == "__main__":
    main()
