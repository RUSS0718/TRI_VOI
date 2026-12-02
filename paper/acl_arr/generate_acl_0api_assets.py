# -*- coding: utf-8 -*-
"""Generate Morandi Vector Figures & SteeM-Styled LaTeX Tables for Unified CoVoI (ACL ARR).

Reads strictly from:
  - paper/acl_arr/all_experiments/01_acl_0api_diagnostics/acl_0api_suite.json
  - paper/acl_arr/all_experiments/01_acl_0api_diagnostics/covoi_ablation_and_kappa.json
  - paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/paper_hardening_offline.json (Prop. 5B theoretical curve)

Outputs strictly to:
  - paper/acl_arr/figs/*.{pdf,png,svg}
  - paper/acl_arr/tables/*.tex
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACL_DIR = Path(__file__).resolve().parent
IJCAI_RES = ACL_DIR / "all_experiments" / "00_ijcai2027_frozen_core"
ACL_RES = ACL_DIR / "all_experiments" / "01_acl_0api_diagnostics"
FIGS_OUT = ACL_DIR / "figs"
TABS_OUT = ACL_DIR / "tables"

for d in (FIGS_OUT, TABS_OUT):
    d.mkdir(parents=True, exist_ok=True)

MORANDI: Dict[str, str] = {
    "covoi_primary": "#2B4C7E",  # Deep Slate Indigo (Unified CoVoI)
    "covoi": "#4A749F",          # Morandi Steel Blue (Ablation / S1)
    "covoi_light": "#DCE7F2",    # Soft ice tint
    "rose": "#C46D76",           # Dusty Rose (Risk / Error / KL-PBD+ / Reversal)
    "rose_light": "#F6E4E6",
    "sage": "#6FA391",           # Sage Green (Clarify Resolved / Cascade+DP)
    "sage_light": "#E3F0EB",
    "sand": "#C9A461",           # Warm Muted Sand (Waste Defer / SC-Naor)
    "sand_light": "#F7F0E1",
    "lavender": "#8A82A8",       # Soft Lavender (NetVoI+DP)
    "slate": "#7D8590",          # Neutral Slate
    "silver": "#C4C9D0",         # Light Silver (Direct-ACT / Neutral)
    "text": "#262B33",
    "muted": "#5C6573",
    "grid": "#E7EAF0",
    "border": "#D0D7E2",
}

_PDF_META = {"Creator": "covoi_acl_arr_0api", "Producer": "matplotlib", "CreationDate": None}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#AEB7C4",
        "axes.linewidth": 0.70,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.8,
        "axes.labelcolor": MORANDI["text"],
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.color": MORANDI["text"],
        "ytick.color": MORANDI["text"],
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "grid.color": MORANDI["grid"],
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=MORANDI["grid"], lw=0.55)
    else:
        ax.grid(False)


def _check_text_overlaps(fig: plt.Figure, stem: str) -> int:
    """Detect bounding-box overlaps among non-legend texts inside each axis."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overlaps = 0
    for ax_idx, ax in enumerate(fig.axes):
        boxes: List[Tuple[str, Any]] = []
        for t in ax.texts:
            txt = t.get_text().strip()
            if not txt:
                continue
            bb = t.get_window_extent(renderer=renderer)
            if bb.width <= 0 or bb.height <= 0:
                continue
            boxes.append((txt.replace("\n", " "), bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    overlaps += 1
                    print(f"  [OVERLAP WARN] {stem} ax{ax_idx}: '{boxes[i][0]}' <-> '{boxes[j][0]}'")
    print(f"  [Overlap Check] {stem}: {overlaps} internal text overlaps")
    return overlaps


def _save_fig(fig: plt.Figure, stem: str) -> None:
    _check_text_overlaps(fig, stem)
    fig.savefig(FIGS_OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05, metadata=_PDF_META)
    fig.savefig(FIGS_OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIGS_OUT / f"{stem}.svg", format="svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Saved] figs/{stem}.{{pdf,png,svg}}")


# ---------------------------------------------------------------------------
# Figure 3: 2D Pareto + Decomposed 5-Slice Breakdown + Cost-Backoff Sweep
# ---------------------------------------------------------------------------


def make_fig3_pareto_breakdown_sweep(acl: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.6, 3.65),
        gridspec_kw={"width_ratios": [1.0, 1.32, 0.96], "wspace": 0.34},
    )

    e01_cn = acl["e01_decomposed"]["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]
    e01_cn2 = acl["e01_decomposed"]["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]

    # Panel a: 2D Pareto Frontier (Speedup vs Legal Cap=1/3 Utility)
    pts = [
        ("KL-PBD+", e01_cn2["KL-PBD+"]["lazy_token_speedup_vs_sc"], e01_cn["KL-PBD+"]["mean_utility"], "X", MORANDI["rose"], 54, (6, 4)),
        ("NetVoI+DP", e01_cn2["NetVoI+DP"]["lazy_token_speedup_vs_sc"], e01_cn["NetVoI+DP"]["mean_utility"], "D", MORANDI["lavender"], 48, (6, -3)),
        ("SC-Naor (5C)", 1.00, e01_cn["SC-Naor (5C)"]["mean_utility"], "o", MORANDI["sand"], 54, (6, 4)),
        ("JG+DP", e01_cn2["Joint-Greedy+DP"]["lazy_token_speedup_vs_sc"], e01_cn["Joint-Greedy+DP"]["mean_utility"], "v", MORANDI["slate"], 54, (-8, -14)),
        ("Cascade+DP", e01_cn2["Cascade+DP"]["lazy_token_speedup_vs_sc"], e01_cn["Cascade+DP"]["mean_utility"], "^", MORANDI["sage"], 56, (-14, -14)),
        ("CoVoI", e01_cn2["CoVoI"]["lazy_token_speedup_vs_sc"], e01_cn["CoVoI"]["mean_utility"], "*", MORANDI["covoi_primary"], 175, (-38, -3)),
    ]
    # Non-dominated Pareto frontier in (speedup, utility)
    sorted_pts = sorted([(p[1], p[2]) for p in pts], key=lambda t: (-t[0], -t[1]))
    frontier = []
    max_u = -1e9
    for sx, uy in sorted_pts:
        if uy > max_u:
            frontier.append((sx, uy))
            max_u = uy
    if len(frontier) >= 2:
        ax1.plot([p[0] for p in frontier], [p[1] for p in frontier], "--", color=MORANDI["text"], lw=1.15, label="Pareto frontier", zorder=2)

    for lbl, sx, uy, mk, col, sz, (dx, dy) in pts:
        hero = (lbl == "CoVoI")
        ax1.scatter([sx], [uy], marker=mk, s=sz, color=col,
                    edgecolors=("#1D3557" if hero else "white"), linewidths=(0.8 if hero else 0.55), zorder=(5 if hero else 4))
        ax1.annotate(
            lbl, xy=(sx, uy), xytext=(dx, dy), textcoords="offset points",
            fontsize=(8.2 if hero else 7.4), fontweight=("bold" if hero else "normal"),
            color=(MORANDI["covoi_primary"] if hero else MORANDI["text"]),
        )
    max_sx = max(p[1] for p in pts)
    max_uy = max(p[2] for p in pts)
    ax1.annotate(
        "Optimal", xy=(max_sx + 0.35, max_uy + 0.20), xytext=(max_sx - 0.15, max_uy + 0.10),
        fontsize=7.6, fontweight="bold", color=MORANDI["covoi_primary"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_primary"], lw=1.0),
    )
    ax1.set_xlim(0.85, max(3.55, max_sx + 0.45))
    ax1.set_ylim(0.80, max(3.65, max_uy + 0.35))
    ax1.set_xlabel("Lazy Token Speedup vs. SC-Naor ($\\times$)")
    ax1.set_ylabel("ContractNLI Utility (Cap = 1/3)")
    _clean_ax(ax1, "both")
    ax1.legend(loc="lower left", fontsize=7.6)
    ax1.set_title("a   2D Pareto Frontier", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel b: 100% Horizontal Stacked Outcome Breakdown (ContractNLI Cap=1/3 P-I)
    methods_b = [
        ("Direct-ACT", "Direct-ACT"),
        ("KL-PBD+", "KL-PBD+"),
        ("NetVoI+DP", "NetVoI+DP"),
        ("SC-Naor", "SC-Naor (5C)"),
        ("Cascade+DP", "Cascade+DP"),
        ("CoVoI", "CoVoI"),
    ]
    slice_defs = [
        ("s1_act_ok_pct", "S1 ACT OK", MORANDI["covoi"]),
        ("clarify_resolved_pct", "Clarify OK", MORANDI["sage"]),
        ("safe_mandatory_defer_pct", "Safe Mand. Defer", MORANDI["covoi_primary"]),
        ("waste_defer_pct", "Waste Defer", MORANDI["sand"]),
        ("err_or_missed_mandatory_pct", "Error / Miss", MORANDI["rose"]),
    ]
    y_pos = np.arange(len(methods_b))
    lefts = np.zeros(len(methods_b))
    for skey, slbl, scol in slice_defs:
        vals = np.array([e01_cn[mkey]["slices_5way"][skey] for _, mkey in methods_b], dtype=float)
        ax2.barh(y_pos, vals, left=lefts, height=0.58, color=scol, edgecolor="white", lw=0.6, label=slbl, zorder=3)
        for i, v in enumerate(vals):
            if v >= 13.5:
                txt_col = "white" if scol in (MORANDI["covoi_primary"], MORANDI["covoi"], MORANDI["rose"]) else MORANDI["text"]
                ax2.text(lefts[i] + v / 2.0, i, f"{v:.0f}%", ha="center", va="center", fontsize=7.1, fontweight="bold", color=txt_col, zorder=4)
        lefts += vals

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for lbl, _ in methods_b], fontsize=7.8)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.get_yticklabels()[-1].set_color(MORANDI["covoi_primary"])
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Share of ContractNLI Test Items (%)")
    _clean_ax(ax2, "x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=3, fontsize=7.2, columnspacing=0.9, handlelength=1.1)
    ax2.set_title("b   Outcome & Safety Breakdown (1/3)", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel c: Clarification Cost Backoff Sweep (c_ask = 0.5..4.5)
    c_rows = acl["e02_sensitivity"]["c_ask_rows"]
    series = [
        ("CoVoI", "CoVoI", MORANDI["covoi_primary"], "o", 2.0, 4),
        ("Cascade+DP", "Cascade+DP", MORANDI["sage"], "s", 1.35, 3),
        ("JG+DP", "Joint-Greedy+DP", MORANDI["sand"], "^", 1.35, 2),
        ("KL-PBD+", "KL-PBD+", MORANDI["rose"], "x", 1.25, 2),
    ]
    for cap_reg, ls in [("Cap=2/2", "-"), ("Cap=1/3", "--")]:
        sub = sorted([c for c in c_rows if c["cap_regime"] == cap_reg], key=lambda z: z["c_ask"])
        cs = [c["c_ask"] for c in sub]
        for disp, k, col, mk, lw, zo in series:
            ys = [c["methods"][k] for c in sub]
            kw = dict(markeredgewidth=0.5, markeredgecolor="white") if mk != "x" else dict(markeredgewidth=1.1)
            ax3.plot(cs, ys, marker=mk, ls=ls, color=col, lw=lw, ms=4.2, zorder=zo,
                     label=(disp if cap_reg == "Cap=2/2" else None), **kw)
    sub2 = sorted([c for c in c_rows if c["cap_regime"] == "Cap=2/2"], key=lambda z: z["c_ask"])
    c45 = next(c for c in sub2 if abs(c["c_ask"] - 4.5) < 1e-6)
    u_cov_45 = c45["methods"]["CoVoI"]
    u_cas_45 = c45["methods"]["Cascade+DP"]
    ax3.annotate(
        f"Auto backoff\n({u_cov_45:.2f} vs {u_cas_45:.2f})", xy=(4.5, u_cov_45), xytext=(1.95, 5.05),
        fontsize=7.4, fontweight="bold", color=MORANDI["covoi_primary"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_primary"], lw=0.9),
    )
    ax3.set_ylim(-0.25, 5.95)
    ax3.set_xticks([0.5, 1.5, 3.0, 4.5])
    ax3.set_xlabel("Clarification Cost $c_{\\mathrm{ask}}$ (solid 2/2, dashed 1/3)")
    ax3.set_ylabel("Mean Net Utility")
    _clean_ax(ax3, "y")
    ax3.legend(loc="lower left", ncol=2, fontsize=7.3, columnspacing=0.7, handlelength=1.2)
    ax3.set_title("c   Clarification Cost Backoff", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    _save_fig(fig, "fig3_pareto_breakdown_sweep")


# ---------------------------------------------------------------------------
# Figure 4: Prop. 5B Stage-2 Reversal + 20-Cell Component Ablation + N_cal Scaling
# ---------------------------------------------------------------------------


def make_fig4_reversal_ablation_scaling(hard: Dict[str, Any], abl: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 3.55), gridspec_kw={"wspace": 0.34})

    # Panel a: Controlled Stage-2 Reversal (Proposition 5B)
    iv = hard["b2_prop5b_audit_and_intervention"]["intervention_curves"]
    c13 = iv["ContractNLI (Q3.5->DS, Cap=1/3)"]
    c2 = iv["ContractNLI (Q3.5->DS, Cap=2)"]
    v1_13 = iv["v1-Clean (Q3.5, Cap=1/3)"]

    ax1.axhspan(0.0, 1.15, color=MORANDI["covoi_light"], alpha=0.40, zorder=0)
    ax1.axhspan(-3.55, 0.0, color=MORANDI["rose_light"], alpha=0.40, zorder=0)
    ax1.axhline(0, color=MORANDI["text"], ls="--", lw=0.85, zorder=1)
    ax1.plot([r["realized_eta_ovr"] for r in c13], [r["delta_u_stage2_switch"] for r in c13], "o-",
             color=MORANDI["rose"], lw=1.7, ms=4.0, mec="white", mew=0.45, label="CNLI (1/3)", zorder=4)
    ax1.plot([r["realized_eta_ovr"] for r in c2], [r["delta_u_stage2_switch"] for r in c2], "s--",
             color=MORANDI["sage"], lw=1.45, ms=3.8, mec="white", mew=0.45, label="CNLI (2/2)", zorder=3)
    ax1.plot([r["realized_eta_ovr"] for r in v1_13], [r["delta_u_stage2_switch"] for r in v1_13], "^-.",
             color=MORANDI["covoi_primary"], lw=1.55, ms=4.0, mec="white", mew=0.45, label="v1-Clean (1/3)", zorder=3)

    eta_cnli = c13[1]["theo_eta_star"]
    eta_v1 = v1_13[3]["local_eta_star_mean"]
    ax1.axvline(eta_cnli, color=MORANDI["rose"], ls=":", lw=1.05, zorder=2)
    ax1.axvline(eta_v1, color=MORANDI["covoi_primary"], ls=":", lw=1.05, zorder=2)
    ax1.text(eta_cnli + 0.02, -1.75, f"$\\eta^*_{{\\mathrm{{CNLI}}}}={eta_cnli:.2f}$", ha="right", fontsize=7.5, fontweight="bold", color=MORANDI["rose"])
    ax1.text(eta_v1 - 0.02, 0.65, f"$\\bar{{\\eta}}^*_{{\\mathrm{{v1}}}}={eta_v1:.2f}$", ha="left", fontsize=7.5, fontweight="bold", color=MORANDI["covoi_primary"])
    ax1.invert_xaxis()
    ax1.set_ylim(-3.55, 1.15)
    ax1.set_xlabel("Stage-2 Precision $\\eta_{\\mathrm{ovr}}$")
    ax1.set_ylabel("Stage-2 Switch $\\Delta_{\\mathrm{net}}^{\\mathrm{S2}}$")
    _clean_ax(ax1, "y")
    ax1.legend(loc="lower left", fontsize=7.4, handlelength=1.3)
    ax1.set_title("a   Prop. 5B Stage-2 Reversal", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel b: 20-Cell Component Ablation (Mean Utility vs Worst-Case Regret)
    ab_sum = abl["ablation_summary"]
    ab_order = [
        ("CoVoI", "CoVoI (Unified)", MORANDI["covoi_primary"]),
        ("w/o Online Pi", "w/o Online $\\pi$", MORANDI["covoi"]),
        ("w/o HEB", "w/o HEB", MORANDI["sage"]),
        ("w/o Online Guard", "w/o Online Guard", MORANDI["sand"]),
        ("w/o Online & HEB", "w/o Online & HEB", MORANDI["rose"]),
    ]
    y_b = np.arange(len(ab_order))
    regs = [ab_sum[k]["worst_regret_vs_best_ext"] for k, _, _ in ab_order]
    cols = [col for _, _, col in ab_order]
    ax2.barh(y_b, regs, height=0.56, color=cols, edgecolor="white", lw=0.6, zorder=3)
    for i, (k, _, _) in enumerate(ab_order):
        s = ab_sum[k]
        ax2.text(
            s["worst_regret_vs_best_ext"] + 0.015, i,
            f"{s['worst_regret_vs_best_ext']:.3f} ($\\bar{{U}}={s['mean_util']:.3f}$)",
            va="center", ha="left", fontsize=7.0,
            fontweight=("bold" if k == "CoVoI" else "normal"),
            color=(MORANDI["covoi_primary"] if k == "CoVoI" else MORANDI["text"]),
        )
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([lbl for _, lbl, _ in ab_order], fontsize=7.6)
    ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.get_yticklabels()[0].set_color(MORANDI["covoi_primary"])
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(regs) * 1.48)
    ax2.set_xlabel("Worst-Case Regret vs. Best Ext. ($\\downarrow$)")
    _clean_ax(ax2, "x")
    ax2.set_title("b   20-Cell Component Ablation", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel c: N_cal Scaling Curve (HEB shrinkage vs 2D & 1D Merged)
    sc = abl["ncal_scaling"]
    ns = [r["n_cal"] for r in sc["Cap=2/2"]]
    all_vals = []
    for ck, ls, cl in [("Cap=2/2", "-", "2/2"), ("Cap=1/3", "--", "1/3")]:
        rows = sc[ck]
        y2 = [r["mean_2d"] for r in rows]
        y1 = [r["mean_1d"] for r in rows]
        yh = [r["mean_heb"] for r in rows]
        all_vals.extend(y2 + y1 + yh)
        ax3.plot(ns, y2, "s", ls=ls, color=MORANDI["sage"], lw=1.35, ms=4.0, label=f"w/o HEB 2D ({cl})")
        ax3.plot(ns, y1, "^", ls=ls, color=MORANDI["sand"], lw=1.35, ms=4.0, label=f"1D Merged ({cl})")
        ax3.plot(ns, yh, "o", ls=ls, color=MORANDI["covoi_primary"], lw=2.0, ms=4.5, mec="white", mew=0.5, label=f"CoVoI HEB ({cl})", zorder=4)
    ax3.set_xticks(ns)
    ax3.set_xlabel("Calibration Set Size $N_{\\mathrm{cal}}$")
    ax3.set_ylabel("4-Domain Mean Utility")
    ax3.set_ylim(min(all_vals) - 0.15, max(all_vals) + 0.15)
    _clean_ax(ax3, "y")
    ax3.legend(loc="center left", ncol=2, fontsize=6.9, columnspacing=0.60, handlelength=1.2)
    ax3.set_title("c   Calibration Size Scaling (HEB)", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    _save_fig(fig, "fig4_reversal_ablation_scaling")


# ---------------------------------------------------------------------------
# Diagnostic Figure S: Risk-Ratio Sensitivity, Bursty Streams, Cross-Backbone
# ---------------------------------------------------------------------------


def make_figS_sensitivity_bursty(acl: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 3.55), gridspec_kw={"wspace": 0.31})

    # Panel a: Risk-Aversion Ratio |R-|/R+ Sweep (ContractNLI Cap=1/3)
    sens = [r for r in acl["e02_sensitivity"]["rows"] if r["domain"] == "contractnli_setup_a" and r["cap_regime"] == "Cap=1/3" and r["sweep_type"] == "risk_ratio"]
    ratios = [r["risk_ratio"] for r in sens]
    for lbl, col, mk, lw, ls in [
        ("CoVoI", MORANDI["covoi_primary"], "o", 2.0, "-"),
        ("Cascade+DP", MORANDI["sage"], "^", 1.3, ":"),
        ("SC-Naor (5C)", MORANDI["sand"], "s", 1.35, "-."),
        ("KL-PBD+", MORANDI["rose"], "x", 1.35, "-"),
    ]:
        ys = [r["methods"][lbl]["mean_utility"] for r in sens]
        kw = dict(mec="white", mew=0.45) if mk != "x" else dict(mew=1.1)
        ax1.plot(ratios, ys, marker=mk, ls=ls, color=col, lw=lw, ms=4.3, label=lbl, **kw)
    ax1.axhline(0, color=MORANDI["muted"], ls=":", lw=0.75)
    r30 = next(r for r in sens if abs(r["risk_ratio"] - 3.0) < 1e-6)
    u30 = r30["methods"]["CoVoI"]["mean_utility"]
    d30 = r30["covoi_vs_best_ext"]
    ax1.annotate(
        f"{d30:+.2f} vs. Best Ext.", xy=(3.0, u30), xytext=(2.02, max(1.6, u30 + 2.9)),
        fontsize=7.5, fontweight="bold", color=MORANDI["covoi_primary"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_primary"], lw=0.9),
    )
    ax1.set_xticks(ratios)
    ax1.set_xlabel("Error Risk Ratio $|R_-|/R_+$")
    ax1.set_ylabel("ContractNLI Utility (Cap = 1/3)")
    _clean_ax(ax1, "y")
    ax1.legend(loc="lower left", fontsize=7.2, handlelength=1.3)
    ax1.set_title("a   Risk-Aversion Sensitivity", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel b: Non-Stationary & Bursty Arrival Regimes (ContractNLI mu=1/3)
    bdata = acl["e03_bursty"]["contractnli_setup_a"]
    regs = [("uniform", "Uniform"), ("peak_wave", "Peak\nWave"), ("clustered_surge", "Clustered\nSurge"), ("stochastic_burst", "Stoch.\nBurst")]
    x = np.arange(len(regs))
    w = 0.18
    for idx, (mlbl, col) in enumerate([
        ("KL-PBD+", MORANDI["rose"]),
        ("SC-Naor (5C)", MORANDI["sand"]),
        ("Cascade+DP", MORANDI["sage"]),
        ("CoVoI", MORANDI["covoi_primary"]),
    ]):
        vs = [bdata[rk][mlbl]["mean_utility"] for rk, _ in regs]
        ax2.bar(x + (idx - 1.5) * w, vs, width=w, color=col, edgecolor="white", lw=0.45, label=mlbl, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in regs], fontsize=7.5)
    ax2.set_ylim(0, 4.15)
    ax2.set_ylabel("ContractNLI Utility ($\\mu=1/3$)")
    _clean_ax(ax2, "y")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.1, columnspacing=0.7, handlelength=1.1)
    ax2.set_title("b   Bursty & Clustered Arrivals", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel c: Cross-Backbone & Unified Lift
    brows = acl["e04_probe_and_backbones"]["backbone_rows"]
    show_specs = [
        ("v1-Clean", "Qwen3-8B", "v1\n8B"),
        ("v1-Clean", "GLM-4.5-Air", "v1\nGLM"),
        ("v1-Clean", "Qwen3.5-35B", "v1\nQ3.5"),
        ("v1-Noisy", "Qwen3.5-35B", "Noisy\nQ3.5"),
        ("Public-Tri", "Qwen3.5-35B->DS", "PubTri\nQ3.5"),
        ("Public-Tri", "DeepSeek-V3.2", "PubTri\nDS"),
    ]
    sel_rows = [next(r for r in brows if r["suite"] == s and r["model"] == m) for s, m, _ in show_specs]
    x3 = np.arange(len(sel_rows))
    w3 = 0.25
    ax3.bar(x3 - w3, [r["KL-PBD+"] for r in sel_rows], width=w3, color=MORANDI["rose"], edgecolor="white", lw=0.45, label="KL-PBD+", zorder=2)
    ax3.bar(x3, [r["w/o Online & HEB"] for r in sel_rows], width=w3, color=MORANDI["covoi"], edgecolor="white", lw=0.45, label="w/o Online & HEB", zorder=3)
    ax3.bar(x3 + w3, [r["CoVoI"] for r in sel_rows], width=w3, color=MORANDI["covoi_primary"], edgecolor="white", lw=0.45, label="CoVoI", zorder=4)
    for i, r in enumerate(sel_rows):
        dg = r["delta_covoi_minus_ablation"]
        if dg > 0.03:
            ax3.text(i + w3, r["CoVoI"] + 0.08, f"+{dg:.2f}", ha="center", va="bottom",
                     fontsize=7.1, fontweight="bold", color=MORANDI["covoi_primary"])
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, _, lbl in show_specs], fontsize=7.2)
    ax3.set_ylim(0, 4.65)
    ax3.set_ylabel("Mean Net Utility (Cap = 1/3)")
    _clean_ax(ax3, "y")
    ax3.legend(loc="upper right", fontsize=7.0, handlelength=1.1)
    ax3.set_title("c   Cross-Backbone & Unified Lift", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    _save_fig(fig, "figS_sensitivity_bursty")


# ---------------------------------------------------------------------------
# LaTeX Tables (SteeM + AgentCollab Style)
# ---------------------------------------------------------------------------


def _tex_esc(s: str) -> str:
    rep = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = str(s)
    for k, v in rep.items():
        out = out.replace(k, v)
    return out


def write_tab3_decomposed(acl: Dict[str, Any]) -> None:
    mq = acl["e01_decomposed"]["mediq_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]
    cn = acl["e01_decomposed"]["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]
    order = ["Direct-ACT", "KL-PBD+", "NetVoI+DP", "SC-Naor (5C)", "Joint-Greedy+DP", "Cascade+DP", "CoVoI"]

    cn_kl_miss = cn["KL-PBD+"]["mandatory_miss_pct"]
    cn_cov_miss = cn["CoVoI"]["mandatory_miss_pct"]
    cn_kl_waste = cn["KL-PBD+"]["unnec_q1q2_defer_pct"]
    cn_cov_waste = cn["CoVoI"]["unnec_q1q2_defer_pct"]
    sp_mq = mq["CoVoI"]["lazy_token_speedup_vs_sc"]
    sp_cn = cn["CoVoI"]["lazy_token_speedup_vs_sc"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.4}{9.0}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        (
            r"\caption{\textbf{Decomposed NLP accuracy, escalation safety, queue congestion, and generalist token cost under severe congestion "
            r"($\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$, Protocol I, exact periodic drain).} \textbf{CoVoI} simultaneously suppresses mandatory escalation misses "
            f"({cn_kl_miss:.1f}\\% $\\to$ {cn_cov_miss:.1f}\\%) and wasted easy deferrals ({cn_kl_waste:.1f}\\% $\\to$ {cn_cov_waste:.1f}\\%) on \\texttt{{ContractNLI}} "
            f"while cutting lazy generalist tokens by {min(sp_mq, sp_cn):.2f}--{max(sp_mq, sp_cn):.2f}$\\times$ vs.\\ \\texttt{{SC-Naor (5C)}}.}}"
        ),
        r"\label{tab:decomposed_metrics}",
        r"\begin{tabular}{@{}l|ccccc|cccccc@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c|}{\textbf{Clinical: MediQ-Test-Disjoint ($N=180$)}} & \multicolumn{6}{c}{\textbf{Legal: ContractNLI-Triage ($N=300$)}} \\",
        r"\textbf{Method} & Util$\uparrow$ & Acc\% & Miss\%$\downarrow$ & Waste\%$\downarrow$ & $\bar{Q}$ (Tok) & Util$\uparrow$ & Acc\% & Q1/2 Acc\% & Miss\%$\downarrow$ & Waste\%$\downarrow$ & $\bar{Q}$ (Lazy Tok) \\",
        r"\midrule",
    ]
    for i, m in enumerate(order):
        if i == 4:
            lines.append(r"\midrule")
        rm, rc = mq[m], cn[m]
        row_pf = r"\rowcolor{covoirow}" if m == "CoVoI" else ""
        disp = f"\\textbf{{{m}}}" if m == "CoVoI" else m
        mm = f"{rm['mandatory_miss_pct']:.1f}" if rm["mandatory_miss_pct"] is not None else "100.0"
        mc = f"{rc['mandatory_miss_pct']:.1f}" if rc["mandatory_miss_pct"] is not None else "100.0"
        lines.append(
            f"{row_pf}{disp} & {rm['mean_utility']:.3f} & {rm['acc_pct']:.1f} & {mm} & {rm['unnec_q1q2_defer_pct']:.1f} & {rm['mean_queue_len']:.2f} ({rm['mean_generalist_tokens_lazy']:.0f}) & "
            f"{rc['mean_utility']:.3f} & {rc['acc_pct']:.1f} & {rc['q1q2_local_acc_pct']:.1f} & {mc} & {rc['unnec_q1q2_defer_pct']:.1f} & {rc['mean_queue_len']:.2f} ({rc['mean_generalist_tokens_lazy']:.0f}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TABS_OUT / "tab3_decomposed_metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab5_qualitative(acl: Dict[str, Any]) -> None:
    e05 = acl["e05_case_studies"]
    c1 = e05["case1_relief_win"]
    c2 = e05["case2_guard_interception"]
    c3 = e05["case3_failure_mode"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.3}{9.0}\selectfont",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{\textbf{Verified qualitative case studies extracted verbatim from trajectories and SQLite diagnostic logs (SteeM-style highlighted spans).} \colorbox{sagehl}{Sage spans} indicate resolvable clarifications relieving backlog; \colorbox{rosehl}{rose spans} denote Stage-2 misdiagnosis false alarms or missed conditional red flags.}",
        r"\label{tab:qualitative_cases}",
        r"\begin{tabular}{@{}p{0.17\textwidth}p{0.44\textwidth}p{0.34\textwidth}@{}}",
        r"\toprule",
        r"\textbf{Phenomenon \& ID} & \textbf{Ticket Excerpt, Clarifying Probe \& Revealed Fact} & \textbf{Coupled Decision \& Outcome ($\mathrm{Cap}=1/3$)} \\",
        r"\midrule",
        r"\rowcolor{steemhdr}\multicolumn{3}{@{}l}{\textit{Case 1: Queue Relief Win --- Targeted Clarification Replaces Wasteful Congestion Deferral}} \\",
        f"\\texttt{{{_tex_esc(c1['qid'])}}}\\\\({c1['quadrant']}) & "
        f"\\textbf{{Excerpt}}: ``{_tex_esc(c1['context_snippet'])}''\\\\"
        f"\\textbf{{Probe ASK}}: \\colorbox{{sagehl}}{{{_tex_esc(c1['clarify_q'])}}}\\\\"
        f"\\textbf{{Reply}}: ``{_tex_esc(c1['revealed_fact'])}'' & "
        f"\\textbf{{KL-PBD+}}: \\texttt{{{c1['kl_action']}}} ($q={c1['kl_q_before']:.0f}$), unclarified failure ($U={c1['kl_util']:.1f}$).\\\\"
        f"\\textbf{{CoVoI}}: \\colorbox{{sagehl}}{{\\texttt{{{c1['covoi_action']}}}}} despite $q={c1['covoi_q_before']:.0f}$ ($U={c1['covoi_util']:+.1f}$, \\textbf{{$\\Delta={c1['utility_gain']:+.1f}$}}). \\\\",
    ]
    if c2 is not None:
        lines.extend([
            r"\midrule",
            r"\rowcolor{steemhdr}\multicolumn{3}{@{}l}{\textit{Case 2: Stage-2 Misdiagnosis Starvation \& Online Soft-Guard Interception (Consecutive Pair)}} \\",
            f"\\texttt{{{_tex_esc(c2['qid'])}}}\\\\{{\\scriptsize $\\to$ \\texttt{{{_tex_esc(c2['next_item_qid'])}}}}} & "
            f"\\textbf{{Excerpt}}: ``{_tex_esc(c2['context_snippet'])}''\\\\"
            f"\\textbf{{Probe ASK}}: ``{_tex_esc(c2['clarify_q'])}''\\\\"
            f"\\textbf{{Reply}}: ``\\colorbox{{rosehl}}{{{_tex_esc(c2['revealed_fact'])}}}'' & "
            f"\\textbf{{w/o Online \\& HEB}}: \\colorbox{{rosehl}}{{False Stage-2 DEFER}} ($U={c2['ablation_util']:.2f}$) crowds queue ($\\Delta q_{{\\text{{next}}}}={c2['next_item_q_delta']:+.0f}$).\\\\"
            f"\\textbf{{CoVoI}}: \\colorbox{{covoirow}}{{Stage-2 ACT (Soft Guard)}} ($+{c2['direct_gain']:.2f}$ local) \\& saves \\textbf{{$+{c2['next_item_util_delta']:.2f}$}} downstream (\\textbf{{net $+{c2['direct_gain']+c2['next_item_util_delta']:.2f}$}}). \\\\",
        ])
    lines.extend([
        r"\midrule",
        r"\rowcolor{steemhdr}\multicolumn{3}{@{}l}{\textit{Case 3: Honest Failure Mode --- Unescalated Conditional Clinical Red Flag}} \\",
        f"\\texttt{{{_tex_esc(c3['qid'])}}}\\\\({c3['quadrant']}) & "
        f"\\textbf{{Excerpt}}: ``{_tex_esc(c3['context_snippet'])}''\\\\"
        f"\\textbf{{Probe ASK}}: ``{_tex_esc(c3['clarify_q'])}''\\\\"
        f"\\textbf{{Reply}}: ``\\colorbox{{rosehl}}{{{_tex_esc(c3['revealed_fact'])}}}'' & "
        f"\\textbf{{CoVoI}}: \\colorbox{{rosehl}}{{{_tex_esc(c3['covoi_action'])}}} ($q={c3['q_before']:.0f}$, $U={c3['covoi_util']:.1f}$); although Stage-2 flagged $\\tilde{{o}}_t=1$, DP shadow price exceeded true OOS urgency and acted locally instead of referring. \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (TABS_OUT / "tab5_qualitative_cases.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_supp_tables(acl: Dict[str, Any], abl: Dict[str, Any]) -> None:
    # 1. Sensitivity Table
    sens_rows = [r for r in acl["e02_sensitivity"]["rows"] if r["cap_regime"] == "Cap=1/3"]
    slines = [
        r"\begin{table*}[t]\centering\fontsize{7.5}{9.2}\selectfont\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Payoff asymmetry ($|R_-|/R_+$) and queue penalty ($\gamma$) sensitivity under severe congestion ($\mathrm{Cap}=1/3$, Protocol I).}",
        r"\label{tab:supp_sensitivity}",
        r"\begin{tabular}{@{}ll|ccccc|c@{}}",
        r"\toprule",
        r"\textbf{Domain} & \textbf{Sweep} & KL-PBD+ & NetVoI+DP & SC-Naor & Cascade+DP & \textbf{CoVoI} & $\Delta$ vs.\ Best Ext. \\",
        r"\midrule",
    ]
    for r in sens_rows:
        dname = "MediQ-Disjoint" if "mediq" in r["domain"] else "ContractNLI"
        sname = f"$|R_-|/R_+={r['param_label']}$" if r["sweep_type"] == "risk_ratio" else f"$\\gamma={r['param_label']}$"
        m = r["methods"]
        slines.append(
            f"{dname} & {sname} & {m['KL-PBD+']['mean_utility']:.3f} & {m['NetVoI+DP']['mean_utility']:.3f} & "
            f"{m['SC-Naor (5C)']['mean_utility']:.3f} & {m['Cascade+DP']['mean_utility']:.3f} & "
            f"\\textbf{{{m['CoVoI']['mean_utility']:.3f}}} & {r['covoi_vs_best_ext']:+.3f} \\\\"
        )
    slines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TABS_OUT / "supp_tab_sensitivity.tex").write_text("\n".join(slines) + "\n", encoding="utf-8")

    # 2. Bursty Arrival Table
    blines = [
        r"\begin{table*}[t]\centering\fontsize{7.5}{9.2}\selectfont\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Non-stationary and bursty arrival stress replay ($\mu=1/3$ average service rate, Protocol I).}",
        r"\label{tab:supp_bursty}",
        r"\begin{tabular}{@{}ll|cccc|c@{}}",
        r"\toprule",
        r"\textbf{Domain} & \textbf{Traffic Regime} & KL-PBD+ ($U / \bar{Q}$) & NetVoI+DP & SC-Naor & Cascade+DP & \textbf{CoVoI ($U / \bar{Q}$)} \\",
        r"\midrule",
    ]
    for dkey, dname in [("mediq_setup_a", "MediQ-Disjoint"), ("contractnli_setup_a", "ContractNLI")]:
        b = acl["e03_bursty"][dkey]
        for rk, rlbl in [("uniform", "Uniform (1/3)"), ("peak_wave", "Peak Wave"), ("clustered_surge", "Clustered Surge"), ("stochastic_burst", "Stochastic Burst")]:
            c = b[rk]
            blines.append(
                f"{dname} & {rlbl} & {c['KL-PBD+']['mean_utility']:.3f} ({c['KL-PBD+']['mean_queue_len']:.2f}) & "
                f"{c['NetVoI+DP']['mean_utility']:.3f} & {c['SC-Naor (5C)']['mean_utility']:.3f} & "
                f"{c['Cascade+DP']['mean_utility']:.3f} & "
                f"\\textbf{{{c['CoVoI']['mean_utility']:.3f}}} ({c['CoVoI']['mean_queue_len']:.2f}) \\\\"
            )
    blines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TABS_OUT / "supp_tab_bursty.tex").write_text("\n".join(blines) + "\n", encoding="utf-8")

    # 3. Probe Calibration + Cross-Backbone Table
    plines = [
        r"\begin{table*}[t]\centering\fontsize{7.4}{9.0}\selectfont\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Cross-backbone \texttt{2-Call} probe calibration and unified \textbf{CoVoI} vs.\ static ablation ($\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$).}",
        r"\label{tab:supp_probe_5models}",
        r"\begin{tabular}{@{}ll|cccccc@{}}",
        r"\toprule",
        r"\textbf{Suite} & \textbf{Backbone} & $\eta_{\mathrm{ovr}}$ & KL-PBD+ & JG+DP & w/o Online \& HEB & \textbf{CoVoI} & $\Delta$ Lift \\",
        r"\midrule",
    ]
    for r in acl["e04_probe_and_backbones"]["backbone_rows"]:
        eta_s = f"{r['eta_ovr']:.3f}" if r["eta_ovr"] is not None else "--"
        plines.append(
            f"{_tex_esc(r['suite'])} & {_tex_esc(r['model'])} & {eta_s} & {r['KL-PBD+']:.3f} & "
            f"{r['Joint-Greedy+DP']:.3f} & {r['w/o Online & HEB']:.3f} & "
            f"\\textbf{{{r['CoVoI']:.3f}}} & {r['delta_covoi_minus_ablation']:+.3f} \\\\"
        )
    plines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TABS_OUT / "supp_tab_probe_5models.tex").write_text("\n".join(plines) + "\n", encoding="utf-8")

    # 4. 20-Cell Component Ablation & Kappa Sensitivity Table
    ab_sum = abl["ablation_summary"]
    kp_sum = abl["kappa_summary"]
    klines = [
        r"\begin{table}[t]\centering\fontsize{7.6}{9.4}\selectfont\setlength{\tabcolsep}{4.0pt}",
        r"\caption{20-cell component ablation and HEB shrinkage prior strength ($\kappa$) sensitivity across 4 Public Domains, 3 Personas, and 4 High-FPR Stress Suites.}",
        r"\label{tab:supp_ablation_kappa}",
        r"\begin{tabular}{@{}l|cccc@{}}",
        r"\toprule",
        r"\textbf{Configuration} & Mean $U\uparrow$ & Wins vs.\ Ext. & Mean $\Delta$Ext$\uparrow$ & Worst Regret$\downarrow$ \\",
        r"\midrule",
    ]
    for k, disp in [
        ("CoVoI", r"\textbf{CoVoI (Unified, $\kappa=8$)}"),
        ("w/o HEB", r"w/o HEB (Raw 2D)"),
        ("w/o Online Guard", r"w/o Online Prop.\ 5B Guard"),
        ("w/o Online Pi", r"w/o Online Self-Branch $\pi$"),
        ("w/o Online & HEB", r"w/o Online \& HEB"),
    ]:
        s = ab_sum[k]
        pf = r"\rowcolor{covoirow}" if k == "CoVoI" else ""
        klines.append(
            f"{pf}{disp} & {s['mean_util']:.3f} & {s['wins_vs_best_ext']} & {s['mean_delta_vs_best_ext']:+.3f} & {s['worst_regret_vs_best_ext']:.3f} \\\\"
        )
    klines.append(r"\midrule")
    for k in ("kappa=2", "kappa=4", "kappa=8", "kappa=16", "kappa=32"):
        s = kp_sum[k]
        kv = k.split("=")[1]
        lbl = f"$\\kappa={kv}$ (default)" if kv == "8" else f"$\\kappa={kv}$"
        klines.append(
            f"{lbl} & {s['mean_util']:.3f} & {s['wins_vs_best_ext']} & {s['mean_delta_vs_best_ext']:+.3f} & {s['worst_regret_vs_best_ext']:.3f} \\\\"
        )
    klines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_OUT / "supp_tab_ablation_kappa.tex").write_text("\n".join(klines) + "\n", encoding="utf-8")


def main() -> None:
    acl = json.loads((ACL_RES / "acl_0api_suite.json").read_text(encoding="utf-8"))
    abl = json.loads((ACL_RES / "covoi_ablation_and_kappa.json").read_text(encoding="utf-8"))
    hard = json.loads((IJCAI_RES / "paper_hardening_offline.json").read_text(encoding="utf-8"))

    make_fig3_pareto_breakdown_sweep(acl)
    make_fig4_reversal_ablation_scaling(hard, abl)
    make_figS_sensitivity_bursty(acl)

    write_tab3_decomposed(acl)
    write_tab5_qualitative(acl)
    write_supp_tables(acl, abl)
    print(f"[DONE] All Morandi figures and LaTeX tables written under {ACL_DIR}")


if __name__ == "__main__":
    main()
