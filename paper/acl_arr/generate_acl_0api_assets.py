# -*- coding: utf-8 -*-
"""Generate Morandi Vector Figures & SteeM-Styled LaTeX Tables for ACL ARR (Issue #34: E0-6).

Reads strictly from:
  - paper/acl_arr/all_experiments/01_acl_0api_diagnostics/acl_0api_suite.json
  - paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/{paper_hardening_offline,paper_v2_upgrades,paper_v3_polish}.json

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
    "covoi_full": "#2B4C7E",    # Deep Slate Indigo
    "covoi": "#4A749F",         # Morandi Steel Blue
    "covoi_light": "#DCE7F2",   # Soft ice tint
    "rose": "#C46D76",          # Dusty Rose (Risk / Error / KL-PBD+ / Reversal)
    "rose_light": "#F6E4E6",
    "sage": "#6FA391",          # Sage Green (Clarify Resolved / Cascade+DP)
    "sage_light": "#E3F0EB",
    "sand": "#C9A461",          # Warm Muted Sand (Waste Defer / SC-Naor)
    "sand_light": "#F7F0E1",
    "lavender": "#8A82A8",      # Soft Lavender (NetVoI+DP)
    "slate": "#7D8590",         # Neutral Slate
    "silver": "#C4C9D0",        # Light Silver (Direct-ACT / Neutral)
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


def make_fig3_pareto_breakdown_sweep(acl: Dict[str, Any], v2: Dict[str, Any]) -> None:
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
        ("CoVoI", e01_cn2["CoVoI"]["lazy_token_speedup_vs_sc"], e01_cn["CoVoI"]["mean_utility"], "*", MORANDI["covoi"], 140, (-34, -2)),
        ("CoVoI-Full", e01_cn2["CoVoI-Full"]["lazy_token_speedup_vs_sc"], e01_cn["CoVoI-Full"]["mean_utility"], "*", MORANDI["covoi_full"], 170, (-56, -3)),
    ]
    px = [e01_cn2["CoVoI-Full"]["lazy_token_speedup_vs_sc"], e01_cn2["Joint-Greedy+DP"]["lazy_token_speedup_vs_sc"]]
    py = [e01_cn["CoVoI-Full"]["mean_utility"], e01_cn["Joint-Greedy+DP"]["mean_utility"]]
    ax1.plot(px, py, "--", color=MORANDI["text"], lw=1.15, label="Pareto frontier", zorder=2)

    for lbl, sx, uy, mk, col, sz, (dx, dy) in pts:
        hero = "CoVoI" in lbl
        ax1.scatter([sx], [uy], marker=mk, s=sz, color=col,
                    edgecolors=("#1D3557" if hero else "white"), linewidths=(0.8 if hero else 0.55), zorder=(5 if hero else 4))
        ax1.annotate(
            lbl, xy=(sx, uy), xytext=(dx, dy), textcoords="offset points",
            fontsize=(7.8 if hero else 7.4), fontweight=("bold" if hero else "normal"),
            color=(MORANDI["covoi_full"] if hero else MORANDI["text"]),
        )
    ax1.annotate(
        "Optimal", xy=(3.44, 3.55), xytext=(2.82, 3.45),
        fontsize=7.6, fontweight="bold", color=MORANDI["covoi_full"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_full"], lw=1.0),
    )
    ax1.set_xlim(0.85, 3.55)
    ax1.set_ylim(0.80, 3.65)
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
        ("CoVoI-Full", "CoVoI-Full"),
    ]
    slice_defs = [
        ("s1_act_ok_pct", "S1 ACT OK", MORANDI["covoi"]),
        ("clarify_resolved_pct", "Clarify OK", MORANDI["sage"]),
        ("safe_mandatory_defer_pct", "Safe Mand. Defer", MORANDI["covoi_full"]),
        ("waste_defer_pct", "Waste Defer", MORANDI["sand"]),
        ("err_or_missed_mandatory_pct", "Error / Miss", MORANDI["rose"]),
    ]
    y_pos = np.arange(len(methods_b))
    lefts = np.zeros(len(methods_b))
    for skey, slbl, scol in slice_defs:
        vals = np.array([e01_cn[mkey]["slices_5way"][skey] for _, mkey in methods_b], dtype=float)
        ax2.barh(y_pos, vals, left=lefts, height=0.62, color=scol, edgecolor="white", lw=0.6, label=slbl, zorder=3)
        for i, v in enumerate(vals):
            if v >= 13.5:
                txt_col = "white" if scol in (MORANDI["covoi_full"], MORANDI["covoi"], MORANDI["rose"]) else MORANDI["text"]
                ax2.text(lefts[i] + v / 2.0, i, f"{v:.0f}%", ha="center", va="center", fontsize=7.1, fontweight="bold", color=txt_col, zorder=4)
        lefts += vals

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for lbl, _ in methods_b], fontsize=7.8)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.get_yticklabels()[-1].set_color(MORANDI["covoi_full"])
    ax2.get_yticklabels()[-2].set_fontweight("bold")
    ax2.get_yticklabels()[-2].set_color(MORANDI["covoi"])
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Share of ContractNLI Test Items (%)")
    _clean_ax(ax2, "x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=3, fontsize=7.2, columnspacing=0.9, handlelength=1.1)
    ax2.set_title("b   Outcome & Safety Breakdown (1/3)", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel c: Clarification Cost Backoff Sweep (c_ask = 0.5..4.5)
    cells = v2["wp1_exact_drain_public"]["cnli_8cell_exact"]["Protocol_I"]["cells"]
    series = [
        ("CoVoI", "CoVoI (2D)", MORANDI["covoi_full"], "o", 2.0, 4),
        ("Cascade+DP", "Cascade+DP", MORANDI["sage"], "s", 1.35, 3),
        ("JG+DP", "Joint-Greedy+DP", MORANDI["sand"], "^", 1.35, 2),
        ("KL-PBD+", "KL-PBD+", MORANDI["rose"], "x", 1.25, 2),
    ]
    for cap_reg, ls in [("Cap=2/2", "-"), ("Cap=1/3", "--")]:
        sub = sorted([c for c in cells if c["cap_regime"] == cap_reg], key=lambda z: z["c_ask"])
        cs = [c["c_ask"] for c in sub]
        for disp, k, col, mk, lw, zo in series:
            ys = [c[k] for c in sub]
            kw = dict(markeredgewidth=0.5, markeredgecolor="white") if mk != "x" else dict(markeredgewidth=1.1)
            ax3.plot(cs, ys, marker=mk, ls=ls, color=col, lw=lw, ms=4.2, zorder=zo,
                     label=(disp if cap_reg == "Cap=2/2" else None), **kw)
    ax3.annotate(
        "Auto backoff\n(4.38 vs 2.23)", xy=(4.5, 4.38), xytext=(1.95, 4.90),
        fontsize=7.4, fontweight="bold", color=MORANDI["covoi_full"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_full"], lw=0.9),
    )
    ax3.set_ylim(-0.25, 5.85)
    ax3.set_xticks([0.5, 1.5, 3.0, 4.5])
    ax3.set_xlabel("Clarification Cost $c_{\\mathrm{ask}}$ (solid 2/2, dashed 1/3)")
    ax3.set_ylabel("Mean Net Utility")
    _clean_ax(ax3, "y")
    ax3.legend(loc="lower left", ncol=2, fontsize=7.3, columnspacing=0.7, handlelength=1.2)
    ax3.set_title("c   Clarification Cost Backoff", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    _save_fig(fig, "fig3_pareto_breakdown_sweep")


# ---------------------------------------------------------------------------
# Figure 4: Stage-2 Counterfactual Reversal + OOB ROC + N_cal Scaling
# ---------------------------------------------------------------------------


def make_fig4_reversal_roc_adapt(hard: Dict[str, Any], v2: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 3.55), gridspec_kw={"wspace": 0.30})

    # Panel a: Controlled Stage-2 Reversal (Counterfactual S2 Switch)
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
             color=MORANDI["covoi_full"], lw=1.55, ms=4.0, mec="white", mew=0.45, label="v1-Clean (1/3)", zorder=3)

    eta_cnli = c13[1]["theo_eta_star"]
    eta_v1 = v1_13[3]["local_eta_star_mean"]
    ax1.axvline(eta_cnli, color=MORANDI["rose"], ls=":", lw=1.05, zorder=2)
    ax1.axvline(eta_v1, color=MORANDI["covoi_full"], ls=":", lw=1.05, zorder=2)
    ax1.text(eta_cnli + 0.02, -1.75, f"$\\eta^*_{{\\mathrm{{CNLI}}}}={eta_cnli:.2f}$", ha="right", fontsize=7.5, fontweight="bold", color=MORANDI["rose"])
    ax1.text(eta_v1 - 0.02, 0.65, f"$\\bar{{\\eta}}^*_{{\\mathrm{{v1}}}}={eta_v1:.2f}$", ha="left", fontsize=7.5, fontweight="bold", color=MORANDI["covoi_full"])
    ax1.invert_xaxis()
    ax1.set_ylim(-3.55, 1.15)
    ax1.set_xlabel("Stage-2 Precision $\\eta_{\\mathrm{ovr}}$")
    ax1.set_ylabel("Stage-2 Switch $\\Delta_{\\mathrm{net}}^{\\mathrm{S2}}$")
    _clean_ax(ax1, "y")
    ax1.legend(loc="lower left", fontsize=7.4, handlelength=1.3)
    ax1.set_title("a   Controlled Stage-2 Reversal", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel b: Zero-Leakage OOB Reversal ROC (28 Severe-Congestion Cells)
    s28 = v2["wp3_thm2_oob_and_guard"]["summary_28"]
    roc = s28["roc_curves"]
    for rk, lbl, col, ls, lw, zo in [
        ("thm2_oob_s2_to_s2", f"Thm.2 OOB -> S2 ({s28['thm2_oob_s2_to_s2']['auroc']:.3f})", MORANDI["covoi_full"], "-", 2.0, 4),
        ("thm2_oob_s2_to_jg", f"Thm.2 OOB -> JG ({s28['thm2_oob_s2_to_jg']['auroc']:.3f})", MORANDI["sage"], "-.", 1.65, 3),
        ("naive_oob_jg_to_jg", f"Naive OOB -> JG ({s28['naive_oob_jg_to_jg']['auroc']:.3f})", MORANDI["sand"], "--", 1.45, 2),
    ]:
        pts_r = roc[rk]
        ax2.plot([p["fpr"] for p in pts_r], [p["tpr"] for p in pts_r], ls=ls, color=col, lw=lw, label=lbl, zorder=zo)
    st = s28["static_to_jg"]
    ax2.scatter([st["FP"] / max(1, st["FP"] + st["TN"])], [st["TP"] / max(1, st["TP"] + st["FN"])],
                s=52, color=MORANDI["rose"], marker="D", edgecolors="white", lw=0.7, zorder=5,
                label=f"Static ({st['correct']}/28, 60.7%)")
    ax2.plot([0, 1], [0, 1], color=MORANDI["slate"], ls=":", lw=0.9, zorder=1)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    _clean_ax(ax2, "both")
    ax2.legend(loc="lower right", fontsize=7.3, handlelength=1.35)
    ax2.set_title("b   Zero-Leakage Reversal ROC", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    # Panel c: N_cal Scaling Curve (CoVoI-Adapt Upper Envelope Tracking)
    sc = v2["wp2_adaptive_granularity"]["ncal_scaling"]
    ns = [r["n_cal"] for r in sc["Cap=2/2"]]
    for ck, ls, cl in [("Cap=2/2", "-", "2/2"), ("Cap=1/3", "--", "1/3")]:
        rows = sc[ck]
        ax3.plot(ns, [r["mean_2d"] for r in rows], "s", ls=ls, color=MORANDI["sage"], lw=1.35, ms=4.0, label=f"2D ({cl})")
        ax3.plot(ns, [r["mean_1d"] for r in rows], "^", ls=ls, color=MORANDI["sand"], lw=1.35, ms=4.0, label=f"Merged ({cl})")
        ax3.plot(ns, [r["mean_adapt"] for r in rows], "o", ls=ls, color=MORANDI["covoi_full"], lw=2.0, ms=4.5, mec="white", mew=0.5, label=f"Adapt ({cl})", zorder=4)
    ax3.set_xticks(ns)
    ax3.set_xlabel("Calibration Set Size $N_{\\mathrm{cal}}$")
    ax3.set_ylabel("4-Suite Mean Utility")
    ax3.set_ylim(3.55, 5.05)
    _clean_ax(ax3, "y")
    ax3.legend(loc="center left", ncol=2, fontsize=7.1, columnspacing=0.65, handlelength=1.25)
    ax3.set_title("c   Adaptive Granularity Scaling", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    _save_fig(fig, "fig4_reversal_roc_adapt")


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
        ("CoVoI-Full", MORANDI["covoi_full"], "o", 2.0, "-"),
        ("CoVoI", MORANDI["covoi"], "D", 1.5, "--"),
        ("Cascade+DP", MORANDI["sage"], "^", 1.3, ":"),
        ("SC-Naor (5C)", MORANDI["sand"], "s", 1.35, "-."),
        ("KL-PBD+", MORANDI["rose"], "x", 1.35, "-"),
    ]:
        ys = [r["methods"][lbl]["mean_utility"] for r in sens]
        kw = dict(mec="white", mew=0.45) if mk != "x" else dict(mew=1.1)
        ax1.plot(ratios, ys, marker=mk, ls=ls, color=col, lw=lw, ms=4.3, label=lbl, **kw)
    ax1.axhline(0, color=MORANDI["muted"], ls=":", lw=0.75)
    ax1.annotate(
        "+1.62 vs. Best Ext.", xy=(3.0, -1.32), xytext=(1.78, 1.55),
        fontsize=7.5, fontweight="bold", color=MORANDI["covoi_full"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_full"], lw=0.9),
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
        ("CoVoI-Full", MORANDI["covoi_full"]),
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

    # Panel c: Cross-Backbone & Reversal Guard Gain
    brows = acl["e04_probe_and_backbones"]["backbone_rows"]
    # Pick 6 representative high-contrast rows showing full spectrum from clean 5-model to noisy/public reversal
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
    ax3.bar(x3, [r["CoVoI"] for r in sel_rows], width=w3, color=MORANDI["covoi"], edgecolor="white", lw=0.45, label="CoVoI", zorder=3)
    ax3.bar(x3 + w3, [r["CoVoI-Guard"] for r in sel_rows], width=w3, color=MORANDI["covoi_full"], edgecolor="white", lw=0.45, label="CoVoI-Guard", zorder=4)
    for i, r in enumerate(sel_rows):
        dg = r["delta_guard_minus_covoi"]
        if dg > 0.03:
            ax3.text(i + w3, r["CoVoI-Guard"] + 0.08, f"+{dg:.2f}", ha="center", va="bottom",
                     fontsize=7.2, fontweight="bold", color=MORANDI["covoi_full"])
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, _, lbl in show_specs], fontsize=7.2)
    ax3.set_ylim(0, 4.65)
    ax3.set_ylabel("Mean Net Utility (Cap = 1/3)")
    _clean_ax(ax3, "y")
    ax3.legend(loc="upper right", fontsize=7.2, handlelength=1.1)
    ax3.set_title("c   Cross-Backbone & Guard Lift", loc="left", fontsize=9.8, fontweight="bold", pad=8)

    _save_fig(fig, "figS_sensitivity_bursty")


# ---------------------------------------------------------------------------
# LaTeX Tables (SteeM + AgentCollab Style)
# ---------------------------------------------------------------------------


def _tex_esc(s: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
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
        if k == "\\":
            continue
        out = out.replace(k, v)
    return out


def write_tab3_decomposed(acl: Dict[str, Any]) -> None:
    mq = acl["e01_decomposed"]["mediq_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]
    cn = acl["e01_decomposed"]["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]
    order = ["Direct-ACT", "KL-PBD+", "NetVoI+DP", "SC-Naor (5C)", "Joint-Greedy+DP", "Cascade+DP", "CoVoI", "CoVoI-Full"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.4}{9.0}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{\textbf{Decomposed NLP accuracy, escalation safety, queue congestion, and generalist token cost under severe congestion ($\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$, Protocol I, unified exact periodic drain).} \textbf{CoVoI} and \textbf{CoVoI-Full} simultaneously suppress mandatory escalation misses (47.3\% $\to$ 19.6\%) and wasted easy deferrals (22.0\% $\to$ 8.7\%--9.3\%) on \texttt{ContractNLI} while cutting lazy generalist tokens by 2.18--2.74$\times$ vs.\ \texttt{SC-Naor (5C)}.}",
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
        row_pf = r"\rowcolor{covoirow}" if "CoVoI" in m else ""
        disp = f"\\textbf{{{m}}}" if "CoVoI" in m else m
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
        r"\caption{\textbf{Verified qualitative case studies extracted verbatim from frozen trajectories and SQLite diagnostic logs (SteeM-style highlighted spans).} \colorbox{sagehl}{Sage spans} indicate resolvable clarifications relieving backlog; \colorbox{rosehl}{rose spans} denote Stage-2 misdiagnosis false alarms or missed conditional red flags.}",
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
        r"\midrule",
        r"\rowcolor{steemhdr}\multicolumn{3}{@{}l}{\textit{Case 2: Stage-2 Misdiagnosis Starvation \& CoVoI-Guard Interception (Consecutive Pair)}} \\",
        f"\\texttt{{{_tex_esc(c2['qid'])}}}\\\\{{\\scriptsize $\\to$ \\texttt{{{_tex_esc(c2['next_item_qid'])}}}}} & "
        f"\\textbf{{Excerpt}}: ``{_tex_esc(c2['context_snippet'])}''\\\\"
        f"\\textbf{{Probe ASK}}: ``{_tex_esc(c2['clarify_q'])}''\\\\"
        f"\\textbf{{Reply}}: ``\\colorbox{{rosehl}}{{{_tex_esc(c2['revealed_fact'])}}}'' & "
        f"\\textbf{{Raw CoVoI}}: \\colorbox{{rosehl}}{{False Stage-2 DEFER}} ($U={c2['covoi_raw_util']:.2f}$) crowds queue, starving next mandatory \\texttt{{{_tex_esc(c2['next_item_qid'])}}}.\\\\"
        f"\\textbf{{CoVoI-Guard}}: \\colorbox{{covoirow}}{{Stage-2 ACT}} ($+{c2['direct_gain']:.2f}$ local) \\& relieves queue ($\\Delta q={c2['next_item_q_delta']:+.0f}$), saving \\textbf{{$+{c2['next_item_util_delta']:.2f}$}} downstream (\\textbf{{net $+{c2['direct_gain']+c2['next_item_util_delta']:.2f}$}}). \\\\",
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
    ]
    (TABS_OUT / "tab5_qualitative_cases.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_supp_tables(acl: Dict[str, Any]) -> None:
    # 1. Sensitivity Table
    sens_rows = [r for r in acl["e02_sensitivity"]["rows"] if r["cap_regime"] == "Cap=1/3"]
    slines = [
        r"\begin{table*}[t]\centering\fontsize{7.5}{9.2}\selectfont\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Payoff asymmetry ($|R_-|/R_+$) and queue penalty ($\gamma$) sensitivity under severe congestion ($\mathrm{Cap}=1/3$, Protocol I).}",
        r"\label{tab:supp_sensitivity}",
        r"\begin{tabular}{@{}ll|cccccc|c@{}}",
        r"\toprule",
        r"\textbf{Domain} & \textbf{Sweep} & KL-PBD+ & NetVoI+DP & SC-Naor & Cascade+DP & CoVoI & \textbf{CoVoI-Full} & $\Delta$ vs.\ Best Ext. \\",
        r"\midrule",
    ]
    for r in sens_rows:
        dname = "MediQ-Disjoint" if "mediq" in r["domain"] else "ContractNLI"
        sname = f"$|R_-|/R_+={r['param_label']}$" if r["sweep_type"] == "risk_ratio" else f"$\\gamma={r['param_label']}$"
        m = r["methods"]
        slines.append(
            f"{dname} & {sname} & {m['KL-PBD+']['mean_utility']:.3f} & {m['NetVoI+DP']['mean_utility']:.3f} & "
            f"{m['SC-Naor (5C)']['mean_utility']:.3f} & {m['Cascade+DP']['mean_utility']:.3f} & "
            f"{m['CoVoI']['mean_utility']:.3f} & \\textbf{{{m['CoVoI-Full']['mean_utility']:.3f}}} & {r['full_vs_best_ext']:+.3f} \\\\"
        )
    slines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TABS_OUT / "supp_tab_sensitivity.tex").write_text("\n".join(slines) + "\n", encoding="utf-8")

    # 2. Bursty Arrival Table
    blines = [
        r"\begin{table*}[t]\centering\fontsize{7.5}{9.2}\selectfont\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Non-stationary and bursty arrival stress replay ($\mu=1/3$ average service rate, Protocol I).}",
        r"\label{tab:supp_bursty}",
        r"\begin{tabular}{@{}ll|ccccc|c@{}}",
        r"\toprule",
        r"\textbf{Domain} & \textbf{Traffic Regime} & KL-PBD+ ($U / \bar{Q}$) & NetVoI+DP & SC-Naor & Cascade+DP & CoVoI ($U / \bar{Q}$) & \textbf{CoVoI-Full ($U / \bar{Q}$)} \\",
        r"\midrule",
    ]
    for dkey, dname in [("mediq_setup_a", "MediQ-Disjoint"), ("contractnli_setup_a", "ContractNLI")]:
        b = acl["e03_bursty"][dkey]
        for rk, rlbl in [("uniform", "Uniform (1/3)"), ("peak_wave", "Peak Wave"), ("clustered_surge", "Clustered Surge"), ("stochastic_burst", "Stochastic Burst")]:
            c = b[rk]
            blines.append(
                f"{dname} & {rlbl} & {c['KL-PBD+']['mean_utility']:.3f} ({c['KL-PBD+']['mean_queue_len']:.2f}) & "
                f"{c['NetVoI+DP']['mean_utility']:.3f} & {c['SC-Naor (5C)']['mean_utility']:.3f} & "
                f"{c['Cascade+DP']['mean_utility']:.3f} & {c['CoVoI']['mean_utility']:.3f} ({c['CoVoI']['mean_queue_len']:.2f}) & "
                f"\\textbf{{{c['CoVoI-Full']['mean_utility']:.3f}}} ({c['CoVoI-Full']['mean_queue_len']:.2f}) \\\\"
            )
    blines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TABS_OUT / "supp_tab_bursty.tex").write_text("\n".join(blines) + "\n", encoding="utf-8")

    # 3. Probe Calibration + Cross-Backbone Table
    plines = [
        r"\begin{table*}[t]\centering\fontsize{7.4}{9.0}\selectfont\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Cross-backbone \texttt{2-Call} probe calibration and Stage-2 Reversal Guard lift ($\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$).}",
        r"\label{tab:supp_probe_5models}",
        r"\begin{tabular}{@{}ll|ccccccc@{}}",
        r"\toprule",
        r"\textbf{Suite} & \textbf{Backbone} & $\eta_{\mathrm{ovr}}$ & KL-PBD+ & JG+DP & CoVoI & S2-OFF & \textbf{CoVoI-Guard} & Trig (OOB) \\",
        r"\midrule",
    ]
    for r in acl["e04_probe_and_backbones"]["backbone_rows"]:
        eta_s = f"{r['eta_ovr']:.3f}" if r["eta_ovr"] is not None else "--"
        oob_s = f"{r['oob_s2_mean']:+.3f}" if r["oob_s2_mean"] is not None else "--"
        plines.append(
            f"{_tex_esc(r['suite'])} & {_tex_esc(r['model'])} & {eta_s} & {r['KL-PBD+']:.3f} & "
            f"{r['Joint-Greedy+DP']:.3f} & {r['CoVoI']:.3f} & {r['CoVoI-S2OFF']:.3f} & "
            f"\\textbf{{{r['CoVoI-Guard']:.3f}}} & {str(r['guard_triggered'])} ({oob_s}) \\\\"
        )
    plines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TABS_OUT / "supp_tab_probe_5models.tex").write_text("\n".join(plines) + "\n", encoding="utf-8")


def main() -> None:
    acl = json.loads((ACL_RES / "acl_0api_suite.json").read_text(encoding="utf-8"))
    v2 = json.loads((IJCAI_RES / "paper_v2_upgrades.json").read_text(encoding="utf-8"))
    hard = json.loads((IJCAI_RES / "paper_hardening_offline.json").read_text(encoding="utf-8"))

    make_fig3_pareto_breakdown_sweep(acl, v2)
    make_fig4_reversal_roc_adapt(hard, v2)
    make_figS_sensitivity_bursty(acl)

    write_tab3_decomposed(acl)
    write_tab5_qualitative(acl)
    write_supp_tables(acl)
    print(f"[DONE] All Morandi figures and LaTeX tables written under {ACL_DIR}")


if __name__ == "__main__":
    main()
