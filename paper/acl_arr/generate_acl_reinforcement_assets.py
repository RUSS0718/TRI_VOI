# -*- coding: utf-8 -*-
"""Generate Publication-Grade Vector Figures (PDF/SVG/PNG) & LaTeX Tables
for ACL ARR Reinforcement Experiments (Exp 1-4).

Reads strictly from:
  - paper/acl_arr/all_experiments/07_acl_reinforcement/exp1_factorial.json
  - paper/acl_arr/all_experiments/07_acl_reinforcement/exp2_frontiers.json
  - paper/acl_arr/all_experiments/07_acl_reinforcement/exp3_2d_intervention.json
  - paper/acl_arr/all_experiments/07_acl_reinforcement/exp4_blind_holdout.json

Outputs strictly to:
  - paper/acl_arr/figs/fig3_decision_frontiers.{pdf,png,svg}
  - paper/acl_arr/figs/figS_frontiers_per_domain.{pdf,png,svg}
  - paper/acl_arr/figs/fig_exp3_2d_phase_transition.{pdf,png,svg}
  - paper/acl_arr/figs/fig_exp4_blind_ci.{pdf,png,svg}
  - paper/acl_arr/tables/tab_exp{1_factorial,2_frontiers,3_2d_intervention,4_blind_holdout}.tex
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACL_DIR = Path(__file__).resolve().parent
REINF_DIR = ACL_DIR / "all_experiments" / "07_acl_reinforcement"
FIGS_OUT = ACL_DIR / "figs"
TABS_OUT = ACL_DIR / "tables"
FIGS_OUT.mkdir(parents=True, exist_ok=True)
TABS_OUT.mkdir(parents=True, exist_ok=True)

MORANDI: Dict[str, str] = {
    "CoVoI": "#2B4C7E",              # Deep Slate Indigo (Unified CoVoI)
    "Cascade+OwnDP": "#5B9A82",      # Sage Green
    "Joint-Greedy+OwnDP": "#4B4E6D", # Muted Charcoal Indigo
    "NetVoI+DP": "#8A82A8",          # Soft Lavender
    "SC-Naor (5C)": "#C9A461",       # Warm Sand
    "KL-PBD+": "#C46D76",            # Dusty Rose
    "Stage-2 ON": "#C9A461",
    "Stage-2 OFF": "#8A82A8",
    "CoVoI w/o Guard": "#C46D76",
    "text": "#262B33",
    "muted": "#5C6573",
    "grid": "#E7EAF0",
    "band": "#E8EEF5",
}

STYLE_MAP = {
    "CoVoI": dict(color=MORANDI["CoVoI"], marker="o", lw=2.3, ms=5.5, ls="-", zorder=6),
    "Cascade+OwnDP": dict(color=MORANDI["Cascade+OwnDP"], marker="^", lw=1.6, ms=4.8, ls="--", zorder=5),
    "Joint-Greedy+OwnDP": dict(color=MORANDI["Joint-Greedy+OwnDP"], marker="v", lw=1.6, ms=4.8, ls="-.", zorder=4),
    "NetVoI+DP": dict(color=MORANDI["NetVoI+DP"], marker="D", lw=1.4, ms=4.2, ls=":", zorder=3),
    "SC-Naor (5C)": dict(color=MORANDI["SC-Naor (5C)"], marker="s", lw=1.4, ms=4.2, ls=(0, (3, 1.5)), zorder=3),
    "KL-PBD+": dict(color=MORANDI["KL-PBD+"], marker="X", lw=1.3, ms=4.5, ls=(0, (1, 1.2)), zorder=2),
}

_PDF_META = {"Creator": "covoi_acl_arr_reinf", "Producer": "matplotlib", "CreationDate": None}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#AEB7C4",
        "axes.linewidth": 0.70,
        "axes.labelsize": 8.6,
        "axes.titlesize": 9.6,
        "axes.labelcolor": MORANDI["text"],
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.color": MORANDI["text"],
        "ytick.color": MORANDI["text"],
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "grid.color": MORANDI["grid"],
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _clean_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=MORANDI["grid"], lw=0.55)
    else:
        ax.grid(False)


def _check_overlaps(fig: plt.Figure, stem: str) -> None:
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    cnt = 0
    for idx, ax in enumerate(fig.axes):
        boxes = []
        for t in ax.texts:
            txt = t.get_text().strip()
            if not txt:
                continue
            bb = t.get_window_extent(renderer=ren)
            if bb.width > 0 and bb.height > 0:
                boxes.append((txt.replace("\n", " "), bb))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    cnt += 1
                    print(f"  [OVERLAP WARN] {stem} ax{idx}: '{boxes[i][0]}' <-> '{boxes[j][0]}'")
    print(f"  [Overlap Check] {stem}: {cnt} internal overlaps")


def _save(fig: plt.Figure, stem: str) -> None:
    _check_overlaps(fig, stem)
    fig.savefig(FIGS_OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05, metadata=_PDF_META)
    fig.savefig(FIGS_OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIGS_OUT / f"{stem}.svg", format="svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Saved] figs/{stem}.{{pdf,png,svg}}")


# ---------------------------------------------------------------------------
# Figure 3: Decision-Performance Frontiers (a) Capacity-Utility (b) Budget-Quality (c) Safety-Efficiency
# ---------------------------------------------------------------------------


def make_fig3_decision_frontiers(exp2: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.65), gridspec_kw={"wspace": 0.28})

    methods = ["CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"]

    # Panel (a): Capacity-Utility
    e2a = exp2["e2a_capacity_utility"]
    caps = e2a["capacities"]
    xs = np.arange(len(caps))
    for m in methods:
        ys = [e2a["macro4"][c][m]["mean_utility"] for c in caps]
        ax1.plot(xs, ys, label=m, **STYLE_MAP[m])
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{c}\n($\\mu$={1.0 if c in ('1/1','2/2') else (0.5 if c=='1/2' else round(1/int(c.split('/')[1]),2))})" for c in caps], fontsize=7.0)
    ax1.set_xlabel("Specialist Service Schedule (Capacity / Interval)")
    ax1.set_ylabel("Macro-4 Mean System Utility")
    ax1.set_title("(a) Capacity–Utility Degradation", fontweight="bold", pad=8)
    _clean_ax(ax1)
    y_lo1, y_hi1 = ax1.get_ylim()
    ax1.set_ylim(y_lo1, max(y_hi1, 5.45))
    # Minimal non-overlapping callouts
    y_cov_22 = e2a["macro4"]["2/2"]["CoVoI"]["mean_utility"]
    y_cas_22 = e2a["macro4"]["2/2"]["Cascade+OwnDP"]["mean_utility"]
    ax1.annotate(
        f"+{y_cov_22 - y_cas_22:.2f} at 2/2\n(batch lag)",
        xy=(1, y_cov_22), xytext=(1.55, y_cov_22 + 0.42),
        fontsize=6.9, color=MORANDI["CoVoI"], fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=MORANDI["CoVoI"], lw=0.7),
    )

    # Panel (b): Budget-Quality (pure_hard_budget)
    e2b = exp2["e2b_matched_budget"]["modes"]["pure_hard_budget"]
    buds = [str(b) for b in exp2["e2b_matched_budget"]["budgets_per_100"]]
    xb = np.array([int(b) for b in buds])
    for m in methods:
        ys = [e2b["macro4"][b][m]["mand_recall_pct"] for b in buds]
        ax2.plot(xb, ys, label=m, **STYLE_MAP[m])
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"{b}%" for b in buds])
    ax2.set_xlabel("Hard Deferral Budget Cap (% of Tasks, Cal-Adapted)")
    ax2.set_ylabel("Mandatory Escalation Recall (%)")
    ax2.set_title("(b) Budget–Quality Allocation", fontweight="bold", pad=8)
    _clean_ax(ax2)

    # Panel (c): Safety-Efficiency Pareto Frontier (Cap=1/3, Strict Common Overlap)
    e2c = exp2["e2c_safety_efficiency_frontier"]
    fronts = e2c["macro4_pareto_frontiers"]
    q_lo, q_hi = e2c["common_overlap_ausef"]["global_5method_interval"]
    if q_hi > q_lo:
        ax3.axvspan(q_lo, q_hi, color=MORANDI["band"], alpha=0.85, zorder=0, label="_nolegend_")
        ax3.text(0.5 * (q_lo + q_hi), 18.0, f"Common Overlap\nQ in [{q_lo:.2f}, {q_hi:.2f}]", ha="center", va="bottom", fontsize=6.7, color=MORANDI["CoVoI"])
    for m in methods:
        fr = fronts.get(m) or []
        if not fr:
            continue
        qf = [p["mean_q"] for p in fr]
        rf = [p["mand_recall_pct"] for p in fr]
        ax3.plot(qf, rf, label=m, **STYLE_MAP[m])
    ax3.set_xlabel("Realized Mean Queue Length (tasks)")
    ax3.set_ylabel("Mandatory Escalation Recall (%)")
    ax3.set_title("(c) Safety–Efficiency Frontier (Cap=1/3)", fontweight="bold", pad=8)
    ax3.set_ylim(12, 102)
    _clean_ax(ax3)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, handlelength=2.2, columnspacing=1.2)
    _save(fig, "fig3_decision_frontiers")


def make_figS_frontiers_per_domain(exp2: Dict[str, Any]) -> None:
    _setup_style()
    doms = ["MediQ", "ContractNLI", "ShARC_B", "TauBench_B"]
    methods = ["CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"]
    fig, axes = plt.subplots(4, 3, figsize=(11.6, 10.6), gridspec_kw={"hspace": 0.42, "wspace": 0.25})
    e2a = exp2["e2a_capacity_utility"]
    e2b = exp2["e2b_matched_budget"]["modes"]["pure_hard_budget"]
    e2c = exp2["e2c_safety_efficiency_frontier"]
    caps = e2a["capacities"]
    buds = [str(b) for b in exp2["e2b_matched_budget"]["budgets_per_100"]]

    for r_i, d in enumerate(doms):
        ax_a, ax_b, ax_c = axes[r_i]
        for m in methods:
            ax_a.plot(range(len(caps)), [e2a["per_domain"][d][c][m]["mean_utility"] for c in caps], label=m, **STYLE_MAP[m])
            ax_b.plot([int(b) for b in buds], [e2b["per_domain"][d][b][m]["mand_recall_pct"] for b in buds], **STYLE_MAP[m])
            pts = e2c["per_domain_points"][d][m]
            pts_s = sorted(pts, key=lambda p: (p["mean_q"], -p["mand_recall_pct"]))
            fr = []
            br = -1e9
            for p in pts_s:
                if p["mand_recall_pct"] > br + 1e-6:
                    fr.append(p)
                    br = p["mand_recall_pct"]
            if fr:
                ax_c.plot([p["mean_q"] for p in fr], [p["mand_recall_pct"] for p in fr], **STYLE_MAP[m])
        ax_a.set_xticks(range(len(caps)))
        ax_a.set_xticklabels(caps, fontsize=7.0)
        ax_a.set_ylabel(f"{d}\nUtility", fontsize=7.8)
        ax_b.set_xticks([int(b) for b in buds])
        ax_b.set_ylabel("Mand Recall (%)", fontsize=7.5)
        ax_c.set_ylabel("Mand Recall (%)", fontsize=7.5)
        for ax in (ax_a, ax_b, ax_c):
            _clean_ax(ax)
        if r_i == 0:
            ax_a.set_title("(a) Capacity–Utility", fontweight="bold")
            ax_b.set_title("(b) Budget–Quality", fontweight="bold")
            ax_c.set_title("(c) Safety–Efficiency", fontweight="bold")
        if r_i == 3:
            ax_a.set_xlabel("Capacity")
            ax_b.set_xlabel("Hard Budget (/100)")
            ax_c.set_xlabel("Mean Queue Length")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=6)
    _save(fig, "figS_frontiers_per_domain")


# ---------------------------------------------------------------------------
# Exp 3 Figure: 2D Phase Transition Heatmap & 5-Method Reversal Curve
# ---------------------------------------------------------------------------


def make_fig_exp3_2d(exp3: Dict[str, Any]) -> None:
    _setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), gridspec_kw={"width_ratios": [1.0, 1.0, 1.18], "wspace": 0.30})
    caps = ["2/2", "1/2", "1/3", "1/4", "1/5"]
    ptgts = [f"prec_{int(round(e*100))}" for e in exp3["meta"]["prec_targets"]]
    vscales = {"ContractNLI": 2.5, "MediQ": 0.22}

    legend_handles: List[Any] = []
    for ax_i, dname in enumerate(("ContractNLI", "MediQ")):
        ax = axes[ax_i]
        cm = exp3["domains"][dname]["cal_modes"]["clean_cal"]
        g = cm["grid"]
        b = cm["boundaries"]
        mat = np.zeros((len(caps), len(ptgts)), dtype=float)
        x_reals = []
        for c_i, c in enumerate(caps):
            for p_i, p in enumerate(ptgts):
                mat[c_i, p_i] = g[p][c]["delta_U_s2_on_minus_off"]
                if c_i == 0:
                    x_reals.append(g[p][c]["realized_diag_prec_pct"])
        vmax = vscales[dname]
        ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto", origin="upper")
        # Compute Prop. 5B Local & Empirical positions first so cell numbers dodge markers cleanly
        xr_sorted = sorted(x_reals)
        loc_x, loc_y = [], []
        for c_i, c in enumerate(caps):
            lp = b[c]["prop5b_local_theoretical"]["eta_local_star_pct"]
            lp_clip = float(np.clip(lp, xr_sorted[0] - 0.32 * (xr_sorted[1] - xr_sorted[0]), xr_sorted[-1]))
            px = float(np.interp(lp_clip, xr_sorted, range(len(x_reals)))) if lp_clip >= xr_sorted[0] else -0.32 + 0.32 * (lp / xr_sorted[0])
            loc_x.append(px)
            loc_y.append(c_i)

        emp_x, emp_y = [], []
        for c_i, c in enumerate(caps):
            ep = b[c]["empirical_global_eta_star_pct"]
            if ep is not None:
                px = float(np.interp(ep, xr_sorted, range(len(x_reals))))
                emp_x.append(px)
                emp_y.append(c_i)

        for c_i in range(len(caps)):
            for p_i in range(len(ptgts)):
                val = mat[c_i, p_i]
                col = "white" if abs(val) > 0.55 * vmax else MORANDI["text"]
                # Dodge marker vertically if a threshold marker sits within 0.32 x-units of cell center
                near_loc = abs(loc_x[c_i] - p_i) < 0.33
                near_emp = any((ey == c_i and abs(ex - p_i) < 0.33) for ex, ey in zip(emp_x, emp_y))
                dy = -0.25 if (near_loc or near_emp) else 0.0
                ax.text(p_i, c_i + dy, f"{val:+.2f}", ha="center", va="center", fontsize=6.8, color=col, fontweight="bold")

        h_loc, = ax.plot(loc_x, loc_y, color="#0F766E", marker="o", mfc="white", mec="#0F766E", mew=1.4, lw=1.6, ms=4.8, ls=":", label="Prop. 5B Local $\\eta^*_{local}(q)$")
        if emp_x:
            h_emp, = ax.plot(emp_x, emp_y, color="#111827", marker="D", lw=0.0, ms=5.8, label="Empirical Crossing $\\eta^*_{emp}$")
            if ax_i == 0:
                legend_handles = [h_loc, h_emp]

        ax.set_xlim(-0.5, len(ptgts) - 0.5)
        ax.set_xticks(range(len(ptgts)))
        ax.set_xticklabels([f"{x:.0f}%" for x in x_reals], fontsize=7.1)
        ax.set_yticks(range(len(caps)))
        ax.set_yticklabels(caps, fontsize=7.4)
        ax.set_xlabel("Realized Stage-2 Precision (%)")
        if ax_i == 0:
            ax.set_ylabel("Expert Capacity")
        ax.set_title(f"({'a' if ax_i==0 else 'b'}) {dname}: $\\Delta U$ ($\\pm${vmax:.2g})", fontweight="bold", pad=10)

    if legend_handles:
        fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.07, 1.05), ncol=2, frameon=False, fontsize=7.6)

    # Panel (c): ContractNLI Cap=1/3 5-Method Reversal Curve
    ax3 = axes[2]
    g_cn = exp3["domains"]["ContractNLI"]["cal_modes"]["clean_cal"]["grid"]
    xs_cn = [g_cn[p]["1/3"]["realized_diag_prec_pct"] for p in ptgts]
    m_list = [
        ("CoVoI", dict(color=MORANDI["CoVoI"], marker="o", lw=2.4, ms=5.6, ls="-", zorder=6)),
        ("Stage-2 OFF", dict(color=MORANDI["Stage-2 OFF"], marker="s", lw=1.7, ms=4.6, ls="--", zorder=4)),
        ("Stage-2 ON", dict(color=MORANDI["Stage-2 ON"], marker="^", lw=1.7, ms=5.0, ls="-.", zorder=4)),
        ("Cascade+OwnDP", dict(color=MORANDI["Cascade+OwnDP"], marker="v", lw=1.5, ms=4.6, ls=(0, (3, 1.5)), alpha=0.85, zorder=3)),
        ("CoVoI w/o Guard", dict(color=MORANDI["CoVoI w/o Guard"], marker="X", lw=1.4, ms=4.8, ls=":", alpha=0.90, zorder=3)),
    ]
    for m, st in m_list:
        ys = [g_cn[p]["1/3"]["methods"][m]["mean_utility"] for p in ptgts]
        ax3.plot(xs_cn, ys, label=m, **st)
    ax3.set_xlabel("Realized Stage-2 Precision (%)")
    ax3.set_ylabel("Mean System Utility")
    ax3.set_title("(c) ContractNLI Cap=1/3 Reversal & Guard", fontweight="bold", pad=10)
    _clean_ax(ax3)
    ax3.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.90, edgecolor="#E5E7EB")
    _save(fig, "fig_exp3_2d_phase_transition")


# ---------------------------------------------------------------------------
# Exp 4 Figure: Forest Plot of Blind Holdout 95% Cluster Bootstrap CIs
# ---------------------------------------------------------------------------


def make_fig_exp4_blind_ci(exp4: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.45), sharey=True, gridspec_kw={"wspace": 0.14})
    doms = ["MediQ_Blind", "ContractNLI_Blind", "ShARC_Blind", "TauBench_Blind"]
    labels = []
    for d in doms:
        short = d.replace("_Blind", "")
        labels.extend([f"{short} (2/2)", f"{short} (1/3)"])
    labels.append("Pooled (Holm-Adj)")

    for ax, skey, stitle in (
        (ax1, "Setup_B_DSv41_Oracle", "(a) Setup B: DS-V4.1-Flash -> Oracle"),
        (ax2, "Setup_A_Qwen8B_DSv41", "(b) Setup A: Qwen3-8B -> DS-V4.1-Flash"),
    ):
        so = exp4["setups"][skey]
        y_pos = np.arange(len(labels))[::-1]
        for idx, (comp, col, off) in enumerate((
            ("Cascade+OwnDP", MORANDI["Cascade+OwnDP"], 0.14),
            ("Joint-Greedy+OwnDP", MORANDI["Joint-Greedy+OwnDP"], -0.14),
        )):
            pts, lo_e, hi_e = [], [], []
            for d in doms:
                for clbl in ("2/2", "1/3"):
                    bt = so["cells"][f"{d}__{clbl}"]["boot_vs_baselines"][comp]
                    pts.append(bt["mean_diff"])
                    lo_e.append(bt["mean_diff"] - bt["ci95_low"])
                    hi_e.append(bt["ci95_high"] - bt["mean_diff"])
            p_bt = so["summary"]["Main_22_13"]["pooled_cluster_boot_vs_baselines"][comp]
            pts.append(p_bt["mean_diff"])
            lo_e.append(p_bt["mean_diff"] - p_bt["ci95_low"])
            hi_e.append(p_bt["ci95_high"] - p_bt["mean_diff"])
            ax.errorbar(
                pts, y_pos + off, xerr=[lo_e, hi_e],
                fmt="o" if idx == 0 else "s", color=col, ms=4.5, lw=1.4, capsize=2.8,
                label=f"vs {comp}",
            )
        ax.axvline(0.0, color="#6B7280", ls="--", lw=0.9)
        ax.axhline(0.5, color="#CBD5E1", ls=":", lw=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=7.6)
        ax.set_xlabel("$\\Delta U$ (CoVoI $-$ Baseline, 95% Cluster Bootstrap CI)")
        ax.set_title(stitle, fontweight="bold", pad=10)
        _clean_ax(ax, grid_axis="x")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=8.0)
    _save(fig, "fig_exp4_blind_ci")


# ---------------------------------------------------------------------------
# LaTeX Tables Generation
# ---------------------------------------------------------------------------


def _write_tables(exp1: Dict[str, Any], exp2: Dict[str, Any], exp3: Dict[str, Any], exp4: Dict[str, Any]) -> None:
    # 1. tab_exp1_factorial.tex
    t1 = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Core mechanism $3\times 2$ factorial ablation across four public domains (Macro-4 mean, 20 paired seeds). Top: Pure Core (shared HEB $\kappa=8$, all online modules OFF). Bottom: Controlled Full (structurally applicable online modules enabled for every strategy: Online Guard on Cascade \& Coupled VoI; Online $\pi$ on JG \& Coupled VoI). All DP rows use each strategy's self-consistent OwnDP.}",
        r"\label{tab:exp1_factorial}",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r"Layer & Regime ($c_{\text{ask}}$) & Casc+Naor & Casc+OwnDP & JG+Naor & JG+OwnDP & VoI+Naor & \textbf{VoI+DP} & $\Delta_{\text{strat}}$ (vs Casc) & $\Delta_{\text{strat}}$ (vs JG) & DiD$_{\text{int}}$ \\",
        r"\midrule",
    ]
    for lkey, llbl in (("pure_core", "Pure Core"), ("controlled_full", "Ctrl Full")):
        for rlbl in ("Cap=2/2, c_ask=1.5", "Cap=1/3, c_ask=1.5", "Cap=1/5, c_ask=1.5", "Cap=2/2, c_ask=3.0", "Cap=1/3, c_ask=3.0"):
            r = exp1["layers"][lkey]["regimes"][rlbl]
            m4, dc = r["macro4"], r["decomposition_macro4"]
            short_r = rlbl.replace("Cap=", "").replace(", c_ask=", " (") + ")"
            cols = ["A1_Casc_Naor", "A2_Casc_OwnDP", "B1_JG_Naor", "B2_JG_OwnDP", "C1_VoI_Naor", "C2_VoI_OwnDP"]
            vals = [m4[c]["mean_utility"] for c in cols]
            bv = max(vals)
            cstrs = [f"\\textbf{{{v:.3f}}}" if abs(v - bv) < 1e-6 else f"{v:.3f}" for v in vals]
            t1.append(
                f"{llbl} & {short_r} & " + " & ".join(cstrs) + f" & {dc['strat_VoI_minus_Casc_given_OwnDP']['mean']:+.3f} & {dc['strat_VoI_minus_JG_given_OwnDP']['mean']:+.3f} & {dc['interaction_DiD_VoI_vs_Casc']['mean']:+.3f} \\\\"
            )
        if lkey == "pure_core":
            t1.append(r"\midrule")
    t1 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TABS_OUT / "tab_exp1_factorial.tex").write_text("\n".join(t1), encoding="utf-8")

    # 2. tab_exp2_frontiers.tex
    e2a = exp2["e2a_capacity_utility"]
    e2c = exp2["e2c_safety_efficiency_frontier"]["common_overlap_ausef"]
    t2 = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Resource-constrained frontier summary (Macro-4 across MediQ, ContractNLI, ShARC, and $\tau$-bench). Top: Capacity--Utility sweep (20 seeds). Bottom: Common-overlap Safety--Efficiency AU-SEF (no extrapolation) at Cap=1/3.}",
        r"\label{tab:exp2_frontiers}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Capacity / Metric & \textbf{CoVoI} & Cascade+OwnDP & JG+OwnDP & NetVoI+DP & SC-Naor (5C) & KL-PBD+ \\",
        r"\midrule",
    ]
    for cap_lbl in e2a["capacities"]:
        m = e2a["macro4"][cap_lbl]
        vals = [m[k]["mean_utility"] for k in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+")]
        best_v = max(vals)
        cells = [f"\\textbf{{{v:.3f}}}" if abs(v - best_v) < 1e-6 else f"{v:.3f}" for v in vals]
        t2.append(f"Cap={cap_lbl} Utility & " + " & ".join(cells) + r" \\")
    t2.append(r"\midrule")
    q_lo, q_hi = e2c["global_5method_interval"]
    gau = e2c["global_5method_ausef"]
    au_vals = [gau.get(k) for k in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+")]
    best_au = max(v for v in au_vals if v is not None)
    au_cells = [
        (f"\\textbf{{{v:.1f}}}" if abs(v - best_au) < 1e-6 else f"{v:.1f}") if v is not None else "--"
        for v in au_vals
    ]
    t2.append(f"Overlap AU-SEF ($Q\\in[{q_lo:.2f},{q_hi:.2f}]$) & " + " & ".join(au_cells) + r" \\")
    t2 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TABS_OUT / "tab_exp2_frontiers.tex").write_text("\n".join(t2), encoding="utf-8")

    # 3. tab_exp3_2d_intervention.tex
    t3 = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Stage-2 precision $\times$ capacity causal intervention (Clean-Cal $\rightarrow$ Noisy-Test, 10 seeds). Reports actual realized precision/recall, Stage-2 net gain $\Delta U$(S2-ON $-$ S2-OFF), and CoVoI Online Guard utility at Cap=1/3 and Cap=1/5.}",
        r"\label{tab:exp3_2d_intervention}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Domain & Realized Prec / Rec (\%) & $\Delta U_{\text{S2}}$ (2/2) & $\Delta U_{\text{S2}}$ (1/3) & $\Delta U_{\text{S2}}$ (1/5) & CoVoI (1/3) & S2-ON (1/3) & S2-OFF (1/3) \\",
        r"\midrule",
    ]
    for dn in ("ContractNLI", "MediQ"):
        g = exp3["domains"][dn]["cal_modes"]["clean_cal"]["grid"]
        for pt in exp3["meta"]["prec_targets"]:
            pk = f"prec_{int(round(pt*100))}"
            c22, c13, c15 = g[pk]["2/2"], g[pk]["1/3"], g[pk]["1/5"]
            u_vals = [c13["methods"][k]["mean_utility"] for k in ("CoVoI", "Stage-2 ON", "Stage-2 OFF")]
            bv = max(u_vals)
            ustr = [f"\\textbf{{{v:.3f}}}" if abs(v - bv) < 1e-6 else f"{v:.3f}" for v in u_vals]
            t3.append(
                f"{dn} & {c13['realized_diag_prec_pct']:.1f} / {c13['realized_diag_recall_pct']:.1f} & "
                f"{c22['delta_U_s2_on_minus_off']:+.3f} & {c13['delta_U_s2_on_minus_off']:+.3f} & {c15['delta_U_s2_on_minus_off']:+.3f} & "
                + " & ".join(ustr) + r" \\"
            )
        if dn == "ContractNLI":
            t3.append(r"\midrule")
    t3 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TABS_OUT / "tab_exp3_2d_intervention.tex").write_text("\n".join(t3), encoding="utf-8")

    # 4. tab_exp4_blind_holdout.tex
    t4 = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Frozen-method independent entity-disjoint blind holdout validation (Setup B: DS-V4.1-Flash $\rightarrow$ Oracle; Setup A: Qwen3-8B $\rightarrow$ DS-V4.1-Flash; 20 paired seeds, 95\% Cluster Bootstrap CIs).}",
        r"\label{tab:exp4_blind_holdout}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Setup & Domain (Cap) & \textbf{CoVoI} & Casc+OwnDP & JG+OwnDP & NetVoI+DP & SC-Naor & KL-PBD+ & $\Delta U$ vs Top Base [95\% CI] \\",
        r"\midrule",
    ]
    for skey, slbl in (("Setup_B_DSv41_Oracle", "Setup B"), ("Setup_A_Qwen8B_DSv41", "Setup A")):
        so = exp4["setups"][skey]
        for dn in ("MediQ_Blind", "ContractNLI_Blind", "ShARC_Blind", "TauBench_Blind"):
            dshort = dn.replace("_Blind", "")
            for clbl in ("2/2", "1/3"):
                row = so["cells"][f"{dn}__{clbl}"]
                m = row["methods"]
                bt = row["boot_vs_baselines"][row["best_baseline"]]
                mcols = ["CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"]
                mvals = [m[k]["mean_utility"] for k in mcols]
                bv = max(mvals)
                mstrs = [f"\\textbf{{{v:.3f}}}" if abs(v - bv) < 1e-6 else f"{v:.3f}" for v in mvals]
                t4.append(
                    f"{slbl} & {dshort} ({clbl}) & " + " & ".join(mstrs) + f" & {row['covoi_minus_best']:+.3f} [{bt['ci95_low']:+.2f}, {bt['ci95_high']:+.2f}] \\\\"
                )
        t4.append(r"\midrule")
    t4[-1] = r"\bottomrule"
    t4 += [r"\end{tabular}", r"\end{table*}"]
    (TABS_OUT / "tab_exp4_blind_holdout.tex").write_text("\n".join(t4), encoding="utf-8")
    print("[Saved] All 4 LaTeX tables under paper/acl_arr/tables/")


def main() -> None:
    exp1 = json.loads((REINF_DIR / "exp1_factorial.json").read_text(encoding="utf-8"))
    exp2 = json.loads((REINF_DIR / "exp2_frontiers.json").read_text(encoding="utf-8"))
    exp3 = json.loads((REINF_DIR / "exp3_2d_intervention.json").read_text(encoding="utf-8"))
    exp4 = json.loads((REINF_DIR / "exp4_blind_holdout.json").read_text(encoding="utf-8"))

    make_fig3_decision_frontiers(exp2)
    make_figS_frontiers_per_domain(exp2)
    make_fig_exp3_2d(exp3)
    make_fig_exp4_blind_ci(exp4)
    _write_tables(exp1, exp2, exp3, exp4)


if __name__ == "__main__":
    main()
