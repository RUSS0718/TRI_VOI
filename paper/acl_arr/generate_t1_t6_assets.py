# -*- coding: utf-8 -*-
"""Generate Publication-Grade Vector Figures (PDF/SVG/PNG, 300 dpi) for T1-T6 Rigor Reinforcement.

Reads strictly from `paper/acl_arr/all_experiments/08_acl_rigor_t1_t6/`:
  - t3_resim_bootstrap.json
  - t1_t2_prop5b_verification.json
  - t4_t5_t6_frontiers.json

Outputs strictly to `paper/acl_arr/figs/`:
  - fig3_decision_frontiers.{pdf,svg,png}
  - figS_t4_controlled_full_cap.{pdf,svg,png}
  - fig4_prop5b_pred_and_intervention.{pdf,svg,png}
  - figS_t1_per_domain_2d.{pdf,svg,png}
  - fig_exp4_blind_ci.{pdf,svg,png}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACL_DIR = Path(__file__).resolve().parent
RIGOR_DIR = ACL_DIR / "all_experiments" / "08_acl_rigor_t1_t6"
FIGS_OUT = ACL_DIR / "figs"
FIGS_OUT.mkdir(parents=True, exist_ok=True)

MORANDI = {
    "CoVoI": "#2B4C7E",
    "Cascade+OwnDP": "#5B9A82",
    "Joint-Greedy+OwnDP": "#4B4E6D",
    "NetVoI+DP": "#8A82A8",
    "SC-Naor (5C)": "#C9A461",
    "KL-PBD+": "#C46D76",
    "Stage-2 ON": "#C9A461",
    "Branch-only OFF": "#9E9AA8",
    "Self-Consistent OFF (Static)": "#5B9A82",
    "CoVoI w/o Guard": "#C46D76",
    "text": "#262B33",
    "muted": "#5C6573",
    "grid": "#E7EAF0",
    "band": "#E8EEF5",
}

STYLE_MAP = {
    "CoVoI": dict(color=MORANDI["CoVoI"], marker="o", lw=2.3, ms=5.2, ls="-", zorder=6),
    "Cascade+OwnDP": dict(color=MORANDI["Cascade+OwnDP"], marker="^", lw=1.6, ms=4.8, ls="--", zorder=5),
    "Joint-Greedy+OwnDP": dict(color=MORANDI["Joint-Greedy+OwnDP"], marker="v", lw=1.6, ms=4.8, ls="-.", zorder=4),
    "NetVoI+DP": dict(color=MORANDI["NetVoI+DP"], marker="D", lw=1.35, ms=4.0, ls=":", zorder=3),
    "SC-Naor (5C)": dict(color=MORANDI["SC-Naor (5C)"], marker="s", lw=1.35, ms=4.0, ls=(0, (3, 1.5)), zorder=3),
    "KL-PBD+": dict(color=MORANDI["KL-PBD+"], marker="X", lw=1.25, ms=4.4, ls=(0, (1, 1.2)), zorder=2),
}

_PDF_META = {"Creator": "covoi_acl_rigor_t1_t6", "Producer": "matplotlib", "CreationDate": None}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#AEB7C4",
        "axes.linewidth": 0.70,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelcolor": MORANDI["text"],
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.color": MORANDI["text"],
        "ytick.color": MORANDI["text"],
        "text.color": MORANDI["text"],
        "legend.fontsize": 7.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.color": MORANDI["grid"],
        "grid.linewidth": 0.55,
        "grid.alpha": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS_OUT / f"{stem}.pdf", dpi=300, bbox_inches="tight", metadata=_PDF_META)
    fig.savefig(FIGS_OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGS_OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {stem}.{{pdf,svg,png}}")


def _plot_fig3_and_figS_t4(t456: Dict[str, Any]) -> None:
    t4 = t456["t4"]
    t5 = t456["t5"]
    t6 = t456["t6"]
    caps = ["1/1", "2/2", "1/2", "1/3", "1/4", "1/5"]
    xs = np.arange(len(caps))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
    fig.subplots_adjust(wspace=0.32, top=0.80, bottom=0.20, left=0.07, right=0.985)

    # Panel (a): Controlled Full Capacity-Utility (+ End-to-End CoVoI/KL-PBD+)
    ax = axes[0]
    _despine(ax)
    cf = t4["regimes"]["Controlled_Full"]["macro4"]
    e2e = t4["regimes"]["End_to_End"]["macro4"]
    for mn in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP"):
        ys = [cf[c][mn]["mean_utility"] for c in caps]
        ax.plot(xs, ys, label=f"{mn} (Ctrl)", **STYLE_MAP[mn])
    for mn in ("NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"):
        ys = [e2e[c][mn]["mean_utility"] for c in caps]
        ax.plot(xs, ys, alpha=0.82, label=mn, **STYLE_MAP[mn])
    ax.set_xticks(xs)
    ax.set_xticklabels(caps)
    ax.set_xlabel("Specialist Service Capacity ($C/I$)")
    ax.set_ylabel("Macro-4 Mean Utility")
    ax.set_title("(a) Capacity–Utility (Ctrl Full + E2E)", pad=7)
    ax.annotate("Ctrl Full 1/5:\n2.064 vs 2.067", xy=(5, 2.09), xytext=(2.85, 4.15),
                fontsize=6.6, color=MORANDI["muted"],
                arrowprops=dict(arrowstyle="->", color=MORANDI["muted"], lw=0.7))

    # Panel (b): T5 Matched Actual Deferral Consumption (no extrapolation)
    ax = axes[1]
    _despine(ax)
    b_macro = t5["modes"]["pure_hard_budget"]["macro4"]
    for mn, _, _, _ in [("CoVoI", 0, 0, 0), ("Cascade+OwnDP", 0, 0, 0), ("Joint-Greedy+OwnDP", 0, 0, 0), ("NetVoI+DP", 0, 0, 0), ("SC-Naor (5C)", 0, 0, 0), ("KL-PBD+", 0, 0, 0)]:
        pts = sorted([(b_macro[str(B)][mn]["actual_defers_per_100"], b_macro[str(B)][mn]["mand_recall_pct"]) for B in (10, 20, 30, 40, 50)], key=lambda z: z[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], **STYLE_MAP[mn])
    ax.set_xlabel("Actual Specialist Defers / 100 Tasks")
    ax.set_ylabel("Mandatory Recall (%)")
    ax.set_title("(b) Matched-Consumption Quality", pad=7)
    ax.set_ylim(10, 96)
    ax.annotate("JG+OwnDP\nceiling (66.5%)", xy=(35.2, 65.5), xytext=(28.5, 22.0),
                fontsize=6.4, color=MORANDI["Joint-Greedy+OwnDP"],
                arrowprops=dict(arrowstyle="->", color=MORANDI["Joint-Greedy+OwnDP"], lw=0.7))

    # Panel (c): T6 Safety-Efficiency Pareto + Re-Simulated 95% CI band
    ax = axes[2]
    _despine(ax)
    q5_lo, q5_hi = t6["global_5method_interval"]
    ax.axvspan(q5_lo, q5_hi, color=MORANDI["band"], alpha=0.55, zorder=0)
    bands = t6.get("pareto_ci_bands", {})
    for mn in ("CoVoI", "Cascade+OwnDP"):
        if mn in bands:
            bd = bands[mn]
            ax.fill_between(bd["q_grid"], bd["ci95_low"], bd["ci95_high"], color=MORANDI[mn], alpha=0.14, lw=0, zorder=1)
    for mn in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"):
        fr = t6["macro4_pareto_frontiers"][mn]
        ax.plot([p["mean_q"] for p in fr], [p["mand_recall_pct"] for p in fr], **STYLE_MAP[mn])
    ax.set_xlim(0, 7.5)
    ax.set_ylim(15, 96)
    ax.set_xlabel(r"Mean Specialist Queue Length $\bar{Q}$")
    ax.set_ylabel("Mandatory Recall (%)")
    ax.set_title(f"(c) Safety–Efficiency Pareto (B={t6['n_boot']} CI)", pad=7)
    d_au = t6["pairwise_vs_covoi"]["Cascade+OwnDP"]["delta_ausef"]
    ci_au = t6["pairwise_vs_covoi"]["Cascade+OwnDP"]["delta_ausef_ci95"]
    if d_au is not None and ci_au is not None:
        ax.text(0.97, 0.08, f"vs Casc+OwnDP:\ndAU={d_au:+.2f} [{ci_au[0]:+.2f}, {ci_au[1]:+.2f}]",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD3DF", lw=0.6))

    handles, labels = axes[0].get_legend_handles_labels()
    clean_labels = [l.replace(" (Ctrl)", "") for l in labels]
    fig.legend(handles, clean_labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.99), handlelength=2.1, columnspacing=1.0)
    _save_fig(fig, "fig3_decision_frontiers")

    # Appendix FigS T4: Per-domain Controlled Full + Pure Core 1/1..1/5
    doms = ["MediQ", "ContractNLI", "ShARC_B", "TauBench_B"]
    fig2, axes2 = plt.subplots(2, 2, figsize=(7.2, 4.4))
    fig2.subplots_adjust(hspace=0.38, wspace=0.24, top=0.88, bottom=0.11)
    pc = t4["regimes"]["Pure_Core"]["per_domain"]
    cf_pd = t4["regimes"]["Controlled_Full"]["per_domain"]
    for idx, dn in enumerate(doms):
        ax = axes2[idx // 2, idx % 2]
        _despine(ax)
        for mn in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP"):
            ax.plot(xs, [cf_pd[dn][c][mn]["mean_utility"] for c in caps], label=f"{mn} (CtrlFull)", **STYLE_MAP[mn])
        ax.plot(xs, [pc[dn][c]["CoVoI"]["mean_utility"] for c in caps], color=MORANDI["CoVoI"], ls=":", lw=1.3, marker="o", ms=3.0, alpha=0.7, label="CoVoI (PureCore)")
        ax.set_xticks(xs)
        ax.set_xticklabels(caps)
        ax.set_title(dn.replace("_B", " (Setup B)"), pad=5)
        if idx // 2 == 1:
            ax.set_xlabel("Capacity ($C/I$)")
        if idx % 2 == 0:
            ax.set_ylabel("Mean Utility")
    h2, l2 = axes2[0, 0].get_legend_handles_labels()
    fig2.legend(h2, l2, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.98))
    _save_fig(fig2, "figS_t4_controlled_full_cap")


def _plot_fig4_t1_t2(t12: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.78))
    fig.subplots_adjust(wspace=0.33, top=0.80, bottom=0.20, left=0.07, right=0.985)

    # Panel (a): T1 Pre-Locked 3-Class & Decisive Accuracy vs Baselines
    ax = axes[0]
    _despine(ax)
    scs = t12["scorecards"]
    keys = [
        ("independent_primary_clean_cal", "Indep\n(Clean-Cal)"),
        ("independent_primary_matched_cal", "Indep\n(Match-Cal)"),
        ("conditional_historical_clean_cal", "Cond-Hist\n(Clean-Cal)"),
    ]
    x = np.arange(len(keys))
    bw = 0.25
    acc_pred = [scs[k]["pred_3class_acc"] * 100 for k, _ in keys]
    acc_dec = [(scs[k]["decisive_sign_acc"] or 0.0) * 100 for k, _ in keys]
    acc_qb = [scs[k]["qblind_3class_acc"] * 100 for k, _ in keys]
    ax.bar(x - bw, acc_pred, width=bw, color=MORANDI["CoVoI"], label="Pre-Locked (3-Class)")
    ax.bar(x, acc_dec, width=bw, color=MORANDI["Cascade+OwnDP"], label="Pre-Locked (Decisive)")
    ax.bar(x + bw, acc_qb, width=bw, color=MORANDI["KL-PBD+"], label="Queue-Blind (q=0)")
    for i in range(len(keys)):
        ax.text(x[i] - bw, acc_pred[i] + 1.5, f"{acc_pred[i]:.0f}%", ha="center", va="bottom", fontsize=6.5)
        ax.text(x[i], acc_dec[i] + 1.5, f"{acc_dec[i]:.0f}%", ha="center", va="bottom", fontsize=6.5)
        ax.text(x[i] + bw, acc_qb[i] + 1.5, f"{acc_qb[i]:.0f}%", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.0)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Direction Accuracy (%)")
    ax.set_title("(a) T1 Pre-Locked Sign Prediction", pad=7)

    # Panel (b): Independent TauBench_Blind 2D Phase Transition Curves (ON - Self-Consistent OFF)
    ax = axes[1]
    _despine(ax)
    tb_grid = t12["domains"]["TauBench_Blind"]["cal_modes"]["clean_cal"]["grid"]
    cap_cols = [("2/2", MORANDI["Cascade+OwnDP"], "o"), ("1/3", MORANDI["CoVoI"], "^"), ("1/5", MORANDI["KL-PBD+"], "s")]
    for cl, col, mk in cap_cols:
        xs_p = [tb_grid[f"prec_{p}"][cl]["realized_diag_prec_pct"] for p in (50, 60, 70, 80, 90)]
        ys_d = [tb_grid[f"prec_{p}"][cl]["du_on_minus_scoff"] for p in (50, 60, 70, 80, 90)]
        ax.plot(xs_p, ys_d, color=col, marker=mk, lw=1.8, ms=4.5, label=f"Cap={cl}")
    ax.axhline(0.0, color=MORANDI["text"], lw=0.8, ls="--", alpha=0.65)
    ax.set_xlabel("Realized Stage-2 Precision (%)")
    ax.set_ylabel(r"$\Delta U$ (ON $-$ Self-Consistent OFF)")
    ax.set_title("(b) TauBench_Blind Reversal", pad=7)
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)

    # Panel (c): T2 Ablation Under Noisy 50% Flags Across Capacities (ContractNLI)
    ax = axes[2]
    _despine(ax)
    cn_grid = t12["domains"]["ContractNLI"]["cal_modes"]["clean_cal"]["grid"]["prec_50"]
    caps3 = ["2/2", "1/3", "1/5"]
    x3 = np.arange(len(caps3))
    w3 = 0.19
    bars_cfg = [
        ("Stage-2 ON", MORANDI["Stage-2 ON"], -1.5 * w3),
        ("Branch-only OFF", MORANDI["Branch-only OFF"], -0.5 * w3),
        ("Self-Consistent OFF (Static)", MORANDI["Self-Consistent OFF (Static)"], 0.5 * w3),
        ("CoVoI", MORANDI["CoVoI"], 1.5 * w3),
    ]
    for mname, col, off in bars_cfg:
        vals = [cn_grid[c]["methods"][mname]["mean_utility"] for c in caps3]
        ax.bar(x3 + off, vals, width=w3, color=col, label=mname.replace(" (Static)", ""))
    ax.axhline(0.0, color=MORANDI["text"], lw=0.6, alpha=0.5)
    ax.set_xticks(x3)
    ax.set_xticklabels(caps3)
    ax.set_xlabel("Specialist Capacity (50% Prec)")
    ax.set_ylabel("Mean Utility (ContractNLI)")
    ax.set_title("(c) T2 Self-Consistent OFF & Guard", pad=7)
    ax.legend(frameon=False, loc="upper right", fontsize=6.1, ncol=1)

    h1, l1 = axes[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.24, 0.99), fontsize=6.8)
    _save_fig(fig, "fig4_prop5b_pred_and_intervention")

    # Appendix T1 Per-Domain 2D Heatmaps (ShARC_Blind, TauBench_Blind, ContractNLI, ShARC_B)
    dom4 = [("ShARC_Blind", "Indep Holdout"), ("TauBench_Blind", "Indep Holdout"), ("ContractNLI", "Cond Historical"), ("ShARC_B", "Cond Historical")]
    fig_h, axes_h = plt.subplots(2, 2, figsize=(7.2, 4.5))
    fig_h.subplots_adjust(hspace=0.38, wspace=0.28, right=0.89, top=0.90)
    caps5 = ["2/2", "1/2", "1/3", "1/4", "1/5"]
    precs5 = [50, 60, 70, 80, 90]
    im_ref = None
    for idx, (dn, role_lbl) in enumerate(dom4):
        ax = axes_h[idx // 2, idx % 2]
        ax.grid(False)
        g = t12["domains"][dn]["cal_modes"]["clean_cal"]["grid"]
        mat = np.zeros((5, 5), dtype=float)
        for ri, p in enumerate(precs5):
            for ci, cl in enumerate(caps5):
                mat[ri, ci] = g[f"prec_{p}"][cl]["du_on_minus_scoff"]
        im_ref = ax.imshow(mat, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto", origin="lower")
        for ri in range(5):
            for ci in range(5):
                v = mat[ri, ci]
                tcol = "white" if abs(v) > 1.05 else MORANDI["text"]
                ax.text(ci, ri, f"{v:+.2f}", ha="center", va="center", fontsize=6.2, color=tcol)
        ax.set_xticks(range(5))
        ax.set_xticklabels(caps5)
        ax.set_yticks(range(5))
        ax.set_yticklabels([f"{p}%" for p in precs5])
        ax.set_title(f"{dn} ({role_lbl})", pad=5)
        if idx // 2 == 1:
            ax.set_xlabel("Capacity ($C/I$)")
        if idx % 2 == 0:
            ax.set_ylabel("Target Precision")
    if im_ref is not None:
        cax = fig_h.add_axes([0.91, 0.14, 0.018, 0.72])
        cbar = fig_h.colorbar(im_ref, cax=cax)
        cbar.set_label(r"$\Delta U$ (ON $-$ Self-Consistent OFF)", fontsize=7.8)
    _save_fig(fig_h, "figS_t1_per_domain_2d")


def _plot_fig_t3_forest(t3: Dict[str, Any]) -> None:
    suites = [
        ("Blind_Setup_B", "Blind Setup B (DS-v4.1-Flash -> Oracle)"),
        ("Blind_Setup_A", "Blind Setup A (Qwen3-8B -> DS-v4.1-Flash)"),
        ("Public_4", "Public-4 Canonical Domains"),
    ]
    baselines = ["Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.78, bottom=0.18, left=0.19, right=0.985)

    y_base = np.arange(len(baselines))[::-1]
    for idx, (sk, title) in enumerate(suites):
        ax = axes[idx]
        _despine(ax)
        ax.axvline(0.0, color=MORANDI["text"], lw=0.85, ls="--", alpha=0.65)
        so = t3["suites"][sk]["slices"]
        for sl, off, col, mk, lbl in (
            ("Main_22_13", 0.14, MORANDI["CoVoI"], "o", "Main {2/2, 1/3}"),
            ("All_3_Caps", -0.14, MORANDI["Cascade+OwnDP"], "s", "All {2/2, 1/3, 1/5}"),
        ):
            tests = so[sl]["primary_resim_macro_tests"]
            for bi, bname in enumerate(baselines):
                r = tests[bname]
                pt = r["point_diff_20seed"]
                lo, hi = r["ci95_low"], r["ci95_high"]
                yb = y_base[bi] + off
                ax.errorbar(
                    pt, yb, xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
                    fmt=mk, color=col, ms=4.2, elinewidth=1.35, capsize=2.5,
                    label=lbl if (idx == 0 and bi == 0) else None,
                )
        ax.set_yticks(y_base)
        ax.set_yticklabels(baselines)
        ax.set_xlabel(r"Macro $\Delta U$ (CoVoI $-$ Base)")
        ax.set_title(title.split(" (")[0], pad=7)
        ax.set_xlim(-0.55, 2.45)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.56, 0.97))
    fig.suptitle(f"T3 Equal-Weight Macro Re-Simulated Cluster Bootstrap (B_blind={t3['meta']['n_boot_blind']}, B_pub={t3['meta']['n_boot_pub']})", fontsize=8.8, y=1.01)
    _save_fig(fig, "fig_exp4_blind_ci")


def main() -> None:
    _setup_style()
    t3 = json.loads((RIGOR_DIR / "t3_resim_bootstrap.json").read_text(encoding="utf-8"))
    t12 = json.loads((RIGOR_DIR / "t1_t2_prop5b_verification.json").read_text(encoding="utf-8"))
    t456 = json.loads((RIGOR_DIR / "t4_t5_t6_frontiers.json").read_text(encoding="utf-8"))

    print("[Generate T1-T6 Assets] Rendering publication figures...")
    _plot_fig3_and_figS_t4(t456)
    _plot_fig4_t1_t2(t12)
    _plot_fig_t3_forest(t3)
    print("[Generate T1-T6 Assets] Done.")


if __name__ == "__main__":
    main()
