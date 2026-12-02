# -*- coding: utf-8 -*-
"""Generate Nature-style English vector PDF figures and verified LaTeX tables for CoVoI (IJCAI 2027).

Integrates Alto-R/nature-figure-craft (`nature_style.py`) for physical sizing,
landed typography verification, semantic colour discipline, and vector PDF + PNG export.
Reads exclusively from verified JSON artifacts in ../results/ and ./results/ (zero live API calls).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
PAPER_DIR = BASE_DIR / "paper"
RESULTS_DIR = BASE_DIR / "results"
HARDENING_JSON = PAPER_DIR / "results" / "paper_hardening_offline.json"
V2_JSON = PAPER_DIR / "results" / "paper_v2_upgrades.json"
V3_JSON = PAPER_DIR / "results" / "paper_v3_polish.json"
FIGS_DIR = PAPER_DIR / "figs"
PREVIEWS_DIR = FIGS_DIR / "previews"
TABS_DIR = PAPER_DIR / "tables"

NATURE_ASSETS = PAPER_DIR / "tools" / "nature-figure-craft" / "nature-figure-production" / "assets"
if str(NATURE_ASSETS) not in sys.path:
    sys.path.insert(0, str(NATURE_ASSETS))

from nature_style import (  # noqa: E402
    panel,
    apply_style,
    landed_report,
    clean_axes,
    panel_letter,
    reference_line,
    palette_report,
    GREY,
    ZONE,
    lighten,
)

FIGS_DIR.mkdir(parents=True, exist_ok=True)
PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
TABS_DIR.mkdir(parents=True, exist_ok=True)

_PDF_META = {"Creator": "covoi_nature_figure_craft_en", "Producer": "matplotlib", "CreationDate": None}

# IJCAI 2027 two-column physical widths: col = 84.1 mm; full = 174.6 mm
IJCAI_SINGLE_MM = 84.1
IJCAI_DOUBLE_MM = 174.6

PAPER_PALETTE: Dict[str, str] = {
    "CoVoI": "#0072B2",         # Protagonist (deep Nature blue)
    "Congestion": "#C44E52",    # Severe congestion / reversal / rework stress
    "CC+MDP": "#00A087",        # Unconditional clarify + DP (muted teal)
    "JG+MDP": "#DDAA33",        # Joint greedy + DP (muted ochre)
    "5C-SC+Naor": "#C27D48",    # Static composite 5-Call (muted terracotta)
    "ACL+FD+MDP": "#8172B3",    # NetVoI + DP queue extension (muted violet)
    "KL-PBD+": "#7A828C",       # Queue-only defer baseline (neutral grey)
    "Direct-ACT": "#B8BEC6",    # Act-only baseline (light neutral grey)
}


def _load(rel: str) -> Dict[str, Any]:
    return json.loads((RESULTS_DIR / rel).read_text(encoding="utf-8"))


def _load_hardening() -> Dict[str, Any]:
    return json.loads(HARDENING_JSON.read_text(encoding="utf-8"))


def _load_v2() -> Dict[str, Any]:
    return json.loads(V2_JSON.read_text(encoding="utf-8"))


def _load_v3() -> Dict[str, Any]:
    return json.loads(V3_JSON.read_text(encoding="utf-8"))


def _apply_nature_en(placed_mm: float, height_mm: float, body_pt: float = 7.2, tick_pt: float = 6.5):
    """Apply Alto-R/nature-figure-craft spec with crisp Arial/Helvetica English typography."""
    spec = panel(placed_mm=placed_mm, height_mm=height_mm, draw_scale=1.0, body_pt=body_pt)
    spec.tick = tick_pt
    spec.letter = min(body_pt + 1.6, 12.0)
    apply_style(spec, body=body_pt, tick=tick_pt, scale=1.0, tick_direction="out", serif=False)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.titlesize": tick_pt,
        "axes.labelsize": tick_pt,
        "xtick.labelsize": tick_pt - 0.3,
        "ytick.labelsize": tick_pt - 0.3,
        "legend.fontsize": tick_pt - 0.4,
        "figure.titlesize": spec.letter,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "savefig.pad_inches": 0.015,
    })
    return spec


def _audit_and_save(fig: plt.Figure, spec: Any, stem: str) -> Path:
    """Audit real landed font sizes via nature_style.landed_report, then export vector PDF + 300dpi PNG."""
    print(f"\n[nature-figure-craft] Auditing {stem}: {spec}")
    _, violations = landed_report(fig, spec, verbose=True)
    if violations > 0:
        raise RuntimeError(f"{stem} failed landed_report with {violations} violation(s)!")
    out_pdf = FIGS_DIR / f"{stem}.pdf"
    out_png = PREVIEWS_DIR / f"{stem}.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.015, metadata=_PDF_META)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    return out_pdf


def _tag(ax: plt.Axes, text: str, x: float = 0.0, y: float = 1.07, ha: str = "left") -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=6.4, color=GREY["text"], va="top", ha=ha)


# ---------------------------------------------------------------------------
# Figures (English Nature-Craft Vector PDFs)
# ---------------------------------------------------------------------------


def make_fig1_teaser(v2: Dict[str, Any], attr: Dict[str, Any]) -> Path:
    """Single-column Page 1 Mainline Teaser (84.1 mm):
    a: Horizontal utility on ContractNLI (Cap=1/3, c=1.5, unified exact-drain), with hatched Cascade+DP.
    b: Cross-cost Empirical Worst-Case Regret (96-cell & ContractNLI Protocol I 8-cell)."""
    spec = _apply_nature_en(placed_mm=IJCAI_SINGLE_MM, height_mm=73.5, body_pt=7.0, tick_pt=6.3)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=spec.figsize, gridspec_kw={"height_ratios": [1.14, 1.0], "hspace": 0.58}
    )

    wp1 = v2["wp1_exact_drain_public"]
    m = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["methods"]
    entries = [
        ("Direct-ACT", m["Direct-ACT"]["mean_utility"], PAPER_PALETTE["Direct-ACT"], 0.85, False, False),
        ("KL-PBD+", m["KL-PBD+ (Warm, 2C)"]["mean_utility"], PAPER_PALETTE["KL-PBD+"], 0.80, False, False),
        ("NetVoI+DP", m["ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"]["mean_utility"], PAPER_PALETTE["ACL+FD+MDP"], 0.80, False, False),
        ("SC-Naor (5C)", m["Tri-VoI-L2D"]["mean_utility"], PAPER_PALETTE["5C-SC+Naor"], 0.82, False, False),
        ("Joint-Greedy+DP", m["Joint-Greedy+MDP (2C-Self)"]["mean_utility"], PAPER_PALETTE["JG+MDP"], 0.82, False, False),
        ("Cascade+DP (w/o S1)", m["Calibrated-Cascade+MDP (2C-Self)"]["mean_utility"], lighten(PAPER_PALETTE["CC+MDP"], 0.42), 0.90, False, True),
        ("CoVoI (Ours)", m["Tri-VoI-MDP (Deploy-Self)"]["mean_utility"], PAPER_PALETTE["CoVoI"], 1.00, True, False),
    ]
    y = np.arange(len(entries))
    vals = [e[1] for e in entries]
    ax1.axvspan(-3.55, 0.0, color=PAPER_PALETTE["Congestion"], alpha=0.06, zorder=0)
    bars = ax1.barh(y, vals, height=0.60, edgecolor="white", linewidth=0.4, zorder=2)
    for bar, (_, _, col, alph, is_hero, is_abl) in zip(bars, entries):
        bar.set_facecolor(col)
        bar.set_alpha(alph)
        if is_hero:
            bar.set_edgecolor("#003B5C")
            bar.set_linewidth(0.8)
        elif is_abl:
            bar.set_edgecolor(PAPER_PALETTE["CC+MDP"])
            bar.set_linewidth(0.65)
            bar.set_hatch("///")
    reference_line(ax1, "vline", 0.0, color=GREY["dark"], lw=0.75, ls="-")
    for idx, v in enumerate(vals):
        is_hero = entries[idx][4]
        if v >= 0:
            ax1.text(
                v + 0.10, idx, f"{v:.2f}", va="center", ha="left",
                fontsize=(6.4 if is_hero else 6.0), fontweight=("bold" if is_hero else "normal"),
                color=(PAPER_PALETTE["CoVoI"] if is_hero else GREY["text"]),
            )
        else:
            ax1.text(
                v + 0.12, idx, f"{v:.2f}", va="center", ha="left",
                fontsize=6.0, fontweight="bold", color="white",
            )
    ax1.set_yticks(y)
    ax1.set_yticklabels([e[0] for e in entries])
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.get_yticklabels()[-1].set_color(PAPER_PALETTE["CoVoI"])
    ax1.set_xlim(-3.55, 3.80)
    ax1.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax1.set_xlabel("Mean Net Utility (higher is better)")
    clean_axes(ax1, grid_axis="x")
    panel_letter(ax1, "a", x=-0.32, y=1.11)
    _tag(ax1, "ContractNLI Severe Congestion (Exact Drain · 1/3)", x=0.0, y=1.11)

    # Panel b: Empirical Worst-Case Regret
    f96 = attr["part_f_summary_96_shared"]
    cnp1 = wp1["cnli_8cell_exact"]["Protocol_I"]["summary_4pool"]
    pols = [
        ("NetVoI+DP", "ACL+FD+MDP (2C-S)", "NetVoI+DP", False),
        ("Joint-Greedy\n+DP", "JG+MDP (2C-S)", "Joint-Greedy+DP", False),
        ("Cascade\n+DP", "CC+MDP (2C-S)", "Cascade+DP", False),
        ("CoVoI\n(Ours)", "Tri-VoI-MDP (Zero-Oracle)", "CoVoI (2D)", True),
    ]
    x = np.arange(len(pols))
    w = 0.34
    wr96 = [f96[k96]["worst_regret"] for _, k96, _, _ in pols]
    wr_cn = [cnp1[kcn]["worst_regret"] for _, _, kcn, _ in pols]
    c_96_base = lighten(PAPER_PALETTE["KL-PBD+"], 0.18)
    c_cn_base = lighten(PAPER_PALETTE["Congestion"], 0.16)
    c_96_hero = PAPER_PALETTE["CoVoI"]
    c_cn_hero = lighten(PAPER_PALETTE["CoVoI"], 0.32)

    b1 = ax2.bar(x - w / 2, wr96, width=w, color=c_96_base, edgecolor="white", lw=0.45,
                 label="96-Cell Stress Sweep", zorder=2)
    b2 = ax2.bar(x + w / 2, wr_cn, width=w, color=c_cn_base, edgecolor="white", lw=0.45,
                 label="Legal Proto I (8-Cell)", zorder=2)
    b1[-1].set_facecolor(c_96_hero)
    b1[-1].set_edgecolor("#003B5C")
    b1[-1].set_linewidth(0.8)
    b2[-1].set_facecolor(c_cn_hero)
    b2[-1].set_edgecolor("#003B5C")
    b2[-1].set_linewidth(0.8)

    for idx, (ba, va) in enumerate(zip(b1, wr96)):
        is_hero = pols[idx][3]
        ax2.text(ba.get_x() + ba.get_width() / 2, va + 0.05, f"{va:.2f}", ha="center", va="bottom",
                 fontsize=(6.2 if is_hero else 5.8), fontweight=("bold" if is_hero else "normal"),
                 color=(PAPER_PALETTE["CoVoI"] if is_hero else GREY["text"]))
    for idx, (bb, vb) in enumerate(zip(b2, wr_cn)):
        is_hero = pols[idx][3]
        ax2.text(bb.get_x() + bb.get_width() / 2, vb + 0.05, f"{vb:.2f}", ha="center", va="bottom",
                 fontsize=(6.2 if is_hero else 5.8), fontweight=("bold" if is_hero else "normal"),
                 color=(PAPER_PALETTE["CoVoI"] if is_hero else GREY["text"]))

    ax2.set_xticks(x)
    ax2.set_xticklabels([p[0] for p in pols])
    ax2.get_xticklabels()[-1].set_fontweight("bold")
    ax2.get_xticklabels()[-1].set_color(PAPER_PALETTE["CoVoI"])
    ax2.set_ylim(0, 3.25)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_ylabel("Empirical Worst Regret (lower better)")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.06), ncol=2, frameon=False,
               columnspacing=0.8, handlelength=1.15, handletextpad=0.35)
    panel_letter(ax2, "b", x=-0.16, y=1.16)
    _tag(ax2, "Cross-Cost Empirical Worst-Case Regret", x=0.0, y=1.16)

    return _audit_and_save(fig, spec, "fig1_teaser_coupling_en")


def make_figS1_ablation_2x2(hard: Dict[str, Any]) -> Path:
    """Supplementary Fig S1 (128 mm): 2x2 Disentanglement x Dynamic Pricing Ablation."""
    spec = _apply_nature_en(placed_mm=128.0, height_mm=46.0, body_pt=7.5, tick_pt=6.8)
    fig, ax = plt.subplots(1, 1, figsize=spec.figsize)

    b1s = hard["b1_2x2_disentanglement"]["summary"]
    s2 = b1s["Cap=2, c=1.5"]
    s13 = b1s["Cap=1/3, c=1.5"]
    cats = [
        ("1D-SC\n(Naor)", "1D-SC (4C) + Naor"),
        ("CoVoI-Merged\n(Naor)", "1D-Merged (2C) + Naor"),
        ("CoVoI-Merged\n(2-Bucket+DP)", "1D-Merged (2C) + MDP"),
        ("CoVoI\n(Naor)", "2D-Disentangled (2C) + Naor"),
        ("CoVoI\n(2D+DP)", "2D-Disentangled (2C) + MDP"),
    ]
    x = np.arange(len(cats))
    w = 0.34
    v_c2 = [s2[k] for _, k in cats]
    v_c13 = [s13[k] for _, k in cats]
    max_c2, max_c13 = max(v_c2), max(v_c13)
    c_abundant = lighten(PAPER_PALETTE["CoVoI"], 0.28)
    c_congest = PAPER_PALETTE["Congestion"]
    b1 = ax.bar(x - w / 2, v_c2, width=w, color=c_abundant, edgecolor="white", lw=0.45, label="Ample Capacity (Cap = 2/2)", zorder=2)
    b2 = ax.bar(x + w / 2, v_c13, width=w, color=c_congest, edgecolor="white", lw=0.45, label="Severe Congestion (Cap = 1/3)", zorder=2)
    b1[-1].set_facecolor(PAPER_PALETTE["CoVoI"])
    b1[-1].set_edgecolor("#003B5C")
    b1[-1].set_linewidth(0.7)
    for idx, (ba, va) in enumerate(zip(b1, v_c2)):
        is_best = abs(va - max_c2) < 1e-6
        ax.text(ba.get_x() + ba.get_width() / 2, va + 0.08, f"{va:.2f}", ha="center", va="bottom",
                fontsize=(6.4 if is_best else 6.1), fontweight=("bold" if is_best else "normal"),
                color=(PAPER_PALETTE["CoVoI"] if is_best else GREY["text"]))
    for idx, (bb, vb) in enumerate(zip(b2, v_c13)):
        is_best = abs(vb - max_c13) < 1e-6
        if is_best:
            bb.set_edgecolor("#8E2B2E")
            bb.set_linewidth(0.7)
        ax.text(bb.get_x() + bb.get_width() / 2, vb + 0.08, f"{vb:.2f}", ha="center", va="bottom",
                fontsize=(6.4 if is_best else 6.1), fontweight=("bold" if is_best else "normal"),
                color=(PAPER_PALETTE["Congestion"] if is_best else GREY["text"]))

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylim(0, 6.45)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_ylabel("4-Suite Mean Net Utility")
    clean_axes(ax, grid_axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2, frameon=False,
              columnspacing=1.2, handlelength=1.3, handletextpad=0.45)
    _tag(ax, "2x2 Structured Diagnosis x Bellman Pricing Ablation (incl. CoVoI-Merged)", x=0.0, y=1.10)

    return _audit_and_save(fig, spec, "figS1_ablation_2x2_en")


def make_fig2_theory(tv: Dict[str, Any], hard: Dict[str, Any], v3: Dict[str, Any]) -> Path:
    """Double-column 3-panel Theory Verification (174.6 mm)."""
    spec = _apply_nature_en(placed_mm=IJCAI_DOUBLE_MM, height_mm=46.0, body_pt=7.2, tick_pt=6.4)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=spec.figsize, gridspec_kw={"wspace": 0.27})

    # Panel a: Prop 1 3-regime EVOI + matched-parameter 200-seed MC + mild rework left-shift (Q1*,rw > 0)
    t1 = tv["theorem_1"]
    th = hard["theory_fig2_verification"]
    f2a = v3["fig2a_mild_rework"]
    q_int = np.asarray(t1["q_int"], dtype=float)
    q_dense = np.asarray(f2a["q_dense"], dtype=float)
    q1s, q2s = float(t1["q1_star"]), float(t1["q2_star"])
    q1_rw = float(f2a["q1_rw_mild"])
    q_max = float(max(q_int))

    ax1.axvspan(0, q1s, color="#E8F2F8", alpha=0.55, zorder=0)
    ax1.axvspan(q1s, q2s, color="#FDF3E4", alpha=0.55, zorder=0)
    ax1.axvspan(q2s, q_max, color="#F3F3F3", alpha=0.55, zorder=0)
    reference_line(ax1, "zero", 0.0, color=GREY["faint"], lw=0.65, ls="--")
    ax1.axvline(q1s, color=PAPER_PALETTE["CoVoI"], ls=":", lw=0.85, zorder=1)
    ax1.axvline(q1_rw, color=PAPER_PALETTE["Congestion"], ls=":", lw=0.85, zorder=1)
    ax1.axvline(q2s, color=GREY["line"], ls=":", lw=0.85, zorder=1)

    ax1.plot(q_dense, f2a["evoi_cal_std_dense"], "-", color=PAPER_PALETTE["CoVoI"], lw=1.35, zorder=3)
    ax1.plot(q_int, t1["evoi_cal_std"], "o", color=PAPER_PALETTE["CoVoI"], ms=3.0,
             markeredgecolor="white", markeredgewidth=0.45, label="Closed-Form EVOI", zorder=3)
    ax1.errorbar(q_int, th["matched_mc_mean"], yerr=th["matched_mc_se"], fmt="s", ls="--",
                 color=PAPER_PALETTE["CC+MDP"], ms=2.5, lw=0.9, capsize=1.5, elinewidth=0.7,
                 markeredgecolor="white", markeredgewidth=0.35, label="200-Seed MC (Matched)", zorder=4)
    ax1.plot(q_dense, f2a["evoi_cal_rework_mild_dense"], "-.", color=PAPER_PALETTE["Congestion"], lw=1.25, zorder=3)
    ax1.plot(q_int, f2a["evoi_cal_rework_mild_int"], "^", color=PAPER_PALETTE["Congestion"], ms=3.0,
             markeredgecolor="white", markeredgewidth=0.4, label="Rework ($\\Delta_{\\mathrm{rw}}=2.0$)", zorder=3)

    ax1.text(q1s * 0.48, 5.95, "I Relief", ha="center", va="top", fontsize=5.7, color=PAPER_PALETTE["CoVoI"])
    ax1.text((q1s + q2s) * 0.5, 5.95, "II Reversal", ha="center", va="top", fontsize=5.7, color="#9C6518")
    ax1.text((q2s + q_max) * 0.52, 5.95, "III Flat", ha="center", va="top", fontsize=5.7, color=GREY["text"])
    ax1.text(q1_rw - 0.15, -0.52, f"$Q_1^{{*,\\mathrm{{rw}}}}={q1_rw:.2f}$", ha="right", fontsize=5.4, color=PAPER_PALETTE["Congestion"])
    ax1.text(q1s + 0.25, -0.52, f"$Q_1^*={q1s:.2f}$", ha="left", fontsize=5.5, color=PAPER_PALETTE["CoVoI"])
    ax1.text(q2s - 0.25, -0.52, f"$Q_2^*={q2s:.2f}$", ha="right", fontsize=5.5, color=GREY["text"])

    ax1.set_xlim(-0.3, q_max + 0.4)
    ax1.set_ylim(-0.78, 6.25)
    ax1.set_xlabel("Specialist Queue Length $Q$")
    ax1.set_ylabel("Clarification Value $\\mathrm{EVOI}(\\mathrm{ASK}; Q)$")
    clean_axes(ax1, grid_axis="y")
    ax1.legend(loc="upper right", bbox_to_anchor=(1.01, 0.87), frameon=False, fontsize=5.1,
               handlelength=1.2, labelspacing=0.22)
    panel_letter(ax1, "a", x=-0.19, y=1.10)
    _tag(ax1, "Prop. 1 · 3-Regime Shift & Matched MC", x=0.0, y=1.10)

    # Panel b: Thm 1 Bellman shadow price full saturation q=0..46
    t4 = tv["theorem_4"]
    tb = v3["thm1_exact_bounds"]
    shs = th["shadow_phase1_q0_to_q46"]
    qs = np.arange(len(shs))
    q_zero = int(th["first_zero_q"])
    ax2.axvspan(-0.8, 1.5, color=ZONE["mid"], alpha=0.14, zorder=0)
    ax2.plot(qs, shs, "-", color=PAPER_PALETTE["CoVoI"], lw=1.45, label=r"$\Delta V_{25}(1, q)$", zorder=3)
    ax2.plot(qs[::4], shs[::4], "o", color=PAPER_PALETTE["CoVoI"], ms=3.0, markeredgecolor="white", markeredgewidth=0.45, zorder=4)
    ax2.scatter([1], [t4["subcap_phase1_q1"]], color=PAPER_PALETTE["Congestion"], s=32,
                edgecolors="white", linewidths=0.7, zorder=5)
    ax2.scatter([q_zero], [0.0], color=GREY["dark"], s=22, marker="D", edgecolors="white", linewidths=0.5, zorder=5)
    ax2.axvline(q_zero, color=GREY["line"], ls=":", lw=0.85, zorder=1)
    ax2.annotate(
        f"Sub-cap > 0\n$q=1<C$: {t4['subcap_phase1_q1']:.3f}",
        xy=(1.3, t4["subcap_phase1_q1"]), xytext=(5.5, 1.15),
        fontsize=5.6, color=PAPER_PALETTE["Congestion"], fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=PAPER_PALETTE["Congestion"], lw=0.7),
    )
    ax2.text(q_zero - 0.8, 0.42, f"Zero at $q={q_zero}$", ha="right", va="bottom", fontsize=5.6, color=GREY["dark"])
    ax2.text(
        0.97, 0.96,
        f"$\\gamma=0 \\Rightarrow \\max|\\Delta V|={t4['gamma0_max_shadow']:.0e}$\n"
        f"1-step $Q_{{\\max}}^{{\\mathrm{{defer}}}}={t4['q_max_4branch_thresh']:.2f}$\n"
        f"Tight ${tb['tight_drain_bound']:.1f}$ (Suff. ${tb['period_free_sufficient_bound']:.1f}$)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=5.4, color=GREY["text"],
        linespacing=1.32,
    )
    ax2.set_xlim(-1.2, 47.0)
    ax2.set_ylim(-0.22, 5.45)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.set_xlabel("Specialist Queue $q$ (Drain $2/2$)")
    ax2.set_ylabel(r"Shadow Price $\Delta V_{25}(1, q)$")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.04), frameon=False, fontsize=5.7)
    panel_letter(ax2, "b", x=-0.18, y=1.10)
    _tag(ax2, "Thm. 1 · Sub-Cap & Zero Saturation", x=0.0, y=1.10)

    # Panel c: Service rate mu queue relief (v1-Clean)
    t3_rows = tv["theorem_3"]["stream_mu_rows"]
    mus = [r["mu"] for r in t3_rows]
    x = np.arange(len(mus))
    w = 0.25
    q_l2d = [r["l2d_mean_q"] for r in t3_rows]
    q_tri = [r["tri_mean_q"] for r in t3_rows]
    q_mdp = [r["mdp_mean_q"] for r in t3_rows]
    ax3.bar(x - w, q_l2d, width=w, color=PAPER_PALETTE["KL-PBD+"], alpha=0.80, edgecolor="white", lw=0.4, label="Defer-Only (no ASK)", zorder=2)
    ax3.bar(x, q_tri, width=w, color=PAPER_PALETTE["5C-SC+Naor"], alpha=0.82, edgecolor="white", lw=0.4, label="SC-Naor (5C)", zorder=2)
    ax3.bar(x + w, q_mdp, width=w, color=PAPER_PALETTE["CoVoI"], edgecolor="#003B5C", lw=0.65, label="CoVoI (Ours)", zorder=3)
    for idx, r in enumerate(t3_rows):
        if idx >= 2:
            ax3.text(idx + w + 0.04, r["mdp_mean_q"] + 0.18, f"U={r['mdp_util']:.2f}", ha="center", va="bottom",
                     fontsize=5.5, fontweight="bold", color=PAPER_PALETTE["CoVoI"])
            ax3.text(idx - w - 0.04, r["l2d_mean_q"] + 0.18, f"U={r['l2d_util']:.2f}", ha="center", va="bottom",
                     fontsize=5.3, color=GREY["text"])
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"$\\mu={m}$" for m in mus])
    ax3.set_ylim(0, 9.6)
    ax3.set_xlabel("Service Rate $\\mu = C / I$")
    ax3.set_ylabel("Mean Backlog $\\bar{Q}$ (lower better)")
    clean_axes(ax3, grid_axis="y")
    ax3.legend(loc="upper left", frameon=False, fontsize=5.6, handlelength=1.15, labelspacing=0.24)
    panel_letter(ax3, "c", x=-0.18, y=1.10)
    _tag(ax3, "Queue Relief Under Tight $\\mu$ (v1-Clean)", x=0.0, y=1.10)

    return _audit_and_save(fig, spec, "fig2_theory_regimes_en")


def make_fig3_public_domains(v2: Dict[str, Any]) -> Path:
    """Double-column Dual Public Domains (174.6 mm) under unified exact-drain selective feedback."""
    spec = _apply_nature_en(placed_mm=IJCAI_DOUBLE_MM, height_mm=44.5, body_pt=7.2, tick_pt=6.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=spec.figsize, gridspec_kw={"wspace": 0.14})

    wp1 = v2["wp1_exact_drain_public"]
    mtd = wp1["mediq_setup_a"]
    cnli = wp1["contractnli_setup_a"]

    groups = [
        ("P-I\n2/2", "protocol_independent_clarify", "Cap=2, c=1.5"),
        ("P-I\n1/3", "protocol_independent_clarify", "Cap=1/3, c=1.5"),
        ("P-II\n2/2", "protocol_shared_handoff", "Cap=2, c=1.5"),
        ("P-II\n1/3", "protocol_shared_handoff", "Cap=1/3, c=1.5"),
        ("P-III\n2/2", "protocol_rework_charged", "Cap=2, c=1.5"),
        ("P-III\n1/3", "protocol_rework_charged", "Cap=1/3, c=1.5"),
    ]
    methods = [
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)", PAPER_PALETTE["KL-PBD+"], 0.78),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", PAPER_PALETTE["ACL+FD+MDP"], 0.80),
        ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)", PAPER_PALETTE["JG+MDP"], 0.84),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)", PAPER_PALETTE["CC+MDP"], 0.84),
        ("SC-Naor (5C)", "Tri-VoI-L2D", PAPER_PALETTE["5C-SC+Naor"], 0.85),
        ("CoVoI (Ours)", "Tri-VoI-MDP (Deploy-Self)", PAPER_PALETTE["CoVoI"], 1.00),
    ]

    for ax_i, (ax, data, tag, ylim, letter) in enumerate([
        (ax1, mtd, "Clinical: MediQ-Test-Disjoint (N = 180)", (2.1, 5.20), "a"),
        (ax2, cnli, "Legal: ContractNLI-Triage (N = 300)", (0.0, 5.65), "b"),
    ]):
        ax.axvspan(-0.48, 1.48, color=GREY["fill"], alpha=0.55, zorder=0)
        ax.axvspan(3.52, 5.48, color=GREY["fill"], alpha=0.55, zorder=0)

        x = np.arange(len(groups))
        w = 0.132
        col_max = [
            max(data[pk][reg]["methods"][mk]["mean_utility"] for _, mk, _, _ in methods)
            for _, pk, reg in groups
        ]
        for idx, (disp, mkey, col, alph) in enumerate(methods):
            vals = [data[pk][reg]["methods"][mkey]["mean_utility"] for _, pk, reg in groups]
            off = (idx - (len(methods) - 1) / 2.0) * w
            is_hero = "CoVoI" in disp
            bars = ax.bar(
                x + off, vals, width=w * 0.90, color=col, alpha=alph,
                edgecolor=("#003B5C" if is_hero else "white"),
                linewidth=(0.65 if is_hero else 0.35),
                label=(disp if ax_i == 0 else None), zorder=(3 if is_hero else 2),
            )
            if is_hero:
                for g_i, (b, v) in enumerate(zip(bars, vals)):
                    is_col_win = abs(v - col_max[g_i]) <= 1e-6
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 0.06, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=5.8,
                        fontweight=("bold" if is_col_win else "normal"),
                        color=(PAPER_PALETTE["CoVoI"] if is_col_win else GREY["text"]),
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylim(*ylim)
        if ax_i == 0:
            ax.set_ylabel("Mean Net Utility ($c_{\\mathrm{ask}} = 1.5$)")
        clean_axes(ax, grid_axis="y")
        panel_letter(ax, letter, x=(-0.10 if ax_i == 0 else -0.08), y=1.08)
        _tag(ax, tag, x=0.0, y=1.08)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.07),
               ncol=6, frameon=False, columnspacing=0.95, handlelength=1.1, handletextpad=0.38)

    return _audit_and_save(fig, spec, "fig3_public_domains_en")


def make_fig4_efficiency_phase_fpr(
    up: Dict[str, Any],
    v2: Dict[str, Any],
    hard: Dict[str, Any],
) -> Path:
    """Double-column 3-panel (174.6 mm) with zero-overlap Fig 4c threshold placement."""
    spec = _apply_nature_en(placed_mm=IJCAI_DOUBLE_MM, height_mm=46.0, body_pt=7.2, tick_pt=6.4)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=spec.figsize, gridspec_kw={"wspace": 0.31})

    wp1 = v2["wp1_exact_drain_public"]
    cn_m = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]
    mt_m = wp1["mediq_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]
    tok_rows = [
        ("v1-Clean", up["two_call_tok_rows"][0]["realized_tok_full"], up["two_call_tok_rows"][0]["realized_tok_full_lazy"],
         up["two_call_tok_rows"][0]["realized_tok_mdp"], up["two_call_tok_rows"][0]["realized_tok_mdp_lazy"]),
        ("v2 (DS)", up["two_call_tok_rows"][4]["realized_tok_full"], up["two_call_tok_rows"][4]["realized_tok_full_lazy"],
         up["two_call_tok_rows"][4]["realized_tok_mdp"], up["two_call_tok_rows"][4]["realized_tok_mdp_lazy"]),
        ("MediQ", mt_m["Tri-VoI-L2D"]["mean_generalist_tokens_eager"], mt_m["Tri-VoI-L2D"]["mean_generalist_tokens_lazy"],
         mt_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_eager"], mt_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_lazy"]),
        ("ContractNLI", cn_m["Tri-VoI-L2D"]["mean_generalist_tokens_eager"], cn_m["Tri-VoI-L2D"]["mean_generalist_tokens_lazy"],
         cn_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_eager"], cn_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_lazy"]),
    ]
    y = np.arange(len(tok_rows))
    h = 0.25
    ax1.barh(y - h, [r[2] / 1000.0 for r in tok_rows], height=h, color=PAPER_PALETTE["KL-PBD+"],
             alpha=0.65, edgecolor="white", lw=0.35, label="SC-Naor (5C, Lazy)", zorder=2)
    ax1.barh(y, [r[3] / 1000.0 for r in tok_rows], height=h, color=lighten(PAPER_PALETTE["CoVoI"], 0.42),
             edgecolor="white", lw=0.35, label="CoVoI (Eager)", zorder=2)
    ax1.barh(y + h, [r[4] / 1000.0 for r in tok_rows], height=h, color=PAPER_PALETTE["CoVoI"],
             edgecolor="#003B5C", lw=0.6, label="CoVoI (Lazy)", zorder=3)
    for idx, (_, t5e, t5l, tce, tcl) in enumerate(tok_rows):
        red_l = (1.0 - tcl / t5l) * 100.0
        red_e = (1.0 - tce / t5e) * 100.0
        ax1.text(tce / 1000.0 + 0.08, idx - 0.03, f"-{red_e:.1f}%", va="center", ha="left", fontsize=5.4, color=GREY["text"])
        ax1.text(tcl / 1000.0 + 0.08, idx + h + 0.04, f"-{red_l:.1f}%", va="center", ha="left", fontsize=5.7,
                 fontweight="bold", color=PAPER_PALETTE["CoVoI"])
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in tok_rows])
    ax1.set_ylim(3.55, -1.05)
    ax1.set_xlim(0, 5.45)
    ax1.set_xticks([0, 1, 2, 3, 4, 5])
    ax1.set_xlabel("Generalist Cost (k Tokens / item)")
    clean_axes(ax1, grid_axis="x")
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), ncol=2, frameon=False, fontsize=5.2,
               handlelength=1.05, columnspacing=0.65, labelspacing=0.22)
    panel_letter(ax1, "a", x=-0.27, y=1.10)
    _tag(ax1, "Matched Generalist Token Reduction", x=0.0, y=1.10)

    # Panel b: ContractNLI Protocol I c_ask sweep (unified exact-drain)
    cells = wp1["cnli_8cell_exact"]["Protocol_I"]["cells"]
    series = [
        ("CoVoI (Ours)", "CoVoI (2D)", PAPER_PALETTE["CoVoI"], "o", 1.95, 1.00, 4),
        ("Cascade+DP", "Cascade+DP", PAPER_PALETTE["CC+MDP"], "s", 1.15, 0.80, 3),
        ("Joint-Greedy+DP", "Joint-Greedy+DP", PAPER_PALETTE["JG+MDP"], "^", 1.15, 0.80, 2),
        ("KL-PBD+", "KL-PBD+", PAPER_PALETTE["KL-PBD+"], "x", 1.05, 0.78, 2),
    ]
    for cap_reg, ls in [("Cap=2/2", "-"), ("Cap=1/3", "--")]:
        sub = sorted([c for c in cells if c["cap_regime"] == cap_reg], key=lambda z: z["c_ask"])
        cs = [c["c_ask"] for c in sub]
        for disp, k, col, mk, lw, alph, zo in series:
            ys = [c[k] for c in sub]
            kw = dict(markeredgewidth=0.45, markeredgecolor="white") if mk != "x" else dict(markeredgewidth=0.9)
            ax2.plot(cs, ys, marker=mk, ls=ls, color=col, alpha=alph, lw=lw, ms=3.5, zorder=zo,
                     label=(disp if cap_reg == "Cap=2/2" else None), **kw)
    ax2.annotate(
        "Auto backoff", xy=(4.5, 4.38), xytext=(2.45, 5.05),
        fontsize=5.6, color=PAPER_PALETTE["CoVoI"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAPER_PALETTE["CoVoI"], lw=0.7),
    )
    ax2.set_ylim(-0.25, 5.65)
    ax2.set_xticks([0.5, 1.5, 3.0, 4.5])
    ax2.set_xlabel("$c_{\\mathrm{ask}}$ (solid 2/2 · dashed 1/3)")
    ax2.set_ylabel("Mean Net Utility")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower left", frameon=False, ncol=2, fontsize=5.1,
               columnspacing=0.5, handlelength=1.1, labelspacing=0.24)
    panel_letter(ax2, "b", x=-0.18, y=1.10)
    _tag(ax2, "Clarification Cost $c_{\\mathrm{ask}}$ Sweep", x=0.0, y=1.10)

    # Panel c: Controlled Stage-2 FPR Intervention Sweep (exact Theorem 2 counterfactual Stage-2 switch)
    iv = hard["b2_prop5b_audit_and_intervention"]["intervention_curves"]
    c13 = iv["ContractNLI (Q3.5->DS, Cap=1/3)"]
    c2 = iv["ContractNLI (Q3.5->DS, Cap=2)"]
    v1_13 = iv["v1-Clean (Q3.5, Cap=1/3)"]

    ax3.axhspan(0.0, 1.05, color="#EAF4F8", alpha=0.45, zorder=0)
    ax3.axhspan(-3.55, 0.0, color=PAPER_PALETTE["Congestion"], alpha=0.06, zorder=0)
    reference_line(ax3, "zero", 0.0, color=GREY["dark"], lw=0.8, ls="--")

    ax3.plot([r["realized_eta_ovr"] for r in c13], [r["delta_u_stage2_switch"] for r in c13], "o-",
             color=PAPER_PALETTE["Congestion"], lw=1.55, ms=3.5, markeredgecolor="white", markeredgewidth=0.45,
             label="ContractNLI (Cap=1/3)", zorder=4)
    ax3.plot([r["realized_eta_ovr"] for r in c2], [r["delta_u_stage2_switch"] for r in c2], "s--",
             color=PAPER_PALETTE["CC+MDP"], lw=1.3, ms=3.2, markeredgecolor="white", markeredgewidth=0.4,
             label="ContractNLI (Cap=2/2)", zorder=3)
    ax3.plot([r["realized_eta_ovr"] for r in v1_13], [r["delta_u_stage2_switch"] for r in v1_13], "^-.",
             color=PAPER_PALETTE["CoVoI"], lw=1.4, ms=3.5, markeredgecolor="white", markeredgewidth=0.45,
             label="v1-Clean (Cap=1/3)", zorder=3)

    eta_star_cnli = c13[1]["theo_eta_star"]
    eta_star_v1 = v1_13[3]["local_eta_star_mean"]
    ax3.axvline(eta_star_cnli, color=PAPER_PALETTE["Congestion"], ls=":", lw=0.95, zorder=2)
    ax3.axvline(eta_star_v1, color=PAPER_PALETTE["CoVoI"], ls=":", lw=0.95, zorder=2)
    # Place CNLI label in open mid-left and v1 label in open upper-right (+0.62) well clear of legend!
    ax3.text(eta_star_cnli + 0.02, -1.60, f"$\\eta^*_{{\\mathrm{{CNLI}}}}={eta_star_cnli:.2f}$",
             ha="right", fontsize=5.4, color=PAPER_PALETTE["Congestion"])
    ax3.text(eta_star_v1 - 0.02, 0.62, f"$\\bar{{\\eta}}^*_{{\\mathrm{{v1}}}}={eta_star_v1:.2f}$",
             ha="left", fontsize=5.4, color=PAPER_PALETTE["CoVoI"])

    ax3.invert_xaxis()
    ax3.set_ylim(-3.55, 1.05)
    ax3.set_xlabel("Stage-2 Precision $\\eta_{\\mathrm{ovr}}$ (FPR$\\uparrow$ right)")
    ax3.set_ylabel("Stage-2 Switch $\\Delta_{\\mathrm{net}}^{\\mathrm{S2}}$")
    clean_axes(ax3, grid_axis="y")
    ax3.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=False, fontsize=5.1, handlelength=1.1, labelspacing=0.20)
    panel_letter(ax3, "c", x=-0.19, y=1.10)
    _tag(ax3, "Thm. 2 · Stage-2 Switch Reversal", x=0.0, y=1.10)

    return _audit_and_save(fig, spec, "fig4_efficiency_and_phase_en")


def make_figS2_adapt_and_oob(v2: Dict[str, Any]) -> Path:
    """Supplementary Fig S2 (156 mm): N_cal scaling & Theorem 2 OOB ROC."""
    spec = _apply_nature_en(placed_mm=156.0, height_mm=49.0, body_pt=7.2, tick_pt=6.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=spec.figsize, gridspec_kw={"wspace": 0.28})

    sc = v2["wp2_adaptive_granularity"]["ncal_scaling"]
    ns = [r["n_cal"] for r in sc["Cap=2/2"]]
    for cap_key, ls, cap_lbl in [("Cap=2/2", "-", "2/2"), ("Cap=1/3", "--", "1/3")]:
        rows = sc[cap_key]
        ax1.plot(ns, [r["mean_2d"] for r in rows], marker="s", ls=ls, color=PAPER_PALETTE["CC+MDP"],
                 lw=1.15, ms=3.2, alpha=0.85, label=(f"CoVoI (2D, {cap_lbl})"))
        ax1.plot(ns, [r["mean_1d"] for r in rows], marker="^", ls=ls, color=PAPER_PALETTE["JG+MDP"],
                 lw=1.15, ms=3.2, alpha=0.85, label=(f"CoVoI-Merged ({cap_lbl})"))
        ax1.plot(ns, [r["mean_adapt"] for r in rows], marker="o", ls=ls, color=PAPER_PALETTE["CoVoI"],
                 lw=1.75, ms=3.6, markeredgecolor="white", markeredgewidth=0.45,
                 label=(f"CoVoI-Adapt ({cap_lbl})"), zorder=4)
    ax1.set_xticks(ns)
    ax1.set_xlabel("Calibration Set Size $N_{\\mathrm{cal}}$")
    ax1.set_ylabel("4-Suite Mean Net Utility (Exact Drain)")
    ax1.set_ylim(3.55, 5.05)
    clean_axes(ax1, grid_axis="y")
    ax1.legend(loc="center left", ncol=2, frameon=False, fontsize=5.1, columnspacing=0.6, handlelength=1.15, labelspacing=0.22)
    panel_letter(ax1, "a", x=-0.14, y=1.08)
    _tag(ax1, "Calibration Size $N_{\\mathrm{cal}}$ Scaling", x=0.0, y=1.08)

    s28 = v2["wp3_thm2_oob_and_guard"]["summary_28"]
    roc = s28["roc_curves"]
    for rkey, lbl, col, ls, lw, zo in [
        ("thm2_oob_s2_to_s2", f"Thm.2 OOB_S2 -> S2 (AUC={s28['thm2_oob_s2_to_s2']['auroc']:.2f})", PAPER_PALETTE["CoVoI"], "-", 1.8, 4),
        ("thm2_oob_s2_to_jg", f"Thm.2 OOB_S2 -> JG (AUC={s28['thm2_oob_s2_to_jg']['auroc']:.2f})", PAPER_PALETTE["CC+MDP"], "-.", 1.4, 3),
        ("naive_oob_jg_to_jg", f"Naive OOB_JG -> JG (AUC={s28['naive_oob_jg_to_jg']['auroc']:.2f})", PAPER_PALETTE["JG+MDP"], "--", 1.25, 2),
    ]:
        pts = roc[rkey]
        ax2.plot([p["fpr"] for p in pts], [p["tpr"] for p in pts], ls=ls, color=col, lw=lw, label=lbl, zorder=zo)

    st = s28["static_to_jg"]
    st_fpr = st["FP"] / max(1, st["FP"] + st["TN"])
    st_tpr = st["TP"] / max(1, st["TP"] + st["FN"])
    ax2.scatter([st_fpr], [st_tpr], s=32, color=PAPER_PALETTE["Congestion"], marker="D", edgecolor="white", lw=0.6, zorder=5,
                label=f"Static Plug-in ({st['correct']}/28, BA={st['balanced_acc']*100:.1f}%)")
    ax2.plot([0, 1], [0, 1], color=GREY["dark"], ls=":", lw=0.8, alpha=0.7, zorder=1)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel("False Positive Rate (missed reversal)")
    ax2.set_ylabel("True Positive Rate (correct pass)")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower right", frameon=False, fontsize=5.1, handlelength=1.25, labelspacing=0.24)
    panel_letter(ax2, "b", x=-0.14, y=1.08)
    _tag(ax2, "Zero-Leakage Reversal ROC (28 Cells)", x=0.0, y=1.08)

    return _audit_and_save(fig, spec, "figS2_adapt_and_oob_en")


# ---------------------------------------------------------------------------
# English Main & Supplementary Tables
# ---------------------------------------------------------------------------


def write_tab1_capability() -> Path:
    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\caption{Capability comparison between prior work and \textbf{CoVoI}. Existing methods isolate either $\{\mathrm{ACT},\mathrm{ASK}\}$ clarification or $\{\mathrm{ACT},\mathrm{DEFER}\}$ queueing deferral, without jointly modeling two-way congestion coupling, post-clarification deferral lookahead, and periodic-drain Bellman pricing.}
\label{tab:capability_matrix}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Method / Reference} & \textbf{Action Space} & \textbf{Uncertainty Disent.} & \textbf{Post-ASK Lookahead} & \textbf{Queue Congestion Pricing} & \textbf{Expert Drift} \\
\midrule
Mozannar \& Sontag~\cite{mozannar2020consistent} & $\{\mathrm{ACT}, \mathrm{DEFER}\}$ & $\times$ & $\times$ & $\times$ (constant cost) & $\times$ \\
IntentSim~\cite{zhang2025intentsim} & $\{\mathrm{ACT}, \mathrm{ASK}\}$ & $\times$ (intent only) & $\times$ (no expert) & $\times$ (no queue) & $\times$ \\
NetVoI~\cite{dong2026aclvoi} & $\{\mathrm{ACT}, \mathrm{ASK}\}$ & $\times$ (latent $\theta$) & $\checkmark$ (ACT only) & $\times$ (no queue) & $\times$ \\
Montreuil et al.~\cite{montreuil2026aistats} & $\{\mathrm{ACT}, \mathrm{DEFER}_{1..E}\}$ & $\times$ & $\times$ & $\times$ (no backlog) & $\checkmark$ \\
Lykouris \& Weng~\cite{lykouris2024moderation} & $\{\mathrm{ACT}_{0,1}, \mathrm{DEFER}\}$ & $\times$ & $\times$ & $\checkmark$ (finite queue) & $\triangle$ (delayed) \\
KL-PBD+~\cite{saketos2026klpbd} & $\{\mathrm{ACT}, \mathrm{DEFER}\}$ & $\times$ (conf. bins) & $\times$ & $\checkmark$ (backward DP) & $\times$ (perfect) \\
\midrule
\textbf{CoVoI (Ours, 2-Call)} & \textbf{$\{\mathrm{ACT}, \mathrm{ASK}, \mathrm{DEFER}\}$} & \textbf{$\checkmark$ (missing / OOS)} & \textbf{$\checkmark$ (incl.\ S2 DEFER)} & \textbf{$\checkmark$ (periodic Bellman)} & \textbf{$\checkmark$ (disc.\ Beta)} \\
\bottomrule
\end{tabular}
\end{table*}
"""
    p = TABS_DIR / "tab1_capability_en.tex"
    p.write_text(tex, encoding="utf-8")
    return p


def _fmt_bold(v: float, best: float, tol: float = 1e-6, mark: str = "") -> str:
    s = f"{v:.3f}{mark}"
    return f"\\textbf{{{s}}}" if abs(v - best) <= tol else s


def write_tab2_public_domains(v2: Dict[str, Any], v3: Dict[str, Any]) -> Path:
    wp1 = v2["wp1_exact_drain_public"]
    mtd = wp1["mediq_setup_a"]
    cnli = wp1["contractnli_setup_a"]
    full12 = v3["covoi_full_public_12"]
    upper_rows = [
        ("Direct-ACT", "Direct-ACT"),
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
        ("SC-Naor (5C)", "Tri-VoI-L2D"),
    ]
    lower_rows = [
        ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
        ("\\textbf{CoVoI (Ours)}", "Tri-VoI-MDP (Deploy-Self)"),
        ("\\textbf{CoVoI-Full}", "__COVOI_FULL__"),
    ]
    all_rows = upper_rows + lower_rows
    cols_spec = [
        ("mediq_setup_a", mtd, "protocol_independent_clarify", "Cap=2, c=1.5"),
        ("mediq_setup_a", mtd, "protocol_independent_clarify", "Cap=1/3, c=1.5"),
        ("mediq_setup_a", mtd, "protocol_shared_handoff", "Cap=2, c=1.5"),
        ("mediq_setup_a", mtd, "protocol_shared_handoff", "Cap=1/3, c=1.5"),
        ("mediq_setup_a", mtd, "protocol_rework_charged", "Cap=2, c=1.5"),
        ("mediq_setup_a", mtd, "protocol_rework_charged", "Cap=1/3, c=1.5"),
        ("contractnli_setup_a", cnli, "protocol_independent_clarify", "Cap=2, c=1.5"),
        ("contractnli_setup_a", cnli, "protocol_independent_clarify", "Cap=1/3, c=1.5"),
        ("contractnli_setup_a", cnli, "protocol_shared_handoff", "Cap=2, c=1.5"),
        ("contractnli_setup_a", cnli, "protocol_shared_handoff", "Cap=1/3, c=1.5"),
        ("contractnli_setup_a", cnli, "protocol_rework_charged", "Cap=2, c=1.5"),
        ("contractnli_setup_a", cnli, "protocol_rework_charged", "Cap=1/3, c=1.5"),
    ]

    def _get_val(dkey: str, ds: Dict[str, Any], pk: str, reg: str, mk: str) -> float:
        if mk == "__COVOI_FULL__":
            return full12[dkey][pk][reg]["mean_utility"]
        return ds[pk][reg]["methods"][mk]["mean_utility"]

    col_bests = [
        max(_get_val(dkey, ds, pk, reg, mk) for _, mk in all_rows)
        for dkey, ds, pk, reg in cols_spec
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{6.6}{7.9}\selectfont",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Full 12-column public-domain results under \textbf{unified exact periodic-drain selective feedback} (Setup A: \texttt{Qwen3.5-35B-A3B} $\rightarrow$ real \texttt{DeepSeek-V3.2} specialist, $c_{\mathrm{ask}}=1.5$). All 8 Oracle-Free controllers share the identical completion clock $t_{\mathrm{ready}}^{\mathrm{exact}}=(\lfloor t/I\rfloor+\lceil(q+1)/C\rceil)I$. The midrule separates external competitive baselines (top) from our coupled framework, internal ablations, and integrated \texttt{CoVoI-Full} (\texttt{Adapt+Guard}, bottom). \textbf{I/II/III} denote Independent Clarify, Shared Handoff, and Rework-Charged protocols; $(C/I)$ is capacity/interval. Bold marks the best Oracle-Free score per column; $\dagger$ denotes $p_{\mathrm{Holm}}<0.05$ vs.\ \texttt{SC-Naor (5C)}.}",
        r"\label{tab:public_domains}",
        r"\begin{tabular}{@{}l|cccccc|cccccc|c@{}}",
        r"\toprule",
        r" & \multicolumn{6}{c|}{\textbf{Clinical: MediQ-Test-Disjoint ($N=180$)}} & \multicolumn{6}{c|}{\textbf{Legal: ContractNLI-Triage ($N=300$)}} & \textbf{Legal Tok.} \\",
        r"\textbf{Method (Oracle-Free)} & I(2/2) & I(1/3) & II(2/2) & II(1/3) & III(2/2) & III(1/3) & I(2/2) & I(1/3) & II(2/2) & II(1/3) & III(2/2) & III(1/3) & \textbf{Lazy/Tot} \\",
        r"\midrule",
    ]
    for grp_idx, grp in enumerate([upper_rows, lower_rows]):
        if grp_idx == 1:
            lines.append(r"\midrule")
        for disp, mk in grp:
            cells = []
            for c_idx, (dkey, ds, pk, reg) in enumerate(cols_spec):
                val = _get_val(dkey, ds, pk, reg, mk)
                mark = ""
                if mk == "Tri-VoI-MDP (Deploy-Self)":
                    hp = ds[pk][reg]["family_a_primary"]["vs_tri_voi_l2d"]["holm_p"]
                    if hp < 0.05:
                        mark = "$^{\\dagger}$"
                elif mk == "__COVOI_FULL__":
                    hp = full12[dkey][pk][reg]["vs_tri_voi_l2d_holm_p"]
                    if hp < 0.05:
                        mark = "$^{\\dagger}$"
                cells.append(_fmt_bold(val, col_bests[c_idx], mark=mark))
            if mk == "__COVOI_FULL__":
                cm_tok = full12["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]
            else:
                cm_tok = cnli["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"][mk]
            tok_str = f"{cm_tok['mean_generalist_tokens_lazy']:.0f}/{cm_tok['mean_total_system_tokens']:.0f}"
            lines.append(f"{disp} & " + " & ".join(cells) + f" & {tok_str} \\\\")

    ora_cells = [f"{ds[pk][reg]['methods']['Oracle']['mean_utility']:.3f}" for _, ds, pk, reg in cols_spec]
    ora_tok = cnli["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]["Oracle"]
    lines.append(r"\midrule")
    lines.append(f"Oracle-State Myopic & " + " & ".join(ora_cells) + f" & {ora_tok['mean_generalist_tokens_lazy']:.0f}/{ora_tok['mean_total_system_tokens']:.0f} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    p = TABS_DIR / "tab2_public_domains_en.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_tab3_mechanism_and_regret(attr: Dict[str, Any], v2: Dict[str, Any]) -> Path:
    sf_sev = [r for r in attr["part_b_single_factor_2c_self"] if r["regime"] == "Cap=1/3, c=1.5"]
    sf_specs = [
        ("NetVoI (Queue Ext.): +Naor $\\rightarrow$ +DP", "mdp_gain_acl_2c"),
        ("Joint-Greedy: +Naor $\\rightarrow$ +DP", "mdp_gain_jg_2c"),
        ("Cascade: +Naor $\\rightarrow$ +DP", "mdp_gain_cc_2c"),
        ("\\textbf{CoVoI Framework}: +Naor $\\rightarrow$ +DP", "mdp_gain_tri_2c"),
        ("End-to-End: SC-Naor (5C) $\\rightarrow$ CoVoI", "end_to_end_package_gain"),
    ]

    f96 = attr["part_f_summary_96_shared"]
    cells_24 = attr["part_e_matched_2c_self_attribution"]
    cn_p1 = v2["wp1_exact_drain_public"]["cnli_8cell_exact"]["Protocol_I"]["summary_4pool"]
    cn_p3 = v2["wp1_exact_drain_public"]["cnli_8cell_exact"]["Protocol_III"]["summary_4pool"]

    def _stats_24(pkey: str) -> Tuple[float, float]:
        vals_list, regs_list = [], []
        for r in cells_24:
            v = r["vals"]
            cand = [
                v["Calibrated-Cascade+MDP (2C-Self)"],
                v["Joint-Greedy+MDP (2C-Self)"],
                v[r["acl_2c_key"]],
                v["Tri-VoI-MDP (Deploy-Self)"],
            ]
            best = max(cand)
            cur = v[r["acl_2c_key"]] if pkey is None else v[pkey]
            vals_list.append(cur)
            regs_list.append(best - cur)
        return float(np.mean(vals_list)), float(max(regs_list))

    reg_rows = [
        ("NetVoI+DP", "ACL+FD+MDP (2C-S)", None, "NetVoI+DP"),
        ("Joint-Greedy+DP", "JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)", "Joint-Greedy+DP"),
        ("Cascade+DP", "CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)", "Cascade+DP"),
        ("\\textbf{CoVoI (Ours)}", "Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)", "CoVoI (2D)"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.1pt}",
        r"\caption{Controlled 12-suite mechanism attribution and empirical worst-case regret audit (matched \texttt{2-Call} shared-DP pool; Legal 8-cell sweeps use unified exact periodic-drain feedback; extended 7-policy pool with \texttt{CoVoI-Merged}, \texttt{CoVoI-Adapt}, and \texttt{CoVoI-Guard} in Supp.\ Table S4).}",
        r"\label{tab:mechanism_regret}",
        r"\begin{tabular}{@{}l|ccccc@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textbf{(A) Single-Factor High-Congestion DP Gain (12 Unique Suites, $\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$)}} \\",
        r"\textbf{Controlled Comparison} & \textbf{Pos.\ Suites} & \textbf{Min} & \textbf{Median} & \textbf{Mean} & \textbf{Max} \\",
        r"\midrule",
    ]
    for lbl, key in sf_specs:
        arr = np.array([r[key] for r in sf_sev], dtype=float)
        pos = int((arr > 0).sum())
        lines.append(
            f"{lbl} & {pos}/{len(arr)} & {arr.min():+.3f} & {float(np.median(arr)):+.3f} & "
            f"{arr.mean():+.3f} & {arr.max():+.3f} \\\\"
        )

    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textbf{(B) Cross-Regime Mean Utility and Empirical Worst-Case Regret (WR in parentheses; bold = best)}} \\",
        r"\textbf{Matched 2-Call Pool} & \textbf{24-Cell Mean (WR)} & \textbf{96-Cell Mean (WR)} & \textbf{96-Cell Wins} & \textbf{Legal P-I 8-Cell (WR)} & \textbf{Legal P-III 8-Cell (WR)} \\",
        r"\midrule",
    ])
    row_data = []
    for disp, k96, k24, kcn in reg_rows:
        m24, wr24 = _stats_24(k24)
        s96 = f96[k96]
        sp1, sp3 = cn_p1[kcn], cn_p3[kcn]
        row_data.append((disp, m24, wr24, s96["mean_util"], s96["worst_regret"], s96["wins"], sp1["mean_util"], sp1["worst_regret"], sp3["mean_util"], sp3["worst_regret"]))

    b_m24, b_wr24 = max(r[1] for r in row_data), min(r[2] for r in row_data)
    b_m96, b_wr96 = max(r[3] for r in row_data), min(r[4] for r in row_data)
    b_w96 = max(r[5] for r in row_data)
    b_p1m, b_p1w = max(r[6] for r in row_data), min(r[7] for r in row_data)
    b_p3m, b_p3w = max(r[8] for r in row_data), min(r[9] for r in row_data)

    def _fb(val: float, best: float, fmt: str = ".3f") -> str:
        s = format(val, fmt)
        return f"\\textbf{{{s}}}" if abs(val - best) <= 1e-6 else s

    for disp, m24, wr24, m96, wr96, w96, p1m, p1w, p3m, p3w in row_data:
        w96_s = f"\\textbf{{{w96}/96}}" if w96 == b_w96 else f"{w96}/96"
        lines.append(
            f"{disp} & {_fb(m24, b_m24)} ({_fb(wr24, b_wr24)}) & {_fb(m96, b_m96)} ({_fb(wr96, b_wr96)}) & "
            f"{w96_s} & {_fb(p1m, b_p1m)} ({_fb(p1w, b_p1w)}) & {_fb(p3m, b_p3m)} ({_fb(p3w, b_p3w)}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    p = TABS_DIR / "tab3_mechanism_regret_en.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_supp_tables(tv: Dict[str, Any], k2: Dict[str, Any], hard: Dict[str, Any], v2: Dict[str, Any], v3: Dict[str, Any]) -> None:
    # S1: Online truncation & 2-pool audit
    t4 = tv["theorem_4"]
    oa = t4["theorem4_online_approx_audit"]["regimes"]
    tp = t4["theorem4_two_pool_joint_vs_marginal"]
    s1 = [
        r"\begin{table}[h]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Theorem 1 online truncation ($H_{\mathrm{cap}}=25, Q_{\max}=22$ lazy-cache vs.\ exact full-horizon DP) and two-pool marginal vs.\ joint DP audit ($H=20$).}",
        r"\label{tab:supp_truncation}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Audit Comparison} & \textbf{Online/Marg.} & \textbf{Exact/Joint} & \textbf{Gap} & \textbf{Shadow MAE} & \textbf{Action Agree.} \\",
        r"\midrule",
    ]
    for rr in oa:
        s1.append(
            f"Single-pool truncation ({rr['regime']}) & {rr['online_mean_util']:.3f} & {rr['exact_mean_util']:.3f} & "
            f"{rr['util_diff_online_minus_exact']:+.4f} & {rr['mean_abs_shadow_err']:.4f} & {rr['same_state_action_agreement_pct']:.2f}\\% \\\\"
        )
    s1.append(
        f"Two-pool joint vs.\\ marg.\\ (pre-drift $V_0$) & {tp['marginal_policy_V0']:.4f} & {tp['joint_opt_V0']:.4f} & "
        f"{-tp['total_value_gap']:+.4f} & S:{tp['shadow_price_mean_abs_err_senior']:.3f}/J:{tp['shadow_price_mean_abs_err_junior']:.3f} & {tp['action_agreement_pct_grid']:.2f}\\% \\\\"
    )
    dj = tp["drifted_junior"]
    s1.append(
        f"Two-pool joint vs.\\ marg.\\ (drifted $p_J=0.60$) & {dj['marginal_policy_V0']:.4f} & {dj['joint_opt_V0']:.4f} & "
        f"{-dj['total_value_gap']:+.4f} & S:{dj['shadow_price_mean_abs_err_senior']:.3f}/J:{dj['shadow_price_mean_abs_err_junior']:.3f} & {dj['action_agreement_pct_grid']:.2f}\\% \\\\"
    )
    s1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_truncation_en.tex").write_text("\n".join(s1) + "\n", encoding="utf-8")

    # S3: 2x2 Ablation
    b1 = hard["b1_2x2_disentanglement"]["rows"]
    s3_keys = [
        "1D-SC (4C) + Naor",
        "1D-Merged (2C) + Naor",
        "1D-Merged (2C) + MDP",
        "2D-Disentangled (2C) + Naor",
        "2D-Disentangled (2C) + MDP",
    ]
    s3 = [
        r"\begin{table}[h]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Experiment B1: $2\times 2$ ablation of uncertainty representation (1D-SC / CoVoI-Merged / CoVoI-2D) $\times$ congestion pricing (+Naor / +DP). Bold marks summary-row optima.}",
        r"\label{tab:supp_2x2}",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"\textbf{Suite} & \textbf{Regime} & \textbf{1D-SC (Naor)} & \textbf{Merged (Naor)} & \textbf{CoVoI-Merged} & \textbf{CoVoI (Naor)} & \textbf{CoVoI (2D)} \\",
        r"\midrule",
    ]
    for r in b1:
        c = r["cells"]
        st = r["suite"].replace("_", r"\_")
        reg_disp = r["regime"].replace("Cap=2, c=1.5", "Cap=2/2").replace(", c=1.5", "")
        s3.append(
            f"{st} & {reg_disp} & {c['1D-SC (4C) + Naor']['mean_utility']:.3f} & "
            f"{c['1D-Merged (2C) + Naor']['mean_utility']:.3f} & {c['1D-Merged (2C) + MDP']['mean_utility']:.3f} & "
            f"{c['2D-Disentangled (2C) + Naor']['mean_utility']:.3f} & {c['2D-Disentangled (2C) + MDP']['mean_utility']:.3f} \\\\"
        )
    s3.append(r"\midrule")
    b1sum = hard["b1_2x2_disentanglement"]["summary"]
    for slbl, skey, reg_tag in [
        ("Cap=2/2 4-Suite Mean", "Cap=2, c=1.5", "2/2"),
        ("Cap=1/3 4-Suite Mean", "Cap=1/3, c=1.5", "1/3"),
        ("\\textbf{Overall 8-Cell Mean}", "Overall_8_Cell_Mean", "All"),
    ]:
        sd = b1sum[skey]
        best_v = max(sd[k] for k in s3_keys)
        row_cells = " & ".join(
            f"\\textbf{{{sd[k]:.3f}}}" if abs(sd[k] - best_v) <= 1e-6 else f"{sd[k]:.3f}"
            for k in s3_keys
        )
        s3.append(f"{slbl} & {reg_tag} & {row_cells} \\\\")
    s3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_2x2_ablation_en.tex").write_text("\n".join(s3) + "\n", encoding="utf-8")

    # S4: 7-policy extended pool
    wp3 = v2["wp3_thm2_oob_and_guard"]
    wp1 = v2["wp1_exact_drain_public"]
    g96 = v3["guard_96_congestion_gated"]
    pols = ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)", "CoVoI-Merged", "CoVoI-Adapt", "CoVoI-Guard"]
    pol_disp = {
        "NetVoI+DP": "NetVoI+DP",
        "Joint-Greedy+DP": "Joint-Greedy+DP",
        "Cascade+DP": "Cascade+DP",
        "CoVoI (2D)": "\\textbf{CoVoI (2D)}",
        "CoVoI-Merged": "CoVoI-Merged (2-Bucket)",
        "CoVoI-Adapt": "\\textbf{CoVoI-Adapt (OOF)}",
        "CoVoI-Guard": "\\textbf{CoVoI-Guard ($\\mu<1$)}",
    }
    s24, s96 = g96["summary_24_7pool"], g96["summary_96_7pool"]
    sp1 = wp1["cnli_8cell_exact"]["Protocol_I"]["summary_6pool"]
    sp3 = wp1["cnli_8cell_exact"]["Protocol_III"]["summary_6pool"]
    b24m, b24w = max(s24[p]["mean_util"] for p in pols), min(s24[p]["worst_regret"] for p in pols)
    b96m, b96w = max(s96[p]["mean_util"] for p in pols), min(s96[p]["worst_regret"] for p in pols)
    b96win = max(s96[p]["wins"] for p in pols)
    bp1m, bp1w = max(sp1[p]["mean_util"] for p in sp1), min(sp1[p]["worst_regret"] for p in sp1)
    bp3m, bp3w = max(sp3[p]["mean_util"] for p in sp3), min(sp3[p]["worst_regret"] for p in sp3)

    def _fb2(val: float, best: float) -> str:
        return f"\\textbf{{{val:.3f}}}" if abs(val - best) <= 1e-6 else f"{val:.3f}"

    sm = [
        r"\begin{table}[h]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Extended 7-policy comparison adding \texttt{CoVoI-Merged}, zero-leakage 5-fold OOF \texttt{CoVoI-Adapt}, and congestion-gated ($\mu<1$) \texttt{CoVoI-Guard} (empirical Worst Regret in parentheses). \texttt{CoVoI-Adapt} outperforms both fixed granularities across 24/96-cell and Legal 8-cell sweeps, while \texttt{CoVoI-Guard} achieves the highest 96-cell mean utility (3.503) and lowest mean regret (0.186); on ContractNLI no reversal alert triggers, so \texttt{CoVoI-Guard} equals \texttt{CoVoI (2D)} ($^{=}$).}",
        r"\label{tab:supp_merged_robust}",
        r"\begin{tabular}{@{}l|ccccc@{}}",
        r"\toprule",
        r"\textbf{7-Policy Extended Pool} & \textbf{24-Cell Mean (WR)} & \textbf{96-Cell Mean (WR)} & \textbf{96-Cell Wins} & \textbf{Legal P-I 8-Cell (WR)} & \textbf{Legal P-III 8-Cell (WR)} \\",
        r"\midrule",
    ]
    for p in pols:
        c24s = f"{_fb2(s24[p]['mean_util'], b24m)} ({_fb2(s24[p]['worst_regret'], b24w)})"
        c96s = f"{_fb2(s96[p]['mean_util'], b96m)} ({_fb2(s96[p]['worst_regret'], b96w)})"
        w96s = f"\\textbf{{{s96[p]['wins']}/96}}" if s96[p]["wins"] == b96win else f"{s96[p]['wins']}/96"
        if p in sp1:
            p1s = f"{_fb2(sp1[p]['mean_util'], bp1m)} ({_fb2(sp1[p]['worst_regret'], bp1w)})"
            p3s = f"{_fb2(sp3[p]['mean_util'], bp3m)} ({_fb2(sp3[p]['worst_regret'], bp3w)})"
        else:
            p1s = f"{sp1['CoVoI (2D)']['mean_util']:.3f} ({sp1['CoVoI (2D)']['worst_regret']:.3f})$^{{=}}$"
            p3s = f"{sp3['CoVoI (2D)']['mean_util']:.3f} ({sp3['CoVoI (2D)']['worst_regret']:.3f})$^{{=}}$"
        sm.append(f"{pol_disp[p]} & {c24s} & {c96s} & {w96s} & {p1s} & {p3s} \\\\")
    sm.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_merged_robust_en.tex").write_text("\n".join(sm) + "\n", encoding="utf-8")

    # S5: Physical queue & delay sensitivity
    b3_q = wp1["physical_queue_cap1_3_exact"]
    b3_s = wp1["feedback_sensitivity_8cells"]
    s4 = [
        r"\begin{table}[h]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Physical queueing metrics on both public domains under severe congestion ($\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$, unified exact periodic-drain feedback) and 4-suite $\times$ 2-capacity feedback-timing sensitivity (Exact Drain vs.\ Rate Approx.\ vs.\ Immediate).}",
        r"\label{tab:supp_queue}",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"\textbf{Domain} & \textbf{Method (Exact Drain)} & \textbf{Utility} & \textbf{Mean $\bar{Q}$} & \textbf{Wait} & \textbf{Ask\%} & \textbf{Mand.\ Miss\%} & \textbf{Q1+Q2 Def\%} \\",
        r"\midrule",
    ]
    for r in b3_q:
        s4.append(
            f"{r['domain']} & {r['method']} & {r['mean_utility']:.3f} & "
            f"{r['mean_queue_len']:.3f} & {r['mean_wait']:.2f} & {r['ask_rate_pct']:.1f}\\% & "
            f"{r['mandatory_miss_pct']:.1f}\\% & {r['unnec_q1q2_defer_pct']:.1f}\\% \\\\"
        )
    s4.extend([
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\textbf{Feedback-Timing Sensitivity (CoVoI: Exact / Rate / Immediate; KL-PBD+: Exact / Rate)}} \\",
    ])
    for r in b3_s:
        s4.append(
            f"{r['suite']} & {r['regime']} & "
            f"\\multicolumn{{6}}{{l}}{{CoVoI: {r['covoi_exact']:.3f} / {r['covoi_rate']:.3f} / {r['covoi_imm']:.3f} \\quad | \\quad KL-PBD+: {r['kl_exact']:.3f} / {r['kl_rate']:.3f}}} \\\\"
        )
    s4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_queue_delay_en.tex").write_text("\n".join(s4) + "\n", encoding="utf-8")

    # S6: 28-cell OOB & Guard audit
    c28 = wp3["cells_28"]
    s28 = wp3["summary_28"]
    st_jg = s28["static_to_jg"]
    nv_jg = s28["naive_oob_jg_to_jg"]
    ob_s2 = s28["thm2_oob_s2_to_s2"]
    ob_jg = s28["thm2_oob_s2_to_jg"]
    ob_ex = s28["thm2_oob_s2_to_s2_exact_drain"]
    g28 = s28["guard_28_summary"]
    s5 = [
        r"\begin{table}[h]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.2pt}",
        f"\\caption{{All 14 unique suites (28 severe-congestion cells, $\\mathrm{{Cap}}=1/3$) Theorem 2 zero-leakage OOB forward prediction and \\texttt{{CoVoI-Guard}} audit. Isolating the Stage-2 switch raises forward accuracy from static plug-in {st_jg['correct']}/28 (BA {st_jg['balanced_acc']*100:.1f}\\%) and naive OOB {nv_jg['correct']}/28 (AUC {nv_jg['auroc']:.3f}) to \\textbf{{{ob_s2['correct']}/28 ({ob_s2['acc']*100:.1f}\\%, BA {ob_s2['balanced_acc']*100:.1f}\\%, AUC {ob_s2['auroc']:.3f})}} on S2 and \\textbf{{{ob_jg['correct']}/28 (BA {ob_jg['balanced_acc']*100:.1f}\\%, AUC {ob_jg['auroc']:.3f})}} on end-to-end JG; \\texttt{{CoVoI-Guard}} triggers on {g28['triggered_n']}/28 cells, lifting mean utility from {g28['covoi_mean']:.3f} to {g28['guard_mean']:.3f} and cutting worst loss vs.\\ JG+DP from {g28['covoi_worst_loss_vs_jg']:+.3f} to {g28['guard_worst_loss_vs_jg']:+.3f}.}}",
        r"\label{tab:supp_prop5b_all}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Suite ($c_{\mathrm{ask}}$)} & $\Delta_{\mathrm{JG}}$ & $\Delta_{\mathrm{S2}}$ & $n_{\mathrm{cal}}$ & \textbf{$\widehat{\Delta}^{\mathrm{S2,OOB}}$} & \textbf{Match (S2/JG)} & \textbf{Guard} & \textbf{Guard $\Delta$} \\",
        r"\midrule",
    ]
    for r in c28:
        st = f"{r['suite']} ({r['c_ask']:.1f})".replace("_", r"\_")
        ok_s2 = "$\\checkmark$" if ((r["oob_s2_mean"] >= 0) == (r["delta_s2"] >= 0)) else "$\\star$"
        ok_jg = "$\\checkmark$" if ((r["oob_s2_mean"] >= 0) == (r["delta_jg"] >= 0)) else "$\\star$"
        trig_s = "S2-Off" if r["guard_trigger_constrained"] else "--"
        s5.append(
            f"{st} & {r['delta_jg']:+.3f} & {r['delta_s2']:+.3f} & {r['n_cal_flagged']} & "
            f"{r['oob_s2_mean']:+.3f} & {ok_s2} / {ok_jg} & {trig_s} & {r['guard_vs_covoi']:+.3f} \\\\"
        )
    s5.extend([
        r"\midrule",
        f"\\multicolumn{{8}}{{@{{}}p{{0.96\\textwidth}}}}{{\\textbf{{Summary (28 cells)}}: Static {st_jg['correct']}/28 (BA {st_jg['balanced_acc']*100:.1f}\\%, AUC {st_jg['auroc']:.3f}) $\\rightarrow$ Naive OOB\\_JG {nv_jg['correct']}/28 (BA {nv_jg['balanced_acc']*100:.1f}\\%, AUC {nv_jg['auroc']:.3f}) $\\rightarrow$ \\textbf{{Thm.\\ 2 OOB\\_S2: S2 {ob_s2['correct']}/28 (BA {ob_s2['balanced_acc']*100:.1f}\\%, AUC {ob_s2['auroc']:.3f}) / JG {ob_jg['correct']}/28 (BA {ob_jg['balanced_acc']*100:.1f}\\%, AUC {ob_jg['auroc']:.3f}) / Exact-Drain {ob_ex['correct']}/28 (AUC {ob_ex['auroc']:.3f})}}.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (TABS_DIR / "supp_tab_prop5b_all_en.tex").write_text("\n".join(s5) + "\n", encoding="utf-8")

    # S7: K=2 ablation
    k2_lines = [
        r"\begin{table}[h]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Exploratory lightweight $K=2$ multi-turn clarification ablation on \texttt{ContractNLI-Triage} (only $N_{\mathrm{cal},t2}=5$ second-turn calibration items; 16/300 test candidates; prior $p_{2,\mathrm{ovr}}=0.05$).}",
        r"\label{tab:supp_k2}",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        r"\textbf{Protocol} & \textbf{Regime} & \textbf{$K=1$ CoVoI} & \textbf{$K=2$ Greedy ($\Delta$ / Ask2\%)} & \textbf{$K=2$ VoI-Gated ($\Delta$ / Ask2\%)} \\",
        r"\midrule",
    ]
    for pname, pdisp in [("independent_clarify", "Protocol I"), ("rework_charged", "Protocol III")]:
        for reg, d in k2["protocols"][pname].items():
            k1u = d["K1"]["mean_utility"]
            k2g, k2v = d["K2_Greedy_ReAsk"], d["K2_VoI_Gated"]
            reg_d = reg.replace("Cap=2,", "Cap=2/2,")
            k2_lines.append(
                f"{pdisp} & {reg_d} & {k1u:.3f} & {k2g['mean_utility']:.3f} ({d['delta_greedy_vs_k1']:+.3f} / {k2g['ask2_rate_pct']:.1f}\\%) & "
                f"{k2v['mean_utility']:.3f} ({d['delta_voi_vs_k1']:+.3f} / {k2v['ask2_rate_pct']:.1f}\\%) \\\\"
            )
    k2_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_k2_en.tex").write_text("\n".join(k2_lines) + "\n", encoding="utf-8")


def main() -> None:
    attr = _load("attribution_and_dedup_audit.json")
    up = _load("deploy_self_canonical_upgrade.json")
    tv = _load("theory/theory_verification.json")
    k2 = _load("contractnli_k2_ablation.json")
    hard = _load_hardening()
    v2 = _load_v2()
    v3 = _load_v3()

    palette_report(PAPER_PALETTE, name="CoVoI Semantic Palette")
    f1 = make_fig1_teaser(v2, attr)
    f2 = make_fig2_theory(tv, hard, v3)
    f3 = make_fig3_public_domains(v2)
    f4 = make_fig4_efficiency_phase_fpr(up, v2, hard)
    fs1 = make_figS1_ablation_2x2(hard)
    fs2 = make_figS2_adapt_and_oob(v2)

    t1 = write_tab1_capability()
    t2 = write_tab2_public_domains(v2, v3)
    t3 = write_tab3_mechanism_and_regret(attr, v2)
    write_supp_tables(tv, k2, hard, v2, v3)

    print("Generated English figures:", [p.name for p in [f1, f2, f3, f4, fs1, fs2]])
    print("Generated English tables:", [p.name for p in [t1, t2, t3]] + ["supp_tab_{truncation,2x2_ablation,merged_robust,queue_delay,prop5b_all,k2}_en.tex"])


if __name__ == "__main__":
    main()
