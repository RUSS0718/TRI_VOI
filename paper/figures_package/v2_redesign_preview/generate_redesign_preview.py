# -*- coding: utf-8 -*-
"""Standalone Morandi-style visual redesign preview for CoVoI (IJCAI 2027).

Does NOT touch any file in paper/figs/, paper/tables/, or ijcai2027_main_*.tex.
Outputs exclusively into paper/figures_package/v2_redesign_preview/:
  - figures_en/  : Vector PDFs + 300dpi PNGs
  - svg_en/      : Editable SVGs (svg.fonttype='none', text preserved)
  - tables_preview/ : Polished Table 2 & Table 3 LaTeX + standalone preview PDF

Typography & Aesthetic Discipline:
  - Headline >= 12pt, panel labels >= 9pt, body/ticks/annotations >= 7pt
  - Single unified soft Morandi palette across all 6 figures
  - Clean white canvas, no unnecessary outer boxes, zero label overlap
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
PAPER_DIR = BASE_DIR / "paper"
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = Path(__file__).resolve().parent
FIGS_OUT = OUT_DIR / "figures_en"
SVG_OUT = OUT_DIR / "svg_en"
TABS_OUT = OUT_DIR / "tables_preview"

for d in (FIGS_OUT, SVG_OUT, TABS_OUT):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Single Paper-Wide Soft Morandi Semantic Palette (inspired by SteeM & AgentCollab)
# ---------------------------------------------------------------------------
MORANDI: Dict[str, str] = {
    "covoi": "#4A749F",         # Protagonist: Morandi Steel Blue
    "covoi_light": "#DCE7F2",   # Soft ice-blue tint
    "covoi_full": "#2B4C7E",    # Integrated protagonist: Deep Slate Indigo
    "rose": "#C46D76",          # Congestion / Reversal / Risk: Morandi Dusty Rose
    "rose_light": "#F6E4E6",    # Soft blush tint
    "sage": "#6FA391",          # Cascade+DP / Probe: Soft Sage Green
    "sage_light": "#E3F0EB",    # Soft sage tint
    "sand": "#C9A461",          # Joint-Greedy+DP: Warm Muted Sand
    "sand_light": "#F7F0E1",    # Soft cream tint
    "terra": "#B8846B",         # SC-Naor (5C): Muted Terracotta
    "lavender": "#8A82A8",      # NetVoI+DP: Soft Lavender
    "slate": "#7D8590",         # KL-PBD+: Neutral Slate Grey
    "silver": "#C4C9D0",        # Direct-ACT / neutral background bar
    "text": "#262B33",          # Crisp charcoal text (softer than pure black)
    "muted": "#5C6573",         # Secondary text
    "grid": "#E7EAF0",          # Very light gridlines
    "border": "#D0D7E2",        # Soft card border
}

_PDF_META = {"Creator": "covoi_morandi_redesign_preview", "Producer": "matplotlib", "CreationDate": None}


def _load(rel: str) -> Dict[str, Any]:
    return json.loads((RESULTS_DIR / rel).read_text(encoding="utf-8"))


def _load_paper_res(name: str) -> Dict[str, Any]:
    return json.loads((PAPER_DIR / "results" / name).read_text(encoding="utf-8"))


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#AEB7C4",
        "axes.linewidth": 0.65,
        "axes.labelsize": 7.8,
        "axes.titlesize": 9.2,
        "axes.labelcolor": MORANDI["text"],
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": MORANDI["text"],
        "ytick.color": MORANDI["text"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.fontsize": 7.1,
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


def _save_all(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIGS_OUT / f"{stem}.pdf"
    png_p = FIGS_OUT / f"{stem}.png"
    svg_p = SVG_OUT / f"{stem}.svg"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04, metadata=_PDF_META)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[Saved] {stem}.{{pdf,png,svg}}")


# ---------------------------------------------------------------------------
# Figure 1 (REDESIGNED): Headline-on-Top + 3-Panel Progressive Overview
# Size: 185 mm x 82 mm (comfortable IJCAI double-column with >=7pt/9pt/12pt)
# ---------------------------------------------------------------------------


def make_fig1_headline_3panel(tv: Dict[str, Any], v2: Dict[str, Any], v3: Dict[str, Any]) -> None:
    _setup_style()
    # Physical size in inches (~7.4 x 3.55 in -> cleanly scales to double-column while keeping >=7pt)
    fig = plt.figure(figsize=(7.6, 3.65))

    # Top Headline Banner (12pt bold news-headline finding)
    fig.text(
        0.50, 0.965,
        "The Value of Information Reverses Under Specialist Congestion",
        ha="center", va="top", fontsize=12.2, fontweight="bold", color=MORANDI["text"],
    )
    fig.text(
        0.50, 0.905,
        "Mild backlog: clarification relieves specialist queues   |   Severe backlog: false escalations starve mandatory cases",
        ha="center", va="top", fontsize=7.6, color=MORANDI["muted"],
    )

    # Subtle outer card containers for the 3 progressive columns (A, B, C)
    card_specs = [
        (0.015, 0.04, 0.305, 0.81, MORANDI["rose_light"], MORANDI["rose"], "A. Discovery: Congestion Reversal"),
        (0.338, 0.04, 0.335, 0.81, MORANDI["sage_light"], MORANDI["sage"], "B. CoVoI: 2-Call + Bellman Control"),
        (0.692, 0.04, 0.293, 0.81, MORANDI["covoi_light"], MORANDI["covoi"], "C. Result: Utility & Token Gains"),
    ]
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg_ax.axis("off")
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    for x0, y0, w, h, hfill, hcol, title in card_specs:
        # Card body
        bg_ax.add_patch(FancyBboxPatch(
            (x0, y0), w, h, boxstyle="round,pad=0.004,rounding_size=0.014",
            facecolor="white", edgecolor=MORANDI["border"], linewidth=0.8, zorder=1,
        ))
        # Card header strip
        hh = 0.088
        bg_ax.add_patch(FancyBboxPatch(
            (x0, y0 + h - hh), w, hh, boxstyle="round,pad=0.004,rounding_size=0.014",
            facecolor=hfill, edgecolor="none", zorder=2,
        ))
        bg_ax.text(
            x0 + w / 2.0, y0 + h - hh / 2.0, title,
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=MORANDI["text"], zorder=3,
        )

    # ---- Panel A: Minimalist 3-Regime Discovery Curve ----
    axA = fig.add_axes([0.068, 0.145, 0.235, 0.56], zorder=5)
    t1 = tv["theorem_1"]
    f2a = v3["fig2a_mild_rework"]
    qd = np.asarray(f2a["q_dense"], dtype=float)
    ys = np.asarray(f2a["evoi_cal_std_dense"], dtype=float)
    q1s, q2s = float(t1["q1_star"]), float(t1["q2_star"])

    axA.axvspan(0, q1s, color=MORANDI["covoi_light"], alpha=0.55, zorder=0)
    axA.axvspan(q1s, q2s, color=MORANDI["rose_light"], alpha=0.60, zorder=0)
    axA.axvspan(q2s, 14.2, color="#F3F4F6", alpha=0.75, zorder=0)
    axA.axhline(0, color=MORANDI["muted"], ls="--", lw=0.7, zorder=1)
    axA.axvline(q1s, color=MORANDI["covoi"], ls=":", lw=0.95, zorder=1)
    axA.plot(qd, ys, color=MORANDI["covoi_full"], lw=2.0, zorder=3)
    axA.fill_between(qd, 0, ys, where=(qd <= q1s), color=MORANDI["covoi"], alpha=0.14, zorder=2)
    axA.fill_between(qd, 0, ys, where=((qd >= q1s) & (qd <= q2s)), color=MORANDI["rose"], alpha=0.14, zorder=2)

    axA.text(q1s * 0.48, 3.65, "I. Relief\n(+slope)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=MORANDI["covoi_full"])
    axA.text((q1s + q2s) * 0.50, 3.65, "II. Reversal\n(-slope)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=MORANDI["rose"])
    axA.annotate(
        "Peak $Q_1^*$", xy=(q1s, 3.16), xytext=(q1s + 2.3, 2.35),
        fontsize=7.0, fontweight="bold", color=MORANDI["text"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["text"], lw=0.8),
    )
    axA.set_xlim(0, 14.2)
    axA.set_ylim(-0.2, 3.95)
    axA.set_xticks([0, 5, 10, 14])
    axA.set_yticks([0, 1, 2, 3])
    axA.set_xlabel("Specialist Queue $Q$", fontsize=7.5)
    axA.set_ylabel("EVOI(ASK; $Q$)", fontsize=7.5)
    _clean_ax(axA, grid_axis="y")

    # ---- Panel B: Clean Modular Method Flow (AgentCollab ref09 style) ----
    axB = fig.add_axes([0.345, 0.06, 0.320, 0.695], zorder=5)
    axB.axis("off")
    axB.set_xlim(0, 10)
    axB.set_ylim(0, 10)

    def _box(x, y, w, h, fc, ec, title, sub="", tsize=7.6, ssize=6.9, bold=True):
        axB.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.35",
            facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2,
        ))
        if sub:
            axB.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                     fontsize=tsize, fontweight=("bold" if bold else "normal"), color=MORANDI["text"], zorder=3)
            axB.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                     fontsize=ssize, color=MORANDI["muted"], zorder=3)
        else:
            axB.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                     fontsize=tsize, fontweight=("bold" if bold else "normal"), color=MORANDI["text"], zorder=3)

    def _arrow(x1, y1, x2, y2, col=MORANDI["muted"]):
        axB.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.2,head_width=2.6",
            color=col, linewidth=1.05, zorder=4,
        ))

    # Row 1: Ticket -> 2-Call Probe
    _box(0.25, 7.8, 2.35, 1.55, "#F3F4F6", MORANDI["border"], "Ticket $x_t$", "Queue $q$, $\\phi_t$", tsize=7.6, ssize=7.0)
    _box(3.30, 7.8, 6.40, 1.55, MORANDI["sage_light"], MORANDI["sage"], "1. 2-Call Disentangled Probe", "Missing $m_t$ vs. Out-of-Scope $o_t$", tsize=7.6, ssize=7.0)
    _arrow(2.72, 8.58, 3.18, 8.58, MORANDI["text"])

    # Row 2: Bellman Shadow Price
    _box(0.25, 5.15, 9.45, 1.75, MORANDI["covoi_light"], MORANDI["covoi"],
         "2. Periodic-Drain Bellman Pricing", "Shadow price $\\Delta V_r(\\phi',q)$  |  Lazy $\\mathcal{P}_{\\mathrm{act}}$ skip", tsize=7.6, ssize=7.0)
    _arrow(5.0, 7.68, 5.0, 7.03, MORANDI["sage"])

    # Row 3: 3 Action Exits
    _box(0.25, 2.45, 2.65, 1.75, "#F3F4F6", MORANDI["border"], "ACT", "Local answer", tsize=7.5, ssize=7.0)
    _box(3.35, 2.45, 3.30, 1.75, MORANDI["sand_light"], MORANDI["sand"], "ASK + S2", "Clear / OOS / No-Info", tsize=7.5, ssize=6.9)
    _box(7.10, 2.45, 2.60, 1.75, MORANDI["rose_light"], MORANDI["rose"], "DEFER", "Drain $C/I$", tsize=7.5, ssize=7.0)
    _arrow(1.6, 5.03, 1.6, 4.32, MORANDI["muted"])
    _arrow(5.0, 5.03, 5.0, 4.32, MORANDI["sand"])
    _arrow(8.4, 5.03, 8.4, 4.32, MORANDI["rose"])

    # Row 4: Zero-Leakage Adapt + Guard Footer Pill
    _box(0.25, 0.35, 9.45, 1.30, "#EEF2F7", MORANDI["covoi_full"],
         "3. Zero-Leakage CoVoI-Full: 5-Fold Adapt + OOB Guard ($\\mu<1$)", "", tsize=7.2, bold=True)
    _arrow(5.0, 2.33, 5.0, 1.77, MORANDI["covoi_full"])

    # ---- Panel C: Headline Gains (ContractNLI Cap=1/3, Exact Drain) ----
    axC = fig.add_axes([0.785, 0.145, 0.188, 0.56], zorder=5)
    wp1 = v2["wp1_exact_drain_public"]
    m = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["methods"]
    u_full = v3["covoi_full_public_12"]["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["mean_utility"]

    entries = [
        ("KL-PBD+", m["KL-PBD+ (Warm, 2C)"]["mean_utility"], MORANDI["rose"], False, False),
        ("NetVoI+DP", m["ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"]["mean_utility"], MORANDI["silver"], False, False),
        ("SC-Naor", m["Tri-VoI-L2D"]["mean_utility"], MORANDI["silver"], False, False),
        ("Cascade*", m["Calibrated-Cascade+MDP (2C-Self)"]["mean_utility"], MORANDI["sage_light"], False, True),
        ("CoVoI", m["Tri-VoI-MDP (Deploy-Self)"]["mean_utility"], MORANDI["covoi"], True, False),
        ("CoVoI-Full", u_full, MORANDI["covoi_full"], True, False),
    ]
    y = np.arange(len(entries))
    vals = [e[1] for e in entries]
    bars = axC.barh(y, vals, height=0.62, edgecolor="white", lw=0.45, zorder=2)
    for bar, (_, _, col, is_hero, is_abl) in zip(bars, entries):
        bar.set_facecolor(col)
        if is_abl:
            bar.set_edgecolor(MORANDI["sage"])
            bar.set_linewidth(0.8)
            bar.set_hatch("///")
        elif is_hero:
            bar.set_edgecolor("#1D3557")
            bar.set_linewidth(0.75)

    for idx, (lbl, v, _, is_hero, _) in enumerate(entries):
        axC.text(
            v + 0.08, idx, f"{v:.2f}", va="center", ha="left",
            fontsize=7.2, fontweight=("bold" if is_hero else "normal"),
            color=(MORANDI["covoi_full"] if is_hero else MORANDI["text"]),
        )
    axC.set_yticks(y)
    axC.set_yticklabels([e[0] for e in entries], fontsize=7.2)
    axC.get_yticklabels()[-1].set_fontweight("bold")
    axC.get_yticklabels()[-1].set_color(MORANDI["covoi_full"])
    axC.get_yticklabels()[-2].set_fontweight("bold")
    axC.get_yticklabels()[-2].set_color(MORANDI["covoi"])
    axC.set_xlim(0, 4.15)
    axC.set_xticks([0, 1, 2, 3, 4])
    axC.set_xlabel("ContractNLI Utility (1/3)", fontsize=7.4)
    _clean_ax(axC, grid_axis="x")
    # Clean callout pill
    axC.text(
        0.97, 0.06, "-66% Tokens\nvs. SC-Naor", transform=axC.transAxes,
        ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=MORANDI["covoi_full"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=MORANDI["covoi_light"], edgecolor=MORANDI["covoi"], lw=0.65),
    )

    _save_all(fig, "fig1_headline_redesign_en")


# ---------------------------------------------------------------------------
# Figure 2 (REDESIGNED): Theory Verification (Morandi + >=7pt)
# ---------------------------------------------------------------------------


def make_fig2_theory_redesign(tv: Dict[str, Any], hard: Dict[str, Any], v3: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.8, 2.55), gridspec_kw={"wspace": 0.32})

    # Panel a
    t1 = tv["theorem_1"]
    th = hard["theory_fig2_verification"]
    f2a = v3["fig2a_mild_rework"]
    q_int = np.asarray(t1["q_int"], dtype=float)
    q_dense = np.asarray(f2a["q_dense"], dtype=float)
    q1s, q2s, q1_rw = float(t1["q1_star"]), float(t1["q2_star"]), float(f2a["q1_rw_mild"])

    ax1.axvspan(0, q1s, color=MORANDI["covoi_light"], alpha=0.45, zorder=0)
    ax1.axvspan(q1s, q2s, color=MORANDI["sand_light"], alpha=0.55, zorder=0)
    ax1.axvspan(q2s, 14.3, color="#F3F4F6", alpha=0.65, zorder=0)
    ax1.axhline(0, color=MORANDI["muted"], ls="--", lw=0.65, zorder=1)
    ax1.axvline(q1s, color=MORANDI["covoi"], ls=":", lw=0.9, zorder=1)
    ax1.axvline(q1_rw, color=MORANDI["rose"], ls=":", lw=0.9, zorder=1)
    ax1.axvline(q2s, color=MORANDI["slate"], ls=":", lw=0.85, zorder=1)

    ax1.plot(q_dense, f2a["evoi_cal_std_dense"], "-", color=MORANDI["covoi_full"], lw=1.5, zorder=3)
    ax1.plot(q_int, t1["evoi_cal_std"], "o", color=MORANDI["covoi_full"], ms=3.2, mec="white", mew=0.4, label="Closed-form EVOI", zorder=3)
    ax1.errorbar(q_int, th["matched_mc_mean"], yerr=th["matched_mc_se"], fmt="s", ls="--",
                 color=MORANDI["sage"], ms=2.8, lw=1.0, capsize=1.6, mec="white", mew=0.35, label="200-seed MC", zorder=4)
    ax1.plot(q_dense, f2a["evoi_cal_rework_mild_dense"], "-.", color=MORANDI["rose"], lw=1.35, zorder=3)
    ax1.plot(q_int, f2a["evoi_cal_rework_mild_int"], "^", color=MORANDI["rose"], ms=3.2, mec="white", mew=0.4, label="Rework ($\\Delta_{\\mathrm{rw}}=2$)", zorder=3)

    ax1.text(2.4, 5.75, "I", ha="center", va="top", fontsize=7.6, fontweight="bold", color=MORANDI["covoi_full"])
    ax1.text(9.0, 5.75, "II", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#967432")
    ax1.text(13.6, 5.75, "III", ha="center", va="top", fontsize=7.6, fontweight="bold", color=MORANDI["muted"])
    ax1.set_xlim(-0.3, 14.4)
    ax1.set_ylim(-0.45, 6.1)
    ax1.set_xlabel("Specialist Queue $Q$")
    ax1.set_ylabel("EVOI(ASK; $Q$)")
    _clean_ax(ax1, "y")
    ax1.legend(loc="upper right", bbox_to_anchor=(1.02, 0.90), fontsize=7.0, handlelength=1.2, labelspacing=0.22)
    ax1.set_title("a   3-Regime EVOI & Rework Shift", loc="left", fontsize=9.2, fontweight="bold", pad=6)

    # Panel b
    t4 = tv["theorem_4"]
    tb = v3["thm1_exact_bounds"]
    shs = th["shadow_phase1_q0_to_q46"]
    qs = np.arange(len(shs))
    q_zero = int(th["first_zero_q"])
    ax2.axvspan(-0.8, 1.5, color=MORANDI["rose_light"], alpha=0.70, zorder=0)
    ax2.plot(qs, shs, "-", color=MORANDI["covoi_full"], lw=1.6, label=r"$\Delta V_{25}(1,q)$", zorder=3)
    ax2.fill_between(qs, 0, shs, color=MORANDI["covoi"], alpha=0.10, zorder=2)
    ax2.scatter([1], [t4["subcap_phase1_q1"]], color=MORANDI["rose"], s=34, edgecolors="white", lw=0.7, zorder=5)
    ax2.scatter([q_zero], [0.0], color=MORANDI["text"], s=24, marker="D", edgecolors="white", lw=0.5, zorder=5)
    ax2.axvline(q_zero, color=MORANDI["slate"], ls=":", lw=0.9, zorder=1)
    ax2.annotate(
        f"Sub-cap > 0\n$q=1$: {t4['subcap_phase1_q1']:.3f}",
        xy=(1.3, t4["subcap_phase1_q1"]), xytext=(6.5, 1.05),
        fontsize=7.0, fontweight="bold", color=MORANDI["rose"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["rose"], lw=0.75),
    )
    ax2.text(q_zero - 1.0, 0.45, f"$q={q_zero}$", ha="right", fontsize=7.2, fontweight="bold", color=MORANDI["text"])
    ax2.text(
        0.97, 0.96,
        f"Tight bound: {tb['tight_drain_bound']:.1f}\nSuff. bound: {tb['period_free_sufficient_bound']:.1f}",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.0, color=MORANDI["muted"], linespacing=1.35,
    )
    ax2.set_xlim(-1.2, 47.0)
    ax2.set_ylim(-0.2, 5.45)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.set_xlabel("Queue $q$ (Drain $2/2$)")
    ax2.set_ylabel(r"Shadow Price $\Delta V_{25}$")
    _clean_ax(ax2, "y")
    ax2.set_title("b   Periodic-Drain Shadow Price", loc="left", fontsize=9.2, fontweight="bold", pad=6)

    # Panel c
    t3_rows = tv["theorem_3"]["stream_mu_rows"]
    mus = [r["mu"] for r in t3_rows]
    x = np.arange(len(mus))
    w = 0.26
    ax3.bar(x - w, [r["l2d_mean_q"] for r in t3_rows], width=w, color=MORANDI["rose"], alpha=0.80, edgecolor="white", lw=0.45, label="Defer-Only", zorder=2)
    ax3.bar(x, [r["tri_mean_q"] for r in t3_rows], width=w, color=MORANDI["silver"], edgecolor="white", lw=0.45, label="SC-Naor", zorder=2)
    ax3.bar(x + w, [r["mdp_mean_q"] for r in t3_rows], width=w, color=MORANDI["covoi_full"], edgecolor="white", lw=0.45, label="CoVoI", zorder=3)
    for idx, r in enumerate(t3_rows):
        if idx >= 2:
            ax3.text(idx + w + 0.05, r["mdp_mean_q"] + 0.22, f"U={r['mdp_util']:.2f}", ha="center", va="bottom",
                     fontsize=7.0, fontweight="bold", color=MORANDI["covoi_full"])
            ax3.text(idx - w - 0.05, r["l2d_mean_q"] + 0.22, f"U={r['l2d_util']:.2f}", ha="center", va="bottom",
                     fontsize=7.0, color=MORANDI["rose"])
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{m}" for m in mus])
    ax3.set_ylim(0, 9.8)
    ax3.set_xlabel("Service Rate $\\mu = C/I$")
    ax3.set_ylabel("Mean Backlog $\\bar{Q}$")
    _clean_ax(ax3, "y")
    ax3.legend(loc="upper left", fontsize=7.0, handlelength=1.1, labelspacing=0.22)
    ax3.set_title("c   Queue Relief Under Tight $\\mu$", loc="left", fontsize=9.2, fontweight="bold", pad=6)

    _save_all(fig, "fig2_theory_redesign_en")


# ---------------------------------------------------------------------------
# Figure 3 (REDESIGNED): Dual Public Domains (Morandi + CoVoI-Full highlight)
# ---------------------------------------------------------------------------


def make_fig3_public_redesign(v2: Dict[str, Any], v3: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.55), gridspec_kw={"wspace": 0.16})

    wp1 = v2["wp1_exact_drain_public"]
    f12 = v3["covoi_full_public_12"]
    groups = [
        ("P-I\n2/2", "protocol_independent_clarify", "Cap=2, c=1.5"),
        ("P-I\n1/3", "protocol_independent_clarify", "Cap=1/3, c=1.5"),
        ("P-II\n2/2", "protocol_shared_handoff", "Cap=2, c=1.5"),
        ("P-II\n1/3", "protocol_shared_handoff", "Cap=1/3, c=1.5"),
        ("P-III\n2/2", "protocol_rework_charged", "Cap=2, c=1.5"),
        ("P-III\n1/3", "protocol_rework_charged", "Cap=1/3, c=1.5"),
    ]
    methods = [
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)", MORANDI["rose"], False),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", MORANDI["silver"], False),
        ("SC-Naor (5C)", "Tri-VoI-L2D", MORANDI["sand"], False),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)", MORANDI["sage"], False),
        ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", MORANDI["covoi"], True),
        ("CoVoI-Full", "__FULL__", MORANDI["covoi_full"], True),
    ]

    for ax_i, (ax, dkey, title, ylim) in enumerate([
        (ax1, "mediq_setup_a", "a   Clinical: MediQ-Test-Disjoint (N=180)", (2.2, 5.25)),
        (ax2, "contractnli_setup_a", "b   Legal: ContractNLI-Triage (N=300)", (0.0, 5.65)),
    ]):
        data = wp1[dkey]
        ax.axvspan(-0.48, 1.48, color="#F6F7FA", zorder=0)
        ax.axvspan(3.52, 5.48, color="#F6F7FA", zorder=0)
        x = np.arange(len(groups))
        w = 0.132
        for idx, (disp, mk, col, is_hero) in enumerate(methods):
            vals = [
                (f12[dkey][pk][reg]["mean_utility"] if mk == "__FULL__" else data[pk][reg]["methods"][mk]["mean_utility"])
                for _, pk, reg in groups
            ]
            off = (idx - (len(methods) - 1) / 2.0) * w
            ax.bar(
                x + off, vals, width=w * 0.90, color=col,
                edgecolor=("#1D3557" if disp == "CoVoI-Full" else "white"),
                linewidth=(0.6 if disp == "CoVoI-Full" else 0.35),
                label=(disp if ax_i == 0 else None), zorder=(3 if is_hero else 2),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=7.2)
        ax.set_ylim(*ylim)
        if ax_i == 0:
            ax.set_ylabel("Mean Net Utility ($c_{\\mathrm{ask}}=1.5$)")
        _clean_ax(ax, "y")
        ax.set_title(title, loc="left", fontsize=9.1, fontweight="bold", pad=6)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.07),
               ncol=6, frameon=False, fontsize=7.2, columnspacing=1.0, handlelength=1.15)
    _save_all(fig, "fig3_public_domains_redesign_en")


# ---------------------------------------------------------------------------
# Figure 4 (REDESIGNED): Panel a = 2D Pareto Frontier (ref11 style!)
#                        Panel b = c_ask Sweep, Panel c = Stage-2 Switch FPR
# ---------------------------------------------------------------------------


def make_fig4_pareto_phase_fpr_redesign(v2: Dict[str, Any], hard: Dict[str, Any], v3: Dict[str, Any]) -> None:
    _setup_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.8, 2.60), gridspec_kw={"wspace": 0.33})

    wp1 = v2["wp1_exact_drain_public"]
    cn_13 = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["methods"]
    cn_22 = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]
    full_13 = v3["covoi_full_public_12"]["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]
    full_22 = v3["covoi_full_public_12"]["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]
    base_tok = cn_22["Tri-VoI-L2D"]["mean_generalist_tokens_lazy"]  # 4046

    # Panel a: 2D Pareto Frontier (Token Speedup vs High-Congestion Legal Utility, ref11 style!)
    pts = [
        ("SC-Naor", base_tok / cn_22["Tri-VoI-L2D"]["mean_generalist_tokens_lazy"], cn_13["Tri-VoI-L2D"]["mean_utility"], "o", MORANDI["terra"], 42, (6, -10)),
        ("NetVoI+DP", base_tok / cn_22["ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"]["mean_generalist_tokens_lazy"], cn_13["ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"]["mean_utility"], "D", MORANDI["lavender"], 38, (5, -10)),
        ("KL-PBD+", base_tok / cn_22["KL-PBD+ (Warm, 2C)"]["mean_generalist_tokens_lazy"], cn_13["KL-PBD+ (Warm, 2C)"]["mean_utility"], "s", MORANDI["rose"], 40, (6, 4)),
        ("Cascade+DP", base_tok / cn_22["Calibrated-Cascade+MDP (2C-Self)"]["mean_generalist_tokens_lazy"], cn_13["Calibrated-Cascade+MDP (2C-Self)"]["mean_utility"], "^", MORANDI["sage"], 44, (-28, 7)),
        ("JG+DP", base_tok / cn_22["Joint-Greedy+MDP (2C-Self)"]["mean_generalist_tokens_lazy"], cn_13["Joint-Greedy+MDP (2C-Self)"]["mean_utility"], "v", MORANDI["sand"], 44, (-2, -13)),
        ("CoVoI", base_tok / cn_22["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_lazy"], cn_13["Tri-VoI-MDP (Deploy-Self)"]["mean_utility"], "*", MORANDI["covoi"], 115, (-24, -13)),
        ("CoVoI-Full", base_tok / full_22["mean_generalist_tokens_lazy"], full_13["mean_utility"], "*", MORANDI["covoi_full"], 135, (-44, 6)),
    ]
    # Pareto frontier line (non-dominated upper envelope: CoVoI-Full -> JG+DP)
    pareto_x = [base_tok / full_22["mean_generalist_tokens_lazy"], base_tok / cn_22["Joint-Greedy+MDP (2C-Self)"]["mean_generalist_tokens_lazy"]]
    pareto_y = [full_13["mean_utility"], cn_13["Joint-Greedy+MDP (2C-Self)"]["mean_utility"]]
    ax1.plot(pareto_x, pareto_y, "--", color=MORANDI["text"], lw=1.1, label="Pareto frontier", zorder=2)

    for lbl, sx, uy, mk, col, sz, (dx, dy) in pts:
        is_hero = "CoVoI" in lbl
        ax1.scatter([sx], [uy], marker=mk, s=sz, color=col, edgecolors=("#1D3557" if is_hero else "white"),
                    linewidths=(0.7 if is_hero else 0.55), zorder=(5 if is_hero else 4))
        ax1.annotate(
            lbl, xy=(sx, uy), xytext=(dx, dy), textcoords="offset points",
            fontsize=(7.2 if is_hero else 7.0), fontweight=("bold" if is_hero else "normal"),
            color=(MORANDI["covoi_full"] if is_hero else MORANDI["text"]),
        )
    ax1.annotate(
        "Better", xy=(3.32, 3.48), xytext=(2.58, 3.05),
        fontsize=7.2, fontweight="bold", color=MORANDI["covoi_full"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_full"], lw=1.0),
    )
    ax1.set_xlim(0.85, 3.45)
    ax1.set_ylim(0.75, 3.68)
    ax1.set_xlabel("Token Speedup vs. SC-Naor ($\\times$)")
    ax1.set_ylabel("Legal Utility (Cap=1/3)")
    _clean_ax(ax1, "both")
    ax1.legend(loc="lower left", fontsize=7.0, handlelength=1.4)
    ax1.set_title("a   Pareto Frontier (Utility vs. Cost)", loc="left", fontsize=9.1, fontweight="bold", pad=6)

    # Panel b: c_ask sweep
    cells = wp1["cnli_8cell_exact"]["Protocol_I"]["cells"]
    series = [
        ("CoVoI", "CoVoI (2D)", MORANDI["covoi_full"], "o", 1.9, 4),
        ("Cascade+DP", "Cascade+DP", MORANDI["sage"], "s", 1.25, 3),
        ("JG+DP", "Joint-Greedy+DP", MORANDI["sand"], "^", 1.25, 2),
        ("KL-PBD+", "KL-PBD+", MORANDI["rose"], "x", 1.15, 2),
    ]
    for cap_reg, ls in [("Cap=2/2", "-"), ("Cap=1/3", "--")]:
        sub = sorted([c for c in cells if c["cap_regime"] == cap_reg], key=lambda z: z["c_ask"])
        cs = [c["c_ask"] for c in sub]
        for disp, k, col, mk, lw, zo in series:
            ys = [c[k] for c in sub]
            kw = dict(markeredgewidth=0.45, markeredgecolor="white") if mk != "x" else dict(markeredgewidth=1.0)
            ax2.plot(cs, ys, marker=mk, ls=ls, color=col, lw=lw, ms=3.8, zorder=zo,
                     label=(disp if cap_reg == "Cap=2/2" else None), **kw)
    ax2.annotate(
        "Auto backoff", xy=(4.5, 4.38), xytext=(2.1, 5.05),
        fontsize=7.0, fontweight="bold", color=MORANDI["covoi_full"],
        arrowprops=dict(arrowstyle="->", color=MORANDI["covoi_full"], lw=0.8),
    )
    ax2.set_ylim(-0.25, 5.75)
    ax2.set_xticks([0.5, 1.5, 3.0, 4.5])
    ax2.set_xlabel("$c_{\\mathrm{ask}}$ (solid 2/2, dashed 1/3)")
    ax2.set_ylabel("Mean Net Utility")
    _clean_ax(ax2, "y")
    ax2.legend(loc="lower left", ncol=2, fontsize=7.0, columnspacing=0.6, handlelength=1.1, labelspacing=0.2)
    ax2.set_title("b   Clarification Cost Sweep", loc="left", fontsize=9.1, fontweight="bold", pad=6)

    # Panel c: Theorem 2 Counterfactual Stage-2 Switch
    iv = hard["b2_prop5b_audit_and_intervention"]["intervention_curves"]
    c13 = iv["ContractNLI (Q3.5->DS, Cap=1/3)"]
    c2 = iv["ContractNLI (Q3.5->DS, Cap=2)"]
    v1_13 = iv["v1-Clean (Q3.5, Cap=1/3)"]

    ax3.axhspan(0.0, 1.05, color=MORANDI["covoi_light"], alpha=0.40, zorder=0)
    ax3.axhspan(-3.55, 0.0, color=MORANDI["rose_light"], alpha=0.40, zorder=0)
    ax3.axhline(0, color=MORANDI["text"], ls="--", lw=0.8, zorder=1)
    ax3.plot([r["realized_eta_ovr"] for r in c13], [r["delta_u_stage2_switch"] for r in c13], "o-",
             color=MORANDI["rose"], lw=1.6, ms=3.8, mec="white", mew=0.45, label="CNLI (1/3)", zorder=4)
    ax3.plot([r["realized_eta_ovr"] for r in c2], [r["delta_u_stage2_switch"] for r in c2], "s--",
             color=MORANDI["sage"], lw=1.35, ms=3.5, mec="white", mew=0.4, label="CNLI (2/2)", zorder=3)
    ax3.plot([r["realized_eta_ovr"] for r in v1_13], [r["delta_u_stage2_switch"] for r in v1_13], "^-.",
             color=MORANDI["covoi_full"], lw=1.45, ms=3.8, mec="white", mew=0.45, label="v1 (1/3)", zorder=3)

    eta_cnli = c13[1]["theo_eta_star"]
    eta_v1 = v1_13[3]["local_eta_star_mean"]
    ax3.axvline(eta_cnli, color=MORANDI["rose"], ls=":", lw=1.0, zorder=2)
    ax3.axvline(eta_v1, color=MORANDI["covoi_full"], ls=":", lw=1.0, zorder=2)
    ax3.text(eta_cnli + 0.02, -1.65, f"$\\eta^*_{{\\mathrm{{CNLI}}}}={eta_cnli:.2f}$", ha="right", fontsize=7.0, fontweight="bold", color=MORANDI["rose"])
    ax3.text(eta_v1 - 0.02, 0.62, f"$\\bar{{\\eta}}^*_{{\\mathrm{{v1}}}}={eta_v1:.2f}$", ha="left", fontsize=7.0, fontweight="bold", color=MORANDI["covoi_full"])

    ax3.invert_xaxis()
    ax3.set_ylim(-3.55, 1.05)
    ax3.set_xlabel("Stage-2 Precision $\\eta_{\\mathrm{ovr}}$")
    ax3.set_ylabel("Stage-2 Switch $\\Delta_{\\mathrm{net}}^{\\mathrm{S2}}$")
    _clean_ax(ax3, "y")
    ax3.legend(loc="lower left", fontsize=7.0, handlelength=1.15, labelspacing=0.22)
    ax3.set_title("c   Controlled Stage-2 Reversal", loc="left", fontsize=9.1, fontweight="bold", pad=6)

    _save_all(fig, "fig4_pareto_phase_fpr_redesign_en")


# ---------------------------------------------------------------------------
# Supplementary Figures S1 & S2 (REDESIGNED)
# ---------------------------------------------------------------------------


def make_figS1_S2_redesign(hard: Dict[str, Any], v2: Dict[str, Any]) -> None:
    _setup_style()

    # Fig S1: 2x2 Ablation
    fig, ax = plt.subplots(1, 1, figsize=(5.8, 2.45))
    b1s = hard["b1_2x2_disentanglement"]["summary"]
    s2, s13 = b1s["Cap=2, c=1.5"], b1s["Cap=1/3, c=1.5"]
    cats = [
        ("1D-SC\n(Naor)", "1D-SC (4C) + Naor"),
        ("Merged\n(Naor)", "1D-Merged (2C) + Naor"),
        ("CoVoI-Merged\n(2-Bucket+DP)", "1D-Merged (2C) + MDP"),
        ("CoVoI\n(Naor)", "2D-Disentangled (2C) + Naor"),
        ("CoVoI\n(2D+DP)", "2D-Disentangled (2C) + MDP"),
    ]
    x = np.arange(len(cats))
    w = 0.34
    v22 = [s2[k] for _, k in cats]
    v13 = [s13[k] for _, k in cats]
    b1 = ax.bar(x - w / 2, v22, width=w, color=MORANDI["covoi"], edgecolor="white", lw=0.5, label="Ample Capacity (Cap = 2/2)", zorder=2)
    b2 = ax.bar(x + w / 2, v13, width=w, color=MORANDI["rose"], edgecolor="white", lw=0.5, label="Severe Congestion (Cap = 1/3)", zorder=2)
    b1[-1].set_facecolor(MORANDI["covoi_full"])
    for ba, va in zip(b1, v22):
        ax.text(ba.get_x() + ba.get_width() / 2, va + 0.10, f"{va:.2f}", ha="center", va="bottom",
                fontsize=7.2, fontweight=("bold" if abs(va - max(v22)) < 1e-6 else "normal"), color=MORANDI["covoi_full"])
    for bb, vb in zip(b2, v13):
        ax.text(bb.get_x() + bb.get_width() / 2, vb + 0.10, f"{vb:.2f}", ha="center", va="bottom",
                fontsize=7.2, fontweight=("bold" if abs(vb - max(v13)) < 1e-6 else "normal"), color=MORANDI["rose"])
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.4)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("4-Suite Mean Utility")
    _clean_ax(ax, "y")
    ax.legend(loc="upper left", ncol=2, fontsize=7.4)
    ax.set_title("2x2 Disentanglement x Bellman Pricing Ablation", loc="left", fontsize=9.4, fontweight="bold", pad=8)
    _save_all(fig, "figS1_ablation_redesign_en")

    # Fig S2: N_cal Scaling & OOB ROC
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65), gridspec_kw={"wspace": 0.28})
    sc = v2["wp2_adaptive_granularity"]["ncal_scaling"]
    ns = [r["n_cal"] for r in sc["Cap=2/2"]]
    for ck, ls, cl in [("Cap=2/2", "-", "2/2"), ("Cap=1/3", "--", "1/3")]:
        rows = sc[ck]
        ax1.plot(ns, [r["mean_2d"] for r in rows], "s", ls=ls, color=MORANDI["sage"], lw=1.25, ms=3.8, label=f"2D ({cl})")
        ax1.plot(ns, [r["mean_1d"] for r in rows], "^", ls=ls, color=MORANDI["sand"], lw=1.25, ms=3.8, label=f"Merged ({cl})")
        ax1.plot(ns, [r["mean_adapt"] for r in rows], "o", ls=ls, color=MORANDI["covoi_full"], lw=1.9, ms=4.2, mec="white", mew=0.45, label=f"Adapt ({cl})", zorder=4)
    ax1.set_xticks(ns)
    ax1.set_xlabel("Calibration Set Size $N_{\\mathrm{cal}}$")
    ax1.set_ylabel("4-Suite Mean Utility")
    ax1.set_ylim(3.55, 5.05)
    _clean_ax(ax1, "y")
    ax1.legend(loc="center left", ncol=2, fontsize=7.0, columnspacing=0.6, handlelength=1.2, labelspacing=0.24)
    ax1.set_title("a   Calibration Size $N_{\\mathrm{cal}}$ Scaling", loc="left", fontsize=9.2, fontweight="bold", pad=6)

    s28 = v2["wp3_thm2_oob_and_guard"]["summary_28"]
    roc = s28["roc_curves"]
    for rk, lbl, col, ls, lw, zo in [
        ("thm2_oob_s2_to_s2", f"Thm.2 OOB -> S2 ({s28['thm2_oob_s2_to_s2']['auroc']:.2f})", MORANDI["covoi_full"], "-", 1.9, 4),
        ("thm2_oob_s2_to_jg", f"Thm.2 OOB -> JG ({s28['thm2_oob_s2_to_jg']['auroc']:.2f})", MORANDI["sage"], "-.", 1.5, 3),
        ("naive_oob_jg_to_jg", f"Naive OOB -> JG ({s28['naive_oob_jg_to_jg']['auroc']:.2f})", MORANDI["sand"], "--", 1.3, 2),
    ]:
        pts_r = roc[rk]
        ax2.plot([p["fpr"] for p in pts_r], [p["tpr"] for p in pts_r], ls=ls, color=col, lw=lw, label=lbl, zorder=zo)
    st = s28["static_to_jg"]
    ax2.scatter([st["FP"] / max(1, st["FP"] + st["TN"])], [st["TP"] / max(1, st["TP"] + st["FN"])],
                s=44, color=MORANDI["rose"], marker="D", edgecolors="white", lw=0.65, zorder=5,
                label=f"Static ({st['correct']}/28)")
    ax2.plot([0, 1], [0, 1], color=MORANDI["slate"], ls=":", lw=0.85, zorder=1)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    _clean_ax(ax2, "both")
    ax2.legend(loc="lower right", fontsize=7.0, handlelength=1.25, labelspacing=0.25)
    ax2.set_title("b   Zero-Leakage Reversal ROC (28 Cells)", loc="left", fontsize=9.2, fontweight="bold", pad=6)
    _save_all(fig, "figS2_adapt_oob_redesign_en")


# ---------------------------------------------------------------------------
# Polished Table 2 & Table 3 Preview (ref05 SteeM + ref10 AgentCollab style)
# ---------------------------------------------------------------------------


def write_polished_tables_preview(v2: Dict[str, Any], v3: Dict[str, Any], attr: Dict[str, Any]) -> None:
    wp1 = v2["wp1_exact_drain_public"]
    mtd, cnli = wp1["mediq_setup_a"], wp1["contractnli_setup_a"]
    full12 = v3["covoi_full_public_12"]

    upper = [
        ("Direct-ACT", "Direct-ACT"),
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
        ("SC-Naor (5C)", "Tri-VoI-L2D"),
    ]
    lower = [
        ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
        ("\\textbf{CoVoI (Ours)}", "Tri-VoI-MDP (Deploy-Self)"),
        ("\\textbf{CoVoI-Full}", "__FULL__"),
    ]
    all_r = upper + lower
    cols = [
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

    def _val(dk, ds, pk, reg, mk):
        return full12[dk][pk][reg]["mean_utility"] if mk == "__FULL__" else ds[pk][reg]["methods"][mk]["mean_utility"]

    # Best and unique second-best per column (SteeM / AgentCollab bold + underline convention)
    col_top2 = []
    for dk, ds, pk, reg in cols:
        vs = sorted({round(_val(dk, ds, pk, reg, mk), 3) for _, mk in all_r}, reverse=True)
        col_top2.append((vs[0], vs[1] if len(vs) > 1 else -1e9))

    def _fmt_bu(v: float, best: float, second: float, mark: str = "") -> str:
        s = f"{v:.3f}{mark}"
        if abs(round(v, 3) - best) <= 1e-6:
            return f"\\textbf{{{s}}}"
        if abs(round(v, 3) - second) <= 1e-6:
            return f"\\underline{{{s}}}"
        return s

    t2_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{6.8}{8.2}\selectfont",
        r"\setlength{\tabcolsep}{1.7pt}",
        r"\caption{\textbf{Polished Table 2 Preview} (SteeM / AgentCollab style: ice-blue highlight on our methods, \textbf{bold} = best, \underline{underline} = second-best, unified exact periodic-drain feedback).}",
        r"\begin{tabular}{@{}l|cccccc|cccccc|c@{}}",
        r"\toprule",
        r" & \multicolumn{6}{c|}{\textbf{Clinical: MediQ-Test-Disjoint ($N=180$)}} & \multicolumn{6}{c|}{\textbf{Legal: ContractNLI-Triage ($N=300$)}} & \textbf{Legal Tok.} \\",
        r"\textbf{Method (Oracle-Free)} & I(2/2) & I(1/3) & II(2/2) & II(1/3) & III(2/2) & III(1/3) & I(2/2) & I(1/3) & II(2/2) & II(1/3) & III(2/2) & III(1/3) & \textbf{Lazy/Tot} \\",
        r"\midrule",
        r"\rowcolor{steemhdr}\multicolumn{14}{c}{\textit{External Competitive Baselines}} \\",
    ]
    for grp_i, grp in enumerate([upper, lower]):
        if grp_i == 1:
            t2_lines.append(r"\midrule")
            t2_lines.append(r"\rowcolor{steemhdr}\multicolumn{14}{c}{\textit{Our Coupled Framework \& Internal Ablations}} \\")
        for disp, mk in grp:
            row_prefix = r"\rowcolor{covoirow}" if "CoVoI" in disp else ""
            cells = []
            for ci, (dk, ds, pk, reg) in enumerate(cols):
                v = _val(dk, ds, pk, reg, mk)
                mark = ""
                if mk == "Tri-VoI-MDP (Deploy-Self)" and ds[pk][reg]["family_a_primary"]["vs_tri_voi_l2d"]["holm_p"] < 0.05:
                    mark = "$^{\\dagger}$"
                elif mk == "__FULL__" and full12[dk][pk][reg]["vs_tri_voi_l2d_holm_p"] < 0.05:
                    mark = "$^{\\dagger}$"
                cells.append(_fmt_bu(v, col_top2[ci][0], col_top2[ci][1], mark))
            cm = full12["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"] if mk == "__FULL__" else cnli["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"][mk]
            t2_lines.append(f"{row_prefix}{disp} & " + " & ".join(cells) + f" & {cm['mean_generalist_tokens_lazy']:.0f}/{cm['mean_total_system_tokens']:.0f} \\\\")
    ora = [f"{ds[pk][reg]['methods']['Oracle']['mean_utility']:.3f}" for _, ds, pk, reg in cols]
    ot = cnli["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]["Oracle"]
    t2_lines.extend([
        r"\midrule",
        f"Oracle-State Myopic & " + " & ".join(ora) + f" & {ot['mean_generalist_tokens_lazy']:.0f}/{ot['mean_total_system_tokens']:.0f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (TABS_OUT / "tab2_polished_en.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Standalone compilable preview wrapper
    wrapper = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[letterpaper,textwidth=6.875in,textheight=9.0in,columnsep=0.25in,top=0.75in,left=0.8125in]{geometry}
\usepackage{amsmath,amsthm}
\usepackage{newtxtext,newtxmath}
\usepackage{booktabs}
\usepackage[table]{xcolor}
\usepackage{graphicx}
\definecolor{steemhdr}{HTML}{EDF3F8}
\definecolor{covoirow}{HTML}{F3F7FB}
\begin{document}
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{../figures_en/fig1_headline_redesign_en.pdf}
  \caption{\textbf{Redesigned Figure 1 Preview}: Headline-on-top + 3 progressive Morandi cards (Discovery $\rightarrow$ CoVoI Method Flow $\rightarrow$ Headline Gains).}
\end{figure*}
\input{tab2_polished_en.tex}
\clearpage
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{../figures_en/fig2_theory_redesign_en.pdf}
  \caption{\textbf{Redesigned Figure 2 Preview}: Morandi palette + $\ge 7$pt typography.}
\end{figure*}
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{../figures_en/fig4_pareto_phase_fpr_redesign_en.pdf}
  \caption{\textbf{Redesigned Figure 4 Preview}: 2D Pareto Frontier (Panel a) + Cost Sweep (Panel b) + Stage-2 Reversal (Panel c).}
\end{figure*}
\end{document}
"""
    (TABS_OUT / "redesign_showcase.tex").write_text(wrapper, encoding="utf-8")


def main() -> None:
    attr = _load("attribution_and_dedup_audit.json")
    tv = _load("theory/theory_verification.json")
    hard = _load_paper_res("paper_hardening_offline.json")
    v2 = _load_paper_res("paper_v2_upgrades.json")
    v3 = _load_paper_res("paper_v3_polish.json")

    make_fig1_headline_3panel(tv, v2, v3)
    make_fig2_theory_redesign(tv, hard, v3)
    make_fig3_public_redesign(v2, v3)
    make_fig4_pareto_phase_fpr_redesign(v2, hard, v3)
    make_figS1_S2_redesign(hard, v2)
    write_polished_tables_preview(v2, v3, attr)
    print("All Morandi redesign previews exported to:", OUT_DIR)


if __name__ == "__main__":
    main()
