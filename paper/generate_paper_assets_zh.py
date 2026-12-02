# -*- coding: utf-8 -*-
"""Generate Nature-style Chinese vector PDF figures and verified LaTeX tables for CoVoI.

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
import matplotlib.ticker as ticker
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

_PDF_META = {"Creator": "covoi_nature_figure_craft", "Producer": "matplotlib", "CreationDate": None}

# IJCAI 2027 two-column physical widths: col = (6.875 - 0.25)/2 = 3.3125 in = 84.1 mm; full = 6.875 in = 174.6 mm
IJCAI_SINGLE_MM = 84.1
IJCAI_DOUBLE_MM = 174.6

# Single paper-wide semantic colour dictionary (audited via palette_report)
PAPER_PALETTE: Dict[str, str] = {
    "CoVoI": "#0072B2",         # Protagonist (deep Nature blue, highest contrast)
    "Congestion": "#C44E52",    # Severe congestion / reversal / rework stress
    "CC+MDP": "#00A087",        # Unconditional clarify + MDP (muted teal)
    "JG+MDP": "#DDAA33",        # Joint greedy + MDP (muted ochre)
    "5C-SC+Naor": "#C27D48",    # Static composite 5-Call (muted terracotta)
    "ACL+FD+MDP": "#8172B3",    # ACL VoI + Full Defer + MDP (muted violet)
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


def _apply_nature_zh(placed_mm: float, height_mm: float, body_pt: float = 7.2, tick_pt: float = 6.5):
    """Apply Alto-R/nature-figure-craft spec adapted for CJK + Arial mixed typography."""
    spec = panel(placed_mm=placed_mm, height_mm=height_mm, draw_scale=1.0, body_pt=body_pt)
    spec.tick = tick_pt
    spec.letter = min(body_pt + 1.6, 12.0)
    apply_style(spec, body=body_pt, tick=tick_pt, scale=1.0, tick_direction="out", serif=False)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Arial", "SimHei", "DejaVu Sans"],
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
    """Measure real Text artist landed sizes via nature_style.landed_report, then export vector PDF + 300dpi PNG."""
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


def _tag(ax: plt.Axes, text: str, x: float = 0.02, y: float = 1.07, ha: str = "left") -> None:
    """Subtle normal-weight panel context tag (never bold title, per Nature house style)."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=6.5, color=GREY["text"], va="top", ha=ha)


# ---------------------------------------------------------------------------
# Figures (Redesigned with Alto-R/nature-figure-craft)
# ---------------------------------------------------------------------------


def make_fig1_teaser(v2: Dict[str, Any], attr: Dict[str, Any]) -> Path:
    """Single-column Page 1 Mainline Teaser (84.1 mm):
    a: Horizontal utility comparison on ContractNLI (Cap=1/3, c=1.5, unified exact-drain),
       including hatched Cascade+DP (w/o S1 Gate) internal ablation.
    b: Cross-cost Empirical Worst-Case Regret (96-cell & ContractNLI Protocol I 8-cell, lower is better)."""
    spec = _apply_nature_zh(placed_mm=IJCAI_SINGLE_MM, height_mm=73.5, body_pt=7.0, tick_pt=6.3)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=spec.figsize, gridspec_kw={"height_ratios": [1.14, 1.0], "hspace": 0.58}
    )

    # Panel a: Horizontal mainline comparison on ContractNLI severe congestion (unified exact-drain)
    wp1 = v2["wp1_exact_drain_public"]
    m = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["methods"]
    entries = [
        ("Direct-ACT", m["Direct-ACT"]["mean_utility"], PAPER_PALETTE["Direct-ACT"], 0.85, False, False),
        ("KL-PBD+", m["KL-PBD+ (Warm, 2C)"]["mean_utility"], PAPER_PALETTE["KL-PBD+"], 0.80, False, False),
        ("NetVoI+DP", m["ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"]["mean_utility"], PAPER_PALETTE["ACL+FD+MDP"], 0.80, False, False),
        ("SC-Naor (5C)", m["Tri-VoI-L2D"]["mean_utility"], PAPER_PALETTE["5C-SC+Naor"], 0.82, False, False),
        ("Joint-Greedy+DP", m["Joint-Greedy+MDP (2C-Self)"]["mean_utility"], PAPER_PALETTE["JG+MDP"], 0.82, False, False),
        ("Cascade+DP\n(w/o S1 Gate)", m["Calibrated-Cascade+MDP (2C-Self)"]["mean_utility"], lighten(PAPER_PALETTE["CC+MDP"], 0.42), 0.90, False, True),
        ("CoVoI (本文)", m["Tri-VoI-MDP (Deploy-Self)"]["mean_utility"], PAPER_PALETTE["CoVoI"], 1.00, True, False),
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
    ax1.set_xlabel("平均净效用 (越高越好)")
    clean_axes(ax1, grid_axis="x")
    panel_letter(ax1, "a", x=-0.30, y=1.11)
    _tag(ax1, "ContractNLI 严重拥塞 (统一精确反馈 · 1/3)", x=0.0, y=1.11)

    # Panel b: Empirical Worst-Case Regret across c_ask sweeps (96-cell & ContractNLI Protocol I 8-cell exact-drain)
    f96 = attr["part_f_summary_96_shared"]
    cnp1 = wp1["cnli_8cell_exact"]["Protocol_I"]["summary_4pool"]
    pols = [
        ("NetVoI+DP", "ACL+FD+MDP (2C-S)", "NetVoI+DP", False),
        ("Joint-Greedy\n+DP", "JG+MDP (2C-S)", "Joint-Greedy+DP", False),
        ("Cascade\n+DP", "CC+MDP (2C-S)", "Cascade+DP", False),
        ("CoVoI\n(本文)", "Tri-VoI-MDP (Zero-Oracle)", "CoVoI (2D)", True),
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
                 label="96 格跨成本全扫频", zorder=2)
    b2 = ax2.bar(x + w / 2, wr_cn, width=w, color=c_cn_base, edgecolor="white", lw=0.45,
                 label="法律协议 I 8 格扫频", zorder=2)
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
    ax2.set_ylabel("经验最坏后悔 (越低越稳健)")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.06), ncol=2, frameon=False,
               columnspacing=0.9, handlelength=1.2, handletextpad=0.4)
    panel_letter(ax2, "b", x=-0.16, y=1.16)
    _tag(ax2, "跨澄清成本经验最坏后悔", x=0.0, y=1.16)

    return _audit_and_save(fig, spec, "fig1_teaser_coupling_zh")


def make_figS1_ablation_2x2(hard: Dict[str, Any]) -> Path:
    """Supplementary Fig S1 (128 mm): 2x2 Disentanglement x Dynamic Pricing Ablation (4-suite mean)."""
    spec = _apply_nature_zh(placed_mm=128.0, height_mm=46.0, body_pt=7.5, tick_pt=6.8)
    fig, ax = plt.subplots(1, 1, figsize=spec.figsize)

    b1s = hard["b1_2x2_disentanglement"]["summary"]
    s2 = b1s["Cap=2, c=1.5"]
    s13 = b1s["Cap=1/3, c=1.5"]
    cats = [
        ("1D-SC\n(Naor)", "1D-SC (4C) + Naor"),
        ("CoVoI-Merged\n(Naor)", "1D-Merged (2C) + Naor"),
        ("CoVoI-Merged\n(2桶+DP)", "1D-Merged (2C) + MDP"),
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
    b1 = ax.bar(x - w / 2, v_c2, width=w, color=c_abundant, edgecolor="white", lw=0.45, label="带宽充裕 (Cap = 2/2)", zorder=2)
    b2 = ax.bar(x + w / 2, v_c13, width=w, color=c_congest, edgecolor="white", lw=0.45, label="严重拥塞 (Cap = 1/3)", zorder=2)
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
    ax.set_ylabel("4 套件均值净效用")
    clean_axes(ax, grid_axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2, frameon=False,
              columnspacing=1.2, handlelength=1.3, handletextpad=0.45)
    _tag(ax, "2×2 结构化诊断 × Bellman 定价消融（含低方差 2 桶变体 CoVoI-Merged）", x=0.0, y=1.10)

    return _audit_and_save(fig, spec, "figS1_ablation_2x2_zh")


def make_fig2_theory(tv: Dict[str, Any], hard: Dict[str, Any], v3: Dict[str, Any]) -> Path:
    """Double-column 3-panel Theory Verification (174.6 mm):
    a: Prop 1 3-regime EVOI + matched-parameter 200-seed MC verification + mild rework shift (Q1*,rw > 0).
    b: Thm 1 Bellman shadow price up to q=46 showing sub-capacity non-zero & actual zero saturation.
    c: Service-rate queue relief across mu."""
    spec = _apply_nature_zh(placed_mm=IJCAI_DOUBLE_MM, height_mm=46.0, body_pt=7.2, tick_pt=6.4)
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
             markeredgecolor="white", markeredgewidth=0.45, label="标准 EVOI (闭式)", zorder=3)
    ax1.errorbar(q_int, th["matched_mc_mean"], yerr=th["matched_mc_se"], fmt="s", ls="--",
                 color=PAPER_PALETTE["CC+MDP"], ms=2.5, lw=0.9, capsize=1.5, elinewidth=0.7,
                 markeredgecolor="white", markeredgewidth=0.35, label="200 种子 MC (同参数)", zorder=4)
    ax1.plot(q_dense, f2a["evoi_cal_rework_mild_dense"], "-.", color=PAPER_PALETTE["Congestion"], lw=1.25, zorder=3)
    ax1.plot(q_int, f2a["evoi_cal_rework_mild_int"], "^", color=PAPER_PALETTE["Congestion"], ms=3.0,
             markeredgecolor="white", markeredgewidth=0.4, label="返工左移 ($\\Delta_{\\mathrm{rw}}=2.0$)", zorder=3)

    ax1.text(q1s * 0.48, 5.95, "I 泄压", ha="center", va="top", fontsize=5.8, color=PAPER_PALETTE["CoVoI"])
    ax1.text((q1s + q2s) * 0.5, 5.95, "II 反转", ha="center", va="top", fontsize=5.8, color="#9C6518")
    ax1.text((q2s + q_max) * 0.52, 5.95, "III 饱和", ha="center", va="top", fontsize=5.8, color=GREY["text"])
    ax1.text(q1_rw - 0.15, -0.52, f"$Q_1^{{*,\\mathrm{{rw}}}}={q1_rw:.2f}$", ha="right", fontsize=5.5, color=PAPER_PALETTE["Congestion"])
    ax1.text(q1s + 0.25, -0.52, f"$Q_1^*={q1s:.2f}$", ha="left", fontsize=5.6, color=PAPER_PALETTE["CoVoI"])
    ax1.text(q2s - 0.25, -0.52, f"$Q_2^*={q2s:.2f}$", ha="right", fontsize=5.6, color=GREY["text"])

    ax1.set_xlim(-0.3, q_max + 0.4)
    ax1.set_ylim(-0.78, 6.25)
    ax1.set_xlabel("专家队列长度 $Q$")
    ax1.set_ylabel("澄清价值 $\\mathrm{EVOI}(\\mathrm{ASK}; Q)$")
    clean_axes(ax1, grid_axis="y")
    ax1.legend(loc="upper right", bbox_to_anchor=(1.01, 0.87), frameon=False, fontsize=5.2,
               handlelength=1.25, labelspacing=0.22)
    panel_letter(ax1, "a", x=-0.19, y=1.10)
    _tag(ax1, "命题 1 · 三区间左移与同参数 MC 吻合", x=0.0, y=1.10)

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
        f"亚容量非零\n$q=1<C$: {t4['subcap_phase1_q1']:.3f}",
        xy=(1.3, t4["subcap_phase1_q1"]), xytext=(5.5, 1.15),
        fontsize=5.7, color=PAPER_PALETTE["Congestion"], fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=PAPER_PALETTE["Congestion"], lw=0.7),
    )
    ax2.text(q_zero - 0.8, 0.42, f"$q={q_zero}$ 归零", ha="right", va="bottom", fontsize=5.7, color=GREY["dark"])
    ax2.text(
        0.97, 0.96,
        f"$\\gamma=0 \\Rightarrow \\max|\\Delta V|={t4['gamma0_max_shadow']:.0e}$\n"
        f"单步阈值 $Q_{{\\max}}^{{\\mathrm{{defer}}}}={t4['q_max_4branch_thresh']:.2f}$\n"
        f"排空紧界 ${tb['tight_drain_bound']:.1f}$ (充分界 ${tb['period_free_sufficient_bound']:.1f}$)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=5.5, color=GREY["text"],
        linespacing=1.32,
    )
    ax2.set_xlim(-1.2, 47.0)
    ax2.set_ylim(-0.22, 5.45)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.set_xlabel("专家队列长度 $q$ (周期排空 $2/2$)")
    ax2.set_ylabel(r"影子价格 $\Delta V_{25}(1, q)$")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.04), frameon=False, fontsize=5.8)
    panel_letter(ax2, "b", x=-0.18, y=1.10)
    _tag(ax2, "定理 1 · 亚容量非零与实际归零", x=0.0, y=1.10)

    # Panel c: Service rate mu queue relief (v1-Clean)
    t3_rows = tv["theorem_3"]["stream_mu_rows"]
    mus = [r["mu"] for r in t3_rows]
    x = np.arange(len(mus))
    w = 0.25
    q_l2d = [r["l2d_mean_q"] for r in t3_rows]
    q_tri = [r["tri_mean_q"] for r in t3_rows]
    q_mdp = [r["mdp_mean_q"] for r in t3_rows]
    ax3.bar(x - w, q_l2d, width=w, color=PAPER_PALETTE["KL-PBD+"], alpha=0.80, edgecolor="white", lw=0.4, label="仅转交 (无 ASK)", zorder=2)
    ax3.bar(x, q_tri, width=w, color=PAPER_PALETTE["5C-SC+Naor"], alpha=0.82, edgecolor="white", lw=0.4, label="SC-Naor (5C)", zorder=2)
    ax3.bar(x + w, q_mdp, width=w, color=PAPER_PALETTE["CoVoI"], edgecolor="#003B5C", lw=0.65, label="CoVoI (本文)", zorder=3)
    for idx, r in enumerate(t3_rows):
        if idx >= 2:
            ax3.text(idx + w + 0.04, r["mdp_mean_q"] + 0.18, f"U={r['mdp_util']:.2f}", ha="center", va="bottom",
                     fontsize=5.6, fontweight="bold", color=PAPER_PALETTE["CoVoI"])
            ax3.text(idx - w - 0.04, r["l2d_mean_q"] + 0.18, f"U={r['l2d_util']:.2f}", ha="center", va="bottom",
                     fontsize=5.4, color=GREY["text"])
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"$\\mu={m}$" for m in mus])
    ax3.set_ylim(0, 9.6)
    ax3.set_xlabel("专家服务率 $\\mu = C / I$")
    ax3.set_ylabel("平均积压 $\\bar{Q}$ (越低越好)")
    clean_axes(ax3, grid_axis="y")
    ax3.legend(loc="upper left", frameon=False, fontsize=5.8, handlelength=1.2, labelspacing=0.25)
    panel_letter(ax3, "c", x=-0.18, y=1.10)
    _tag(ax3, "服务率受限下的队列泄压 (v1-Clean)", x=0.0, y=1.10)

    return _audit_and_save(fig, spec, "fig2_theory_regimes_zh")


def make_fig3_public_domains(v2: Dict[str, Any]) -> Path:
    """Double-column Dual Public Domains (174.6 mm) under unified exact-drain selective feedback."""
    spec = _apply_nature_zh(placed_mm=IJCAI_DOUBLE_MM, height_mm=44.5, body_pt=7.2, tick_pt=6.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=spec.figsize, gridspec_kw={"wspace": 0.14})

    wp1 = v2["wp1_exact_drain_public"]
    mtd = wp1["mediq_setup_a"]
    cnli = wp1["contractnli_setup_a"]

    groups = [
        ("协 I\n2/2", "protocol_independent_clarify", "Cap=2, c=1.5"),
        ("协 I\n1/3", "protocol_independent_clarify", "Cap=1/3, c=1.5"),
        ("协 II\n2/2", "protocol_shared_handoff", "Cap=2, c=1.5"),
        ("协 II\n1/3", "protocol_shared_handoff", "Cap=1/3, c=1.5"),
        ("协 III\n2/2", "protocol_rework_charged", "Cap=2, c=1.5"),
        ("协 III\n1/3", "protocol_rework_charged", "Cap=1/3, c=1.5"),
    ]
    methods = [
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)", PAPER_PALETTE["KL-PBD+"], 0.78),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", PAPER_PALETTE["ACL+FD+MDP"], 0.80),
        ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)", PAPER_PALETTE["JG+MDP"], 0.84),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)", PAPER_PALETTE["CC+MDP"], 0.84),
        ("SC-Naor (5C)", "Tri-VoI-L2D", PAPER_PALETTE["5C-SC+Naor"], 0.85),
        ("CoVoI (本文)", "Tri-VoI-MDP (Deploy-Self)", PAPER_PALETTE["CoVoI"], 1.00),
    ]

    for ax_i, (ax, data, tag, ylim, letter) in enumerate([
        (ax1, mtd, "临床分诊 MediQ-Test-Disjoint (N = 180)", (2.1, 5.20), "a"),
        (ax2, cnli, "法律合规 ContractNLI-Triage (N = 300)", (0.0, 5.65), "b"),
    ]):
        # Alternating light protocol bands (协I, 协III shaded slightly)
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
            ax.set_ylabel("平均净效用 ($c_{\\mathrm{ask}} = 1.5$)")
        clean_axes(ax, grid_axis="y")
        panel_letter(ax, letter, x=(-0.10 if ax_i == 0 else -0.08), y=1.08)
        _tag(ax, tag, x=0.0, y=1.08)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.07),
               ncol=6, frameon=False, columnspacing=1.0, handlelength=1.15, handletextpad=0.4)

    return _audit_and_save(fig, spec, "fig3_public_domains_zh")


def make_fig4_efficiency_phase_fpr(
    up: Dict[str, Any],
    v2: Dict[str, Any],
    hard: Dict[str, Any],
) -> Path:
    """Double-column 3-panel (174.6 mm):
    a: Matched Eager & Lazy Token reduction in k Tokens (unified exact-drain for public domains).
    b: ContractNLI Protocol I c_ask phase sweep (unified exact-drain).
    c: Controlled FPR intervention curve with gain/reversal zone shading."""
    spec = _apply_nature_zh(placed_mm=IJCAI_DOUBLE_MM, height_mm=46.0, body_pt=7.2, tick_pt=6.4)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=spec.figsize, gridspec_kw={"wspace": 0.31})

    wp1 = v2["wp1_exact_drain_public"]
    cn_m = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]
    mt_m = wp1["mediq_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]
    tok_rows = [
        ("v1-Clean", up["two_call_tok_rows"][0]["realized_tok_full"], up["two_call_tok_rows"][0]["realized_tok_full_lazy"],
         up["two_call_tok_rows"][0]["realized_tok_mdp"], up["two_call_tok_rows"][0]["realized_tok_mdp_lazy"]),
        ("v2 (DS)", up["two_call_tok_rows"][4]["realized_tok_full"], up["two_call_tok_rows"][4]["realized_tok_full_lazy"],
         up["two_call_tok_rows"][4]["realized_tok_mdp"], up["two_call_tok_rows"][4]["realized_tok_mdp_lazy"]),
        ("MediQ 公开", mt_m["Tri-VoI-L2D"]["mean_generalist_tokens_eager"], mt_m["Tri-VoI-L2D"]["mean_generalist_tokens_lazy"],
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
    ax1.set_xlabel("每题全科开销 (k Tokens)")
    clean_axes(ax1, grid_axis="x")
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), ncol=2, frameon=False, fontsize=5.3,
               handlelength=1.1, columnspacing=0.8, labelspacing=0.22)
    panel_letter(ax1, "a", x=-0.27, y=1.10)
    _tag(ax1, "同口径 Token 消耗削减", x=0.0, y=1.10)

    # Panel b: ContractNLI Protocol I c_ask sweep (unified exact-drain)
    cells = wp1["cnli_8cell_exact"]["Protocol_I"]["cells"]
    series = [
        ("CoVoI (本文)", "CoVoI (2D)", PAPER_PALETTE["CoVoI"], "o", 1.95, 1.00, 4),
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
        "高成本自动退避", xy=(4.5, 4.38), xytext=(2.45, 5.02),
        fontsize=5.7, color=PAPER_PALETTE["CoVoI"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAPER_PALETTE["CoVoI"], lw=0.7),
    )
    ax2.set_ylim(-0.25, 5.65)
    ax2.set_xticks([0.5, 1.5, 3.0, 4.5])
    ax2.set_xlabel("$c_{\\mathrm{ask}}$ (实线 Cap=2/2 · 虚线 Cap=1/3)")
    ax2.set_ylabel("平均净效用")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower left", frameon=False, ncol=2, fontsize=5.3,
               columnspacing=0.6, handlelength=1.2, labelspacing=0.25)
    panel_letter(ax2, "b", x=-0.18, y=1.10)
    _tag(ax2, "澄清成本 $c_{\\mathrm{ask}}$ 相变", x=0.0, y=1.10)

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
    ax3.text(eta_star_cnli + 0.02, -1.60, f"$\\eta^*_{{\\mathrm{{CNLI}}}}={eta_star_cnli:.2f}$",
             ha="right", fontsize=5.5, color=PAPER_PALETTE["Congestion"])
    ax3.text(eta_star_v1 - 0.02, 0.62, f"$\\bar{{\\eta}}^*_{{\\mathrm{{v1}}}}={eta_star_v1:.2f}$",
             ha="left", fontsize=5.5, color=PAPER_PALETTE["CoVoI"])

    ax3.invert_xaxis()
    ax3.set_ylim(-3.55, 1.05)
    ax3.set_xlabel("二阶段越界精确率 $\\eta_{\\mathrm{ovr}}$ (右向FPR↑)")
    ax3.set_ylabel("二阶段开关净差 $\\Delta_{\\mathrm{net}}^{\\mathrm{S2}}$")
    clean_axes(ax3, grid_axis="y")
    ax3.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=False, fontsize=5.2, handlelength=1.15, labelspacing=0.20)
    panel_letter(ax3, "c", x=-0.19, y=1.10)
    _tag(ax3, "定理 2 · 反事实二阶段开关反转", x=0.0, y=1.10)

    return _audit_and_save(fig, spec, "fig4_efficiency_and_phase_zh")


def make_figS2_adapt_and_oob(v2: Dict[str, Any]) -> Path:
    """Supplementary Fig S2 (156 mm):
    a: Calibration sample-size N_cal scaling curve (CoVoI-2D vs CoVoI-Merged vs CoVoI-Adapt).
    b: Zero-leakage Theorem 2 OOB forward prediction ROC curves across 28 high-congestion cells."""
    spec = _apply_nature_zh(placed_mm=156.0, height_mm=49.0, body_pt=7.2, tick_pt=6.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=spec.figsize, gridspec_kw={"wspace": 0.28})

    # Panel a: N_cal scaling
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
    ax1.set_xlabel("校准集样本量 $N_{\\mathrm{cal}}$")
    ax1.set_ylabel("4 套件平均净效用 (精确排空)")
    ax1.set_ylim(3.55, 5.05)
    clean_axes(ax1, grid_axis="y")
    ax1.legend(loc="center left", ncol=2, frameon=False, fontsize=5.2, columnspacing=0.6, handlelength=1.2, labelspacing=0.22)
    panel_letter(ax1, "a", x=-0.14, y=1.08)
    _tag(ax1, "样本量 $N_{\\mathrm{cal}}$ 与粒度自适应权衡", x=0.0, y=1.08)

    # Panel b: OOB Forward Reversal ROC across 28 high-congestion cells
    s28 = v2["wp3_thm2_oob_and_guard"]["summary_28"]
    roc = s28["roc_curves"]
    for rkey, lbl, col, ls, lw, zo in [
        ("thm2_oob_s2_to_s2", f"定理2 OOB_S2 -> S2 (AUC={s28['thm2_oob_s2_to_s2']['auroc']:.2f})", PAPER_PALETTE["CoVoI"], "-", 1.8, 4),
        ("thm2_oob_s2_to_jg", f"定理2 OOB_S2 -> JG (AUC={s28['thm2_oob_s2_to_jg']['auroc']:.2f})", PAPER_PALETTE["CC+MDP"], "-.", 1.4, 3),
        ("naive_oob_jg_to_jg", f"朴素 OOB_JG -> JG (AUC={s28['naive_oob_jg_to_jg']['auroc']:.2f})", PAPER_PALETTE["JG+MDP"], "--", 1.25, 2),
    ]:
        pts = roc[rkey]
        ax2.plot([p["fpr"] for p in pts], [p["tpr"] for p in pts], ls=ls, color=col, lw=lw, label=lbl, zorder=zo)

    # Mark static plug-in operating point
    st = s28["static_to_jg"]
    st_fpr = st["FP"] / max(1, st["FP"] + st["TN"])
    st_tpr = st["TP"] / max(1, st["TP"] + st["FN"])
    ax2.scatter([st_fpr], [st_tpr], s=32, color=PAPER_PALETTE["Congestion"], marker="D", edgecolor="white", lw=0.6, zorder=5,
                label=f"静态代入 ({st['correct']}/28, BA={st['balanced_acc']*100:.1f}%)")
    ax2.plot([0, 1], [0, 1], color=GREY["dark"], ls=":", lw=0.8, alpha=0.7, zorder=1)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel("假阳性率 FPR (误判未反转比例)")
    ax2.set_ylabel("真阳性率 TPR (正确放行非反转比例)")
    clean_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower right", frameon=False, fontsize=5.2, handlelength=1.3, labelspacing=0.25)
    panel_letter(ax2, "b", x=-0.14, y=1.08)
    _tag(ax2, "零泄漏校准前瞻反转边界 ROC (28 格)", x=0.0, y=1.08)

    return _audit_and_save(fig, spec, "figS2_adapt_and_oob_zh")


# ---------------------------------------------------------------------------
# Main Tables
# ---------------------------------------------------------------------------


def write_tab1_capability() -> Path:
    tex = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\caption{相关工作与本文 \textbf{CoVoI} 的能力边界对比。已有工作聚焦于单边 $\{\mathrm{ACT}, \mathrm{ASK}\}$ 澄清或 $\{\mathrm{ACT}, \mathrm{DEFER}\}$ 排队转交，尚未联合建模容量受限专家下澄清与转交的双向耦合、含二阶转交的前瞻决策与周期排空 Bellman 动态定价。}
\label{tab:capability_matrix}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{方法 / 文献} & \textbf{动作空间} & \textbf{不确定性源解耦} & \textbf{澄清后多分支前瞻} & \textbf{队列拥塞动态定价} & \textbf{专家漂移追踪} \\
\midrule
Mozannar \& Sontag~\cite{mozannar2020consistent} & $\{\mathrm{ACT}, \mathrm{DEFER}\}$ & $\times$ & $\times$ & $\times$（常数代价） & $\times$ \\
IntentSim~\cite{zhang2025intentsim} & $\{\mathrm{ACT}, \mathrm{ASK}\}$ & $\times$（仅意图分布） & $\times$（未建专家通道） & $\times$（未建模队列） & $\times$ \\
NetVoI~\cite{dong2026aclvoi} & $\{\mathrm{ACT}, \mathrm{ASK}\}$ & $\times$（隐状态 $\theta$） & $\checkmark$（仅限自主作答） & $\times$（未建模队列） & $\times$ \\
Montreuil et al.~\cite{montreuil2026aistats} & $\{\mathrm{ACT}, \mathrm{DEFER}_{1..E}\}$ & $\times$ & $\times$ & $\times$（无排队积压） & $\checkmark$ \\
Lykouris \& Weng~\cite{lykouris2024moderation} & $\{\mathrm{ACT}_{0,1}, \mathrm{DEFER}\}$ & $\times$ & $\times$ & $\checkmark$（有限队列） & $\triangle$（延迟标签） \\
KL-PBD+~\cite{saketos2026klpbd} & $\{\mathrm{ACT}, \mathrm{DEFER}\}$ & $\times$（置信分箱） & $\times$ & $\checkmark$（后向 DP 成本） & $\times$（完美专家） \\
\midrule
\textbf{CoVoI（本文，2-Call）} & \textbf{$\{\mathrm{ACT}, \mathrm{ASK}, \mathrm{DEFER}\}$} & \textbf{$\checkmark$（缺信息/越界）} & \textbf{$\checkmark$（含二阶转交）} & \textbf{$\checkmark$（周期 Bellman 价格）} & \textbf{$\checkmark$（折扣 Beta）} \\
\bottomrule
\end{tabular}
\end{table*}
"""
    p = TABS_DIR / "tab1_capability_zh.tex"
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
        ("\\textbf{CoVoI (本文)}", "Tri-VoI-MDP (Deploy-Self)"),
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
        r"\caption{双公开盲测域 12 列全对称\textbf{统一精确周期排空选择性反馈}实测结果（Setup A：\texttt{Qwen3.5-35B-A3B} $\rightarrow$ 真实 \texttt{DeepSeek-V3.2} 专家，$c_{\mathrm{ask}}=1.5$）。全部 8 个无上帝视角方法共享完全一致的物理队列完成反馈时钟 $t_{\mathrm{ready}}^{\mathrm{exact}}=(\lfloor t/I\rfloor+\lceil(q+1)/C\rceil)I$；中横线上方为外部竞争基线，下方为本文耦合框架及其内部消融与集成完整版 \texttt{CoVoI-Full}（\texttt{Adapt+Guard}）；\textbf{I/II/III} 为独立重问、共享交接、返工扣费协议，括号为 $C/I$；加粗为同列无上帝视角最优，$\dagger$ 表示相对 \texttt{SC-Naor (5C)} 通过 Holm 检验（$p_{\mathrm{Holm}}<0.05$）。}",
        r"\label{tab:public_domains}",
        r"\begin{tabular}{@{}l|cccccc|cccccc|c@{}}",
        r"\toprule",
        r" & \multicolumn{6}{c|}{\textbf{临床分诊 MediQ-Test-Disjoint ($N=180$)}} & \multicolumn{6}{c|}{\textbf{法律合规 ContractNLI-Triage ($N=300$)}} & \textbf{法律 Token} \\",
        r"\textbf{方法（无上帝视角）} & I(2/2) & I(1/3) & II(2/2) & II(1/3) & III(2/2) & III(1/3) & I(2/2) & I(1/3) & II(2/2) & II(1/3) & III(2/2) & III(1/3) & \textbf{Lazy/总} \\",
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
    p = TABS_DIR / "tab2_public_domains_zh.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def write_tab3_mechanism_and_regret(attr: Dict[str, Any], v2: Dict[str, Any]) -> Path:
    sf_sev = [r for r in attr["part_b_single_factor_2c_self"] if r["regime"] == "Cap=1/3, c=1.5"]
    sf_specs = [
        ("NetVoI (队列扩展): +Naor $\\rightarrow$ +DP", "mdp_gain_acl_2c"),
        ("Joint-Greedy: +Naor $\\rightarrow$ +DP", "mdp_gain_jg_2c"),
        ("Cascade: +Naor $\\rightarrow$ +DP", "mdp_gain_cc_2c"),
        ("\\textbf{CoVoI 框架}: +Naor $\\rightarrow$ +DP", "mdp_gain_tri_2c"),
        ("端到端升级: SC-Naor (5C) $\\rightarrow$ CoVoI", "end_to_end_package_gain"),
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
        ("\\textbf{CoVoI (本文)}", "Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)", "CoVoI (2D)"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.1pt}",
        r"\caption{受控 12 套件机制归因与经验最坏情况后悔审计（等预算 \texttt{2-Call} 共享 DP 对齐；(B) 参照策略池为 4 个同构二维控制器，法律 8 格采用统一精确周期排空反馈；纳入内部粗分桶变体 \texttt{CoVoI-Merged}、零泄漏自适应粒度 \texttt{CoVoI-Adapt} 与定理 2 安全门控 \texttt{CoVoI-Guard} 的 7 策略扩展对照见附录表 S4）。}",
        r"\label{tab:mechanism_regret}",
        r"\begin{tabular}{@{}l|ccccc@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textbf{(A) 严格单因子高拥塞增益（12 唯一套件，$\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$）}} \\",
        r"\textbf{对比控制组} & \textbf{正增益套件} & \textbf{最小值} & \textbf{中位数} & \textbf{均值} & \textbf{最大值} \\",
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
        r"\multicolumn{6}{@{}l}{\textbf{(B) 跨工况平均效用与经验最坏情况后悔（括号内为经验 Worst Regret，加粗为各指标最优）}} \\",
        r"\textbf{同构 2-Call 策略池} & \textbf{24 格均值 (WR)} & \textbf{96 格均值 (WR)} & \textbf{96 格胜场} & \textbf{法律协议 I 8 格 (WR)} & \textbf{法律协议 III 8 格 (WR)} \\",
        r"\midrule",
    ])
    row_data = []
    for disp, k96, k24, kcn in reg_rows:
        m24, wr24 = _stats_24(k24)
        s96 = f96[k96]
        sp1, sp3 = cn_p1[kcn], cn_p3[kcn]
        row_data.append((disp, m24, wr24, s96["mean_util"], s96["worst_regret"], s96["wins"], sp1["mean_util"], sp1["worst_regret"], sp3["mean_util"], sp3["worst_regret"]))

    b_m24 = max(r[1] for r in row_data)
    b_wr24 = min(r[2] for r in row_data)
    b_m96 = max(r[3] for r in row_data)
    b_wr96 = min(r[4] for r in row_data)
    b_w96 = max(r[5] for r in row_data)
    b_p1m = max(r[6] for r in row_data)
    b_p1w = min(r[7] for r in row_data)
    b_p3m = max(r[8] for r in row_data)
    b_p3w = min(r[9] for r in row_data)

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
    p = TABS_DIR / "tab3_mechanism_regret_zh.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Supplementary Tables (S1 - S7)
# ---------------------------------------------------------------------------


def write_supp_tables(tv: Dict[str, Any], k2: Dict[str, Any], hard: Dict[str, Any], v2: Dict[str, Any], v3: Dict[str, Any]) -> None:
    # S1: Online truncation & 2-pool audit
    t4 = tv["theorem_4"]
    oa = t4["theorem4_online_approx_audit"]["regimes"]
    tp = t4["theorem4_two_pool_joint_vs_marginal"]
    s1 = [
        r"\begin{table}[h]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{定理 1 在线截断（$H_{\mathrm{cap}}=25, Q_{\max}=22$ 惰性缓存 vs.\ 精确全视界 DP）及双专家池边际近似审计（$H=20$）。}",
        r"\label{tab:supp_truncation}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{审计对比项} & \textbf{在线/边际效用} & \textbf{精确/联合效用} & \textbf{效用差} & \textbf{影子价格 MAE} & \textbf{同态动作一致率} \\",
        r"\midrule",
    ]
    for rr in oa:
        s1.append(
            f"单池在线截断 ({rr['regime']}) & {rr['online_mean_util']:.3f} & {rr['exact_mean_util']:.3f} & "
            f"{rr['util_diff_online_minus_exact']:+.4f} & {rr['mean_abs_shadow_err']:.4f} & {rr['same_state_action_agreement_pct']:.2f}\\% \\\\"
        )
    s1.append(
        f"双池联合 vs 边际 (漂移前 $V_0$) & {tp['marginal_policy_V0']:.4f} & {tp['joint_opt_V0']:.4f} & "
        f"{-tp['total_value_gap']:+.4f} & S:{tp['shadow_price_mean_abs_err_senior']:.3f}/J:{tp['shadow_price_mean_abs_err_junior']:.3f} & {tp['action_agreement_pct_grid']:.2f}\\% \\\\"
    )
    dj = tp["drifted_junior"]
    s1.append(
        f"双池联合 vs 边际 (漂移后 $p_J=0.60$) & {dj['marginal_policy_V0']:.4f} & {dj['joint_opt_V0']:.4f} & "
        f"{-dj['total_value_gap']:+.4f} & S:{dj['shadow_price_mean_abs_err_senior']:.3f}/J:{dj['shadow_price_mean_abs_err_junior']:.3f} & {dj['action_agreement_pct_grid']:.2f}\\% \\\\"
    )
    s1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_truncation_zh.tex").write_text("\n".join(s1) + "\n", encoding="utf-8")

    # S3: 2x2 Uncertainty Disentanglement x Pricing (Experiment B1)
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
        r"\caption{B1 实验：不确定性表征（1D-SC / CoVoI-Merged / CoVoI-2D）$\times$ 排队定价（+Naor / +DP）的严格 $2\times 2$ 消融结果（加粗为汇总行最优）。}",
        r"\label{tab:supp_2x2}",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"\textbf{套件} & \textbf{工况} & \textbf{1D-SC (Naor)} & \textbf{CoVoI-Merged (Naor)} & \textbf{CoVoI-Merged} & \textbf{CoVoI (Naor)} & \textbf{CoVoI (2D)} \\",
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
        ("Cap=2/2 4 套件均值", "Cap=2, c=1.5", "2/2"),
        ("Cap=1/3 4 套件均值", "Cap=1/3, c=1.5", "1/3"),
        ("\\textbf{8 格总体均值}", "Overall_8_Cell_Mean", "All"),
    ]:
        sd = b1sum[skey]
        best_v = max(sd[k] for k in s3_keys)
        row_cells = " & ".join(
            f"\\textbf{{{sd[k]:.3f}}}" if abs(sd[k] - best_v) <= 1e-6 else f"{sd[k]:.3f}"
            for k in s3_keys
        )
        s3.append(f"{slbl} & {reg_tag} & {row_cells} \\\\")
    s3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_2x2_ablation_zh.tex").write_text("\n".join(s3) + "\n", encoding="utf-8")

    # S4: 7-policy comparison including CoVoI-Merged, CoVoI-Adapt (WP2), CoVoI-Guard (WP3)
    wp3 = v2["wp3_thm2_oob_and_guard"]
    wp1 = v2["wp1_exact_drain_public"]
    pols = ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)", "CoVoI-Merged", "CoVoI-Adapt", "CoVoI-Guard"]
    pol_disp = {
        "NetVoI+DP": "NetVoI+DP",
        "Joint-Greedy+DP": "Joint-Greedy+DP",
        "Cascade+DP": "Cascade+DP",
        "CoVoI (2D)": "\\textbf{CoVoI (2D)}",
        "CoVoI-Merged": "CoVoI-Merged (2 桶)",
        "CoVoI-Adapt": "\\textbf{CoVoI-Adapt (OOF)}",
        "CoVoI-Guard": "\\textbf{CoVoI-Guard (门控)}",
    }
    g96 = v3["guard_96_congestion_gated"]
    s24, s96 = g96["summary_24_7pool"], g96["summary_96_7pool"]
    sp1 = wp1["cnli_8cell_exact"]["Protocol_I"]["summary_6pool"]
    sp3 = wp1["cnli_8cell_exact"]["Protocol_III"]["summary_6pool"]
    b24m = max(s24[p]["mean_util"] for p in pols)
    b24w = min(s24[p]["worst_regret"] for p in pols)
    b96m = max(s96[p]["mean_util"] for p in pols)
    b96w = min(s96[p]["worst_regret"] for p in pols)
    b96win = max(s96[p]["wins"] for p in pols)
    bp1m = max(sp1[p]["mean_util"] for p in sp1)
    bp1w = min(sp1[p]["worst_regret"] for p in sp1)
    bp3m = max(sp3[p]["mean_util"] for p in sp3)
    bp3w = min(sp3[p]["worst_regret"] for p in sp3)

    def _fb2(val: float, best: float) -> str:
        return f"\\textbf{{{val:.3f}}}" if abs(val - best) <= 1e-6 else f"{val:.3f}"

    sm = [
        r"\begin{table}[h]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}",
        r"\caption{7 策略扩展对照池（纳入 \texttt{CoVoI-Merged}、零泄漏 5 折交叉自适应粒度 \texttt{CoVoI-Adapt} 与拥塞激活（$\mu<1$）定理 2 反事实门控 \texttt{CoVoI-Guard}；括号内为当前策略池经验 Worst Regret）。\texttt{CoVoI-Adapt} 同时超越固定 2D 与 2 桶变体（24/96 格与法律 8 格全面提升），\texttt{CoVoI-Guard} 取得 96 格最高均值（3.503）与最低平均后悔（0.186）；法律域因校准侧未触发反转警报，\texttt{CoVoI-Guard} 与 \texttt{CoVoI (2D)} 等同（记作 $^{=}$）。}",
        r"\label{tab:supp_merged_robust}",
        r"\begin{tabular}{@{}l|ccccc@{}}",
        r"\toprule",
        r"\textbf{7 策略扩展对照池} & \textbf{24 格均值 (WR)} & \textbf{96 格均值 (WR)} & \textbf{96 格胜场} & \textbf{法律协议 I 8 格 (WR)} & \textbf{法律协议 III 8 格 (WR)} \\",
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
            # CoVoI-Guard does not trigger on ContractNLI (n_cal_flagged=9, oob_s2 > 0), matching CoVoI (2D)
            p1s = f"{sp1['CoVoI (2D)']['mean_util']:.3f} ({sp1['CoVoI (2D)']['worst_regret']:.3f})$^{{=}}$"
            p3s = f"{sp3['CoVoI (2D)']['mean_util']:.3f} ({sp3['CoVoI (2D)']['worst_regret']:.3f})$^{{=}}$"
        sm.append(f"{pol_disp[p]} & {c24s} & {c96s} & {w96s} & {p1s} & {p3s} \\\\")
    sm.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_merged_robust_zh.tex").write_text("\n".join(sm) + "\n", encoding="utf-8")

    # S5: Unified Exact-Drain physical queue metrics + 4-suite feedback delay sensitivity
    b3_q = wp1["physical_queue_cap1_3_exact"]
    b3_s = wp1["feedback_sensitivity_8cells"]
    s4 = [
        r"\begin{table}[h]",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}",
        r"\caption{WP1/B3 实验：双公开域严重拥塞（$\mathrm{Cap}=1/3, c_{\mathrm{ask}}=1.5$）在\textbf{统一精确周期排空反馈}主口径下的物理队列指标，以及 4 套件 $\times$ 2 容量下“精确周期排空（主口径） vs.\ 速率近似 vs.\ 步末即时反馈”全对比（含 \texttt{KL-PBD+} 精确排空对照）。}",
        r"\label{tab:supp_queue}",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"\textbf{公开域} & \textbf{方法 (统一精确排空)} & \textbf{净效用} & \textbf{均队列 $\bar{Q}$} & \textbf{均等待} & \textbf{追问率} & \textbf{刚需漏转\%} & \textbf{Q1+Q2误转\%} \\",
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
        r"\multicolumn{8}{@{}l}{\textbf{4 套件 $\times$ 2 容量延迟反馈敏感性审计（CoVoI：精确排空 / 速率近似 / 步末即时；KL-PBD+：精确排空 / 速率近似）}} \\",
    ])
    for r in b3_s:
        s4.append(
            f"{r['suite']} & {r['regime']} & "
            f"\\multicolumn{{6}}{{l}}{{CoVoI: {r['covoi_exact']:.3f} / {r['covoi_rate']:.3f} / {r['covoi_imm']:.3f} \\quad | \\quad KL-PBD+: {r['kl_exact']:.3f} / {r['kl_rate']:.3f}}} \\\\"
        )
    s4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_queue_delay_zh.tex").write_text("\n".join(s4) + "\n", encoding="utf-8")

    # S6: All-14-suite (28 cells) Theorem 2 OOB Forward Prediction & CoVoI-Guard (WP3)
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
        f"\\caption{{WP3 实验：全量 14 个唯一套件（28 个 $\\mathrm{{Cap}}=1/3$ 单元）定理 2 零泄漏前瞻预测与 \\texttt{{CoVoI-Guard}} 闭环门控审计。仅从校准集做定理 2 隔离的 5 折 OOB 反事实 \\texttt{{OOB\\_S2}} 将前瞻预测从静态代入 {st_jg['correct']}/28（BA {st_jg['balanced_acc']*100:.1f}\\%）与朴素 OOB {nv_jg['correct']}/28（AUC {nv_jg['auroc']:.3f}）跃升至 \\textbf{{{ob_s2['correct']}/28（{ob_s2['acc']*100:.1f}\\%, BA {ob_s2['balanced_acc']*100:.1f}\\%, AUC {ob_s2['auroc']:.3f}}}），预测 \\texttt{{CoVoI vs JG+DP}} 同样达 \\textbf{{{ob_jg['correct']}/28（BA {ob_jg['balanced_acc']*100:.1f}\\%, AUC {ob_jg['auroc']:.3f}}}）；闭环 \\texttt{{CoVoI-Guard}} 触发 {g28['triggered_n']}/28 格并将均效用从 {g28['covoi_mean']:.3f} 提至 {g28['guard_mean']:.3f}（最坏相对损失 {g28['covoi_worst_loss_vs_jg']:+.3f} $\\rightarrow$ {g28['guard_worst_loss_vs_jg']:+.3f}）。}}",
        r"\label{tab:supp_prop5b_all}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{套件 ($c_{\mathrm{ask}}$)} & $\Delta_{\mathrm{JG}}$ & $\Delta_{\mathrm{S2}}$ & $n_{\mathrm{cal}}$ & \textbf{$\widehat{\Delta}^{\mathrm{S2,OOB}}$} & \textbf{预测一致(S2/JG)} & \textbf{Guard触发} & \textbf{Guard净增} \\",
        r"\midrule",
    ]
    for r in c28:
        st = f"{r['suite']} ({r['c_ask']:.1f})".replace("_", r"\_")
        ok_s2 = "$\\checkmark$" if ((r["oob_s2_mean"] >= 0) == (r["delta_s2"] >= 0)) else "$\\star$"
        ok_jg = "$\\checkmark$" if ((r["oob_s2_mean"] >= 0) == (r["delta_jg"] >= 0)) else "$\\star$"
        trig_s = "关闭S2" if r["guard_trigger_constrained"] else "--"
        s5.append(
            f"{st} & {r['delta_jg']:+.3f} & {r['delta_s2']:+.3f} & {r['n_cal_flagged']} & "
            f"{r['oob_s2_mean']:+.3f} & {ok_s2} / {ok_jg} & {trig_s} & {r['guard_vs_covoi']:+.3f} \\\\"
        )
    s5.extend([
        r"\midrule",
        f"\\multicolumn{{8}}{{@{{}}p{{0.96\\textwidth}}}}{{\\textbf{{前瞻预测汇总（全 28 格）}}：静态代入 {st_jg['correct']}/28 (BA {st_jg['balanced_acc']*100:.1f}\\%, AUC {st_jg['auroc']:.3f}) $\\rightarrow$ 朴素 OOB\\_JG {nv_jg['correct']}/28 (BA {nv_jg['balanced_acc']*100:.1f}\\%, AUC {nv_jg['auroc']:.3f}) $\\rightarrow$ \\textbf{{定理 2 OOB\\_S2：S2 靶点 {ob_s2['correct']}/28 (BA {ob_s2['balanced_acc']*100:.1f}\\%, AUC {ob_s2['auroc']:.3f}) / 端到端 JG 靶点 {ob_jg['correct']}/28 (BA {ob_jg['balanced_acc']*100:.1f}\\%, AUC {ob_jg['auroc']:.3f}) / 精确排空 {ob_ex['correct']}/28 (AUC {ob_ex['auroc']:.3f})}}。}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (TABS_DIR / "supp_tab_prop5b_all_zh.tex").write_text("\n".join(s5) + "\n", encoding="utf-8")

    # S7: K=2 ablation
    k2_lines = [
        r"\begin{table}[h]",
        r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{扩展探索：\texttt{ContractNLI-Triage} 上的轻量化 $K=2$ 多轮追问消融（校准仅 $N_{\mathrm{cal},t2}=5$ 条、测试共 16/300 条进入候选，二轮越界使用先验 $p_{2,\mathrm{ovr}}=0.05$）。}",
        r"\label{tab:supp_k2}",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        r"\textbf{交接协议} & \textbf{工况} & \textbf{$K=1$ CoVoI} & \textbf{$K=2$ 盲目再问 ($\Delta$ / Ask2\%)} & \textbf{$K=2$ VoI 门控 ($\Delta$ / Ask2\%)} \\",
        r"\midrule",
    ]
    for pname, pdisp in [("independent_clarify", "协议 I"), ("rework_charged", "协议 III")]:
        for reg, d in k2["protocols"][pname].items():
            k1u = d["K1"]["mean_utility"]
            k2g, k2v = d["K2_Greedy_ReAsk"], d["K2_VoI_Gated"]
            reg_d = reg.replace("Cap=2,", "Cap=2/2,")
            k2_lines.append(
                f"{pdisp} & {reg_d} & {k1u:.3f} & {k2g['mean_utility']:.3f} ({d['delta_greedy_vs_k1']:+.3f} / {k2g['ask2_rate_pct']:.1f}\\%) & "
                f"{k2v['mean_utility']:.3f} ({d['delta_voi_vs_k1']:+.3f} / {k2v['ask2_rate_pct']:.1f}\\%) \\\\"
            )
    k2_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABS_DIR / "supp_tab_k2_zh.tex").write_text("\n".join(k2_lines) + "\n", encoding="utf-8")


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

    print("Generated figures:", [p.name for p in [f1, f2, f3, f4, fs1, fs2]])
    print("Generated tables:", [p.name for p in [t1, t2, t3]] + ["supp_tab_{truncation,2x2_ablation,merged_robust,queue_delay,prop5b_all,k2}_zh.tex"])


if __name__ == "__main__":
    main()
