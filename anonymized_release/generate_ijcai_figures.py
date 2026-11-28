import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIGS_DIR = RESULTS_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
_PDF_META = {"Creator": "tri_voi_repro", "Producer": "matplotlib", "CreationDate": None}


def _load(rel: str, results_dir: Path = RESULTS_DIR) -> Dict[str, Any]:
    return json.loads((results_dir / rel).read_text(encoding="utf-8"))


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })


def _save_fig(fig: plt.Figure, stem: str, figs_dir: Path = FIGS_DIR) -> None:
    figs_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs_dir / f"{stem}.pdf", bbox_inches="tight", metadata=_PDF_META)
    fig.savefig(figs_dir / f"{stem}.png", dpi=300, bbox_inches="tight", metadata={"Software": "tri_voi_repro"})
    plt.close(fig)


def plot_fig1_mdp_mechanism_and_regret(attr: Dict[str, Any], figs_dir: Path = FIGS_DIR) -> None:
    """Fig 1: (a) Single-factor 12-suite +MDP gains at Cap=1/3, c_ask=1.5; (b) 24-cell & 96-cell minimax regret frontier."""
    _setup_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), constrained_layout=True)

    # Panel (a): Strictly single-factor 2C-Self (+MDP vs +Naor) gains across 12 canonical unique suites
    sf_sev = [r for r in attr["part_b_single_factor_2c_self"] if r["regime"] == "Cap=1/3, c=1.5"]
    mdp_series: Dict[str, List[float]] = {
        "End-to-End Package\n(L2D 5C -> MDP 2C-Self)": [r["end_to_end_package_gain"] for r in sf_sev],
        "Tri-VoI (2C-Self)\n+Naor -> +MDP": [r["mdp_gain_tri_2c"] for r in sf_sev],
        "CC (2C-Self)\n+Naor -> +MDP": [r["mdp_gain_cc_2c"] for r in sf_sev],
        "JG (2C-Self)\n+Naor -> +MDP": [r["mdp_gain_jg_2c"] for r in sf_sev],
        "ACL+FD (2C-Self)\n+Naor -> +MDP": [r["mdp_gain_acl_2c"] for r in sf_sev],
    }

    family_colors = ["#332288", "#0072B2", "#009E73", "#E69F00", "#CC79A7"]
    rng = np.random.default_rng(2027)
    labels = list(mdp_series.keys())
    ax1.axvline(0.0, color="#444444", ls="--", lw=1.1, zorder=1)
    max_x = 0.6
    min_x = -0.2
    for y_idx, (lbl, col) in enumerate(zip(labels, family_colors)):
        vals = np.array(mdp_series[lbl], dtype=float)
        max_x = max(max_x, float(vals.max()))
        min_x = min(min_x, float(vals.min()))
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax1.plot([vals.min(), vals.max()], [y_idx, y_idx], color=col, lw=1.6, alpha=0.45, zorder=2)
        ax1.scatter(vals, y_idx + jitter, color=col, alpha=0.82, s=30, edgecolors="white", linewidths=0.5, zorder=3)
        mean_v = float(vals.mean())
        pos_n = int((vals > 0).sum())
        ax1.scatter([mean_v], [y_idx], color=col, marker="D", s=58, edgecolors="#111111", linewidths=0.9, zorder=4)
        ax1.text(vals.max() + 0.03, y_idx, f"{pos_n}/{len(vals)} ({mean_v:+.3f})", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222")

    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels)
    ax1.set_xlim(min_x - 0.08, max_x + 0.36)
    ax1.set_title("(a) Severe-Congestion Single-Factor +MDP Gains (12 Unique Suites)")
    ax1.set_xlabel("Net Utility Gain at Cap=1/3, c_ask=1.5 (Diamonds = 12-Suite Mean)")
    ax1.grid(axis="x", alpha=0.25)

    # Panel (b): Matched 2C-Self Minimax Regret Frontier across 24-cell & full 96-cell c_ask sweep
    cells_24: List[Dict[str, float]] = []
    for r in attr["part_e_matched_2c_self_attribution"]:
        v = r["vals"]
        cells_24.append({
            "CC+MDP (2C-S)": v["Calibrated-Cascade+MDP (2C-Self)"],
            "JG+MDP (2C-S)": v["Joint-Greedy+MDP (2C-Self)"],
            "ACL+FD+MDP (2C-S)": v[r["acl_2c_key"]],
            "Tri-VoI-MDP (Zero-Oracle)": v["Tri-VoI-MDP (Deploy-Self)"],
        })

    pf = attr["part_f_c_ask_regime_map"]
    policies = [
        ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)", "#009E73"),
        ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)", "#E69F00"),
        ("ACL+FD+MDP (2C-S)", None, "#CC79A7"),
        ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)", "#0072B2"),
    ]
    for pname, pf_key, col in policies:
        u24 = float(np.mean([c[pname] for c in cells_24]))
        wr24 = float(max(max(c.values()) - c[pname] for c in cells_24))
        u96_vals, reg96_vals = [], []
        for r in pf:
            vv = r["vals"]
            k_r = r["acl_2c_key"] if pf_key is None else pf_key
            best96 = max(
                vv["Calibrated-Cascade+MDP (2C-Self)"],
                vv["Joint-Greedy+MDP (2C-Self)"],
                vv[r["acl_2c_key"]],
                vv["Tri-VoI-MDP (Deploy-Self)"],
            )
            u96_vals.append(vv[k_r])
            reg96_vals.append(best96 - vv[k_r])
        u96 = float(np.mean(u96_vals))
        wr96 = float(max(reg96_vals))

        ax2.plot([wr24, wr96], [u24, u96], color=col, ls=":", lw=1.2, alpha=0.65)
        ax2.scatter([wr24], [u24], color=col, marker="o", s=78, edgecolors="#111111", linewidths=0.8, label=f"{pname} (24-cell)", zorder=4)
        ax2.scatter([wr96], [u96], color="white", marker="s", s=72, edgecolors=col, linewidths=2.0, zorder=4)
        if "Tri-VoI-MDP" in pname:
            ax2.annotate(f"24c: ({wr24:.3f}, {u24:.3f})", (wr24, u24), xytext=(wr24 + 0.06, u24 + 0.015), fontsize=8, fontweight="bold", color=col)
            ax2.annotate(f"96c: ({wr96:.3f}, {u96:.3f})", (wr96, u96), xytext=(wr96 + 0.06, u96 - 0.03), fontsize=8, fontweight="bold", color=col)

    ax2.scatter([], [], color="#555555", marker="o", s=55, label="Filled circle = 24-cell (12 suites x 2 caps)")
    ax2.scatter([], [], color="white", marker="s", s=55, edgecolors="#555555", linewidths=1.5, label="Open square = Full 96-cell c_ask sweep")
    ax2.invert_xaxis()
    ax2.set_title("(b) Prop 5: Matched 2C-Self Minimax Regret Frontier")
    ax2.set_xlabel("Worst-Case Regret (Lower is Better; Left-to-Right Inverted)")
    ax2.set_ylabel("Mean Net Utility (Higher is Better)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", frameon=True, fontsize=7.0)

    _save_fig(fig, "fig1_mdp_mechanism_and_regret", figs_dir=figs_dir)


def plot_fig3_efficiency_and_c_ask_phase(up: Dict[str, Any], attr: Dict[str, Any], figs_dir: Path = FIGS_DIR) -> None:
    """Fig 3: (a) Exact SQLite token reduction; (b)-(c) Matched 2C-Self c_ask phase curves."""
    _setup_rc()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), constrained_layout=True)

    # Panel (a): Token savings (Section 6)
    ax = axes[0]
    rows = up["two_call_tok_rows"]
    lbls = [f"{r['suite']}\n{r['model'].replace('-35B-A3B', '')}" for r in rows]
    y = np.arange(len(rows))
    h = 0.36
    tok_full = [r["realized_tok_full"] for r in rows]
    tok_mdp = [r["realized_tok_mdp"] for r in rows]
    ax.barh(y - h / 2, tok_full, height=h, color="#8C9BA5", label="5-Call Tri-VoI-L2D")
    ax.barh(y + h / 2, tok_mdp, height=h, color="#0072B2", label="2-Call Tri-VoI-MDP (Zero-Oracle)")
    for idx, r in enumerate(rows):
        du = r["tri_mdp_util"] - r["tri_full_util"]
        ax.text(
            r["realized_tok_mdp"] + 90,
            idx + h / 2,
            f"-{r['mdp_tok_reduction_pct']:.1f}% ({du:+.2f}u)",
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold",
            color="#005587",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 5800)
    ax.set_title("(a) Realized SQLite Tokens (Sec. 6)")
    ax.set_xlabel("Mean Realized Tokens / Item")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)

    # Panels (b) & (c): c_ask sweeps (Section 9F)
    pf = attr["part_f_c_ask_regime_map"]
    configs = [
        (axes[1], "v2 / DeepSeek-V3.2", "Cap=2", "(b) v2 / DeepSeek (Cap=2, c_ask Sweep)"),
        (axes[2], "MediQ-Holdout / Q3.5->RealDS", "Cap=1/3", "(c) MediQ-Holdout (Cap=1/3, c_ask Sweep)"),
    ]
    series_defs = [
        ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)", "#009E73", "s--"),
        ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)", "#E69F00", "^-."),
        ("ACL+FD+MDP (2C-S)", None, "#CC79A7", "v:"),
        ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)", "#0072B2", "o-"),
    ]
    for ax_sub, s_name, c_reg, title in configs:
        sub = sorted([r for r in pf if r["suite"] == s_name and r["cap_regime"] == c_reg], key=lambda x: x["c_ask"])
        cs = [r["c_ask"] for r in sub]
        for disp, k_name, col, fmt in series_defs:
            ys = [r["vals"][r["acl_2c_key"] if k_name is None else k_name] for r in sub]
            lw = 2.2 if "Tri-VoI-MDP" in disp else 1.5
            ax_sub.plot(cs, ys, fmt, color=col, lw=lw, ms=4.8, label=disp)
        ax_sub.set_title(title)
        ax_sub.set_xlabel("Clarification Cost $c_{\\mathrm{ask}}$")
        ax_sub.set_ylabel("Mean Net Utility")
        ax_sub.set_xticks([0.5, 1.5, 3.0, 4.5])
        ax_sub.grid(alpha=0.25)
        ax_sub.legend(loc="lower left", frameon=True, fontsize=7.2)

    _save_fig(fig, "fig3_efficiency_and_c_ask_phase", figs_dir=figs_dir)


def plot_fig4_mediq_disjoint_clinical_blind(mtd: Dict[str, Any], figs_dir: Path = FIGS_DIR) -> None:
    """Fig 4: Organ-system-disjoint MediQ-Test-Disjoint Scope-of-Practice Triage Setup A (Protocols I/II/III + Setup B)."""
    _setup_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={"width_ratios": [1.32, 1.0]}, constrained_layout=True)

    # Panel (a): Setup A Protocol I across 4 regimes
    regs = ["Cap=2, c=1.5", "Cap=2, c=3.0", "Cap=1/3, c=1.5", "Cap=1/3, c=3.0"]
    sa = mtd.get("protocol_independent_clarify") or mtd["setup_qwen35_to_real_ds"]
    methods_a = [
        ("KL-PBD+ (Warm)", "KL-PBD+ (Warm)", "#7F7F7F"),
        ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)", "#009E73"),
        ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)", "#E69F00"),
        ("ACL+FD+MDP (2C-S)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "#CC79A7"),
        ("Tri-VoI-L2D", "Tri-VoI-L2D", "#D55E00"),
        ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)", "#0072B2"),
    ]
    x = np.arange(len(regs))
    w = 0.13
    for i, (disp, mkey, col) in enumerate(methods_a):
        vals = [sa[rg]["methods"][mkey]["mean_utility"] for rg in regs]
        offset = (i - (len(methods_a) - 1) / 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w * 0.92, color=col, label=disp)
        if "Tri-VoI-MDP" in disp:
            for b, val in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.06, f"{val:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#005587")

    l15 = sa["Cap=1/3, c=1.5"]["family_a_primary"]["vs_tri_voi_l2d"]
    l30 = sa["Cap=1/3, c=3.0"]["family_a_primary"]["vs_tri_voi_l2d"]
    ax1.annotate(
        f"Severe congestion vs. Tri-VoI-L2D (Holm):\n"
        f"{l15['delta_mean']:+.3f} (holm p={l15['holm_p']:.4f}) at c=1.5\n"
        f"{l30['delta_mean']:+.3f} (holm p={l30['holm_p']:.4f}) at c=3.0",
        xy=(2.0 + 2.5 * w, sa["Cap=1/3, c=1.5"]["methods"]["Tri-VoI-MDP (Deploy-Self)"]["mean_utility"]),
        xytext=(1.55, 4.35),
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F7FC", edgecolor="#0072B2"),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(regs)
    ax1.set_ylim(0, 5.25)
    ax1.set_title("(a) Setup A Protocol I (Qwen3.5 -> Real DeepSeek, Deterministic)")
    ax1.set_ylabel("Mean Net Utility (N_test = 180, Disjoint Organs)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, ncol=2, fontsize=6.8)

    # Panel (b): Protocol Sensitivity (I / II / III) on Setup A + Setup B Parity
    p_ind = mtd["protocol_independent_clarify"]
    p_shd = mtd["protocol_shared_handoff"]
    p_rwk = mtd["protocol_rework_charged"]
    sb = mtd["setup_deepseek_generalist"]

    groups_b = [
        ("Setup A\nProto I (Indep)", p_ind["Cap=2, c=1.5"]["methods"]),
        ("Setup A\nProto II (Shared)", p_shd["Cap=2, c=1.5"]["methods"]),
        ("Setup A\nProto III (Rework)", p_rwk["Cap=2, c=1.5"]["methods"]),
        ("Setup B\nCap=1/3, c=1.5", sb["Cap=1/3, c=1.5"]["methods"]),
    ]
    methods_b = [
        ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)", "#009E73"),
        ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)", "#E69F00"),
        ("ACL+FD+MDP (2C-S)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "#CC79A7"),
        ("Tri-VoI-L2D (2C-S)", "Tri-VoI-L2D (2C-Self)", "#D55E00"),
        ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)", "#0072B2"),
    ]
    xb = np.arange(len(groups_b))
    wb = 0.15
    for i, (disp, mkey, col) in enumerate(methods_b):
        vals = [gm[mkey]["mean_utility"] for _, gm in groups_b]
        offset = (i - (len(methods_b) - 1) / 2.0) * wb
        bars = ax2.bar(xb + offset, vals, width=wb * 0.92, color=col, label=disp)
        if "Tri-VoI-MDP" in disp:
            for b, val in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2.0, val + 0.06, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#005587")

    mdp_c2 = p_ind["Cap=2, c=1.5"]["methods"]["Tri-VoI-MDP (Deploy-Self)"]
    mdp_sv = p_ind["Cap=1/3, c=1.5"]["methods"]["Tri-VoI-MDP (Deploy-Self)"]
    ax2.text(
        0.97,
        0.96,
        "Proto I Metrics (Tri-VoI-MDP):\n"
        f"Cap=2: MedAcc {mdp_c2['raw_answer_acc_pct']:.1f}% | EscRec {mdp_c2['scope_escalation_recall_pct']:.1f}%\n"
        f"Cap=1/3: MedAcc {mdp_sv['raw_answer_acc_pct']:.1f}% | EscRec {mdp_sv['scope_escalation_recall_pct']:.1f}%",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([g for g, _ in groups_b], fontsize=7.8)
    ax2.set_ylim(0, 5.25)
    ax2.set_title("(b) Specialist Protocol Sensitivity & Setup B Parity")
    ax2.set_ylabel("Mean Net Utility")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, fontsize=6.8)

    _save_fig(fig, "fig4_mediq_disjoint_clinical_blind", figs_dir=figs_dir)


def generate_figures(results_dir: Path = RESULTS_DIR, figs_dir: Path | None = None) -> None:
    out_figs = figs_dir or (results_dir / "figs")
    attr = _load("attribution_and_dedup_audit.json", results_dir=results_dir)
    up = _load("deploy_self_canonical_upgrade.json", results_dir=results_dir)
    mtd = _load("mediq_test_disjoint_eval.json", results_dir=results_dir)
    plot_fig1_mdp_mechanism_and_regret(attr, figs_dir=out_figs)
    plot_fig3_efficiency_and_c_ask_phase(up, attr, figs_dir=out_figs)
    plot_fig4_mediq_disjoint_clinical_blind(mtd, figs_dir=out_figs)
    print(f"Saved {out_figs}/fig{{1_mdp_mechanism_and_regret,3_efficiency_and_c_ask_phase,4_mediq_disjoint_clinical_blind}}.{{pdf,png}}")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Generate IJCAI 2027 Figures 1, 3, 4")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--figs-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_figures(results_dir=args.results_dir, figs_dir=args.figs_dir)


if __name__ == "__main__":
    main()
