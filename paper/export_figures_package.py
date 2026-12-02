# -*- coding: utf-8 -*-
"""Export a standalone, self-contained figures package for the CoVoI IJCAI 2027 paper.

Creates d:/research/cscwd_tri_voi/paper/figures_package/ with:
  1_figures/                  - Final vector PDFs and 300dpi PNGs (EN + ZH)
  2_editable/                 - Editable vector SVGs (text preserved), plotting scripts, and per-panel CSVs
  3_figure_data_descriptions/ - Exact programmatic descriptions of every plotted datum, caption, and takeaway
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
PAPER_DIR = BASE_DIR / "paper"
PKG_DIR = PAPER_DIR / "figures_package"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

import generate_paper_assets_en as gen_en  # noqa: E402
import generate_paper_assets_zh as gen_zh  # noqa: E402


def _write_csv(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _export_svgs(mod: Any, svg_dir: Path, is_en: bool) -> List[str]:
    """Run the exact figure generators with svg.fonttype='none' so text stays editable in AI/Inkscape/Figma."""
    svg_dir.mkdir(parents=True, exist_ok=True)
    orig_save = mod._audit_and_save
    exported: List[str] = []

    def _save_with_svg(fig: plt.Figure, spec: Any, stem: str) -> Path:
        plt.rcParams["svg.fonttype"] = "none"
        out_svg = svg_dir / f"{stem}.svg"
        fig.savefig(out_svg, format="svg", bbox_inches="tight", pad_inches=0.015)
        exported.append(out_svg.name)
        plt.close(fig)
        return out_svg

    mod._audit_and_save = _save_with_svg
    try:
        attr = mod._load("attribution_and_dedup_audit.json")
        up = mod._load("deploy_self_canonical_upgrade.json")
        tv = mod._load("theory/theory_verification.json")
        hard = mod._load_hardening()
        v2 = mod._load_v2()
        v3 = mod._load_v3()

        mod.make_fig1_teaser(v2, attr)
        mod.make_fig2_theory(tv, hard, v3)
        mod.make_fig3_public_domains(v2)
        mod.make_fig4_efficiency_phase_fpr(up, v2, hard)
        mod.make_figS1_ablation_2x2(hard)
        mod.make_figS2_adapt_and_oob(v2)
    finally:
        mod._audit_and_save = orig_save
    return exported


def main() -> None:
    # Clean & create directory skeleton
    for sub in [
        PKG_DIR / "1_figures" / "en",
        PKG_DIR / "1_figures" / "zh",
        PKG_DIR / "2_editable" / "svg_en",
        PKG_DIR / "2_editable" / "svg_zh",
        PKG_DIR / "2_editable" / "scripts",
        PKG_DIR / "2_editable" / "data_csv",
        PKG_DIR / "3_figure_data_descriptions",
    ]:
        sub.mkdir(parents=True, exist_ok=True)

    stems_base = [
        "fig1_teaser_coupling",
        "fig2_theory_regimes",
        "fig3_public_domains",
        "fig4_efficiency_and_phase",
        "figS1_ablation_2x2",
        "figS2_adapt_and_oob",
    ]

    # 1. Copy final PDFs & 300dpi PNGs
    for lang in ("en", "zh"):
        for base in stems_base:
            stem = f"{base}_{lang}"
            shutil.copy2(PAPER_DIR / "figs" / f"{stem}.pdf", PKG_DIR / "1_figures" / lang / f"{stem}.pdf")
            shutil.copy2(PAPER_DIR / "figs" / "previews" / f"{stem}.png", PKG_DIR / "1_figures" / lang / f"{stem}.png")

    # 2a. Export editable SVGs (text preserved as editable text nodes)
    svgs_en = _export_svgs(gen_en, PKG_DIR / "2_editable" / "svg_en", is_en=True)
    svgs_zh = _export_svgs(gen_zh, PKG_DIR / "2_editable" / "svg_zh", is_en=False)

    # 2b. Copy editable plotting scripts
    shutil.copy2(PAPER_DIR / "generate_paper_assets_en.py", PKG_DIR / "2_editable" / "scripts" / "generate_paper_assets_en.py")
    shutil.copy2(PAPER_DIR / "generate_paper_assets_zh.py", PKG_DIR / "2_editable" / "scripts" / "generate_paper_assets_zh.py")
    shutil.copy2(
        PAPER_DIR / "tools" / "nature-figure-craft" / "nature-figure-production" / "assets" / "nature_style.py",
        PKG_DIR / "2_editable" / "scripts" / "nature_style.py",
    )

    # Load frozen JSONs for exact CSVs & descriptions
    attr = gen_en._load("attribution_and_dedup_audit.json")
    up = gen_en._load("deploy_self_canonical_upgrade.json")
    tv = gen_en._load("theory/theory_verification.json")
    hard = gen_en._load_hardening()
    v2 = gen_en._load_v2()
    v3 = gen_en._load_v3()

    csv_dir = PKG_DIR / "2_editable" / "data_csv"
    desc_dir = PKG_DIR / "3_figure_data_descriptions"

    # ---- Fig 1 CSVs ----
    wp1 = v2["wp1_exact_drain_public"]
    m1a = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["methods"]
    fig1a_rows = [
        ["Direct-ACT", "External baseline", m1a["Direct-ACT"]["mean_utility"]],
        ["KL-PBD+", "External baseline", m1a["KL-PBD+ (Warm, 2C)"]["mean_utility"]],
        ["NetVoI+DP", "External baseline", m1a["ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"]["mean_utility"]],
        ["SC-Naor (5C)", "External baseline", m1a["Tri-VoI-L2D"]["mean_utility"]],
        ["Joint-Greedy+DP", "Internal ablation", m1a["Joint-Greedy+MDP (2C-Self)"]["mean_utility"]],
        ["Cascade+DP (w/o S1 Gate)", "Internal ablation (hatched)", m1a["Calibrated-Cascade+MDP (2C-Self)"]["mean_utility"]],
        ["CoVoI (Ours)", "Proposed method", m1a["Tri-VoI-MDP (Deploy-Self)"]["mean_utility"]],
    ]
    _write_csv(csv_dir / "fig1a_contractnli_congestion.csv", ["method", "category", "mean_net_utility"], fig1a_rows)

    f96 = attr["part_f_summary_96_shared"]
    cnp1 = wp1["cnli_8cell_exact"]["Protocol_I"]["summary_4pool"]
    fig1b_rows = [
        ["NetVoI+DP", f96["ACL+FD+MDP (2C-S)"]["worst_regret"], cnp1["NetVoI+DP"]["worst_regret"]],
        ["Joint-Greedy+DP", f96["JG+MDP (2C-S)"]["worst_regret"], cnp1["Joint-Greedy+DP"]["worst_regret"]],
        ["Cascade+DP", f96["CC+MDP (2C-S)"]["worst_regret"], cnp1["Cascade+DP"]["worst_regret"]],
        ["CoVoI (Ours)", f96["Tri-VoI-MDP (Zero-Oracle)"]["worst_regret"], cnp1["CoVoI (2D)"]["worst_regret"]],
    ]
    _write_csv(csv_dir / "fig1b_worst_regret.csv", ["method", "worst_regret_96cell", "worst_regret_legal_proto1_8cell"], fig1b_rows)

    # ---- Fig 2 CSVs ----
    t1 = tv["theorem_1"]
    th = hard["theory_fig2_verification"]
    f2a = v3["fig2a_mild_rework"]
    fig2a_rows = [
        [int(q), std, mc, se, rw]
        for q, std, mc, se, rw in zip(
            t1["q_int"], t1["evoi_cal_std"], th["matched_mc_mean"], th["matched_mc_se"], f2a["evoi_cal_rework_mild_int"]
        )
    ]
    _write_csv(csv_dir / "fig2a_evoi_regimes.csv", ["queue_Q", "evoi_closed_form", "mc_200seed_mean", "mc_200seed_se", "evoi_rework_delta2"], fig2a_rows)

    shs = th["shadow_phase1_q0_to_q46"]
    _write_csv(csv_dir / "fig2b_shadow_price.csv", ["queue_q", "shadow_price_DeltaV25_phase1"], [[i, v] for i, v in enumerate(shs)])

    t3_rows = tv["theorem_3"]["stream_mu_rows"]
    fig2c_rows = [
        [r["mu"], r["l2d_mean_q"], r["l2d_util"], r["tri_mean_q"], r["tri_util"], r["mdp_mean_q"], r["mdp_util"]]
        for r in t3_rows
    ]
    _write_csv(
        csv_dir / "fig2c_service_rate_queue.csv",
        ["service_rate_mu", "defer_only_mean_q", "defer_only_util", "sc_naor_mean_q", "sc_naor_util", "covoi_mean_q", "covoi_util"],
        fig2c_rows,
    )

    # ---- Fig 3 CSV ----
    groups = [
        ("P-I (2/2)", "protocol_independent_clarify", "Cap=2, c=1.5"),
        ("P-I (1/3)", "protocol_independent_clarify", "Cap=1/3, c=1.5"),
        ("P-II (2/2)", "protocol_shared_handoff", "Cap=2, c=1.5"),
        ("P-II (1/3)", "protocol_shared_handoff", "Cap=1/3, c=1.5"),
        ("P-III (2/2)", "protocol_rework_charged", "Cap=2, c=1.5"),
        ("P-III (1/3)", "protocol_rework_charged", "Cap=1/3, c=1.5"),
    ]
    m3_keys = [
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
        ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
        ("SC-Naor (5C)", "Tri-VoI-L2D"),
        ("CoVoI (Ours)", "Tri-VoI-MDP (Deploy-Self)"),
    ]
    fig3_rows = []
    for dom_lbl, dom_key in [("MediQ-Test-Disjoint (N=180)", "mediq_setup_a"), ("ContractNLI-Triage (N=300)", "contractnli_setup_a")]:
        for glbl, pk, reg in groups:
            ms = wp1[dom_key][pk][reg]["methods"]
            fig3_rows.append([dom_lbl, glbl] + [ms[mk]["mean_utility"] for _, mk in m3_keys])
    _write_csv(csv_dir / "fig3_public_domains.csv", ["domain", "protocol_cap"] + [d for d, _ in m3_keys], fig3_rows)

    # ---- Fig 4 CSVs ----
    cn_m = wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]
    mt_m = wp1["mediq_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]["methods"]
    fig4a_rows = [
        ["v1-Clean", up["two_call_tok_rows"][0]["realized_tok_full"], up["two_call_tok_rows"][0]["realized_tok_full_lazy"],
         up["two_call_tok_rows"][0]["realized_tok_mdp"], up["two_call_tok_rows"][0]["realized_tok_mdp_lazy"]],
        ["v2 (DS)", up["two_call_tok_rows"][4]["realized_tok_full"], up["two_call_tok_rows"][4]["realized_tok_full_lazy"],
         up["two_call_tok_rows"][4]["realized_tok_mdp"], up["two_call_tok_rows"][4]["realized_tok_mdp_lazy"]],
        ["MediQ-Test-Disjoint", mt_m["Tri-VoI-L2D"]["mean_generalist_tokens_eager"], mt_m["Tri-VoI-L2D"]["mean_generalist_tokens_lazy"],
         mt_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_eager"], mt_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_lazy"]],
        ["ContractNLI-Triage", cn_m["Tri-VoI-L2D"]["mean_generalist_tokens_eager"], cn_m["Tri-VoI-L2D"]["mean_generalist_tokens_lazy"],
         cn_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_eager"], cn_m["Tri-VoI-MDP (Deploy-Self)"]["mean_generalist_tokens_lazy"]],
    ]
    fig4a_rows_ext = [
        r + [round((1.0 - r[3] / r[1]) * 100, 1), round((1.0 - r[4] / r[2]) * 100, 1)]
        for r in fig4a_rows
    ]
    _write_csv(
        csv_dir / "fig4a_token_reduction.csv",
        ["dataset", "sc_naor_eager_tok", "sc_naor_lazy_tok", "covoi_eager_tok", "covoi_lazy_tok", "eager_reduction_pct", "lazy_reduction_pct"],
        fig4a_rows_ext,
    )

    cells_4b = wp1["cnli_8cell_exact"]["Protocol_I"]["cells"]
    fig4b_rows = [
        [c["cap_regime"], c["c_ask"], c["CoVoI (2D)"], c["Cascade+DP"], c["Joint-Greedy+DP"], c["KL-PBD+"]]
        for c in sorted(cells_4b, key=lambda z: (z["cap_regime"], z["c_ask"]))
    ]
    _write_csv(csv_dir / "fig4b_cask_sweep.csv", ["cap_regime", "c_ask", "CoVoI", "Cascade+DP", "Joint-Greedy+DP", "KL-PBD+"], fig4b_rows)

    iv = hard["b2_prop5b_audit_and_intervention"]["intervention_curves"]
    fig4c_rows = []
    for curve_name in ["ContractNLI (Q3.5->DS, Cap=1/3)", "ContractNLI (Q3.5->DS, Cap=2)", "v1-Clean (Q3.5, Cap=1/3)"]:
        for r in iv[curve_name]:
            fig4c_rows.append([
                curve_name, r["injected_fpr"], r["realized_eta_ovr"], r["delta_u_stage2_switch"],
                r["theo_eta_star"], r["local_eta_star_mean"], r["delta_u"],
            ])
    _write_csv(
        csv_dir / "fig4c_fpr_stage2_switch.csv",
        ["curve", "injected_fpr", "realized_eta_ovr", "delta_net_s2_switch", "theo_eta_star", "local_eta_star_mean", "end_to_end_delta_u"],
        fig4c_rows,
    )

    # ---- Fig S1 & S2 CSVs ----
    b1s = hard["b1_2x2_disentanglement"]["summary"]
    s1_methods = [
        ("1D-SC (Naor)", "1D-SC (4C) + Naor"),
        ("CoVoI-Merged (Naor)", "1D-Merged (2C) + Naor"),
        ("CoVoI-Merged (2-Bucket+DP)", "1D-Merged (2C) + MDP"),
        ("CoVoI (Naor)", "2D-Disentangled (2C) + Naor"),
        ("CoVoI (2D+DP)", "2D-Disentangled (2C) + MDP"),
    ]
    figS1_rows = [[disp, b1s["Cap=2, c=1.5"][k], b1s["Cap=1/3, c=1.5"][k]] for disp, k in s1_methods]
    _write_csv(csv_dir / "figS1_ablation_2x2.csv", ["method", "cap_2_2_mean_util", "cap_1_3_mean_util"], figS1_rows)

    sc = v2["wp2_adaptive_granularity"]["ncal_scaling"]
    figS2a_rows = []
    for ck in ("Cap=2/2", "Cap=1/3"):
        for r in sc[ck]:
            figS2a_rows.append([ck, r["n_cal"], r["mean_2d"], r["mean_1d"], r["mean_adapt"]])
    _write_csv(csv_dir / "figS2a_ncal_scaling.csv", ["cap_regime", "n_cal", "CoVoI_2D", "CoVoI_Merged_1D", "CoVoI_Adapt"], figS2a_rows)

    s28 = v2["wp3_thm2_oob_and_guard"]["summary_28"]
    figS2b_rows = []
    for rkey in ("thm2_oob_s2_to_s2", "thm2_oob_s2_to_jg", "naive_oob_jg_to_jg"):
        for pt in s28["roc_curves"][rkey]:
            figS2b_rows.append([rkey, round(pt["fpr"], 4), round(pt["tpr"], 4)])
    _write_csv(csv_dir / "figS2b_oob_roc.csv", ["predictor", "fpr", "tpr"], figS2b_rows)

    # 3. Generate detailed figure data descriptions (per-figure + master summary)
    def _md_table(headers: List[str], rows: List[List[Any]]) -> str:
        out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for r in rows:
            out.append("| " + " | ".join(str(x) for x in r) + " |")
        return "\n".join(out)

    d1 = f"""# Figure 1 — Mainline Teaser & Cross-Cost Worst-Case Regret (`fig1_teaser_coupling`)

- **英文图注**: **CoVoI** maintains mainline robustness under unified exact periodic-drain feedback and cross-cost sweeps. **a**, On severely congested `ContractNLI` ($\\mathrm{{Cap}}=1/3, c_{{\\mathrm{{ask}}}}=1.5$), **CoVoI** significantly outperforms all external baselines while matching the ungated internal ablation `Cascade+DP` (hatched) without blind-asking overhead. **b**, Across 96-cell stress and 8-cell Legal Protocol I sweeps, **CoVoI** achieves the lowest empirical worst-case regret.
- **中文图注**: **CoVoI** 在统一精确排空反馈与跨成本扫频中保持主线稳健优势。**a**, `ContractNLI` 严重拥塞（统一精确反馈，$\\mathrm{{Cap}}=1/3, c_{{\\mathrm{{ask}}}}=1.5$）下 **CoVoI** 显著领先全部外部基线，且在省去盲问开销下与无门控同源上界（斜纹消融 `Cascade+DP`）持平；**b**, 跨澄清成本 96 格与法律协议 I 8 格扫频中，**CoVoI** 取得最低经验最坏后悔。

## Panel a: ContractNLI Severe Congestion (Exact Periodic Drain, Cap=1/3, c_ask=1.5)
- 横轴：平均净效用（越高越好）；纵轴：7 个无上帝视角方法（`Cascade+DP` 为斜纹内部消融，`CoVoI` 为主色实心深蓝）。
{_md_table(["Method", "Category", "Mean Net Utility"], fig1a_rows)}

## Panel b: Cross-Cost Empirical Worst-Case Regret (Lower is Better)
- 横轴：同构 `2-Call` 策略池；纵轴：经验最坏后悔（96 格压力扫频 + 法律协议 I 8 格扫频）。
{_md_table(["Method", "96-Cell Worst Regret", "Legal Proto I 8-Cell WR"], fig1b_rows)}

## 核心结论
1. 高拥塞法律域下 `CoVoI`（**2.919**）领先外部排队前沿 `KL-PBD+`（1.117）达 **+1.802**，且与无一阶段门控的内部消融 `Cascade+DP`（2.916）持平而无盲问开销。
2. 跨成本扫频中 `CoVoI` 同时保持 96 格（**0.72**）与法律协议 I 8 格（**0.02**）最低最坏后悔。
"""

    tb = v3["thm1_exact_bounds"]
    d2 = f"""# Figure 2 — Analytical Regimes, Bellman Shadow Price, and Queue Relief (`fig2_theory_regimes`)

- **英文图注**: Analytical regimes and periodic-drain shadow prices accurately predict queue dynamics. **a**, Proposition 1 three-regime EVOI matches 200-seed MC (MAE $=0.026$), with mild rework ($\\Delta_{{\\mathrm{{rw}}}}=2.0, Q_1^{{*,\\mathrm{{rw}}}}=2.97$) exhibiting the full left-shifted three-regime curve. **b**, Theorem 1 shadow price over $q=0..46$ verifies sub-capacity positivity ($0.807$ at $q=1<C$) and exact saturation ($q\\ge 41$, inside tight drain bound $40.47$ and sufficient bound $66.47$). **c**, As $\\mu$ tightens, **CoVoI** relieves backlog $\\bar{{Q}}$ and raises net utility $U$.
- **中文图注**: 理论相变与周期排空影子价格精确预测队列响应。**a**, 命题 1 三分支 EVOI 呈非单调相变，同参数 200 种子 MC 与闭式曲线一致（MAE $=0.026$），并以温和返工示例（$\\Delta_{{\\mathrm{{rw}}}}=2.0$，$Q_1^{{*,\\mathrm{{rw}}}}=2.97$）完整展示三区间左移；**b**, 定理 1 影子价格在 $q=0..46$ 上验证亚容量非零（$q=1<C$ 为 $0.807$）与大队列精确归零（$q\\ge 41$，位于排空紧界 $40.47$ 与充分界 $66.47$ 内）；**c**, 服务率 $\\mu$ 下降时，**CoVoI** 显著压低积压并提升净效用 $U$。

## Panel a: Proposition 1 Three-Regime EVOI (v1-Clean Calibrated, Q1*=5.32, Q2*=12.94, Q1*,rw=2.97)
- 同参数 200 种子 MC 与闭式曲线 MAE = **{th['matched_mc_mae']}**；温和返工 $\\Delta_{{\\mathrm{{rw}}}}=2.0$ 解析误差 $<1.11\\times 10^{{-15}}$。
{_md_table(["Q", "Closed-Form EVOI", "200-Seed MC Mean", "MC SE", "Mild Rework (Delta_rw=2.0)"], fig2a_rows)}

## Panel b: Theorem 1 Bellman Shadow Price $\\Delta V_{{25}}(1, q)$ ($C=2, I=2, \\phi'=1$)
- 关键核验点：$q=0 \\to {shs[0]}$, 亚容量 $q=1<C \\to$ **{shs[1]}**（严格非零），峰值 $q=15 \\to$ **{max(shs)}**，首次精确归零 $q=$ **{tb['first_zero_q_ph1']}**；单步阈值 $Q_{{\\max}}^{{\\mathrm{{defer}}}}={tb['q_max_4branch']:.2f}$，周期排空紧界 $= {tb['tight_drain_bound']}$（$D(25,1)=12$），无周期充分界 $= {tb['period_free_sufficient_bound']}$。
- 完整 47 点序列见 `2_editable/data_csv/fig2b_shadow_price.csv`。

## Panel c: Service-Rate $\\mu$ Queue Relief (`v1-Clean`)
{_md_table(["mu", "Defer-Only Q", "Defer-Only U", "SC-Naor Q", "SC-Naor U", "CoVoI Q", "CoVoI U"], fig2c_rows)}
"""

    d3 = f"""# Figure 3 — Dual Public Blind Domains Under Unified Exact Periodic-Drain Feedback (`fig3_public_domains`)

- **英文图注**: Unified exact periodic-drain selective feedback across both public blind domains ($c_{{\\mathrm{{ask}}}}=1.5$). **a**, Clinical `MediQ-Test-Disjoint` ($N=180$, zero organ overlap). **b**, Legal `ContractNLI-Triage` ($N=300$, where **CoVoI** substantially outperforms queue-only baselines under severe congestion).
- **中文图注**: 统一精确周期排空选择性反馈下，**CoVoI** 在双公开域高拥塞场景均居帕累托前沿（$c_{{\\mathrm{{ask}}}}=1.5$）。**a**, 临床 `MediQ-Test-Disjoint`（$N=180$，零器官重合）；**b**, 法律 `ContractNLI-Triage`（$N=300$，高拥塞大幅领先外部纯排队基线）。

## All 12 Symmetric Columns (6 Clinical + 6 Legal)
{_md_table(["Domain", "Protocol (C/I)", "KL-PBD+", "NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "SC-Naor (5C)", "CoVoI (Ours)"], fig3_rows)}
"""

    d4 = f"""# Figure 4 — Token Efficiency, Clarification-Cost Sweep, and Controlled Stage-2 FPR Reversal (`fig4_efficiency_and_phase`)

- **英文图注**: **CoVoI** cuts front-end tokens, backs off under high asking costs, and exhibits exact Stage-2 reversal. **a**, Matched generalist token reductions (52.5%--66.0%). **b**, Adaptive backoff across $c_{{\\mathrm{{ask}}}}$ on `ContractNLI` Protocol I. **c**, Controlled FPR intervention measuring Theorem 2's counterfactual Stage-2 switch $\\Delta_{{\\mathrm{{net}}}}^{{\\mathrm{{S2}}}}$ against analytical precision thresholds.
- **中文图注**: **CoVoI** 实现前端推理减负、高成本退避与精确的二阶段开关反转。**a**, 同口径全科 Token 削减 52.5%--66.0%；**b**, 统一精确反馈下 `ContractNLI` 协议 I 随 $c_{{\\mathrm{{ask}}}}$ 升高的自适应退避；**c**, 受控 FPR 干预下的定理 2 反事实二阶段开关净差 $\\Delta_{{\\mathrm{{net}}}}^{{\\mathrm{{S2}}}}$ 及其精确率临界阈值参考线。

## Panel a: Matched Generalist Token Reduction (Tokens / Item)
{_md_table(["Dataset", "SC-Naor Eager", "SC-Naor Lazy", "CoVoI Eager", "CoVoI Lazy", "Eager Cut %", "Lazy Cut %"], fig4a_rows_ext)}

## Panel b: ContractNLI Protocol I Clarification-Cost $c_{{\\mathrm{{ask}}}}$ Sweep (Exact Drain)
{_md_table(["Cap", "c_ask", "CoVoI", "Cascade+DP", "Joint-Greedy+DP", "KL-PBD+"], fig4b_rows)}

## Panel c: Controlled Stage-2 FPR Intervention (Counterfactual Stage-2 Switch $\\Delta_{{\\mathrm{{net}}}}^{{\\mathrm{{S2}}}}$)
- 理论临界竖虚线：$\\eta^*_{{\\mathrm{{CNLI}}}} = {iv['ContractNLI (Q3.5->DS, Cap=1/3)'][1]['theo_eta_star']:.2f}$， $\\bar{{\\eta}}^*_{{\\mathrm{{v1}}}} = {iv['v1-Clean (Q3.5, Cap=1/3)'][3]['local_eta_star_mean']:.2f}$（置于上方空白区 $y=+0.62$，与图例零重叠）。
{_md_table(["Curve", "Injected FPR", "Realized eta_ovr", "Delta_net^S2", "Theo eta*", "Local eta* mean", "End-to-End Delta_u"], fig4c_rows)}
"""

    dS1 = f"""# Supplementary Figure S1 — 2x2 Disentanglement x Bellman Pricing Ablation (`figS1_ablation_2x2`)

- **英文图注**: Experiment B1: $2\\times 2$ structured diagnosis $\\times$ Bellman pricing ablation across 4 representative suites. **CoVoI (2D)** leads at $\\mathrm{{Cap}}=2/2$ (4.85), while lower-variance `CoVoI-Merged` edges ahead at $\\mathrm{{Cap}}=1/3$ (3.95 vs. 3.74).
- **中文图注**: 实验 B1：结构化诊断 $\\times$ Bellman 动态定价的严格 $2\\times 2$ 消融均值。`Cap=2/2` 下 **CoVoI (2D)** 居首（4.85）；`Cap=1/3` 下小样本校准降方差变体 `CoVoI-Merged` 略高（3.95 vs. 3.74）。

## 4-Suite Mean Net Utility
{_md_table(["Method", "Cap=2/2 Mean", "Cap=1/3 Mean"], figS1_rows)}
"""

    dS2 = f"""# Supplementary Figure S2 — Calibration Scaling & Zero-Leakage OOB Reversal ROC (`figS2_adapt_and_oob`)

- **英文图注**: Adaptive granularity and Theorem 2 OOB forward validation. **a**, $N_{{\\mathrm{{cal}}}}\\in\\{{24,36,48,60\\}}$ scaling under exact periodic drain: `CoVoI-Adapt` tracks 2D at $\\mathrm{{Cap}}=2/2$ and 2-bucket Merged at $\\mathrm{{Cap}}=1/3$. **b**, Zero-leakage reversal ROC across all 28 severe-congestion cells: Theorem-2 isolated `OOB_S2` reaches AUROC $0.877$ (S2 target) and $0.909$ (end-to-end JG target).
- **中文图注**: WP2 与 WP3 核心扩展验证。**a**, $N_{{\\mathrm{{cal}}}}\\in\\{{24,36,48,60\\}}$ 分层子采样缩放曲线（统一精确排空反馈，4 代表套件均值）；**b**, 全部 28 个高拥塞单元上的零泄漏前瞻反转 ROC 曲线。

## Panel a: Calibration Size $N_{{\\mathrm{{cal}}}}$ Scaling (4-Suite Exact Drain Mean)
{_md_table(["Cap", "N_cal", "CoVoI (2D)", "CoVoI-Merged (1D)", "CoVoI-Adapt (OOF)"], figS2a_rows)}

## Panel b: Zero-Leakage Forward Reversal ROC Summary (28 Severe-Congestion Cells)
- **Theorem-2 Isolated `OOB_S2 -> S2`**: Acc **{s28['thm2_oob_s2_to_s2']['correct']}/28 ({s28['thm2_oob_s2_to_s2']['acc']*100:.1f}%)**, BA **{s28['thm2_oob_s2_to_s2']['balanced_acc']*100:.1f}%**, AUROC **{s28['thm2_oob_s2_to_s2']['auroc']:.3f}**
- **Theorem-2 Isolated `OOB_S2 -> JG`**: Acc **{s28['thm2_oob_s2_to_jg']['correct']}/28 ({s28['thm2_oob_s2_to_jg']['acc']*100:.1f}%)**, BA **{s28['thm2_oob_s2_to_jg']['balanced_acc']*100:.1f}%**, AUROC **{s28['thm2_oob_s2_to_jg']['auroc']:.3f}**
- **Naive `OOB_JG -> JG`**: Acc {s28['naive_oob_jg_to_jg']['correct']}/28 ({s28['naive_oob_jg_to_jg']['acc']*100:.1f}%), BA {s28['naive_oob_jg_to_jg']['balanced_acc']*100:.1f}%, AUROC {s28['naive_oob_jg_to_jg']['auroc']:.3f}
- **Static Plug-in Operating Point**: Acc {s28['static_to_jg']['correct']}/28 ({s28['static_to_jg']['acc']*100:.1f}%), BA {s28['static_to_jg']['balanced_acc']*100:.1f}%, AUROC {s28['static_to_jg']['auroc']:.3f}
- 完整 ROC 坐标点见 `2_editable/data_csv/figS2b_oob_roc.csv`。
"""

    for fname, txt in [
        ("fig1_description.md", d1),
        ("fig2_description.md", d2),
        ("fig3_description.md", d3),
        ("fig4_description.md", d4),
        ("figS1_description.md", dS1),
        ("figS2_description.md", dS2),
    ]:
        (desc_dir / fname).write_text(txt, encoding="utf-8")

    master_md = "\n\n---\n\n".join([d1, d2, d3, d4, dS1, dS2])
    (desc_dir / "ALL_FIGURES_DATA_SUMMARY.md").write_text(master_md, encoding="utf-8")

    readme = """# CoVoI Paper Figures Package (`paper/figures_package/`)

本目录汇总论文（正文 Fig 1–4 + 补充材料 Fig S1–S2，共 6 张图、13 个子图）所需的全部独立图表资产，分为三部分：

## 1. `1_figures/` — 图本身（可直接插稿与预览）
- `en/`: 英文 IJCAI 2027 投稿版（每张图含矢量 `.pdf` + 300dpi 高清 `.png`）
- `zh/`: 中文审阅版（每张图含矢量 `.pdf` + 300dpi 高清 `.png`）

## 2. `2_editable/` — 可编辑文件（支持二次排版与重绘）
- `svg_en/` 与 `svg_zh/`: 保留可编辑文字节点（`svg.fonttype = 'none'`）的矢量 `.svg` 文件，可直接拖入 **Adobe Illustrator / Inkscape / Figma / PowerPoint** 修改字体、位置、配色或标注。
- `scripts/`: 原始绘图脚本 `generate_paper_assets_en.py`、`generate_paper_assets_zh.py` 及配色/字号规范库 `nature_style.py`。
- `data_csv/`: 全部 12 份按子图拆分的精确原始数据 `.csv`（UTF-8 BOM，Excel / Origin / GraphPad Prism / Python 可直接打开重绘）。

## 3. `3_figure_data_descriptions/` — 描述图中数据的文本
- `ALL_FIGURES_DATA_SUMMARY.md`: 全部 6 张图的数据总览（中英文图注、坐标轴含义、逐点精确数值表与核心结论）。
- `fig1_description.md` ~ `figS2_description.md`: 按单图拆分的独立数据说明文本。
"""
    (PKG_DIR / "README.md").write_text(readme, encoding="utf-8")

    print(f"Exported standalone figures package to: {PKG_DIR}")
    print("SVGs (EN):", svgs_en)
    print("SVGs (ZH):", svgs_zh)
    print("CSVs:", sorted(p.name for p in csv_dir.glob("*.csv")))
    print("Descriptions:", sorted(p.name for p in desc_dir.glob("*.md")))


if __name__ == "__main__":
    main()
