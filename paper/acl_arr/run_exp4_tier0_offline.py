# -*- coding: utf-8 -*-
"""Exp 4 Tier-0 (0-API): Independent Offline Validation on Non-20-Cell Trajectories.

Evaluates frozen `CoVoI` (`HEB k=8 + Online Guard + Online Pi`) against the 5 main baselines
(`Cascade+OwnDP`, `Joint-Greedy+OwnDP`, `NetVoI+DP`, `SC-Naor (5C)`, `KL-PBD+`) across all
stored trajectories excluded from the 20-cell development set:
  - MediQ Holdout (qwen35, deepseek, qwen8b)
  - v1 Clean (deepseek, glm45air, hy4, qwen35, qwen8b)
  - v2 Holdout (deepseek, hy4, qwen35)
  - v3 Stress (qwen35)
  - Small-LM Public Setup A (mediq__qwen8b -> DS-V3.2, contractnli__qwen8b -> DS-V3.2, sharc__qwen8b -> dsv41flash)

Reports 20-seed paired metrics, Cluster Bootstrap (B=5,000) 95% CIs, Holm-Bonferroni adjusted p-values,
mean/worst regret vs best baseline, and full record of all tie/loss cells.

Outputs strictly to `paper/acl_arr/all_experiments/07_acl_reinforcement/exp4_tier0_offline.{json,md}`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_reinforce_common import (  # noqa: E402
    ACL_TRAJ_DIR,
    REINF_OUT_DIR,
    REL_TRAJ_DIR,
    cluster_bootstrap_diff,
    holm_bonferroni,
    load_traj_split,
    make_paired_streams,
    run_paired_seeds,
)
from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import EXACT_STATIC_SIM, UNIFIED_COVOI_SIM, make_heb_calibrator  # noqa: E402
from run_acl_0api_suite import _real_spec_maps  # noqa: E402

OUT_JSON = REINF_OUT_DIR / "exp4_tier0_offline.json"
OUT_MD = REINF_OUT_DIR / "exp4_tier0_offline.md"

METHODS = [
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", True, True),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", False, False),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)", False, False),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", False, False),
    ("SC-Naor (5C)", "Tri-VoI-L2D", False, False),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)", False, False),
]

BASELINES_5 = ["Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"]

TIER0_SUITES: List[Tuple[str, Path, Optional[Path]]] = [
    ("MediQ_Holdout__Qwen35", REL_TRAJ_DIR / "mediq_holdout__qwen35.json", None),
    ("MediQ_Holdout__DeepSeek", REL_TRAJ_DIR / "mediq_holdout__deepseek.json", None),
    ("MediQ_Holdout__Qwen8B", REL_TRAJ_DIR / "mediq_holdout__qwen8b.json", None),
    ("v1_Clean__DeepSeek", REL_TRAJ_DIR / "v1_clean__deepseek.json", None),
    ("v1_Clean__GLM45Air", REL_TRAJ_DIR / "v1_clean__glm45air.json", None),
    ("v1_Clean__HY4", REL_TRAJ_DIR / "v1_clean__hy4.json", None),
    ("v1_Clean__Qwen35", REL_TRAJ_DIR / "v1_clean__qwen35.json", None),
    ("v1_Clean__Qwen8B", REL_TRAJ_DIR / "v1_clean__qwen8b.json", None),
    ("v2_Holdout__DeepSeek", REL_TRAJ_DIR / "v2__deepseek.json", None),
    ("v2_Holdout__HY4", REL_TRAJ_DIR / "v2__hy4.json", None),
    ("v2_Holdout__Qwen35", REL_TRAJ_DIR / "v2__qwen35.json", None),
    ("v3_Stress__Qwen35", REL_TRAJ_DIR / "v3__qwen35.json", None),
    ("MediQ_SetupA__Qwen8B_to_DS", ACL_TRAJ_DIR / "mediq_test_disjoint__qwen8b.json", REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json"),
    ("ContractNLI_SetupA__Qwen8B_to_DS", ACL_TRAJ_DIR / "contractnli_triage__qwen8b.json", REL_TRAJ_DIR / "contractnli_triage__deepseek.json"),
    ("ShARC_SetupA__Qwen8B_to_DSv41", ACL_TRAJ_DIR / "sharc__qwen8b.json", ACL_TRAJ_DIR / "sharc__dsv41flash.json"),
]

N_SEEDS = 20


def main() -> None:
    t0 = time.time()
    out: Dict[str, Any] = {"meta": {"n_suites": len(TIER0_SUITES), "n_seeds": N_SEEDS}, "cells": {}, "summary": {}}

    all_rows: List[Dict[str, Any]] = []
    pooled_raw: Dict[str, Dict[str, List[Tuple[str, List[Dict[str, Any]]]]]] = {
        "2/2": {m[0]: [] for m in METHODS},
        "1/3": {m[0]: [] for m in METHODS},
    }

    for sname, tpath, spath in TIER0_SUITES:
        if not tpath.exists():
            print(f"[Tier0] SKIP missing {tpath}")
            continue
        cp, tp = load_traj_split(tpath)
        cb_std = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)
        rok = rgr = rtok = rtok_u = None
        if spath is not None and spath.exists():
            _, sp_t = load_traj_split(spath)
            rok, rgr = _real_spec_maps(sp_t)
            rtok, rtok_u = build_real_specialist_token_maps(sp_t)

        streams = make_paired_streams(tp, n_seeds=N_SEEDS)
        for cap_lbl, cap, di in (("2/2", 2, 2), ("1/3", 1, 3)):
            cell_key = f"{sname}__{cap_lbl}"
            cell_res: Dict[str, Any] = {}
            raw_by_m: Dict[str, List[Dict[str, Any]]] = {}
            for disp, sim_m, use_heb, use_uni in METHODS:
                cb = cb_heb if use_heb else cb_std
                sim_fn = UNIFIED_COVOI_SIM if use_uni else EXACT_STATIC_SIM
                met, rs = run_paired_seeds(
                    sim_m, streams, cb, cp, cap=cap, di=di, c_ask=1.5, gamma_queue=0.85,
                    real_ok=rok, protocol="independent_clarify",
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=sim_fn,
                )
                cell_res[disp] = {
                    "mean_utility": met["mean_utility"],
                    "acc_pct": met["acc_pct"],
                    "mandatory_miss_pct": met["mandatory_miss_pct"],
                    "waste_defer_pct": met["slices_5way"]["waste_defer_pct"],
                    "mean_queue_len": met["mean_queue_len"],
                    "lazy_tokens": met["mean_total_system_tokens_lazy"],
                }
                raw_by_m[disp] = rs
                pooled_raw[cap_lbl][disp].append((sname, rs))

            cov_u = cell_res["CoVoI"]["mean_utility"]
            best_b_name = max(BASELINES_5, key=lambda b: cell_res[b]["mean_utility"])
            best_b_u = cell_res[best_b_name]["mean_utility"]
            regret = round(best_b_u - cov_u, 3)

            # Cluster bootstrap against top baseline on this suite-cell
            boot_top = cluster_bootstrap_diff(raw_by_m["CoVoI"], raw_by_m[best_b_name], domain_prefix=sname)
            cell_meta = {
                "suite": sname,
                "cap": cap_lbl,
                "methods": cell_res,
                "best_baseline": best_b_name,
                "best_baseline_utility": best_b_u,
                "covoi_minus_best": round(cov_u - best_b_u, 3),
                "regret_vs_best": regret,
                "boot_vs_best": boot_top,
            }
            out["cells"][cell_key] = cell_meta
            all_rows.append(cell_meta)
            print(
                f"  [Tier0] {cell_key:40s} | CoVoI={cov_u:.3f} vs {best_b_name}={best_b_u:.3f} "
                f"(d={cov_u - best_b_u:+.3f}, 95%CI=[{boot_top['ci95_low']:+.3f}, {boot_top['ci95_high']:+.3f}])"
            )

    # Pooled summary & Holm-Bonferroni across all 30 Tier-0 cells per capacity & overall
    for cap_lbl in ("2/2", "1/3", "ALL"):
        rows_sub = all_rows if cap_lbl == "ALL" else [r for r in all_rows if r["cap"] == cap_lbl]
        wins_best = sum(1 for r in rows_sub if r["covoi_minus_best"] >= -1e-6)
        losses = [
            {"cell": f"{r['suite']} ({r['cap']})", "covoi": r["methods"]["CoVoI"]["mean_utility"], "best": r["best_baseline"], "best_u": r["best_baseline_utility"], "delta": r["covoi_minus_best"]}
            for r in rows_sub if r["covoi_minus_best"] < -1e-6
        ]
        regs = [max(0.0, r["regret_vs_best"]) for r in rows_sub]
        signed_regs = [r["regret_vs_best"] for r in rows_sub]
        mean_by_m = {
            disp: round(float(np.mean([r["methods"][disp]["mean_utility"] for r in rows_sub])), 3)
            for disp, _, _, _ in METHODS
        }

        # Pooled cluster bootstrap vs each of 5 baselines with Holm-Bonferroni
        caps_inc = ("2/2", "1/3") if cap_lbl == "ALL" else (cap_lbl,)
        def _merge_pool(mname: str) -> List[Dict[str, Any]]:
            merged: List[Dict[str, Any]] = []
            for s_idx in range(N_SEEDS):
                tr_all = []
                for c_sub in caps_inc:
                    for sn, rs_s in pooled_raw[c_sub][mname]:
                        for tr in rs_s[s_idx]["item_trace"]:
                            if tr is not None:
                                tc = dict(tr)
                                tc["qid"] = f"{sn}__{c_sub}__{tc['qid']}"
                                tr_all.append(tc)
                merged.append({"item_trace": tr_all})
            return merged

        pool_cov = _merge_pool("CoVoI")
        raw_pvals, pair_stats = [], {}
        for b in BASELINES_5:
            st = cluster_bootstrap_diff(pool_cov, _merge_pool(b), n_boot=5000, seed=101)
            pair_stats[b] = st
            raw_pvals.append(st["p_two_sided"])
        adj_p = holm_bonferroni(raw_pvals)
        for b, ap in zip(BASELINES_5, adj_p):
            pair_stats[b]["p_holm"] = ap

        out["summary"][cap_lbl] = {
            "n_cells": len(rows_sub),
            "wins_vs_best_baseline": f"{wins_best}/{len(rows_sub)}",
            "mean_utility_by_method": mean_by_m,
            "mean_positive_regret": round(float(np.mean(regs)), 4),
            "mean_signed_regret": round(float(np.mean(signed_regs)), 4),
            "worst_regret": round(float(np.max(signed_regs)), 3),
            "losses_and_ties": losses,
            "pooled_cluster_boot_vs_baselines": pair_stats,
        }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Exp 4 Tier-0 (0-API): Independent Offline Validation Across Non-20-Cell Trajectories",
        "",
        f"- **Elapsed**: {time.time() - t0:.1f}s | **Total Cells**: {len(all_rows)} ({len(all_rows)//2} trajectories x {{2/2, 1/3}}) | **Seeds**: {N_SEEDS}",
        "",
        "## Overall & Per-Capacity Pooled Summary (Cluster Bootstrap B=5,000 + Holm-Bonferroni)",
    ]
    for cap_lbl in ("ALL", "2/2", "1/3"):
        sm = out["summary"][cap_lbl]
        md += [
            f"### Subset `{cap_lbl}` (`{sm['wins_vs_best_baseline']}` wins vs best baseline | Mean Pos Regret `{sm['mean_positive_regret']:.3f}` | Worst Regret `{sm['worst_regret']:.3f}`)",
            f"- Mean Utilities: {sm['mean_utility_by_method']}",
            "| Baseline | Pooled dU (CoVoI - Base) | 95% Cluster Boot CI | Raw p | Holm p |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for b in BASELINES_5:
            ps = sm["pooled_cluster_boot_vs_baselines"][b]
            md.append(
                f"| {b} | {ps['mean_diff']:+.3f} | [{ps['ci95_low']:+.3f}, {ps['ci95_high']:+.3f}] | {ps['p_two_sided']:.4f} | {ps['p_holm']:.4f} |"
            )
        if sm["losses_and_ties"]:
            md.append(f"- **Losses (preserved transparently)**: {sm['losses_and_ties']}")
        md.append("")

    md += [
        "## Per-Cell Breakdown",
        "| Suite | Cap | CoVoI | Best Baseline | Delta (CoVoI - Best) | 95% Cluster CI |",
        "| :--- | :---: | :---: | :--- | :---: | :---: |",
    ]
    for r in all_rows:
        bt = r["boot_vs_best"]
        md.append(
            f"| {r['suite']} | {r['cap']} | {r['methods']['CoVoI']['mean_utility']:.3f} | "
            f"{r['best_baseline']} ({r['best_baseline_utility']:.3f}) | {r['covoi_minus_best']:+.3f} | "
            f"[{bt['ci95_low']:+.3f}, {bt['ci95_high']:+.3f}] |"
        )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Tier0] Saved {OUT_JSON} and {OUT_MD} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
