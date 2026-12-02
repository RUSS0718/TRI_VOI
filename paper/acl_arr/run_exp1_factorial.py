# -*- coding: utf-8 -*-
"""Exp 1 (0-API): Core Mechanism 3 x 2 Factorial Ablation (OwnDP, Pure Core vs Controlled Full).

Strictly separates:
  - Table 1A (`pure_core`): shared 2C-Self + HEB (kappa=8), NO online updates (`EXACT_STATIC_SIM`).
  - Table 1B (`controlled_full`): shared 2C-Self + HEB (kappa=8) + structurally applicable online
    updates enabled on all strategies (`CONTROLLED_FULL_SIM`: Guard on Cascade & VoI, Pi on JG & VoI).
Uses each strategy's self-consistent `OwnDP` (plus `SharedDP` logged separately in JSON appendix).
Outputs to `paper/acl_arr/all_experiments/07_acl_reinforcement/exp1_factorial.{json,md}`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_reinforce_common import (  # noqa: E402
    REINF_OUT_DIR,
    cluster_bootstrap_diff,
    get_primary_public_domains,
    make_paired_streams,
    run_paired_seeds,
)
from covoi_unified import CONTROLLED_FULL_SIM, EXACT_STATIC_SIM  # noqa: E402

OUT_JSON = REINF_OUT_DIR / "exp1_factorial.json"
OUT_MD = REINF_OUT_DIR / "exp1_factorial.md"

MATRIX_FACTORS: List[Tuple[str, str, str, str]] = [
    ("A1_Casc_Naor", "Cascade", "Naor", "Calibrated-Cascade+Naor (2C-Self)"),
    ("A2_Casc_OwnDP", "Cascade", "OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)"),
    ("B1_JG_Naor", "JointGreedy", "Naor", "Joint-Greedy+Naor (2C-Self)"),
    ("B2_JG_OwnDP", "JointGreedy", "OwnDP", "Joint-Greedy+OwnDP (2C-Self)"),
    ("C1_VoI_Naor", "CoupledVoI", "Naor", "Tri-VoI-L2D (2C-Self)"),
    ("C2_VoI_OwnDP", "CoupledVoI", "OwnDP", "Tri-VoI-MDP (Deploy-Self)"),
]

SHARED_DP_REF: List[Tuple[str, str]] = [
    ("A2_Casc_SharedDP", "Calibrated-Cascade+MDP (2C-Self)"),
    ("B2_JG_SharedDP", "Joint-Greedy+MDP (2C-Self)"),
]

LAYERS = [
    ("pure_core", "Table 1A: Pure Core 3x2 (Shared HEB k=8, Online OFF)", EXACT_STATIC_SIM, "cb_heb"),
    ("controlled_full", "Table 1B: Controlled Full 3x2 (Shared HEB k=8, Applicable Online ON)", CONTROLLED_FULL_SIM, "cb_heb"),
    ("pure_core_stdcal", "Appendix: Pure Core 3x2 (Standard 2D Calibrator, Online OFF)", EXACT_STATIC_SIM, "cb_std"),
]

REGIMES = [
    ("Cap=2/2, c_ask=1.5", 2, 2, 1.5),
    ("Cap=1/3, c_ask=1.5", 1, 3, 1.5),
    ("Cap=1/5, c_ask=1.5", 1, 5, 1.5),
    ("Cap=2/2, c_ask=3.0", 2, 2, 3.0),
    ("Cap=1/3, c_ask=3.0", 1, 3, 3.0),
    ("Cap=1/5, c_ask=3.0", 1, 5, 3.0),
]

N_SEEDS = 20


def _macro_avg(dom_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "mean_utility",
        "acc_pct",
        "mandatory_miss_pct",
        "waste_defer_pct",
        "mean_queue_len",
        "mean_total_system_tokens",
        "mean_total_system_tokens_lazy",
        "ask_rate_pct",
        "defer_rate_pct",
    ]
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [d[k] for d in dom_metrics if d.get(k) is not None]
        rnd = 3 if k in ("mean_utility", "mean_queue_len") else (1 if "tokens" in k else 2)
        out[k] = round(float(np.mean(vals)), rnd) if vals else None
    return out


def _paired_seed_ci(vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 5000, seed: int = 77) -> Dict[str, Any]:
    diff = vals_a - vals_b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    b = diff[idx].mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {
        "mean": round(obs, 3),
        "ci95": [round(float(lo), 3), round(float(hi), 3)],
        "wins_seeds": f"{int(np.sum(diff > 1e-9))}/{len(diff)}",
    }


def main() -> None:
    t0 = time.time()
    domains = get_primary_public_domains()
    primary_names = [d["name"] for d in domains if d["is_primary4"]]
    dom_streams = {d["name"]: make_paired_streams(d["tp"], n_seeds=N_SEEDS) for d in domains}

    results: Dict[str, Any] = {
        "meta": {
            "n_seeds": N_SEEDS,
            "primary_domains": primary_names,
            "all_domains": [d["name"] for d in domains],
            "regimes": [r[0] for r in REGIMES],
        },
        "layers": {},
    }

    for layer_key, layer_desc, sim_fn, cb_key in LAYERS:
        print(f"[Exp1] Running layer: {layer_key} ...")
        layer_obj: Dict[str, Any] = {"description": layer_desc, "regimes": {}}
        for reg_lbl, cap, di, c_ask in REGIMES:
            reg_obj: Dict[str, Any] = {"per_domain": {}, "macro4": {}, "decomposition_macro4": {}, "decomposition_pooled_cluster_boot": {}}
            # Store raw run objects across primary 4 domains for macro-seed & pooled cluster stats
            raw_runs_p4: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = {k: [] for k, _, _, _ in MATRIX_FACTORS}
            macro_seed_vecs: Dict[str, np.ndarray] = {k: np.zeros(N_SEEDS, dtype=float) for k, _, _, _ in MATRIX_FACTORS}
            dom_metrics_map: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _, _, _ in MATRIX_FACTORS}
            for k_ref, _ in SHARED_DP_REF:
                dom_metrics_map[k_ref] = []

            for d in domains:
                dname = d["name"]
                streams = dom_streams[dname]
                cb = d[cb_key]
                cp = d["cp"]
                dom_res: Dict[str, Any] = {}
                method_list = [(k, m) for k, _, _, m in MATRIX_FACTORS] + (
                    SHARED_DP_REF if layer_key != "pure_core_stdcal" else []
                )
                for mkey, mname in method_list:
                    met, rs = run_paired_seeds(
                        mname, streams, cb, cp,
                        cap=cap, di=di, c_ask=c_ask,
                        real_ok=d["rok"], protocol="independent_clarify",
                        real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                        sim_fn=sim_fn,
                    )
                    # Extract waste_defer_pct from slices_5way for direct access
                    met_slim = {
                        "mean_utility": met["mean_utility"],
                        "acc_pct": met["acc_pct"],
                        "mandatory_miss_pct": met["mandatory_miss_pct"],
                        "waste_defer_pct": met["slices_5way"]["waste_defer_pct"],
                        "mean_queue_len": met["mean_queue_len"],
                        "mean_total_system_tokens": met["mean_total_system_tokens"],
                        "mean_total_system_tokens_lazy": met["mean_total_system_tokens_lazy"],
                        "ask_rate_pct": met["ask_rate_pct"],
                        "defer_rate_pct": met["defer_rate_pct"],
                        "seed_utils": [round(float(r["mean_utility"]), 4) for r in rs],
                    }
                    dom_res[mkey] = met_slim
                    if d["is_primary4"] and mkey in dom_metrics_map:
                        dom_metrics_map[mkey].append(met_slim)
                        if mkey in raw_runs_p4:
                            raw_runs_p4[mkey].append((dname, rs))
                            macro_seed_vecs[mkey] += np.array([r["mean_utility"] for r in rs]) / 4.0
                reg_obj["per_domain"][dname] = dom_res

            for mkey, dlist in dom_metrics_map.items():
                if dlist:
                    reg_obj["macro4"][mkey] = _macro_avg(dlist)

            # Macro-4 paired-seed decomposition (strat main effect, pricing main effect, DiD interaction)
            a1, a2 = macro_seed_vecs["A1_Casc_Naor"], macro_seed_vecs["A2_Casc_OwnDP"]
            b1, b2 = macro_seed_vecs["B1_JG_Naor"], macro_seed_vecs["B2_JG_OwnDP"]
            c1, c2 = macro_seed_vecs["C1_VoI_Naor"], macro_seed_vecs["C2_VoI_OwnDP"]
            decomp = {
                "strat_VoI_minus_Casc_given_Naor": _paired_seed_ci(c1, a1),
                "strat_VoI_minus_Casc_given_OwnDP": _paired_seed_ci(c2, a2),
                "strat_VoI_minus_JG_given_Naor": _paired_seed_ci(c1, b1),
                "strat_VoI_minus_JG_given_OwnDP": _paired_seed_ci(c2, b2),
                "price_OwnDP_minus_Naor_Casc": _paired_seed_ci(a2, a1),
                "price_OwnDP_minus_Naor_JG": _paired_seed_ci(b2, b1),
                "price_OwnDP_minus_Naor_VoI": _paired_seed_ci(c2, c1),
                "price_OwnDP_minus_Naor_marginal": _paired_seed_ci((a2 + b2 + c2) / 3.0, (a1 + b1 + c1) / 3.0),
                "interaction_DiD_VoI_vs_Casc": _paired_seed_ci(c2 - c1, a2 - a1),
                "interaction_DiD_VoI_vs_JG": _paired_seed_ci(c2 - c1, b2 - b1),
            }
            reg_obj["decomposition_macro4"] = decomp

            # Pooled 4-domain cluster bootstrap for head-to-head strategy & pricing contrasts
            if layer_key in ("pure_core", "controlled_full"):
                def _pool_rs(mkey: str) -> List[Dict[str, Any]]:
                    # Concatenate item traces per seed with domain prefix on qid
                    merged: List[Dict[str, Any]] = []
                    for s_idx in range(N_SEEDS):
                        tr_all = []
                        for dn, rs_d in raw_runs_p4[mkey]:
                            for tr in rs_d[s_idx]["item_trace"]:
                                if tr is not None:
                                    tr_c = dict(tr)
                                    tr_c["domain_tag"] = dn
                                    tr_all.append(tr_c)
                        merged.append({"item_trace": tr_all})
                    return merged

                p_a1, p_a2 = _pool_rs("A1_Casc_Naor"), _pool_rs("A2_Casc_OwnDP")
                p_b1, p_b2 = _pool_rs("B1_JG_Naor"), _pool_rs("B2_JG_OwnDP")
                p_c1, p_c2 = _pool_rs("C1_VoI_Naor"), _pool_rs("C2_VoI_OwnDP")
                reg_obj["decomposition_pooled_cluster_boot"] = {
                    "C2_minus_A2_VoI_vs_Casc_OwnDP": cluster_bootstrap_diff(p_c2, p_a2),
                    "C2_minus_B2_VoI_vs_JG_OwnDP": cluster_bootstrap_diff(p_c2, p_b2),
                    "C1_minus_A1_VoI_vs_Casc_Naor": cluster_bootstrap_diff(p_c1, p_a1),
                    "C1_minus_B1_VoI_vs_JG_Naor": cluster_bootstrap_diff(p_c1, p_b1),
                    "C2_minus_C1_OwnDP_vs_Naor_in_VoI": cluster_bootstrap_diff(p_c2, p_c1),
                    "A2_minus_A1_OwnDP_vs_Naor_in_Casc": cluster_bootstrap_diff(p_a2, p_a1),
                }

            layer_obj["regimes"][reg_lbl] = reg_obj
            m4 = reg_obj["macro4"]
            print(
                f"  [{layer_key}] {reg_lbl:18s} | Casc+Naor={m4['A1_Casc_Naor']['mean_utility']:.3f}, "
                f"Casc+OwnDP={m4['A2_Casc_OwnDP']['mean_utility']:.3f} | "
                f"JG+Naor={m4['B1_JG_Naor']['mean_utility']:.3f}, JG+OwnDP={m4['B2_JG_OwnDP']['mean_utility']:.3f} | "
                f"VoI+Naor={m4['C1_VoI_Naor']['mean_utility']:.3f}, VoI+DP={m4['C2_VoI_OwnDP']['mean_utility']:.3f}"
            )
        results["layers"][layer_key] = layer_obj

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build concise Markdown summary report
    lines = [
        "# Exp 1: Core Mechanism 3 x 2 Factorial Ablation (0-API, OwnDP, 20 Paired Seeds)",
        "",
        f"- **Elapsed**: {time.time() - t0:.1f}s | **Domains (Macro-4)**: {', '.join(primary_names)} | **Appendix**: TauBench_A",
        "- **Strict attribution design**: All cells use each policy's self-consistent `OwnDP` (`policy_mode='cascade'/'joint_greedy'/'tri_voi'`) and shared `HEB (kappa=8.0)`. `Table 1A (Pure Core)` disables all online updates; `Table 1B (Controlled Full)` enables all structurally applicable online modules (`Online Guard` on Cascade & VoI, `Online Pi` on JG & VoI).",
        "",
    ]
    for lkey in ("pure_core", "controlled_full"):
        lobj = results["layers"][lkey]
        lines += [f"## {lobj['description']}", ""]
        lines.append("| Regime | Casc+Naor | Casc+OwnDP | JG+Naor | JG+OwnDP | VoI+Naor | **VoI+DP** | dStrat(vs Casc/DP) | dStrat(vs JG/DP) | dPrice(VoI) | DiD(vs Casc) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rlbl, _, _, _ in REGIMES:
            r = lobj["regimes"][rlbl]
            m4 = r["macro4"]
            dc = r["decomposition_macro4"]
            lines.append(
                f"| {rlbl} | {m4['A1_Casc_Naor']['mean_utility']:.3f} | {m4['A2_Casc_OwnDP']['mean_utility']:.3f} | "
                f"{m4['B1_JG_Naor']['mean_utility']:.3f} | {m4['B2_JG_OwnDP']['mean_utility']:.3f} | "
                f"{m4['C1_VoI_Naor']['mean_utility']:.3f} | **{m4['C2_VoI_OwnDP']['mean_utility']:.3f}** | "
                f"{dc['strat_VoI_minus_Casc_given_OwnDP']['mean']:+.3f} | "
                f"{dc['strat_VoI_minus_JG_given_OwnDP']['mean']:+.3f} | "
                f"{dc['price_OwnDP_minus_Naor_VoI']['mean']:+.3f} | "
                f"{dc['interaction_DiD_VoI_vs_Casc']['mean']:+.3f} |"
            )
        lines.append("")
        lines.append("### Full Decomposed Metrics (Macro-4 Mean Across `c_ask=1.5`)")
        lines.append("| Regime | Strategy | Utility | Acc% | Mand Miss% | Waste Defer% | Mean Q | Lazy Tokens |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rlbl in ("Cap=2/2, c_ask=1.5", "Cap=1/3, c_ask=1.5", "Cap=1/5, c_ask=1.5"):
            m4 = lobj["regimes"][rlbl]["macro4"]
            for mkey, _, _, _ in MATRIX_FACTORS:
                v = m4[mkey]
                lines.append(
                    f"| {rlbl} | {mkey} | {v['mean_utility']:.3f} | {v['acc_pct']:.2f} | "
                    f"{v['mandatory_miss_pct']:.2f} | {v['waste_defer_pct']:.2f} | {v['mean_queue_len']:.3f} | {v['mean_total_system_tokens_lazy']:.1f} |"
                )
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Exp1] Saved {OUT_JSON} and {OUT_MD} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
