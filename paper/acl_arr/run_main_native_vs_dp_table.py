# -*- coding: utf-8 -*-
"""Zero-API Two-Block Main Benchmark:
  Block A — Published / Native Original-Paper Baselines (NO Bellman DP from us)
  Block B — Controlled DP-Equipped Competitors (2C-Self + OwnDP)
  Ours    — CoVoI

Evaluated across 3 benchmark suites (20 paired seeds each, Cap=2/2, 1/3, 1/5):
  1. Public_4      (MediQ, ContractNLI, ShARC_B, TauBench_B)
  2. Blind_Setup_B (Exp 4 Entity-Disjoint Blind Holdout: DS-v4.1-Flash -> Oracle)
  3. Blind_Setup_A (Exp 4 Entity-Disjoint Blind Holdout: Qwen3-8B -> DS-v4.1-Flash)

Outputs:
  - paper/acl_arr/all_experiments/07_acl_reinforcement/main_native_vs_dp_benchmark.json
  - paper/acl_arr/all_experiments/07_acl_reinforcement/main_native_vs_dp_benchmark.md
  - paper/acl_arr/tables/tab_main_two_block_benchmark.tex
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_reinforce_common import (  # noqa: E402
    ACL_TRAJ_DIR,
    REINF_OUT_DIR,
    build_entity_map_from_manifests,
    cluster_bootstrap_diff,
    get_primary_public_domains,
    holm_bonferroni,
    make_heb_calibrator,
    make_paired_streams,
    run_paired_seeds,
)
import controller as ctrl  # noqa: E402
from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import UNIFIED_COVOI_SIM  # noqa: E402
from run_acl_0api_suite import _real_spec_maps  # noqa: E402


def _make_native_exact_sim():
    """Compile unmodified `ctrl.simulate_stream` with only exact periodic-drain clock and trace logging."""
    src = inspect.getsource(ctrl.simulate_stream)
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    assert old1 in src and old2 in src
    new1 = "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    new2 = "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    src = src.replace(old1, new1, 1).replace(old2, new2, 1)

    old_init = "    queue_trace = []"
    new_init = "    queue_trace = []\n    item_traces = [None] * n"
    assert old_init in src
    src = src.replace(old_init, new_init, 1)

    old_ut = "            per_item_utils[orig_t] = s_u"
    new_ut = (
        "            per_item_utils[orig_t] = s_u\n"
        "            item_traces[orig_t] = {\n"
        "                'idx': int(orig_t),\n"
        "                'qid': item_it['qid'],\n"
        "                'quadrant': item_q,\n"
        "                'did_ask': bool(asked),\n"
        "                'did_defer': bool(deferred),\n"
        "                'is_ok': bool(is_ok_i),\n"
        "                'util': float(s_u),\n"
        "                'q_before': float(pre_q_val),\n"
        "                'obs_missing': bool(item_rec['obs_missing']),\n"
        "                'obs_pot_ovr': bool(item_rec['obs_pot_ovr']),\n"
        "                'post_missing': bool(item_rec.get('post_missing', item_rec['obs_missing'])),\n"
        "                'post_ovr_conf': bool(item_rec['post_ovr_conf']),\n"
        "                'require_defer_for_ok': bool(item_it.get('require_defer_for_ok', False)),\n"
        "                'tokens_lazy': None,\n"
        "            }"
    )
    assert old_ut in src
    src = src.replace(old_ut, new_ut, 1)

    old_tok_assign = "            per_item_total_tokens_lazy[orig_t] = float(tok_lazy_i) + float(spec_tok_i)"
    new_tok_assign = (
        "            per_item_total_tokens_lazy[orig_t] = float(tok_lazy_i) + float(spec_tok_i)\n"
        "            if item_traces[orig_t] is not None:\n"
        "                item_traces[orig_t]['tokens_lazy'] = float(tok_lazy_i)"
    )
    assert old_tok_assign in src
    src = src.replace(old_tok_assign, new_tok_assign, 1)

    old_ret = '        "mean_queue_len": float(np.mean(queue_trace)),'
    new_ret = '        "mean_queue_len": float(np.mean(queue_trace)),\n        "max_queue_len": float(np.max(queue_trace)) if queue_trace else 0.0,\n        "item_trace": item_traces,'
    assert old_ret in src
    src = src.replace(old_ret, new_ret, 1)

    ns: Dict[str, Any] = dict(ctrl.__dict__)
    exec(src, ns)
    return ns["simulate_stream"]


NATIVE_EXACT_SIM = _make_native_exact_sim()

MAN_DIR = REINF_OUT_DIR / "manifests"
OUT_JSON = REINF_OUT_DIR / "main_native_vs_dp_benchmark.json"
OUT_MD = REINF_OUT_DIR / "main_native_vs_dp_benchmark.md"
OUT_TEX = ACL_DIR / "tables" / "tab_main_two_block_benchmark.tex"
E1_1_JSON = ACL_DIR / "all_experiments" / "02_e1_1_queue_cot" / "e1_1_queue_cot.json"

N_SEEDS = 20
CAPS: Tuple[Tuple[str, int, int], ...] = (("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5))

# (display_name, sim_method_name, block, use_heb, use_unified_sim)
METHODS_ALL: List[Tuple[str, str, str, bool, bool]] = [
    # Block A: Published / Native Original-Paper Baselines & Heuristic Proxies (NO Bellman DP from us)
    ("Direct-ACT", "Direct-ACT", "A", False, False),
    ("Entropy-ASK (Proxy)", "Entropy-Clarify (ADEPT)", "A", False, False),
    ("Consensus-DEFER (Proxy)", "Consensus-Defer (DREAM)", "A", False, False),
    ("Naive-Cascade", "Naive-Cascade", "A", False, False),
    ("ACL-2026-VoI (Native)", "ACL-2026-VoI (Live)", "A", False, False),
    ("ACL-2026-VoI+PostDefer", "ACL-2026-VoI (Live)+Post-Defer", "A", False, False),
    ("Calibrated-Cascade (Native)", "Calibrated-Cascade", "A", False, False),
    ("Joint-Greedy (Native)", "Joint-Greedy", "A", False, False),
    ("KL-PBD (Native)", "KL-PBD", "A", False, False),
    ("KL-PBD+ (Warm, 2C)", "KL-PBD+ (Warm, 2C)", "A", False, False),
    ("SC-Naor (5C)", "Tri-VoI-L2D", "A", False, False),
    # Block B: Controlled DP-Equipped Competitors (augmented with our 2C-Self + OwnDP)
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "B", False, False),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)", "B", False, False),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", "B", False, False),
    # Ours
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", "Ours", True, True),
]

BLOCK_A_NAMES = [m[0] for m in METHODS_ALL if m[2] == "A"]
BLOCK_B_NAMES = [m[0] for m in METHODS_ALL if m[2] == "B"]
ALL_BASELINE_NAMES = BLOCK_A_NAMES + BLOCK_B_NAMES


def _load_traj_pair(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return (d.get("cal_probed") or d["cal"]), (d.get("test_probed") or d["test"])


def _build_blind_domains(setup_mode: str) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    dom_specs = [
        ("MediQ_Blind", "mediq_blind"),
        ("ContractNLI_Blind", "contractnli_blind"),
        ("ShARC_Blind", "sharc_blind"),
        ("TauBench_Blind", "taubench_blind"),
    ]
    manifests = [MAN_DIR / f"{slug}_manifest.json" for _, slug in dom_specs]
    entity_map = build_entity_map_from_manifests(manifests)

    front_slug = "dsv41flash" if setup_mode == "B" else "qwen8b"
    out: List[Dict[str, Any]] = []
    for dname, slug in dom_specs:
        traj_p = ACL_TRAJ_DIR / f"blind_{slug}__{front_slug}.json"
        cp, tp = _load_traj_pair(traj_p)
        rok = rgr = rtok = rtok_u = None
        if setup_mode == "A":
            spec_p = ACL_TRAJ_DIR / f"blind_{slug}__dsv41flash.json"
            _, sp_t = _load_traj_pair(spec_p)
            rok, rgr = _real_spec_maps(sp_t)
            rtok, rtok_u = build_real_specialist_token_maps(sp_t)
        out.append({
            "name": dname,
            "cp": cp,
            "tp": tp,
            "rok": rok,
            "rgr": rgr,
            "rtok": rtok,
            "rtok_u": rtok_u,
            "cb_std": HeldOutCalibrator(cp, stratify_post_clear=False),
            "cb_heb": make_heb_calibrator(cp, kappa=8.0),
        })
    return out, entity_map


def _eval_suite(
    suite_key: str,
    suite_title: str,
    domains: List[Dict[str, Any]],
    entity_map: Optional[Dict[str, str]],
) -> Dict[str, Any]:
    print(f"\n=== Evaluating {suite_key}: {suite_title} ({len(domains)} domains, {N_SEEDS} seeds) ===")
    cells: Dict[str, Any] = {}
    cell_rows: List[Dict[str, Any]] = []
    pooled_by_cap: Dict[str, Dict[str, List[Tuple[str, List[Dict[str, Any]]]]]] = {
        cap_lbl: {m[0]: [] for m in METHODS_ALL} for cap_lbl, _, _ in CAPS
    }

    for dom in domains:
        dname = dom["name"]
        streams = make_paired_streams(dom["tp"], n_seeds=N_SEEDS)
        for cap_lbl, cap, di in CAPS:
            cell_k = f"{dname}__{cap_lbl}"
            cell_m: Dict[str, Any] = {}
            raw_m: Dict[str, List[Dict[str, Any]]] = {}
            for disp, sim_m, blk, use_heb, use_uni in METHODS_ALL:
                cb = dom["cb_heb"] if use_heb else dom["cb_std"]
                sim_fn = UNIFIED_COVOI_SIM if use_uni else NATIVE_EXACT_SIM
                met, rs = run_paired_seeds(
                    sim_m,
                    streams,
                    cb,
                    dom["cp"],
                    cap=cap,
                    di=di,
                    c_ask=1.5,
                    gamma_queue=0.85,
                    real_ok=dom["rok"],
                    protocol="independent_clarify",
                    real_ok_uncl=dom["rgr"],
                    real_tok=dom["rtok"],
                    real_tok_uncl=dom["rtok_u"],
                    sim_fn=sim_fn,
                )
                cell_m[disp] = {
                    "block": blk,
                    "mean_utility": round(float(met["mean_utility"]), 4),
                    "acc_pct": round(float(met["acc_pct"]), 2),
                    "mand_recall_pct": round(float(met["scope_escalation_recall_pct"]), 2),
                    "mandatory_miss_pct": round(float(met["mandatory_miss_pct"]), 2),
                    "waste_defer_pct": round(float(met["slices_5way"]["waste_defer_pct"]), 2),
                    "ask_rate_pct": round(float(met["ask_rate_pct"]), 2),
                    "defer_rate_pct": round(float(met["defer_rate_pct"]), 2),
                    "mean_queue_len": round(float(met["mean_queue_len"]), 3),
                    "lazy_tokens": round(float(met["mean_total_system_tokens_lazy"]), 1),
                }
                raw_m[disp] = rs
                pooled_by_cap[cap_lbl][disp].append((dname, rs))

            cov_u = cell_m["CoVoI"]["mean_utility"]
            best_a = max(BLOCK_A_NAMES, key=lambda b: cell_m[b]["mean_utility"])
            best_b = max(BLOCK_B_NAMES, key=lambda b: cell_m[b]["mean_utility"])
            best_all = max(ALL_BASELINE_NAMES, key=lambda b: cell_m[b]["mean_utility"])
            row = {
                "domain": dname,
                "cap": cap_lbl,
                "methods": cell_m,
                "best_block_a": best_a,
                "best_block_a_utility": cell_m[best_a]["mean_utility"],
                "covoi_minus_best_a": round(cov_u - cell_m[best_a]["mean_utility"], 3),
                "best_block_b": best_b,
                "best_block_b_utility": cell_m[best_b]["mean_utility"],
                "covoi_minus_best_b": round(cov_u - cell_m[best_b]["mean_utility"], 3),
                "best_all": best_all,
                "covoi_minus_best_all": round(cov_u - cell_m[best_all]["mean_utility"], 3),
            }
            cells[cell_k] = row
            cell_rows.append(row)
            print(
                f"  [{cell_k:26s}] CoVoI={cov_u:6.3f} | BestA={best_a} ({cell_m[best_a]['mean_utility']:6.3f}, d={row['covoi_minus_best_a']:+.3f})"
                f" | BestB={best_b} ({cell_m[best_b]['mean_utility']:6.3f}, d={row['covoi_minus_best_b']:+.3f})"
            )

    # Macro averages by individual cap and subset aggregates
    macro_by_slice: Dict[str, Any] = {}
    slice_defs: List[Tuple[str, Tuple[str, ...]]] = [
        ("Cap_22", ("2/2",)),
        ("Cap_13", ("1/3",)),
        ("Cap_15", ("1/5",)),
        ("Main_22_13", ("2/2", "1/3")),
        ("All_3_Caps", ("2/2", "1/3", "1/5")),
    ]
    metric_keys = [
        "mean_utility",
        "acc_pct",
        "mand_recall_pct",
        "mandatory_miss_pct",
        "waste_defer_pct",
        "ask_rate_pct",
        "defer_rate_pct",
        "mean_queue_len",
        "lazy_tokens",
    ]
    for sl_name, sl_caps in slice_defs:
        sub_rows = [r for r in cell_rows if r["cap"] in sl_caps]
        wins_a = sum(1 for r in sub_rows if r["covoi_minus_best_a"] >= -1e-6)
        wins_b = sum(1 for r in sub_rows if r["covoi_minus_best_b"] >= -1e-6)
        wins_all = sum(1 for r in sub_rows if r["covoi_minus_best_all"] >= -1e-6)
        macro_methods: Dict[str, Any] = {}
        for disp, _, blk, _, _ in METHODS_ALL:
            macro_methods[disp] = {"block": blk}
            for mk in metric_keys:
                macro_methods[disp][mk] = round(
                    float(np.mean([r["methods"][disp][mk] for r in sub_rows])),
                    3 if mk in ("mean_utility", "mean_queue_len") else 2,
                )

        # Pooled Cluster Bootstrap for Main_22_13 and All_3_Caps
        boot_pool: Dict[str, Any] = {}
        if sl_name in ("Main_22_13", "All_3_Caps"):
            def _merge_pool(mname: str) -> List[Dict[str, Any]]:
                merged: List[Dict[str, Any]] = []
                for s_idx in range(N_SEEDS):
                    tr_all: List[Dict[str, Any]] = []
                    for c_l in sl_caps:
                        for _, rs_d in pooled_by_cap[c_l][mname]:
                            for tr in rs_d[s_idx]["item_trace"]:
                                if tr is not None:
                                    tr_all.append(dict(tr))
                    merged.append({"item_trace": tr_all})
                return merged

            pool_cov = _merge_pool("CoVoI")
            p_raw: List[float] = []
            for bname in ALL_BASELINE_NAMES:
                st = cluster_bootstrap_diff(
                    pool_cov,
                    _merge_pool(bname),
                    entity_map=entity_map,
                    n_boot=5000,
                    seed=303,
                )
                boot_pool[bname] = st
                p_raw.append(st["p_two_sided"])
            for bname, ap in zip(ALL_BASELINE_NAMES, holm_bonferroni(p_raw)):
                boot_pool[bname]["p_holm"] = ap

        macro_by_slice[sl_name] = {
            "n_cells": len(sub_rows),
            "wins_vs_best_a": f"{wins_a}/{len(sub_rows)}",
            "wins_vs_best_b": f"{wins_b}/{len(sub_rows)}",
            "wins_vs_best_all": f"{wins_all}/{len(sub_rows)}",
            "methods": macro_methods,
            "pooled_cluster_boot_vs_baselines": boot_pool,
        }

    return {
        "title": suite_title,
        "domains": [d["name"] for d in domains],
        "cells": cells,
        "macro": macro_by_slice,
    }


def _load_e1_1_reference() -> List[Dict[str, Any]]:
    if not E1_1_JSON.exists():
        return []
    d = json.loads(E1_1_JSON.read_text(encoding="utf-8"))
    return d.get("rows", [])


def _fmt_bold(val: float, best_val: float, fmt: str, tol: float = 1e-3, higher_better: bool = True) -> str:
    s = format(val, fmt)
    is_best = (val >= best_val - tol) if higher_better else (val <= best_val + tol)
    return f"\\textbf{{{s}}}" if is_best else s


def _write_latex_table(res: Dict[str, Any]) -> None:
    s_pub = res["suites"]["Public_4"]["macro"]["Main_22_13"]["methods"]
    s_blb = res["suites"]["Blind_Setup_B"]["macro"]["Main_22_13"]["methods"]
    s_bla = res["suites"]["Blind_Setup_A"]["macro"]["Main_22_13"]["methods"]
    s_pub_15 = res["suites"]["Public_4"]["macro"]["Cap_15"]["methods"]

    names_order = [m[0] for m in METHODS_ALL]

    def _best(src: Dict[str, Any], key: str, hi: bool = True) -> float:
        vals = [src[n][key] for n in names_order]
        return max(vals) if hi else min(vals)

    b_pub_u = _best(s_pub, "mean_utility", True)
    b_pub_acc = _best(s_pub, "acc_pct", True)
    b_pub_rec = _best(s_pub, "mand_recall_pct", True)
    b_pub15_u = _best(s_pub_15, "mean_utility", True)
    b_blb_u = _best(s_blb, "mean_utility", True)
    b_blb_rec = _best(s_blb, "mand_recall_pct", True)
    b_bla_u = _best(s_bla, "mean_utility", True)
    b_bla_rec = _best(s_bla, "mand_recall_pct", True)

    latex_names = {
        "Direct-ACT": "Direct-ACT",
        "Entropy-ASK (Proxy)": "Entropy-ASK (Proxy)",
        "Consensus-DEFER (Proxy)": "Consensus-DEFER (Proxy)",
        "Naive-Cascade": "Naive-Cascade",
        "ACL-2026-VoI (Native)": "ACL-2026-VoI (Native)",
        "ACL-2026-VoI+PostDefer": "ACL-2026-VoI+PostDefer",
        "Calibrated-Cascade (Native)": "Calibrated-Cascade (Native)",
        "Joint-Greedy (Native)": "Joint-Greedy (Native)",
        "KL-PBD (Native)": "KL-PBD (Native)",
        "KL-PBD+ (Warm, 2C)": "KL-PBD+ (Warm, 2C)",
        "SC-Naor (5C)": "SC-Naor (5C)",
        "NetVoI+DP": "NetVoI+DP (\\emph{+2C-Self, +SharedDP})",
        "Joint-Greedy+OwnDP": "Joint-Greedy+OwnDP (\\emph{+2C-Self, +OwnDP})",
        "Cascade+OwnDP": "Cascade+OwnDP (\\emph{+2C-Self, +OwnDP})",
        "CoVoI": "\\textbf{CoVoI (Ours)}",
    }

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.2}{8.8}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{\textbf{Two-Block Benchmark: Native / Proxy Baselines vs.\ Controlled DP-Augmented Competitors vs.\ CoVoI} (Macro-4 mean across MediQ, ContractNLI, ShARC, and TauBench; 20 paired seeds; $\mathrm{Cap}\in\{2/2, 1/3\}$ main regime plus $\mathrm{Cap}=1/5$ stress regime). Block A evaluates published/proxy baselines without borrowing our Bellman DP (\texttt{Entropy-ASK (Proxy)} and \texttt{Consensus-DEFER (Proxy)} are single-action uncertainty heuristic proxies with \texttt{Entropy-ASK} gated by shared candidate questions; \texttt{ACL-2026-VoI} uses 1-candidate 1-step belief probing; \texttt{KL-PBD+} uses its paper's memoryless-service DP). Block B augments competitors with our \texttt{2C-Self} diagnostics and Bellman DP (\texttt{SharedDP} for \texttt{NetVoI+DP}; \texttt{OwnDP} for \texttt{Joint-Greedy} and \texttt{Cascade}). Row best per column is bolded.}",
        r"\label{tab:main_two_block_benchmark}",
        r"\begin{tabular}{@{}l|ccccc|ccc|ccc@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c|}{\textbf{Canonical Public-4 Domains}} & \multicolumn{3}{c|}{\textbf{Blind Holdout Setup B}} & \multicolumn{3}{c}{\textbf{Blind Holdout Setup A}} \\",
        r"\textbf{Method} & $U\uparrow$ & Acc\% & Rec\% & $\bar{Q}\downarrow$ & $U_{1/5}\uparrow$ & $U\uparrow$ & Rec\% & $\bar{Q}\downarrow$ & $U\uparrow$ & Rec\% & $\bar{Q}\downarrow$ \\",
        r"\midrule",
        r"\multicolumn{12}{@{}l}{\textit{Block A: Published Native Baselines \& Single-Action Heuristic Proxies (no Bellman DP from us)}} \\",
    ]

    for disp, _, blk, _, _ in METHODS_ALL:
        if disp == "NetVoI+DP":
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{12}{@{}l}{\textit{Block B: Controlled Competitors Augmented with Our 2C-Self Signals \& Bellman DP}} \\")
        elif disp == "CoVoI":
            lines.append(r"\midrule")

        p = s_pub[disp]
        p15 = s_pub_15[disp]
        bb = s_blb[disp]
        ba = s_bla[disp]

        row_prefix = r"\rowcolor{covoirow}" if blk == "Ours" else ""
        cells_str = " & ".join([
            latex_names[disp],
            _fmt_bold(p["mean_utility"], b_pub_u, ".3f", 0.0005, True),
            _fmt_bold(p["acc_pct"], b_pub_acc, ".1f", 0.05, True),
            _fmt_bold(p["mand_recall_pct"], b_pub_rec, ".1f", 0.05, True),
            f"{p['mean_queue_len']:.2f}",
            _fmt_bold(p15["mean_utility"], b_pub15_u, ".3f", 0.0005, True),
            _fmt_bold(bb["mean_utility"], b_blb_u, ".3f", 0.0005, True),
            _fmt_bold(bb["mand_recall_pct"], b_blb_rec, ".1f", 0.05, True),
            f"{bb['mean_queue_len']:.2f}",
            _fmt_bold(ba["mean_utility"], b_bla_u, ".3f", 0.0005, True),
            _fmt_bold(ba["mand_recall_pct"], b_bla_rec, ".1f", 0.05, True),
            f"{ba['mean_queue_len']:.2f}",
        ])
        lines.append(f"{row_prefix}{cells_str} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_markdown(res: Dict[str, Any], elapsed_s: float) -> None:
    md: List[str] = [
        "# Two-Block Main Benchmark: Native Original-Paper Baselines vs. Controlled DP Competitors vs. CoVoI",
        "",
        f"- **Generated (UTC/Local)**: `{time.strftime('%Y-%m-%d %H:%M:%S')}` | **Elapsed**: `{elapsed_s:.1f}s` | **Live API Spend**: `RMB 0.00` | **Seeds**: `{N_SEEDS}`",
        "- **Block A (Native Baselines & Heuristic Proxies)**: Published methods executed without borrowing our Bellman DP or `2C-Self` (`Entropy-ASK (Proxy)` & `Consensus-DEFER (Proxy)` are single-action heuristic proxies with `Entropy-ASK` gated by shared candidate questions; `ACL-2026-VoI` is a 1-candidate 1-step adaptation; `KL-PBD+ (Warm, 2C)` uses warm-start priors and its paper's memoryless-service DP; `SC-Naor (5C)` uses static Naor pricing + 5-call SC).",
        "- **Block B (Controlled DP-Equipped Competitors)**: `NetVoI+DP` (*+2C-Self, +SharedDP*), `Joint-Greedy+OwnDP` (*+2C-Self, +OwnDP*), and `Cascade+OwnDP` (*+2C-Self, +OwnDP*).",
        "",
    ]

    # 1. Cross-suite summary table (Main 2/2 & 1/3 + Cap 1/5)
    md.extend([
        "## 1. Cross-Suite Macro-4 Summary (`Cap in {2/2, 1/3}` Main Regime & `Cap=1/5` Stress)",
        "",
        "| Block | Method | Public-4 U (`2/2,1/3`) | Public-4 Acc% | Public-4 Rec% | Public-4 Q | Public-4 U (`1/5`) | Blind-B U (`2/2,1/3`) | Blind-B Rec% | Blind-A U (`2/2,1/3`) | Blind-A Rec% |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    s_pub = res["suites"]["Public_4"]["macro"]["Main_22_13"]["methods"]
    s_pub15 = res["suites"]["Public_4"]["macro"]["Cap_15"]["methods"]
    s_blb = res["suites"]["Blind_Setup_B"]["macro"]["Main_22_13"]["methods"]
    s_bla = res["suites"]["Blind_Setup_A"]["macro"]["Main_22_13"]["methods"]
    for disp, _, blk, _, _ in METHODS_ALL:
        blk_lbl = "A (Native)" if blk == "A" else ("B (+OwnDP)" if blk == "B" else "**Ours**")
        p, p15, bb, ba = s_pub[disp], s_pub15[disp], s_blb[disp], s_bla[disp]
        md.append(
            f"| {blk_lbl} | {disp} | {p['mean_utility']:.3f} | {p['acc_pct']:.1f} | {p['mand_recall_pct']:.1f} | {p['mean_queue_len']:.2f} | "
            f"{p15['mean_utility']:.3f} | {bb['mean_utility']:.3f} | {bb['mand_recall_pct']:.1f} | "
            f"{ba['mean_utility']:.3f} | {ba['mand_recall_pct']:.1f} |"
        )
    md.append("")

    # 2. Win-rates & Pooled Cluster Bootstrap vs Native vs +OwnDP
    md.extend([
        "## 2. CoVoI Win Counts & Pooled Two-Stage Cluster Bootstrap (`All 3 Caps`, Holm–Bonferroni across all 14 baselines)",
        "",
    ])
    for skey in ("Public_4", "Blind_Setup_B", "Blind_Setup_A"):
        so = res["suites"][skey]
        m2 = so["macro"]["Main_22_13"]
        m3 = so["macro"]["All_3_Caps"]
        best_a_name = max(BLOCK_A_NAMES, key=lambda b: m2["methods"][b]["mean_utility"])
        best_b_name = max(BLOCK_B_NAMES, key=lambda b: m2["methods"][b]["mean_utility"])
        md.extend([
            f"### {skey}: {so['title']}",
            f"- **Main (`2/2, 1/3`) Macro U**: `CoVoI = {m2['methods']['CoVoI']['mean_utility']:.3f}` vs Best Block-A Native (`{best_a_name} = {m2['methods'][best_a_name]['mean_utility']:.3f}`, `d={m2['methods']['CoVoI']['mean_utility'] - m2['methods'][best_a_name]['mean_utility']:+.3f}`) vs Best Block-B (`{best_b_name} = {m2['methods'][best_b_name]['mean_utility']:.3f}`, `d={m2['methods']['CoVoI']['mean_utility'] - m2['methods'][best_b_name]['mean_utility']:+.3f}`).",
            f"- **Cell Wins (`CoVoI` vs Best Block-A Native)**: `{m2['wins_vs_best_a']}` (`Main`), `{m3['wins_vs_best_a']}` (`All 3 Caps`).",
            f"- **Cell Wins (`CoVoI` vs Best Block-B `+OwnDP`)**: `{m2['wins_vs_best_b']}` (`Main`), `{m3['wins_vs_best_b']}` (`All 3 Caps`).",
            "",
            "| Baseline | Block | Mean dU (`Main 2/2,1/3`) | 95% CI (`Main`) | p_holm (`Main`) | Mean dU (`All 3 Caps`) | 95% CI (`All 3`) | p_holm (`All 3`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for bname in ALL_BASELINE_NAMES:
            blk = "A" if bname in BLOCK_A_NAMES else "B"
            st2 = m2["pooled_cluster_boot_vs_baselines"][bname]
            st3 = m3["pooled_cluster_boot_vs_baselines"][bname]
            md.append(
                f"| {bname} | {blk} | {st2['mean_diff']:+.3f} | [{st2['ci95_low']:+.3f}, {st2['ci95_high']:+.3f}] | {st2['p_holm']:.4f} | "
                f"{st3['mean_diff']:+.3f} | [{st3['ci95_low']:+.3f}, {st3['ci95_high']:+.3f}] | {st3['p_holm']:.4f} |"
            )
        md.append("")

    # 3. E1-1 Queue-Aware CoT external reference (strict same-backbone pairing; no cross-backbone subtraction)
    e1_rows = _load_e1_1_reference()
    if e1_rows:
        # Verified same-backbone Qwen/Qwen3-8B CoVoI values (independent_clarify) from `04_e1_3_qwen8b_public/e1_3_qwen8b_public.md`
        qwen8b_covoi = {
            ("MediQ-Test-Disjoint", "2/2"): 3.575,
            ("MediQ-Test-Disjoint", "1/3"): -0.222,
            ("ContractNLI-Triage", "2/2"): 4.442,
            ("ContractNLI-Triage", "1/3"): -0.849,
        }
        md.extend([
            "## 3. External Prompting Baseline Reference (`Queue-Aware CoT` from E1-1, Live API Evaluated on MediQ & ContractNLI)",
            "",
            "> **Backbone Alignment Note**: Same-backbone `Delta` is reported ONLY for `Qwen/Qwen3-8B` vs. `E1-3` `Qwen/Qwen3-8B CoVoI` (`independent_clarify`). `deepseek-v4.1-flash-1017` Queue-CoT is listed purely as a reference (`NA` for cross-backbone subtraction vs `Qwen3.5-35B`).",
            "",
            "| Domain | Cap | Backbone | Queue-CoT U | Same-Backbone CoVoI U | Same-Backbone Delta | Queue-CoT Mean Q |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ])
        for r in e1_rows:
            key_q = (r["domain"], r["cap"])
            if r["model"] == "Qwen/Qwen3-8B" and key_q in qwen8b_covoi:
                cov_u = qwen8b_covoi[key_q]
                cov_s = f"{cov_u:.3f}"
                del_s = f"{cov_u - float(r['mean_utility']):+.3f}"
            else:
                cov_s = "NA (diff. backbone)"
                del_s = "NA"
            md.append(
                f"| {r['domain']} | {r['cap']} | {r['model']} | {r['mean_utility']:.3f} | {cov_s} | {del_s} | {r['mean_queue_len']:.2f} |"
            )
        md.append("")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")


def _rename_legacy_proxies(obj: Any) -> Any:
    rmap = {
        "ADEPT (Entropy-Clarify)": "Entropy-ASK (Proxy)",
        "DREAM (Consensus-Defer)": "Consensus-DEFER (Proxy)",
    }
    if isinstance(obj, dict):
        return {rmap.get(k, k): _rename_legacy_proxies(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_legacy_proxies(v) for v in obj]
    if isinstance(obj, str):
        return rmap.get(obj, obj)
    return obj


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rewrite-only", action="store_true", help="Rewrite MD/TeX & display names from existing JSON without re-running simulations.")
    args = parser.parse_args()

    if args.rewrite_only and OUT_JSON.exists():
        result = _rename_legacy_proxies(json.loads(OUT_JSON.read_text(encoding="utf-8")))
        OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        elapsed = float(result["meta"].get("elapsed_sec", 0.0))
        _write_markdown(result, elapsed)
        _write_latex_table(result)
        print(f"[Rewrite-Only Done] Updated {OUT_JSON.name}, {OUT_MD.name}, {OUT_TEX.name}")
        return

    t0 = time.time()
    pub_domains = [d for d in get_primary_public_domains() if d["is_primary4"]]
    blind_b_domains, blind_emap = _build_blind_domains("B")
    blind_a_domains, _ = _build_blind_domains("A")

    suites: Dict[str, Any] = {}
    suites["Public_4"] = _eval_suite(
        "Public_4",
        "4 Canonical Public Domains (MediQ, ContractNLI, ShARC_B, TauBench_B)",
        pub_domains,
        entity_map=None,
    )
    suites["Blind_Setup_B"] = _eval_suite(
        "Blind_Setup_B",
        "Exp 4 Entity-Disjoint Blind Holdout — Setup B (DS-v4.1-Flash -> Oracle)",
        blind_b_domains,
        entity_map=blind_emap,
    )
    suites["Blind_Setup_A"] = _eval_suite(
        "Blind_Setup_A",
        "Exp 4 Entity-Disjoint Blind Holdout — Setup A (Qwen3-8B -> DS-v4.1-Flash)",
        blind_a_domains,
        entity_map=blind_emap,
    )

    elapsed = time.time() - t0
    result = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(elapsed, 2),
            "n_seeds": N_SEEDS,
            "api_spend_rmb": 0.0,
            "block_a_native": BLOCK_A_NAMES,
            "block_b_controlled_dp": BLOCK_B_NAMES,
        },
        "suites": suites,
        "e1_1_queue_cot_reference": _load_e1_1_reference(),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(result, elapsed)
    _write_latex_table(result)
    print(f"\n[Done] Wrote:\n  {OUT_JSON}\n  {OUT_MD}\n  {OUT_TEX}\nElapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
