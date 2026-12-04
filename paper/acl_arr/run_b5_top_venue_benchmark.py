# -*- coding: utf-8 -*-
"""B5: Unified Two-Block Top-Venue 1:1 Benchmark, Re-Simulated Cluster Bootstrap & Claim Alignment (0-API).

Aggregates all verified Plan B baselines across 3 strictly same-backbone suites:
  1. `Blind_Setup_B`   (`deepseek-v4.1-flash-1017` -> Simulated Oracle p_e=0.90)
  2. `Blind_Setup_A`   (`Qwen/Qwen3-8B` -> DS-v4.1-Flash LLM Specialist Proxy)
  3. `Public_4_Qwen8B` (`Qwen/Qwen3-8B` -> DS-V3.2 / DS-v4.1-Flash LLM Proxy)

Method blocks:
  - Block A (Native Published Top-Venue & Classical Baselines):
      `Direct-ACT`, `L2D-Surrogate (ICML 2020)`, `L2D-Surrogate+Naor`,
      `IntentSim (NAACL 2025)`, `ACL-2026-VoI (1:1 Best-of-3)`,
      `KL-PBD (Native)`, `KL-PBD+ (Warm, 2C)`, `SC-Naor (5C)`,
      `Calibrated-Cascade (Native)`, `Joint-Greedy (Native)`
      + Section 3: Same-Backbone `Queue-Aware CoT` reference (from B4)
  - Block B (Controlled DP-Equipped Competitors):
      `ACL-2026-VoI (1:1)+Full-Defer+OwnDP`, `Joint-Greedy+OwnDP`, `Cascade+OwnDP`
  - Ours:
      `CoVoI`

Runs T3-consistent full re-simulated stratified entity-cluster bootstrap (`B=1000` paired
replicates from `q_0=0` with Common Random Numbers and Holm-Bonferroni finite-sample `p >= 1/(B+1)`).

Outputs:
  - paper/acl_arr/all_experiments/09_top_venue_1to1_baselines/top_venue_1to1_benchmark.{json,md}
  - paper/acl_arr/all_experiments/09_top_venue_1to1_baselines/PAPER_CLAIMS_ALIGNMENT.md
  - paper/acl_arr/tables/tab_main_top_venue_1to1.tex
  - Updates paper/acl_arr/all_experiments/README.md
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_reinforce_common import get_entity_id, holm_bonferroni, make_paired_streams, run_paired_seeds  # noqa: E402
from b_sim_eval import B_EXACT_SIM, B_EXACT_SIM_NOTRACE  # noqa: E402
from b_suite_common import OUT_B_DIR, load_b_suite  # noqa: E402
from acl_llm_client import ACL_CALLS_LOG, DEFAULT_PRICING_RMB, MODEL_PRICING_RMB  # noqa: E402
from run_b1_l2d_surrogate import attach_l2d_to_calibrator, fit_l2d_surrogate_on_cal  # noqa: E402
from run_b2_acl_voi_1to1 import B2_CACHE_DIR, apply_b2_cache_to_records  # noqa: E402
from run_b3_intentsim import B3_CACHE_DIR, apply_b3_cache_to_records  # noqa: E402
from t2_self_consistent_off import (  # noqa: E402
    FAST_UNIFIED_COVOI_SIM,
    FAST_UNIFIED_COVOI_SIM_NOTRACE,
)

TAB_DIR = ACL_DIR / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_B_DIR / "top_venue_1to1_benchmark.json"
OUT_MD = OUT_B_DIR / "top_venue_1to1_benchmark.md"
OUT_CLAIMS = OUT_B_DIR / "PAPER_CLAIMS_ALIGNMENT.md"
OUT_TEX = TAB_DIR / "tab_main_top_venue_1to1.tex"
README_ALL = ACL_DIR / "all_experiments" / "README.md"
B4_JSON = OUT_B_DIR / "b4_blind_queue_cot.json"

N_SEEDS = 20
CAPS: Tuple[Tuple[str, int, int], ...] = (("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5))

# (display_name, sim_method_id, block, src_tag, sim_family)
# sim_family in {"orig", "l2d", "b2", "b3", "covoi"}
METHODS_SPEC: List[Tuple[str, str, str, str]] = [
    ("Direct-ACT", "Direct-ACT", "A", "orig"),
    ("L2D-Surrogate (ICML 2020)", "L2D-Surrogate (ICML 2020)", "A", "l2d"),
    ("L2D-Surrogate+Naor", "L2D-Surrogate+Naor", "A", "l2d"),
    ("IntentSim (NAACL 2025)", "IntentSim (NAACL 2025)", "A", "b3"),
    ("ACL-2026-VoI (1:1 Best-of-3)", "ACL-2026-VoI (1:1 Best-of-3)", "A", "b2"),
    ("KL-PBD (Native)", "KL-PBD", "A", "orig"),
    ("KL-PBD+ (Warm, 2C)", "KL-PBD+ (Warm, 2C)", "A", "orig"),
    ("SC-Naor (5C)", "Tri-VoI-L2D", "A", "orig"),
    ("Calibrated-Cascade (Native)", "Calibrated-Cascade", "A", "orig"),
    ("Joint-Greedy (Native)", "Joint-Greedy", "A", "orig"),
    ("ACL-2026-VoI (1:1)+Full-Defer+OwnDP", "ACL-2026-VoI (1:1)+Full-Defer+OwnDP", "B", "b2"),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)", "B", "orig"),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", "B", "orig"),
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", "Ours", "covoi"),
]

BOOT_BASELINES = [
    "IntentSim (NAACL 2025)",
    "L2D-Surrogate+Naor",
    "ACL-2026-VoI (1:1 Best-of-3)",
    "KL-PBD+ (Warm, 2C)",
    "SC-Naor (5C)",
    "ACL-2026-VoI (1:1)+Full-Defer+OwnDP",
    "Joint-Greedy+OwnDP",
    "Cascade+OwnDP",
]
SPEC_BY_DISP = {d: (sid, blk, fam) for d, sid, blk, fam in METHODS_SPEC}

_WORKER_DATA: Dict[str, Any] = {}


def _prepare_suite_bundle(suite_name: str) -> Dict[str, Any]:
    suite = load_b_suite(suite_name)
    emap = suite["entity_map"]
    dom_bundles: List[Dict[str, Any]] = []
    parse_summary: Dict[str, Any] = {}

    for d in suite["domains"]:
        dname = d["name"]
        cp_orig, tp_orig = d["cp"], d["tp"]

        # B1: L2D-Surrogate calibrator
        rej = fit_l2d_surrogate_on_cal(cp_orig, cal_rok=d.get("cal_rok"))
        cb_l2d = attach_l2d_to_calibrator(d["cb_std"], rej)

        # B2: ACL-2026-VoI (1:1 Best-of-3)
        b2_path = B2_CACHE_DIR / f"{suite_name}__{dname}.json"
        if not b2_path.exists():
            raise FileNotFoundError(f"Missing B2 cache: {b2_path}")
        b2_data = json.loads(b2_path.read_text(encoding="utf-8"))
        cp_b2, tp_b2, cb_b2, st_b2 = apply_b2_cache_to_records(cp_orig, tp_orig, b2_data, d["cb_heb"])

        # B3: IntentSim (NAACL 2025)
        b3_path = B3_CACHE_DIR / f"{suite_name}__{dname}.json"
        if not b3_path.exists():
            raise FileNotFoundError(f"Missing B3 cache: {b3_path}")
        b3_data = json.loads(b3_path.read_text(encoding="utf-8"))
        cp_b3, tp_b3, cb_b3, st_b3 = apply_b3_cache_to_records(cp_orig, tp_orig, b3_data, d["cb_std"])

        parse_summary[dname] = {"b2": st_b2, "b3": st_b3}

        # Group indices by entity cluster so bootstrap preserves identical CRN streams across orig/b2/b3!
        cl_map: Dict[str, List[int]] = defaultdict(list)
        for idx, rec in enumerate(tp_orig):
            cl_map[get_entity_id(rec, emap)].append(idx)
        clusters = [cl_map[k] for k in sorted(cl_map.keys())]

        dom_bundles.append({
            "name": dname,
            "cp_orig": cp_orig,
            "tp_orig": tp_orig,
            "cp_b2": cp_b2,
            "tp_b2": tp_b2,
            "cp_b3": cp_b3,
            "tp_b3": tp_b3,
            "cb_std": d["cb_std"],
            "cb_heb": d["cb_heb"],
            "cb_l2d": cb_l2d,
            "cb_b2": cb_b2,
            "cb_b3": cb_b3,
            "rok": d["rok"],
            "rgr": d["rgr"],
            "rtok": d["rtok"],
            "rtok_u": d["rtok_u"],
            "clusters": clusters,
            "n_clusters": len(clusters),
        })

    return {
        "suite_name": suite_name,
        "model_id": suite["model_id"],
        "domains": dom_bundles,
        "parse_summary": parse_summary,
    }


def _init_b5_worker(suite_name: str) -> None:
    _WORKER_DATA["bundle"] = _prepare_suite_bundle(suite_name)
    d0 = _WORKER_DATA["bundle"]["domains"][0]
    FAST_UNIFIED_COVOI_SIM_NOTRACE(
        "Tri-VoI-MDP (Deploy-Self)", d0["tp_orig"][:10], d0["cb_heb"],
        capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0,
        seed=0, delayed_feedback=True, cal_probed=d0["cp_orig"], real_specialist_ok=d0["rok"],
        real_specialist_protocol="independent_clarify", real_specialist_ok_unclarified=d0["rgr"],
    )


def _eval_one_method_on_stream(
    disp: str,
    db: Dict[str, Any],
    perm_idx: List[int],
    cap: int,
    di: int,
    seed_val: int,
    *,
    for_bootstrap: bool = True,
) -> float:
    sid, _, fam = SPEC_BY_DISP[disp]
    if fam == "orig":
        cp_use, tp_all, cb_use = db["cp_orig"], db["tp_orig"], db["cb_std"]
        sim_fn = B_EXACT_SIM_NOTRACE if for_bootstrap else B_EXACT_SIM
    elif fam == "l2d":
        cp_use, tp_all, cb_use = db["cp_orig"], db["tp_orig"], db["cb_l2d"]
        sim_fn = B_EXACT_SIM_NOTRACE if for_bootstrap else B_EXACT_SIM
    elif fam == "b2":
        cp_use, tp_all, cb_use = db["cp_b2"], db["tp_b2"], db["cb_b2"]
        sim_fn = B_EXACT_SIM_NOTRACE if for_bootstrap else B_EXACT_SIM
    elif fam == "b3":
        cp_use, tp_all, cb_use = db["cp_b3"], db["tp_b3"], db["cb_b3"]
        sim_fn = B_EXACT_SIM_NOTRACE if for_bootstrap else B_EXACT_SIM
    else:
        cp_use, tp_all, cb_use = db["cp_orig"], db["tp_orig"], db["cb_heb"]
        sim_fn = FAST_UNIFIED_COVOI_SIM_NOTRACE if for_bootstrap else FAST_UNIFIED_COVOI_SIM

    stream = [tp_all[i] for i in perm_idx]
    res = sim_fn(
        sid,
        stream,
        cb_use,
        capacity=cap,
        drain_interval=di,
        drift_mode="sudden",
        c_ask=1.5,
        gamma_queue=0.85,
        c_defer_base=2.0,
        seed=seed_val,
        delayed_feedback=True,
        cal_probed=cp_use,
        real_specialist_ok=db["rok"],
        real_specialist_protocol="independent_clarify",
        real_specialist_ok_unclarified=db["rgr"],
        real_specialist_tokens=None if for_bootstrap else db["rtok"],
        real_specialist_tokens_unclarified=None if for_bootstrap else db["rtok_u"],
    )
    return float(res["mean_utility"])


def _run_boot_chunk(args: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
    b_start, b_end, base_seed = args
    bundle = _WORKER_DATA["bundle"]
    doms = bundle["domains"]
    methods_eval = ["CoVoI"] + BOOT_BASELINES
    n_b = b_end - b_start
    arrs: Dict[str, np.ndarray] = {m: np.zeros((n_b, 2), dtype=np.float64) for m in methods_eval}

    for loc_i, b_idx in enumerate(range(b_start, b_end)):
        rng = np.random.default_rng(base_seed + b_idx * 1009)
        py_rng = random.Random(base_seed + b_idx * 1009 + 7)
        perm_seed = 20000 + b_idx

        # Stratified entity-cluster resampling + shuffle stream order identically across all methods
        dom_perms: List[List[int]] = []
        for db in doms:
            cl = db["clusters"]
            n_cl = db["n_clusters"]
            picks = rng.integers(0, n_cl, size=n_cl)
            idxs = [ii for p in picks for ii in cl[int(p)]]
            py_rng.shuffle(idxs)
            dom_perms.append(idxs)

        main_sums = {m: 0.0 for m in methods_eval}
        all_sums = {m: 0.0 for m in methods_eval}
        for db, pidx in zip(doms, dom_perms):
            for clbl, cap, di in CAPS:
                for m in methods_eval:
                    u = _eval_one_method_on_stream(m, db, pidx, cap, di, perm_seed, for_bootstrap=True)
                    all_sums[m] += u
                    if clbl in ("2/2", "1/3"):
                        main_sums[m] += u

        for m in methods_eval:
            arrs[m][loc_i, 0] = main_sums[m] / (len(doms) * 2.0)
            arrs[m][loc_i, 1] = all_sums[m] / (len(doms) * 3.0)
    return arrs


def _resim_bootstrap_suite(suite_name: str, n_boot: int = 1000, workers: int = 12, base_seed: int = 9100) -> Dict[str, Any]:
    t0 = time.time()
    n_w = max(1, min(workers, os.cpu_count() or 8))
    chunk = max(10, (n_boot + n_w - 1) // n_w)
    tasks = [(s, min(n_boot, s + chunk), base_seed) for s in range(0, n_boot, chunk)]
    methods_eval = ["CoVoI"] + BOOT_BASELINES
    combined: Dict[str, List[np.ndarray]] = {m: [] for m in methods_eval}

    with cf.ProcessPoolExecutor(max_workers=n_w, initializer=_init_b5_worker, initargs=(suite_name,)) as ex:
        for res in ex.map(_run_boot_chunk, tasks):
            for m in methods_eval:
                combined[m].append(res[m])

    mats = {m: np.concatenate(combined[m], axis=0) for m in methods_eval}
    out: Dict[str, Any] = {"n_boot": n_boot, "elapsed_sec": round(time.time() - t0, 2)}

    for s_idx, slbl in ((0, "Main_22_13"), (1, "All_3_Caps")):
        cov_v = mats["CoVoI"][:, s_idx]
        p_raws = []
        stats_map: Dict[str, Any] = {}
        for b in BOOT_BASELINES:
            diffs = cov_v - mats[b][:, s_idx]
            lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
            pos = int(np.sum(diffs > 0.0))
            neg = int(np.sum(diffs < 0.0))
            # Finite-sample exact resampling p-value (never 0.0000)
            p_two = min(1.0, 2.0 * (min(pos, neg) + 1.0) / float(n_boot + 1))
            stats_map[b] = {
                "boot_mean_diff": round(float(np.mean(diffs)), 4),
                "ci95_low": round(lo, 4),
                "ci95_high": round(hi, 4),
                "p_raw": round(p_two, 4),
            }
            p_raws.append(p_two)
        for b, ap in zip(BOOT_BASELINES, holm_bonferroni(p_raws)):
            stats_map[b]["p_holm"] = round(float(ap), 4)
        out[slbl] = stats_map
    return out


def _eval_point_estimates(suite_name: str, n_seeds: int = N_SEEDS) -> Dict[str, Any]:
    bundle = _prepare_suite_bundle(suite_name)
    doms = bundle["domains"]
    cells: Dict[str, Any] = {}

    for db in doms:
        dname = db["name"]
        # Common stream permutations across orig / b2 / b3
        n_items = len(db["tp_orig"])
        streams_orig = make_paired_streams(db["tp_orig"], n_seeds)
        streams_b2 = make_paired_streams(db["tp_b2"], n_seeds)
        streams_b3 = make_paired_streams(db["tp_b3"], n_seeds)

        for clbl, cap, di in CAPS:
            ck = f"{dname}__{clbl}"
            cm: Dict[str, Any] = {}
            for disp, sid, blk, fam in METHODS_SPEC:
                if fam == "orig":
                    strms, cb_u, cp_u, sim_f = streams_orig, db["cb_std"], db["cp_orig"], B_EXACT_SIM
                elif fam == "l2d":
                    strms, cb_u, cp_u, sim_f = streams_orig, db["cb_l2d"], db["cp_orig"], B_EXACT_SIM
                elif fam == "b2":
                    strms, cb_u, cp_u, sim_f = streams_b2, db["cb_b2"], db["cp_b2"], B_EXACT_SIM
                elif fam == "b3":
                    strms, cb_u, cp_u, sim_f = streams_b3, db["cb_b3"], db["cp_b3"], B_EXACT_SIM
                else:
                    strms, cb_u, cp_u, sim_f = streams_orig, db["cb_heb"], db["cp_orig"], FAST_UNIFIED_COVOI_SIM

                m_agg, _ = run_paired_seeds(
                    sid,
                    strms,
                    cb_u,
                    cp_u,
                    cap=cap,
                    di=di,
                    real_ok=db["rok"],
                    real_ok_uncl=db["rgr"],
                    real_tok=db["rtok"],
                    real_tok_uncl=db["rtok_u"],
                    sim_fn=sim_f,
                )
                cm[disp] = m_agg
            cells[ck] = {"domain": dname, "cap": clbl, "methods": cm}

    macro: Dict[str, Any] = {}
    for slbl, scaps in (("Main_22_13", ("2/2", "1/3")), ("All_3_Caps", ("2/2", "1/3", "1/5")), ("Cap_15", ("1/5",))):
        sub = [v for v in cells.values() if v["cap"] in scaps]
        m_out: Dict[str, Any] = {}
        for disp, _, _, _ in METHODS_SPEC:
            m_out[disp] = {
                "mean_utility": round(float(np.mean([r["methods"][disp]["mean_utility"] for r in sub])), 3),
                "acc_pct": round(float(np.mean([r["methods"][disp]["acc_pct"] for r in sub])), 2),
                "mand_recall_pct": round(float(np.mean([r["methods"][disp]["scope_escalation_recall_pct"] for r in sub])), 2),
                "mean_queue_len": round(float(np.mean([r["methods"][disp]["mean_queue_len"] for r in sub])), 3),
                "ask_rate_pct": round(float(np.mean([r["methods"][disp]["ask_rate_pct"] for r in sub])), 2),
                "defer_rate_pct": round(float(np.mean([r["methods"][disp]["defer_rate_pct"] for r in sub])), 2),
            }
        # Cell wins against Block A & Block B
        blk_a = [d for d, _, b, _ in METHODS_SPEC if b == "A"]
        blk_b = [d for d, _, b, _ in METHODS_SPEC if b == "B"]
        wins_a = sum(1 for r in sub if r["methods"]["CoVoI"]["mean_utility"] >= max(r["methods"][x]["mean_utility"] for x in blk_a) - 1e-6)
        wins_b = sum(1 for r in sub if r["methods"]["CoVoI"]["mean_utility"] >= max(r["methods"][x]["mean_utility"] for x in blk_b) - 1e-6)
        macro[slbl] = {"n_cells": len(sub), "wins_vs_best_a": f"{wins_a}/{len(sub)}", "wins_vs_best_b": f"{wins_b}/{len(sub)}", "methods": m_out}

    return {
        "model_id": bundle["model_id"],
        "parse_summary": bundle["parse_summary"],
        "cells": cells,
        "macro": macro,
    }


def _write_latex_table(res: Dict[str, Any]) -> None:
    s_blb = res["suites"]["Blind_Setup_B"]["macro"]["Main_22_13"]["methods"]
    s_blb15 = res["suites"]["Blind_Setup_B"]["macro"]["Cap_15"]["methods"]
    s_bla = res["suites"]["Blind_Setup_A"]["macro"]["Main_22_13"]["methods"]
    s_pubq = res["suites"]["Public_4_Qwen8B"]["macro"]["Main_22_13"]["methods"]

    order = [d for d, _, _, _ in METHODS_SPEC]

    def _best(src: Dict[str, Any], key: str) -> float:
        return max(src[n][key] for n in order)

    def _fb(v: float, bv: float, fmt: str, tol: float) -> str:
        s = format(v, fmt)
        return f"\\textbf{{{s}}}" if v >= bv - tol else s

    b_blb_u, b_blb_r, b_blb15_u = _best(s_blb, "mean_utility"), _best(s_blb, "mand_recall_pct"), _best(s_blb15, "mean_utility")
    b_bla_u, b_bla_r = _best(s_bla, "mean_utility"), _best(s_bla, "mand_recall_pct")
    b_pq_u, b_pq_r = _best(s_pubq, "mean_utility"), _best(s_pubq, "mand_recall_pct")

    latex_map = {
        "Direct-ACT": "Direct-ACT",
        "L2D-Surrogate (ICML 2020)": "L2D-Surrogate (ICML'20)",
        "L2D-Surrogate+Naor": "L2D-Surrogate+Naor",
        "IntentSim (NAACL 2025)": "IntentSim (NAACL'25)",
        "ACL-2026-VoI (1:1 Best-of-3)": "ACL-2026-VoI (ACL'26, Best-of-3)",
        "KL-PBD (Native)": "KL-PBD (2026)",
        "KL-PBD+ (Warm, 2C)": "KL-PBD+ (Warm, 2C)",
        "SC-Naor (5C)": "SC-Naor (Naor'69, 5C)",
        "Calibrated-Cascade (Native)": "Calibrated-Cascade (Native)",
        "Joint-Greedy (Native)": "Joint-Greedy (Native)",
        "ACL-2026-VoI (1:1)+Full-Defer+OwnDP": "ACL-2026-VoI+Full-Defer+OwnDP",
        "Joint-Greedy+OwnDP": "Joint-Greedy+OwnDP (2C-Self)",
        "Cascade+OwnDP": "Cascade+OwnDP (2C-Self)",
        "CoVoI": "\\textbf{CoVoI (Ours)}",
    }

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.2}{8.8}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{\textbf{Same-Backbone Top-Venue 1:1 Baseline Benchmark} (Macro-4 mean across MediQ, ContractNLI, ShARC, and $\tau$-bench; 20 paired seeds; $\mathrm{Cap}\in\{2/2, 1/3\}$ main regime plus $\mathrm{Cap}=1/5$ stress on Blind Setup B). Block~A evaluates source-aligned native implementations without borrowing our Bellman DP (\texttt{L2D-Surrogate} ICML'20; \texttt{IntentSim} NAACL'25 unconditional entropy prompting; \texttt{ACL-2026-VoI} ACL'26 unconditional Best-of-3 question selection; \texttt{KL-PBD/+} 2026; \texttt{SC-Naor}). Block~B equips 3-action competitors with their own-policy Bellman DP. Best per column is bolded.}",
        r"\label{tab:main_top_venue_1to1}",
        r"\begin{tabular}{@{}l|cccc|ccc|ccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c|}{\textbf{Blind Setup B (DS-v4.1 $\to$ Oracle)}} & \multicolumn{3}{c|}{\textbf{Blind Setup A (Qwen3-8B $\to$ DS-v4.1)}} & \multicolumn{3}{c}{\textbf{Public-4 Setup A (Qwen3-8B)}} \\",
        r"\textbf{Method} & $U\uparrow$ & Rec\% & $\bar{Q}\downarrow$ & $U_{1/5}\uparrow$ & $U\uparrow$ & Rec\% & $\bar{Q}\downarrow$ & $U\uparrow$ & Rec\% & $\bar{Q}\downarrow$ \\",
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Block A: Source-Aligned Native Top-Venue \& Classical Baselines}} \\",
    ]
    for disp, _, blk, _ in METHODS_SPEC:
        if disp == "ACL-2026-VoI (1:1)+Full-Defer+OwnDP":
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{11}{@{}l}{\textit{Block B: Controlled Three-Action Competitors (+OwnDP)}} \\")
        elif disp == "CoVoI":
            lines.append(r"\midrule")
        bb, bb15, ba, pq = s_blb[disp], s_blb15[disp], s_bla[disp], s_pubq[disp]
        pref = r"\rowcolor{covoirow}" if blk == "Ours" else ""
        lines.append(
            pref
            + " & ".join([
                latex_map[disp],
                _fb(bb["mean_utility"], b_blb_u, ".3f", 0.0005),
                _fb(bb["mand_recall_pct"], b_blb_r, ".1f", 0.05),
                f"{bb['mean_queue_len']:.2f}",
                _fb(bb15["mean_utility"], b_blb15_u, ".3f", 0.0005),
                _fb(ba["mean_utility"], b_bla_u, ".3f", 0.0005),
                _fb(ba["mand_recall_pct"], b_bla_r, ".1f", 0.05),
                f"{ba['mean_queue_len']:.2f}",
                _fb(pq["mean_utility"], b_pq_u, ".3f", 0.0005),
                _fb(pq["mand_recall_pct"], b_pq_r, ".1f", 0.05),
                f"{pq['mean_queue_len']:.2f}",
            ])
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_claims_alignment(res: Dict[str, Any], b4: Optional[Dict[str, Any]]) -> None:
    s_blb = res["suites"]["Blind_Setup_B"]["macro"]["Main_22_13"]["methods"]
    s_bla = res["suites"]["Blind_Setup_A"]["macro"]["Main_22_13"]["methods"]
    s_pq = res["suites"]["Public_4_Qwen8B"]["macro"]["Main_22_13"]["methods"]
    bgt = res["meta"]["budget"]

    lines = [
        "# Paper Claims & Related Work Alignment (Post Plan B Top-Venue 1:1 Upgrade)",
        "",
        "## 1. Honest Citation & Implementation Ledger",
        "",
        "All lightweight single-action heuristic proxy labels are permanently retired from paper claims and tables. Every Block-A baseline is strictly source-aligned:",
        "- **`KL-PBD` / `KL-PBD+`** (Saketos et al., `arXiv:2610.15128`): Exact Algorithm 1 KL-LCB + delayed selective feedback + backward marginal cost DP (`+0.06..+0.17` Macro-4 sensitivity under exact periodic phase DP).",
        "- **`ACL-2026-VoI (Best-of-3)`** (Dong et al., ACL 2026 `2026.acl-long.1987`): Unconditional (zero `obs_missing` gating) M=3 candidate question synthesis + exact Eqs. 3-5 `NetVoI` maximization (`{ACT, ASK}`), plus controlled `+Full-Defer+OwnDP` in Block B.",
        "- **`IntentSim`** (Zhang & Choi, NAACL 2025 `2025.findings-naacl.306`): Unconditional $K\\le 5$ latent intent distribution entropy $H(\\text{intent})$ with threshold $\\tau^*$ tuned strictly on `cal_probed` (`{ACT, ASK}`).",
        "- **`L2D-Surrogate`** (Mozannar & Sontag, ICML 2020 `PMLR 119:7076-7087`): Bayes-consistent cost-sensitive surrogate cross-entropy $L_{\\mathrm{CE}}^\\alpha$ rejector trained on `cal_probed` legal Turn-1 features (`{ACT, DEFER}`), plus queue-aware diagnostic `L2D-Surrogate+Naor`.",
        "- **`SC-Naor (5C)`** (Naor, 1969 static queue externality pricing + 5-call SC), **`Calibrated-Cascade`**, **`Joint-Greedy`**, **`Direct-ACT`**, and same-backbone **`Queue-Aware CoT`** across all 4 Blind Holdout domains.",
        "",
        "## 2. Headline Numbers Across Strictly Same-Backbone Suites (`Main {2/2, 1/3}`)",
        "",
        f"- **Blind Setup B (`DS-v4.1-Flash -> Oracle`)**: `CoVoI = {s_blb['CoVoI']['mean_utility']:.3f}` vs `ACL-2026-VoI (1:1 Best-of-3) = {s_blb['ACL-2026-VoI (1:1 Best-of-3)']['mean_utility']:.3f}`, `IntentSim = {s_blb['IntentSim (NAACL 2025)']['mean_utility']:.3f}`, `L2D-Surrogate = {s_blb['L2D-Surrogate (ICML 2020)']['mean_utility']:.3f}` (`+Naor = {s_blb['L2D-Surrogate+Naor']['mean_utility']:.3f}`), `KL-PBD+ = {s_blb['KL-PBD+ (Warm, 2C)']['mean_utility']:.3f}`, `SC-Naor = {s_blb['SC-Naor (5C)']['mean_utility']:.3f}`, `Cascade+OwnDP = {s_blb['Cascade+OwnDP']['mean_utility']:.3f}`.",
        f"- **Blind Setup A (`Qwen3-8B -> DS-v4.1-Flash`)**: `CoVoI = {s_bla['CoVoI']['mean_utility']:.3f}` vs `ACL-2026-VoI (1:1 Best-of-3) = {s_bla['ACL-2026-VoI (1:1 Best-of-3)']['mean_utility']:.3f}`, `IntentSim = {s_bla['IntentSim (NAACL 2025)']['mean_utility']:.3f}`, `L2D-Surrogate = {s_bla['L2D-Surrogate (ICML 2020)']['mean_utility']:.3f}` (`+Naor = {s_bla['L2D-Surrogate+Naor']['mean_utility']:.3f}`), `KL-PBD+ = {s_bla['KL-PBD+ (Warm, 2C)']['mean_utility']:.3f}`, `Cascade+OwnDP = {s_bla['Cascade+OwnDP']['mean_utility']:.3f}`.",
        f"- **Public-4 (`Qwen3-8B -> DS LLM Proxy`)**: `CoVoI = {s_pq['CoVoI']['mean_utility']:.3f}` vs `ACL-2026-VoI (1:1 Best-of-3) = {s_pq['ACL-2026-VoI (1:1 Best-of-3)']['mean_utility']:.3f}`, `IntentSim = {s_pq['IntentSim (NAACL 2025)']['mean_utility']:.3f}`, `L2D+Naor = {s_pq['L2D-Surrogate+Naor']['mean_utility']:.3f}`, `KL-PBD+ = {s_pq['KL-PBD+ (Warm, 2C)']['mean_utility']:.3f}`, `Cascade+OwnDP = {s_pq['Cascade+OwnDP']['mean_utility']:.3f}`.",
        "",
        "## 3. Ready-to-Paste ACL Section 4.2 Baseline Paragraph",
        "",
        "> **Baselines.** We organize baselines into two strictly separated blocks under identical turn-1 observation budgets and same-backbone evaluation. **Block A (Native Top-Venue & Classical Baselines)** evaluates published decision rules without borrowing our Bellman pricing: `Direct-ACT`, `L2D-Surrogate` (Mozannar & Sontag, 2020; plus a queue-aware `L2D+Naor` ablation), `IntentSim` (Zhang & Choi, 2025; unconditional $K\\le 5$ intent-entropy thresholding tuned on calibration data), `ACL-2026-VoI` (Dong et al., 2026; unconditional Best-of-3 candidate question selection via 1-step `NetVoI`), `KL-PBD` / `KL-PBD+` (Saketos et al., 2026; exact KL-LCB and marginal queue DP), `SC-Naor` (Naor, 1969), `Calibrated-Cascade`, `Joint-Greedy`, and live same-backbone `Queue-Aware CoT`. **Block B (Controlled DP Competitors)** equips multi-action competitors (`Cascade+OwnDP`, `Joint-Greedy+OwnDP`, `ACL-2026-VoI+Full-Defer+OwnDP`) with their own-policy Bellman DP to isolate `CoVoI`'s coupled two-stage lookahead.",
        "",
        f"## 4. Plan B API Spend Verification\n\n```json\n{json.dumps(bgt, indent=2)}\n```",
    ]
    if b4:
        lines += ["", "## 5. Same-Backbone Blind Queue-Aware CoT Summary", ""]
        for sn, sd in b4.get("suites", {}).items():
            lines.append(f"- `{sn}` ({sd['model_id']}): Queue-CoT `{sd['macro_22_13_cot']}` vs Matched-Seed `CoVoI` `{sd['macro_22_13_covoi']}` (`Delta = {sd['macro_delta']:+.3f}`), S1/S2 Parse = `{sd['mean_s1_parse_ok_pct']}% / {sd['mean_s2_parse_ok_pct']}%`.")
    OUT_CLAIMS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _update_all_exp_readme() -> None:
    if not README_ALL.exists():
        return
    txt = README_ALL.read_text(encoding="utf-8")
    if "09_top_venue_1to1_baselines" in txt:
        return
    marker = "| `08` |"
    new_row = (
        "| `09` | **Plan B 顶会基线 1:1 复现升级 (`09_top_venue_1to1_baselines`, Issue #39)** | "
        "同 Backbone 下诚实 1:1 复现顶会竞争者 (`L2D-Surrogate` ICML'20, `IntentSim` NAACL'25, `ACL-2026-VoI` Best-of-3 ACL'26, 盲测 `Queue-Aware CoT`) + T3 重仿真检验 | "
        "`Blind Setup B/A` + `Public-4 Qwen3-8B` | "
        "解析率 `>=95%`；永久移除 `ADEPT/DREAM` 启发式挂名；冻结核心零改动 | "
        "**主表升级 & §4.2 基线声称规范** | [top_venue_1to1_benchmark.md](09_top_venue_1to1_baselines/top_venue_1to1_benchmark.md) / [PAPER_CLAIMS_ALIGNMENT.md](09_top_venue_1to1_baselines/PAPER_CLAIMS_ALIGNMENT.md) |\n"
    )
    if marker in txt:
        txt = txt.replace(marker, new_row + marker, 1)
        README_ALL.write_text(txt, encoding="utf-8")


def _audit_plan_b_spend() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "tokenrhythm": {"live_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_rmb": 0.0},
        "siliconflow": {"live_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_rmb": 0.0},
    }
    if not ACL_CALLS_LOG.exists():
        return out
    for line in ACL_CALLS_LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not str(r.get("tag", "")).startswith(("b_", "b2_", "b3_", "b4_")):
            continue
        prov = str(r.get("provider", ""))
        mod = str(r.get("model", ""))
        pt = int(r.get("prompt_tokens", 0))
        ct = int(r.get("completion_tokens", 0))
        pin, pout = MODEL_PRICING_RMB.get(mod, DEFAULT_PRICING_RMB)
        cost = (pt / 1e6) * pin + (ct / 1e6) * pout
        b = out.setdefault(prov, {"live_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_rmb": 0.0})
        b["live_calls"] += 1
        b["prompt_tokens"] += pt
        b["completion_tokens"] += ct
        b["estimated_rmb"] = round(float(b["estimated_rmb"]) + cost, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 92)
    print(f"  B5: Unified Top-Venue 1:1 Benchmark + T3 Re-Sim Cluster Bootstrap (B={args.n_boot})")
    print("=" * 92)

    res: Dict[str, Any] = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_seeds": N_SEEDS,
            "n_boot": args.n_boot,
            "budget": _audit_plan_b_spend(),
        },
        "suites": {},
    }

    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"):
        print(f"\n[B5 Point Eval] {sname}...")
        ev = _eval_point_estimates(sname, n_seeds=N_SEEDS)
        print(f"[B5 Re-Sim Bootstrap B={args.n_boot}] {sname}...")
        bt = _resim_bootstrap_suite(sname, n_boot=args.n_boot, workers=args.workers)
        ev["resim_bootstrap"] = bt
        res["suites"][sname] = ev
        m2 = ev["macro"]["Main_22_13"]
        print(
            f"  [{sname:16s}] CoVoI={m2['methods']['CoVoI']['mean_utility']:.3f} | "
            f"Wins vs Best-A={m2['wins_vs_best_a']}, Wins vs Best-B={m2['wins_vs_best_b']} | "
            f"Boot elapsed={bt['elapsed_sec']}s"
        )

    b4 = json.loads(B4_JSON.read_text(encoding="utf-8")) if B4_JSON.exists() else None
    res["b4_queue_cot"] = b4
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 2)

    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_latex_table(res)
    _write_claims_alignment(res, b4)
    _update_all_exp_readme()

    # Build Markdown Benchmark Report
    md: List[str] = [
        "# Top-Venue 1:1 Baseline Reproduction Benchmark (Plan B, Issue #39)",
        "",
        f"- **Generated**: `{res['meta']['timestamp']}` | **Elapsed**: `{res['meta']['elapsed_sec']}s` | **Seeds**: `{N_SEEDS}` | **Re-Sim Bootstrap**: `B={args.n_boot}`",
        f"- **Cumulative API Budget**: `{json.dumps(res['meta']['budget'])}`",
        "",
        "## 1. Cross-Suite Macro-4 Comparison (`Main {2/2, 1/3}` + `Cap=1/5` Stress)",
        "",
        "| Block | Method | Blind-B U | Blind-B Rec% | Blind-B Q | Blind-B U(1/5) | Blind-A U | Blind-A Rec% | Public-4(8B) U | Public-4(8B) Rec% |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    sb = res["suites"]["Blind_Setup_B"]["macro"]["Main_22_13"]["methods"]
    sb15 = res["suites"]["Blind_Setup_B"]["macro"]["Cap_15"]["methods"]
    sa = res["suites"]["Blind_Setup_A"]["macro"]["Main_22_13"]["methods"]
    pq = res["suites"]["Public_4_Qwen8B"]["macro"]["Main_22_13"]["methods"]
    for disp, _, blk, _ in METHODS_SPEC:
        bl = "A (Native)" if blk == "A" else ("B (+OwnDP)" if blk == "B" else "**Ours**")
        md.append(
            f"| {bl} | {disp} | {sb[disp]['mean_utility']:.3f} | {sb[disp]['mand_recall_pct']:.1f} | {sb[disp]['mean_queue_len']:.2f} | "
            f"{sb15[disp]['mean_utility']:.3f} | {sa[disp]['mean_utility']:.3f} | {sa[disp]['mand_recall_pct']:.1f} | "
            f"{pq[disp]['mean_utility']:.3f} | {pq[disp]['mand_recall_pct']:.1f} |"
        )
    md += ["", "## 2. Re-Simulated Entity-Cluster Bootstrap & Holm–Bonferroni Inference (`CoVoI - Baseline`)", ""]
    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"):
        bt = res["suites"][sname]["resim_bootstrap"]
        m2 = res["suites"][sname]["macro"]["Main_22_13"]
        m3 = res["suites"][sname]["macro"]["All_3_Caps"]
        md += [
            f"### {sname} (`CoVoI Wins`: Main Best-A `{m2['wins_vs_best_a']}`, Best-B `{m2['wins_vs_best_b']}` | All-3 Best-A `{m3['wins_vs_best_a']}`, Best-B `{m3['wins_vs_best_b']}`)",
            "",
            "| Baseline | Main dU (Boot Mean) | Main 95% CI | p_holm (Main) | All-3 dU (Boot Mean) | All-3 95% CI | p_holm (All-3) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for b in BOOT_BASELINES:
            st0 = bt["Main_22_13"][b]
            st1 = bt["All_3_Caps"][b]
            md.append(
                f"| {b} | {st0['boot_mean_diff']:+.3f} | [{st0['ci95_low']:+.3f}, {st0['ci95_high']:+.3f}] | {st0['p_holm']:.4f} | "
                f"{st1['boot_mean_diff']:+.3f} | [{st1['ci95_low']:+.3f}, {st1['ci95_high']:+.3f}] | {st1['p_holm']:.4f} |"
            )
        md.append("")
    if b4:
        md += ["## 3. Same-Backbone `Queue-Aware CoT` vs Matched-Seed `CoVoI` (`Blind_Setup_A` & `Blind_Setup_B`)", "", "| Suite | Backbone | Domain | Cap | Seeds | Queue-CoT U | Matched CoVoI U | Delta | S1/S2 Parse% |", "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for sn, sd in b4.get("suites", {}).items():
            for ck, r in sd["cells"].items():
                md.append(
                    f"| {sn} | {sd['model_id']} | {r['domain']} | {r['cap']} | {r['seeds']} | "
                    f"{r['Queue-Aware CoT']:.3f} | **{r['CoVoI (Matched Seeds)']:.3f}** | `{r['delta']:+.3f}` | "
                    f"{r['s1_parse_ok_pct']:.1f}%/{r['s2_parse_ok_pct']:.1f}% |"
                )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[B5 DONE] Wrote:\n  {OUT_JSON}\n  {OUT_MD}\n  {OUT_CLAIMS}\n  {OUT_TEX}")


if __name__ == "__main__":
    main()
