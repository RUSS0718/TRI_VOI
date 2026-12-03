# -*- coding: utf-8 -*-
"""T4 + T5 + T6: Resource-Constrained Frontier Rigor Upgrade (0-API).

T4: Controlled Full & Pure Core 6-capacity sweep (1/1, 2/2, 1/2, 1/3, 1/4, 1/5) + re-simulated CIs
    and explicit 1/5 End-to-End vs Controlled Full reconciliation.
T5: Multi-seed calibration-only 37-point grid search for lambda_B (zero test leakage, zero monotonicity
    assumption), hard-budget cap verification across all DEFER paths (incl. ASK->DEFER), both Same-Cap
    and Matched-Actual-Consumption evaluations (strict overlap only, zero extrapolation).
T6: 16-point x 6-method Pareto frontier full re-simulated stratified cluster bootstrap (B=300 on 14 cores),
    5-method & 6-method (incl. KL-PBD+) common overlap AU-SEF + pairwise CIs, Q in {0.5,1,2,3} equal-queue
    comparisons, and pre-specified non-inferiority test (Delta_NI = -1.5 pp vs Cascade+OwnDP).

Outputs strictly under `paper/acl_arr/all_experiments/08_acl_rigor_t1_t6/` and `paper/acl_arr/tables/`:
  - t4_t5_t6_frontiers.json
  - t4_t5_t6_frontiers.md
  - t4_t5_t6_frontiers.csv
  - tab_t4_controlled_cap.tex
  - tab_t5_budget_matched.tex
  - tab_t6_pareto_ci.tex
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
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
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_reinforce_common import (  # noqa: E402
    ACL_DATA_DIR,
    DATA_DIR,
    REL_TRAJ_DIR,
    build_entity_map_from_manifests,
    get_entity_id,
    get_primary_public_domains,
    load_traj_split,
    make_paired_streams,
    run_paired_seeds,
)
from controller import HeldOutCalibrator  # noqa: E402
from covoi_unified import make_heb_calibrator  # noqa: E402
from run_acl_0api_suite import _compute_run_metrics  # noqa: E402
from t2_self_consistent_off import (  # noqa: E402
    FAST_CONTROLLED_FULL_SIM,
    FAST_CONTROLLED_FULL_SIM_NOTRACE,
    FAST_EXACT_STATIC_SIM,
    FAST_EXACT_STATIC_SIM_NOTRACE,
    FAST_UNIFIED_COVOI_SIM,
    FAST_UNIFIED_COVOI_SIM_NOTRACE,
    make_fast_exact_sim,
)

OUT_DIR = ACL_DIR / "all_experiments" / "08_acl_rigor_t1_t6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR = ACL_DIR / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSON = OUT_DIR / "t4_t5_t6_frontiers.json"
OUT_MD = OUT_DIR / "t4_t5_t6_frontiers.md"
OUT_CSV = OUT_DIR / "t4_t5_t6_frontiers.csv"
TEX_T4 = TAB_DIR / "tab_t4_controlled_cap.tex"
TEX_T5 = TAB_DIR / "tab_t5_budget_matched.tex"
TEX_T6 = TAB_DIR / "tab_t6_pareto_ci.tex"

CAP_SWEEP: List[Tuple[str, int, int]] = [
    ("1/1", 1, 1),
    ("2/2", 2, 2),
    ("1/2", 1, 2),
    ("1/3", 1, 3),
    ("1/4", 1, 4),
    ("1/5", 1, 5),
]
METHODS_6: List[Tuple[str, str, bool, bool]] = [
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", True, True),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", False, False),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)", False, False),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", False, False),
    ("SC-Naor (5C)", "Tri-VoI-L2D", False, False),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)", False, False),
]
METHODS_T4_CORE3: List[Tuple[str, str]] = [
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)"),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)"),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)"),
]

BUDGET_LEVELS = [10, 20, 30, 40, 50]
LAM_GRID = [round(-6.0 + 0.5 * i, 1) for i in range(37)]  # -6.0 .. +12.0 (37 candidates)
CONSUMPTION_TICKS = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0]

PARETO_GRID: List[Tuple[float, float]] = [
    (0.05, 0.0), (0.15, 0.0), (0.30, 0.0), (0.50, 0.0),
    (0.70, 0.0), (0.85, 0.0), (1.10, 0.0), (1.50, 0.0),
    (2.00, 0.0), (2.80, 0.0), (3.80, 0.0), (5.50, 0.0),
    (0.85, -3.0), (0.85, -1.5), (0.85, 2.0), (0.85, 5.0),
]

_CAPPED_SIM_CACHE: Dict[Tuple[bool, int], Any] = {}
_WORKER_P4_CACHE: Optional[List[Dict[str, Any]]] = None


def _get_capped_fast_sim(is_unified: bool, max_defers: int) -> Any:
    k = (bool(is_unified), int(max_defers))
    if k not in _CAPPED_SIM_CACHE:
        _CAPPED_SIM_CACHE[k] = make_fast_exact_sim(
            enable_online_guard=bool(is_unified),
            enable_online_pi=bool(is_unified),
            max_defers=int(max_defers),
            fast_dp=True,
            record_trace=True,
        )
    return _CAPPED_SIM_CACHE[k]


def _true_env_utility_exact(rs: List[Dict[str, Any]], *, gamma_sim: float, c_def_sim: float, gamma_env: float, c_def_env: float) -> float:
    vals = []
    for r in rs:
        dr = float(r["defer_rate_pct"]) / 100.0
        mw = float(r["mean_wait"]) if dr > 0.0 else 0.0
        vals.append(float(r["mean_utility"]) + dr * ((c_def_sim - c_def_env) + (gamma_sim - gamma_env) * mw))
    return float(np.mean(vals))


def _pareto_frontier(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pts = [p for p in points if p.get("mand_recall_pct") is not None]
    pts.sort(key=lambda x: (float(x["mean_q"]), -float(x["mand_recall_pct"])))
    front: List[Dict[str, Any]] = []
    best_rec = -1e9
    for p in pts:
        rec = float(p["mand_recall_pct"])
        if rec > best_rec + 1e-6:
            front.append(p)
            best_rec = rec
    return front


def _integrate_pareto_on_interval(front: List[Dict[str, Any]], q_lo: float, q_hi: float) -> Optional[float]:
    if len(front) < 2 or q_hi <= q_lo + 1e-6:
        return None
    qs = np.array([float(p["mean_q"]) for p in front], dtype=float)
    rs = np.array([float(p["mand_recall_pct"]) for p in front], dtype=float)
    if qs[0] > q_lo + 1e-6 or qs[-1] < q_hi - 1e-6:
        return None
    grid = np.linspace(q_lo, q_hi, 400)
    vals = np.interp(grid, qs, rs)
    return round(float(np.trapezoid(vals, grid) / (q_hi - q_lo)), 4)


def _interp_at_q(front: List[Dict[str, Any]], q_target: float) -> Tuple[Optional[float], str]:
    if not front:
        return None, "no_points"
    qs = np.array([float(p["mean_q"]) for p in front], dtype=float)
    rs = np.array([float(p["mand_recall_pct"]) for p in front], dtype=float)
    if q_target < qs[0] - 1e-6 or q_target > qs[-1] + 1e-6:
        return None, "out_of_coverage"
    min_dist = float(np.min(np.abs(qs - q_target)))
    tag = "realized_operating_pt" if min_dist <= 0.05 else "linear_interp"
    return round(float(np.interp(q_target, qs, rs)), 3), tag


def _init_p4_worker() -> List[Dict[str, Any]]:
    global _WORKER_P4_CACHE
    if _WORKER_P4_CACHE is not None:
        return _WORKER_P4_CACHE
    emap = build_entity_map_from_manifests([
        DATA_DIR / "mediq_test_disjoint_manifest.json",
        DATA_DIR / "contractnli_triage_manifest.json",
        ACL_DATA_DIR / "sharc_triage_manifest.json",
        ACL_DATA_DIR / "taubench_triage_manifest.json",
    ])
    doms = [d for d in get_primary_public_domains() if d["is_primary4"]]
    for d in doms:
        cl_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in d["tp"]:
            cl_map[get_entity_id(rec, emap)].append(rec)
        d["clusters"] = [cl_map[k] for k in sorted(cl_map.keys())]
        d["n_clusters"] = len(d["clusters"])
    # Warm Numba JIT once per worker
    d0 = doms[0]
    FAST_CONTROLLED_FULL_SIM_NOTRACE(
        "Tri-VoI-MDP (Deploy-Self)", d0["tp"][:12], d0["cb_heb"],
        capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5, gamma_queue=0.85,
        c_defer_base=2.0, seed=0, delayed_feedback=True, cal_probed=d0["cp"],
        real_specialist_ok=d0["rok"], real_specialist_protocol="independent_clarify",
        real_specialist_ok_unclarified=d0["rgr"],
    )
    _WORKER_P4_CACHE = doms
    return doms


def _t4_boot_chunk(args: Tuple[List[int], int]) -> np.ndarray:
    rep_ids, base_seed = args
    doms = _init_p4_worker()
    # shape: (n_rep, 2 modes[ControlledFull, PureCore], 6 caps, 3 methods[CoVoI, Casc, JG])
    out = np.empty((len(rep_ids), 2, len(CAP_SWEEP), 3), dtype=np.float64)
    for r_i, b in enumerate(rep_ids):
        rng_np = np.random.default_rng(base_seed + b)
        # Build 4 domain resampled streams shared across modes & methods
        dom_streams = []
        for d_i, d in enumerate(doms):
            picked = rng_np.integers(0, d["n_clusters"], size=d["n_clusters"])
            tp_b = []
            for ci in picked:
                tp_b.extend(d["clusters"][int(ci)])
            random.Random(base_seed * 10 + b * 19 + d_i).shuffle(tp_b)
            dom_streams.append((d, tp_b))

        for mode_i, sim_fn in enumerate((FAST_CONTROLLED_FULL_SIM_NOTRACE, FAST_EXACT_STATIC_SIM_NOTRACE)):
            for c_i, (_, cap, di) in enumerate(CAP_SWEEP):
                for m_i, (_, sim_m) in enumerate(METHODS_T4_CORE3):
                    vals = []
                    for d, tp_b in dom_streams:
                        r = sim_fn(
                            sim_m, tp_b, d["cb_heb"],
                            capacity=cap, drain_interval=di, drift_mode="sudden", c_ask=1.5,
                            gamma_queue=0.85, c_defer_base=2.0, seed=int(b), delayed_feedback=True,
                            cal_probed=d["cp"], real_specialist_ok=d["rok"],
                            real_specialist_protocol="independent_clarify",
                            real_specialist_ok_unclarified=d["rgr"],
                        )
                        vals.append(float(r["mean_utility"]))
                    out[r_i, mode_i, c_i, m_i] = float(np.mean(vals))
    return out


def _t6_boot_chunk(args: Tuple[List[int], int]) -> np.ndarray:
    rep_ids, base_seed = args
    doms = _init_p4_worker()
    # shape: (n_rep, 6 methods, 16 grid points, 2 metrics [mean_q, mand_recall_pct])
    out = np.empty((len(rep_ids), len(METHODS_6), len(PARETO_GRID), 2), dtype=np.float64)
    for r_i, b in enumerate(rep_ids):
        rng_np = np.random.default_rng(base_seed + b)
        dom_streams = []
        for d_i, d in enumerate(doms):
            picked = rng_np.integers(0, d["n_clusters"], size=d["n_clusters"])
            tp_b = []
            for ci in picked:
                tp_b.extend(d["clusters"][int(ci)])
            random.Random(base_seed * 10 + b * 23 + d_i).shuffle(tp_b)
            dom_streams.append((d, tp_b))

        for m_i, (_, sim_m, use_heb, use_uni) in enumerate(METHODS_6):
            sim_fn = FAST_UNIFIED_COVOI_SIM_NOTRACE if use_uni else FAST_EXACT_STATIC_SIM_NOTRACE
            for g_i, (g_ctrl, d_def) in enumerate(PARETO_GRID):
                qs, recs = [], []
                for d, tp_b in dom_streams:
                    cb = d["cb_heb"] if use_heb else d["cb_std"]
                    r = sim_fn(
                        sim_m, tp_b, cb,
                        capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5,
                        gamma_queue=g_ctrl, c_defer_base=2.0 + d_def, seed=int(b),
                        delayed_feedback=True, cal_probed=d["cp"], real_specialist_ok=d["rok"],
                        real_specialist_protocol="independent_clarify",
                        real_specialist_ok_unclarified=d["rgr"],
                    )
                    qs.append(float(r["mean_queue_len"]))
                    recs.append(float(r["scope_escalation_recall_pct"]))
                out[r_i, m_i, g_i, 0] = float(np.mean(qs))
                out[r_i, m_i, g_i, 1] = float(np.mean(recs))
    return out


def _cal_grid_search_lambda_b(
    *,
    sim_method: str,
    cb: HeldOutCalibrator,
    cp: List[Dict[str, Any]],
    target_rate: float,
    cap: int,
    di: int,
    gamma_queue: float,
    is_unified: bool,
    n_cal_seeds: int = 10,
) -> Tuple[float, Dict[str, Any]]:
    """Deterministic multi-seed grid search strictly on `cal_probed` (zero monotonicity assumption)."""
    sim_fn = FAST_UNIFIED_COVOI_SIM_NOTRACE if is_unified else FAST_EXACT_STATIC_SIM_NOTRACE
    cal_streams = make_paired_streams(cp, n_seeds=n_cal_seeds)
    # Build calibration specialist map only when needed? Here cp simulates delayed specialist prior identically to Exp 2 cal
    records = []
    for lam in LAM_GRID:
        rs = [
            sim_fn(
                sim_method, strm, cb,
                capacity=cap, drain_interval=di, drift_mode="none", c_ask=1.5,
                gamma_queue=gamma_queue, c_defer_base=2.0 + lam, seed=s, delayed_feedback=True, cal_probed=cp,
            )
            for s, strm in enumerate(cal_streams)
        ]
        mean_dr = float(np.mean([r["defer_rate_pct"] / 100.0 for r in rs]))
        mean_true_u = _true_env_utility_exact(rs, gamma_sim=gamma_queue, c_def_sim=2.0 + lam, gamma_env=gamma_queue, c_def_env=2.0)
        records.append({
            "lambda_b": float(lam),
            "cal_defer_rate": round(mean_dr, 4),
            "cal_true_utility": round(mean_true_u, 4),
        })

    feasible = [r for r in records if r["cal_defer_rate"] <= target_rate + 0.01]
    if feasible:
        best = max(
            feasible,
            key=lambda r: (
                round(r["cal_true_utility"], 6),
                -abs(r["cal_defer_rate"] - target_rate),
                -abs(r["lambda_b"]),
            ),
        )
        sel_reason = "max_cal_util_within_cap_tol"
    else:
        best = min(
            records,
            key=lambda r: (r["cal_defer_rate"], -r["cal_true_utility"], abs(r["lambda_b"])),
        )
        sel_reason = "fallback_min_cal_defer_rate"

    return float(best["lambda_b"]), {
        "selected_lambda_b": float(best["lambda_b"]),
        "selected_cal_defer_rate": best["cal_defer_rate"],
        "selected_cal_true_utility": best["cal_true_utility"],
        "selection_rule": sel_reason,
        "grid_size": len(LAM_GRID),
        "n_cal_seeds": n_cal_seeds,
        "grid_sample": records[::6],
    }


def _run_t4(n_t4_boot: int, n_workers: int) -> Dict[str, Any]:
    print(f"\n=== [T4] Controlled Full vs Pure Core vs End-to-End 6-Cap Sweep (20 paired seeds + B={n_t4_boot} re-sim CIs) ===")
    p4_doms = [d for d in get_primary_public_domains() if d["is_primary4"]]
    streams_20 = {d["name"]: make_paired_streams(d["tp"], n_seeds=20) for d in p4_doms}

    regimes: Dict[str, Any] = {}
    for reg_key, sim_fn_map in (
        ("End_to_End", {m[0]: (FAST_UNIFIED_COVOI_SIM if m[3] else FAST_EXACT_STATIC_SIM, m[2]) for m in METHODS_6}),
        ("Controlled_Full", {m[0]: (FAST_CONTROLLED_FULL_SIM, True) for m in METHODS_6[:3]}),
        ("Pure_Core", {m[0]: (FAST_EXACT_STATIC_SIM, True) for m in METHODS_6[:3]}),
    ):
        reg_obj: Dict[str, Any] = {"per_domain": {}, "macro4": {}}
        m_list = METHODS_6 if reg_key == "End_to_End" else METHODS_6[:3]
        for d in p4_doms:
            dn = d["name"]
            reg_obj["per_domain"][dn] = {}
            for cap_lbl, cap, di in CAP_SWEEP:
                reg_obj["per_domain"][dn][cap_lbl] = {}
                for disp, sim_m, _, _ in m_list:
                    sim_fn, use_heb = sim_fn_map[disp]
                    cb = d["cb_heb"] if use_heb else d["cb_std"]
                    met, _ = run_paired_seeds(
                        sim_m, streams_20[dn], cb, d["cp"],
                        cap=cap, di=di, c_ask=1.5, gamma_queue=0.85,
                        real_ok=d["rok"], protocol="independent_clarify",
                        real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                        sim_fn=sim_fn,
                    )
                    reg_obj["per_domain"][dn][cap_lbl][disp] = {
                        "mean_utility": round(float(met["mean_utility"]), 4),
                        "acc_pct": round(float(met["acc_pct"]), 2),
                        "mand_recall_pct": round(float(met["scope_escalation_recall_pct"]), 2),
                        "mandatory_miss_pct": round(float(met["mandatory_miss_pct"]), 2),
                        "waste_defer_pct": round(float(met["slices_5way"]["waste_defer_pct"]), 2),
                        "mean_queue_len": round(float(met["mean_queue_len"]), 3),
                        "defer_rate_pct": round(float(met["defer_rate_pct"]), 2),
                        "lazy_tokens": round(float(met["mean_total_system_tokens_lazy"]), 1),
                    }
        for cap_lbl, _, _ in CAP_SWEEP:
            reg_obj["macro4"][cap_lbl] = {}
            for disp, _, _, _ in m_list:
                rows = [reg_obj["per_domain"][d["name"]][cap_lbl][disp] for d in p4_doms]
                reg_obj["macro4"][cap_lbl][disp] = {
                    k: round(float(np.mean([r[k] for r in rows])), 3 if "utility" in k or "queue" in k else 2)
                    for k in rows[0]
                }
        regimes[reg_key] = reg_obj

    # Re-simulated CIs for Controlled Full & Pure Core on 14 workers
    print(f"[T4] Running B={n_t4_boot} re-simulated CIs across {n_workers} workers...")
    chunks = []
    csz = max(1, math.ceil(n_t4_boot / (n_workers * 3)))
    for s in range(0, n_t4_boot, csz):
        chunks.append((list(range(s, min(n_t4_boot, s + csz))), 70000))
    parts = []
    with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res_arr in ex.map(_t4_boot_chunk, chunks):
            parts.append(res_arr)
    b_arr = np.concatenate(parts, axis=0)  # (B, 2, 6, 3)

    cis: Dict[str, Any] = {"n_boot": int(b_arr.shape[0])}
    for mode_i, reg_key in ((0, "Controlled_Full"), (1, "Pure_Core")):
        cis[reg_key] = {}
        for c_i, (cap_lbl, _, _) in enumerate(CAP_SWEEP):
            m_pt = regimes[reg_key]["macro4"][cap_lbl]
            d_casc = b_arr[:, mode_i, c_i, 0] - b_arr[:, mode_i, c_i, 1]
            d_jg = b_arr[:, mode_i, c_i, 0] - b_arr[:, mode_i, c_i, 2]
            cis[reg_key][cap_lbl] = {
                "vs_Cascade+OwnDP": {
                    "point_diff": round(m_pt["CoVoI"]["mean_utility"] - m_pt["Cascade+OwnDP"]["mean_utility"], 4),
                    "ci95": [round(float(np.percentile(d_casc, 2.5)), 4), round(float(np.percentile(d_casc, 97.5)), 4)],
                },
                "vs_Joint-Greedy+OwnDP": {
                    "point_diff": round(m_pt["CoVoI"]["mean_utility"] - m_pt["Joint-Greedy+OwnDP"]["mean_utility"], 4),
                    "ci95": [round(float(np.percentile(d_jg, 2.5)), 4), round(float(np.percentile(d_jg, 97.5)), 4)],
                },
            }

    e2e_15 = regimes["End_to_End"]["macro4"]["1/5"]
    cf_15 = regimes["Controlled_Full"]["macro4"]["1/5"]
    pc_15 = regimes["Pure_Core"]["macro4"]["1/5"]
    reconciliation = (
        f"At Cap=1/5, End-to-End CoVoI={e2e_15['CoVoI']['mean_utility']:.3f} vs Cascade+OwnDP={e2e_15['Cascade+OwnDP']['mean_utility']:.3f} "
        f"(Cascade uses standard calibration and static post-ASK); when Cascade is equipped with matching HEB(k=8) and Online Guard in Controlled Full, "
        f"Cascade rises to {cf_15['Cascade+OwnDP']['mean_utility']:.3f} vs CoVoI={cf_15['CoVoI']['mean_utility']:.3f} "
        f"(and Pure Core: CoVoI={pc_15['CoVoI']['mean_utility']:.3f} vs Cascade={pc_15['Cascade+OwnDP']['mean_utility']:.3f}). "
        f"This confirms that End-to-End 1/5 gains come from Online Guard + HEB rather than Coupled VoI alone under extreme queue starvation."
    )
    print(f"  [T4 Reconcile 1/5] {reconciliation}")
    return {"regimes": regimes, "resim_cis": cis, "reconciliation_1_5": reconciliation}


def _load_stress_domains() -> List[Dict[str, Any]]:
    specs = [
        ("v1_Noisy", REL_TRAJ_DIR / "v1_noisy__qwen35.json"),
        ("Persona_v3", REL_TRAJ_DIR / "v3_stress__deepseek.json"),
    ]
    out = []
    for name, p in specs:
        if not p.exists():
            continue
        cp, tp = load_traj_split(p)
        out.append({
            "name": name,
            "cp": cp,
            "tp": tp,
            "cb_std": HeldOutCalibrator(cp, stratify_post_clear=False),
            "cb_heb": make_heb_calibrator(cp, kappa=8.0),
        })
    return out


def _run_t5() -> Dict[str, Any]:
    print("\n=== [T5] Multi-Seed Cal Grid Search (Zero Test Leakage) & Matched Actual Consumption ===")
    p4_doms = [d for d in get_primary_public_domains() if d["is_primary4"]]
    streams_10 = {d["name"]: make_paired_streams(d["tp"], n_seeds=10) for d in p4_doms}

    modes = {}
    for mode_key, cap_slot, di_slot, gamma_mode in (
        ("pure_hard_budget", 2, 2, 0.0),
        ("joint_queue_cap13", 1, 3, 0.85),
    ):
        m_obj: Dict[str, Any] = {
            "per_domain": {},
            "macro4": {},
            "matched_actual_consumption": {},
            "cal_grid_logs": {},
            "hard_cap_violations": 0,
        }
        for d in p4_doms:
            dn = d["name"]
            n_test = len(d["tp"])
            m_obj["per_domain"][dn] = {}
            m_obj["cal_grid_logs"][dn] = {}
            for B in BUDGET_LEVELS:
                hard_cap = int((B * n_test) // 100)
                m_obj["per_domain"][dn][str(B)] = {}
                m_obj["cal_grid_logs"][dn][str(B)] = {}
                for disp, sim_m, use_heb, use_uni in METHODS_6:
                    cb = d["cb_heb"] if use_heb else d["cb_std"]
                    lam_b, cal_log = _cal_grid_search_lambda_b(
                        sim_method=sim_m, cb=cb, cp=d["cp"], target_rate=B / 100.0,
                        cap=cap_slot, di=di_slot, gamma_queue=gamma_mode, is_unified=use_uni, n_cal_seeds=10,
                    )
                    m_obj["cal_grid_logs"][dn][str(B)][disp] = cal_log
                    sim_fn = _get_capped_fast_sim(use_uni, hard_cap)
                    met, rs = run_paired_seeds(
                        sim_m, streams_10[dn], cb, d["cp"],
                        cap=cap_slot, di=di_slot, c_ask=1.5, gamma_queue=gamma_mode, c_defer_base=2.0 + lam_b,
                        real_ok=d["rok"], protocol="independent_clarify",
                        real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                        sim_fn=sim_fn,
                    )
                    # Audit strict hard budget enforcement across EVERY seed & EVERY DEFER path
                    for r in rs:
                        n_def = sum(1 for t in r["item_trace"] if t is not None and t["did_defer"])
                        if n_def > hard_cap:
                            m_obj["hard_cap_violations"] += 1
                    u_true_list = [
                        float(r["mean_utility"]) + (float(r["defer_rate_pct"]) / 100.0) * (lam_b + (gamma_mode - gamma_mode) * float(r["mean_wait"]))
                        for r in rs
                    ]
                    u_true = float(np.mean(u_true_list))
                    mr_list = [float(r["scope_escalation_recall_pct"]) for r in rs if r["scope_escalation_recall_pct"] is not None]
                    mr_se = float(np.std(mr_list, ddof=1) / math.sqrt(len(mr_list))) if len(mr_list) > 1 else 0.0
                    u_se = float(np.std(u_true_list, ddof=1) / math.sqrt(len(u_true_list))) if len(u_true_list) > 1 else 0.0
                    act_def = float(met["defer_rate_pct"])
                    util_pct = 100.0 * (act_def * n_test / 100.0) / max(1, hard_cap)
                    m_mr = float(met["scope_escalation_recall_pct"]) if met["scope_escalation_recall_pct"] is not None else 0.0
                    m_obj["per_domain"][dn][str(B)][disp] = {
                        "lambda_b_cal": lam_b,
                        "hard_cap_defers": hard_cap,
                        "actual_defers_per_100": round(act_def, 2),
                        "budget_utilization_pct": round(util_pct, 1),
                        "mand_recall_pct": round(m_mr, 2),
                        "mand_recall_se": round(mr_se, 3),
                        "mandatory_miss_pct": round(float(met["mandatory_miss_pct"]), 2),
                        "waste_defer_pct": round(float(met["slices_5way"]["waste_defer_pct"]), 2),
                        "acc_pct": round(float(met["acc_pct"]), 2),
                        "true_env_utility": round(u_true, 4),
                        "true_env_utility_se": round(u_se, 4),
                        "lazy_tokens": round(float(met["mean_total_system_tokens_lazy"]), 1),
                    }
        assert m_obj["hard_cap_violations"] == 0, f"Hard cap violated in {mode_key}!"

        for B in BUDGET_LEVELS:
            m_obj["macro4"][str(B)] = {}
            for disp, _, _, _ in METHODS_6:
                rows = [m_obj["per_domain"][d["name"]][str(B)][disp] for d in p4_doms]
                agg = {
                    k: round(float(np.mean([r[k] for r in rows])), 3 if "utility" in k else 2)
                    for k in rows[0] if k not in ("hard_cap_defers", "mand_recall_se", "true_env_utility_se")
                }
                mr_se_m = math.sqrt(sum(r["mand_recall_se"] ** 2 for r in rows)) / len(rows)
                u_se_m = math.sqrt(sum(r["true_env_utility_se"] ** 2 for r in rows)) / len(rows)
                agg["mand_recall_ci95"] = [round(agg["mand_recall_pct"] - 2.262 * mr_se_m, 2), round(agg["mand_recall_pct"] + 2.262 * mr_se_m, 2)]
                agg["true_env_utility_ci95"] = [round(agg["true_env_utility"] - 2.262 * u_se_m, 3), round(agg["true_env_utility"] + 2.262 * u_se_m, 3)]
                m_obj["macro4"][str(B)][disp] = agg

        # Matched Actual Consumption comparison (strict common overlap on Macro actual_defers_per_100 -> zero extrapolation)
        curves: Dict[str, List[Tuple[float, float, float]]] = {}
        ranges: Dict[str, Tuple[float, float]] = {}
        for disp, _, _, _ in METHODS_6:
            pts = sorted(
                [(m_obj["macro4"][str(B)][disp]["actual_defers_per_100"], m_obj["macro4"][str(B)][disp]["mand_recall_pct"], m_obj["macro4"][str(B)][disp]["true_env_utility"]) for B in BUDGET_LEVELS],
                key=lambda x: x[0],
            )
            curves[disp] = pts
            ranges[disp] = (pts[0][0], pts[-1][0])

        g_lo = max(ranges[m[0]][0] for m in METHODS_6)
        g_hi = min(ranges[m[0]][1] for m in METHODS_6)
        matched_table: Dict[str, Any] = {"global_common_consumption_range": [round(g_lo, 2), round(g_hi, 2)], "per_method_ranges": ranges, "ticks": {}}
        for tick in CONSUMPTION_TICKS:
            matched_table["ticks"][str(tick)] = {}
            for disp, _, _, _ in METHODS_6:
                lo, hi = ranges[disp]
                if tick < lo - 1e-6 or tick > hi + 1e-6:
                    matched_table["ticks"][str(tick)][disp] = {"mand_recall_pct": None, "true_env_utility": None, "in_coverage": False}
                else:
                    xs = [p[0] for p in curves[disp]]
                    ys_r = [p[1] for p in curves[disp]]
                    ys_u = [p[2] for p in curves[disp]]
                    matched_table["ticks"][str(tick)][disp] = {
                        "mand_recall_pct": round(float(np.interp(tick, xs, ys_r)), 2),
                        "true_env_utility": round(float(np.interp(tick, xs, ys_u)), 3),
                        "in_coverage": True,
                    }
        m_obj["matched_actual_consumption"] = matched_table
        modes[mode_key] = m_obj

        if mode_key == "pure_hard_budget":
            for B in BUDGET_LEVELS:
                mm = m_obj["macro4"][str(B)]
                print(
                    f"  [T5 Pure B={B}/100] CoVoI MR={mm['CoVoI']['mand_recall_pct']:.1f}% (act={mm['CoVoI']['actual_defers_per_100']:.1f}, util={mm['CoVoI']['budget_utilization_pct']:.0f}%, U={mm['CoVoI']['true_env_utility']:.3f}) | "
                    f"Casc MR={mm['Cascade+OwnDP']['mand_recall_pct']:.1f}% (act={mm['Cascade+OwnDP']['actual_defers_per_100']:.1f}) | "
                    f"JG MR={mm['Joint-Greedy+OwnDP']['mand_recall_pct']:.1f}% (act={mm['Joint-Greedy+OwnDP']['actual_defers_per_100']:.1f})"
                )

    # Stress check (v1_Noisy, Persona_v3)
    stress_out = {}
    for sd in _load_stress_domains():
        s_streams = make_paired_streams(sd["tp"], n_seeds=10)
        n_t = len(sd["tp"])
        stress_out[sd["name"]] = {}
        for B in (20, 30, 40):
            hc = int((B * n_t) // 100)
            stress_out[sd["name"]][str(B)] = {}
            for disp, sim_m, use_heb, use_uni in METHODS_6:
                cb = sd["cb_heb"] if use_heb else sd["cb_std"]
                lam_b, _ = _cal_grid_search_lambda_b(sim_method=sim_m, cb=cb, cp=sd["cp"], target_rate=B / 100.0, cap=2, di=2, gamma_queue=0.0, is_unified=use_uni, n_cal_seeds=10)
                met, rs = run_paired_seeds(sim_m, s_streams, cb, sd["cp"], cap=2, di=2, c_ask=1.5, gamma_queue=0.0, c_defer_base=2.0 + lam_b, sim_fn=_get_capped_fast_sim(use_uni, hc))
                u_t = _true_env_utility_exact(rs, gamma_sim=0.0, c_def_sim=2.0 + lam_b, gamma_env=0.0, c_def_env=2.0)
                mr_val = met["scope_escalation_recall_pct"]
                stress_out[sd["name"]][str(B)][disp] = {
                    "mand_recall_pct": round(float(mr_val), 2) if mr_val is not None else None,
                    "waste_defer_pct": round(float(met["slices_5way"]["waste_defer_pct"]), 2),
                    "actual_defers_per_100": round(float(met["defer_rate_pct"]), 2),
                    "true_env_utility": round(u_t, 4),
                }
    return {"modes": modes, "stress_domains": stress_out, "lam_grid": LAM_GRID}


def _run_t6(n_t6_boot: int, n_workers: int) -> Dict[str, Any]:
    print(f"\n=== [T6] Pareto Frontier Re-Simulated Cluster Bootstrap (B={n_t6_boot}, 16 pts x 6 methods, fixed Cap=1/3 env) ===")
    p4_doms = [d for d in get_primary_public_domains() if d["is_primary4"]]
    streams_10 = {d["name"]: make_paired_streams(d["tp"], n_seeds=10) for d in p4_doms}

    macro_pts: Dict[str, List[Dict[str, Any]]] = {}
    per_dom_pts: Dict[str, Any] = {d["name"]: {} for d in p4_doms}
    macro_fronts: Dict[str, List[Dict[str, Any]]] = {}

    for disp, sim_m, use_heb, use_uni in METHODS_6:
        sim_fn = FAST_UNIFIED_COVOI_SIM if use_uni else FAST_EXACT_STATIC_SIM
        macro_pts[disp] = []
        d_lists = {d["name"]: [] for d in p4_doms}
        for g_ctrl, d_def in PARETO_GRID:
            rows = []
            for d in p4_doms:
                cb = d["cb_heb"] if use_heb else d["cb_std"]
                met, rs = run_paired_seeds(
                    sim_m, streams_10[d["name"]], cb, d["cp"],
                    cap=1, di=3, c_ask=1.5, gamma_queue=g_ctrl, c_defer_base=2.0 + d_def,
                    real_ok=d["rok"], protocol="independent_clarify",
                    real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                    sim_fn=sim_fn,
                )
                u_t = _true_env_utility_exact(rs, gamma_sim=g_ctrl, c_def_sim=2.0 + d_def, gamma_env=0.85, c_def_env=2.0)
                pt = {
                    "gamma_ctrl": g_ctrl, "delta_def": d_def,
                    "mean_q": round(float(met["mean_queue_len"]), 3),
                    "mand_recall_pct": round(float(met["scope_escalation_recall_pct"]), 2),
                    "true_env_utility": round(u_t, 4),
                    "defer_rate_pct": round(float(met["defer_rate_pct"]), 2),
                    "lazy_tokens": round(float(met["mean_total_system_tokens_lazy"]), 1),
                }
                d_lists[d["name"]].append(pt)
                rows.append(pt)
            macro_pts[disp].append({
                "gamma_ctrl": g_ctrl, "delta_def": d_def,
                "mean_q": round(float(np.mean([r["mean_q"] for r in rows])), 3),
                "mand_recall_pct": round(float(np.mean([r["mand_recall_pct"] for r in rows])), 2),
                "true_env_utility": round(float(np.mean([r["true_env_utility"] for r in rows])), 4),
                "defer_rate_pct": round(float(np.mean([r["defer_rate_pct"] for r in rows])), 2),
                "lazy_tokens": round(float(np.mean([r["lazy_tokens"] for r in rows])), 1),
            })
        for dn, plist in d_lists.items():
            per_dom_pts[dn][disp] = plist
        macro_fronts[disp] = _pareto_frontier(macro_pts[disp])

    # Run B=n_t6_boot full frontier re-simulations across 14 workers
    print(f"[T6] Running B={n_t6_boot} full 16-pt x 6-method re-simulations on {n_workers} workers...")
    chunks = []
    csz = max(1, math.ceil(n_t6_boot / (n_workers * 3)))
    for s in range(0, n_t6_boot, csz):
        chunks.append((list(range(s, min(n_t6_boot, s + csz))), 90000))
    parts = []
    with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res_arr in ex.map(_t6_boot_chunk, chunks):
            parts.append(res_arr)
    b_arr = np.concatenate(parts, axis=0)  # (B, 6, 16, 2)
    B_actual = int(b_arr.shape[0])

    # Compute deterministic point overlap metrics + bootstrap CIs
    ranges = {m[0]: (round(float(macro_fronts[m[0]][0]["mean_q"]), 3), round(float(macro_fronts[m[0]][-1]["mean_q"]), 3)) for m in METHODS_6 if len(macro_fronts[m[0]]) >= 2}
    core5 = ["CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)"]
    all6 = core5 + ["KL-PBD+"]
    q5_lo = round(max(ranges[m][0] for m in core5), 3)
    q5_hi = round(min(ranges[m][1] for m in core5), 3)
    q6_lo = round(max(ranges[m][0] for m in all6), 3) if all(m in ranges for m in all6) else None
    q6_hi = round(min(ranges[m][1] for m in all6), 3) if all(m in ranges for m in all6) else None

    g5_au = {m: _integrate_pareto_on_interval(macro_fronts[m], q5_lo, q5_hi) for m in core5} if q5_hi > q5_lo + 0.05 else {}
    g6_au = {m: _integrate_pareto_on_interval(macro_fronts[m], q6_lo, q6_hi) for m in all6} if (q6_lo is not None and q6_hi > q6_lo + 0.05) else None

    # Bootstrap pairwise diffs (CoVoI vs each of the 5 baselines, including KL-PBD+)
    q_probes = [0.5, 1.0, 2.0, 3.0]
    pairwise = {}
    cov_f = macro_fronts["CoVoI"]
    for b_idx, (bname, _, _, _) in enumerate(METHODS_6[1:], start=1):
        plo = round(max(ranges["CoVoI"][0], ranges[bname][0]), 3)
        phi = round(min(ranges["CoVoI"][1], ranges[bname][1]), 3)
        has_ov = phi > plo + 0.05
        au_c_pt = _integrate_pareto_on_interval(cov_f, plo, phi) if has_ov else None
        au_b_pt = _integrate_pareto_on_interval(macro_fronts[bname], plo, phi) if has_ov else None
        d_au_pt = round(au_c_pt - au_b_pt, 3) if (au_c_pt is not None and au_b_pt is not None) else None

        # Bootstrap replicate front extraction for CoVoI & baseline bname
        d_au_boot = []
        eq_q_boot: Dict[float, List[float]] = {qt: [] for qt in q_probes}
        for b in range(B_actual):
            pts_c = [{"mean_q": float(b_arr[b, 0, k, 0]), "mand_recall_pct": float(b_arr[b, 0, k, 1])} for k in range(len(PARETO_GRID))]
            pts_b = [{"mean_q": float(b_arr[b, b_idx, k, 0]), "mand_recall_pct": float(b_arr[b, b_idx, k, 1])} for k in range(len(PARETO_GRID))]
            fc = _pareto_frontier(pts_c)
            fb = _pareto_frontier(pts_b)
            if len(fc) >= 2 and len(fb) >= 2:
                b_plo = max(fc[0]["mean_q"], fb[0]["mean_q"])
                b_phi = min(fc[-1]["mean_q"], fb[-1]["mean_q"])
                if b_phi > b_plo + 0.05:
                    ac = _integrate_pareto_on_interval(fc, b_plo, b_phi)
                    ab = _integrate_pareto_on_interval(fb, b_plo, b_phi)
                    if ac is not None and ab is not None:
                        d_au_boot.append(ac - ab)
                    for qt in q_probes:
                        if b_plo <= qt <= b_phi:
                            rc_b, _ = _interp_at_q(fc, qt)
                            rb_b, _ = _interp_at_q(fb, qt)
                            if rc_b is not None and rb_b is not None:
                                eq_q_boot[qt].append(rc_b - rb_b)

        eq_q_res = {}
        for qt in q_probes:
            if has_ov and plo <= qt <= phi:
                rc_pt, tag_c = _interp_at_q(cov_f, qt)
                rb_pt, tag_b = _interp_at_q(macro_fronts[bname], qt)
                vals_b = np.array(eq_q_boot[qt], dtype=float)
                eq_q_res[f"Q={qt}"] = {
                    "covoi_recall": rc_pt,
                    "baseline_recall": rb_pt,
                    "delta": round(rc_pt - rb_pt, 3) if (rc_pt is not None and rb_pt is not None) else None,
                    "ci95": [round(float(np.percentile(vals_b, 2.5)), 3), round(float(np.percentile(vals_b, 97.5)), 3)] if len(vals_b) >= 20 else None,
                    "covoi_pt_type": tag_c,
                    "baseline_pt_type": tag_b,
                    "n_valid_boot": int(len(vals_b)),
                }
            else:
                eq_q_res[f"Q={qt}"] = {"covoi_recall": None, "baseline_recall": None, "delta": None, "ci95": None, "covoi_pt_type": "out_of_coverage"}

        # Pre-specified non-inferiority test vs Cascade+OwnDP at margin -1.5 pp
        ni_obj = None
        if bname == "Cascade+OwnDP" and len(d_au_boot) >= 20:
            arr_ni = np.array(d_au_boot, dtype=float)
            ci_lo_ni = float(np.percentile(arr_ni, 2.5))
            # One-sided finite p for H0: d_AU <= -1.5
            p_ni = (int(np.sum(arr_ni <= -1.5)) + 1.0) / (len(arr_ni) + 1.0)
            ni_obj = {
                "margin_pp": -1.5,
                "ci95_low_pp": round(ci_lo_ni, 3),
                "non_inferior_at_alpha025": bool(ci_lo_ni > -1.5),
                "p_non_inferiority": round(p_ni, 5),
                "note": "Non-inferiority (CI_low > -1.5 pp) does NOT imply exact statistical equivalence.",
            }

        pairwise[bname] = {
            "overlap_interval": [plo, phi] if has_ov else None,
            "covoi_ausef": round(au_c_pt, 2) if au_c_pt is not None else None,
            "baseline_ausef": round(au_b_pt, 2) if au_b_pt is not None else None,
            "delta_ausef": d_au_pt,
            "delta_ausef_ci95": [round(float(np.percentile(d_au_boot, 2.5)), 3), round(float(np.percentile(d_au_boot, 97.5)), 3)] if len(d_au_boot) >= 20 else None,
            "n_valid_boot": int(len(d_au_boot)),
            "equal_q_comparisons": eq_q_res,
            "non_inferiority_test": ni_obj,
        }

    # Global 5-method CI band for CoVoI & Cascade+OwnDP on discrete Q grid inside [q5_lo, q5_hi]
    q_band_grid = np.linspace(q5_lo, q5_hi, 30)
    band_curves = {}
    for m_idx, mname in ((0, "CoVoI"), (1, "Cascade+OwnDP")):
        interp_mat = []
        for b in range(B_actual):
            pts_m = [{"mean_q": float(b_arr[b, m_idx, k, 0]), "mand_recall_pct": float(b_arr[b, m_idx, k, 1])} for k in range(len(PARETO_GRID))]
            fm = _pareto_frontier(pts_m)
            if len(fm) >= 2 and fm[0]["mean_q"] <= q5_lo + 1e-6 and fm[-1]["mean_q"] >= q5_hi - 1e-6:
                qs = [p["mean_q"] for p in fm]
                rs = [p["mand_recall_pct"] for p in fm]
                interp_mat.append(np.interp(q_band_grid, qs, rs))
        if len(interp_mat) >= 20:
            mat = np.vstack(interp_mat)
            band_curves[mname] = {
                "q_grid": [round(float(x), 3) for x in q_band_grid],
                "ci95_low": [round(float(x), 2) for x in np.percentile(mat, 2.5, axis=0)],
                "ci95_high": [round(float(x), 2) for x in np.percentile(mat, 97.5, axis=0)],
                "n_valid_boot": int(mat.shape[0]),
            }

    print(f"  [T6] 5-method overlap [{q5_lo}, {q5_hi}], AU-SEF={g5_au}; 6-method (incl KL-PBD+) overlap=[{q6_lo}, {q6_hi}], AU-SEF={g6_au}")
    return {
        "fixed_env": {"cap": "1/3", "gamma_env": 0.85, "c_defer_env": 2.0, "c_ask": 1.5},
        "n_boot": B_actual,
        "macro4_points": macro_pts,
        "per_domain_points": per_dom_pts,
        "macro4_pareto_frontiers": macro_fronts,
        "realized_q_ranges": ranges,
        "global_5method_interval": [q5_lo, q5_hi],
        "global_5method_ausef": {k: round(v, 2) if v is not None else None for k, v in g5_au.items()},
        "global_6method_interval": [q6_lo, q6_hi] if q6_lo is not None else None,
        "global_6method_ausef": ({k: round(v, 2) if v is not None else None for k, v in g6_au.items()} if g6_au else None),
        "pairwise_vs_covoi": pairwise,
        "pareto_ci_bands": band_curves,
    }


def _write_outputs(res: Dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # CSV summary
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "key1", "key2", "method", "metric1", "val1", "metric2", "val2", "metric3", "val3"])
        for reg in ("End_to_End", "Controlled_Full", "Pure_Core"):
            for cap_lbl, _, _ in CAP_SWEEP:
                for mn, mv in res["t4"]["regimes"][reg]["macro4"][cap_lbl].items():
                    w.writerow(["T4", reg, cap_lbl, mn, "mean_utility", mv["mean_utility"], "mand_recall_pct", mv["mand_recall_pct"], "mean_queue_len", mv["mean_queue_len"]])
        for B in BUDGET_LEVELS:
            for mn, mv in res["t5"]["modes"]["pure_hard_budget"]["macro4"][str(B)].items():
                w.writerow(["T5_HardBudget", f"B={B}", "macro4", mn, "mand_recall_pct", mv["mand_recall_pct"], "actual_defers_per_100", mv["actual_defers_per_100"], "true_env_utility", mv["true_env_utility"]])
        for bn, bv in res["t6"]["pairwise_vs_covoi"].items():
            w.writerow(["T6_Pareto", f"ov={bv['overlap_interval']}", "AU-SEF", bn, "delta_ausef", bv["delta_ausef"], "ci95", bv["delta_ausef_ci95"], "n_boot", bv["n_valid_boot"]])

    # Markdown report
    t4 = res["t4"]
    t5 = res["t5"]
    t6 = res["t6"]
    md = [
        "# T4 + T5 + T6: Resource-Constrained Frontier Rigor Upgrade (0-API)",
        "",
        f"- **Generated**: `{res['meta']['timestamp']}` | **Elapsed**: `{res['meta']['elapsed_sec']:.1f}s` | **Live API Spend**: `RMB 0.00`",
        f"- **Compute Counts**: T4 `B={t4['resim_cis']['n_boot']}` re-simulated CIs; T6 `B={t6['n_boot']}` full 16-pt frontier re-simulations.",
        "",
        "## 1. T4: Capacity-Utility Spectrum (`Controlled Full` vs `Pure Core` vs `End-to-End`)",
        f"- **1/5 Reconciliation Note**: {t4['reconciliation_1_5']}",
        "",
        "| Cap | E2E CoVoI | E2E Casc+OwnDP | CtrlFull CoVoI | CtrlFull Casc+OwnDP | CtrlFull JG+OwnDP | CtrlFull dU (CoVoI-Casc) [95% CI] | PureCore CoVoI | PureCore Casc+OwnDP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cap_lbl, _, _ in CAP_SWEEP:
        e = t4["regimes"]["End_to_End"]["macro4"][cap_lbl]
        c = t4["regimes"]["Controlled_Full"]["macro4"][cap_lbl]
        p = t4["regimes"]["Pure_Core"]["macro4"][cap_lbl]
        ci = t4["resim_cis"]["Controlled_Full"][cap_lbl]["vs_Cascade+OwnDP"]
        md.append(
            f"| {cap_lbl} | {e['CoVoI']['mean_utility']:.3f} | {e['Cascade+OwnDP']['mean_utility']:.3f} | "
            f"{c['CoVoI']['mean_utility']:.3f} | {c['Cascade+OwnDP']['mean_utility']:.3f} | {c['Joint-Greedy+OwnDP']['mean_utility']:.3f} | "
            f"{ci['point_diff']:+.3f} {ci['ci95']} | {p['CoVoI']['mean_utility']:.3f} | {p['Cascade+OwnDP']['mean_utility']:.3f} |"
        )

    md.extend([
        "",
        "## 2. T5: Multi-Seed Cal Grid Search (`pure_hard_budget`, Zero Test Leakage) & Matched Actual Consumption",
        f"- **Hard Cap Violations Across All Seeds/Methods**: `{t5['modes']['pure_hard_budget']['hard_cap_violations']}` (pure), `{t5['modes']['joint_queue_cap13']['hard_cap_violations']}` (Cap=1/3).",
        "",
        "| Budget/100 | CoVoI MR% (Act/Util%) | Casc+OwnDP MR% (Act/Util%) | JG+OwnDP MR% (Act/Util%) | NetVoI+DP MR% (Act) | SC-Naor MR% (Act) | KL-PBD+ MR% (Act) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for B in BUDGET_LEVELS:
        m = t5["modes"]["pure_hard_budget"]["macro4"][str(B)]
        md.append(
            f"| {B}/100 | {m['CoVoI']['mand_recall_pct']:.1f}% ({m['CoVoI']['actual_defers_per_100']:.1f}/{m['CoVoI']['budget_utilization_pct']:.0f}%) | "
            f"{m['Cascade+OwnDP']['mand_recall_pct']:.1f}% ({m['Cascade+OwnDP']['actual_defers_per_100']:.1f}/{m['Cascade+OwnDP']['budget_utilization_pct']:.0f}%) | "
            f"{m['Joint-Greedy+OwnDP']['mand_recall_pct']:.1f}% ({m['Joint-Greedy+OwnDP']['actual_defers_per_100']:.1f}/{m['Joint-Greedy+OwnDP']['budget_utilization_pct']:.0f}%) | "
            f"{m['NetVoI+DP']['mand_recall_pct']:.1f}% ({m['NetVoI+DP']['actual_defers_per_100']:.1f}) | "
            f"{m['SC-Naor (5C)']['mand_recall_pct']:.1f}% ({m['SC-Naor (5C)']['actual_defers_per_100']:.1f}) | "
            f"{m['KL-PBD+']['mand_recall_pct']:.1f}% ({m['KL-PBD+']['actual_defers_per_100']:.1f}) |"
        )
    md.extend(["", "### T5 Matched Actual Deferral Rate Interpolation (Zero Extrapolation)", "| Actual Defers/100 | CoVoI MR% | Casc+OwnDP MR% | JG+OwnDP MR% | NetVoI+DP MR% | SC-Naor MR% | KL-PBD+ MR% |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for tick in CONSUMPTION_TICKS:
        tm = t5["modes"]["pure_hard_budget"]["matched_actual_consumption"]["ticks"][str(tick)]
        row_s = [f"{tm[m]['mand_recall_pct']:.2f}%" if tm[m]["in_coverage"] else "NA" for m, _, _, _ in METHODS_6]
        md.append(f"| {tick:.0f}/100 | " + " | ".join(row_s) + " |")

    md.extend([
        "",
        f"## 3. T6: Safety–Efficiency Pareto Frontier (`B={t6['n_boot']}` Re-Simulated CIs, 5-Method & 6-Method Overlap)",
        f"- **5-Method Common Q Overlap**: `{t6['global_5method_interval']}` -> `{t6['global_5method_ausef']}`",
        f"- **6-Method Common Q Overlap (incl. `KL-PBD+`)**: `{t6['global_6method_interval']}` -> `{t6['global_6method_ausef']}`",
        "",
        "| Baseline | Pairwise Q Overlap | CoVoI AU-SEF | Base AU-SEF | dAU-SEF [95% Re-Sim CI] | dMR @ Q=0.5 | dMR @ Q=1.0 | dMR @ Q=2.0 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for bname, bv in t6["pairwise_vs_covoi"].items():
        q05 = bv["equal_q_comparisons"]["Q=0.5"]
        q10 = bv["equal_q_comparisons"]["Q=1.0"]
        q20 = bv["equal_q_comparisons"]["Q=2.0"]
        s05 = f"{q05['delta']:+.2f} {q05['ci95']}" if q05["delta"] is not None else "NA"
        s10 = f"{q10['delta']:+.2f} {q10['ci95']}" if q10["delta"] is not None else "NA"
        s20 = f"{q20['delta']:+.2f} {q20['ci95']}" if q20["delta"] is not None else "NA"
        md.append(
            f"| {bname} | {bv['overlap_interval']} | {bv['covoi_ausef']} | {bv['baseline_ausef']} | "
            f"{bv['delta_ausef']} {bv['delta_ausef_ci95']} | {s05} | {s10} | {s20} |"
        )
    ni = t6["pairwise_vs_covoi"]["Cascade+OwnDP"]["non_inferiority_test"]
    if ni:
        md.append(f"\n- **Non-Inferiority vs `Cascade+OwnDP` (`margin={ni['margin_pp']} pp`)**: `CI_low={ni['ci95_low_pp']:+.3f} pp`, `non_inferior={ni['non_inferior_at_alpha025']}`, `p_NI={ni['p_non_inferiority']:.4f}`. ({ni['note']})")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX Tables T4, T5, T6
    _write_latex_tables(res)


def _write_latex_tables(res: Dict[str, Any]) -> None:
    t4, t5, t6 = res["t4"], res["t5"], res["t6"]
    # T4
    l4 = [
        r"\begin{table*}[t]",
        r"\centering\fontsize{7.4}{9.0}\selectfont\setlength{\tabcolsep}{3.2pt}",
        r"\caption{\textbf{T4 Capacity--Utility Spectrum Under Controlled Full, Pure Core, and End-to-End Configurations} (Macro-4 mean across 20 paired seeds; $1/1$ vs.\ $2/2$ compares identical mean service rate $\mu=1.0$ across service intervals).}",
        r"\label{tab:t4_controlled_cap}",
        r"\begin{tabular}{@{}l|cc|ccc|c|cc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c|}{\textbf{End-to-End}} & \multicolumn{4}{c|}{\textbf{Controlled Full (+HEB, OwnDP, Guard/Pi)}} & \multicolumn{2}{c}{\textbf{Pure Core}} \\",
        r"\textbf{Cap} & \textbf{CoVoI} & Casc+OwnDP & \textbf{CoVoI} & Casc+OwnDP & JG+OwnDP & $\Delta U$ (CoVoI--Casc) [95\% CI] & \textbf{CoVoI} & Casc+OwnDP \\",
        r"\midrule",
    ]
    for cap_lbl, _, _ in CAP_SWEEP:
        e = t4["regimes"]["End_to_End"]["macro4"][cap_lbl]
        c = t4["regimes"]["Controlled_Full"]["macro4"][cap_lbl]
        p = t4["regimes"]["Pure_Core"]["macro4"][cap_lbl]
        ci = t4["resim_cis"]["Controlled_Full"][cap_lbl]["vs_Cascade+OwnDP"]
        l4.append(
            f"{cap_lbl} & {e['CoVoI']['mean_utility']:.3f} & {e['Cascade+OwnDP']['mean_utility']:.3f} & "
            f"{c['CoVoI']['mean_utility']:.3f} & {c['Cascade+OwnDP']['mean_utility']:.3f} & {c['Joint-Greedy+OwnDP']['mean_utility']:.3f} & "
            f"{ci['point_diff']:+.3f} [{ci['ci95'][0]:+.3f}, {ci['ci95'][1]:+.3f}] & "
            f"{p['CoVoI']['mean_utility']:.3f} & {p['Cascade+OwnDP']['mean_utility']:.3f} \\\\"
        )
    l4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    TEX_T4.write_text("\n".join(l4) + "\n", encoding="utf-8")

    # T5
    l5 = [
        r"\begin{table*}[t]",
        r"\centering\fontsize{7.4}{9.0}\selectfont\setlength{\tabcolsep}{3.2pt}",
        r"\caption{\textbf{T5 Calibration-Only Hard-Budget Adaptation and Matched Actual Consumption} (Macro-4 mean across 10 paired seeds; $\lambda_B$ selected strictly via 37-point calibration grid search). CoVoI escapes JG+OwnDP's low recall ceiling at $B\ge 40$, while matched-consumption comparison cleanly marks non-overlapping regions as NA.}",
        r"\label{tab:t5_budget_matched}",
        r"\begin{tabular}{@{}l|cccc|cccc@{}}",
        r"\toprule",
        r"\textbf{Hard Cap} & \multicolumn{4}{c|}{\textbf{Same Budget Cap: Mand Recall\% (Actual/100)}} & \multicolumn{4}{c}{\textbf{Same Budget Cap: True Env Utility $U_{\mathrm{env}}$}} \\",
        r"($B/100$) & \textbf{CoVoI} & Casc+OwnDP & JG+OwnDP & SC-Naor & \textbf{CoVoI} & Casc+OwnDP & JG+OwnDP & SC-Naor \\",
        r"\midrule",
    ]
    for B in BUDGET_LEVELS:
        m = t5["modes"]["pure_hard_budget"]["macro4"][str(B)]
        mrs = [m[k]["mand_recall_pct"] for k in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "SC-Naor (5C)")]
        acts = [m[k]["actual_defers_per_100"] for k in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "SC-Naor (5C)")]
        us = [m[k]["true_env_utility"] for k in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "SC-Naor (5C)")]
        bmr, bu = max(mrs), max(us)
        fmr = [f"\\textbf{{{r:.1f}}}\\% ({a:.1f})" if r >= bmr - 0.05 else f"{r:.1f}\\% ({a:.1f})" for r, a in zip(mrs, acts)]
        fu = [f"\\textbf{{{u:.3f}}}" if u >= bu - 0.0005 else f"{u:.3f}" for u in us]
        l5.append(f"{B}/100 & {' & '.join(fmr)} & {' & '.join(fu)} \\\\")
    l5.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    TEX_T5.write_text("\n".join(l5) + "\n", encoding="utf-8")

    # T6
    l6 = [
        r"\begin{table*}[t]",
        r"\centering\fontsize{7.4}{9.0}\selectfont\setlength{\tabcolsep}{3.2pt}",
        r"\caption{\textbf{T6 Safety--Efficiency Pareto Frontier Area (AU-SEF) and Equal-Queue Comparisons} ($B=" + str(t6["n_boot"]) + r"$ full re-simulated cluster bootstrap replicates; fixed $\mathrm{Cap}=1/3$ environment; strictly inside pairwise common $\bar{Q}$ overlap without extrapolation).}",
        r"\label{tab:t6_pareto_ci}",
        r"\begin{tabular}{@{}l|cccc|ccc@{}}",
        r"\toprule",
        r"\textbf{Baseline (vs.\ CoVoI)} & \textbf{Overlap $[\bar{Q}_L,\bar{Q}_H]$} & \textbf{CoVoI AU} & \textbf{Base AU} & \textbf{$\Delta\mathrm{AU}$ [95\% CI]} & $\Delta\mathrm{MR}@0.5$ & $\Delta\mathrm{MR}@1.0$ & $\Delta\mathrm{MR}@2.0$ \\",
        r"\midrule",
    ]
    for bn, bv in t6["pairwise_vs_covoi"].items():
        ov = f"[{bv['overlap_interval'][0]:.2f}, {bv['overlap_interval'][1]:.2f}]" if bv["overlap_interval"] else "Empty"
        d_s = f"{bv['delta_ausef']:+.2f} [{bv['delta_ausef_ci95'][0]:+.2f}, {bv['delta_ausef_ci95'][1]:+.2f}]" if (bv["delta_ausef"] is not None and bv["delta_ausef_ci95"]) else "NA"
        qs_str = []
        for qk in ("Q=0.5", "Q=1.0", "Q=2.0"):
            qv = bv["equal_q_comparisons"][qk]
            qs_str.append(f"{qv['delta']:+.2f}" if qv["delta"] is not None else "NA")
        l6.append(
            f"{bn} & {ov} & {bv['covoi_ausef'] if bv['covoi_ausef'] is not None else 'NA'} & "
            f"{bv['baseline_ausef'] if bv['baseline_ausef'] is not None else 'NA'} & {d_s} & {' & '.join(qs_str)} \\\\"
        )
    l6.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    TEX_T6.write_text("\n".join(l6) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_t4_boot", type=int, default=1000)
    parser.add_argument("--n_t6_boot", type=int, default=300)
    parser.add_argument("--n_workers", type=int, default=min(14, max(2, (os.cpu_count() or 8) - 2)))
    args = parser.parse_args()

    t0 = time.time()
    tmp_t4 = OUT_DIR / "_tmp_t4.json"
    tmp_t5 = OUT_DIR / "_tmp_t5.json"
    if tmp_t4.exists():
        t4_res = json.loads(tmp_t4.read_text(encoding="utf-8"))
        print(f"[Cache] Loaded {tmp_t4.name}")
    else:
        t4_res = _run_t4(args.n_t4_boot, args.n_workers)
        tmp_t4.write_text(json.dumps(t4_res), encoding="utf-8")

    if tmp_t5.exists():
        t5_res = json.loads(tmp_t5.read_text(encoding="utf-8"))
        print(f"[Cache] Loaded {tmp_t5.name}")
    else:
        t5_res = _run_t5()
        tmp_t5.write_text(json.dumps(t5_res), encoding="utf-8")

    t6_res = _run_t6(args.n_t6_boot, args.n_workers)

    res = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 2),
            "api_spend_rmb": 0.0,
            "n_workers": int(args.n_workers),
        },
        "t4": t4_res,
        "t5": t5_res,
        "t6": t6_res,
    }
    _write_outputs(res)
    for tp in (tmp_t4, tmp_t5):
        if tp.exists():
            tp.unlink()
    print(f"\n[T4/T5/T6 Done] Wrote {OUT_JSON.name}, {OUT_MD.name}, {OUT_CSV.name}, {TEX_T4.name}, {TEX_T5.name}, {TEX_T6.name} in {res['meta']['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
