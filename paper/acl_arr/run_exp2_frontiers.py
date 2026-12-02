# -*- coding: utf-8 -*-
"""Exp 2 (0-API): Resource-Constrained Decision Performance Frontiers (Upgrading Figure 3).

Covers:
  - E2-A (Figure 3a Capacity-Utility): Cap in {1/1, 2/2, 1/2, 1/3, 1/4, 1/5}, 20 paired seeds.
  - E2-B (Figure 3b Budget-Quality): Hard budget B in {10, 20, 30, 40, 50} / 100 tasks,
        zero-leakage calibration-only bisection for lambda_B, unified actual budget utilization,
        pure hard-budget (gamma=0) + Cap=1/3 joint + noisy/persona checks, 10 paired seeds.
  - E2-C (Figure 3c Safety-Efficiency Frontier): Fixed Cap=1/3 env (gamma_env=0.85, c_defer_env=2.0),
        16-point controller-only sweep (gamma_ctrl, delta_def), non-dominated Pareto frontiers,
        strict common-overlap AU-SEF (no extrapolation), 10 paired seeds.

Outputs strictly to `paper/acl_arr/all_experiments/07_acl_reinforcement/exp2_frontiers.{json,md}`.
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
    get_primary_public_domains,
    load_traj_split,
    make_paired_streams,
    run_paired_seeds,
)
from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import EXACT_STATIC_SIM, UNIFIED_COVOI_SIM, make_heb_calibrator, make_unified_covoi_sim  # noqa: E402
from run_acl_0api_suite import _real_spec_maps  # noqa: E402

OUT_JSON = REINF_OUT_DIR / "exp2_frontiers.json"
OUT_MD = REINF_OUT_DIR / "exp2_frontiers.md"

METHODS_6: List[Tuple[str, str, bool, bool]] = [
    # (display_name, sim_method_name, use_heb, use_unified_online)
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", True, True),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", False, False),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)", False, False),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", False, False),
    ("SC-Naor (5C)", "Tri-VoI-L2D", False, False),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)", False, False),
]

APPENDIX_METHODS: List[Tuple[str, str, bool, bool]] = [
    ("Cascade+SharedDP", "Calibrated-Cascade+MDP (2C-Self)", False, False),
]

CAP_SWEEP = [
    ("1/1", 1, 1),
    ("2/2", 2, 2),
    ("1/2", 1, 2),
    ("1/3", 1, 3),
    ("1/4", 1, 4),
    ("1/5", 1, 5),
]

BUDGET_LEVELS = [10, 20, 30, 40, 50]

PARETO_GRID: List[Tuple[float, float]] = [
    (0.05, 0.0), (0.15, 0.0), (0.30, 0.0), (0.50, 0.0),
    (0.70, 0.0), (0.85, 0.0), (1.10, 0.0), (1.50, 0.0),
    (2.00, 0.0), (2.80, 0.0), (3.80, 0.0), (5.50, 0.0),
    (0.85, -3.0), (0.85, -1.5), (0.85, 2.0), (0.85, 5.0),
]

_CAP_SIM_CACHE: Dict[Tuple[bool, int], Any] = {}


def _get_capped_sim(is_unified: bool, max_defers: int) -> Any:
    k = (bool(is_unified), int(max_defers))
    if k not in _CAP_SIM_CACHE:
        _CAP_SIM_CACHE[k] = make_unified_covoi_sim(
            enable_online_guard=bool(is_unified),
            enable_online_pi=bool(is_unified),
            max_defers=int(max_defers),
            record_trace=True,
        )
    return _CAP_SIM_CACHE[k]


def _fit_cal_lambda_b(
    *,
    sim_method: str,
    cb: HeldOutCalibrator,
    cp: List[Dict[str, Any]],
    target_rate: float,
    cap: int,
    di: int,
    gamma_queue: float,
    is_unified: bool,
    cal_rok: Optional[Dict[str, bool]] = None,
    cal_rgr: Optional[Dict[str, bool]] = None,
) -> float:
    """Zero-leakage calibration-only bisection over c_defer multiplier lambda_B."""
    sim_fn = UNIFIED_COVOI_SIM if is_unified else EXACT_STATIC_SIM
    lo, hi = -4.0, 25.0
    best_lam = 0.0
    best_err = 1e9
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        r = sim_fn(
            sim_method,
            cp,
            cb,
            capacity=cap,
            drain_interval=di,
            drift_mode="sudden",
            c_ask=1.5,
            gamma_queue=gamma_queue,
            c_defer_base=2.0 + mid,
            seed=0,
            delayed_feedback=True,
            cal_probed=cp,
            real_specialist_ok=cal_rok,
            real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=cal_rgr,
        )
        rate = float(r["defer_rate_pct"]) / 100.0
        err = abs(rate - target_rate)
        if err < best_err:
            best_err = err
            best_lam = mid
        # Higher lambda_B => higher deferral cost => lower defer rate
        if rate > target_rate:
            lo = mid
        else:
            hi = mid
    return round(float(best_lam), 4)


def _true_env_utility(rs: List[Dict[str, Any]], *, gamma_sim: float, c_def_sim: float, gamma_env: float = 0.85, c_def_env: float = 2.0) -> float:
    """Evaluate exact utility under fixed environment costs (gamma_env, c_def_env) from per-item trace."""
    vals = []
    for r in rs:
        u_items = []
        for tr in r["item_trace"]:
            if tr is None:
                continue
            u = float(tr["util"])
            if tr["did_defer"]:
                u += (c_def_sim - c_def_env) + (gamma_sim - gamma_env) * float(tr["q_before"])
            u_items.append(u)
        vals.append(float(np.mean(u_items)))
    return round(float(np.mean(vals)), 3)


def _pareto_frontier(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract non-dominated Pareto upper envelope on (Mean Q ascending, Mand Recall% descending)."""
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
    """Compute normalized AU-SEF strictly inside [q_lo, q_hi] with ZERO extrapolation."""
    if len(front) < 2 or q_hi <= q_lo + 1e-6:
        return None
    qs = np.array([float(p["mean_q"]) for p in front], dtype=float)
    rs = np.array([float(p["mand_recall_pct"]) for p in front], dtype=float)
    if qs[0] > q_lo + 1e-6 or qs[-1] < q_hi - 1e-6:
        return None
    grid = np.linspace(q_lo, q_hi, 400)
    vals = np.interp(grid, qs, rs)
    area = float(np.trapezoid(vals, grid) / (q_hi - q_lo))
    return round(area, 2)


def _interp_at_q(front: List[Dict[str, Any]], q_target: float) -> Optional[float]:
    if len(front) < 1:
        return None
    qs = np.array([float(p["mean_q"]) for p in front], dtype=float)
    rs = np.array([float(p["mand_recall_pct"]) for p in front], dtype=float)
    if q_target < qs[0] - 1e-6 or q_target > qs[-1] + 1e-6:
        return None
    return round(float(np.interp(q_target, qs, rs)), 2)


def _load_stress_domains_for_e2b() -> List[Dict[str, Any]]:
    specs = [
        ("v1_Noisy", REL_TRAJ_DIR / "v1_noisy__qwen35.json"),
        ("Persona_Verbose", ACL_TRAJ_DIR / "contractnli_persona_verbose_hedged__dsv41flash.json"),
        ("Persona_Evasive", ACL_TRAJ_DIR / "contractnli_persona_evasive__dsv41flash.json"),
    ]
    out = []
    for name, path in specs:
        cp, tp = load_traj_split(path)
        out.append({
            "name": name,
            "cp": cp,
            "tp": tp,
            "rok": None,
            "rgr": None,
            "rtok": None,
            "rtok_u": None,
            "cb_std": HeldOutCalibrator(cp, stratify_post_clear=False),
            "cb_heb": make_heb_calibrator(cp, kappa=8.0),
            "cal_rok": None,
            "cal_rgr": None,
        })
    return out


def main() -> None:
    t0 = time.time()
    all_doms = get_primary_public_domains()
    p4_doms = [d for d in all_doms if d["is_primary4"]]
    # Attach calibration-only specialist maps for Setup A bisection (zero test label access!)
    spec_cal_paths = {
        "MediQ": REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json",
        "ContractNLI": REL_TRAJ_DIR / "contractnli_triage__deepseek.json",
    }
    for d in p4_doms:
        if d["name"] in spec_cal_paths:
            sp_c, _ = load_traj_split(spec_cal_paths[d["name"]])
            crok, crgr = _real_spec_maps(sp_c)
            d["cal_rok"], d["cal_rgr"] = crok, crgr
        else:
            d["cal_rok"], d["cal_rgr"] = None, None

    streams_20 = {d["name"]: make_paired_streams(d["tp"], n_seeds=20) for d in p4_doms}
    streams_10 = {d["name"]: streams_20[d["name"]][:10] for d in p4_doms}

    all_methods = METHODS_6 + APPENDIX_METHODS

    # ------------------------------------------------------------------
    # E2-A: Capacity-Utility Sweep (Figure 3a, 20 paired seeds)
    # ------------------------------------------------------------------
    print("[Exp2] Running E2-A Capacity-Utility sweep (6 caps x 4 domains x 20 seeds)...")
    e2a: Dict[str, Any] = {"capacities": [c[0] for c in CAP_SWEEP], "n_seeds": 20, "per_domain": {}, "macro4": {}}
    for d in p4_doms:
        dname = d["name"]
        e2a["per_domain"][dname] = {}
        for cap_lbl, cap, di in CAP_SWEEP:
            e2a["per_domain"][dname][cap_lbl] = {}
            for disp, sim_m, use_heb, use_uni in all_methods:
                cb = d["cb_heb"] if use_heb else d["cb_std"]
                sim_fn = UNIFIED_COVOI_SIM if use_uni else EXACT_STATIC_SIM
                met, _ = run_paired_seeds(
                    sim_m, streams_20[dname], cb, d["cp"],
                    cap=cap, di=di, c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0,
                    real_ok=d["rok"], protocol="independent_clarify",
                    real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                    sim_fn=sim_fn,
                )
                e2a["per_domain"][dname][cap_lbl][disp] = {
                    "mean_utility": met["mean_utility"],
                    "acc_pct": met["acc_pct"],
                    "mand_recall_pct": met["scope_escalation_recall_pct"],
                    "mandatory_miss_pct": met["mandatory_miss_pct"],
                    "waste_defer_pct": met["slices_5way"]["waste_defer_pct"],
                    "mean_queue_len": met["mean_queue_len"],
                    "defer_rate_pct": met["defer_rate_pct"],
                    "ask_rate_pct": met["ask_rate_pct"],
                    "lazy_tokens": met["mean_total_system_tokens_lazy"],
                }

    for cap_lbl, _, _ in CAP_SWEEP:
        e2a["macro4"][cap_lbl] = {}
        for disp, _, _, _ in all_methods:
            rows = [e2a["per_domain"][d["name"]][cap_lbl][disp] for d in p4_doms]
            e2a["macro4"][cap_lbl][disp] = {
                k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 3 if "utility" in k or "queue" in k else 2)
                for k in rows[0]
            }
        m = e2a["macro4"][cap_lbl]
        print(
            f"  [E2-A Cap={cap_lbl}] CoVoI={m['CoVoI']['mean_utility']:.3f} (Q={m['CoVoI']['mean_queue_len']:.2f}, MR={m['CoVoI']['mand_recall_pct']:.1f}%) | "
            f"Casc+OwnDP={m['Cascade+OwnDP']['mean_utility']:.3f} | JG+OwnDP={m['Joint-Greedy+OwnDP']['mean_utility']:.3f} | "
            f"SC-Naor={m['SC-Naor (5C)']['mean_utility']:.3f}"
        )

    # ------------------------------------------------------------------
    # E2-B: Matched Expert Budget Sweep (Figure 3b, 10 paired seeds)
    # ------------------------------------------------------------------
    print("[Exp2] Running E2-B Matched Budget sweep (pure hard-budget & Cap=1/3 joint)...")
    e2b: Dict[str, Any] = {"budgets_per_100": BUDGET_LEVELS, "n_seeds": 10, "modes": {}}
    budget_modes = [
        ("pure_hard_budget", "Pure Hard Budget (gamma_queue=0, Cap=2/2 + B_cap)", 2, 2, 0.0),
        ("congested_cap13_budget", "Joint Queue+Budget (gamma_queue=0.85, Cap=1/3 + B_cap)", 1, 3, 0.85),
    ]
    for mode_key, mode_desc, b_cap_slot, b_di, b_gamma in budget_modes:
        mode_obj: Dict[str, Any] = {"description": mode_desc, "per_domain": {}, "macro4": {}}
        for d in p4_doms:
            dname = d["name"]
            n_test = len(d["tp"])
            mode_obj["per_domain"][dname] = {}
            for B in BUDGET_LEVELS:
                hard_cap = int((B * n_test) // 100)
                mode_obj["per_domain"][dname][str(B)] = {}
                for disp, sim_m, use_heb, use_uni in all_methods:
                    cb = d["cb_heb"] if use_heb else d["cb_std"]
                    lam_b = _fit_cal_lambda_b(
                        sim_method=sim_m, cb=cb, cp=d["cp"],
                        target_rate=B / 100.0, cap=b_cap_slot, di=b_di,
                        gamma_queue=b_gamma, is_unified=use_uni,
                        cal_rok=d["cal_rok"], cal_rgr=d["cal_rgr"],
                    )
                    sim_fn = _get_capped_sim(use_uni, hard_cap)
                    met, rs = run_paired_seeds(
                        sim_m, streams_10[dname], cb, d["cp"],
                        cap=b_cap_slot, di=b_di, c_ask=1.5,
                        gamma_queue=b_gamma, c_defer_base=2.0 + lam_b,
                        real_ok=d["rok"], protocol="independent_clarify",
                        real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                        sim_fn=sim_fn,
                    )
                    u_true = _true_env_utility(rs, gamma_sim=b_gamma, c_def_sim=2.0 + lam_b, gamma_env=b_gamma, c_def_env=2.0)
                    act_def_per100 = float(met["defer_rate_pct"])
                    util_pct = 100.0 * (act_def_per100 * n_test / 100.0) / max(1, hard_cap)
                    mode_obj["per_domain"][dname][str(B)][disp] = {
                        "lambda_b_cal": lam_b,
                        "hard_cap_defers": hard_cap,
                        "actual_defers_per_100": round(act_def_per100, 2),
                        "budget_utilization_pct": round(util_pct, 1),
                        "mand_recall_pct": met["scope_escalation_recall_pct"],
                        "acc_pct": met["acc_pct"],
                        "waste_defer_pct": met["slices_5way"]["waste_defer_pct"],
                        "true_env_utility": u_true,
                        "mean_queue_len": met["mean_queue_len"],
                    }
        for B in BUDGET_LEVELS:
            mode_obj["macro4"][str(B)] = {}
            for disp, _, _, _ in all_methods:
                rows = [mode_obj["per_domain"][d["name"]][str(B)][disp] for d in p4_doms]
                mode_obj["macro4"][str(B)][disp] = {
                    k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 3 if "utility" in k or "queue" in k else 2)
                    for k in rows[0] if k != "hard_cap_defers"
                }
            if mode_key == "pure_hard_budget":
                m = mode_obj["macro4"][str(B)]
                print(
                    f"  [E2-B B={B}/100] CoVoI MR={m['CoVoI']['mand_recall_pct']:.1f}% (util={m['CoVoI']['budget_utilization_pct']:.1f}%, U={m['CoVoI']['true_env_utility']:.3f}) | "
                    f"Casc={m['Cascade+OwnDP']['mand_recall_pct']:.1f}% (util={m['Cascade+OwnDP']['budget_utilization_pct']:.1f}%) | "
                    f"JG={m['Joint-Greedy+OwnDP']['mand_recall_pct']:.1f}% | NetVoI={m['NetVoI+DP']['mand_recall_pct']:.1f}%"
                )
        e2b["modes"][mode_key] = mode_obj

    # Supplementary E2-B Stress Check (High-FPR v1_Noisy & Personas)
    stress_doms = _load_stress_domains_for_e2b()
    e2b["stress_check_B20_B30_B40"] = {}
    for sd in stress_doms:
        s_streams = make_paired_streams(sd["tp"], n_seeds=10)
        n_t = len(sd["tp"])
        e2b["stress_check_B20_B30_B40"][sd["name"]] = {}
        for B in (20, 30, 40):
            hc = int((B * n_t) // 100)
            e2b["stress_check_B20_B30_B40"][sd["name"]][str(B)] = {}
            for disp, sim_m, use_heb, use_uni in METHODS_6:
                cb = sd["cb_heb"] if use_heb else sd["cb_std"]
                lam_b = _fit_cal_lambda_b(
                    sim_method=sim_m, cb=cb, cp=sd["cp"],
                    target_rate=B / 100.0, cap=2, di=2, gamma_queue=0.0, is_unified=use_uni,
                )
                met, rs = run_paired_seeds(
                    sim_m, s_streams, cb, sd["cp"],
                    cap=2, di=2, c_ask=1.5, gamma_queue=0.0, c_defer_base=2.0 + lam_b,
                    sim_fn=_get_capped_sim(use_uni, hc),
                )
                e2b["stress_check_B20_B30_B40"][sd["name"]][str(B)][disp] = {
                    "mand_recall_pct": met["scope_escalation_recall_pct"],
                    "true_env_utility": _true_env_utility(rs, gamma_sim=0.0, c_def_sim=2.0 + lam_b, gamma_env=0.0, c_def_env=2.0),
                    "actual_defers_per_100": round(float(met["defer_rate_pct"]), 2),
                }

    # ------------------------------------------------------------------
    # E2-C: Safety-Efficiency Frontier (Figure 3c, fixed Cap=1/3 env, 10 seeds)
    # ------------------------------------------------------------------
    print("[Exp2] Running E2-C Safety-Efficiency Frontier (16-pt sweep x 6 methods x 4 domains x 10 seeds)...")
    e2c: Dict[str, Any] = {
        "fixed_env": {"cap": "1/3", "gamma_env": 0.85, "c_defer_env": 2.0, "c_ask": 1.5},
        "n_seeds": 10,
        "sweep_grid": [{"gamma_ctrl": g, "delta_def": d} for g, d in PARETO_GRID],
        "per_domain_points": {},
        "macro4_points": {},
        "macro4_pareto_frontiers": {},
        "common_overlap_ausef": {},
    }

    for disp, sim_m, use_heb, use_uni in all_methods:
        e2c["macro4_points"][disp] = []
        per_dom_pts: Dict[str, List[Dict[str, Any]]] = {d["name"]: [] for d in p4_doms}
        for g_ctrl, d_def in PARETO_GRID:
            c_def_ctrl = 2.0 + d_def
            dom_rows = []
            for d in p4_doms:
                dname = d["name"]
                cb = d["cb_heb"] if use_heb else d["cb_std"]
                sim_fn = UNIFIED_COVOI_SIM if use_uni else EXACT_STATIC_SIM
                met, rs = run_paired_seeds(
                    sim_m, streams_10[dname], cb, d["cp"],
                    cap=1, di=3, c_ask=1.5,
                    gamma_queue=g_ctrl, c_defer_base=c_def_ctrl,
                    real_ok=d["rok"], protocol="independent_clarify",
                    real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                    sim_fn=sim_fn,
                )
                u_true = _true_env_utility(rs, gamma_sim=g_ctrl, c_def_sim=c_def_ctrl, gamma_env=0.85, c_def_env=2.0)
                pt = {
                    "gamma_ctrl": g_ctrl,
                    "delta_def": d_def,
                    "mean_q": met["mean_queue_len"],
                    "mand_recall_pct": met["scope_escalation_recall_pct"],
                    "true_env_utility": u_true,
                    "defer_rate_pct": met["defer_rate_pct"],
                    "lazy_tokens": met["mean_total_system_tokens_lazy"],
                }
                per_dom_pts[dname].append(pt)
                dom_rows.append(pt)
            e2c["macro4_points"][disp].append({
                "gamma_ctrl": g_ctrl,
                "delta_def": d_def,
                "mean_q": round(float(np.mean([r["mean_q"] for r in dom_rows])), 3),
                "mand_recall_pct": round(float(np.mean([r["mand_recall_pct"] for r in dom_rows])), 2),
                "true_env_utility": round(float(np.mean([r["true_env_utility"] for r in dom_rows])), 3),
                "defer_rate_pct": round(float(np.mean([r["defer_rate_pct"] for r in dom_rows])), 2),
                "lazy_tokens": round(float(np.mean([r["lazy_tokens"] for r in dom_rows])), 1),
            })
        for dname, plist in per_dom_pts.items():
            e2c["per_domain_points"].setdefault(dname, {})[disp] = plist
        e2c["macro4_pareto_frontiers"][disp] = _pareto_frontier(e2c["macro4_points"][disp])

    # Compute strict NO-EXTRAPOLATION Common-Overlap AU-SEF
    fronts = e2c["macro4_pareto_frontiers"]
    method_ranges = {
        m: (round(float(f[0]["mean_q"]), 3), round(float(f[-1]["mean_q"]), 3))
        for m, f in fronts.items() if len(f) >= 2
    }
    e2c["common_overlap_ausef"]["realized_q_ranges"] = method_ranges
    core5 = [m for m in ("CoVoI", "Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)") if m in method_ranges]
    q_lo_all = round(max(method_ranges[m][0] for m in core5), 3)
    q_hi_all = round(min(method_ranges[m][1] for m in core5), 3)
    global_au = {}
    if q_hi_all > q_lo_all + 0.05:
        for m in core5:
            global_au[m] = _integrate_pareto_on_interval(fronts[m], q_lo_all, q_hi_all)
    e2c["common_overlap_ausef"]["global_5method_interval"] = [q_lo_all, q_hi_all]
    e2c["common_overlap_ausef"]["global_5method_ausef"] = global_au

    pairwise_au = {}
    q_probes = [0.5, 1.0, 1.5, 2.0, 3.0]
    cov_f = fronts["CoVoI"]
    cov_lo, cov_hi = method_ranges["CoVoI"]
    for m, (m_lo, m_hi) in method_ranges.items():
        if m == "CoVoI":
            continue
        plo = round(max(cov_lo, m_lo), 3)
        phi = round(min(cov_hi, m_hi), 3)
        au_c = _integrate_pareto_on_interval(cov_f, plo, phi)
        au_m = _integrate_pareto_on_interval(fronts[m], plo, phi)
        matched_q = {}
        for qt in q_probes:
            rc = _interp_at_q(cov_f, qt) if plo <= qt <= phi else None
            rm = _interp_at_q(fronts[m], qt) if plo <= qt <= phi else None
            matched_q[f"Q={qt}"] = {
                "covoi_recall": rc,
                "baseline_recall": rm,
                "delta": round(rc - rm, 2) if (rc is not None and rm is not None) else None,
            }
        pairwise_au[m] = {
            "overlap_interval": [plo, phi],
            "covoi_ausef": au_c,
            "baseline_ausef": au_m,
            "delta_ausef": round(au_c - au_m, 2) if (au_c is not None and au_m is not None) else None,
            "matched_q_recall": matched_q,
        }
    e2c["common_overlap_ausef"]["pairwise_vs_covoi"] = pairwise_au
    print(f"  [E2-C] Global 5-method common Q overlap: [{q_lo_all}, {q_hi_all}], AU-SEF={global_au}")

    out = {"e2a_capacity_utility": e2a, "e2b_matched_budget": e2b, "e2c_safety_efficiency_frontier": e2c}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    md = [
        "# Exp 2: Resource-Constrained Decision Performance Frontiers (0-API, 4 Public Domains)",
        "",
        f"- **Elapsed**: {time.time() - t0:.1f}s | **E2-A Seeds**: 20 | **E2-B/C Seeds**: 10",
        "",
        "## E2-A: Capacity-Utility Sweep (Macro-4 Mean Utility / Mean Q / Mand Recall%)",
        "| Cap | CoVoI | Cascade+OwnDP | JG+OwnDP | NetVoI+DP | SC-Naor (5C) | KL-PBD+ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cap_lbl, _, _ in CAP_SWEEP:
        m = e2a["macro4"][cap_lbl]
        md.append(
            f"| {cap_lbl} | **{m['CoVoI']['mean_utility']:.3f}** ({m['CoVoI']['mean_queue_len']:.2f}, {m['CoVoI']['mand_recall_pct']:.1f}%) | "
            f"{m['Cascade+OwnDP']['mean_utility']:.3f} ({m['Cascade+OwnDP']['mean_queue_len']:.2f}, {m['Cascade+OwnDP']['mand_recall_pct']:.1f}%) | "
            f"{m['Joint-Greedy+OwnDP']['mean_utility']:.3f} | {m['NetVoI+DP']['mean_utility']:.3f} | "
            f"{m['SC-Naor (5C)']['mean_utility']:.3f} | {m['KL-PBD+']['mean_utility']:.3f} |"
        )
    md += [
        "",
        "## E2-B: Matched Expert Budget (`pure_hard_budget`, Mand Recall% / Budget Util% / True Utility)",
        "| Budget/100 | CoVoI | Cascade+OwnDP | JG+OwnDP | NetVoI+DP | SC-Naor (5C) | KL-PBD+ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for B in BUDGET_LEVELS:
        m = e2b["modes"]["pure_hard_budget"]["macro4"][str(B)]
        md.append(
            f"| {B}/100 | **{m['CoVoI']['mand_recall_pct']:.1f}%** ({m['CoVoI']['budget_utilization_pct']:.0f}%, U={m['CoVoI']['true_env_utility']:.2f}) | "
            f"{m['Cascade+OwnDP']['mand_recall_pct']:.1f}% ({m['Cascade+OwnDP']['budget_utilization_pct']:.0f}%, U={m['Cascade+OwnDP']['true_env_utility']:.2f}) | "
            f"{m['Joint-Greedy+OwnDP']['mand_recall_pct']:.1f}% ({m['Joint-Greedy+OwnDP']['budget_utilization_pct']:.0f}%) | "
            f"{m['NetVoI+DP']['mand_recall_pct']:.1f}% | {m['SC-Naor (5C)']['mand_recall_pct']:.1f}% | {m['KL-PBD+']['mand_recall_pct']:.1f}% |"
        )
    md += [
        "",
        f"## E2-C: Safety-Efficiency Frontier (Strict Common Overlap AU-SEF, No Extrapolation)",
        f"- Realized Global 5-Method Common `Mean Q` Overlap: **[{q_lo_all}, {q_hi_all}]**",
        f"- Global Common-Overlap AU-SEF (%): {global_au}",
        "",
        "| Baseline | Pairwise Overlap [Q_lo, Q_hi] | CoVoI AU-SEF | Baseline AU-SEF | Delta AU-SEF |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m, info in pairwise_au.items():
        md.append(
            f"| {m} | {info['overlap_interval']} | {info['covoi_ausef']} | {info['baseline_ausef']} | {info['delta_ausef']:+.2f} |"
            if info["delta_ausef"] is not None else f"| {m} | {info['overlap_interval']} | N/A | N/A | N/A |"
        )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Exp2] Saved {OUT_JSON} and {OUT_MD} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
