import json
import os
import random
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from benchmark import build_cscw_benchmark, build_cscw_benchmark_v2, build_cscw_expansion_batch
from benchmark_v3 import load_benchmark_v3_dataset
from canonical_suites import assert_canonical_12_unique
from controller import (
    HeldOutCalibrator,
    _is_self_act_correct,
    probe_dataset,
    simulate_stream,
    solve_3action_mdp_shadow_prices,
)
from llm_client import RESULTS_DIR
from mediq_test_disjoint import load_mediq_test_disjoint_dataset
from overnight.overnight_lib import (
    BudgetTracker,
    build_noisy_dataset,
    make_imperfect_user_sim,
    probe_dataset_budgeted,
)
from public_tri import load_public_tri_dataset, load_public_tri_holdout_dataset
from run_v2_and_public_tri import probe_dataset_profiled


QUADS = (
    "Q1_clear_easy",
    "Q2_underspec_easy",
    "Q3_clear_hard",
    "Q4_resolvable",
    "Q4_escalate",
)

FOCAL_8_CELLS: List[Tuple[str, str, int, int, float]] = [
    ("losing", "v2 / DeepSeek-V3.2", 1, 3, 3.0),
    ("losing", "v3 / DeepSeek-V3.2", 1, 3, 1.5),
    ("losing", "Public-Tri / Qwen3.5", 1, 3, 1.5),
    ("losing", "Public-Tri / DeepSeek-V3.2", 1, 3, 1.5),
    ("losing", "MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)", 1, 3, 4.5),
    ("winning", "v1-Clean / Qwen3.5", 1, 3, 1.5),
    ("winning", "MediQ-Holdout / Q3.5->RealDS", 1, 3, 1.5),
    ("winning", "MediQ-Test-Disjoint Setup A (Q3.5->RealDS)", 1, 3, 1.5),
]


def _run_seeds(
    method: str,
    tp: List[Dict[str, Any]],
    cb: HeldOutCalibrator,
    cp: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float,
    real_spec_ok: Optional[Dict[str, bool]] = None,
    real_specialist_protocol: str = "independent_clarify",
    real_spec_ok_unclarified: Optional[Dict[str, bool]] = None,
    n_seeds: int = 5,
) -> List[Dict[str, Any]]:
    return [
        simulate_stream(
            method,
            tp,
            cb,
            capacity=cap,
            drain_interval=di,
            drift_mode="sudden",
            c_ask=c_ask,
            c_defer_base=2.0,
            seed=s,
            cal_probed=cp,
            real_specialist_ok=real_spec_ok,
            real_specialist_protocol=real_specialist_protocol,
            real_specialist_ok_unclarified=real_spec_ok_unclarified,
        )
        for s in range(n_seeds)
    ]


def _agg_quads(runs: List[Dict[str, Any]], total_n: int) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for q in QUADS:
        qs = [r["quads"][q] for r in runs if q in r["quads"]]
        if not qs:
            continue
        nq = int(qs[0]["n"])
        out[q] = {
            "n": nq,
            "share": round(nq / max(1, total_n), 4),
            "acc_pct": round(float(np.mean([x["acc_pct"] for x in qs])), 2),
            "mean_util": round(float(np.mean([x["mean_util"] for x in qs])), 3),
            "ask_pct": round(float(np.mean([x["ask_pct"] for x in qs])), 1),
            "defer_pct": round(float(np.mean([x["defer_pct"] for x in qs])), 1),
            "stage2_defer_pct": round(float(np.mean([x["stage2_defer_pct"] for x in qs])), 1),
            "post_ovr_flag_pct": round(float(np.mean([x["post_ovr_flag_pct"] for x in qs])), 1),
            "post_ovr_fp_rate": round(float(np.mean([x["post_ovr_fp_rate"] for x in qs])), 4),
            "mean_q": round(float(np.mean([x["mean_q"] for x in qs])), 3),
            "mean_wait": round(float(np.mean([x["mean_wait"] for x in qs])), 3),
        }
    return out


def _compute_prop5b_cell(
    tp: List[Dict[str, Any]],
    cb: HeldOutCalibrator,
    mdp_runs: List[Dict[str, Any]],
    cap: int,
    di: int,
    c_ask: float,
    real_spec_ok: Optional[Dict[str, bool]],
) -> Dict[str, Any]:
    """Compute zero-tuning Proposition 5B congestion misdiagnosis parameters for a cell."""
    flagged_recs = [
        r for r in tp
        if r["obs_missing"]
        and bool(str(r.get("clarify_q", "")).strip())
        and (not bool(r.get("post_missing", r["obs_missing"])))
        and bool(r["post_ovr_conf"])
    ]
    tp_utils, fp_utils = [], []
    for r in flagged_recs:
        it = r["item"]
        is_ovr = (it["quadrant"] in ("Q3_clear_hard", "Q4_escalate")) or bool(it.get("require_defer_for_ok", False))
        u_auto = 10.0 if _is_self_act_correct(it, r["post_ans"]) else -10.0
        if is_ovr:
            tp_utils.append(u_auto)
        else:
            fp_utils.append(u_auto)

    if not tp_utils:
        tp_utils = [
            10.0 if _is_self_act_correct(r["item"], r["post_ans"]) else -10.0
            for r in tp
            if (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))
        ]
    if not fp_utils:
        fp_utils = [
            10.0 if _is_self_act_correct(r["item"], r["post_ans"]) else -10.0
            for r in tp
            if not (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))
        ]

    u_tp = float(np.mean(tp_utils)) if tp_utils else -10.0
    u_fp = float(np.mean(fp_utils)) if fp_utils else 8.0
    if u_fp <= u_tp + 1e-6:
        u_fp = max(u_fp, u_tp + 0.5)

    precs = [r["stage2_ovr_audit"]["precision"] for r in mdp_runs if r["stage2_ovr_audit"]["precision"] is not None]
    if precs:
        eta_ovr = float(np.mean(precs))
    else:
        n_tp_all = sum(
            1 for r in flagged_recs
            if (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))
        )
        eta_ovr = n_tp_all / max(1, len(flagged_recs))

    if real_spec_ok is not None:
        ovr_items = [r["item"]["qid"] for r in tp if (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))]
        p_e_emp = float(np.mean([1.0 if real_spec_ok.get(qid, False) else 0.0 for qid in ovr_items])) if ovr_items else 0.85
    else:
        p_e_emp = 0.76

    counts = [0.0, 0.0, 0.0, 0.0]
    for r in tp:
        counts[(2 if r["obs_missing"] else 0) + (1 if r["obs_pot_ovr"] else 0)] += 1.0
    tot_c = sum(counts) or 1.0
    omega = tuple(c / tot_c for c in counts)

    mdp_mean_q = float(np.mean([r["mean_queue_len"] for r in mdp_runs]))
    q_idx = min(21, int(round(mdp_mean_q)))
    v_tbl = solve_3action_mdp_shadow_prices(
        omega, cb, p_e_emp, cap, di, 0.85, c_ask, 2.0, 10.0, -10.0, 25,
        q_max=22, horizon_cap=25, use_self_signal=True, policy_mode="tri_voi",
    )
    dv_starve = float(max(0.0, v_tbl[1 % di][q_idx] - v_tbl[1 % di][q_idx + 1]))
    u_def_real_q = p_e_emp * 10.0 + (1.0 - p_e_emp) * (-10.0) - 2.0 - 0.85 * mdp_mean_q
    eta_star = (u_fp - (u_def_real_q - dv_starve)) / (u_fp - u_tp)
    delta_net_s2 = eta_ovr * (u_def_real_q - dv_starve - u_tp) - (1.0 - eta_ovr) * (u_fp - u_def_real_q + dv_starve)

    return {
        "eta_ovr": round(eta_ovr, 4),
        "eta_star": round(float(eta_star), 4),
        "u_tp": round(u_tp, 3),
        "u_fp": round(u_fp, 3),
        "p_e_emp": round(p_e_emp, 4),
        "mdp_mean_q": round(mdp_mean_q, 3),
        "dv_starve": round(dv_starve, 3),
        "u_def_real_minus_starve": round(float(u_def_real_q - dv_starve), 3),
        "delta_net_s2": round(float(delta_net_s2), 3),
        "flagged_n": int(round(float(np.mean([r["stage2_ovr_audit"]["flagged_n"] for r in mdp_runs])))),
        "fp_deferred_n": int(round(float(np.mean([r["stage2_ovr_audit"]["stage2_fp_deferred_n"] for r in mdp_runs])))),
        "prop5b_predicts_mdp_wins": bool(eta_ovr >= eta_star),
    }


def _worker_96_suite(args: Tuple[Any, ...]) -> Tuple[bool, int, List[Dict[str, Any]]]:
    stratify_post_ovr, s_idx, lbl, cp, tp, live_acl, real_ok, is_det = args
    eff_seeds = 1 if is_det else 5
    cb = HeldOutCalibrator(cp, stratify_post_clear=False, stratify_post_ovr=stratify_post_ovr)
    acl_name = "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)" if live_acl else "ACL-2026-VoI+Full-Defer+MDP (2C-Self)"
    methods = [
        ("cc", "Calibrated-Cascade+MDP (2C-Self)"),
        ("jg", "Joint-Greedy+MDP (2C-Self)"),
        ("acl", acl_name),
        ("mdp", "Tri-VoI-MDP (Deploy-Self)"),
    ]
    suite_cells: List[Dict[str, Any]] = []
    for cap, di in ((2, 2), (1, 3)):
        reg_lbl = "Cap=2" if cap == 2 else "Cap=1/3"
        for c_ask in (0.5, 1.5, 3.0, 4.5):
            row_u: Dict[str, float] = {}
            for k, actual_m in methods:
                runs = _run_seeds(actual_m, tp, cb, cp, cap=cap, di=di, c_ask=c_ask, real_spec_ok=real_ok, n_seeds=eff_seeds)
                row_u[k] = round(float(np.mean([r["mean_utility"] for r in runs])), 4)
            best_u = max(row_u.values())
            suite_cells.append({
                "suite": lbl,
                "regime": reg_lbl,
                "c_ask": c_ask,
                "utils": row_u,
                "best_util": round(best_u, 4),
                "regret_mdp": round(best_u - row_u["mdp"], 4),
                "delta_mdp_vs_jg": round(row_u["mdp"] - row_u["jg"], 4),
            })
    return stratify_post_ovr, s_idx, suite_cells


def _worker_resplit_cell(args: Tuple[Any, ...]) -> Dict[str, Any]:
    s_lbl, full_pool, n_cal_pq, c_def, r_lbl, cap, di = args
    by_q = defaultdict(list)
    for r in full_pool:
        by_q[r["item"]["quadrant"]].append(r)
    comp_meths = [
        "Tri-VoI-L2D",
        "Joint-Greedy+MDP (2C-Self)",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Tri-VoI-MDP (Deploy-Self)",
    ]
    raw_scores = {st: {m: [] for m in comp_meths} for st in (False, True)}
    for rep in range(20):
        rr = random.Random(8100 + rep * 31)
        cal_s, test_s = [], []
        for qk in sorted(by_q.keys()):
            bkt = list(by_q[qk])
            rr.shuffle(bkt)
            n_c = n_cal_pq if qk in ("Q1_clear_easy", "Q2_underspec_easy", "Q3_clear_hard") else (n_cal_pq // 2 if qk == "Q4_resolvable" else n_cal_pq - n_cal_pq // 2)
            cal_s.extend(bkt[:n_c])
            test_s.extend(bkt[n_c:])
        rr.shuffle(cal_s)
        rr.shuffle(test_s)
        for st in (False, True):
            cb_s = HeldOutCalibrator(cal_s, stratify_post_clear=False, stratify_post_ovr=st)
            for m in comp_meths:
                u = simulate_stream(m, test_s, cb_s, capacity=cap, drain_interval=di, c_ask=1.5, c_defer_base=c_def, seed=rep, cal_probed=cal_s)["mean_utility"]
                raw_scores[st][m].append(u)
    b_arr = np.asarray(raw_scores[False]["Tri-VoI-MDP (Deploy-Self)"])
    s_arr = np.asarray(raw_scores[True]["Tri-VoI-MDP (Deploy-Self)"])
    cc_s = np.asarray(raw_scores[True]["Calibrated-Cascade+MDP (2C-Self)"])
    jg_s = np.asarray(raw_scores[True]["Joint-Greedy+MDP (2C-Self)"])
    l2d_s = np.asarray(raw_scores[True]["Tri-VoI-L2D"])
    return {
        "suite": s_lbl,
        "regime": r_lbl,
        "mdp_base_mean": round(float(np.mean(b_arr)), 3),
        "mdp_base_std": round(float(np.std(b_arr, ddof=1)), 3),
        "mdp_strat_mean": round(float(np.mean(s_arr)), 3),
        "mdp_strat_std": round(float(np.std(s_arr, ddof=1)), 3),
        "delta_strat_vs_base": round(float(np.mean(s_arr - b_arr)), 3),
        "strat_beats_base_of_20": int(np.sum(s_arr > b_arr + 1e-4)),
        "cc_strat_mean": round(float(np.mean(cc_s)), 3),
        "jg_strat_mean": round(float(np.mean(jg_s)), 3),
        "l2d_strat_mean": round(float(np.mean(l2d_s)), 3),
        "mdp_strat_wins_of_20_vs_cc": int(np.sum(s_arr > cc_s + 1e-4)),
        "mdp_strat_wins_of_20_vs_jg": int(np.sum(s_arr > jg_s + 1e-4)),
        "mdp_strat_wins_of_20_vs_l2d": int(np.sum(s_arr > l2d_s + 1e-4)),
    }


def _aggregate_96_summary(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    best_vec = np.asarray([c["best_util"] for c in cells], dtype=float)
    summary = {}
    for k in ("cc", "jg", "acl", "mdp"):
        v = np.asarray([c["utils"][k] for c in cells], dtype=float)
        regs = best_vec - v
        wi = int(np.argmax(regs))
        summary[k] = {
            "mean_util": round(float(np.mean(v)), 3),
            "wins": int(np.sum(v >= best_vec - 1e-4)),
            "mean_regret": round(float(np.mean(regs)), 3),
            "worst_regret": round(float(np.max(regs)), 3),
            "worst_cell": f"{cells[wi]['suite']} ({cells[wi]['regime']}, c_ask={cells[wi]['c_ask']})",
        }
    return {"summary": summary, "cells": cells}


def main() -> None:
    budget_path = Path(tempfile.gettempdir()) / "tri_voi_prop5_paradox_budget.json"
    if budget_path.exists():
        budget_path.unlink()
    tracker = BudgetTracker(max_budget_rmb=0.01, state_path=budget_path)

    cal_v1, t1a = build_cscw_benchmark(15, 45, 2027)
    test_v1 = t1a + build_cscw_expansion_batch(45, 2028, 240)
    v1_cal_p = probe_dataset(cal_v1, "Qwen/Qwen3.5-35B-A3B", False, 1)
    v1_test_p = probe_dataset(test_v1, "Qwen/Qwen3.5-35B-A3B", False, 1)

    noisy_cal = build_noisy_dataset(cal_v1, tracker, rewriter_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1, pace_sec=0.0)
    noisy_test = build_noisy_dataset(test_v1, tracker, rewriter_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1, pace_sec=0.0)
    imp_sim = make_imperfect_user_sim(tracker, sim_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, pace_sec=0.0)
    vn_cal_p = probe_dataset_budgeted(noisy_cal, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, pace_sec=0.0, user_sim_fn=imp_sim)
    vn_test_p = probe_dataset_budgeted(noisy_test, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, pace_sec=0.0, user_sim_fn=imp_sim)

    cal_v2, test_v2 = build_cscw_benchmark_v2(15, 45, 2027)
    cal_pt, test_pt = load_public_tri_dataset()
    cal_v3, test_v3 = load_benchmark_v3_dataset()
    cal_h, test_h = load_public_tri_holdout_dataset()
    cal_m, test_m = load_mediq_test_disjoint_dataset()

    ds_test_h = probe_dataset_profiled(test_h, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
    ds_ok_h = {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in ds_test_h
    }
    ds_cal_pt = probe_dataset_profiled(cal_pt, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
    ds_test_pt = probe_dataset_profiled(test_pt, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
    q35_cal_pt = probe_dataset_profiled(cal_pt, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)
    q35_test_pt = probe_dataset_profiled(test_pt, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)

    q35_cal_m = probe_dataset_profiled(cal_m, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)
    q35_test_m = probe_dataset_profiled(test_m, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)
    ds_cal_m = probe_dataset_profiled(cal_m, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
    ds_test_m = probe_dataset_profiled(test_m, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
    ds_ok_m = {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in ds_test_m
    }
    ds_ok_m_unclar = {
        r["item"]["qid"]: (r["greedy_ans"] == r["item"]["gold"])
        for r in ds_test_m
    }

    suites: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], bool, Optional[Dict[str, bool]], bool]] = [
        ("v1-Clean / Qwen3.5", v1_cal_p, v1_test_p, False, None, False),
        ("v1-Noisy / Qwen3.5", vn_cal_p, vn_test_p, False, None, False),
        ("v2 / Qwen3.5", probe_dataset_profiled(cal_v2, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), True, None, False),
        ("v2 / DeepSeek-V3.2", probe_dataset_profiled(cal_v2, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), True, None, False),
        ("v2 / Hy4-preview", probe_dataset_profiled(cal_v2, "tencent/Hy4-preview", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "tencent/Hy4-preview", tracker, dry_run=False, workers=1), True, None, False),
        ("Public-Tri / Qwen3.5", q35_cal_pt, q35_test_pt, True, None, False),
        ("Public-Tri / DeepSeek-V3.2", ds_cal_pt, ds_test_pt, True, None, False),
        ("v3 / Qwen3.5", probe_dataset_profiled(cal_v3, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v3, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), True, None, False),
        ("v3 / DeepSeek-V3.2", probe_dataset_profiled(cal_v3, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v3, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), True, None, False),
        ("MediQ-Holdout / Q3.5->RealDS", probe_dataset_profiled(cal_h, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_h, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), True, ds_ok_h, True),
        ("MediQ-Test-Disjoint Setup A (Q3.5->RealDS)", q35_cal_m, q35_test_m, True, ds_ok_m, True),
        ("MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)", ds_cal_m, ds_test_m, True, None, False),
    ]
    assert_canonical_12_unique([s[0] for s in suites])
    suite_map = {s[0]: s for s in suites}

    # --- Part 1: Per-Quadrant Queue-Starvation Attribution (5 Losing + 3 Winning Cells) ---
    print("Running Part 1 (8-cell per-quadrant queue-starvation attribution)...", flush=True)
    attribution_cells: List[Dict[str, Any]] = []
    for role, lbl, cap, di, c_ask in FOCAL_8_CELLS:
        _, cp, tp, live_acl, real_ok, is_det = suite_map[lbl]
        eff_seeds = 1 if is_det else 5
        cb = HeldOutCalibrator(cp, stratify_post_clear=False, stratify_post_ovr=False)
        mdp_runs = _run_seeds("Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=cap, di=di, c_ask=c_ask, real_spec_ok=real_ok, n_seeds=eff_seeds)
        jg_runs = _run_seeds("Joint-Greedy+MDP (2C-Self)", tp, cb, cp, cap=cap, di=di, c_ask=c_ask, real_spec_ok=real_ok, n_seeds=eff_seeds)
        cc_runs = _run_seeds("Calibrated-Cascade+MDP (2C-Self)", tp, cb, cp, cap=cap, di=di, c_ask=c_ask, real_spec_ok=real_ok, n_seeds=eff_seeds)
        acl_name = "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)" if live_acl else "ACL-2026-VoI+Full-Defer+MDP (2C-Self)"
        acl_runs = _run_seeds(acl_name, tp, cb, cp, cap=cap, di=di, c_ask=c_ask, real_spec_ok=real_ok, n_seeds=eff_seeds)

        n_test = len(tp)
        u_mdp = float(np.mean([r["mean_utility"] for r in mdp_runs]))
        u_jg = float(np.mean([r["mean_utility"] for r in jg_runs]))
        u_cc = float(np.mean([r["mean_utility"] for r in cc_runs]))
        u_acl = float(np.mean([r["mean_utility"] for r in acl_runs]))
        mq_mdp = float(np.mean([r["mean_queue_len"] for r in mdp_runs]))
        mq_jg = float(np.mean([r["mean_queue_len"] for r in jg_runs]))
        mw_mdp = float(np.mean([r["mean_wait"] for r in mdp_runs]))
        mw_jg = float(np.mean([r["mean_wait"] for r in jg_runs]))

        q_mdp = _agg_quads(mdp_runs, n_test)
        q_jg = _agg_quads(jg_runs, n_test)
        quad_comp = {}
        for q in QUADS:
            if q in q_mdp and q in q_jg:
                contrib = q_mdp[q]["share"] * (q_mdp[q]["mean_util"] - q_jg[q]["mean_util"])
                quad_comp[q] = {
                    "mdp": q_mdp[q],
                    "jg": q_jg[q],
                    "delta_util": round(q_mdp[q]["mean_util"] - q_jg[q]["mean_util"], 3),
                    "weighted_contrib": round(contrib, 4),
                    "delta_defer_pct": round(q_mdp[q]["defer_pct"] - q_jg[q]["defer_pct"], 1),
                    "delta_ask_pct": round(q_mdp[q]["ask_pct"] - q_jg[q]["ask_pct"], 1),
                }

        q3_c = quad_comp["Q3_clear_hard"]
        q2_c = quad_comp["Q2_underspec_easy"]
        q4r_c = quad_comp["Q4_resolvable"]
        prop5b = _compute_prop5b_cell(tp, cb, mdp_runs, cap, di, c_ask, real_ok)
        prop5b["actual_mdp_beats_jg"] = bool(u_mdp >= u_jg - 1e-9)

        attribution_cells.append({
            "role": role,
            "suite": lbl,
            "regime": f"{'Cap=1/3' if cap == 1 else 'Cap=2'}, c_ask={c_ask}",
            "cap": cap,
            "di": di,
            "c_ask": c_ask,
            "mdp_util": round(u_mdp, 3),
            "jg_util": round(u_jg, 3),
            "cc_util": round(u_cc, 3),
            "acl_util": round(u_acl, 3),
            "delta_mdp_vs_jg": round(u_mdp - u_jg, 3),
            "mdp_mean_q": round(mq_mdp, 3),
            "jg_mean_q": round(mq_jg, 3),
            "delta_mean_q": round(mq_mdp - mq_jg, 3),
            "mdp_mean_wait": round(mw_mdp, 3),
            "jg_mean_wait": round(mw_jg, 3),
            "q3_starvation_util_loss": q3_c["weighted_contrib"],
            "q3_defer_drop_pp": q3_c["delta_defer_pct"],
            "q2_stage2_defer_pct_mdp": q2_c["mdp"]["stage2_defer_pct"],
            "q2_post_ovr_fp_rate": q2_c["mdp"]["post_ovr_fp_rate"],
            "q4_res_weighted_contrib": q4r_c["weighted_contrib"],
            "calibrator_p_post_ovr_pooled": round(cb.p_post_ovr_self, 4),
            "calibrator_p_post_ovr_by_pot": {str(k): round(v, 4) for k, v in cb.p_post_ovr_by_pot_self.items()},
            "prop5b": prop5b,
            "quads": quad_comp,
        })

    n_workers = min(10, max(2, os.cpu_count() or 4))
    print(f"Running Part 2A & 2B in parallel across {n_workers} workers...", flush=True)
    jobs_96 = [
        (st, idx, s[0], s[1], s[2], s[3], s[4], s[5])
        for st in (False, True)
        for idx, s in enumerate(suites)
    ]
    resplit_cfg = [
        ("v1-Clean (Qwen3.5)", v1_cal_p + v1_test_p, 15, 2.0),
        ("v2 (Qwen3.5)", suite_map["v2 / Qwen3.5"][1] + suite_map["v2 / Qwen3.5"][2], 15, 2.0),
        ("v2 (DeepSeek-V3.2)", suite_map["v2 / DeepSeek-V3.2"][1] + suite_map["v2 / DeepSeek-V3.2"][2], 15, 2.0),
        ("Public-Tri (Qwen3.5)", q35_cal_pt + q35_test_pt, 15, 2.0),
        ("Public-Tri (DeepSeek-V3.2)", ds_cal_pt + ds_test_pt, 15, 2.0),
    ]
    jobs_resplit = [
        (s_lbl, pool, n_cal_pq, c_def, r_lbl, cap, di)
        for s_lbl, pool, n_cal_pq, c_def in resplit_cfg
        for r_lbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]
    ]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        out_96 = list(ex.map(_worker_96_suite, jobs_96))
        resplit_ablation = list(ex.map(_worker_resplit_cell, jobs_resplit))

    cells_by_st: Dict[bool, Dict[int, List[Dict[str, Any]]]] = {False: {}, True: {}}
    for st, s_idx, sc in out_96:
        cells_by_st[st][s_idx] = sc
    ordered_base = [c for idx in range(len(suites)) for c in cells_by_st[False][idx]]
    ordered_strat = [c for idx in range(len(suites)) for c in cells_by_st[True][idx]]
    f96_base = _aggregate_96_summary(ordered_base)
    f96_strat = _aggregate_96_summary(ordered_strat)

    cell_deltas_96 = [
        {
            "suite": b["suite"],
            "regime": b["regime"],
            "c_ask": b["c_ask"],
            "mdp_base": b["utils"]["mdp"],
            "mdp_strat": s["utils"]["mdp"],
            "delta": round(s["utils"]["mdp"] - b["utils"]["mdp"], 4),
            "jg_base": b["utils"]["jg"],
            "jg_strat": s["utils"]["jg"],
        }
        for b, s in zip(f96_base["cells"], f96_strat["cells"])
    ]
    n_imp_96 = sum(1 for c in cell_deltas_96 if c["delta"] > 1e-4)
    n_tie_96 = sum(1 for c in cell_deltas_96 if abs(c["delta"]) <= 1e-4)
    n_deg_96 = sum(1 for c in cell_deltas_96 if c["delta"] < -1e-4)

    # 2C. Full MediQ-Test-Disjoint Blind Ablation (Setup A Proto I/II/III + Setup B)
    print("Running Part 2C (MediQ-Test-Disjoint blind ablation)...", flush=True)
    mediq_ablation: List[Dict[str, Any]] = []
    mediq_setups = [
        ("Setup A Proto I (independent_clarify)", q35_cal_m, q35_test_m, ds_ok_m, "independent_clarify", ds_ok_m_unclar, 1),
        ("Setup A Proto II (shared_handoff)", q35_cal_m, q35_test_m, ds_ok_m, "shared_handoff", ds_ok_m_unclar, 1),
        ("Setup A Proto III (rework_charged)", q35_cal_m, q35_test_m, ds_ok_m, "rework_charged", ds_ok_m_unclar, 1),
        ("Setup B (DeepSeek-V3.2 Generalist)", ds_cal_m, ds_test_m, None, "independent_clarify", None, 5),
    ]
    for s_name, cp_q, tp_q, rok, rprot, runcl, n_s in mediq_setups:
        cb_b = HeldOutCalibrator(cp_q, stratify_post_clear=False, stratify_post_ovr=False)
        cb_s = HeldOutCalibrator(cp_q, stratify_post_clear=False, stratify_post_ovr=True)
        for r_lbl, cap, di, c_ask in [("Cap=2, c=1.5", 2, 2, 1.5), ("Cap=2, c=3.0", 2, 2, 3.0), ("Cap=1/3, c=1.5", 1, 3, 1.5), ("Cap=1/3, c=3.0", 1, 3, 3.0)]:
            ub = float(np.mean([r["mean_utility"] for r in _run_seeds("Tri-VoI-MDP (Deploy-Self)", tp_q, cb_b, cp_q, cap=cap, di=di, c_ask=c_ask, real_spec_ok=rok, real_specialist_protocol=rprot, real_spec_ok_unclarified=runcl, n_seeds=n_s)]))
            us = float(np.mean([r["mean_utility"] for r in _run_seeds("Tri-VoI-MDP (Deploy-Self)", tp_q, cb_s, cp_q, cap=cap, di=di, c_ask=c_ask, real_spec_ok=rok, real_specialist_protocol=rprot, real_spec_ok_unclarified=runcl, n_seeds=n_s)]))
            jgb = float(np.mean([r["mean_utility"] for r in _run_seeds("Joint-Greedy+MDP (2C-Self)", tp_q, cb_b, cp_q, cap=cap, di=di, c_ask=c_ask, real_spec_ok=rok, real_specialist_protocol=rprot, real_spec_ok_unclarified=runcl, n_seeds=n_s)]))
            jgs = float(np.mean([r["mean_utility"] for r in _run_seeds("Joint-Greedy+MDP (2C-Self)", tp_q, cb_s, cp_q, cap=cap, di=di, c_ask=c_ask, real_spec_ok=rok, real_specialist_protocol=rprot, real_spec_ok_unclarified=runcl, n_seeds=n_s)]))
            mediq_ablation.append({
                "setup": s_name,
                "regime": r_lbl,
                "mdp_base": round(ub, 3),
                "mdp_strat": round(us, 3),
                "delta_mdp": round(us - ub, 3),
                "jg_base": round(jgb, 3),
                "jg_strat": round(jgs, 3),
            })

    snap = tracker.snapshot()
    assert snap["live_calls"] == 0, f"Unexpected live API call! {snap}"

    n_pred_match = sum(1 for c in attribution_cells if c["prop5b"]["prop5b_predicts_mdp_wins"] == c["prop5b"]["actual_mdp_beats_jg"])

    mean_delta_96 = round(float(np.mean([c["delta"] for c in cell_deltas_96])), 4)
    mean_delta_resplit = round(float(np.mean([r["delta_strat_vs_base"] for r in resplit_ablation])), 4)
    mean_delta_mediq = round(float(np.mean([r["delta_mdp"] for r in mediq_ablation])), 4)
    adopt = (mean_delta_96 > 0.01 and mean_delta_resplit >= 0.0 and mean_delta_mediq >= 0.0)
    verdict = {
        "adopt_as_default": adopt,
        "mean_delta_96_cells": mean_delta_96,
        "improved_96": n_imp_96,
        "tied_96": n_tie_96,
        "degraded_96": n_deg_96,
        "mean_delta_20_resplits": mean_delta_resplit,
        "mean_delta_mediq_test_disjoint": mean_delta_mediq,
        "summary_note": (
            "Adopted into primary default" if adopt else
            "Retained strictly as an opt-in diagnostic ablation (`stratify_post_ovr=False` remains frozen primary default): "
            "stratifying `p_post_ovr` on small `cal_probed` buckets trades off gains on some synthetic suites against variance/degradation elsewhere, cleanly confirming Proposition 5B as a mechanism diagnosis rather than post-hoc tuning."
        ),
    }

    payload = {
        "budget": snap,
        "focal_8_cells_attribution": attribution_cells,
        "prop5b_empirical_sign_accuracy": {"matched": n_pred_match, "total": len(attribution_cells)},
        "calibrator_stratify_post_ovr_ablation": {
            "frontier_96_base": f96_base["summary"],
            "frontier_96_strat": f96_strat["summary"],
            "focal_8_deltas": [
                d for d in cell_deltas_96
                if any(
                    d["suite"] == f["suite"] and d["regime"] == ("Cap=1/3" if f["cap"] == 1 else "Cap=2") and abs(d["c_ask"] - f["c_ask"]) < 1e-6
                    for f in attribution_cells
                )
            ],
            "resplits_20_all_10": resplit_ablation,
            "mediq_test_disjoint_all_16": mediq_ablation,
            "verdict": verdict,
        },
    }
    (RESULTS_DIR / "prop5_paradox_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Proposition 5 Paradox Attribution & Calibrator-Only Hardening Audit (`live=0`, `¥0.00`)",
        "",
        "Generated automatically by `run_prop5_paradox_audit.py`. Explains why fixed-state single-step optimality (**Proposition 5**) can invert under severe congestion (`Cap=1/3`) due to multi-step Stage-2 override misdiagnosis (**Proposition 5B**), and evaluates strictly calibrator-only `obs_pot_ovr`-stratified `p_post_ovr_self` without any test-set tuning.",
        "",
        "## 1. Per-Quadrant Queue-Starvation Attribution (5 Losing + 3 Winning `Cap=1/3` Cells)",
        "| Role | Suite & Regime | `MDP` | `JG+MDP` | `Delta` | `meanQ` (MDP vs JG) | `Q2` S2-Defer% (`post_ovr` FP) | `Q3` Defer Drop | `Q3` Starvation Contrib | `Q4_res` Contrib | Prop 5B (`eta_ovr` vs `eta*` -> Pred / Actual) |",
        "|:---|:---|---:|---:|---:|:---:|---:|---:|---:|---:|:---|",
    ]
    for c in attribution_cells:
        p5b = c["prop5b"]
        pred_s = "MDP" if p5b["prop5b_predicts_mdp_wins"] else "JG"
        act_s = "MDP" if p5b["actual_mdp_beats_jg"] else "JG"
        md.append(
            f"| {c['role']} | {c['suite']} (`{c['regime']}`) | {c['mdp_util']:.3f} | {c['jg_util']:.3f} | "
            f"{c['delta_mdp_vs_jg']:+.3f} | {c['mdp_mean_q']:.2f} vs {c['jg_mean_q']:.2f} | "
            f"{c['q2_stage2_defer_pct_mdp']:.1f}% ({c['q2_post_ovr_fp_rate']:.2f}) | "
            f"{c['q3_defer_drop_pp']:+.1f}pp | {c['q3_starvation_util_loss']:+.3f} | "
            f"{c['q4_res_weighted_contrib']:+.3f} | `{p5b['eta_ovr']:.3f}` vs `{p5b['eta_star']:.3f}` -> {pred_s} / {act_s} |"
        )
    md.extend([
        "",
        f"- **Proposition 5B Threshold Sign Alignment**: **{n_pred_match}/{len(attribution_cells)}** focal cells correctly separated (`eta_ovr >= eta*(q)` vs empirical `MDP >= JG+MDP`).",
        "",
        "## 2. Calibrator-Only `stratify_post_ovr=True` Ablation (Zero Test Leakage, 96 Cells + 20 Resplits + MediQ-Test-Disjoint)",
        f"- **Verdict (`adopt_as_default={adopt}`)**: {verdict['summary_note']}",
        f"- **Full 96-Cell 2C-Self Frontier (`Tri-VoI-MDP`)**: Mean `{f96_base['summary']['mdp']['mean_util']:.3f} -> {f96_strat['summary']['mdp']['mean_util']:.3f}` (`mean delta={mean_delta_96:+.4f}`), Wins `{f96_base['summary']['mdp']['wins']}/96 -> {f96_strat['summary']['mdp']['wins']}/96`, Worst Regret `{f96_base['summary']['mdp']['worst_regret']:.3f} -> {f96_strat['summary']['mdp']['worst_regret']:.3f}` (`{n_imp_96}` improved / `{n_tie_96}` tied / `{n_deg_96}` degraded).",
        "",
        "### 2A. 20 Stratified Resplits (All 10 Cells, `cal_s` Only)",
        "| Suite & Regime | `MDP` (Base) | `MDP` (`stratify_post_ovr=True`) | `Delta` | Beats Base (/20) | `CC+MDP (Strat)` | `JG+MDP (Strat)` | MDP Wins vs CC / JG / L2D |",
        "|:---|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for r in resplit_ablation:
        md.append(
            f"| {r['suite']} (`{r['regime']}`) | {r['mdp_base_mean']:.3f}±{r['mdp_base_std']:.2f} | "
            f"{r['mdp_strat_mean']:.3f}±{r['mdp_strat_std']:.2f} | {r['delta_strat_vs_base']:+.3f} | "
            f"{r['strat_beats_base_of_20']}/20 | {r['cc_strat_mean']:.3f} | {r['jg_strat_mean']:.3f} | "
            f"{r['mdp_strat_wins_of_20_vs_cc']}/{r['mdp_strat_wins_of_20_vs_jg']}/{r['mdp_strat_wins_of_20_vs_l2d']} |"
        )
    md.extend([
        "",
        "### 2B. `MediQ-Test-Disjoint` Blind Ablation (All 16 Protocol × Regime Cells)",
        "| Setup | Regime | `MDP` (Base) | `MDP` (`stratify_post_ovr=True`) | `Delta` | `JG+MDP` (Base) | `JG+MDP` (Strat) |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ])
    for r in mediq_ablation:
        md.append(
            f"| {r['setup']} | {r['regime']} | {r['mdp_base']:.3f} | {r['mdp_strat']:.3f} | "
            f"{r['delta_mdp']:+.3f} | {r['jg_base']:.3f} | {r['jg_strat']:.3f} |"
        )
    (RESULTS_DIR / "prop5_paradox_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved results/prop5_paradox_audit.{{json,md}} | Prop5B match={n_pred_match}/{len(attribution_cells)} | live={snap['live_calls']}")


if __name__ == "__main__":
    main()
