# -*- coding: utf-8 -*-
"""Zero-API offline hardening experiments (B1, B2, B3) for the CoVoI paper.

Reads exclusively from frozen trajectories in ../anonymized_release/trajectories/.
Zero LLM API calls (RMB 0.00), zero modifications to canonical controller or tables.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import controller as ctrl  # noqa: E402
from controller import (  # noqa: E402
    HeldOutCalibrator,
    _is_self_act_correct,
    simulate_stream,
    solve_3action_mdp_shadow_prices,
)

TRAJ_DIR = BASE_DIR / "anonymized_release" / "trajectories"
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = BASE_DIR / "paper" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _get_exact_drain_sim():
    """Create in-memory exact phase-aligned periodic-drain simulate_stream without altering canonical controller.py."""
    src = inspect.getsource(ctrl.simulate_stream)
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    new1 = "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    new2 = "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    if old1 not in src or old2 not in src:
        raise RuntimeError("Unexpected ready_step lines in controller.simulate_stream")
    ns = dict(ctrl.__dict__)
    exec(src.replace(old1, new1).replace(old2, new2), ns)
    return ns["simulate_stream"]


EXACT_DRAIN_SIM = _get_exact_drain_sim()


def _load_traj(slug: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    data = json.loads((TRAJ_DIR / f"{slug}.json").read_text(encoding="utf-8"))
    return data["cal"], data["test"]


def _real_spec_maps(ds_recs: List[Dict[str, Any]]) -> Tuple[Dict[str, bool], Dict[str, bool]]:
    ok_post = {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in ds_recs
    }
    ok_greedy = {
        r["item"]["qid"]: (r["greedy_ans"] == r["item"]["gold"])
        for r in ds_recs
    }
    return ok_post, ok_greedy


def _clone_1d_merged(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = copy.deepcopy(recs)
    for r in out:
        u = bool(r["obs_missing"]) or bool(r["obs_pot_ovr"])
        r["obs_missing"] = u
        r["obs_pot_ovr"] = False
    return out


def _clone_1d_sc(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = copy.deepcopy(recs)
    for r in out:
        u = int(r.get("maj_count", 3)) < 3
        r["obs_missing"] = u
        r["obs_pot_ovr"] = False
    return out


def _sim_avg(
    method: str,
    tp: List[Dict[str, Any]],
    cb: Optional[HeldOutCalibrator],
    cp: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float = 1.5,
    delayed_feedback: bool = False,
    real_ok: Optional[Dict[str, bool]] = None,
    protocol: str = "independent_clarify",
    real_ok_uncl: Optional[Dict[str, bool]] = None,
    n_seeds: int = 5,
    sim_fn: Any = simulate_stream,
) -> Dict[str, Any]:
    eff_seeds = 1 if real_ok is not None else n_seeds
    runs = [
        sim_fn(
            method,
            tp,
            cb,
            capacity=cap,
            drain_interval=di,
            drift_mode="sudden",
            c_ask=c_ask,
            c_defer_base=2.0,
            seed=s,
            delayed_feedback=delayed_feedback,
            cal_probed=cp,
            real_specialist_ok=real_ok,
            real_specialist_protocol=protocol,
            real_specialist_ok_unclarified=real_ok_uncl,
        )
        for s in range(eff_seeds)
    ]

    # Physical queueing & governance metrics
    def _unnec_q1q2_pct(run: Dict[str, Any]) -> float:
        q1 = run["quads"].get("Q1_clear_easy", {"n": 0, "defer_pct": 0.0})
        q2 = run["quads"].get("Q2_underspec_easy", {"n": 0, "defer_pct": 0.0})
        n1, n2 = q1["n"], q2["n"]
        if n1 + n2 == 0:
            return 0.0
        def_n = n1 * (q1["defer_pct"] / 100.0) + n2 * (q2["defer_pct"] / 100.0)
        return 100.0 * def_n / (n1 + n2)

    scope_vals = [r["scope_escalation_recall_pct"] for r in runs if r["scope_escalation_recall_pct"] is not None]
    precs = [r["stage2_ovr_audit"]["precision"] for r in runs if r["stage2_ovr_audit"]["precision"] is not None]
    q3_def = [r["quads"]["Q3_clear_hard"]["defer_pct"] for r in runs if "Q3_clear_hard" in r["quads"]]
    return {
        "mean_utility": round(float(np.mean([r["mean_utility"] for r in runs])), 3),
        "acc_pct": round(float(np.mean([r["acc_pct"] for r in runs])), 2),
        "raw_acc_pct": round(float(np.mean([r["raw_answer_acc_pct"] for r in runs])), 2),
        "scope_recall_pct": round(float(np.mean(scope_vals)), 2) if scope_vals else None,
        "mandatory_miss_pct": round(100.0 - float(np.mean(scope_vals)), 2) if scope_vals else None,
        "mean_queue_len": round(float(np.mean([r["mean_queue_len"] for r in runs])), 3),
        "mean_wait": round(float(np.mean([r["mean_wait"] for r in runs])), 3),
        "ask_rate_pct": round(float(np.mean([r["ask_rate_pct"] for r in runs])), 2),
        "defer_rate_pct": round(float(np.mean([r["defer_rate_pct"] for r in runs])), 2),
        "unnec_q1q2_defer_pct": round(float(np.mean([_unnec_q1q2_pct(r) for r in runs])), 2),
        "flagged_n": int(round(float(np.mean([r["stage2_ovr_audit"]["flagged_n"] for r in runs])))),
        "s2_precision": round(float(np.mean(precs)), 4) if precs else None,
        "q3_defer_pct": round(float(np.mean(q3_def)), 2) if q3_def else None,
        "runs": runs,
    }


def _strip_runs(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k != "runs"}


# ---------------------------------------------------------------------------
# B1: Strict 2x2 Uncertainty Disentanglement x Dynamic Pricing Ablation
# ---------------------------------------------------------------------------


def run_b1_2x2_disentanglement() -> Dict[str, Any]:
    suite_defs = [
        ("v1-Clean (Q3.5)", "v1_clean__qwen35", False),
        ("v2 (DeepSeek)", "v2__deepseek", False),
        ("MediQ-Test-Disjoint (Q3.5->DS)", "mediq_test_disjoint__qwen35", True),
        ("ContractNLI-Triage (Q3.5->DS)", "contractnli_triage__qwen35", True),
    ]
    ds_cnli_c, ds_cnli_t = _load_traj("contractnli_triage__deepseek")
    ds_cnli_post, ds_cnli_gr = _real_spec_maps(ds_cnli_t)
    ds_mtd_c, ds_mtd_t = _load_traj("mediq_test_disjoint__deepseek")
    ds_mtd_post, ds_mtd_gr = _real_spec_maps(ds_mtd_t)

    rows = []
    for label, slug, is_real in suite_defs:
        cp, tp = _load_traj(slug)
        if slug == "contractnli_triage__qwen35":
            rok, rgr = ds_cnli_post, ds_cnli_gr
        elif slug == "mediq_test_disjoint__qwen35":
            rok, rgr = ds_mtd_post, ds_mtd_gr
        else:
            rok, rgr = None, None

        variants = {
            "1D-SC (4C)": (_clone_1d_sc(cp), _clone_1d_sc(tp)),
            "1D-Merged (2C)": (_clone_1d_merged(cp), _clone_1d_merged(tp)),
            "2D-Disentangled (2C)": (cp, tp),
        }
        for reg_lbl, cap, di in (("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)):
            cell: Dict[str, Any] = {"suite": label, "regime": reg_lbl, "cells": {}}
            for vname, (vcp, vtp) in variants.items():
                vcb = HeldOutCalibrator(vcp, zero_oracle=True)
                for p_lbl, m_id in (("Naor", "Tri-VoI-L2D (2C-Self)"), ("MDP", "Tri-VoI-MDP (Deploy-Self)")):
                    res = _sim_avg(
                        m_id, vtp, vcb, vcp, cap=cap, di=di, c_ask=1.5,
                        real_ok=rok, protocol="independent_clarify", real_ok_uncl=rgr, n_seeds=5,
                    )
                    cell["cells"][f"{vname} + {p_lbl}"] = _strip_runs(res)
            c = cell["cells"]
            cell["disentangle_gain_under_naor"] = round(c["2D-Disentangled (2C) + Naor"]["mean_utility"] - c["1D-Merged (2C) + Naor"]["mean_utility"], 3)
            cell["disentangle_gain_under_mdp"] = round(c["2D-Disentangled (2C) + MDP"]["mean_utility"] - c["1D-Merged (2C) + MDP"]["mean_utility"], 3)
            cell["mdp_gain_under_1d_merged"] = round(c["1D-Merged (2C) + MDP"]["mean_utility"] - c["1D-Merged (2C) + Naor"]["mean_utility"], 3)
            cell["mdp_gain_under_2d"] = round(c["2D-Disentangled (2C) + MDP"]["mean_utility"] - c["2D-Disentangled (2C) + Naor"]["mean_utility"], 3)
            cell["combined_gain_vs_1d_merged_naor"] = round(c["2D-Disentangled (2C) + MDP"]["mean_utility"] - c["1D-Merged (2C) + Naor"]["mean_utility"], 3)
            cell["combined_gain_vs_1d_sc_naor"] = round(c["2D-Disentangled (2C) + MDP"]["mean_utility"] - c["1D-SC (4C) + Naor"]["mean_utility"], 3)
            rows.append(cell)

    summary = {}
    for reg_lbl in ("Cap=2, c=1.5", "Cap=1/3, c=1.5"):
        sub = [r for r in rows if r["regime"] == reg_lbl]
        keys = list(sub[0]["cells"].keys())
        summary[reg_lbl] = {
            k: round(float(np.mean([r["cells"][k]["mean_utility"] for r in sub])), 3)
            for k in keys
        }
        summary[reg_lbl]["mean_disentangle_under_naor"] = round(float(np.mean([r["disentangle_gain_under_naor"] for r in sub])), 3)
        summary[reg_lbl]["mean_disentangle_under_mdp"] = round(float(np.mean([r["disentangle_gain_under_mdp"] for r in sub])), 3)
        summary[reg_lbl]["mean_mdp_under_1d_merged"] = round(float(np.mean([r["mdp_gain_under_1d_merged"] for r in sub])), 3)
        summary[reg_lbl]["mean_mdp_under_2d"] = round(float(np.mean([r["mdp_gain_under_2d"] for r in sub])), 3)
        summary[reg_lbl]["mean_combined_vs_1d_merged_naor"] = round(float(np.mean([r["combined_gain_vs_1d_merged_naor"] for r in sub])), 3)
        summary[reg_lbl]["mean_combined_vs_1d_sc_naor"] = round(float(np.mean([r["combined_gain_vs_1d_sc_naor"] for r in sub])), 3)

    all_8 = rows
    summary["Overall_8_Cell_Mean"] = {
        k: round(float(np.mean([r["cells"][k]["mean_utility"] for r in all_8])), 3)
        for k in all_8[0]["cells"].keys()
    }
    return {"rows": rows, "summary": summary}


def run_b1_merged_robustness() -> Dict[str, Any]:
    """Compare 1D-Merged+MDP against the 4 matched 2C-Self DP policies on 24, 96, and ContractNLI 8-cell sweeps."""
    _, ds_mh_t = _load_traj("mediq_holdout__deepseek")
    _, ds_mtd_t = _load_traj("mediq_test_disjoint__deepseek")
    _, ds_cn_t = _load_traj("contractnli_triage__deepseek")
    mh_ok = _real_spec_maps(ds_mh_t)
    mtd_ok = _real_spec_maps(ds_mtd_t)
    cn_ok = _real_spec_maps(ds_cn_t)

    suites_12 = [
        ("v1-Clean / Qwen3.5", "v1_clean__qwen35", None),
        ("v1-Noisy / Qwen3.5", "v1_noisy__qwen35", None),
        ("v2 / Qwen3.5", "v2__qwen35", None),
        ("v2 / DeepSeek-V3.2", "v2__deepseek", None),
        ("v2 / Hy4-preview", "v2__hy4", None),
        ("Public-Tri / Qwen3.5", "public_tri__qwen35", None),
        ("Public-Tri / DeepSeek-V3.2", "public_tri__deepseek", None),
        ("v3 / Qwen3.5", "v3__qwen35", None),
        ("v3 / DeepSeek-V3.2", "v3__deepseek", None),
        ("MediQ-Holdout / Q3.5->RealDS", "mediq_holdout__qwen35", mh_ok),
        ("MediQ-Test-Disjoint Setup A (Q3.5->RealDS)", "mediq_test_disjoint__qwen35", mtd_ok),
        ("MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)", "mediq_test_disjoint__deepseek", None),
    ]
    merged_cache: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]], HeldOutCalibrator, Any]] = {}
    for lbl, slug, spec_pair in suites_12:
        cp, tp = _load_traj(slug)
        mcp, mtp = _clone_1d_merged(cp), _clone_1d_merged(tp)
        merged_cache[lbl] = (mcp, mtp, HeldOutCalibrator(mcp, zero_oracle=True), spec_pair)

    attr = json.loads((RESULTS_DIR / "attribution_and_dedup_audit.json").read_text(encoding="utf-8"))
    cnli = json.loads((RESULTS_DIR / "contractnli_triage_eval.json").read_text(encoding="utf-8"))

    # 1. 96 cells (12 suites x 2 caps x 4 c_ask) & 24-cell subset (c_ask = 1.5)
    c96_rows = []
    for row in attr["part_f_c_ask_regime_map"]:
        lbl = row["suite"]
        mcp, mtp, cb_m, spec_pair = merged_cache[lbl]
        rok, rgr = spec_pair if spec_pair is not None else (None, None)
        cap, di = (2, 2) if row["cap_regime"] == "Cap=2" else (1, 3)
        ca = float(row["c_ask"])
        um = _sim_avg("Tri-VoI-MDP (Deploy-Self)", mtp, cb_m, mcp, cap=cap, di=di, c_ask=ca, real_ok=rok, real_ok_uncl=rgr)["mean_utility"]
        v = row["vals"]
        c96_rows.append({
            "suite": lbl,
            "cap_regime": "Cap=2/2" if cap == 2 else "Cap=1/3",
            "c_ask": ca,
            "Merged+MDP": um,
            "CoVoI (2D)": v["Tri-VoI-MDP (Deploy-Self)"],
            "CC+MDP": v["Calibrated-Cascade+MDP (2C-Self)"],
            "JG+MDP": v["Joint-Greedy+MDP (2C-Self)"],
            "ACL+FD+MDP": v[row["acl_2c_key"]],
        })

    def _summarize_pool(pool_rows: List[Dict[str, Any]], policies: List[str]) -> Dict[str, Any]:
        bests = [max(r[p] for p in policies) for r in pool_rows]
        out: Dict[str, Any] = {}
        for p in policies:
            vals = [r[p] for r in pool_rows]
            regs = [b - x for b, x in zip(bests, vals)]
            wins = sum(1 for b, x in zip(bests, vals) if abs(b - x) <= 1e-6)
            out[p] = {
                "mean_util": round(float(np.mean(vals)), 3),
                "mean_regret": round(float(np.mean(regs)), 3),
                "worst_regret": round(float(max(regs)), 3),
                "wins": wins,
                "n_cells": len(pool_rows),
            }
        return out

    policies_5 = ["ACL+FD+MDP", "JG+MDP", "CC+MDP", "CoVoI (2D)", "Merged+MDP"]
    c24_rows = [r for r in c96_rows if abs(r["c_ask"] - 1.5) < 1e-9]
    c24_cap2 = [r for r in c24_rows if r["cap_regime"] == "Cap=2/2"]
    c24_cap13 = [r for r in c24_rows if r["cap_regime"] == "Cap=1/3"]

    # 2. ContractNLI 8-cell sweeps (Protocol I & Protocol III)
    cn_cp, cn_tp = _load_traj("contractnli_triage__qwen35")
    cn_mcp, cn_mtp = _clone_1d_merged(cn_cp), _clone_1d_merged(cn_tp)
    cn_cb_m = HeldOutCalibrator(cn_mcp, zero_oracle=True)
    cn_rok, cn_rgr = cn_ok
    cn_sweeps: Dict[str, Any] = {}
    for pname, skey in [("Protocol_I", "setup_a_protocol_i"), ("Protocol_III", "setup_a_protocol_iii")]:
        proto_str = "independent_clarify" if pname == "Protocol_I" else "rework_charged"
        cells_5 = []
        for cell in cnli["c_ask_sweep_8_cells"][skey]["cells"]:
            cap, di = (2, 2) if cell["cap_regime"] == "Cap=2" else (1, 3)
            ca = float(cell["c_ask"])
            um = _sim_avg(
                "Tri-VoI-MDP (Deploy-Self)", cn_mtp, cn_cb_m, cn_mcp,
                cap=cap, di=di, c_ask=ca, real_ok=cn_rok, protocol=proto_str, real_ok_uncl=cn_rgr,
            )["mean_utility"]
            cv = cell["vals"]
            cells_5.append({
                "cap_regime": "Cap=2/2" if cap == 2 else "Cap=1/3",
                "c_ask": ca,
                "ACL+FD+MDP": cv["ACL+FD+MDP (2C-S)"],
                "JG+MDP": cv["JG+MDP (2C-S)"],
                "CC+MDP": cv["CC+MDP (2C-S)"],
                "CoVoI (2D)": cv["Tri-VoI-MDP (Deploy-Self)"],
                "Merged+MDP": um,
            })
        cn_sweeps[pname] = {
            "summary_5pool": _summarize_pool(cells_5, policies_5),
            "cells": cells_5,
        }

    return {
        "summary_24_cells_5pool": _summarize_pool(c24_rows, policies_5),
        "summary_24_cap2_mean": {p: round(float(np.mean([r[p] for r in c24_cap2])), 3) for p in policies_5},
        "summary_24_cap13_mean": {p: round(float(np.mean([r[p] for r in c24_cap13])), 3) for p in policies_5},
        "summary_96_cells_5pool": _summarize_pool(c96_rows, policies_5),
        "contractnli_8cell_5pool": cn_sweeps,
    }


# ---------------------------------------------------------------------------
# B2: Theorem 2 All-Suite Audit (Cal-Prediction vs Post-Hoc) & Controlled FPR Sweep
# ---------------------------------------------------------------------------


def _prop5b_eval_split(
    recs: List[Dict[str, Any]],
    cb: HeldOutCalibrator,
    runs: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float,
    real_ok: Optional[Dict[str, bool]],
    use_cal_empirical_prec: bool = False,
) -> Dict[str, Any]:
    flagged = [
        r for r in recs
        if r["obs_missing"] and bool(str(r.get("clarify_q", "")).strip())
        and (not bool(r.get("post_missing", r["obs_missing"]))) and bool(r["post_ovr_conf"])
    ]
    tp_u, fp_u = [], []
    for r in flagged:
        it = r["item"]
        is_ovr = (it["quadrant"] in ("Q3_clear_hard", "Q4_escalate")) or bool(it.get("require_defer_for_ok", False))
        ua = 10.0 if _is_self_act_correct(it, r["post_ans"]) else -10.0
        (tp_u if is_ovr else fp_u).append(ua)
    if not tp_u:
        tp_u = [
            10.0 if _is_self_act_correct(r["item"], r["post_ans"]) else -10.0
            for r in recs
            if (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))
        ]
    if not fp_u:
        fp_u = [
            10.0 if _is_self_act_correct(r["item"], r["post_ans"]) else -10.0
            for r in recs
            if not (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))
        ]
    u_tp = float(np.mean(tp_u)) if tp_u else -10.0
    u_fp = float(np.mean(fp_u)) if fp_u else 8.0
    if u_fp <= u_tp + 1e-6:
        u_fp = max(u_fp, u_tp + 0.5)

    if use_cal_empirical_prec:
        n_tp = sum(1 for r in flagged if (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False))))
        # Beta(1,1) weak Laplace smoothing when calibrating on small cal sets
        eta_ovr = (n_tp + 0.5) / (len(flagged) + 1.0) if flagged else 0.5
    else:
        precs = [r["stage2_ovr_audit"]["precision"] for r in runs if r["stage2_ovr_audit"]["precision"] is not None]
        if precs:
            eta_ovr = float(np.mean(precs))
        else:
            n_tp = sum(1 for r in flagged if (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False))))
            eta_ovr = n_tp / max(1, len(flagged))

    if real_ok is not None:
        ovr_qids = [
            r["item"]["qid"] for r in recs
            if r["item"]["qid"] in real_ok
            and (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))
        ]
        p_e_emp = float(np.mean([1.0 if real_ok[q] else 0.0 for q in ovr_qids])) if ovr_qids else 0.85
    else:
        p_e_emp = 0.76

    counts = [0.0, 0.0, 0.0, 0.0]
    for r in recs:
        counts[(2 if r["obs_missing"] else 0) + (1 if r["obs_pot_ovr"] else 0)] += 1.0
    omega = tuple(c / (sum(counts) or 1.0) for c in counts)
    mean_q = float(np.mean([r["mean_queue_len"] for r in runs]))
    q_idx = min(21, int(round(mean_q)))
    v_tbl = solve_3action_mdp_shadow_prices(
        omega, cb, p_e_emp, cap, di, 0.85, c_ask, 2.0, 10.0, -10.0, 25,
        q_max=22, horizon_cap=25, use_self_signal=True, policy_mode="tri_voi",
    )
    dv_starve = float(max(0.0, v_tbl[1 % di][q_idx] - v_tbl[1 % di][q_idx + 1]))
    u_def_real = p_e_emp * 10.0 + (1.0 - p_e_emp) * (-10.0) - 2.0 - 0.85 * mean_q
    eta_star = (u_fp - u_def_real + dv_starve) / (u_fp - u_tp)
    return {
        "flagged_n": len(flagged),
        "eta_ovr": round(eta_ovr, 4),
        "eta_star": round(float(eta_star), 4),
        "margin": round(float(eta_ovr - eta_star), 4),
        "mean_q": round(mean_q, 3),
        "dv_starve": round(dv_starve, 3),
        "predicts_mdp_wins": bool(eta_ovr >= eta_star),
    }


def run_b2_prop5b_audit_and_intervention() -> Dict[str, Any]:
    # 1. All 14 unique suites at Cap=1/3, c_ask in {1.5, 3.0}
    ds_pt_c, ds_pt_t = _load_traj("public_tri__deepseek")
    ds_mh_c, ds_mh_t = _load_traj("mediq_holdout__deepseek")
    ds_mtd_c, ds_mtd_t = _load_traj("mediq_test_disjoint__deepseek")
    ds_cn_c, ds_cn_t = _load_traj("contractnli_triage__deepseek")

    real_map = {
        "public_tri__qwen35": (_real_spec_maps(ds_pt_c), _real_spec_maps(ds_pt_t)),
        "mediq_holdout__qwen35": (_real_spec_maps(ds_mh_c), _real_spec_maps(ds_mh_t)),
        "mediq_test_disjoint__qwen35": (_real_spec_maps(ds_mtd_c), _real_spec_maps(ds_mtd_t)),
        "contractnli_triage__qwen35": (_real_spec_maps(ds_cn_c), _real_spec_maps(ds_cn_t)),
    }

    suites_14 = [
        ("v1-Clean / Q3.5", "v1_clean__qwen35"),
        ("v1-Noisy / Q3.5", "v1_noisy__qwen35"),
        ("v2 / Q3.5", "v2__qwen35"),
        ("v2 / DS", "v2__deepseek"),
        ("v2 / Hy4", "v2__hy4"),
        ("Public-Tri / Q3.5->DS", "public_tri__qwen35"),
        ("Public-Tri / DS", "public_tri__deepseek"),
        ("v3 / Q3.5", "v3__qwen35"),
        ("v3 / DS", "v3__deepseek"),
        ("MediQ-Holdout / Q3.5->DS", "mediq_holdout__qwen35"),
        ("MediQ-Disjoint / Q3.5->DS", "mediq_test_disjoint__qwen35"),
        ("MediQ-Disjoint / DS", "mediq_test_disjoint__deepseek"),
        ("ContractNLI / Q3.5->DS", "contractnli_triage__qwen35"),
        ("ContractNLI / DS", "contractnli_triage__deepseek"),
    ]

    all_cells = []
    for label, slug in suites_14:
        cp, tp = _load_traj(slug)
        cb = HeldOutCalibrator(cp, zero_oracle=True)
        if slug in real_map:
            (rok_cal, _), (rok_test, rgr_test) = real_map[slug]
        else:
            rok_cal, rok_test, rgr_test = None, None, None

        for c_ask in (1.5, 3.0):
            mdp_res = _sim_avg("Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=1, di=3, c_ask=c_ask, real_ok=rok_test, real_ok_uncl=rgr_test)
            jg_res = _sim_avg("Joint-Greedy+MDP (2C-Self)", tp, cb, cp, cap=1, di=3, c_ask=c_ask, real_ok=rok_test, real_ok_uncl=rgr_test)
            delta = round(mdp_res["mean_utility"] - jg_res["mean_utility"], 3)

            # Post-hoc diagnostic on test
            posthoc = _prop5b_eval_split(tp, cb, mdp_res["runs"], cap=1, di=3, c_ask=c_ask, real_ok=rok_test, use_cal_empirical_prec=False)
            # Zero-leakage out-of-sample prediction from cal_probed only
            cal_sim = _sim_avg("Tri-VoI-MDP (Deploy-Self)", cp, cb, cp, cap=1, di=3, c_ask=c_ask, real_ok=rok_cal, n_seeds=3)
            cal_pred = _prop5b_eval_split(cp, cb, cal_sim["runs"], cap=1, di=3, c_ask=c_ask, real_ok=rok_cal, use_cal_empirical_prec=True)

            actual_win = bool(delta >= 0.0)
            active = bool(mdp_res["flagged_n"] >= 3 and abs(delta) >= 0.01)
            all_cells.append({
                "suite": label,
                "c_ask": c_ask,
                "mdp_util": mdp_res["mean_utility"],
                "jg_util": jg_res["mean_utility"],
                "delta": delta,
                "actual_mdp_wins": actual_win,
                "test_flagged_n": mdp_res["flagged_n"],
                "active_cell": active,
                "posthoc": posthoc,
                "cal_pred": cal_pred,
                "posthoc_match": bool(posthoc["predicts_mdp_wins"] == actual_win),
                "cal_oos_match": bool(cal_pred["predicts_mdp_wins"] == actual_win),
            })

    active_cells = [c for c in all_cells if c["active_cell"]]
    n_pos = sum(1 for c in all_cells if c["actual_mdp_wins"])
    n_neg = len(all_cells) - n_pos
    cal_tp = sum(1 for c in all_cells if c["cal_pred"]["predicts_mdp_wins"] and c["actual_mdp_wins"])
    cal_tn = sum(1 for c in all_cells if (not c["cal_pred"]["predicts_mdp_wins"]) and (not c["actual_mdp_wins"]))
    cal_fp = sum(1 for c in all_cells if c["cal_pred"]["predicts_mdp_wins"] and (not c["actual_mdp_wins"]))
    cal_fn = sum(1 for c in all_cells if (not c["cal_pred"]["predicts_mdp_wins"]) and c["actual_mdp_wins"])
    ph_tp = sum(1 for c in all_cells if c["posthoc"]["predicts_mdp_wins"] and c["actual_mdp_wins"])
    ph_tn = sum(1 for c in all_cells if (not c["posthoc"]["predicts_mdp_wins"]) and (not c["actual_mdp_wins"]))
    ph_fp = sum(1 for c in all_cells if c["posthoc"]["predicts_mdp_wins"] and (not c["actual_mdp_wins"]))
    ph_fn = sum(1 for c in all_cells if (not c["posthoc"]["predicts_mdp_wins"]) and c["actual_mdp_wins"])
    cal_flags = [c["cal_pred"]["flagged_n"] for c in all_cells]

    audit_summary = {
        "total_28_cells_posthoc_acc": f"{sum(c['posthoc_match'] for c in all_cells)}/{len(all_cells)}",
        "total_28_cells_cal_oos_acc": f"{sum(c['cal_oos_match'] for c in all_cells)}/{len(all_cells)}",
        "ground_truth_wins_vs_losses": {"mdp_wins": n_pos, "jg_wins": n_neg, "majority_baseline_acc": round(max(n_pos, n_neg) / len(all_cells), 4)},
        "cal_oos_confusion": {"TP": cal_tp, "TN": cal_tn, "FP": cal_fp, "FN": cal_fn, "balanced_acc": round(0.5 * (cal_tp / n_pos + cal_tn / n_neg), 4)},
        "posthoc_confusion": {"TP": ph_tp, "TN": ph_tn, "FP": ph_fp, "FN": ph_fn, "balanced_acc": round(0.5 * (ph_tp / n_pos + ph_tn / n_neg), 4)},
        "cal_flagged_n_range": [int(min(cal_flags)), int(max(cal_flags))],
        "active_cells_n": len(active_cells),
        "active_posthoc_match": f"{sum(c['posthoc_match'] for c in active_cells)}/{len(active_cells)}",
        "active_cal_oos_match": f"{sum(c['cal_oos_match'] for c in active_cells)}/{len(active_cells)}",
        "active_actual_mdp_wins": sum(1 for c in active_cells if c["actual_mdp_wins"]),
        "active_actual_jg_wins": sum(1 for c in active_cells if not c["actual_mdp_wins"]),
        "cal_oos_mismatches": [
            {
                "suite": c["suite"],
                "c_ask": c["c_ask"],
                "delta": c["delta"],
                "cal_eta": c["cal_pred"]["eta_ovr"],
                "cal_eta_star": c["cal_pred"]["eta_star"],
                "cal_flagged_n": c["cal_pred"]["flagged_n"],
                "test_eta": c["posthoc"]["eta_ovr"],
                "test_eta_star": c["posthoc"]["eta_star"],
            }
            for c in active_cells if not c["cal_oos_match"]
        ],
        "posthoc_mismatches": [
            {
                "suite": c["suite"],
                "c_ask": c["c_ask"],
                "delta": c["delta"],
                "test_eta": c["posthoc"]["eta_ovr"],
                "test_eta_star": c["posthoc"]["eta_star"],
            }
            for c in active_cells if not c["posthoc_match"]
        ],
    }

    # 2. Controlled FPR Intervention Sweep on ContractNLI (Cap=1/3 & Cap=2) + v1-Clean (Cap=1/3)
    fpr_levels = [0.00, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70]
    sweep_configs = [
        ("ContractNLI (Q3.5->DS, Cap=1/3)", "contractnli_triage__qwen35", 1, 3, ds_cn_t),
        ("ContractNLI (Q3.5->DS, Cap=2)", "contractnli_triage__qwen35", 2, 2, ds_cn_t),
        ("v1-Clean (Q3.5, Cap=1/3)", "v1_clean__qwen35", 1, 3, None),
    ]
    # Build in-memory instrumented runner exposing queue_trace + counterfactual runner disabling Stage-2 DEFER on flagged items ONLY
    src_s = inspect.getsource(ctrl.simulate_stream)
    qtrace_anchor = '"mean_queue_len": float(np.mean(queue_trace)),'
    qtrace_patch = '"mean_queue_len": float(np.mean(queue_trace)), "queue_trace": queue_trace,'
    old_ovr_branch = 'elif rec["post_ovr_conf"]:'
    new_ovr_branch = 'elif False and rec["post_ovr_conf"]:'
    if qtrace_anchor not in src_s or old_ovr_branch not in src_s:
        raise RuntimeError("Could not locate anchors in controller.simulate_stream")
    ns_q = dict(ctrl.__dict__)
    exec(src_s.replace(qtrace_anchor, qtrace_patch, 1), ns_q)
    sim_with_qt = ns_q["simulate_stream"]

    ns_s2off = dict(ctrl.__dict__)
    exec(src_s.replace(old_ovr_branch, new_ovr_branch, 1), ns_s2off)
    sim_s2_off = ns_s2off["simulate_stream"]

    intervention_curves: Dict[str, Any] = {}
    for cfg_name, slug, cap, di, ds_recs in sweep_configs:
        cp, tp = _load_traj(slug)
        cb = HeldOutCalibrator(cp, zero_oracle=True)
        rok, rgr = _real_spec_maps(ds_recs) if ds_recs is not None else (None, None)
        omega_c = tuple(
            sum(1.0 for r in cp if (2 if r["obs_missing"] else 0) + (1 if r["obs_pot_ovr"] else 0) == idx) / len(cp)
            for idx in range(4)
        )
        p_e_emp = 0.76
        if rok is not None:
            ovr_qids = [r["item"]["qid"] for r in tp if r["item"]["qid"] in rok and (r["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate") or bool(r["item"].get("require_defer_for_ok", False)))]
            p_e_emp = float(np.mean([1.0 if rok[q] else 0.0 for q in ovr_qids])) if ovr_qids else 0.85
        v_full_s2 = solve_3action_mdp_shadow_prices(omega_c, cb, p_e_emp, cap, di, 0.85, 1.5, 2.0, 10.0, -10.0, 25, q_max=22, horizon_cap=25, use_self_signal=True, policy_mode="tri_voi", return_all_horizons=True)
        curve = []
        for fpr in fpr_levels:
            mdp_u, jg_u, s2off_u, etas, estars, q3d, mqs = [], [], [], [], [], [], []
            local_eta_stars_all: List[float] = []
            local_net_gains_all: List[float] = []
            n_inj = 5
            for s in range(n_inj):
                rng = random.Random(9000 + s * 100 + int(round(fpr * 100)))
                tp_mod = copy.deepcopy(tp)
                for r in tp_mod:
                    it = r["item"]
                    is_ovr = (it["quadrant"] in ("Q3_clear_hard", "Q4_escalate")) or bool(it.get("require_defer_for_ok", False))
                    if r["obs_missing"] and (not bool(r.get("post_missing", False))) and (not is_ovr):
                        if rng.random() < fpr:
                            r["post_ovr_conf"] = True
                rm = _sim_avg("Tri-VoI-MDP (Deploy-Self)", tp_mod, cb, cp, cap=cap, di=di, c_ask=1.5, real_ok=rok, real_ok_uncl=rgr, n_seeds=1, sim_fn=sim_with_qt)
                rj = _sim_avg("Joint-Greedy+MDP (2C-Self)", tp_mod, cb, cp, cap=cap, di=di, c_ask=1.5, real_ok=rok, real_ok_uncl=rgr, n_seeds=1)
                r_off = _sim_avg("Tri-VoI-MDP (Deploy-Self)", tp_mod, cb, cp, cap=cap, di=di, c_ask=1.5, real_ok=rok, real_ok_uncl=rgr, n_seeds=1, sim_fn=sim_s2_off)
                ev = _prop5b_eval_split(tp_mod, cb, rm["runs"], cap=cap, di=di, c_ask=1.5, real_ok=rok, use_cal_empirical_prec=False)
                # Compute realized-queue local threshold eta*(q_t) over queue trace of flagged post_ovr_conf items
                run0 = rm["runs"][0]
                q_trace = run0["queue_trace"]
                n_items = len(tp_mod)
                for t_idx, rec in enumerate(tp_mod):
                    if rec["obs_missing"] and bool(str(rec.get("clarify_q", "")).strip()) and (not bool(rec.get("post_missing", False))) and bool(rec["post_ovr_conf"]):
                        qt = int(round(q_trace[t_idx]))
                        rem_h = min(25, max(0, n_items - 1 - t_idx))
                        next_ph = (t_idx + 1) % di
                        vt = v_full_s2[rem_h][next_ph]
                        idx_q = min(21, qt)
                        dv_t = float(max(0.0, vt[idx_q] - vt[idx_q + 1]))
                        is_ovr_t = (rec["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate")) or bool(rec["item"].get("require_defer_for_ok", False))
                        u_act_t = 10.0 if _is_self_act_correct(rec["item"], rec["post_ans"]) else -10.0
                        u_def_t = p_e_emp * 10.0 + (1.0 - p_e_emp) * (-10.0) - 2.0 - 0.85 * qt
                        local_net_gains_all.append((u_def_t - dv_t) - u_act_t)
                        # Realized state eta*(q_t) using split u_tp, u_fp
                        tp_u_s = [10.0 if _is_self_act_correct(x["item"], x["post_ans"]) else -10.0 for x in tp_mod if x["obs_missing"] and (not bool(x.get("post_missing", False))) and x["post_ovr_conf"] and ((x["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate")) or bool(x["item"].get("require_defer_for_ok", False)))]
                        fp_u_s = [10.0 if _is_self_act_correct(x["item"], x["post_ans"]) else -10.0 for x in tp_mod if x["obs_missing"] and (not bool(x.get("post_missing", False))) and x["post_ovr_conf"] and not ((x["item"]["quadrant"] in ("Q3_clear_hard", "Q4_escalate")) or bool(x["item"].get("require_defer_for_ok", False)))]
                        if tp_u_s and fp_u_s and np.mean(fp_u_s) > np.mean(tp_u_s) + 1e-6:
                            local_eta_stars_all.append((float(np.mean(fp_u_s)) - u_def_t + dv_t) / (float(np.mean(fp_u_s)) - float(np.mean(tp_u_s))))

                mdp_u.append(rm["mean_utility"])
                jg_u.append(rj["mean_utility"])
                s2off_u.append(r_off["mean_utility"])
                etas.append(ev["eta_ovr"])
                estars.append(ev["eta_star"])
                q3d.append(rm["q3_defer_pct"] or 0.0)
                mqs.append(rm["mean_queue_len"])
            du = float(np.mean(mdp_u) - np.mean(jg_u))
            du_s2switch = float(np.mean(mdp_u) - np.mean(s2off_u))
            mean_eta = float(np.mean(etas))
            mean_estar = float(np.mean(estars))
            local_eta_mean = float(np.mean(local_eta_stars_all)) if local_eta_stars_all else mean_estar
            curve.append({
                "injected_fpr": fpr,
                "mdp_util": round(float(np.mean(mdp_u)), 3),
                "jg_util": round(float(np.mean(jg_u)), 3),
                "s2off_util": round(float(np.mean(s2off_u)), 3),
                "delta_u": round(du, 3),
                "delta_u_stage2_switch": round(du_s2switch, 3),
                "local_s2_mean_net_gain": round(float(np.mean(local_net_gains_all)), 3) if local_net_gains_all else None,
                "realized_eta_ovr": round(mean_eta, 4),
                "theo_eta_star": round(mean_estar, 4),
                "local_eta_star_mean": round(local_eta_mean, 4),
                "local_eta_star_range": [round(float(min(local_eta_stars_all)), 3), round(float(max(local_eta_stars_all)), 3)] if local_eta_stars_all else None,
                "q3_defer_pct": round(float(np.mean(q3d)), 2),
                "mean_q": round(float(np.mean(mqs)), 3),
                "sign_match": bool((mean_eta >= mean_estar) == (du >= 0.0)),
                "local_switch_sign_match": bool((mean_eta >= local_eta_mean) == (du_s2switch >= 0.0)),
            })
        intervention_curves[cfg_name] = curve

    return {
        "all_28_cells": all_cells,
        "audit_summary": audit_summary,
        "intervention_curves": intervention_curves,
    }


# ---------------------------------------------------------------------------
# B3: Delayed Feedback Robustness & Physical Queueing Metrics Audit
# ---------------------------------------------------------------------------


def run_b3_delayed_feedback_and_queue_metrics() -> Dict[str, Any]:
    suite_defs = [
        ("v1-Clean (Q3.5)", "v1_clean__qwen35", None, None),
        ("v2 (DeepSeek)", "v2__deepseek", None, None),
    ]
    _, ds_mtd_t = _load_traj("mediq_test_disjoint__deepseek")
    ds_mtd_post, ds_mtd_gr = _real_spec_maps(ds_mtd_t)
    _, ds_cn_t = _load_traj("contractnli_triage__deepseek")
    ds_cn_post, ds_cn_gr = _real_spec_maps(ds_cn_t)
    suite_defs.extend([
        ("MediQ-Test-Disjoint (Q3.5->DS)", "mediq_test_disjoint__qwen35", ds_mtd_post, ds_mtd_gr),
        ("ContractNLI-Triage (Q3.5->DS)", "contractnli_triage__qwen35", ds_cn_post, ds_cn_gr),
    ])

    delay_rows = []
    queue_rows = []
    kl_sensitivity = []
    methods_q = [
        ("KL-PBD+ (Warm, 2C)", "KL-PBD+ (Warm, 2C)"),
        ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)"),
        ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)"),
        ("5C-SC+Naor", "Tri-VoI-L2D"),
        ("CoVoI (Immediate FB)", "Tri-VoI-MDP (Deploy-Self)"),
    ]

    for s_lbl, slug, rok, rgr in suite_defs:
        cp, tp = _load_traj(slug)
        cb = HeldOutCalibrator(cp, zero_oracle=True)
        for reg_lbl, cap, di in (("Cap=2/2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)):
            imm = _sim_avg("Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=cap, di=di, c_ask=1.5, delayed_feedback=False, real_ok=rok, real_ok_uncl=rgr)
            dly = _sim_avg("Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=cap, di=di, c_ask=1.5, delayed_feedback=True, real_ok=rok, real_ok_uncl=rgr)
            ex_dly = _sim_avg("Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=cap, di=di, c_ask=1.5, delayed_feedback=True, real_ok=rok, real_ok_uncl=rgr, sim_fn=EXACT_DRAIN_SIM)
            kl_rate = _sim_avg("KL-PBD+ (Warm, 2C)", tp, cb, cp, cap=cap, di=di, c_ask=1.5, delayed_feedback=False, real_ok=rok, real_ok_uncl=rgr)
            kl_exact = _sim_avg("KL-PBD+ (Warm, 2C)", tp, cb, cp, cap=cap, di=di, c_ask=1.5, delayed_feedback=False, real_ok=rok, real_ok_uncl=rgr, sim_fn=EXACT_DRAIN_SIM)
            kl_sensitivity.append({
                "suite": s_lbl,
                "regime": reg_lbl,
                "kl_rate_util": kl_rate["mean_utility"],
                "kl_exact_util": kl_exact["mean_utility"],
                "diff": round(kl_exact["mean_utility"] - kl_rate["mean_utility"], 3),
            })
            delay_rows.append({
                "suite": s_lbl,
                "regime": reg_lbl,
                "imm_util": imm["mean_utility"],
                "dly_util": dly["mean_utility"],
                "exact_dly_util": ex_dly["mean_utility"],
                "delta": round(dly["mean_utility"] - imm["mean_utility"], 3),
                "exact_delta": round(ex_dly["mean_utility"] - imm["mean_utility"], 3),
                "exact_vs_rate_diff": round(ex_dly["mean_utility"] - dly["mean_utility"], 3),
                "imm_q": imm["mean_queue_len"],
                "dly_q": dly["mean_queue_len"],
                "exact_dly_q": ex_dly["mean_queue_len"],
                "imm_miss_pct": imm["mandatory_miss_pct"],
                "dly_miss_pct": dly["mandatory_miss_pct"],
                "exact_dly_miss_pct": ex_dly["mandatory_miss_pct"],
            })

            if reg_lbl == "Cap=1/3, c=1.5":
                for m_disp, m_id in methods_q:
                    res = _sim_avg(m_id, tp, cb, cp, cap=cap, di=di, c_ask=1.5, delayed_feedback=False, real_ok=rok, real_ok_uncl=rgr)
                    queue_rows.append({
                        "suite": s_lbl,
                        "method": m_disp,
                        **_strip_runs(res),
                    })
                queue_rows.append({
                    "suite": s_lbl,
                    "method": "CoVoI (Rate-Approx Dly)",
                    **_strip_runs(dly),
                })
                queue_rows.append({
                    "suite": s_lbl,
                    "method": "CoVoI (Exact-Drain Dly)",
                    **_strip_runs(ex_dly),
                })

    return {
        "delayed_feedback_comparison": delay_rows,
        "physical_queue_metrics_cap1_3": queue_rows,
        "kl_pbd_exact_delay_sensitivity": kl_sensitivity,
    }


def run_theory_fig2_verification() -> Dict[str, Any]:
    """Verify Fig 2(a) matched-parameter 200-seed MC, Fig 2(b) full saturation q=0..46, and Theorem 2 grid step."""
    cp, _ = _load_traj("v1_clean__qwen35")
    calib = HeldOutCalibrator(cp)
    tv = json.loads((RESULTS_DIR / "theory" / "theory_verification.json").read_text(encoding="utf-8"))
    t1 = tv["theorem_1"]

    r_ok, r_err, gamma, c_ask, c_def, p_e = 10.0, -10.0, 0.85, 1.5, 2.0, 0.75
    p_act = calib.get_p_act(True, True, True)
    u_act = p_act * r_ok + (1.0 - p_act) * r_err
    p_clear = calib.p_post_clear
    u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err
    p_ovr = calib.p_post_ovr
    u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err
    p_res_c, p_ovra_c, p_no_c = calib.get_post_ask_probs(True, True)
    u_def_0 = p_e * r_ok + (1.0 - p_e) * r_err - c_def

    rng = random.Random(2027)
    n_seeds, n_draws = 200, 1000
    q_int = list(range(15))
    matched_mc_mean, matched_mc_se = [], []
    for q in q_int:
        u_def_q = u_def_0 - gamma * float(q)
        base_is_def = u_def_q > u_act
        clear_is_def = u_def_q > u_clear
        ovr_is_def = u_def_q > u_ovr
        no_is_def = u_def_q > u_act
        seed_means = []
        for _ in range(n_seeds):
            tot = 0.0
            for _ in range(n_draws):
                # Baseline payoff
                if base_is_def:
                    u_base = (r_ok if rng.random() < p_e else r_err) - c_def - gamma * float(q)
                else:
                    u_base = r_ok if rng.random() < p_act else r_err
                # Branch draw from identical (p_res_c, p_ovra_c, p_no_c)
                z = rng.random()
                if z < p_res_c:
                    u_s2 = ((r_ok if rng.random() < p_e else r_err) - c_def - gamma * float(q)) if clear_is_def else (r_ok if rng.random() < p_clear else r_err)
                elif z < p_res_c + p_ovra_c:
                    u_s2 = ((r_ok if rng.random() < p_e else r_err) - c_def - gamma * float(q)) if ovr_is_def else (r_ok if rng.random() < p_ovr else r_err)
                else:
                    u_s2 = ((r_ok if rng.random() < p_e else r_err) - c_def - gamma * float(q)) if no_is_def else (r_ok if rng.random() < p_act else r_err)
                tot += (u_s2 - c_ask) - u_base
            seed_means.append(tot / n_draws)
        arr = np.asarray(seed_means, dtype=float)
        matched_mc_mean.append(round(float(np.mean(arr)), 4))
        matched_mc_se.append(round(float(np.std(arr, ddof=1) / math.sqrt(n_seeds)), 4))

    errs = [abs(a - b) for a, b in zip(t1["evoi_cal_std"], matched_mc_mean)]
    # Slopes of empirical real Q4 mean vs Prop 1 calibrated slopes
    mc_emp = np.asarray(t1["mc_mean_int"], dtype=float)
    q_arr = np.asarray(q_int, dtype=float)
    emp_s1 = float(np.polyfit(q_arr[:6], mc_emp[:6], 1)[0])
    emp_s2 = float(np.polyfit(q_arr[6:13], mc_emp[6:13], 1)[0])

    # Fig 2(b) full saturation curve q=0..46
    V25 = solve_3action_mdp_shadow_prices(
        (0.25, 0.25, 0.25, 0.25), calib, 0.90, 2, 2, 0.85, 1.5, 2.0, 10.0, -10.0,
        25, q_max=70, horizon_cap=25,
    )
    sh_q0_46 = [round(float(V25[1][q] - V25[1][q + 1]), 4) for q in range(47)]
    first_zero_q = next((q for q, v in enumerate(sh_q0_46) if abs(v) < 1e-9), None)

    # Check Theorem 2 discrete monotonicity across grid of (cap, di, p_e, H)
    min_step = 999.0
    worst_cfg = None
    for cap_g, di_g in ((2, 2), (1, 3), (1, 1), (1, 4), (2, 3), (3, 2)):
        for pe_g in (0.55, 0.70, 0.85, 0.95):
            for h_g in (2, 4, 10, 25):
                Vg = solve_3action_mdp_shadow_prices((0.25, 0.25, 0.25, 0.25), calib, pe_g, cap_g, di_g, 0.85, 1.5, 2.0, 10.0, -10.0, h_g, q_max=70, horizon_cap=h_g)
                for ph in range(di_g):
                    shg = [Vg[ph][q] - Vg[ph][q + 1] for q in range(69)]
                    for q in range(68):
                        step_v = 0.85 + (shg[q + 1] - shg[q])
                        if step_v < min_step:
                            min_step = step_v
                            worst_cfg = [cap_g, di_g, pe_g, h_g, ph, q]

    return {
        "q_int": q_int,
        "evoi_cal_std": t1["evoi_cal_std"],
        "evoi_cal_rework": t1["evoi_cal_rework"],
        "matched_mc_mean": matched_mc_mean,
        "matched_mc_se": matched_mc_se,
        "matched_mc_mae": round(float(np.mean(errs)), 4),
        "matched_mc_max_err": round(float(max(errs)), 4),
        "cor1_max_err_neg": t1["corollary_1_full_domain"]["negative_q1_rw"]["max_abs_err"],
        "cor1_max_err_pos": t1["corollary_1_full_domain"]["positive_q1_rw"]["max_abs_err"],
        "real_q4_emp_slope_r1": round(emp_s1, 4),
        "real_q4_emp_slope_r2": round(emp_s2, 4),
        "shadow_phase1_q0_to_q46": sh_q0_46,
        "first_zero_q": first_zero_q,
        "q_max_4branch": tv["theorem_4"]["q_max_4branch_thresh"],
        "eff_drain_bound": round(tv["theorem_4"]["q_max_4branch_thresh"] + 12 * 2, 2),
        "thm1_sufficient_bound": round(tv["theorem_4"]["q_max_4branch_thresh"] + 24 * 2, 2),
        "thm2_grid_min_total_cost_step": round(float(min_step), 4),
        "thm2_grid_worst_cfg": worst_cfg,
    }


def main() -> None:
    b1 = run_b1_2x2_disentanglement()
    b1m = run_b1_merged_robustness()
    b2 = run_b2_prop5b_audit_and_intervention()
    b3 = run_b3_delayed_feedback_and_queue_metrics()
    th = run_theory_fig2_verification()

    out = {
        "b1_2x2_disentanglement": b1,
        "b1_merged_robustness": b1m,
        "b2_prop5b_audit_and_intervention": b2,
        "b3_delayed_and_queue": b3,
        "theory_fig2_verification": th,
    }
    (OUT_DIR / "paper_hardening_offline.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# Zero-API Offline Hardening Results (B1, B1-Merged, B2, B3, Fig2)\n"]
    md.append("## B1: 2x2 Uncertainty Disentanglement x Pricing (4 Suites)")
    for reg, s in b1["summary"].items():
        if reg == "Overall_8_Cell_Mean":
            md.append(f"- **Overall 8-Cell Mean**: {s}")
        else:
            md.append(f"- **{reg}**: 1D-SC+Naor={s['1D-SC (4C) + Naor']:.3f}, 1D-Merged+Naor={s['1D-Merged (2C) + Naor']:.3f}, 1D-Merged+MDP={s['1D-Merged (2C) + MDP']:.3f}, 2D+Naor={s['2D-Disentangled (2C) + Naor']:.3f}, CoVoI(2D+MDP)={s['2D-Disentangled (2C) + MDP']:.3f}")

    md.append("\n## B1-Merged: 5-Policy Robustness Comparison (incl. 1D-Merged+MDP)")
    md.append(f"- 24-cell: {b1m['summary_24_cells_5pool']}")
    md.append(f"- 24-cell Cap=2/2 means: {b1m['summary_24_cap2_mean']} | Cap=1/3 means: {b1m['summary_24_cap13_mean']}")
    md.append(f"- 96-cell: {b1m['summary_96_cells_5pool']}")
    md.append(f"- ContractNLI Protocol I (8 cells): {b1m['contractnli_8cell_5pool']['Protocol_I']['summary_5pool']}")
    md.append(f"- ContractNLI Protocol III (8 cells): {b1m['contractnli_8cell_5pool']['Protocol_III']['summary_5pool']}")

    md.append("\n## B2: All-14-Suite (28 Cells) Theorem 2 Audit")
    md.append(f"- Summary: {b2['audit_summary']}")
    md.append("### Controlled FPR Intervention (ContractNLI Cap=1/3 vs Cap=2/2 & Local Stage-2 Switch)")
    for k, cv in b2["intervention_curves"].items():
        md.append(f"- **{k}**: " + ", ".join(f"FPR={r['injected_fpr']:.2f}: eta={r['realized_eta_ovr']:.3f} vs eta*={r['theo_eta_star']:.3f} (loc={r['local_eta_star_mean']:.3f}) -> dU_JG={r['delta_u']:+.3f}, dU_S2sw={r['delta_u_stage2_switch']:+.3f}, locS2={r['local_s2_mean_net_gain']}" for r in cv))

    md.append("\n## B3: Delayed Feedback (Immediate vs Rate-Approx vs Exact Periodic-Drain)")
    for r in b3["delayed_feedback_comparison"]:
        md.append(f"- {r['suite']} ({r['regime']}): imm={r['imm_util']:.3f}, rate_dly={r['dly_util']:.3f}, exact_dly={r['exact_dly_util']:.3f} (exact-rate={r['exact_vs_rate_diff']:+.3f})")
    md.append(f"- KL-PBD+ exact-drain sensitivity: {b3['kl_pbd_exact_delay_sensitivity']}")

    md.append("\n## Theory Fig 2 & Theorem 2 Grid Audit")
    md.append(f"- Fig 2(a) matched MC: MAE={th['matched_mc_mae']}, MaxErr={th['matched_mc_max_err']}, Cor1={th['cor1_max_err_neg']:.2e}/{th['cor1_max_err_pos']:.2e}")
    md.append(f"- Fig 2(b) saturation: first_zero_q={th['first_zero_q']}, Q_max_4branch={th['q_max_4branch']}, eff_bound={th['eff_drain_bound']}, thm1_bound={th['thm1_sufficient_bound']}")
    md.append(f"- Theorem 2 discrete grid min(gamma + dV(q+1) - dV(q)): {th['thm2_grid_min_total_cost_step']}")

    (OUT_DIR / "paper_hardening_offline.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
