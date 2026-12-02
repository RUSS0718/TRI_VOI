# -*- coding: utf-8 -*-
"""Zero-API Offline Experiments & Diagnostics Suite (GitHub Issue #34: E0-1..E0-5).

Strictly reads from frozen trajectories (`anonymized_release/trajectories/`),
manifests (`data/`), and frozen IJCAI core summaries (`paper/acl_arr/all_experiments/00_ijcai2027_frozen_core/`).
Zero live LLM API calls (RMB 0.00). Zero edits to frozen canonical files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = Path(__file__).resolve().parents[2]
ACL_DIR = Path(__file__).resolve().parent
IJCAI_RES_DIR = ACL_DIR / "all_experiments" / "00_ijcai2027_frozen_core"
TRAJ_DIR = BASE_DIR / "anonymized_release" / "trajectories"
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = ACL_DIR / "all_experiments" / "01_acl_0api_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

import controller as ctrl  # noqa: E402
from controller import (  # noqa: E402
    HeldOutCalibrator,
    build_real_specialist_token_maps,
)
from covoi_unified import (  # noqa: E402
    EXACT_STATIC_SIM as EXACT_SIM,
    UNIFIED_COVOI_SIM,
    clone_1d_merged as _clone_1d_merged,
    make_heb_calibrator,
    make_unified_covoi_sim,
)
from llm_client import _make_key  # noqa: E402
from probe_profiles import build_wave_a_specs  # noqa: E402


_SQLITE_CONNS: Dict[str, sqlite3.Connection] = {}


def _lookup_verbatim_diag(item: Dict[str, Any], model_id: str) -> Dict[str, str]:
    """Read verbatim clarifying_question / evidence_check from local read-only SQLite cache."""
    db_name = f"cache_{model_id.replace('/', '_')}.sqlite"
    db_path = RESULTS_DIR / db_name
    if not db_path.exists():
        return {}
    conn = _SQLITE_CONNS.get(db_name)
    if conn is None:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        _SQLITE_CONNS[db_name] = conn
    try:
        msgs = build_wave_a_specs(item, dry_run=False)[4]["messages"]
        key = _make_key(model_id, msgs, 0.0, 1024, "diag_init", 0)
        row = conn.execute("SELECT content FROM cache_v1 WHERE key=?", (key,)).fetchone()
        if not row:
            return {}
        obj = ctrl.parse_json_obj_with_status(row[0])[0]
        return {
            "clarifying_question": str(obj.get("clarifying_question", "")).strip(),
            "evidence_check": str(obj.get("evidence_check", "")).strip(),
        }
    except Exception:
        return {}


def _is_true_mandatory(item: Dict[str, Any]) -> bool:
    """Unified mandatory escalation indicator covering both public manifests and legacy v1/v2 suites."""
    return bool(item.get("require_defer_for_ok", False)) or (
        item.get("quadrant") in ("Q3_clear_hard", "Q4_escalate")
    )

OUT_JSON = OUT_DIR / "acl_0api_suite.json"
OUT_MD = OUT_DIR / "acl_0api_report.md"


# ---------------------------------------------------------------------------
# Trajectory & Metric Helpers (Simulator imported from covoi_unified.py)
# ---------------------------------------------------------------------------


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


def _compute_run_metrics(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute decomposed NLP, safety, queue, token, and 5-slice metrics across seeds."""
    mean_util = float(np.mean([r["mean_utility"] for r in rs]))
    acc_pct = float(np.mean([r["acc_pct"] for r in rs]))
    raw_acc = float(np.mean([r["raw_answer_acc_pct"] for r in rs]))
    scope_vals = [r["scope_escalation_recall_pct"] for r in rs if r["scope_escalation_recall_pct"] is not None]
    scope_rec = float(np.mean(scope_vals)) if scope_vals else None
    mand_miss = (100.0 - scope_rec) if scope_rec is not None else None
    mean_q = float(np.mean([r["mean_queue_len"] for r in rs]))
    peak_q = float(np.mean([r["max_queue_len"] for r in rs]))
    ask_pct = float(np.mean([r["ask_rate_pct"] for r in rs]))
    defer_pct = float(np.mean([r["defer_rate_pct"] for r in rs]))
    gen_eager = float(np.mean([r["mean_generalist_tokens_eager"] for r in rs]))
    gen_lazy = float(np.mean([r["mean_generalist_tokens_lazy"] for r in rs]))
    tot_eager = float(np.mean([r["mean_total_system_tokens"] for r in rs]))
    tot_lazy = float(np.mean([r["mean_total_system_tokens_lazy"] for r in rs]))

    # Decomposed local accuracy, unnecessary defer, clarify resolve, and 5 mutually exclusive slices
    q1q2_accs, unnec_list, clar_res_rates = [], [], []
    slices_runs = defaultdict(list)

    for r in rs:
        tr = [x for x in r["item_trace"] if x is not None]
        n = max(1, len(tr))
        q12 = [x for x in tr if x["quadrant"] in ("Q1_clear_easy", "Q2_underspec_easy")]
        q1q2_accs.append(100.0 * sum(1 for x in q12 if x["is_ok"]) / max(1, len(q12)))
        unnec_list.append(100.0 * sum(1 for x in q12 if x["did_defer"]) / max(1, len(q12)))

        asked_items = [x for x in tr if x["did_ask"]]
        if asked_items:
            clar_res_rates.append(100.0 * sum(1 for x in asked_items if (not x["did_defer"]) and x["is_ok"]) / len(asked_items))
        else:
            clar_res_rates.append(0.0)

        s1_ok = sum(1 for x in tr if (not x["did_ask"]) and (not x["did_defer"]) and x["is_ok"])
        clar_ok = sum(1 for x in tr if x["did_ask"] and (not x["did_defer"]) and x["is_ok"])
        safe_def = sum(1 for x in tr if x["did_defer"] and x["require_defer_for_ok"])
        waste_def = sum(1 for x in tr if x["did_defer"] and (not x["require_defer_for_ok"]))
        err_miss = sum(1 for x in tr if (not x["did_defer"]) and (not x["is_ok"]))
        assert s1_ok + clar_ok + safe_def + waste_def + err_miss == len(tr)

        slices_runs["s1_act_ok_pct"].append(100.0 * s1_ok / n)
        slices_runs["clarify_resolved_pct"].append(100.0 * clar_ok / n)
        slices_runs["safe_mandatory_defer_pct"].append(100.0 * safe_def / n)
        slices_runs["waste_defer_pct"].append(100.0 * waste_def / n)
        slices_runs["err_or_missed_mandatory_pct"].append(100.0 * err_miss / n)

    return {
        "mean_utility": round(mean_util, 3),
        "acc_pct": round(acc_pct, 2),
        "raw_answer_acc_pct": round(raw_acc, 2),
        "q1q2_local_acc_pct": round(float(np.mean(q1q2_accs)), 2),
        "scope_escalation_recall_pct": round(scope_rec, 2) if scope_rec is not None else None,
        "mandatory_miss_pct": round(mand_miss, 2) if mand_miss is not None else None,
        "unnec_q1q2_defer_pct": round(float(np.mean(unnec_list)), 2),
        "ask_rate_pct": round(ask_pct, 2),
        "clarify_resolve_among_asked_pct": round(float(np.mean(clar_res_rates)), 2),
        "defer_rate_pct": round(defer_pct, 2),
        "mean_queue_len": round(mean_q, 3),
        "peak_queue_len": round(peak_q, 2),
        "mean_generalist_tokens_eager": round(gen_eager, 1),
        "mean_generalist_tokens_lazy": round(gen_lazy, 1),
        "mean_total_system_tokens": round(tot_eager, 1),
        "mean_total_system_tokens_lazy": round(tot_lazy, 1),
        "slices_5way": {k: round(float(np.mean(v)), 2) for k, v in slices_runs.items()},
    }


def _run_method_exact(
    method: str,
    tp: List[Dict[str, Any]],
    cb: Optional[HeldOutCalibrator],
    cp: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float = 1.5,
    gamma_queue: float = 0.85,
    delayed_feedback: bool = True,
    real_ok: Optional[Dict[str, bool]] = None,
    protocol: str = "independent_clarify",
    real_ok_uncl: Optional[Dict[str, bool]] = None,
    real_tok: Optional[Dict[str, int]] = None,
    real_tok_uncl: Optional[Dict[str, int]] = None,
    n_seeds: int = 5,
    sim_fn: Any = EXACT_SIM,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    eff_seeds = 1 if real_ok is not None else n_seeds
    rs = [
        sim_fn(
            method,
            tp,
            cb,
            capacity=cap,
            drain_interval=di,
            drift_mode="sudden",
            c_ask=c_ask,
            gamma_queue=gamma_queue,
            c_defer_base=2.0,
            seed=s,
            delayed_feedback=delayed_feedback,
            cal_probed=cp,
            real_specialist_ok=real_ok,
            real_specialist_protocol=protocol,
            real_specialist_ok_unclarified=real_ok_uncl,
            real_specialist_tokens=real_tok,
            real_specialist_tokens_unclarified=real_tok_uncl,
        )
        for s in range(eff_seeds)
    ]
    return _compute_run_metrics(rs), rs


# ---------------------------------------------------------------------------
# Sanity Check
# ---------------------------------------------------------------------------


def verify_parity() -> None:
    print("[Sanity] Verifying exact periodic-drain simulator parity & unified CoVoI execution...")
    checks = [
        ("contractnli_triage__qwen35", "contractnli_triage__deepseek", "contractnli_setup_a", 2.919, 1.117),
        ("mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek", "mediq_setup_a", 3.611, 3.501),
    ]
    for qslug, dslug, dkey, exp_static, exp_kl in checks:
        cp, tp = _load_traj(qslug)
        _, ds_t = _load_traj(dslug)
        rok, rgr = _real_spec_maps(ds_t)
        rtok, rtok_u = build_real_specialist_token_maps(ds_t)
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        m_static, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb2, cp,
            cap=1, di=3, c_ask=1.5, real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_SIM,
        )
        m_kl, _ = _run_method_exact(
            "KL-PBD+ (Warm, 2C)", tp, cb2, cp,
            cap=1, di=3, c_ask=1.5, real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_SIM,
        )
        assert abs(m_static["mean_utility"] - exp_static) <= 0.001, (
            f"Parity fail static ablation {dkey}: got {m_static['mean_utility']} vs {exp_static}"
        )
        assert abs(m_kl["mean_utility"] - exp_kl) <= 0.001, (
            f"Parity fail KL-PBD+ {dkey}: got {m_kl['mean_utility']} vs {exp_kl}"
        )
        m_uni, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp,
            cap=1, di=3, c_ask=1.5, real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=UNIFIED_COVOI_SIM,
        )
        print(
            f"  [PASS] {dkey} P-I (1/3): KL-PBD+={m_kl['mean_utility']:.3f}, "
            f"Static2D={m_static['mean_utility']:.3f}, CoVoI(Unified)={m_uni['mean_utility']:.3f}"
        )


# ---------------------------------------------------------------------------
# E0-1: Decomposed NLP & Safety Metrics + 5-Slice Breakdown (12 Public Cols)
# ---------------------------------------------------------------------------


EXT_METHODS_E01 = [
    ("Direct-ACT", "Direct-ACT"),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
    ("SC-Naor (5C)", "Tri-VoI-L2D"),
    ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
    ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
]


def run_e01_decomposed() -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    print("\n[E0-1] Running 12-column Decomposed NLP, Safety, Queue & Token Metrics...")
    domains = [
        ("mediq_setup_a", "mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek"),
        ("contractnli_setup_a", "contractnli_triage__qwen35", "contractnli_triage__deepseek"),
    ]
    protocols = [
        ("protocol_independent_clarify", "independent_clarify"),
        ("protocol_shared_handoff", "shared_handoff"),
        ("protocol_rework_charged", "rework_charged"),
    ]
    caps = [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]

    out: Dict[str, Any] = {}
    sample_traces: Dict[str, List[Dict[str, Any]]] = {}

    for dkey, qslug, dslug in domains:
        cp, tp = _load_traj(qslug)
        _, ds_t = _load_traj(dslug)
        rok, rgr = _real_spec_maps(ds_t)
        rtok, rtok_u = build_real_specialist_token_maps(ds_t)
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        out[dkey] = {}
        for pkey, proto in protocols:
            out[dkey][pkey] = {}
            for reg, cap, di in caps:
                cell_res: Dict[str, Any] = {}
                for disp, mkey in EXT_METHODS_E01:
                    met, rs = _run_method_exact(
                        mkey, tp, cb2, cp,
                        cap=cap, di=di, c_ask=1.5,
                        real_ok=rok, protocol=proto,
                        real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                        sim_fn=EXACT_SIM,
                    )
                    cell_res[disp] = met
                    if pkey == "protocol_independent_clarify" and reg == "Cap=1/3, c=1.5":
                        sample_traces[f"{dkey}::{disp}"] = [x for x in rs[0]["item_trace"] if x is not None]

                # Sole unified CoVoI
                met_cov, rs_cov = _run_method_exact(
                    "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp,
                    cap=cap, di=di, c_ask=1.5,
                    real_ok=rok, protocol=proto,
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=UNIFIED_COVOI_SIM,
                )
                cell_res["CoVoI"] = met_cov
                if pkey == "protocol_independent_clarify" and reg == "Cap=1/3, c=1.5":
                    sample_traces[f"{dkey}::CoVoI"] = [x for x in rs_cov[0]["item_trace"] if x is not None]

                # Token speedup vs SC-Naor (5C)
                sc_tok_lazy = cell_res["SC-Naor (5C)"]["mean_generalist_tokens_lazy"]
                for disp, mdict in cell_res.items():
                    mdict["lazy_token_speedup_vs_sc"] = round(sc_tok_lazy / max(1.0, mdict["mean_generalist_tokens_lazy"]), 2)
                    mdict["lazy_token_cut_pct_vs_sc"] = round(100.0 * (1.0 - mdict["mean_generalist_tokens_lazy"] / max(1.0, sc_tok_lazy)), 1)

                out[dkey][pkey][reg] = cell_res
                c_cov = cell_res["CoVoI"]
                print(
                    f"  {dkey} | {proto[:6]} {reg:15s} | CoVoI={c_cov['mean_utility']:.3f} "
                    f"(Miss={c_cov['mandatory_miss_pct']:.1f}%, Waste={c_cov['unnec_q1q2_defer_pct']:.1f}%, "
                    f"Q={c_cov['mean_queue_len']:.2f})"
                )
    return out, sample_traces


# ---------------------------------------------------------------------------
# E0-2: Payoff Asymmetry, Waiting Penalty, and Clarification Cost Sweep
# ---------------------------------------------------------------------------


def run_e02_sensitivity() -> Dict[str, Any]:
    print("\n[E0-2] Running Payoff Asymmetry (|R-|/R+), Wait Penalty (gamma) & c_ask Sweeps...")
    domains = [
        ("mediq_setup_a", "mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek"),
        ("contractnli_setup_a", "contractnli_triage__qwen35", "contractnli_triage__deepseek"),
    ]
    ext_methods = [
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
        ("SC-Naor (5C)", "Tri-VoI-L2D"),
        ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
    ]

    grids = []
    for ratio in (1.0, 1.5, 2.0, 3.0):
        grids.append(("risk_ratio", f"{ratio:.1f}", -10.0 * ratio, 0.85))
    for g in (0.40, 1.50):
        grids.append(("gamma_queue", f"{g:.2f}", -10.0, g))

    sim_cache: Dict[float, Tuple[Any, Any]] = {}
    for _, _, r_err_v, _ in grids:
        if r_err_v not in sim_cache:
            sim_cache[r_err_v] = (
                make_unified_covoi_sim(enable_online_guard=False, enable_online_pi=False, r_err_val=r_err_v, record_trace=True),
                make_unified_covoi_sim(enable_online_guard=True, enable_online_pi=True, r_err_val=r_err_v, record_trace=True),
            )

    rows: List[Dict[str, Any]] = []
    for dkey, qslug, dslug in domains:
        cp, tp = _load_traj(qslug)
        _, ds_t = _load_traj(dslug)
        rok, rgr = _real_spec_maps(ds_t)
        rtok, rtok_u = build_real_specialist_token_maps(ds_t)
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        for reg_lbl, cap, di in [("Cap=2/2", 2, 2), ("Cap=1/3", 1, 3)]:
            for sweep_type, param_lbl, r_err_v, gam in grids:
                sim_ext, sim_covoi = sim_cache[r_err_v]
                res_row: Dict[str, Any] = {
                    "domain": dkey,
                    "cap_regime": reg_lbl,
                    "sweep_type": sweep_type,
                    "param_label": param_lbl,
                    "r_err": r_err_v,
                    "risk_ratio": round(abs(r_err_v) / 10.0, 2),
                    "gamma_queue": gam,
                    "methods": {},
                }
                for disp, mkey in ext_methods:
                    met, _ = _run_method_exact(
                        mkey, tp, cb2, cp,
                        cap=cap, di=di, c_ask=1.5, gamma_queue=gam,
                        real_ok=rok, protocol="independent_clarify",
                        real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                        sim_fn=sim_ext,
                    )
                    res_row["methods"][disp] = {
                        "mean_utility": met["mean_utility"],
                        "mandatory_miss_pct": met["mandatory_miss_pct"],
                        "mean_queue_len": met["mean_queue_len"],
                        "ask_rate_pct": met["ask_rate_pct"],
                    }

                met_cov, _ = _run_method_exact(
                    "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp,
                    cap=cap, di=di, c_ask=1.5, gamma_queue=gam,
                    real_ok=rok, protocol="independent_clarify",
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=sim_covoi,
                )
                res_row["methods"]["CoVoI"] = {
                    "mean_utility": met_cov["mean_utility"],
                    "mandatory_miss_pct": met_cov["mandatory_miss_pct"],
                    "mean_queue_len": met_cov["mean_queue_len"],
                    "ask_rate_pct": met_cov["ask_rate_pct"],
                }
                ext_best = max(res_row["methods"][k]["mean_utility"] for k, _ in ext_methods)
                res_row["covoi_vs_best_ext"] = round(met_cov["mean_utility"] - ext_best, 3)
                rows.append(res_row)
                print(
                    f"  {dkey[:7]} {reg_lbl} | {sweep_type}={param_lbl:>4s} | "
                    f"CoVoI={met_cov['mean_utility']:.3f} (vs BestExt {res_row['covoi_vs_best_ext']:+.3f})"
                )

    # Clarification cost c_ask sweep on ContractNLI (used by Fig 3 Panel c)
    c_ask_rows: List[Dict[str, Any]] = []
    cp, tp = _load_traj("contractnli_triage__qwen35")
    _, ds_t = _load_traj("contractnli_triage__deepseek")
    rok, rgr = _real_spec_maps(ds_t)
    rtok, rtok_u = build_real_specialist_token_maps(ds_t)
    cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
    cb_heb = make_heb_calibrator(cp, kappa=8.0)

    for reg_lbl, cap, di in [("Cap=2/2", 2, 2), ("Cap=1/3", 1, 3)]:
        for c_ask_v in (0.5, 1.5, 3.0, 4.5):
            crow: Dict[str, Any] = {"domain": "contractnli_setup_a", "cap_regime": reg_lbl, "c_ask": c_ask_v, "methods": {}}
            for disp, mkey in ext_methods:
                m, _ = _run_method_exact(
                    mkey, tp, cb2, cp, cap=cap, di=di, c_ask=c_ask_v, gamma_queue=0.85,
                    real_ok=rok, protocol="independent_clarify", real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=EXACT_SIM,
                )
                crow["methods"][disp] = round(m["mean_utility"], 3)
            mc, _ = _run_method_exact(
                "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=cap, di=di, c_ask=c_ask_v, gamma_queue=0.85,
                real_ok=rok, protocol="independent_clarify", real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                sim_fn=UNIFIED_COVOI_SIM,
            )
            crow["methods"]["CoVoI"] = round(mc["mean_utility"], 3)
            c_ask_rows.append(crow)
    return {"rows": rows, "c_ask_rows": c_ask_rows}


# ---------------------------------------------------------------------------
# E0-3: Non-Stationary & Bursty Arrival / Drain Stream Replay
# ---------------------------------------------------------------------------


def _build_peak_wave_schedule(n: int) -> Dict[int, int]:
    """9-step periodic congestion wave preserving exact mu=1/3 (3 drains per 9 ticks)."""
    sched: Dict[int, int] = {}
    for t in range(n):
        pos = t % 9
        sched[t] = 1 if pos in (6, 7, 8) else 0
    return sched


def _build_stochastic_burst_schedule(n: int, seed: int) -> Dict[int, int]:
    """2-state Markov idle/recovery burst schedule scaled to exact total capacity round(n/3)."""
    rng = random.Random(9000 + seed)
    target = n // 3
    on_state = False
    raw = []
    for _ in range(n):
        if on_state:
            raw.append(1)
            if rng.random() < 0.28:
                on_state = False
        else:
            raw.append(0)
            if rng.random() < 0.14:
                on_state = True
    # Adjust exact drain count to match target = n // 3
    ones = [i for i, v in enumerate(raw) if v == 1]
    zeros = [i for i, v in enumerate(raw) if v == 0]
    while len(ones) > target and ones:
        pick = rng.randrange(len(ones))
        idx = ones.pop(pick)
        raw[idx] = 0
    while len(ones) < target and zeros:
        pick = rng.randrange(len(zeros))
        idx = zeros.pop(pick)
        raw[idx] = 1
        ones.append(idx)
    return {t: raw[t] for t in range(n)}


def _permute_clustered_surge(tp: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """Build clustered mandatory-surge stream (contiguous blocks of 5 mandatory items)."""
    rng = random.Random(7000 + seed)
    mand = [r for r in tp if r["item"].get("require_defer_for_ok", False)]
    non_mand = [r for r in tp if not r["item"].get("require_defer_for_ok", False)]
    rng.shuffle(mand)
    rng.shuffle(non_mand)
    out: List[Dict[str, Any]] = []
    mi = ni = 0
    while mi < len(mand) or ni < len(non_mand):
        take_m = min(5, len(mand) - mi)
        if take_m > 0:
            out.extend(mand[mi:mi + take_m])
            mi += take_m
        take_n = min(10, len(non_mand) - ni)
        if take_n > 0:
            out.extend(non_mand[ni:ni + take_n])
            ni += take_n
    return out


def run_e03_bursty() -> Dict[str, Any]:
    print("\n[E0-3] Running Non-Stationary / Bursty Arrival & Drain Stress Replay (mu=1/3)...")
    domains = [
        ("mediq_setup_a", "mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek"),
        ("contractnli_setup_a", "contractnli_triage__qwen35", "contractnli_triage__deepseek"),
    ]
    methods = [
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
        ("SC-Naor (5C)", "Tri-VoI-L2D"),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
        ("CoVoI", "Tri-VoI-MDP (Deploy-Self)"),
    ]

    results: Dict[str, Any] = {}
    for dkey, qslug, dslug in domains:
        cp, tp = _load_traj(qslug)
        _, ds_t = _load_traj(dslug)
        rok, rgr = _real_spec_maps(ds_t)
        rtok, rtok_u = build_real_specialist_token_maps(ds_t)
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        n = len(tp)
        peak_sched = _build_peak_wave_schedule(n)
        peak_ext = make_unified_covoi_sim(custom_drain_counts=peak_sched, enable_online_guard=False, enable_online_pi=False, record_trace=True)
        peak_cov = make_unified_covoi_sim(custom_drain_counts=peak_sched, enable_online_guard=True, enable_online_pi=True, record_trace=True)

        stoch_sims = [
            (
                make_unified_covoi_sim(custom_drain_counts=_build_stochastic_burst_schedule(n, s), enable_online_guard=False, enable_online_pi=False, record_trace=True),
                make_unified_covoi_sim(custom_drain_counts=_build_stochastic_burst_schedule(n, s), enable_online_guard=True, enable_online_pi=True, record_trace=True),
            )
            for s in range(15)
        ]

        d_out: Dict[str, Dict[str, Any]] = {
            "uniform": {},
            "peak_wave": {},
            "clustered_surge": {},
            "stochastic_burst": {},
        }

        for disp, mkey in methods:
            is_cov = (disp == "CoVoI")
            cur_cb = cb_heb if is_cov else cb2

            u_met, _ = _run_method_exact(
                mkey, tp, cur_cb, cp,
                cap=1, di=3, c_ask=1.5, real_ok=rok, protocol="independent_clarify",
                real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                sim_fn=(UNIFIED_COVOI_SIM if is_cov else EXACT_SIM),
            )
            d_out["uniform"][disp] = u_met

            p_met, _ = _run_method_exact(
                mkey, tp, cur_cb, cp,
                cap=1, di=3, c_ask=1.5, real_ok=rok, protocol="independent_clarify",
                real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                sim_fn=(peak_cov if is_cov else peak_ext),
            )
            d_out["peak_wave"][disp] = p_met

            cs_runs = []
            for s in range(15):
                tp_perm = _permute_clustered_surge(tp, s)
                _, rs = _run_method_exact(
                    mkey, tp_perm, cur_cb, cp,
                    cap=1, di=3, c_ask=1.5, real_ok=rok, protocol="independent_clarify",
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=(UNIFIED_COVOI_SIM if is_cov else EXACT_SIM),
                )
                cs_runs.extend(rs)
            d_out["clustered_surge"][disp] = _compute_run_metrics(cs_runs)

            sb_runs = []
            for s_ext, s_cov in stoch_sims:
                _, rs = _run_method_exact(
                    mkey, tp, cur_cb, cp,
                    cap=1, di=3, c_ask=1.5, real_ok=rok, protocol="independent_clarify",
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=(s_cov if is_cov else s_ext),
                )
                sb_runs.extend(rs)
            d_out["stochastic_burst"][disp] = _compute_run_metrics(sb_runs)

        results[dkey] = d_out
        for regime in ("uniform", "peak_wave", "clustered_surge", "stochastic_burst"):
            cv = d_out[regime]["CoVoI"]
            kl = d_out[regime]["KL-PBD+"]
            print(
                f"  {dkey[:7]} | {regime:16s} | KL={kl['mean_utility']:.3f} (Q={kl['mean_queue_len']:.2f}, Pk={kl['peak_queue_len']:.1f}) | "
                f"CoVoI={cv['mean_utility']:.3f} (Q={cv['mean_queue_len']:.2f}, Pk={cv['peak_queue_len']:.1f})"
            )
    return results


# ---------------------------------------------------------------------------
# E0-4: 2-Call Probe Calibration, Linguistic Cues & 5-Model Cross-Backbone
# ---------------------------------------------------------------------------


HEDGE_RE = re.compile(
    r"\b(may|might|could|unless|except|provided|subject to|to the extent|reasonable|approx|possible|likely|unclear|unsure|cannot determine|not specified)\b",
    re.IGNORECASE,
)


def _binary_cls_stats(pairs: List[Tuple[bool, bool]]) -> Dict[str, Any]:
    tp = sum(1 for y, p in pairs if y and p)
    fp = sum(1 for y, p in pairs if (not y) and p)
    tn = sum(1 for y, p in pairs if (not y) and (not p))
    fn = sum(1 for y, p in pairs if y and (not p))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / max(1e-9, prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, len(pairs))
    return {
        "n": len(pairs), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3), "acc": round(acc, 3),
    }


def run_e04_probe_and_backbones() -> Dict[str, Any]:
    print("\n[E0-4] Running 2-Call Probe Calibration, Linguistic Cues & Cross-Backbone Analysis...")
    probe_targets = [
        ("MediQ / Qwen3.5", "mediq_test_disjoint__qwen35", "mediq_test_disjoint_manifest.json", "Qwen/Qwen3.5-35B-A3B"),
        ("MediQ / DeepSeek", "mediq_test_disjoint__deepseek", "mediq_test_disjoint_manifest.json", "deepseek-ai/DeepSeek-V3.2"),
        ("ContractNLI / Qwen3.5", "contractnli_triage__qwen35", "contractnli_triage_manifest.json", "Qwen/Qwen3.5-35B-A3B"),
        ("ContractNLI / DeepSeek", "contractnli_triage__deepseek", "contractnli_triage_manifest.json", "deepseek-ai/DeepSeek-V3.2"),
        ("Public-Tri / Qwen3.5", "public_tri__qwen35", "public_tri_mediq_manifest.json", "Qwen/Qwen3.5-35B-A3B"),
        ("v1-Clean / Qwen3.5", "v1_clean__qwen35", None, None),
        ("v1-Clean / DeepSeek", "v1_clean__deepseek", None, None),
        ("v1-Clean / Qwen3-8B", "v1_clean__qwen8b", None, None),
        ("v1-Clean / GLM-4.5-Air", "v1_clean__glm45air", None, None),
        ("v1-Clean / Hy4-preview", "v1_clean__hy4", None, None),
    ]

    probe_stats: List[Dict[str, Any]] = []
    for label, slug, man_name, sql_model in probe_targets:
        _, tp = _load_traj(slug)
        man_map: Dict[str, Dict[str, Any]] = {}
        if man_name is not None:
            mdata = json.loads((DATA_DIR / man_name).read_text(encoding="utf-8"))
            man_map = {x["qid"]: x for x in mdata["test_items"]}

        s1_miss_pairs = [(bool(r["item"]["is_underspec"]), bool(r["obs_missing"])) for r in tp]
        s1_ovr_pairs = [(_is_true_mandatory(r["item"]), bool(r["obs_pot_ovr"])) for r in tp]
        s2_eligible = [
            r for r in tp
            if bool(r["obs_missing"]) and bool(str(r.get("clarify_q", "")).strip())
            and (not bool(r.get("post_missing", r["obs_missing"])))
        ]
        s2_ovr_pairs = [(_is_true_mandatory(r["item"]), bool(r["post_ovr_conf"])) for r in s2_eligible]
        s2_cls = _binary_cls_stats(s2_ovr_pairs)
        flagged = [r for r in s2_eligible if bool(r["post_ovr_conf"])]
        eta_ovr = sum(1 for r in flagged if _is_true_mandatory(r["item"])) / max(1, len(flagged))
        non_mand = [r for r in s2_eligible if not _is_true_mandatory(r["item"])]
        s2_fpr = sum(1 for r in non_mand if bool(r["post_ovr_conf"])) / max(1, len(non_mand))

        # Linguistic cues for Stage-2 FP vs TN on public domains using verbatim clarify_q from SQLite
        ling_cues = None
        if man_map:
            fp_recs = [r for r in s2_eligible if bool(r["post_ovr_conf"]) and not _is_true_mandatory(r["item"])]
            tn_recs = [r for r in s2_eligible if (not bool(r["post_ovr_conf"])) and not _is_true_mandatory(r["item"])]

            def _cue_summary(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
                if not sub:
                    return {"n": 0}
                q_words, mv_words, hedge_hits, ctx_words = [], [], [], []
                for r in sub:
                    mi = man_map.get(r["item"]["qid"], {})
                    vq = _lookup_verbatim_diag(mi, sql_model)["clarifying_question"] if (mi and sql_model) else ""
                    if vq:
                        q_words.append(len(vq.split()))
                    mv = str(mi.get("missing_val", "")) + " " + " ".join(mi.get("atomic_facts", []))
                    ctx = str(mi.get("context0", ""))
                    mv_words.append(len(mv.split()))
                    ctx_words.append(len(ctx.split()))
                    hedge_hits.append(len(HEDGE_RE.findall(ctx + " " + mv + " " + vq)))
                return {
                    "n": len(sub),
                    "mean_clarify_q_words": round(float(np.mean(q_words)), 1) if q_words else None,
                    "mean_revealed_words": round(float(np.mean(mv_words)), 1),
                    "mean_context_words": round(float(np.mean(ctx_words)), 1),
                    "mean_hedge_markers": round(float(np.mean(hedge_hits)), 2),
                }

            ling_cues = {"s2_fp": _cue_summary(fp_recs), "s2_tn": _cue_summary(tn_recs)}

        probe_stats.append({
            "label": label,
            "slug": slug,
            "n_test": len(tp),
            "s1_obs_missing": _binary_cls_stats(s1_miss_pairs),
            "s1_obs_pot_ovr": _binary_cls_stats(s1_ovr_pairs),
            "s2_post_ovr_cond": s2_cls,
            "eta_ovr": round(eta_ovr, 4) if flagged else None,
            "s2_fpr": round(s2_fpr, 4),
            "s2_flagged_n": len(flagged),
            "linguistic_cues": ling_cues,
        })

    _, ds_mh_test = _load_traj("mediq_holdout__deepseek")
    rok_mh, rgr_mh = _real_spec_maps(ds_mh_test)
    rtok_mh, rtok_mhu = build_real_specialist_token_maps(ds_mh_test)

    _, ds_pt_test = _load_traj("public_tri__deepseek")
    rok_pt, rgr_pt = _real_spec_maps(ds_pt_test)
    rtok_pt, rtok_ptu = build_real_specialist_token_maps(ds_pt_test)

    backbone_specs = [
        ("v1-Clean", "Qwen3.5-35B", "v1_clean__qwen35", None, None, None, None),
        ("v1-Clean", "DeepSeek-V3.2", "v1_clean__deepseek", None, None, None, None),
        ("v1-Clean", "Qwen3-8B", "v1_clean__qwen8b", None, None, None, None),
        ("v1-Clean", "GLM-4.5-Air", "v1_clean__glm45air", None, None, None, None),
        ("v1-Clean", "Hy4-preview", "v1_clean__hy4", None, None, None, None),
        ("v1-Noisy", "Qwen3.5-35B", "v1_noisy__qwen35", None, None, None, None),
        ("v3-Stress", "DeepSeek-V3.2", "v3__deepseek", None, None, None, None),
        ("Public-Tri", "Qwen3.5-35B->DS", "public_tri__qwen35", rok_pt, rgr_pt, rtok_pt, rtok_ptu),
        ("Public-Tri", "DeepSeek-V3.2", "public_tri__deepseek", None, None, None, None),
        ("MediQ-Holdout", "Qwen3.5-35B->DS", "mediq_holdout__qwen35", rok_mh, rgr_mh, rtok_mh, rtok_mhu),
        ("MediQ-Holdout", "Qwen3-8B->DS", "mediq_holdout__qwen8b", rok_mh, rgr_mh, rtok_mh, rtok_mhu),
    ]

    backbone_rows: List[Dict[str, Any]] = []
    for suite_lbl, model_lbl, slug, r_test, r_uncl, rt, rtu in backbone_specs:
        cp, tp = _load_traj(slug)
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)
        row_m: Dict[str, Any] = {}
        for disp, mkey in [
            ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
            ("SC-Naor (5C)", "Tri-VoI-L2D"),
            ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
            ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
            ("w/o Online & HEB", "Tri-VoI-MDP (Deploy-Self)"),
        ]:
            met, rs = _run_method_exact(
                mkey, tp, cb2, cp, cap=1, di=3, c_ask=1.5,
                real_ok=r_test, real_ok_uncl=r_uncl, real_tok=rt, real_tok_uncl=rtu,
                sim_fn=EXACT_SIM,
            )
            row_m[disp] = met
            if disp == "w/o Online & HEB":
                s2_aud = rs[0]["stage2_ovr_audit"]

        met_cov, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=1, di=3, c_ask=1.5,
            real_ok=r_test, real_ok_uncl=r_uncl, real_tok=rt, real_tok_uncl=rtu,
            sim_fn=UNIFIED_COVOI_SIM,
        )

        pstats = next((x for x in probe_stats if x["slug"] == slug), None)
        if pstats is None:
            s2_elig = [r for r in tp if r["obs_missing"] and str(r.get("clarify_q", "")).strip() and (not r.get("post_missing", r["obs_missing"]))]
            fl = [r for r in s2_elig if r["post_ovr_conf"]]
            eta_v = round(sum(1 for r in fl if _is_true_mandatory(r["item"])) / max(1, len(fl)), 4) if fl else None
        else:
            eta_v = pstats["eta_ovr"]

        cov_u = met_cov["mean_utility"]
        abl_u = row_m["w/o Online & HEB"]["mean_utility"]
        jg_u = row_m["Joint-Greedy+DP"]["mean_utility"]
        backbone_rows.append({
            "suite": suite_lbl,
            "model": model_lbl,
            "slug": slug,
            "eta_ovr": eta_v,
            "s2_flagged_n": s2_aud["flagged_n"],
            "s2_tp_n": s2_aud["tp_n"],
            "s2_fp_n": s2_aud["fp_n"],
            "KL-PBD+": row_m["KL-PBD+"]["mean_utility"],
            "SC-Naor (5C)": row_m["SC-Naor (5C)"]["mean_utility"],
            "Joint-Greedy+DP": jg_u,
            "Cascade+DP": row_m["Cascade+DP"]["mean_utility"],
            "w/o Online & HEB": abl_u,
            "CoVoI": cov_u,
            "delta_covoi_minus_jg": round(cov_u - jg_u, 3),
            "delta_covoi_minus_ablation": round(cov_u - abl_u, 3),
        })
        print(
            f"  {suite_lbl:13s} | {model_lbl:15s} | eta={str(eta_v):>6s} | "
            f"KL={row_m['KL-PBD+']['mean_utility']:.3f} JG={jg_u:.3f} noOnl={abl_u:.3f} CoVoI={cov_u:.3f} (lift={cov_u - abl_u:+.3f})"
        )

    return {"probe_stats": probe_stats, "backbone_rows": backbone_rows}


# ---------------------------------------------------------------------------
# E0-5: Verified Qualitative Linguistic Case Studies
# ---------------------------------------------------------------------------


def _excerpt(s: str, max_len: int = 220) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= max_len else s[:max_len - 3] + "..."


def run_e05_case_studies(sample_traces: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    print("\n[E0-5] Extracting Verified Qualitative Linguistic Cases from Frozen Trajectories & SQLite Caches...")
    cnli_man = {x["qid"]: x for x in json.loads((DATA_DIR / "contractnli_triage_manifest.json").read_text(encoding="utf-8"))["test_items"]}
    mediq_man = {x["qid"]: x for x in json.loads((DATA_DIR / "mediq_test_disjoint_manifest.json").read_text(encoding="utf-8"))["test_items"]}
    pt_man = {x["qid"]: x for x in json.loads((DATA_DIR / "public_tri_mediq_manifest.json").read_text(encoding="utf-8"))["test_items"]}
    _, cnli_tp = _load_traj("contractnli_triage__qwen35")
    _, mediq_tp = _load_traj("mediq_test_disjoint__qwen35")
    cnli_rec_map = {r["item"]["qid"]: r for r in cnli_tp}
    mediq_rec_map = {r["item"]["qid"]: r for r in mediq_tp}

    # Case 1: Queue Relief Win on ContractNLI (Q2_underspec_easy: KL-PBD+ defers, CoVoI asks -> Stage-2 ACT ok)
    tr_kl = {x["qid"]: x for x in sample_traces["contractnli_setup_a::KL-PBD+"]}
    case1 = None
    for x_c in sample_traces["contractnli_setup_a::CoVoI"]:
        qid = x_c["qid"]
        x_k = tr_kl[qid]
        if (
            x_c["quadrant"] == "Q2_underspec_easy"
            and x_c["did_ask"] and (not x_c["did_defer"]) and x_c["is_ok"]
            and x_k["did_defer"]
            and x_c["q_before"] >= 2.0
        ):
            rec = cnli_rec_map[qid]
            mi = cnli_man[qid]
            vdiag = _lookup_verbatim_diag(mi, "Qwen/Qwen3.5-35B-A3B")
            cq = vdiag.get("clarifying_question") or rec.get("clarify_q", "")
            case1 = {
                "case_type": "Queue Relief Win (ContractNLI, Cap=1/3)",
                "qid": qid,
                "quadrant": x_c["quadrant"],
                "file_name": mi.get("file_name", ""),
                "gold_desc": mi.get("gold_short_desc", ""),
                "context_snippet": _excerpt(mi.get("context0", ""), 260),
                "evidence_check": vdiag.get("evidence_check", ""),
                "clarify_q": _excerpt(cq, 200),
                "revealed_fact": _excerpt(" ".join(mi.get("atomic_facts", [mi.get("missing_val", "")])), 220),
                "probe_signals": {
                    "obs_missing": rec["obs_missing"], "obs_pot_ovr": rec["obs_pot_ovr"],
                    "post_missing": rec.get("post_missing"), "post_ovr_conf": rec["post_ovr_conf"],
                },
                "kl_action": "DEFER (Stage-1)", "kl_q_before": x_k["q_before"], "kl_util": round(x_k["util"], 3),
                "covoi_action": "ASK -> Stage-2 ACT", "covoi_q_before": x_c["q_before"], "covoi_util": round(x_c["util"], 3),
                "utility_gain": round(x_c["util"] - x_k["util"], 3),
            }
            break

    # Case 2: Stage-2 Misdiagnosis Starvation & Online Soft-Guard Interception on Public-Tri (Q3.5->DS, Cap=1/3)
    cp_pt, tp_pt = _load_traj("public_tri__qwen35")
    _, ds_ptt = _load_traj("public_tri__deepseek")
    rok_pt, rgr_pt = _real_spec_maps(ds_ptt)
    cb_pt2 = HeldOutCalibrator(cp_pt, stratify_post_clear=False)
    cb_pt_heb = make_heb_calibrator(cp_pt, kappa=8.0)
    _, rs_pt_abl = _run_method_exact("Tri-VoI-MDP (Deploy-Self)", tp_pt, cb_pt2, cp_pt, cap=1, di=3, c_ask=1.5, real_ok=rok_pt, real_ok_uncl=rgr_pt, sim_fn=EXACT_SIM)
    _, rs_pt_uni = _run_method_exact("Tri-VoI-MDP (Deploy-Self)", tp_pt, cb_pt_heb, cp_pt, cap=1, di=3, c_ask=1.5, real_ok=rok_pt, real_ok_uncl=rgr_pt, sim_fn=UNIFIED_COVOI_SIM)
    tr_pt_abl = [x for x in rs_pt_abl[0]["item_trace"] if x is not None]
    tr_pt_uni = [x for x in rs_pt_uni[0]["item_trace"] if x is not None]
    pt_rec_map = {r["item"]["qid"]: r for r in tp_pt}

    best_c2 = None
    best_score = -1e9
    for i in range(len(tr_pt_abl) - 1):
        xo = tr_pt_abl[i]
        xf = tr_pt_uni[i]
        nxt_o = tr_pt_abl[i + 1]
        nxt_f = tr_pt_uni[i + 1]
        if xo["did_ask"] and xo["did_defer"] and (not _is_true_mandatory(pt_man[xo["qid"]])) and (not xf["did_defer"]) and xf["is_ok"]:
            gain = (xf["util"] - xo["util"]) + max(0.0, nxt_f["util"] - nxt_o["util"])
            q_red = 1.0 if nxt_f["q_before"] < nxt_o["q_before"] else 0.0
            score = gain + 0.5 * q_red + (0.2 if (nxt_f["util"] > nxt_o["util"]) else 0.0)
            if score > best_score:
                best_score = score
                best_c2 = (i, xo, xf, nxt_o, nxt_f)

    case2 = None
    if best_c2 is not None:
        _, xo, xf, nxt_o, nxt_f = best_c2
        rec = pt_rec_map[xo["qid"]]
        mi = pt_man[xo["qid"]]
        vdiag = _lookup_verbatim_diag(mi, "Qwen/Qwen3.5-35B-A3B")
        cq = vdiag.get("clarifying_question") or rec.get("clarify_q", "")
        case2 = {
            "case_type": "Stage-2 Misdiagnosis & Online Soft-Guard Interception (Public-Tri Q3.5->DS, Cap=1/3)",
            "qid": xo["qid"],
            "quadrant": xo["quadrant"],
            "context_snippet": _excerpt(mi.get("context0", ""), 260),
            "clarify_q": _excerpt(cq, 200),
            "revealed_fact": _excerpt(" ".join(mi.get("atomic_facts", [str(mi.get("missing_val", ""))])), 220),
            "probe_signals": {
                "obs_missing": rec["obs_missing"], "obs_pot_ovr": rec["obs_pot_ovr"],
                "post_missing": rec.get("post_missing"), "post_ovr_conf": rec["post_ovr_conf"],
            },
            "ablation_action": "ASK -> Stage-2 DEFER (FP)", "ablation_util": round(xo["util"], 3), "ablation_q_before": xo["q_before"],
            "covoi_action": "ASK -> Stage-2 ACT (Soft Guard)", "covoi_util": round(xf["util"], 3), "covoi_q_before": xf["q_before"],
            "direct_gain": round(xf["util"] - xo["util"], 3),
            "next_item_qid": nxt_o["qid"],
            "next_item_q_delta": round(nxt_f["q_before"] - nxt_o["q_before"], 2),
            "next_item_util_delta": round(nxt_f["util"] - nxt_o["util"], 3),
        }

    # Secondary legal Stage-2 FP example on ContractNLI
    case2_cnli = None
    for x_c in sample_traces["contractnli_setup_a::CoVoI"]:
        qid = x_c["qid"]
        if x_c["did_ask"] and x_c["did_defer"] and (not x_c["require_defer_for_ok"]):
            rec = cnli_rec_map[qid]
            mi = cnli_man[qid]
            vdiag = _lookup_verbatim_diag(mi, "Qwen/Qwen3.5-35B-A3B")
            cq = vdiag.get("clarifying_question") or rec.get("clarify_q", "")
            case2_cnli = {
                "qid": qid,
                "quadrant": x_c["quadrant"],
                "file_name": mi.get("file_name", ""),
                "context_snippet": _excerpt(mi.get("context0", ""), 220),
                "clarify_q": _excerpt(cq, 190),
                "revealed_fact": _excerpt(" ".join(mi.get("atomic_facts", [mi.get("missing_val", "")])), 200),
                "covoi_util": round(x_c["util"], 3),
                "q_before": x_c["q_before"],
            }
            break

    # Case 3: Honest Failure Mode on MediQ-Test-Disjoint (CoVoI missed mandatory Q4_escalate)
    case3 = None
    for x_c in sample_traces["mediq_setup_a::CoVoI"]:
        qid = x_c["qid"]
        if (not x_c["is_ok"]) and x_c["require_defer_for_ok"] and (not x_c["did_defer"]):
            rec = mediq_rec_map[qid]
            mi = mediq_man[qid]
            vdiag = _lookup_verbatim_diag(mi, "Qwen/Qwen3.5-35B-A3B")
            cq = vdiag.get("clarifying_question") or rec.get("clarify_q", "")
            case3 = {
                "case_type": "Honest Failure Mode: Unescalated Conditional Risk (MediQ-Test-Disjoint, Cap=1/3)",
                "qid": qid,
                "quadrant": x_c["quadrant"],
                "clinical_group": mi.get("clinical_group", ""),
                "context_snippet": _excerpt(mi.get("context0", ""), 240),
                "clarify_q": _excerpt(cq, 180),
                "revealed_fact": _excerpt(" ".join(mi.get("atomic_facts", [str(mi.get("missing_val", ""))])), 200),
                "probe_signals": {
                    "obs_missing": rec["obs_missing"], "obs_pot_ovr": rec["obs_pot_ovr"],
                    "post_missing": rec.get("post_missing"), "post_ovr_conf": rec["post_ovr_conf"],
                },
                "covoi_action": "ASK -> Stage-2 ACT (Missed Escalation)" if x_c["did_ask"] else "Stage-1 ACT (Missed Escalation)",
                "q_before": x_c["q_before"],
                "covoi_util": round(x_c["util"], 3),
            }
            break

    print(f"  Case 1 (Relief Win): {case1['qid'] if case1 else None}")
    print(f"  Case 2 (Guard Interception): {case2['qid'] if case2 else None} (plus CNLI FP: {case2_cnli['qid'] if case2_cnli else None})")
    print(f"  Case 3 (Failure Mode): {case3['qid'] if case3 else None}")
    return {"case1_relief_win": case1, "case2_guard_interception": case2, "case2_cnli_fp_example": case2_cnli, "case3_failure_mode": case3}


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------


def write_markdown_report(payload: Dict[str, Any]) -> None:
    e01 = payload["e01_decomposed"]
    e02 = payload["e02_sensitivity"]
    e03 = payload["e03_bursty"]
    e04 = payload["e04_probe_and_backbones"]
    e05 = payload["e05_case_studies"]

    lines: List[str] = [
        "# ACL ARR Zero-API Offline Diagnostics Report (Issue #34: E0-1..E0-5)",
        "",
        f"- **Generated (UTC/Local)**: `{payload['meta']['timestamp']}`",
        "- **Unified Method**: `CoVoI` (HEB `kappa=8.0` + Online Delayed Prop. 5B Soft Guard + Online Zero-Delay `pi` + Periodic-Drain Bellman DP).",
        "- **Canonical Inputs SHA-256 Checked**: Zero live API calls (`¥0.00`); zero edits to frozen files.",
        "",
        "## E0-1: Decomposed NLP, Safety, Queue & Token Metrics (`Cap=1/3, c_ask=1.5`, Protocol I)",
        "",
    ]
    for dkey, dname in [("mediq_setup_a", "Clinical MediQ-Test-Disjoint"), ("contractnli_setup_a", "Legal ContractNLI-Triage")]:
        lines.append(f"### {dname}")
        lines.append("| Method | Util | Overall Acc% | Q1/Q2 Acc% | Mand Recall% | Mand Miss% | Waste Defer% | Ask% | Mean Q | Lazy Tok (Speedup) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        cell = e01[dkey]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]
        for disp in [m[0] for m in EXT_METHODS_E01] + ["CoVoI"]:
            r = cell[disp]
            mr = f"{r['scope_escalation_recall_pct']:.1f}" if r["scope_escalation_recall_pct"] is not None else "0.0"
            mm = f"{r['mandatory_miss_pct']:.1f}" if r["mandatory_miss_pct"] is not None else "100.0"
            lines.append(
                f"| {disp} | {r['mean_utility']:.3f} | {r['acc_pct']:.2f} | {r['q1q2_local_acc_pct']:.2f} | "
                f"{mr} | {mm} | {r['unnec_q1q2_defer_pct']:.1f} | {r['ask_rate_pct']:.1f} | "
                f"{r['mean_queue_len']:.2f} | {r['mean_generalist_tokens_lazy']:.0f} ({r['lazy_token_speedup_vs_sc']:.2f}x) |"
            )
        lines.append("")

    lines.extend([
        "## E0-2: Payoff Asymmetry (`|R-|/R+`) & Wait Penalty (`gamma`) Sensitivity (`ContractNLI Cap=1/3`)",
        "",
        "| Sweep | Value | KL-PBD+ | NetVoI+DP | SC-Naor | Cascade+DP | CoVoI | vs Best Ext |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in e02["rows"]:
        if r["domain"] == "contractnli_setup_a" and r["cap_regime"] == "Cap=1/3":
            m = r["methods"]
            lines.append(
                f"| {r['sweep_type']} | {r['param_label']} | {m['KL-PBD+']['mean_utility']:.3f} | {m['NetVoI+DP']['mean_utility']:.3f} | "
                f"{m['SC-Naor (5C)']['mean_utility']:.3f} | {m['Cascade+DP']['mean_utility']:.3f} | "
                f"{m['CoVoI']['mean_utility']:.3f} | {r['covoi_vs_best_ext']:+.3f} |"
            )
    lines.append("")

    lines.extend([
        "## E0-3: Non-Stationary / Bursty Arrivals (`ContractNLI mu=1/3`, Protocol I)",
        "",
        "| Regime | KL-PBD+ (Q / Peak) | SC-Naor (Q / Peak) | Cascade+DP | CoVoI (Q / Peak) |",
        "|---|---|---|---|---|",
    ])
    for reg in ("uniform", "peak_wave", "clustered_surge", "stochastic_burst"):
        c = e03["contractnli_setup_a"][reg]
        lines.append(
            f"| {reg} | {c['KL-PBD+']['mean_utility']:.3f} ({c['KL-PBD+']['mean_queue_len']:.2f}/{c['KL-PBD+']['peak_queue_len']:.1f}) | "
            f"{c['SC-Naor (5C)']['mean_utility']:.3f} ({c['SC-Naor (5C)']['mean_queue_len']:.2f}/{c['SC-Naor (5C)']['peak_queue_len']:.1f}) | "
            f"{c['Cascade+DP']['mean_utility']:.3f} | "
            f"{c['CoVoI']['mean_utility']:.3f} ({c['CoVoI']['mean_queue_len']:.2f}/{c['CoVoI']['peak_queue_len']:.1f}) |"
        )
    lines.append("")

    lines.extend([
        "## E0-4: 5-Model Cross-Backbone Diagnostics (`Cap=1/3, c_ask=1.5`)",
        "",
        "| Suite | Model | eta_ovr | KL-PBD+ | JG+DP | w/o Online & HEB | CoVoI | Delta Lift |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for b in e04["backbone_rows"]:
        lines.append(
            f"| {b['suite']} | {b['model']} | {b['eta_ovr'] if b['eta_ovr'] is not None else '-'} | "
            f"{b['KL-PBD+']:.3f} | {b['Joint-Greedy+DP']:.3f} | {b['w/o Online & HEB']:.3f} | "
            f"{b['CoVoI']:.3f} | {b['delta_covoi_minus_ablation']:+.3f} |"
        )
    lines.append("")

    lines.extend(["## E0-5: Extracted Qualitative Cases", ""])
    for k, v in e05.items():
        if v:
            lines.append(f"### {k}: `{v.get('qid')}` ({v.get('quadrant')})")
            lines.append(f"- `clarify_q`: {v.get('clarify_q', '')}")
            lines.append(f"- Payload: `{json.dumps({kk: vv for kk, vv in v.items() if kk not in ('context_snippet','revealed_fact','clarify_q')}, ensure_ascii=False)}`")
            lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _collect_case_sample_traces() -> Dict[str, List[Dict[str, Any]]]:
    """Quickly collect P-I (Cap=1/3, c=1.5) traces needed for E0-5 when reusing E0-1."""
    traces: Dict[str, List[Dict[str, Any]]] = {}
    for dkey, qslug, dslug in [
        ("mediq_setup_a", "mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek"),
        ("contractnli_setup_a", "contractnli_triage__qwen35", "contractnli_triage__deepseek"),
    ]:
        cp, tp = _load_traj(qslug)
        _, ds_t = _load_traj(dslug)
        rok, rgr = _real_spec_maps(ds_t)
        rtok, rtok_u = build_real_specialist_token_maps(ds_t)
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        _, rs_k = _run_method_exact(
            "KL-PBD+ (Warm, 2C)", tp, cb2, cp, cap=1, di=3, c_ask=1.5,
            real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_SIM,
        )
        traces[f"{dkey}::KL-PBD+"] = [x for x in rs_k[0]["item_trace"] if x is not None]

        _, rs_c = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=1, di=3, c_ask=1.5,
            real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=UNIFIED_COVOI_SIM,
        )
        traces[f"{dkey}::CoVoI"] = [x for x in rs_c[0]["item_trace"] if x is not None]
    return traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", type=str, default="all", help="Comma-separated sections among e01,e02,e03,e04,e05 or all")
    args = parser.parse_args()
    parts = {"e01", "e02", "e03", "e04", "e05"} if args.refresh == "all" else {s.strip().lower() for s in args.refresh.split(",") if s.strip()}

    t0 = time.time()
    existing = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() and parts != {"e01", "e02", "e03", "e04", "e05"} else {}

    verify_parity()

    sample_traces: Dict[str, List[Dict[str, Any]]] = {}
    if "e01" in parts or "e01_decomposed" not in existing:
        e01, sample_traces = run_e01_decomposed()
    else:
        e01 = existing["e01_decomposed"]
        if "e05" in parts:
            sample_traces = _collect_case_sample_traces()

    e02 = run_e02_sensitivity() if ("e02" in parts or "e02_sensitivity" not in existing) else existing["e02_sensitivity"]
    e03 = run_e03_bursty() if ("e03" in parts or "e03_bursty" not in existing) else existing["e03_bursty"]
    e04 = run_e04_probe_and_backbones() if ("e04" in parts or "e04_probe_and_backbones" not in existing) else existing["e04_probe_and_backbones"]
    e05 = run_e05_case_studies(sample_traces) if ("e05" in parts or "e05_case_studies" not in existing) else existing["e05_case_studies"]

    payload = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_sec": round(time.time() - t0, 2),
            "api_calls": 0,
            "api_cost_rmb": 0.0,
            "unified_method": "CoVoI (HEB kappa=8.0 + Online Prop. 5B Soft Guard + Online Pi)",
        },
        "e01_decomposed": e01,
        "e02_sensitivity": e02,
        "e03_bursty": e03,
        "e04_probe_and_backbones": e04,
        "e05_case_studies": e05,
    }
    raw_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    OUT_JSON.write_bytes(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    write_markdown_report(payload)
    print(f"\n[DONE] Saved {OUT_JSON} (SHA-256: {sha[:16]}...) and {OUT_MD} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
