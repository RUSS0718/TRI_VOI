# -*- coding: utf-8 -*-
"""Zero-API offline upgrade experiments (WP1, WP2, WP3) for CoVoI IJCAI 2027.

Reads exclusively from frozen trajectories in ../anonymized_release/trajectories/
and frozen JSONs in ../results/ and ./results/.
Zero live LLM API calls (RMB 0.00); zero modifications to frozen canonical files.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = Path(__file__).resolve().parent.parent
PAPER_DIR = BASE_DIR / "paper"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

import controller as ctrl  # noqa: E402
from controller import (  # noqa: E402
    HeldOutCalibrator,
    build_real_specialist_token_maps,
    simulate_stream,
)
import run_paper_hardening_offline as rh  # noqa: E402

TRAJ_DIR = BASE_DIR / "anonymized_release" / "trajectories"
RESULTS_DIR = BASE_DIR / "results"
OUT_DIR = PAPER_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _build_in_memory_sims():
    src = inspect.getsource(ctrl.simulate_stream)
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    new1 = "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    new2 = "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    old_ovr = 'elif rec["post_ovr_conf"]:'
    new_ovr = 'elif False and rec["post_ovr_conf"]:'
    assert old1 in src and old2 in src and old_ovr in src

    ns_s2off = dict(ctrl.__dict__)
    exec(src.replace(old_ovr, new_ovr, 1), ns_s2off)

    ns_exs2 = dict(ctrl.__dict__)
    exec(src.replace(old1, new1).replace(old2, new2).replace(old_ovr, new_ovr, 1), ns_exs2)

    return ns_s2off["simulate_stream"], ns_exs2["simulate_stream"]


S2OFF_SIM, EXACT_DRAIN_S2OFF_SIM = _build_in_memory_sims()
EXACT_DRAIN_SIM = rh.EXACT_DRAIN_SIM


def block_paired_bootstrap(
    ours_utils: Sequence[float],
    base_utils: Sequence[float],
    block_size: int = 6,
    n_boot: int = 3000,
    seed: int = 2029,
) -> Dict[str, Any]:
    diffs = np.asarray(ours_utils, dtype=float) - np.asarray(base_utils, dtype=float)
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    b = max(1, min(int(block_size), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / b))
    starts = np.arange(n)
    ext = np.concatenate([diffs, diffs[:b]])
    boot_means = np.empty(n_boot, dtype=float)
    centered = diffs - mean_diff
    centered_ext = np.concatenate([centered, centered[:b]])
    null_means = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(s, s + b) for s in chosen])[:n]
        boot_means[k] = float(np.mean(ext[idx]))
        null_means[k] = float(np.mean(centered_ext[idx]))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_val = float(np.mean(np.abs(null_means) >= abs(mean_diff)))
    return {
        "delta_mean": round(mean_diff, 3),
        "ci95": [round(float(ci_lo), 3), round(float(ci_hi), 3)],
        "raw_p": round(p_val, 4),
    }


def holm_bonferroni(raw_p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(raw_p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - i))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 4)
    return adj


def _run_method(
    method: str,
    tp: List[Dict[str, Any]],
    cb: Optional[HeldOutCalibrator],
    cp: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float,
    delayed_feedback: bool,
    real_ok: Optional[Dict[str, bool]] = None,
    protocol: str = "independent_clarify",
    real_ok_uncl: Optional[Dict[str, bool]] = None,
    real_tok: Optional[Dict[str, int]] = None,
    real_tok_uncl: Optional[Dict[str, int]] = None,
    n_seeds: int = 5,
    sim_fn: Any = EXACT_DRAIN_SIM,
) -> Dict[str, Any]:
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

    def _unnec_q1q2_pct(run: Dict[str, Any]) -> float:
        q1 = run["quads"].get("Q1_clear_easy", {"n": 0, "defer_pct": 0.0})
        q2 = run["quads"].get("Q2_underspec_easy", {"n": 0, "defer_pct": 0.0})
        n1, n2 = q1["n"], q2["n"]
        if n1 + n2 == 0:
            return 0.0
        def_n = n1 * (q1["defer_pct"] / 100.0) + n2 * (q2["defer_pct"] / 100.0)
        return 100.0 * def_n / (n1 + n2)

    scope_vals = [r["scope_escalation_recall_pct"] for r in rs if r["scope_escalation_recall_pct"] is not None]
    uvecs = np.mean([r["per_item_utils"] for r in rs], axis=0)
    return {
        "mean_utility": round(float(np.mean([r["mean_utility"] for r in rs])), 3),
        "acc_pct": round(float(np.mean([r["acc_pct"] for r in rs])), 2),
        "raw_answer_acc_pct": round(float(np.mean([r["raw_answer_acc_pct"] for r in rs])), 2),
        "scope_escalation_recall_pct": round(float(np.mean(scope_vals)), 2) if scope_vals else None,
        "mandatory_miss_pct": round(100.0 - float(np.mean(scope_vals)), 2) if scope_vals else None,
        "mean_queue_len": round(float(np.mean([r["mean_queue_len"] for r in rs])), 3),
        "mean_wait": round(float(np.mean([r["mean_wait"] for r in rs])), 2),
        "ask_rate_pct": round(float(np.mean([r["ask_rate_pct"] for r in rs])), 1),
        "defer_rate_pct": round(float(np.mean([r["defer_rate_pct"] for r in rs])), 1),
        "unnec_q1q2_defer_pct": round(float(np.mean([_unnec_q1q2_pct(r) for r in rs])), 1),
        "mean_generalist_tokens_eager": round(float(np.mean([r["mean_generalist_tokens_eager"] for r in rs])), 1),
        "mean_generalist_tokens_lazy": round(float(np.mean([r["mean_generalist_tokens_lazy"] for r in rs])), 1),
        "mean_total_system_tokens": round(float(np.mean([r["mean_total_system_tokens"] for r in rs])), 1),
        "mean_total_system_tokens_lazy": round(float(np.mean([r["mean_total_system_tokens_lazy"] for r in rs])), 1),
        "per_item_utils": uvecs,
    }


def _strip_uvec(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k != "per_item_utils"}


def _summarize_pool(pool_rows: List[Dict[str, Any]], policies: List[str]) -> Dict[str, Any]:
    bests = [max(r[p] for p in policies) for r in pool_rows]
    out: Dict[str, Any] = {}
    for p in policies:
        vals = [r[p] for r in pool_rows]
        regs = [b - x for b, x in zip(bests, vals)]
        wins = sum(1 for reg in regs if reg <= 1e-4)
        wi = int(np.argmax(regs))
        wrow = pool_rows[wi]
        wlbl = f"{wrow.get('suite', 'CNLI')} ({wrow['cap_regime']}, c={wrow['c_ask']})"
        out[p] = {
            "mean_util": round(float(np.mean(vals)), 3),
            "mean_regret": round(float(np.mean(regs)), 3),
            "worst_regret": round(float(regs[wi]), 3),
            "worst_cell": wlbl,
            "wins": wins,
            "n_cells": len(pool_rows),
        }
    return out


# ---------------------------------------------------------------------------
# WP2 Helper: Zero-Leakage 5-Fold OOF Adaptive Granularity Selector
# ---------------------------------------------------------------------------


def select_granularity_oof(
    cp: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float,
    protocol: str = "independent_clarify",
    real_ok_cal: Optional[Dict[str, bool]] = None,
    real_ok_uncl_cal: Optional[Dict[str, bool]] = None,
    delayed_feedback: bool = True,
    sim_fn: Any = EXACT_DRAIN_SIM,
    k_folds: int = 5,
    n_boot_per_fold: int = 2,
    fold_seed: int = 123,
) -> Dict[str, Any]:
    """Select between 2D (4 buckets) and 1D-Merged (2 buckets) strictly on cal_probed."""
    idx = list(range(len(cp)))
    rng = random.Random(fold_seed)
    rng.shuffle(idx)
    folds = [idx[i::k_folds] for i in range(k_folds)]

    mcp = rh._clone_1d_merged(cp)
    oof_diffs: List[float] = []
    oof_2d_vals: List[float] = []
    oof_1d_vals: List[float] = []

    for fi in range(k_folds):
        val_idx = folds[fi]
        tr_idx = [i for j in range(k_folds) if j != fi for i in folds[j]]
        tr2 = [cp[i] for i in tr_idx]
        tr1 = [mcp[i] for i in tr_idx]
        val2 = [cp[i] for i in val_idx]
        val1 = [mcp[i] for i in val_idx]
        cb2 = HeldOutCalibrator(tr2, zero_oracle=True)
        cb1 = HeldOutCalibrator(tr1, zero_oracle=True)

        for b in range(n_boot_per_fold):
            rb = random.Random(5000 + fi * 100 + b * 31 + int(round(c_ask * 10)) + cap * 7 + di)
            s_idx = [rb.randrange(len(val_idx)) for _ in range(150)]
            sv2 = [val2[i] for i in s_idx]
            sv1 = [val1[i] for i in s_idx]
            u2 = sim_fn(
                "Tri-VoI-MDP (Deploy-Self)", sv2, cb2,
                capacity=cap, drain_interval=di, drift_mode="sudden",
                c_ask=c_ask, c_defer_base=2.0, seed=b,
                delayed_feedback=delayed_feedback, cal_probed=tr2,
                real_specialist_ok=real_ok_cal, real_specialist_protocol=protocol,
                real_specialist_ok_unclarified=real_ok_uncl_cal,
            )["mean_utility"]
            u1 = sim_fn(
                "Tri-VoI-MDP (Deploy-Self)", sv1, cb1,
                capacity=cap, drain_interval=di, drift_mode="sudden",
                c_ask=c_ask, c_defer_base=2.0, seed=b,
                delayed_feedback=delayed_feedback, cal_probed=tr1,
                real_specialist_ok=real_ok_cal, real_specialist_protocol=protocol,
                real_specialist_ok_unclarified=real_ok_uncl_cal,
            )["mean_utility"]
            oof_2d_vals.append(float(u2))
            oof_1d_vals.append(float(u1))
            oof_diffs.append(float(u2 - u1))

    mean_diff = float(np.mean(oof_diffs))
    se_diff = float(np.std(oof_diffs, ddof=1) / math.sqrt(len(oof_diffs))) if len(oof_diffs) > 1 else 0.0
    pick_argmax = "2D" if mean_diff >= 0.0 else "1D"
    pick_half_se = "2D" if mean_diff > 0.5 * se_diff else "1D"
    return {
        "pick": pick_argmax,
        "pick_half_se": pick_half_se,
        "oof_2d_mean": round(float(np.mean(oof_2d_vals)), 4),
        "oof_1d_mean": round(float(np.mean(oof_1d_vals)), 4),
        "oof_diff": round(mean_diff, 4),
        "oof_se": round(se_diff, 4),
    }


def _stratified_subsample(cp: List[Dict[str, Any]], n_target: int, seed: int) -> List[Dict[str, Any]]:
    if n_target >= len(cp):
        return list(cp)
    rng = random.Random(seed)
    by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in cp:
        by_q[r["item"]["quadrant"]].append(r)
    n_tot = len(cp)
    chosen: List[Dict[str, Any]] = []
    remainders: List[Tuple[float, str]] = []
    for q, grp in sorted(by_q.items()):
        exact = len(grp) * n_target / float(n_tot)
        take = min(len(grp), int(math.floor(exact)))
        shuf = list(grp)
        rng.shuffle(shuf)
        chosen.extend(shuf[:take])
        remainders.append((exact - take, q))
    used_ids = {id(x) for x in chosen}
    leftover = [r for r in cp if id(r) not in used_ids]
    rng.shuffle(leftover)
    if len(chosen) < n_target:
        chosen.extend(leftover[: (n_target - len(chosen))])
    rng.shuffle(chosen)
    return chosen[:n_target]


# ---------------------------------------------------------------------------
# WP3 Helper: Zero-Leakage 5-Fold OOB Theorem-2 Counterfactual Rollout
# ---------------------------------------------------------------------------


def estimate_oob_thm2_counterfactual(
    cp: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float,
    real_ok_cal: Optional[Dict[str, bool]] = None,
    delayed_feedback: bool = False,
    sim_main: Any = simulate_stream,
    sim_s2off: Any = S2OFF_SIM,
    k_folds: int = 5,
    n_boot_per_fold: int = 3,
    stream_len: int = 180,
) -> Dict[str, Any]:
    """Strictly zero-leakage OOB estimator of Theorem 2 Stage-2 switch delta_s2 and naive delta_jg."""
    n_cal_flagged = sum(
        1 for r in cp
        if r["obs_missing"] and bool(str(r.get("clarify_q", "")).strip())
        and (not bool(r.get("post_missing", r["obs_missing"]))) and bool(r["post_ovr_conf"])
    )
    idx = list(range(len(cp)))
    rng_f = random.Random(77)
    rng_f.shuffle(idx)
    folds = [idx[i::k_folds] for i in range(k_folds)]

    oob_s2_diffs: List[float] = []
    oob_jg_diffs: List[float] = []
    for fi in range(k_folds):
        val_set = [cp[i] for i in folds[fi]]
        tr_set = [cp[i] for j in range(k_folds) if j != fi for i in folds[j]]
        cb_tr = HeldOutCalibrator(tr_set, zero_oracle=True)
        for b in range(n_boot_per_fold):
            rng_b = random.Random(300 + fi * 17 + b * 97 + int(round(c_ask * 10)))
            val_stream = [rng_b.choice(val_set) for _ in range(stream_len)]
            r_on = sim_main(
                "Tri-VoI-MDP (Deploy-Self)", val_stream, cb_tr,
                capacity=cap, drain_interval=di, drift_mode="sudden",
                c_ask=c_ask, c_defer_base=2.0, seed=b,
                delayed_feedback=delayed_feedback, cal_probed=tr_set,
                real_specialist_ok=real_ok_cal,
            )["mean_utility"]
            r_off = sim_s2off(
                "Tri-VoI-MDP (Deploy-Self)", val_stream, cb_tr,
                capacity=cap, drain_interval=di, drift_mode="sudden",
                c_ask=c_ask, c_defer_base=2.0, seed=b,
                delayed_feedback=delayed_feedback, cal_probed=tr_set,
                real_specialist_ok=real_ok_cal,
            )["mean_utility"]
            r_jg = sim_main(
                "Joint-Greedy+MDP (2C-Self)", val_stream, cb_tr,
                capacity=cap, drain_interval=di, drift_mode="sudden",
                c_ask=c_ask, c_defer_base=2.0, seed=b,
                delayed_feedback=delayed_feedback, cal_probed=tr_set,
                real_specialist_ok=real_ok_cal,
            )["mean_utility"]
            oob_s2_diffs.append(float(r_on - r_off))
            oob_jg_diffs.append(float(r_on - r_jg))

    ms2 = float(np.mean(oob_s2_diffs))
    se_s2 = float(np.std(oob_s2_diffs, ddof=1) / math.sqrt(len(oob_s2_diffs))) if len(oob_s2_diffs) > 1 else 0.0
    mjg = float(np.mean(oob_jg_diffs))
    neg_prob = float(np.mean([1.0 if d < 0.0 else 0.0 for d in oob_s2_diffs]))
    return {
        "n_cal_flagged": n_cal_flagged,
        "oob_s2_mean": round(ms2, 4),
        "oob_s2_se": round(se_s2, 4),
        "oob_s2_neg_prob": round(neg_prob, 3),
        "oob_jg_mean": round(mjg, 4),
        "guard_trigger_constrained": bool(n_cal_flagged >= 3 and ms2 < 0.0),
        "guard_trigger_unconstrained": bool(ms2 < 0.0),
    }


def _cls_metrics(y_true: Sequence[bool], y_score: Sequence[float], thresh: float = 0.0) -> Dict[str, Any]:
    y_pred = [s >= thresh for s in y_score]
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and (not yp))
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and (not yp))
    n_pos = max(1, tp + fn)
    n_neg = max(1, tn + fp)
    ba = 0.5 * (tp / n_pos + tn / n_neg)
    pos_scores = [s for yt, s in zip(y_true, y_score) if yt]
    neg_scores = [s for yt, s in zip(y_true, y_score) if not yt]
    auc = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos_scores for n in neg_scores) / max(1, len(pos_scores) * len(neg_scores))
    return {
        "n": len(y_true),
        "correct": tp + tn,
        "acc": round((tp + tn) / max(1, len(y_true)), 4),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "balanced_acc": round(ba, 4),
        "auroc": round(auc, 4),
    }


def _roc_points(y_true: Sequence[bool], y_score: Sequence[float]) -> List[Dict[str, float]]:
    pairs = sorted(zip(y_score, y_true), key=lambda z: z[0], reverse=True)
    n_pos = max(1, sum(1 for y in y_true if y))
    n_neg = max(1, len(y_true) - n_pos)
    pts = [{"fpr": 0.0, "tpr": 0.0}]
    tp = fp = 0
    for s, yt in pairs:
        if yt:
            tp += 1
        else:
            fp += 1
        pts.append({"fpr": round(fp / n_neg, 4), "tpr": round(tp / n_pos, 4), "score": round(float(s), 4)})
    return pts


# ---------------------------------------------------------------------------
# Run WP1: Unified Exact Periodic-Drain Selective Feedback on Public Domains
# ---------------------------------------------------------------------------


def run_wp1_exact_drain_public() -> Dict[str, Any]:
    t0 = time.time()
    cp_m, tp_m = rh._load_traj("mediq_test_disjoint__qwen35")
    ds_mc, ds_mt = rh._load_traj("mediq_test_disjoint__deepseek")
    rok_m_cal, rgr_m_cal = rh._real_spec_maps(ds_mc)
    rok_m, rgr_m = rh._real_spec_maps(ds_mt)
    rtok_m, rtok_mu = build_real_specialist_token_maps(ds_mt)
    cb_m = HeldOutCalibrator(cp_m, stratify_post_clear=False)

    cp_c, tp_c = rh._load_traj("contractnli_triage__qwen35")
    ds_cc, ds_ct = rh._load_traj("contractnli_triage__deepseek")
    rok_c_cal, rgr_c_cal = rh._real_spec_maps(ds_cc)
    rok_c, rgr_c = rh._real_spec_maps(ds_ct)
    rtok_c, rtok_cu = build_real_specialist_token_maps(ds_ct)
    cb_c = HeldOutCalibrator(cp_c, stratify_post_clear=False)

    eval_methods = [
        "Direct-ACT",
        "KL-PBD+ (Warm, 2C)",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        "Joint-Greedy+MDP (2C-Self)",
        "Joint-Greedy+OwnDP (2C-Self)",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Calibrated-Cascade+OwnDP (2C-Self)",
        "Tri-VoI-L2D",
        "Tri-VoI-L2D (2C-Self)",
        "Tri-VoI-MDP (Deploy-Self)",
        "Oracle",
    ]
    perm_methods = [
        "KL-PBD+ (Warm, 2C)",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        "Joint-Greedy+MDP (2C-Self)",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Tri-VoI-L2D",
        "Tri-VoI-MDP (Deploy-Self)",
    ]
    protocols = [
        ("protocol_independent_clarify", "independent_clarify"),
        ("protocol_shared_handoff", "shared_handoff"),
        ("protocol_rework_charged", "rework_charged"),
    ]
    caps = [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]

    def _eval_setup_a(cp, tp, cb, rok_cal, rgr_cal, rok, rgr, rtok, rtok_u, is_cnli: bool) -> Dict[str, Any]:
        mcp, mtp = rh._clone_1d_merged(cp), rh._clone_1d_merged(tp)
        cb_merged = HeldOutCalibrator(mcp, stratify_post_clear=False)
        dom_out: Dict[str, Any] = {}
        for pkey, proto in protocols:
            dom_out[pkey] = {}
            for rlbl, cap, di in caps:
                res_raw = {
                    m: _run_method(
                        m, tp, cb, cp, cap=cap, di=di, c_ask=1.5,
                        delayed_feedback=True, real_ok=rok, protocol=proto,
                        real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                        sim_fn=EXACT_DRAIN_SIM,
                    )
                    for m in eval_methods
                }
                u_cov = res_raw["Tri-VoI-MDP (Deploy-Self)"]["per_item_utils"]
                best_sh = max(["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"], key=lambda mk: res_raw[mk]["mean_utility"])
                best_ow = max(["Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"], key=lambda mk: res_raw[mk]["mean_utility"])
                fam_a = {
                    "vs_best_2c_shared": block_paired_bootstrap(u_cov, res_raw[best_sh]["per_item_utils"]),
                    "vs_best_2c_own": block_paired_bootstrap(u_cov, res_raw[best_ow]["per_item_utils"]),
                    "vs_tri_voi_l2d": block_paired_bootstrap(u_cov, res_raw["Tri-VoI-L2D"]["per_item_utils"]),
                }
                adja = holm_bonferroni({k: v["raw_p"] for k, v in fam_a.items()})
                for k, v in fam_a.items():
                    v["holm_p"] = adja[k]
                fam_a["vs_best_2c_shared"]["baseline"] = best_sh
                fam_a["vs_best_2c_own"]["baseline"] = best_ow
                vs_kl = block_paired_bootstrap(u_cov, res_raw["KL-PBD+ (Warm, 2C)"]["per_item_utils"])

                # Extension methods: CoVoI-Merged and zero-leakage CoVoI-Adapt
                res_merged = _run_method(
                    "Tri-VoI-MDP (Deploy-Self)", mtp, cb_merged, mcp,
                    cap=cap, di=di, c_ask=1.5, delayed_feedback=True,
                    real_ok=rok, protocol=proto, real_ok_uncl=rgr,
                    real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_DRAIN_SIM,
                )
                sel = select_granularity_oof(
                    cp, cap=cap, di=di, c_ask=1.5, protocol=proto,
                    real_ok_cal=rok_cal, real_ok_uncl_cal=rgr_cal,
                    delayed_feedback=True, sim_fn=EXACT_DRAIN_SIM,
                )
                res_adapt = res_raw["Tri-VoI-MDP (Deploy-Self)"] if sel["pick"] == "2D" else res_merged

                perm_obj = None
                if pkey == "protocol_independent_clarify" and cap == 1:
                    pv = {m: [] for m in perm_methods}
                    for pi in range(30):
                        shuf = list(tp)
                        random.Random(9100 + pi).shuffle(shuf)
                        for m in perm_methods:
                            rp = EXACT_DRAIN_SIM(
                                m, shuf, cb, capacity=cap, drain_interval=di,
                                drift_mode="sudden", c_ask=1.5, c_defer_base=2.0,
                                seed=0, delayed_feedback=True, cal_probed=cp,
                                real_specialist_ok=rok, real_specialist_protocol=proto,
                                real_specialist_ok_unclarified=rgr,
                            )
                            pv[m].append(float(rp["mean_utility"]))
                    dsa = np.asarray(pv["Tri-VoI-MDP (Deploy-Self)"], dtype=float)
                    pm_d = {}
                    for m in perm_methods:
                        arr = np.asarray(pv[m], dtype=float)
                        pm_d[m] = {
                            "mean": round(float(np.mean(arr)), 3),
                            "std": round(float(np.std(arr, ddof=1)), 3),
                            "mdp_wins_of_30": int(np.sum(dsa > arr + 1e-4)),
                            "mdp_ties_of_30": int(np.sum(np.abs(dsa - arr) <= 1e-4)),
                        }
                    perm_obj = {"n_permutations": 30, "methods": pm_d}

                dom_out[pkey][rlbl] = {
                    "methods": {k: _strip_uvec(v) for k, v in res_raw.items()},
                    "extension_methods": {
                        "CoVoI-Merged": _strip_uvec(res_merged),
                        "CoVoI-Adapt": {**_strip_uvec(res_adapt), "oof_selector": sel},
                    },
                    "family_a_primary": fam_a,
                    "vs_kl_pbd_2c": vs_kl,
                    "order_permutations_30": perm_obj,
                }
        return dom_out

    print("[WP1] Evaluating MediQ-Test-Disjoint & ContractNLI Setup A under unified exact-drain...")
    mediq_a = _eval_setup_a(cp_m, tp_m, cb_m, rok_m_cal, rgr_m_cal, rok_m, rgr_m, rtok_m, rtok_mu, False)
    cnli_a = _eval_setup_a(cp_c, tp_c, cb_c, rok_c_cal, rgr_c_cal, rok_c, rgr_c, rtok_c, rtok_cu, True)

    # Setup B (stochastic drift, DeepSeek generalist, 5 seeds) under exact-drain
    setup_b_out: Dict[str, Any] = {}
    for sname, cp_b, tp_b in [("MediQ_Setup_B", ds_mc, ds_mt), ("ContractNLI_Setup_B", ds_cc, ds_ct)]:
        cb_b = HeldOutCalibrator(cp_b, stratify_post_clear=False)
        setup_b_out[sname] = {}
        for rlbl, cap, di, ca in [("Cap=1/3, c=1.5", 1, 3, 1.5), ("Cap=2, c=1.5", 2, 2, 1.5)]:
            rm = {
                m: _run_method(m, tp_b, cb_b, cp_b, cap=cap, di=di, c_ask=ca, delayed_feedback=True, real_ok=None, n_seeds=5, sim_fn=EXACT_DRAIN_SIM)
                for m in ["KL-PBD+ (Warm, 2C)", "Joint-Greedy+MDP (2C-Self)", "Calibrated-Cascade+MDP (2C-Self)", "Tri-VoI-L2D", "Tri-VoI-MDP (Deploy-Self)"]
            }
            u_cov = rm["Tri-VoI-MDP (Deploy-Self)"]["per_item_utils"]
            best_sh = max(["Joint-Greedy+MDP (2C-Self)", "Calibrated-Cascade+MDP (2C-Self)"], key=lambda k: rm[k]["mean_utility"])
            fa = {
                "vs_best_2c_shared": block_paired_bootstrap(u_cov, rm[best_sh]["per_item_utils"]),
                "vs_tri_voi_l2d": block_paired_bootstrap(u_cov, rm["Tri-VoI-L2D"]["per_item_utils"]),
                "vs_kl_pbd_2c": block_paired_bootstrap(u_cov, rm["KL-PBD+ (Warm, 2C)"]["per_item_utils"]),
            }
            adja = holm_bonferroni({k: v["raw_p"] for k, v in fa.items()})
            for k, v in fa.items():
                v["holm_p"] = adja[k]
            setup_b_out[sname][rlbl] = {
                "methods": {k: _strip_uvec(v) for k, v in rm.items()},
                "family_a_primary": fa,
            }

    # ContractNLI Official Test Subset N=108 under exact-drain
    tp_c_108 = [r for r in tp_c if r["item"].get("source_split") == "test"]
    assert len(tp_c_108) == 108
    cnli_108: Dict[str, Any] = {}
    for pkey, proto in [("independent_clarify", "independent_clarify"), ("rework_charged", "rework_charged")]:
        cnli_108[pkey] = {}
        for rlbl, cap, di in caps:
            cnli_108[pkey][rlbl] = {
                m: _strip_uvec(_run_method(
                    m, tp_c_108, cb_c, cp_c, cap=cap, di=di, c_ask=1.5,
                    delayed_feedback=True, real_ok=rok_c, protocol=proto,
                    real_ok_uncl=rgr_c, real_tok=rtok_c, real_tok_uncl=rtok_cu,
                    sim_fn=EXACT_DRAIN_SIM,
                ))
                for m in ["KL-PBD+ (Warm, 2C)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "Calibrated-Cascade+MDP (2C-Self)", "Tri-VoI-L2D", "Tri-VoI-MDP (Deploy-Self)"]
            }

    # ContractNLI 8-cell c_ask sweep under exact-drain (Proto I & III)
    print("[WP1] Running ContractNLI 8-cell sweep (Proto I & III) under exact-drain...")
    mcp_c, mtp_c = rh._clone_1d_merged(cp_c), rh._clone_1d_merged(tp_c)
    cb_cm = HeldOutCalibrator(mcp_c, stratify_post_clear=False)
    sweep_methods = [
        ("KL-PBD+ (Warm, 2C)", "KL-PBD+"),
        ("ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "NetVoI+DP"),
        ("Joint-Greedy+MDP (2C-Self)", "Joint-Greedy+DP"),
        ("Calibrated-Cascade+MDP (2C-Self)", "Cascade+DP"),
        ("Tri-VoI-L2D", "SC-Naor (5C)"),
        ("Tri-VoI-MDP (Deploy-Self)", "CoVoI (2D)"),
    ]
    cnli_8cell_exact: Dict[str, Any] = {}
    for skey, proto in [("Protocol_I", "independent_clarify"), ("Protocol_III", "rework_charged")]:
        cells_4 = []
        cells_7 = []
        for cap_reg, cap, di in [("Cap=2", 2, 2), ("Cap=1/3", 1, 3)]:
            for ca in (0.5, 1.5, 3.0, 4.5):
                row_vals = {}
                for mk, dname in sweep_methods:
                    row_vals[dname] = _run_method(
                        mk, tp_c, cb_c, cp_c, cap=cap, di=di, c_ask=ca,
                        delayed_feedback=True, real_ok=rok_c, protocol=proto,
                        real_ok_uncl=rgr_c, sim_fn=EXACT_DRAIN_SIM,
                    )["mean_utility"]
                row_vals["CoVoI-Merged"] = _run_method(
                    "Tri-VoI-MDP (Deploy-Self)", mtp_c, cb_cm, mcp_c, cap=cap, di=di, c_ask=ca,
                    delayed_feedback=True, real_ok=rok_c, protocol=proto,
                    real_ok_uncl=rgr_c, sim_fn=EXACT_DRAIN_SIM,
                )["mean_utility"]
                sel = select_granularity_oof(
                    cp_c, cap=cap, di=di, c_ask=ca, protocol=proto,
                    real_ok_cal=rok_c_cal, delayed_feedback=True, sim_fn=EXACT_DRAIN_SIM,
                )
                row_vals["CoVoI-Adapt"] = row_vals["CoVoI (2D)"] if sel["pick"] == "2D" else row_vals["CoVoI-Merged"]
                base_meta = {"cap_regime": "Cap=2/2" if cap == 2 else "Cap=1/3", "c_ask": ca, "adapt_pick": sel["pick"]}
                cells_4.append({**base_meta, **{k: row_vals[k] for k in ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)"]}})
                cells_7.append({**base_meta, **row_vals})
        cnli_8cell_exact[skey] = {
            "cells": cells_7,
            "summary_4pool": _summarize_pool(cells_4, ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)"]),
            "summary_6pool": _summarize_pool(cells_7, ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)", "CoVoI-Merged", "CoVoI-Adapt"]),
        }

    # Physical queueing metrics at Cap=1/3 (Exact-Drain) + Feedback Delay Sensitivity (4 suites x 2 caps)
    q_metrics_exact = []
    q_m_list = [
        ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
        ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
        ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
        ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
        ("SC-Naor (5C)", "Tri-VoI-L2D"),
        ("CoVoI (Exact-Drain Dly)", "Tri-VoI-MDP (Deploy-Self)"),
    ]
    for dom_lbl, dom_obj in [("MediQ-Test-Disjoint", mediq_a), ("ContractNLI-Triage", cnli_a)]:
        ms = dom_obj["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["methods"]
        for d_lbl, mk in q_m_list:
            q_metrics_exact.append({"domain": dom_lbl, "method": d_lbl, **ms[mk]})

    sens_rows = []
    for slbl, slug, rok_s, rgr_s in [
        ("v1-Clean (Q3.5)", "v1_clean__qwen35", None, None),
        ("v2 (DeepSeek)", "v2__deepseek", None, None),
        ("MediQ-Test-Disjoint", "mediq_test_disjoint__qwen35", rok_m, rgr_m),
        ("ContractNLI-Triage", "contractnli_triage__qwen35", rok_c, rgr_c),
    ]:
        cp_s, tp_s = rh._load_traj(slug)
        cb_s = HeldOutCalibrator(cp_s, zero_oracle=True)
        for reg_lbl, cap, di in [("Cap=2/2", 2, 2), ("Cap=1/3", 1, 3)]:
            cov_imm = _run_method("Tri-VoI-MDP (Deploy-Self)", tp_s, cb_s, cp_s, cap=cap, di=di, c_ask=1.5, delayed_feedback=False, real_ok=rok_s, real_ok_uncl=rgr_s, sim_fn=simulate_stream)["mean_utility"]
            cov_rate = _run_method("Tri-VoI-MDP (Deploy-Self)", tp_s, cb_s, cp_s, cap=cap, di=di, c_ask=1.5, delayed_feedback=True, real_ok=rok_s, real_ok_uncl=rgr_s, sim_fn=simulate_stream)["mean_utility"]
            cov_ex = _run_method("Tri-VoI-MDP (Deploy-Self)", tp_s, cb_s, cp_s, cap=cap, di=di, c_ask=1.5, delayed_feedback=True, real_ok=rok_s, real_ok_uncl=rgr_s, sim_fn=EXACT_DRAIN_SIM)["mean_utility"]
            kl_rate = _run_method("KL-PBD+ (Warm, 2C)", tp_s, cb_s, cp_s, cap=cap, di=di, c_ask=1.5, delayed_feedback=False, real_ok=rok_s, real_ok_uncl=rgr_s, sim_fn=simulate_stream)["mean_utility"]
            kl_ex = _run_method("KL-PBD+ (Warm, 2C)", tp_s, cb_s, cp_s, cap=cap, di=di, c_ask=1.5, delayed_feedback=True, real_ok=rok_s, real_ok_uncl=rgr_s, sim_fn=EXACT_DRAIN_SIM)["mean_utility"]
            sens_rows.append({
                "suite": slbl, "regime": reg_lbl,
                "covoi_exact": cov_ex, "covoi_rate": cov_rate, "covoi_imm": cov_imm,
                "kl_exact": kl_ex, "kl_rate": kl_rate,
            })

    print(f"[WP1] Done in {time.time() - t0:.1f}s.")
    return {
        "mediq_setup_a": mediq_a,
        "contractnli_setup_a": cnli_a,
        "setup_b": setup_b_out,
        "contractnli_n108": cnli_108,
        "cnli_8cell_exact": cnli_8cell_exact,
        "physical_queue_cap1_3_exact": q_metrics_exact,
        "feedback_sensitivity_8cells": sens_rows,
    }


# ---------------------------------------------------------------------------
# Run WP2: CoVoI-Adapt Across 24/96/ContractNLI + N_cal Scaling Curve
# ---------------------------------------------------------------------------


def _wp2_96_worker(task: Tuple[str, str, int, int, float, Dict[str, Any], Optional[Dict[str, bool]], Optional[Tuple[Dict[str, bool], Dict[str, bool]]]]) -> Dict[str, Any]:
    lbl, slug, cap, di, ca, row, rok_cal, spec_pair = task
    cp, tp = rh._load_traj(slug)
    mcp, mtp = rh._clone_1d_merged(cp), rh._clone_1d_merged(tp)
    cb_m = HeldOutCalibrator(mcp, zero_oracle=True)
    rok, rgr = spec_pair if spec_pair is not None else (None, None)
    u_2d = float(row["vals"]["Tri-VoI-MDP (Deploy-Self)"])
    u_1d = _run_method(
        "Tri-VoI-MDP (Deploy-Self)", mtp, cb_m, mcp, cap=cap, di=di, c_ask=ca,
        delayed_feedback=False, real_ok=rok, real_ok_uncl=rgr, sim_fn=simulate_stream,
    )["mean_utility"]
    sel = select_granularity_oof(
        cp, cap=cap, di=di, c_ask=ca, protocol="independent_clarify",
        real_ok_cal=rok_cal, delayed_feedback=False, sim_fn=simulate_stream,
    )
    u_adapt = u_2d if sel["pick"] == "2D" else u_1d
    u_adapt_se = u_2d if sel["pick_half_se"] == "2D" else u_1d
    v = row["vals"]
    return {
        "suite": lbl,
        "cap_regime": "Cap=2/2" if cap == 2 else "Cap=1/3",
        "c_ask": ca,
        "NetVoI+DP": v[row["acl_2c_key"]],
        "Joint-Greedy+DP": v["Joint-Greedy+MDP (2C-Self)"],
        "Cascade+DP": v["Calibrated-Cascade+MDP (2C-Self)"],
        "CoVoI (2D)": u_2d,
        "CoVoI-Merged": u_1d,
        "CoVoI-Adapt": u_adapt,
        "CoVoI-Adapt-05SE": u_adapt_se,
        "pick": sel["pick"],
        "pick_half_se": sel["pick_half_se"],
        "oof_diff": sel["oof_diff"],
    }


def _wp2_scale_worker(task: Tuple[str, int, int, int, str, str, Optional[Dict[str, bool]], Optional[Dict[str, bool]], Optional[Dict[str, bool]], int]) -> Tuple[str, int, float, float, float, float]:
    reg_lbl, cap, di, n_cal, sname, slug, rok_c, rok_t, rgr_t, d_idx = task
    cp_full, tp_full = rh._load_traj(slug)
    mtp_full = rh._clone_1d_merged(tp_full)
    cp_sub = _stratified_subsample(cp_full, n_cal, seed=7000 + d_idx * 41 + n_cal) if n_cal < 60 else list(cp_full)
    mcp_sub = rh._clone_1d_merged(cp_sub)
    cb2 = HeldOutCalibrator(cp_sub, zero_oracle=True)
    cb1 = HeldOutCalibrator(mcp_sub, zero_oracle=True)
    u2 = _run_method(
        "Tri-VoI-MDP (Deploy-Self)", tp_full, cb2, cp_sub,
        cap=cap, di=di, c_ask=1.5, delayed_feedback=True,
        real_ok=rok_t, real_ok_uncl=rgr_t, sim_fn=EXACT_DRAIN_SIM,
    )["mean_utility"]
    u1 = _run_method(
        "Tri-VoI-MDP (Deploy-Self)", mtp_full, cb1, mcp_sub,
        cap=cap, di=di, c_ask=1.5, delayed_feedback=True,
        real_ok=rok_t, real_ok_uncl=rgr_t, sim_fn=EXACT_DRAIN_SIM,
    )["mean_utility"]
    sel = select_granularity_oof(
        cp_sub, cap=cap, di=di, c_ask=1.5, protocol="independent_clarify",
        real_ok_cal=rok_c, delayed_feedback=True, sim_fn=EXACT_DRAIN_SIM,
        n_boot_per_fold=2, fold_seed=123 + d_idx,
    )
    uad = u2 if sel["pick"] == "2D" else u1
    p2d = 1.0 if sel["pick"] == "2D" else 0.0
    return (reg_lbl, n_cal, u2, u1, uad, p2d)


def run_wp2_adaptive_granularity(wp1: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    print("[WP2] Evaluating CoVoI-Adapt across 96 canonical cells & N_cal scaling...")
    attr = json.loads((RESULTS_DIR / "attribution_and_dedup_audit.json").read_text(encoding="utf-8"))
    ds_mhc, ds_mht = rh._load_traj("mediq_holdout__deepseek")
    ds_mtdc, ds_mtdt = rh._load_traj("mediq_test_disjoint__deepseek")
    rok_mh_cal, _ = rh._real_spec_maps(ds_mhc)
    rok_mh, rgr_mh = rh._real_spec_maps(ds_mht)
    rok_mtd_cal, _ = rh._real_spec_maps(ds_mtdc)
    rok_mtd, rgr_mtd = rh._real_spec_maps(ds_mtdt)

    suites_12 = {
        "v1-Clean / Qwen3.5": ("v1_clean__qwen35", None, None),
        "v1-Noisy / Qwen3.5": ("v1_noisy__qwen35", None, None),
        "v2 / Qwen3.5": ("v2__qwen35", None, None),
        "v2 / DeepSeek-V3.2": ("v2__deepseek", None, None),
        "v2 / Hy4-preview": ("v2__hy4", None, None),
        "Public-Tri / Qwen3.5": ("public_tri__qwen35", None, None),
        "Public-Tri / DeepSeek-V3.2": ("public_tri__deepseek", None, None),
        "v3 / Qwen3.5": ("v3__qwen35", None, None),
        "v3 / DeepSeek-V3.2": ("v3__deepseek", None, None),
        "MediQ-Holdout / Q3.5->RealDS": ("mediq_holdout__qwen35", rok_mh_cal, (rok_mh, rgr_mh)),
        "MediQ-Test-Disjoint Setup A (Q3.5->RealDS)": ("mediq_test_disjoint__qwen35", rok_mtd_cal, (rok_mtd, rgr_mtd)),
        "MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)": ("mediq_test_disjoint__deepseek", None, None),
    }
    tasks_96 = []
    for row in attr["part_f_c_ask_regime_map"]:
        lbl = row["suite"]
        slug, rok_cal, spec_pair = suites_12[lbl]
        cap, di = (2, 2) if row["cap_regime"] == "Cap=2" else (1, 3)
        ca = float(row["c_ask"])
        tasks_96.append((lbl, slug, cap, di, ca, row, rok_cal, spec_pair))

    with ProcessPoolExecutor(max_workers=8) as ex:
        rows_96 = list(ex.map(_wp2_96_worker, tasks_96))

    c24_rows = [r for r in rows_96 if abs(r["c_ask"] - 1.5) < 1e-9]
    pol6 = ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)", "CoVoI-Merged", "CoVoI-Adapt"]
    pol7 = pol6 + ["CoVoI-Adapt-05SE"]

    pick_rates = {}
    for pool_name, sub in [("24_cell", c24_rows), ("96_cell", rows_96)]:
        c2 = [r for r in sub if r["cap_regime"] == "Cap=2/2"]
        c13 = [r for r in sub if r["cap_regime"] == "Cap=1/3"]
        pick_rates[pool_name] = {
            "cap2_2d_pct": round(100.0 * sum(r["pick"] == "2D" for r in c2) / len(c2), 1),
            "cap13_1d_pct": round(100.0 * sum(r["pick"] == "1D" for r in c13) / len(c13), 1),
            "cap2_means": {p: round(float(np.mean([r[p] for r in c2])), 3) for p in pol7},
            "cap13_means": {p: round(float(np.mean([r[p] for r in c13])), 3) for p in pol7},
        }

    # N_cal Scaling Curve under Unified Exact-Drain Feedback on 4 representative suites
    ds_cnc, ds_cnt = rh._load_traj("contractnli_triage__deepseek")
    rok_cn_cal, _ = rh._real_spec_maps(ds_cnc)
    rok_cn, rgr_cn = rh._real_spec_maps(ds_cnt)
    scaling_suites = [
        ("v1-Clean / Q3.5", "v1_clean__qwen35", None, None, None),
        ("v2 / DeepSeek-V3.2", "v2__deepseek", None, None, None),
        ("MediQ-Test-Disjoint / Q3.5->DS", "mediq_test_disjoint__qwen35", rok_mtd_cal, rok_mtd, rgr_mtd),
        ("ContractNLI / Q3.5->DS", "contractnli_triage__qwen35", rok_cn_cal, rok_cn, rgr_cn),
    ]
    n_grid = [24, 36, 48, 60]
    scale_tasks = []
    for reg_lbl, cap, di in [("Cap=2/2", 2, 2), ("Cap=1/3", 1, 3)]:
        for n_cal in n_grid:
            n_draws = 5 if n_cal < 60 else 1
            for sname, slug, rok_c, rok_t, rgr_t in scaling_suites:
                for d_idx in range(n_draws):
                    scale_tasks.append((reg_lbl, cap, di, n_cal, sname, slug, rok_c, rok_t, rgr_t, d_idx))

    with ProcessPoolExecutor(max_workers=8) as ex:
        scale_res = list(ex.map(_wp2_scale_worker, scale_tasks))

    grouped_scale: Dict[Tuple[str, int], List[Tuple[float, float, float, float]]] = defaultdict(list)
    for reg_lbl, n_cal, u2, u1, uad, p2d in scale_res:
        grouped_scale[(reg_lbl, n_cal)].append((u2, u1, uad, p2d))

    scaling_by_cap: Dict[str, List[Dict[str, Any]]] = {"Cap=2/2": [], "Cap=1/3": []}
    for reg_lbl in ("Cap=2/2", "Cap=1/3"):
        for n_cal in n_grid:
            pts = grouped_scale[(reg_lbl, n_cal)]
            scaling_by_cap[reg_lbl].append({
                "n_cal": n_cal,
                "mean_2d": round(float(np.mean([p[0] for p in pts])), 3),
                "mean_1d": round(float(np.mean([p[1] for p in pts])), 3),
                "mean_adapt": round(float(np.mean([p[2] for p in pts])), 3),
                "pick_2d_pct": round(100.0 * float(np.mean([p[3] for p in pts])), 1),
            })

    print(f"[WP2] Done in {time.time() - t0:.1f}s.")
    return {
        "summary_24_6pool": _summarize_pool(c24_rows, pol7),
        "summary_96_6pool": _summarize_pool(rows_96, pol7),
        "pick_rates": pick_rates,
        "rows_96": rows_96,
        "ncal_scaling": scaling_by_cap,
        "cnli_8cell_exact_6pool": {
            "Protocol_I": wp1["cnli_8cell_exact"]["Protocol_I"]["summary_6pool"],
            "Protocol_III": wp1["cnli_8cell_exact"]["Protocol_III"]["summary_6pool"],
        },
    }


# ---------------------------------------------------------------------------
# Run WP3: Theorem 2 OOB Forward Predictor & CoVoI-Guard
# ---------------------------------------------------------------------------


def _wp3_cell28_worker(task: Tuple[str, str, float, Dict[str, Any], Optional[Dict[str, bool]], Optional[Dict[str, bool]], Optional[Dict[str, bool]]]) -> Dict[str, Any]:
    lbl, sl, ca, old_c, rok_c, rok_t, rgr_t = task
    cp, tp = rh._load_traj(sl)
    cb = HeldOutCalibrator(cp, zero_oracle=True)
    u_cov = old_c["mdp_util"]
    u_jg = old_c["jg_util"]
    delta_jg = old_c["delta"]
    u_s2off = _run_method(
        "Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=1, di=3, c_ask=ca,
        delayed_feedback=False, real_ok=rok_t, real_ok_uncl=rgr_t, sim_fn=S2OFF_SIM,
    )["mean_utility"]
    delta_s2 = round(u_cov - u_s2off, 3)

    oob = estimate_oob_thm2_counterfactual(
        cp, cap=1, di=3, c_ask=ca, real_ok_cal=rok_c,
        delayed_feedback=False, sim_main=simulate_stream, sim_s2off=S2OFF_SIM,
        k_folds=5, n_boot_per_fold=3, stream_len=180,
    )
    u_guard = u_s2off if oob["guard_trigger_constrained"] else u_cov

    ex_cov = _run_method("Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=1, di=3, c_ask=ca, delayed_feedback=True, real_ok=rok_t, real_ok_uncl=rgr_t, sim_fn=EXACT_DRAIN_SIM)["mean_utility"]
    ex_off = _run_method("Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=1, di=3, c_ask=ca, delayed_feedback=True, real_ok=rok_t, real_ok_uncl=rgr_t, sim_fn=EXACT_DRAIN_S2OFF_SIM)["mean_utility"]
    ex_oob = estimate_oob_thm2_counterfactual(
        cp, cap=1, di=3, c_ask=ca, real_ok_cal=rok_c,
        delayed_feedback=True, sim_main=EXACT_DRAIN_SIM, sim_s2off=EXACT_DRAIN_S2OFF_SIM,
        k_folds=5, n_boot_per_fold=2, stream_len=180,
    )
    return {
        "suite": lbl,
        "slug": sl,
        "c_ask": ca,
        "covoi_util": u_cov,
        "jg_util": u_jg,
        "s2off_util": u_s2off,
        "guard_util": u_guard,
        "delta_jg": delta_jg,
        "delta_s2": delta_s2,
        "guard_vs_covoi": round(u_guard - u_cov, 3),
        "guard_vs_jg": round(u_guard - u_jg, 3),
        "static_margin": round(old_c["cal_pred"]["eta_ovr"] - old_c["cal_pred"]["eta_star"], 4),
        "static_pred_win": bool(old_c["cal_pred"]["predicts_mdp_wins"]),
        "posthoc_pred_win": bool(old_c["posthoc"]["predicts_mdp_wins"]),
        "ex_s2_delta": round(ex_cov - ex_off, 3),
        "ex_oob_s2_mean": ex_oob["oob_s2_mean"],
        **oob,
    }


def _wp3_guard96_worker(task: Tuple[Dict[str, Any], str, int, int, float, Optional[bool], Optional[Dict[str, bool]], Optional[Dict[str, bool]], Optional[Dict[str, bool]]]) -> Dict[str, Any]:
    r, slug, cap, di, ca, pre_trig, rok_c, rok_t, rgr_t = task
    cp, tp = rh._load_traj(slug)
    cb = HeldOutCalibrator(cp, zero_oracle=True)
    if pre_trig is not None:
        trig = pre_trig
    else:
        oob_r = estimate_oob_thm2_counterfactual(
            cp, cap=cap, di=di, c_ask=ca, real_ok_cal=rok_c,
            delayed_feedback=False, sim_main=simulate_stream, sim_s2off=S2OFF_SIM,
            k_folds=5, n_boot_per_fold=2, stream_len=180,
        )
        trig = oob_r["guard_trigger_constrained"]
    if trig:
        u_g = _run_method(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb, cp, cap=cap, di=di, c_ask=ca,
            delayed_feedback=False, real_ok=rok_t, real_ok_uncl=rgr_t, sim_fn=S2OFF_SIM,
        )["mean_utility"]
    else:
        u_g = r["CoVoI (2D)"]
    return {**r, "CoVoI-Guard": u_g, "guard_triggered": trig}


def run_wp3_thm2_oob_and_guard(wp2: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    print("[WP3] Running 28-cell Theorem 2 OOB forward predictor & closed-loop CoVoI-Guard...")
    hard = json.loads((OUT_DIR / "paper_hardening_offline.json").read_text(encoding="utf-8"))
    old_b2 = {(c["suite"], c["c_ask"]): c for c in hard["b2_prop5b_audit_and_intervention"]["all_28_cells"]}

    ds_maps = {}
    for sl, dsl in [
        ("public_tri__qwen35", "public_tri__deepseek"),
        ("mediq_holdout__qwen35", "mediq_holdout__deepseek"),
        ("mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek"),
        ("contractnli_triage__qwen35", "contractnli_triage__deepseek"),
    ]:
        dc, dt = rh._load_traj(dsl)
        ds_maps[sl] = (rh._real_spec_maps(dc), rh._real_spec_maps(dt))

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

    tasks_28 = []
    for lbl, sl in suites_14:
        (rok_c, _), (rok_t, rgr_t) = ds_maps.get(sl, ((None, None), (None, None)))
        for ca in (1.5, 3.0):
            tasks_28.append((lbl, sl, ca, old_b2[(lbl, ca)], rok_c, rok_t, rgr_t))

    with ProcessPoolExecutor(max_workers=8) as ex:
        cells_28 = list(ex.map(_wp3_cell28_worker, tasks_28))

    exact_s2_targets = [c["ex_s2_delta"] >= 0.0 for c in cells_28]
    exact_s2_scores = [c["ex_oob_s2_mean"] for c in cells_28]

    y_s2 = [c["delta_s2"] >= 0.0 for c in cells_28]
    y_jg = [c["delta_jg"] >= 0.0 for c in cells_28]
    s_oob_s2 = [c["oob_s2_mean"] for c in cells_28]
    s_oob_jg = [c["oob_jg_mean"] for c in cells_28]
    s_static = [c["static_margin"] for c in cells_28]

    act_idx = [i for i, c in enumerate(cells_28) if c["n_cal_flagged"] >= 3]
    trig_vals = [c["guard_vs_covoi"] for c in cells_28 if c["guard_trigger_constrained"]]
    summary_28 = {
        "static_to_jg": _cls_metrics(y_jg, s_static),
        "static_to_s2": _cls_metrics(y_s2, s_static),
        "naive_oob_jg_to_jg": _cls_metrics(y_jg, s_oob_jg),
        "thm2_oob_s2_to_s2": _cls_metrics(y_s2, s_oob_s2),
        "thm2_oob_s2_to_jg": _cls_metrics(y_jg, s_oob_s2),
        "thm2_oob_s2_to_s2_exact_drain": _cls_metrics(exact_s2_targets, exact_s2_scores),
        "identifiable_24": {
            "n": len(act_idx),
            "naive_oob_jg_to_jg": _cls_metrics([y_jg[i] for i in act_idx], [s_oob_jg[i] for i in act_idx]),
            "thm2_oob_s2_to_s2": _cls_metrics([y_s2[i] for i in act_idx], [s_oob_s2[i] for i in act_idx]),
            "thm2_oob_s2_to_jg": _cls_metrics([y_jg[i] for i in act_idx], [s_oob_s2[i] for i in act_idx]),
        },
        "roc_curves": {
            "thm2_oob_s2_to_s2": _roc_points(y_s2, s_oob_s2),
            "thm2_oob_s2_to_jg": _roc_points(y_jg, s_oob_s2),
            "naive_oob_jg_to_jg": _roc_points(y_jg, s_oob_jg),
        },
        "guard_28_summary": {
            "covoi_mean": round(float(np.mean([c["covoi_util"] for c in cells_28])), 3),
            "guard_mean": round(float(np.mean([c["guard_util"] for c in cells_28])), 3),
            "jg_mean": round(float(np.mean([c["jg_util"] for c in cells_28])), 3),
            "triggered_n": len(trig_vals),
            "triggered_mean_gain_vs_covoi": round(float(np.mean(trig_vals)), 3) if trig_vals else 0.0,
            "covoi_worst_loss_vs_jg": round(float(min(c["delta_jg"] for c in cells_28)), 3),
            "guard_worst_loss_vs_jg": round(float(min(c["guard_vs_jg"] for c in cells_28)), 3),
            "covoi_losses_count_vs_jg": sum(1 for c in cells_28 if c["delta_jg"] < 0),
            "guard_losses_count_vs_jg": sum(1 for c in cells_28 if c["guard_vs_jg"] < 0),
        },
    }

    suite_map_96 = {
        "v1-Clean / Qwen3.5": ("v1_clean__qwen35", None, None),
        "v1-Noisy / Qwen3.5": ("v1_noisy__qwen35", None, None),
        "v2 / Qwen3.5": ("v2__qwen35", None, None),
        "v2 / DeepSeek-V3.2": ("v2__deepseek", None, None),
        "v2 / Hy4-preview": ("v2__hy4", None, None),
        "Public-Tri / Qwen3.5": ("public_tri__qwen35", None, None),
        "Public-Tri / DeepSeek-V3.2": ("public_tri__deepseek", None, None),
        "v3 / Qwen3.5": ("v3__qwen35", None, None),
        "v3 / DeepSeek-V3.2": ("v3__deepseek", None, None),
        "MediQ-Holdout / Q3.5->RealDS": ("mediq_holdout__qwen35", ds_maps["mediq_holdout__qwen35"][0][0], ds_maps["mediq_holdout__qwen35"][1]),
        "MediQ-Test-Disjoint Setup A (Q3.5->RealDS)": ("mediq_test_disjoint__qwen35", ds_maps["mediq_test_disjoint__qwen35"][0][0], ds_maps["mediq_test_disjoint__qwen35"][1]),
        "MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)": ("mediq_test_disjoint__deepseek", None, None),
    }
    oob_by_slug = {(c["slug"], c["c_ask"]): c for c in cells_28}
    tasks_96g = []
    for r in wp2["rows_96"]:
        lbl = r["suite"]
        slug, rok_c, sp = suite_map_96[lbl]
        rok_t, rgr_t = sp if sp is not None else (None, None)
        cap, di = (2, 2) if r["cap_regime"] == "Cap=2/2" else (1, 3)
        ca = float(r["c_ask"])
        pre_trig = oob_by_slug[(slug, ca)]["guard_trigger_constrained"] if (cap == 1 and (slug, ca) in oob_by_slug) else None
        tasks_96g.append((r, slug, cap, di, ca, pre_trig, rok_c, rok_t, rgr_t))

    with ProcessPoolExecutor(max_workers=8) as ex:
        rows_96_guard = list(ex.map(_wp3_guard96_worker, tasks_96g))

    pols_guard = ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)", "CoVoI-Merged", "CoVoI-Adapt", "CoVoI-Guard"]
    pols_4g = ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI-Guard"]
    c24_g = [r for r in rows_96_guard if abs(r["c_ask"] - 1.5) < 1e-9]

    print(f"[WP3] Done in {time.time() - t0:.1f}s.")
    return {
        "cells_28": cells_28,
        "summary_28": summary_28,
        "rows_96_with_guard": rows_96_guard,
        "summary_24_7pool": _summarize_pool(c24_g, pols_guard),
        "summary_96_7pool": _summarize_pool(rows_96_guard, pols_guard),
        "summary_96_4pool_guard": _summarize_pool(rows_96_guard, pols_4g),
        "guard_96_trigger_count": sum(1 for r in rows_96_guard if r["guard_triggered"]),
    }


def _write_markdown_summary(res: Dict[str, Any]) -> None:
    wp1 = res["wp1_exact_drain_public"]
    wp2 = res["wp2_adaptive_granularity"]
    wp3 = res["wp3_thm2_oob_and_guard"]
    md = [
        "# CoVoI v2 Upgrade Verification (WP1 + WP2 + WP3)",
        "",
        "## WP1: Unified Exact Periodic-Drain Selective Feedback (Table 2 Main Protocol)",
    ]
    cols = [
        ("MediQ I(2/2)", wp1["mediq_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]),
        ("MediQ I(1/3)", wp1["mediq_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]),
        ("MediQ II(2/2)", wp1["mediq_setup_a"]["protocol_shared_handoff"]["Cap=2, c=1.5"]),
        ("MediQ II(1/3)", wp1["mediq_setup_a"]["protocol_shared_handoff"]["Cap=1/3, c=1.5"]),
        ("CNLI I(2/2)", wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=2, c=1.5"]),
        ("CNLI I(1/3)", wp1["contractnli_setup_a"]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]),
        ("CNLI II(1/3)", wp1["contractnli_setup_a"]["protocol_shared_handoff"]["Cap=1/3, c=1.5"]),
        ("CNLI III(1/3)", wp1["contractnli_setup_a"]["protocol_rework_charged"]["Cap=1/3, c=1.5"]),
    ]
    for cname, obj in cols:
        ms = obj["methods"]
        ext = obj["extension_methods"]
        md.append(
            f"- **{cname}**: CoVoI={ms['Tri-VoI-MDP (Deploy-Self)']['mean_utility']:.3f} | "
            f"KL-PBD+={ms['KL-PBD+ (Warm, 2C)']['mean_utility']:.3f} | "
            f"Cascade+DP={ms['Calibrated-Cascade+MDP (2C-Self)']['mean_utility']:.3f} | "
            f"JG+DP={ms['Joint-Greedy+MDP (2C-Self)']['mean_utility']:.3f} | "
            f"SC-Naor={ms['Tri-VoI-L2D']['mean_utility']:.3f} | "
            f"Holm vs L2D={obj['family_a_primary']['vs_tri_voi_l2d']['holm_p']:.4f} | "
            f"Adapt({ext['CoVoI-Adapt']['oof_selector']['pick']})={ext['CoVoI-Adapt']['mean_utility']:.3f}"
        )

    md.extend(["", "## WP2: CoVoI-Adapt (Zero-Leakage 5-Fold OOF) & N_cal Scaling"])
    md.append(f"- **24-cell pool**: {wp2['summary_24_6pool']}")
    md.append(f"- **96-cell pool**: {wp2['summary_96_6pool']}")
    md.append(f"- **Pick rates**: {wp2['pick_rates']}")
    md.append(f"- **N_cal scaling**: {wp2['ncal_scaling']}")

    md.extend(["", "## WP3: Theorem 2 OOB Predictor & CoVoI-Guard"])
    s28 = wp3["summary_28"]
    md.append(f"- **Static plug-in -> JG**: {s28['static_to_jg']}")
    md.append(f"- **Naive OOB_JG -> JG**: {s28['naive_oob_jg_to_jg']}")
    md.append(f"- **Thm2 OOB_S2 -> S2 (ALL 28)**: {s28['thm2_oob_s2_to_s2']}")
    md.append(f"- **Thm2 OOB_S2 -> JG (ALL 28)**: {s28['thm2_oob_s2_to_jg']}")
    md.append(f"- **Thm2 OOB_S2 -> S2 (Exact-Drain 28)**: {s28['thm2_oob_s2_to_s2_exact_drain']}")
    md.append(f"- **CoVoI-Guard 28-cell**: {s28['guard_28_summary']}")
    md.append(f"- **7-policy 96-cell**: {wp3['summary_96_7pool']}")
    (OUT_DIR / "paper_v2_upgrades.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    wp1 = run_wp1_exact_drain_public()
    wp2 = run_wp2_adaptive_granularity(wp1)
    wp3 = run_wp3_thm2_oob_and_guard(wp2)
    res = {
        "wp1_exact_drain_public": wp1,
        "wp2_adaptive_granularity": wp2,
        "wp3_thm2_oob_and_guard": wp3,
    }
    (OUT_DIR / "paper_v2_upgrades.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_summary(res)
    print(f"Wrote {OUT_DIR / 'paper_v2_upgrades.json'} and .md")


if __name__ == "__main__":
    main()
