"""Genuine offline end-to-end reproducer for IJCAI 2027 tables, figures, and statistical CIs.

Executes HeldOutCalibrator, solve_3action_mdp_shadow_prices, simulate_stream,
block-paired bootstrap, Holm-Bonferroni correction, theory verification, and figure/table
generation strictly offline (zero API keys, zero SQLite caches, zero network calls).
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import socket
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from canonical_suites import assert_canonical_12_unique
from controller import (
    HeldOutCalibrator,
    build_real_specialist_token_maps,
    evaluate_diagnosis_metrics,
    simulate_stream,
)
from generate_ijcai_figures import generate_figures
from generate_ijcai_tables import generate_tables
from verify_theory_package import run_theory_package

RELEASE_VERSION = "2026-11-29.1"
RELEASE_DATE = "2026-11-29"


def _disable_outbound_network() -> None:
    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Outbound network is disabled during offline reproduction.")

    socket.socket.connect = _blocked  # type: ignore[method-assign]
    socket.create_connection = _blocked  # type: ignore[assignment]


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
        "mean_diff": round(mean_diff, 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "boot_p": round(p_val, 4),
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


def _post_missing_metrics(probed: List[Dict[str, Any]]) -> Dict[str, Any]:
    sub = [r for r in probed if r["obs_missing"]]
    tp = fp = fn = tn = 0
    unparsed_cnt = 0
    for r in sub:
        if not bool(r.get("post_missing_parsed", True)):
            unparsed_cnt += 1
        true_ni = not bool(r["oracle_revealed"])
        pred_ni = bool(r.get("post_missing", False))
        if pred_ni and true_ni:
            tp += 1
        elif pred_ni and not true_ni:
            fp += 1
        elif not pred_ni and true_ni:
            fn += 1
        else:
            tn += 1
    tot = max(1, len(sub))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
    return {
        "n_obs_missing": len(sub),
        "true_no_info": tp + fn,
        "pred_post_missing": tp + fp,
        "unparsed_fallback_to_obs": unparsed_cnt,
        "agreement_pct": round(100.0 * (tp + tn) / tot, 2),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
    }


def _load_traj(traj_dir: Path, slug: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    data = json.loads((traj_dir / f"{slug}.json").read_text(encoding="utf-8"))
    return data["cal"], data["test"]


def _mean_5(
    method: str,
    cal_p: List[Dict[str, Any]],
    test_p: List[Dict[str, Any]],
    calib: HeldOutCalibrator,
    cap: int,
    di: int,
    c_ask: float,
    c_def: float = 2.0,
    real_ok: Optional[Dict[str, bool]] = None,
    real_tok: Optional[Dict[str, int]] = None,
    real_tok_uncl: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    eff_seeds = 1 if real_ok is not None else 5
    rs = [
        simulate_stream(
            method,
            test_p,
            calib,
            capacity=cap,
            drain_interval=di,
            drift_mode="sudden",
            c_ask=c_ask,
            c_defer_base=c_def,
            seed=s,
            cal_probed=cal_p,
            real_specialist_ok=real_ok,
            real_specialist_tokens=real_tok,
            real_specialist_tokens_unclarified=real_tok_uncl,
        )
        for s in range(eff_seeds)
    ]
    scope_vals = [r["scope_escalation_recall_pct"] for r in rs if r["scope_escalation_recall_pct"] is not None]
    return {
        "mean_utility": round(float(np.mean([r["mean_utility"] for r in rs])), 3),
        "acc_pct": round(float(np.mean([r["acc_pct"] for r in rs])), 2),
        "raw_answer_acc_pct": round(float(np.mean([r["raw_answer_acc_pct"] for r in rs])), 2),
        "scope_escalation_recall_pct": round(float(np.mean(scope_vals)), 2) if scope_vals else None,
        "mean_realized_tokens": round(float(np.mean([r["mean_realized_tokens"] for r in rs])), 1),
        "mean_generalist_tokens_eager": round(float(np.mean([r["mean_generalist_tokens_eager"] for r in rs])), 1),
        "mean_generalist_tokens_lazy": round(float(np.mean([r["mean_generalist_tokens_lazy"] for r in rs])), 1),
        "mean_specialist_tokens": round(float(np.mean([r["mean_specialist_tokens"] for r in rs])), 1),
        "mean_total_system_tokens": round(float(np.mean([r["mean_total_system_tokens"] for r in rs])), 1),
        "mean_total_system_tokens_lazy": round(float(np.mean([r["mean_total_system_tokens_lazy"] for r in rs])), 1),
    }


def _stat_entry(ov: np.ndarray, bv: np.ndarray, lbl: str, fn: str, fs: int) -> Dict[str, Any]:
    bp = block_paired_bootstrap(ov, bv, block_size=6, n_boot=3000, seed=2029)
    return {
        "comparison": lbl,
        "delta_mean": round(float(np.mean(ov - bv)), 3),
        "ci95": [round(float(bp["ci95"][0]), 3), round(float(bp["ci95"][1]), 3)],
        "raw_p": float(bp["boot_p"]),
        "holm_p": float(bp["boot_p"]),
        "family_name": fn,
        "family_size": fs,
        "global_family_name": "family_c_global_setup",
        "global_family_size": 0,
        "global_holm_p": float(bp["boot_p"]),
        "block_size": 6,
        "n_boot": 3000,
    }


def _mediq_setup_worker(
    args_tuple: Tuple[
        str,
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        Optional[Dict[str, bool]],
        str,
        Optional[Dict[str, bool]],
        Optional[Dict[str, int]],
        Optional[Dict[str, int]],
        bool,
        int,
        int,
    ],
) -> Tuple[str, Dict[str, Any]]:
    skey, cp, tp, real_ok, proto, real_ok_uncl, real_tok, real_tok_uncl, is_det, n_seeds, n_perm = args_tuple
    eval_methods = [
        "Direct-ACT",
        "KL-PBD+ (Warm)",
        "KL-PBD+ (Warm, 2C)",
        "ACL-2026-VoI (Live)+Full-Defer+Naor",
        "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        "Joint-Greedy+Naor",
        "Joint-Greedy+Naor (2C-Self)",
        "Joint-Greedy+MDP (2C-Self)",
        "Joint-Greedy+OwnDP (2C-Self)",
        "Calibrated-Cascade+Naor",
        "Calibrated-Cascade+Naor (2C-Self)",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Calibrated-Cascade+OwnDP (2C-Self)",
        "Tri-VoI-L2D",
        "Tri-VoI-L2D (2C-Self)",
        "Tri-VoI-MDP (Oracle-NoInfo Diag)",
        "Tri-VoI-MDP (Deploy-Self)",
        "Oracle",
    ]
    perm_methods = [
        "KL-PBD+ (Warm)",
        "KL-PBD+ (Warm, 2C)",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        "Joint-Greedy+MDP (2C-Self)",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Tri-VoI-L2D (2C-Self)",
        "Tri-VoI-MDP (Deploy-Self)",
    ]
    regimes = [
        ("Cap=2, c=1.5", 2, 2, 1.5, 2.0),
        ("Cap=2, c=3.0", 2, 2, 3.0, 2.0),
        ("Cap=1/3, c=1.5", 1, 3, 1.5, 2.0),
        ("Cap=1/3, c=3.0", 1, 3, 3.0, 2.0),
    ]
    eff_seeds = 1 if is_det else max(1, int(n_seeds))
    calib = HeldOutCalibrator(cp, stratify_post_clear=False)
    out: Dict[str, Any] = {
        "_meta": {
            "deterministic_specialist": bool(is_det),
            "specialist_stochastic": not bool(is_det),
            "n_seeds": eff_seeds,
            "specialist_protocol": proto if real_ok is not None else "synthetic_drift",
            "n_permutations": int(n_perm),
        }
    }
    g_raw: Dict[str, float] = {}
    g_refs: Dict[str, Dict[str, Any]] = {}
    for r_lbl, cap, di, c_ask, c_def in regimes:
        raw: Dict[str, List[Dict[str, Any]]] = {m: [] for m in eval_methods}
        for s in range(eff_seeds):
            for m in eval_methods:
                raw[m].append(
                    simulate_stream(
                        m, tp, calib, capacity=cap, drain_interval=di, drift_mode="sudden",
                        c_ask=c_ask, c_defer_base=c_def, seed=s, cal_probed=cp,
                        real_specialist_ok=real_ok, real_specialist_protocol=proto,
                        real_specialist_ok_unclarified=real_ok_uncl,
                        real_specialist_tokens=real_tok,
                        real_specialist_tokens_unclarified=real_tok_uncl,
                    )
                )
        rows: Dict[str, Any] = {}
        uvecs: Dict[str, np.ndarray] = {}
        for m in eval_methods:
            rs = raw[m]
            sc_v = [r["scope_escalation_recall_pct"] for r in rs if r["scope_escalation_recall_pct"] is not None]
            uvecs[m] = np.mean([r["per_item_utils"] for r in rs], axis=0)
            rows[m] = {
                "mean_utility": round(float(np.mean([r["mean_utility"] for r in rs])), 3),
                "acc_pct": round(float(np.mean([r["acc_pct"] for r in rs])), 2),
                "raw_answer_acc_pct": round(float(np.mean([r["raw_answer_acc_pct"] for r in rs])), 2),
                "scope_escalation_recall_pct": round(float(np.mean(sc_v)), 2) if sc_v else None,
                "ask_rate_pct": round(float(np.mean([r["ask_rate_pct"] for r in rs])), 1),
                "defer_rate_pct": round(float(np.mean([r["defer_rate_pct"] for r in rs])), 1),
                "mean_realized_tokens": round(float(np.mean([r["mean_realized_tokens"] for r in rs])), 1),
                "mean_generalist_tokens_eager": round(float(np.mean([r["mean_generalist_tokens_eager"] for r in rs])), 1),
                "mean_generalist_tokens_lazy": round(float(np.mean([r["mean_generalist_tokens_lazy"] for r in rs])), 1),
                "mean_specialist_tokens": round(float(np.mean([r["mean_specialist_tokens"] for r in rs])), 1),
                "mean_total_system_tokens": round(float(np.mean([r["mean_total_system_tokens"] for r in rs])), 1),
                "mean_total_system_tokens_lazy": round(float(np.mean([r["mean_total_system_tokens_lazy"] for r in rs])), 1),
                "empty_clarify_q_blocked_cnt": int(rs[0].get("empty_clarify_q_blocked_cnt", 0)),
            }
        best_sh = max(["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"], key=lambda mk: rows[mk]["mean_utility"])
        best_ow = max(["Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"], key=lambda mk: rows[mk]["mean_utility"])
        dsv = uvecs["Tri-VoI-MDP (Deploy-Self)"]
        fam_a = {
            "vs_best_2c_shared": _stat_entry(dsv, uvecs[best_sh], f"Tri-VoI-MDP (Deploy-Self) vs {best_sh}", "family_a_regime_primary", 3),
            "vs_best_2c_own": _stat_entry(dsv, uvecs[best_ow], f"Tri-VoI-MDP (Deploy-Self) vs {best_ow}", "family_a_regime_primary", 3),
            "vs_tri_voi_l2d": _stat_entry(dsv, uvecs["Tri-VoI-L2D"], "Tri-VoI-MDP (Deploy-Self) vs Tri-VoI-L2D", "family_a_regime_primary", 3),
        }
        adja = holm_bonferroni({k: v["raw_p"] for k, v in fam_a.items()})
        for k, v in fam_a.items():
            v["holm_p"] = adja[k]
            g_raw[f"{r_lbl}::A::{k}"] = v["raw_p"]
            g_refs[f"{r_lbl}::A::{k}"] = v
        fam_b = {
            fk: _stat_entry(uvecs[mm], uvecs[nm], f"{mm} vs {nm}", "family_b_mdp_vs_naor_2c_self", 4)
            for fk, mm, nm in [
                ("tri_voi", "Tri-VoI-MDP (Deploy-Self)", "Tri-VoI-L2D (2C-Self)"),
                ("cc", "Calibrated-Cascade+MDP (2C-Self)", "Calibrated-Cascade+Naor (2C-Self)"),
                ("jg", "Joint-Greedy+MDP (2C-Self)", "Joint-Greedy+Naor (2C-Self)"),
                ("acl", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)"),
            ]
        }
        adjb = holm_bonferroni({k: v["raw_p"] for k, v in fam_b.items()})
        for k, v in fam_b.items():
            v["holm_p"] = adjb[k]
            g_raw[f"{r_lbl}::B::{k}"] = v["raw_p"]
            g_refs[f"{r_lbl}::B::{k}"] = v
        perm_sum = None
        if n_perm > 0:
            pv = {m: [] for m in perm_methods}
            for pi in range(n_perm):
                shuf = list(tp)
                random.Random(9100 + pi).shuffle(shuf)
                for m in perm_methods:
                    rp = simulate_stream(
                        m, shuf, calib, capacity=cap, drain_interval=di, drift_mode="sudden",
                        c_ask=c_ask, c_defer_base=c_def, seed=0 if is_det else (pi % eff_seeds),
                        cal_probed=cp, real_specialist_ok=real_ok, real_specialist_protocol=proto,
                        real_specialist_ok_unclarified=real_ok_uncl,
                        real_specialist_tokens=real_tok, real_specialist_tokens_unclarified=real_tok_uncl,
                    )
                    pv[m].append(float(rp["mean_utility"]))
            dsa = np.asarray(pv["Tri-VoI-MDP (Deploy-Self)"], dtype=float)
            pm_d = {}
            for m in perm_methods:
                arr = np.asarray(pv[m], dtype=float)
                p05, p95 = np.percentile(arr, [5.0, 95.0])
                pm_d[m] = {
                    "mean": round(float(np.mean(arr)), 3),
                    "std": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0.0,
                    "p05_p95": [round(float(p05), 3), round(float(p95), 3)],
                    "mdp_wins_of_30": int(np.sum(dsa > arr + 1e-4)),
                    "mdp_ties_of_30": int(np.sum(np.abs(dsa - arr) <= 1e-4)),
                }
            perm_sum = {"n_permutations": n_perm, "methods": pm_d}
        robj: Dict[str, Any] = {
            "deterministic_specialist": bool(is_det),
            "specialist_protocol": proto if real_ok is not None else "synthetic_drift",
            "n_seeds": eff_seeds,
            "methods": rows,
            "family_a_primary": fam_a,
            "family_b_mdp_vs_naor_2c_self": fam_b,
            "summary": {
                "best_2c_shared_name": best_sh,
                "deploy_self_vs_best_2c_shared": fam_a["vs_best_2c_shared"]["delta_mean"],
                "boot_p_vs_best_2c_shared": fam_a["vs_best_2c_shared"]["raw_p"],
                "holm_p_vs_best_2c_shared": fam_a["vs_best_2c_shared"]["holm_p"],
                "ci95_vs_best_2c_shared": fam_a["vs_best_2c_shared"]["ci95"],
                "best_2c_own_name": best_ow,
                "deploy_self_vs_best_2c_own": fam_a["vs_best_2c_own"]["delta_mean"],
                "boot_p_vs_best_2c_own": fam_a["vs_best_2c_own"]["raw_p"],
                "holm_p_vs_best_2c_own": fam_a["vs_best_2c_own"]["holm_p"],
                "ci95_vs_best_2c_own": fam_a["vs_best_2c_own"]["ci95"],
                "deploy_self_vs_l2d": fam_a["vs_tri_voi_l2d"]["delta_mean"],
                "boot_p_vs_l2d": fam_a["vs_tri_voi_l2d"]["raw_p"],
                "holm_p_vs_l2d": fam_a["vs_tri_voi_l2d"]["holm_p"],
                "ci95_vs_l2d": fam_a["vs_tri_voi_l2d"]["ci95"],
            },
        }
        if perm_sum is not None:
            robj["order_permutations_30"] = perm_sum
        out[r_lbl] = robj
    adj_g = holm_bonferroni(g_raw)
    for gk, ref in g_refs.items():
        ref["global_family_size"] = len(g_raw)
        ref["global_holm_p"] = adj_g[gk]
    return skey, out


def _recompute_mediq_test_disjoint(traj_dir: Path, out_dir: Path, workers: int = 1) -> Dict[str, Any]:
    q35_cal, q35_test = _load_traj(traj_dir, "mediq_test_disjoint__qwen35")
    ds_cal, ds_test = _load_traj(traj_dir, "mediq_test_disjoint__deepseek")
    ds_ok_post = {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in ds_test
    }
    ds_ok_greedy = {r["item"]["qid"]: (r["greedy_ans"] == r["item"]["gold"]) for r in ds_test}
    ds_tok_post, ds_tok_greedy = build_real_specialist_token_maps(ds_test)
    offline_collection_tokens = {
        "qwen35_cal_tokens": int(sum(int(r.get("tokens", 0)) for r in q35_cal)),
        "qwen35_test_tokens": int(sum(int(r.get("tokens", 0)) for r in q35_test)),
        "deepseek_cal_tokens": int(sum(int(r.get("tokens", 0)) for r in ds_cal)),
        "deepseek_test_tokens": int(sum(int(r.get("tokens", 0)) for r in ds_test)),
        "total_cached_collection_tokens": int(sum(int(r.get("tokens", 0)) for r in (q35_cal + q35_test + ds_cal + ds_test))),
    }
    tasks = [
        ("ind", q35_cal, q35_test, ds_ok_post, "independent_clarify", ds_ok_greedy, ds_tok_post, ds_tok_greedy, True, 1, 30),
        ("shd", q35_cal, q35_test, ds_ok_post, "shared_handoff", ds_ok_greedy, ds_tok_post, ds_tok_greedy, True, 1, 30),
        ("rwk", q35_cal, q35_test, ds_ok_post, "rework_charged", ds_ok_greedy, ds_tok_post, ds_tok_greedy, True, 1, 30),
        ("dsg", ds_cal, ds_test, None, "independent_clarify", None, None, None, False, 5, 0),
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(4, workers)) as ex:
            res_map = dict(ex.map(_mediq_setup_worker, tasks))
    else:
        res_map = dict(_mediq_setup_worker(t) for t in tasks)
    p_ind, p_shd, p_rwk, p_dsg = res_map["ind"], res_map["shd"], res_map["rwk"], res_map["dsg"]

    payload = {
        "schema_version": "mediq_test_disjoint_eval_v2",
        "budget": {"live_calls": 0, "cached_hits": 0, "estimated_rmb": 0.0},
        "offline_collection_tokens": offline_collection_tokens,
        "multiple_comparison_families": {
            "family_a": {"name": "family_a_regime_primary", "size": 3},
            "family_b": {"name": "family_b_mdp_vs_naor_2c_self", "size": 4},
            "family_c": {"name": "family_c_global_setup", "size": 28},
        },
        "diagnosis": {
            "Qwen/Qwen3.5-35B-A3B": evaluate_diagnosis_metrics(q35_test),
            "deepseek-ai/DeepSeek-V3.2": evaluate_diagnosis_metrics(ds_test),
        },
        "post_missing_audit": {
            "Qwen/Qwen3.5-35B-A3B": _post_missing_metrics(q35_test),
            "deepseek-ai/DeepSeek-V3.2": _post_missing_metrics(ds_test),
        },
        "protocol_independent_clarify": p_ind,
        "protocol_shared_handoff": p_shd,
        "protocol_rework_charged": p_rwk,
        "setup_qwen35_to_real_ds": p_ind,
        "setup_deepseek_generalist": p_dsg,
    }
    (out_dir / "mediq_test_disjoint_eval.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _attr_suite_worker(task: Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], bool, Optional[Dict[str, bool]], Optional[Dict[str, int]], bool, bool]) -> Dict[str, Any]:
    lbl, cp, tp, live_acl, real_ok, real_tok, strat, is_det = task
    eff_seeds = 1 if is_det else 5
    cb = HeldOutCalibrator(cp, stratify_post_clear=strat)
    acl_naor = "ACL-2026-VoI (Live)+Full-Defer+Naor" if live_acl else "ACL-2026-VoI+Full-Defer+Naor"
    acl_mdp = "ACL-2026-VoI (Live)+Full-Defer+MDP" if live_acl else "ACL-2026-VoI+Full-Defer+MDP"
    acl_2c_naor = "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)" if live_acl else "ACL-2026-VoI+Full-Defer+Naor (2C-Self)"
    acl_2c = "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)" if live_acl else "ACL-2026-VoI+Full-Defer+MDP (2C-Self)"

    memo: Dict[Tuple[str, int, int, float], Dict[str, Any]] = {}

    def _gm(mn: str, cap_v: int, di_v: int, ca_v: float) -> Dict[str, Any]:
        mk = (mn, cap_v, di_v, ca_v)
        if mk not in memo:
            runs = [
                simulate_stream(
                    mn, tp, cb, capacity=cap_v, drain_interval=di_v, c_ask=ca_v,
                    seed=s, cal_probed=cp, real_specialist_ok=real_ok, real_specialist_tokens=real_tok,
                )
                for s in range(eff_seeds)
            ]
            memo[mk] = {
                "mean_utility": round(float(np.mean([r["mean_utility"] for r in runs])), 3),
                "mean_tokens": round(float(np.mean([r["mean_realized_tokens"] for r in runs])), 1),
                "gen_eager": round(float(np.mean([r["mean_generalist_tokens_eager"] for r in runs])), 1),
                "gen_lazy": round(float(np.mean([r["mean_generalist_tokens_lazy"] for r in runs])), 1),
                "spec_tok": round(float(np.mean([r["mean_specialist_tokens"] for r in runs])), 1),
                "total_eager": round(float(np.mean([r["mean_total_system_tokens"] for r in runs])), 1),
                "total_lazy": round(float(np.mean([r["mean_total_system_tokens_lazy"] for r in runs])), 1),
                "per_item_utils_mean": np.mean([r["per_item_utils"] for r in runs], axis=0),
            }
        return memo[mk]

    part_a, part_b, part_b_sf, part_e, part_f, part_h = [], [], [], [], [], []
    ab_meths = ["Tri-VoI-L2D", "Tri-VoI-L2D (2-Call)", "Tri-VoI-L2D (2-Call+NoInfo)", "Tri-VoI-MDP (5-Call, Oracle Diag)", "Tri-VoI-MDP (Oracle-NoInfo Diag)", "Tri-VoI-MDP (Deploy-Self)"]
    fair_meths = ["Calibrated-Cascade+Naor", "Calibrated-Cascade+MDP", "Joint-Greedy+Naor", "Joint-Greedy+MDP", acl_naor, acl_mdp, "Tri-VoI-MDP (Oracle-NoInfo Diag)", "Tri-VoI-MDP (Deploy-Self)"]
    m2c_meths = ["Calibrated-Cascade+MDP (2C-Self)", "Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", acl_2c, "Tri-VoI-MDP (Deploy-Self)"]
    sf_meths = ["Tri-VoI-L2D", "Tri-VoI-L2D (2C-Self)", "Tri-VoI-MDP (Deploy-Self)", "Calibrated-Cascade+Naor (2C-Self)", "Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+Naor (2C-Self)", "Joint-Greedy+MDP (2C-Self)", acl_2c_naor, acl_2c]
    h_meths = ["KL-PBD+ (Warm)", "KL-PBD+ (Warm, 2C)", "Tri-VoI-L2D", "Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", acl_2c, "Tri-VoI-MDP (Deploy-Self)"]

    for r_lbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]:
        part_a.append({"suite": lbl, "regime": r_lbl, "deterministic_specialist": is_det, "vals": {m: _gm(m, cap, di, 1.5)["mean_utility"] for m in ab_meths}})
        vb = {m: _gm(m, cap, di, 1.5)["mean_utility"] for m in fair_meths}
        bb = max(vb["Calibrated-Cascade+MDP"], vb["Joint-Greedy+MDP"], vb[acl_mdp])
        part_b.append({
            "suite": lbl, "regime": r_lbl, "deterministic_specialist": is_det, "acl_naor_key": acl_naor, "acl_mdp_key": acl_mdp, "vals": vb,
            "mdp_gain_cc": round(vb["Calibrated-Cascade+MDP"] - vb["Calibrated-Cascade+Naor"], 3),
            "mdp_gain_jg": round(vb["Joint-Greedy+MDP"] - vb["Joint-Greedy+Naor"], 3),
            "mdp_gain_acl": round(vb[acl_mdp] - vb[acl_naor], 3),
            "evoi_net_vs_best_base_mdp": round(vb["Tri-VoI-MDP (Oracle-NoInfo Diag)"] - bb, 3),
            "deploy_self_net_vs_best_base_mdp": round(vb["Tri-VoI-MDP (Deploy-Self)"] - bb, 3),
        })
        vsf = {m: _gm(m, cap, di, 1.5)["mean_utility"] for m in sf_meths}
        part_b_sf.append({
            "suite": lbl, "regime": r_lbl, "deterministic_specialist": is_det, "acl_2c_naor_key": acl_2c_naor, "acl_2c_mdp_key": acl_2c, "vals": vsf,
            "mdp_gain_tri_2c": round(vsf["Tri-VoI-MDP (Deploy-Self)"] - vsf["Tri-VoI-L2D (2C-Self)"], 3),
            "mdp_gain_cc_2c": round(vsf["Calibrated-Cascade+MDP (2C-Self)"] - vsf["Calibrated-Cascade+Naor (2C-Self)"], 3),
            "mdp_gain_jg_2c": round(vsf["Joint-Greedy+MDP (2C-Self)"] - vsf["Joint-Greedy+Naor (2C-Self)"], 3),
            "mdp_gain_acl_2c": round(vsf[acl_2c] - vsf[acl_2c_naor], 3),
            "end_to_end_package_gain": round(vsf["Tri-VoI-MDP (Deploy-Self)"] - vsf["Tri-VoI-L2D"], 3),
        })
        me = {m: _gm(m, cap, di, 1.5) for m in m2c_meths}
        ve = {m: me[m]["mean_utility"] for m in m2c_meths}
        te = {m: me[m]["mean_tokens"] for m in m2c_meths}
        bsk = max(["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", acl_2c], key=lambda mk: ve[mk])
        bok = max(["Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", acl_2c], key=lambda mk: ve[mk])
        bps = block_paired_bootstrap(me["Tri-VoI-MDP (Deploy-Self)"]["per_item_utils_mean"], me[bsk]["per_item_utils_mean"], block_size=6, n_boot=3000, seed=2029)
        bpo = block_paired_bootstrap(me["Tri-VoI-MDP (Deploy-Self)"]["per_item_utils_mean"], me[bok]["per_item_utils_mean"], block_size=6, n_boot=3000, seed=2029)
        part_e.append({
            "suite": lbl, "regime": r_lbl, "deterministic_specialist": is_det, "n_seeds": eff_seeds, "acl_2c_key": acl_2c,
            "vals": ve, "tokens": te, "best_shared_2c_key": bsk, "best_own_2c_key": bok,
            "evoi_net_vs_best_shared_2c": round(ve["Tri-VoI-MDP (Deploy-Self)"] - ve[bsk], 3),
            "evoi_net_vs_best_own_2c": round(ve["Tri-VoI-MDP (Deploy-Self)"] - ve[bok], 3),
            "boot_p_vs_best_shared_2c": bps["boot_p"], "boot_p_vs_best_own_2c": bpo["boot_p"],
        })
        part_h.append({
            "suite": lbl, "regime": r_lbl, "acl_2c_key": acl_2c,
            "methods": {mh: {k: v for k, v in _gm(mh, cap, di, 1.5).items() if k != "per_item_utils_mean"} for mh in h_meths},
        })

    rm_meths = ["Calibrated-Cascade+MDP (2C-Self)", "Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", acl_2c, "Tri-VoI-MDP (Deploy-Self)"]
    for clbl, cap, di in [("Cap=2", 2, 2), ("Cap=1/3", 1, 3)]:
        for ca in (0.5, 1.5, 3.0, 4.5):
            vf = {m: _gm(m, cap, di, ca)["mean_utility"] for m in rm_meths}
            bsf = max(vf["Calibrated-Cascade+MDP (2C-Self)"], vf["Joint-Greedy+MDP (2C-Self)"], vf[acl_2c])
            bof = max(vf["Calibrated-Cascade+OwnDP (2C-Self)"], vf["Joint-Greedy+OwnDP (2C-Self)"], vf[acl_2c])
            part_f.append({
                "suite": lbl, "cap_regime": clbl, "c_ask": ca, "deterministic_specialist": is_det, "n_seeds": eff_seeds,
                "acl_2c_key": acl_2c, "vals": vf,
                "evoi_net_vs_best_2c": round(vf["Tri-VoI-MDP (Deploy-Self)"] - bsf, 3),
                "evoi_net_vs_best_owndp": round(vf["Tri-VoI-MDP (Deploy-Self)"] - bof, 3),
            })

    return {
        "suite": lbl, "signal": _post_missing_metrics(tp),
        "a": part_a, "b": part_b, "b_sf": part_b_sf, "e": part_e, "f": part_f, "h": part_h,
    }


def _recompute_attribution(traj_dir: Path, ref_dir: Path, out_dir: Path, workers: int) -> Dict[str, Any]:
    meta = json.loads((ref_dir / "metadata_summary.json").read_text(encoding="utf-8"))
    v1c, v1t = _load_traj(traj_dir, "v1_clean__qwen35")
    vnc, vnt = _load_traj(traj_dir, "v1_noisy__qwen35")
    v2qc, v2qt = _load_traj(traj_dir, "v2__qwen35")
    v2dc, v2dt = _load_traj(traj_dir, "v2__deepseek")
    v2hc, v2ht = _load_traj(traj_dir, "v2__hy4")
    ptqc, ptqt = _load_traj(traj_dir, "public_tri__qwen35")
    ptdc, ptdt = _load_traj(traj_dir, "public_tri__deepseek")
    v3qc, v3qt = _load_traj(traj_dir, "v3__qwen35")
    v3dc, v3dt = _load_traj(traj_dir, "v3__deepseek")
    mhc, mht = _load_traj(traj_dir, "mediq_holdout__qwen35")
    _, mhdt = _load_traj(traj_dir, "mediq_holdout__deepseek")
    mtdqc, mtdqt = _load_traj(traj_dir, "mediq_test_disjoint__qwen35")
    mtddc, mtddt = _load_traj(traj_dir, "mediq_test_disjoint__deepseek")

    ds_ok_pt = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in ptdt}
    ds_tok_pt, _ = build_real_specialist_token_maps(ptdt)
    ds_ok_h = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in mhdt}
    ds_tok_h, _ = build_real_specialist_token_maps(mhdt)
    ds_ok_m = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in mtddt}
    ds_tok_m, _ = build_real_specialist_token_maps(mtddt)

    tasks = [
        ("v1-Clean / Qwen3.5", v1c, v1t, False, None, None, False, False),
        ("v1-Noisy / Qwen3.5", vnc, vnt, False, None, None, False, False),
        ("v2 / Qwen3.5", v2qc, v2qt, True, None, None, False, False),
        ("v2 / DeepSeek-V3.2", v2dc, v2dt, True, None, None, False, False),
        ("v2 / Hy4-preview", v2hc, v2ht, True, None, None, False, False),
        ("Public-Tri / Qwen3.5", ptqc, ptqt, True, None, None, False, False),
        ("Public-Tri / DeepSeek-V3.2", ptdc, ptdt, True, None, None, False, False),
        ("v3 / Qwen3.5", v3qc, v3qt, True, None, None, False, False),
        ("v3 / DeepSeek-V3.2", v3dc, v3dt, True, None, None, False, False),
        ("MediQ-Holdout / Q3.5->RealDS", mhc, mht, True, ds_ok_h, ds_tok_h, False, True),
        ("MediQ-Test-Disjoint Setup A (Q3.5->RealDS)", mtdqc, mtdqt, True, ds_ok_m, ds_tok_m, False, True),
        ("MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)", mtddc, mtddt, True, None, None, False, False),
    ]
    assert_canonical_12_unique([t[0] for t in tasks])

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res_list = list(ex.map(_attr_suite_worker, tasks))
    else:
        res_list = [_attr_suite_worker(t) for t in tasks]

    pa, pb, pbsf, pc, pe, pf, ph = [], [], [], {}, [], [], []
    for res in res_list:
        pa.extend(res["a"])
        pb.extend(res["b"])
        pbsf.extend(res["b_sf"])
        pc[res["suite"]] = res["signal"]
        pe.extend(res["e"])
        pf.extend(res["f"])
        ph.extend(res["h"])

    def _summarize(rows_list: List[Dict[str, Any]], key_specs: List[Tuple[str, Optional[str]]]) -> Dict[str, Any]:
        out_s: Dict[str, Any] = {}
        all_c = [
            (r, {lk: r["vals"][r["acl_2c_key"] if mk is None else mk] for lk, mk in key_specs})
            for r in rows_list
        ]
        for lk, _ in key_specs:
            us = [rc[lk] for _, rc in all_c]
            regs = [max(rc.values()) - rc[lk] for _, rc in all_c]
            wins = sum(1 for reg in regs if reg <= 1e-4)
            wi = int(np.argmax(regs))
            wm = all_c[wi][0]
            out_s[lk] = {
                "n_cells": len(all_c), "mean_util": round(float(np.mean(us)), 3), "wins": wins,
                "mean_regret": round(float(np.mean(regs)), 3), "worst_regret": round(float(regs[wi]), 3),
                "worst_regret_cell": f"{wm['suite']} ({wm['cap_regime']}, c_ask={wm['c_ask']})",
            }
        return out_s

    pf_sh = _summarize(pf, [("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)"), ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)"), ("ACL+FD+MDP (2C-S)", None), ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)")])
    pf_ow = _summarize(pf, [("CC+OwnDP (2C-S)", "Calibrated-Cascade+OwnDP (2C-Self)"), ("JG+OwnDP (2C-S)", "Joint-Greedy+OwnDP (2C-Self)"), ("ACL+FD+MDP (2C-S)", None), ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)")])

    zero_ov_qids = set(meta["v3_zero_overlap_qids"])
    zero_uq_qids = set(meta["v3_zero_uniq_qids"])
    v3_meths = [
        "KL-PBD+ (Warm)", "ACL-2026-VoI (Live)+Full-Defer+Naor", "ACL-2026-VoI (Live)+Full-Defer+MDP",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "Joint-Greedy+Naor", "Joint-Greedy+MDP",
        "Joint-Greedy+MDP (2C-Self)", "Calibrated-Cascade+Naor", "Calibrated-Cascade+MDP",
        "Calibrated-Cascade+MDP (2C-Self)", "Tri-VoI-L2D", "Tri-VoI-MDP (Oracle-NoInfo Diag)", "Tri-VoI-MDP (Deploy-Self)",
    ]
    part_d_rows = []
    for mid, cp, tp in [("Qwen3.5-35B-A3B", v3qc, v3qt), ("DeepSeek-V3.2", v3dc, v3dt)]:
        cb = HeldOutCalibrator(cp, stratify_post_clear=False)
        tp_z = [r for r in tp if r["item"]["qid"] in zero_ov_qids]
        tp_u = [r for r in tp if r["item"]["qid"] in zero_uq_qids]
        for sl_lbl, sl_tp in [(f"Full ({len(tp)})", tp), (f"Zero-Cal-Prose-Overlap ({len(tp_z)})", tp_z), (f"Zero-Overlap-Unique-Prose ({len(tp_u)})", tp_u)]:
            for r_lbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]:
                vd = {m: round(float(np.mean([simulate_stream(m, sl_tp, cb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=cp)["mean_utility"] for s in range(5)])), 3) for m in v3_meths}
                r_self = [simulate_stream("Tri-VoI-MDP (Deploy-Self)", sl_tp, cb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=cp)["per_item_utils"] for s in range(5)]
                best_bm = max(["Calibrated-Cascade+MDP", "Joint-Greedy+MDP", "ACL-2026-VoI (Live)+Full-Defer+MDP"], key=lambda km: vd[km])
                r_bm = [simulate_stream(best_bm, sl_tp, cb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=cp)["per_item_utils"] for s in range(5)]
                bp = block_paired_bootstrap(np.mean(r_self, axis=0), np.mean(r_bm, axis=0), block_size=6, n_boot=3000, seed=2029)
                best_2cbm = max(["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"], key=lambda km: vd[km])
                r_2cbm = [simulate_stream(best_2cbm, sl_tp, cb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=cp)["per_item_utils"] for s in range(5)]
                bp2c = block_paired_bootstrap(np.mean(r_self, axis=0), np.mean(r_2cbm, axis=0), block_size=6, n_boot=3000, seed=2029)
                part_d_rows.append({
                    "model": mid, "slice": sl_lbl, "regime": r_lbl, "vals": vd,
                    "best_base_mdp_name": best_bm, "boot_p_deploy_vs_best_base_mdp": bp["boot_p"],
                    "best_2c_self_base_mdp_name": best_2cbm, "boot_p_deploy_vs_best_2c_self_base_mdp": bp2c["boot_p"],
                })

    cb_pt = HeldOutCalibrator(ptqc, stratify_post_clear=False)
    supp_rows = []
    for slbl, rok_s, strat_s in [("Public-Tri / Qwen3.5 (strat=True)", None, True), ("Public-Tri / Q3.5->RealDS (strat=False)", ds_ok_pt, False)]:
        cb_s = HeldOutCalibrator(ptqc, stratify_post_clear=strat_s)
        n_s = 1 if rok_s is not None else 5
        for r_lbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]:
            supp_rows.append({
                "suite": slbl, "regime": r_lbl,
                "vals": {
                    m: round(float(np.mean([simulate_stream(m, ptqt, cb_s, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=ptqc, real_specialist_ok=rok_s)["mean_utility"] for s in range(n_s)])), 3)
                    for m in ["Calibrated-Cascade+Naor (2C-Self)", "Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+Naor (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "Tri-VoI-L2D (2C-Self)", "Tri-VoI-MDP (Deploy-Self)"]
                },
            })

    payload = {
        "schema_version": "attribution_and_dedup_audit_v2",
        "budget": {"live_calls": 0, "cached_hits": 0, "estimated_rmb": 0.0},
        "canonical_suites_12": [t[0] for t in tasks],
        "sqlite_post_missing_fallback_audit": meta["sqlite_post_missing_fallback_audit"],
        "template_overlap_all_synthetic": meta["template_overlap_all_synthetic"],
        "part_a_stepwise_ablation": pa,
        "part_b_fair_baseline_mdp": pb,
        "part_b_single_factor_2c_self": pbsf,
        "part_c_post_missing_signal_audit": pc,
        "part_d_v3_overlap_audit": meta["part_d_v3_overlap_audit"],
        "part_d_v3_zero_overlap_slices": part_d_rows,
        "part_e_matched_2c_self_attribution": pe,
        "part_f_c_ask_regime_map": pf,
        "part_f_summary_96_shared": pf_sh,
        "part_f_summary_96_owndp": pf_ow,
        "part_h_kl_pbd_2c_and_token_ledger": ph,
        "supplementary_ablation_suites": supp_rows,
    }
    (out_dir / "attribution_and_dedup_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _upgrade_56_worker(task: Tuple[str, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], float]) -> Tuple[str, Dict[str, Any]]:
    key, base_r2d, cp, tp, c_def = task
    calib = HeldOutCalibrator(cp, stratify_post_clear=False)
    methods = list(base_r2d["summary"].keys())
    mat: Dict[str, List[float]] = {m: [] for m in methods}
    new_cells = []
    for cell in base_r2d["cells"]:
        nu: Dict[str, float] = {}
        for m in methods:
            sim_m = "Tri-VoI-MDP (Deploy-Self)" if m == "Tri-VoI-MDP" else m
            u_m = float(np.mean([
                simulate_stream(sim_m, tp, calib, capacity=int(cell["cap"]), drain_interval=int(cell["di"]), drift_mode="sudden", c_ask=float(cell["c_ask"]), c_defer_base=c_def, seed=s, cal_probed=cp)["mean_utility"]
                for s in range(5)
            ]))
            nu[m] = round(u_m, 4)
            mat[m].append(float(u_m))
        new_cells.append({**cell, "utils": nu})
    bpc = [max(c["utils"].values()) for c in new_cells]
    mv = np.asarray(mat["Tri-VoI-MDP"], dtype=float)
    summary: Dict[str, Any] = {}
    for m in methods:
        v = np.asarray(mat[m], dtype=float)
        regs = np.asarray(bpc, dtype=float) - v
        summary[m] = {
            "mean_util_56": round(float(np.mean(v)), 3),
            "mean_delta_vs_mdp": round(float(np.mean(v - mv)), 3),
            "mean_regret_56": round(float(np.mean(regs)), 3),
            "worst_case_regret_56": round(float(np.max(regs)), 3),
            "best_cells": int(np.sum(v >= np.asarray(bpc, dtype=float) - 1e-4)),
            "mdp_wins": int(np.sum(mv > v + 1e-4)),
            "mdp_ties": int(np.sum(np.abs(mv - v) <= 1e-4)),
            "mdp_losses": int(np.sum(v > mv + 1e-4)),
        }
    return key, {"suite": base_r2d["suite"], "summary": summary, "cells": new_cells}


def _resplit_20_worker(task: Tuple[str, List[Dict[str, Any]], int, bool, float, str, int, int]) -> Dict[str, Any]:
    slbl, pool, n_cpq, lacl, c_def, rlbl, cap, di = task
    byq = defaultdict(list)
    for rec in pool:
        byq[rec["item"]["quadrant"]].append(rec)
    acl_fd = "ACL-2026-VoI (Live)+Full-Defer+Naor" if lacl else "ACL-2026-VoI+Full-Defer+Naor"
    cmeths = ["KL-PBD+ (Warm)", acl_fd, "Joint-Greedy+Naor", "Calibrated-Cascade+Naor", "Joint-Greedy+MDP (2C-Self)", "Calibrated-Cascade+MDP (2C-Self)", "Tri-VoI-L2D", "Tri-VoI-MDP (Deploy-Self)"]
    pm = {m: [] for m in cmeths}
    for rep in range(20):
        rr = random.Random(8100 + rep * 31)
        c_s, t_s = [], []
        for qk in sorted(byq.keys()):
            bkt = list(byq[qk])
            rr.shuffle(bkt)
            nc = n_cpq if qk in ("Q1_clear_easy", "Q2_underspec_easy", "Q3_clear_hard") else (n_cpq // 2 if qk == "Q4_resolvable" else n_cpq - n_cpq // 2)
            c_s.extend(bkt[:nc])
            t_s.extend(bkt[nc:])
        rr.shuffle(c_s)
        rr.shuffle(t_s)
        ebs = HeldOutCalibrator(c_s, stratify_post_clear=False)
        for m in cmeths:
            pm[m].append(simulate_stream(m, t_s, ebs, capacity=cap, drain_interval=di, c_ask=1.5, c_defer_base=c_def, seed=rep, cal_probed=c_s)["mean_utility"])
    dsa = np.asarray(pm["Tri-VoI-MDP (Deploy-Self)"], dtype=float)
    mst = {}
    for m in cmeths:
        ok = "Tri-VoI-MDP" if m == "Tri-VoI-MDP (Deploy-Self)" else m
        arr = np.asarray(pm[m], dtype=float)
        mst[ok] = {"mean": round(float(np.mean(arr)), 3), "std": round(float(np.std(arr, ddof=1)), 3), "mdp_wins_of_20": int(np.sum(dsa > arr + 1e-4))}
    return {"suite": slbl, "regime": rlbl, "calibrator_stratify_post_clear": False, "stats": mst}


def _recompute_deploy_self_upgrade(traj_dir: Path, ref_dir: Path, out_dir: Path, workers: int) -> Dict[str, Any]:
    hard = json.loads((ref_dir / "reviewer_hardening_suite.json").read_text(encoding="utf-8"))
    v1qc, v1qt = _load_traj(traj_dir, "v1_clean__qwen35")
    v1dc, v1dt = _load_traj(traj_dir, "v1_clean__deepseek")
    v1hc, v1ht = _load_traj(traj_dir, "v1_clean__hy4")
    vnc, vnt = _load_traj(traj_dir, "v1_noisy__qwen35")
    v2qc, v2qt = _load_traj(traj_dir, "v2__qwen35")
    v2dc, v2dt = _load_traj(traj_dir, "v2__deepseek")
    v2hc, v2ht = _load_traj(traj_dir, "v2__hy4")
    ptqc, ptqt = _load_traj(traj_dir, "public_tri__qwen35")
    ptdc, ptdt = _load_traj(traj_dir, "public_tri__deepseek")
    pt8c, pt8t = _load_traj(traj_dir, "public_tri__qwen8b")
    v3qc, v3qt = _load_traj(traj_dir, "v3__qwen35")
    v3dc, v3dt = _load_traj(traj_dir, "v3__deepseek")
    mh8c, mh8t = _load_traj(traj_dir, "mediq_holdout__qwen8b")
    mhqc, mhqt = _load_traj(traj_dir, "mediq_holdout__qwen35")
    _, mhdt = _load_traj(traj_dir, "mediq_holdout__deepseek")

    eb_v1q = HeldOutCalibrator(v1qc, stratify_post_clear=False)
    eb_vnq = HeldOutCalibrator(vnc, stratify_post_clear=False)
    v2_map = {"Qwen/Qwen3.5-35B-A3B": (v2qc, v2qt, HeldOutCalibrator(v2qc, stratify_post_clear=False)), "deepseek-ai/DeepSeek-V3.2": (v2dc, v2dt, HeldOutCalibrator(v2dc, stratify_post_clear=False)), "tencent/Hy4-preview": (v2hc, v2ht, HeldOutCalibrator(v2hc, stratify_post_clear=False))}
    pt_map = {"Qwen/Qwen3.5-35B-A3B": (ptqc, ptqt, HeldOutCalibrator(ptqc, stratify_post_clear=False)), "deepseek-ai/DeepSeek-V3.2": (ptdc, ptdt, HeldOutCalibrator(ptdc, stratify_post_clear=False))}

    table1 = {
        "v1_clean": {reg: _mean_5("Tri-VoI-MDP (Deploy-Self)", v1qc, v1qt, eb_v1q, cap, di, ca)["mean_utility"] for reg, cap, di, ca in [("Cap=2, c=1.5", 2, 2, 1.5), ("Cap=2, c=2.5", 2, 2, 2.5), ("Cap=1/3, c=1.5", 1, 3, 1.5)]},
        "v1_noisy": {reg: _mean_5("Tri-VoI-MDP (Deploy-Self)", vnc, vnt, eb_vnq, cap, di, ca)["mean_utility"] for reg, cap, di, ca in [("Cap=2, c=1.5", 2, 2, 1.5), ("Cap=2, c=2.5", 2, 2, 2.5), ("Cap=1/3, c=1.5", 1, 3, 1.5)]},
    }
    table2 = {
        "v2": {mid: {"Cap=2, c=1.5": _mean_5("Tri-VoI-MDP (Deploy-Self)", cp, tp, eb, 2, 2, 1.5)["mean_utility"], "Cap=1/3, c=1.5": _mean_5("Tri-VoI-MDP (Deploy-Self)", cp, tp, eb, 1, 3, 1.5)["mean_utility"]} for mid, (cp, tp, eb) in v2_map.items()},
        "public_tri": {mid: {"Cap=2, c=1.5": _mean_5("Tri-VoI-MDP (Deploy-Self)", cp, tp, eb, 2, 2, 1.5)["mean_utility"], "Cap=1/3, c=1.5": _mean_5("Tri-VoI-MDP (Deploy-Self)", cp, tp, eb, 1, 3, 1.5)["mean_utility"]} for mid, (cp, tp, eb) in pt_map.items()},
    }

    grid_tasks = [
        ("v1", hard["phase2d_v1"], v1qc, v1qt, 2.0),
        ("v2::Qwen/Qwen3.5-35B-A3B", hard["phase2d_v2"]["Qwen/Qwen3.5-35B-A3B"], v2qc, v2qt, 2.0),
        ("v2::deepseek-ai/DeepSeek-V3.2", hard["phase2d_v2"]["deepseek-ai/DeepSeek-V3.2"], v2dc, v2dt, 2.0),
        ("v2::tencent/Hy4-preview", hard["phase2d_v2"]["tencent/Hy4-preview"], v2hc, v2ht, 2.0),
        ("pt::Qwen/Qwen3.5-35B-A3B (c_def=2.0)", hard["phase2d_public_tri"]["Qwen/Qwen3.5-35B-A3B (c_def=2.0)"], ptqc, ptqt, 2.0),
        ("pt::Qwen/Qwen3.5-35B-A3B (c_def=4.0)", hard["phase2d_public_tri"]["Qwen/Qwen3.5-35B-A3B (c_def=4.0)"], ptqc, ptqt, 4.0),
        ("pt::deepseek-ai/DeepSeek-V3.2 (c_def=2.0)", hard["phase2d_public_tri"]["deepseek-ai/DeepSeek-V3.2 (c_def=2.0)"], ptdc, ptdt, 2.0),
        ("pt::deepseek-ai/DeepSeek-V3.2 (c_def=4.0)", hard["phase2d_public_tri"]["deepseek-ai/DeepSeek-V3.2 (c_def=4.0)"], ptdc, ptdt, 4.0),
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            g_res = dict(ex.map(_upgrade_56_worker, grid_tasks))
    else:
        g_res = dict(_upgrade_56_worker(t) for t in grid_tasks)
    p2d_v1 = g_res["v1"]
    p2d_v2 = {mid: g_res[f"v2::{mid}"] for mid in v2_map}
    p2d_pt = {k.replace("pt::", ""): g_res[k] for k in g_res if k.startswith("pt::")}

    dcfg = {"v1-Clean / Qwen3.5": (v1qc, v1qt, eb_v1q), "v2 / Qwen3.5": v2_map["Qwen/Qwen3.5-35B-A3B"], "v2 / DeepSeek-V3.2": v2_map["deepseek-ai/DeepSeek-V3.2"], "v2 / Hy4-preview": v2_map["tencent/Hy4-preview"], "Public-Tri / Qwen3.5 (c_def=2)": pt_map["Qwen/Qwen3.5-35B-A3B"], "Public-Tri / Qwen3.5 (c_def=4)": pt_map["Qwen/Qwen3.5-35B-A3B"], "Public-Tri / DeepSeek (c_def=2)": pt_map["deepseek-ai/DeepSeek-V3.2"]}
    decomp_rows = []
    for r in hard["decomposition_2x2"]["rows"]:
        cpd, tpd, ebd = dcfg[r["suite_model"]]
        cd, dd = (2, 2) if "Cap=2" in r["regime"] else (1, 3)
        uds = _mean_5("Tri-VoI-MDP (Deploy-Self)", cpd, tpd, ebd, cd, dd, 1.5, c_def=float(r["c_defer"]))["mean_utility"]
        nv = dict(r["vals"])
        nv["Tri-VoI-MDP"] = uds
        decomp_rows.append({**r, "vals": nv, "mdp_gain_over_tri": round(uds - nv["Tri-VoI-L2D"], 3), "mdp_gain_over_cc_naor": round(uds - nv["Calibrated-Cascade+Naor"], 3)})

    rcfg = [("v1-Clean (Qwen3.5)", v1qc + v1qt, 15, False, 2.0), ("v2 (Qwen3.5)", v2qc + v2qt, 15, True, 2.0), ("v2 (DeepSeek-V3.2)", v2dc + v2dt, 15, True, 2.0), ("Public-Tri (Qwen3.5)", ptqc + ptqt, 15, True, 2.0), ("Public-Tri (DeepSeek-V3.2)", ptdc + ptdt, 15, True, 2.0)]
    rtasks = [(slbl, pool, n_cpq, lacl, c_def, rlbl, cap, di) for slbl, pool, n_cpq, lacl, c_def in rcfg for rlbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            resplits_20 = list(ex.map(_resplit_20_worker, rtasks))
    else:
        resplits_20 = [_resplit_20_worker(t) for t in rtasks]

    tok_map = {("v1-Clean", "Qwen3.5-35B-A3B"): (v1qc, v1qt), ("v1-Clean", "DeepSeek-V3.2"): (v1dc, v1dt), ("v1-Clean", "Hy4-preview"): (v1hc, v1ht), ("v2", "Qwen3.5-35B-A3B"): (v2qc, v2qt), ("v2", "DeepSeek-V3.2"): (v2dc, v2dt), ("v2", "Hy4-preview"): (v2hc, v2ht)}
    tok_rows = []
    for r in hard["two_call_and_sc_parity"]["rows"]:
        cpt, tpt = tok_map[(r["suite"], r["model"])]
        ebt = HeldOutCalibrator(cpt, stratify_post_clear=False)
        mf = _mean_5("Tri-VoI-L2D", cpt, tpt, ebt, 2, 2, 1.5)
        m2 = _mean_5("Tri-VoI-L2D (2-Call)", cpt, tpt, ebt, 2, 2, 1.5)
        mm = _mean_5("Tri-VoI-MDP (Deploy-Self)", cpt, tpt, ebt, 2, 2, 1.5)
        mkw = _mean_5("KL-PBD+ (Warm)", cpt, tpt, ebt, 2, 2, 1.5)
        mk2 = _mean_5("KL-PBD+ (Warm, 2C)", cpt, tpt, ebt, 2, 2, 1.5)
        mks = _mean_5("KL-PBD+ (SC-Only)", cpt, tpt, ebt, 2, 2, 1.5)
        tok_rows.append({
            **r,
            "tri_full_util": mf["mean_utility"], "realized_tok_full": mf["mean_generalist_tokens_eager"], "realized_tok_full_lazy": mf["mean_generalist_tokens_lazy"],
            "tri_2call_util": m2["mean_utility"], "realized_tok_2call": m2["mean_generalist_tokens_eager"], "realized_tok_2call_lazy": m2["mean_generalist_tokens_lazy"],
            "tri_mdp_util": mm["mean_utility"], "realized_tok_mdp": mm["mean_generalist_tokens_eager"], "realized_tok_mdp_lazy": mm["mean_generalist_tokens_lazy"],
            "mdp_tok_reduction_pct": round(100.0 * (mf["mean_generalist_tokens_eager"] - mm["mean_generalist_tokens_eager"]) / max(1.0, mf["mean_generalist_tokens_eager"]), 1),
            "mdp_lazy_vs_full_lazy_pct": round(100.0 * (mf["mean_generalist_tokens_lazy"] - mm["mean_generalist_tokens_lazy"]) / max(1.0, mf["mean_generalist_tokens_lazy"]), 1),
            "mdp_lazy_vs_full_eager_pct": round(100.0 * (mf["mean_generalist_tokens_eager"] - mm["mean_generalist_tokens_lazy"]) / max(1.0, mf["mean_generalist_tokens_eager"]), 1),
            "kl_pbd_warm": mkw["mean_utility"], "realized_tok_klw": mkw["mean_generalist_tokens_eager"],
            "kl_pbd_warm_2c": mk2["mean_utility"], "realized_tok_kl2c": mk2["mean_generalist_tokens_eager"],
            "kl_pbd_sc_only": mks["mean_utility"], "realized_tok_sc": mks["mean_generalist_tokens_eager"],
            "offline_collection_total_tokens": int(sum(int(rec.get("tokens", 0)) for rec in cpt + tpt)),
        })

    ds_ok_pt = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in ptdt}
    ds_tok_pt, ds_tok_pt_u = build_real_specialist_token_maps(ptdt)
    q8_ok_pt = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in pt8t}
    q8_tok_pt, _ = build_real_specialist_token_maps(pt8t)
    q35_ok_pt = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in ptqt}
    q35_tok_pt, _ = build_real_specialist_token_maps(ptqt)
    ok_shift = {r["item"]["qid"]: (ds_ok_pt[r["item"]["qid"]] if i < (len(ptdt) // 2) else q8_ok_pt[r["item"]["qid"]]) for i, r in enumerate(ptdt)}
    tok_shift = {r["item"]["qid"]: (ds_tok_pt[r["item"]["qid"]] if i < (len(ptdt) // 2) else q8_tok_pt[r["item"]["qid"]]) for i, r in enumerate(ptdt)}
    eb_q8_pt = HeldOutCalibrator(pt8c, stratify_post_clear=False)
    pt8c_cap = [{**r, "item": {**r["item"], "require_defer_for_ok": False}} for r in pt8c]
    pt8t_cap = [{**r, "item": {**r["item"], "require_defer_for_ok": False}} for r in pt8t]
    eb_q8_cap = HeldOutCalibrator(pt8c_cap, stratify_post_clear=False)

    sec7: Dict[str, Any] = {
        "real_public_tri_qwen35_to_deepseek_stationary": {}, "real_public_tri_qwen35_split_metrics": {},
        "real_public_tri_qwen35_to_ds_to_qwen8b_shift": {}, "real_public_tri_qwen8b_to_deepseek_stationary": {},
        "pure_cap_gap_qwen8b_to_qwen35": {}, "pure_cap_gap_qwen8b_to_deepseek": {},
        "semi_synthetic_v1_qwen35_to_hy4": {}, "semi_synthetic_v2_qwen35_to_hy4": {}, "token_ledger": {},
    }
    eb_ptq = pt_map["Qwen/Qwen3.5-35B-A3B"][2]
    for rlbl, cap, di, cdef in [("Cap=2, c_def=2.0, c=1.5", 2, 2, 2.0), ("Cap=2, c_def=4.0, c=1.5", 2, 2, 4.0), ("Cap=1/3, c_def=2.0, c=1.5", 1, 3, 2.0)]:
        mst = _mean_5("Tri-VoI-MDP (Deploy-Self)", ptqc, ptqt, eb_ptq, cap, di, 1.5, c_def=cdef, real_ok=ds_ok_pt, real_tok=ds_tok_pt, real_tok_uncl=ds_tok_pt_u)
        msh = _mean_5("Tri-VoI-MDP (Deploy-Self)", ptqc, ptqt, eb_ptq, cap, di, 1.5, c_def=cdef, real_ok=ok_shift, real_tok=tok_shift)
        sec7["real_public_tri_qwen35_to_deepseek_stationary"][rlbl] = mst["mean_utility"]
        sec7["real_public_tri_qwen35_to_ds_to_qwen8b_shift"][rlbl] = msh["mean_utility"]
        sec7["token_ledger"][f"real_public_tri_qwen35_to_deepseek_stationary::{rlbl}"] = mst
        sec7["real_public_tri_qwen35_split_metrics"][rlbl] = {
            k: mst[k] for k in ("mean_utility", "raw_answer_acc_pct", "scope_escalation_recall_pct", "mean_generalist_tokens_eager", "mean_generalist_tokens_lazy", "mean_specialist_tokens", "mean_total_system_tokens", "mean_total_system_tokens_lazy")
        }
    for rlbl, cap, di, cdef in [("Cap=2, c_def=4.0, c=1.5", 2, 2, 4.0), ("Cap=1/3, c_def=2.0, c=1.5", 1, 3, 2.0)]:
        sec7["real_public_tri_qwen8b_to_deepseek_stationary"][rlbl] = _mean_5("Tri-VoI-MDP (Deploy-Self)", pt8c, pt8t, eb_q8_pt, cap, di, 1.5, c_def=cdef, real_ok=ds_ok_pt, real_tok=ds_tok_pt)["mean_utility"]
    for rlbl, cap, di in [("Cap=2, c_def=2.0, c=1.5", 2, 2), ("Cap=1/3, c_def=2.0, c=1.5", 1, 3)]:
        sec7["pure_cap_gap_qwen8b_to_qwen35"][rlbl] = _mean_5("Tri-VoI-MDP (Deploy-Self)", pt8c_cap, pt8t_cap, eb_q8_cap, cap, di, 1.5, c_def=2.0, real_ok=q35_ok_pt, real_tok=q35_tok_pt)["mean_utility"]
        sec7["pure_cap_gap_qwen8b_to_deepseek"][rlbl] = _mean_5("Tri-VoI-MDP (Deploy-Self)", pt8c_cap, pt8t_cap, eb_q8_cap, cap, di, 1.5, c_def=2.0, real_ok=ds_ok_pt, real_tok=ds_tok_pt)["mean_utility"]

    ok_hy_v1 = {r["item"]["qid"]: (((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) if r["item"]["quadrant"] in ("Q1_clear_easy", "Q2_underspec_easy", "Q4_resolvable") else (True if i < len(v1ht) // 2 else ((i % 20) < 13))) for i, r in enumerate(v1ht)}
    ok_hy_v2 = {r["item"]["qid"]: (((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) if r["item"]["quadrant"] in ("Q1_clear_easy", "Q2_underspec_easy", "Q4_resolvable") else (True if i < len(v2ht) // 2 else ((i % 20) < 13))) for i, r in enumerate(v2ht)}
    for rlbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]:
        sec7["semi_synthetic_v1_qwen35_to_hy4"][rlbl] = _mean_5("Tri-VoI-MDP (Deploy-Self)", v1qc, v1qt, eb_v1q, cap, di, 1.5, c_def=2.0, real_ok=ok_hy_v1)["mean_utility"]
        sec7["semi_synthetic_v2_qwen35_to_hy4"][rlbl] = _mean_5("Tri-VoI-MDP (Deploy-Self)", v2qc, v2qt, v2_map["Qwen/Qwen3.5-35B-A3B"][2], cap, di, 1.5, c_def=2.0, real_ok=ok_hy_v2)["mean_utility"]

    sec8_v3 = {
        mid: {reg: _mean_5("Tri-VoI-MDP (Deploy-Self)", cp3, tp3, HeldOutCalibrator(cp3, stratify_post_clear=False), cap, di, ca) for reg, cap, di, ca in [("Cap=2, c=1.5", 2, 2, 1.5), ("Cap=2, c=2.5", 2, 2, 2.5), ("Cap=1/3, c=1.5", 1, 3, 1.5)]}
        for mid, cp3, tp3 in [("Qwen/Qwen3.5-35B-A3B", v3qc, v3qt), ("deepseek-ai/DeepSeek-V3.2", v3dc, v3dt)]
    }
    q35_ok_h = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in mhqt}
    ds_ok_h = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in mhdt}
    q35_tok_h, q35_tok_hu = build_real_specialist_token_maps(mhqt)
    ds_tok_h, ds_tok_hu = build_real_specialist_token_maps(mhdt)
    eb_mhq = HeldOutCalibrator(mhqc, stratify_post_clear=False)
    mh8c_cap = [{**r, "item": {**r["item"], "require_defer_for_ok": False}} for r in mh8c]
    mh8t_cap = [{**r, "item": {**r["item"], "require_defer_for_ok": False}} for r in mh8t]
    eb_mh8_cap = HeldOutCalibrator(mh8c_cap, stratify_post_clear=False)
    sec8_h = {
        "scope_compliance_qwen35_to_deepseek": {reg: _mean_5("Tri-VoI-MDP (Deploy-Self)", mhqc, mhqt, eb_mhq, cap, di, 1.5, c_def=cdef, real_ok=ds_ok_h, real_tok=ds_tok_h, real_tok_uncl=ds_tok_hu) for reg, cap, di, cdef in [("Cap=2, c_def=2.0, c=1.5", 2, 2, 2.0), ("Cap=2, c_def=4.0, c=1.5", 2, 2, 4.0), ("Cap=1/3, c_def=2.0, c=1.5", 1, 3, 2.0)]},
        "pure_cap_gap_qwen8b_to_qwen35": {reg: _mean_5("Tri-VoI-MDP (Deploy-Self)", mh8c_cap, mh8t_cap, eb_mh8_cap, cap, di, 1.5, c_def=2.0, real_ok=q35_ok_h, real_tok=q35_tok_h, real_tok_uncl=q35_tok_hu) for reg, cap, di in [("Cap=2, c_def=2.0, c=1.5", 2, 2), ("Cap=1/3, c_def=2.0, c=1.5", 1, 3)]},
        "pure_cap_gap_qwen8b_to_deepseek": {reg: _mean_5("Tri-VoI-MDP (Deploy-Self)", mh8c_cap, mh8t_cap, eb_mh8_cap, cap, di, 1.5, c_def=2.0, real_ok=ds_ok_h, real_tok=ds_tok_h, real_tok_uncl=ds_tok_hu) for reg, cap, di in [("Cap=2, c_def=2.0, c=1.5", 2, 2), ("Cap=1/3, c_def=2.0, c=1.5", 1, 3)]},
    }

    payload = {
        "budget": {"live_calls": 0, "cached_hits": 0, "estimated_rmb": 0.0},
        "table1": table1, "table2": table2,
        "phase2d_v1": p2d_v1, "phase2d_v2": p2d_v2, "phase2d_public_tri": p2d_pt,
        "decomposition_2x2_rows": decomp_rows, "resplits_20": resplits_20, "two_call_tok_rows": tok_rows,
        "section7_real_spec": sec7, "section8_v3": sec8_v3, "section8_holdout": sec8_h,
    }
    (out_dir / "deploy_self_canonical_upgrade.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _reproduce_all(release_dir: Path, out_dir: Path, workers: int, write_manifest: bool, verify_hashes: bool) -> None:
    traj_dir = release_dir / "trajectories"
    ref_dir = release_dir / "reference_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. MediQ-Test-Disjoint (Protocols I-III, 30 perms, 3000-boot, Holm Families A/B/C)
    print("[1/5] Recomputing MediQ-Test-Disjoint (Protocols I-III, 30 perms, Holm-Bonferroni)...", flush=True)
    _recompute_mediq_test_disjoint(traj_dir, out_dir, workers=workers)

    # 2. Attribution & 96-cell map + KL-PBD (Warm, 2C)
    print("[2/5] Recomputing 12-suite attribution, 96-cell sweep, and KL-PBD+ (Warm, 2C)...", flush=True)
    _recompute_attribution(traj_dir, ref_dir, out_dir, workers=workers)

    # 3. Deploy-Self Canonical Upgrade (Tables 1-3, Sec 4-8)
    print("[3/5] Recomputing Deploy-Self canonical upgrade (Tables 1-3, Sec 4-8)...", flush=True)
    _recompute_deploy_self_upgrade(traj_dir, ref_dir, out_dir, workers=workers)

    # 4. Canonical Tables (.md & .tex) + Figures 1, 3, 4
    print("[4/5] Generating IJCAI 2027 canonical tables (.md & .tex) and Figures 1, 3, 4...", flush=True)
    generate_tables(results_dir=out_dir, reference_dir=ref_dir)
    generate_figures(results_dir=out_dir, figs_dir=out_dir / "figs")

    # 5. Formal Theory Verification + Fig 2
    print("[5/5] Verifying Theorems 1-4 & Propositions 5-5B and generating Figure 2...", flush=True)
    theory_override = {
        "v1_clean": _load_traj(traj_dir, "v1_clean__qwen35"),
        "v1_glm": _load_traj(traj_dir, "v1_clean__glm45air"),
        "v1_q8b": _load_traj(traj_dir, "v1_clean__qwen8b"),
    }
    p5_ref = out_dir / "prop5_paradox_audit.json"
    if not p5_ref.exists() and (ref_dir / "prop5_paradox_audit.json").exists():
        p5_ref = ref_dir / "prop5_paradox_audit.json"
    run_theory_package(results_dir=out_dir, trajectories_override=theory_override, prop5_audit_json=p5_ref)

    deterministic_relpaths = [
        "mediq_test_disjoint_eval.json",
        "attribution_and_dedup_audit.json",
        "deploy_self_canonical_upgrade.json",
        "ijcai2027_canonical_tables.md",
        "ijcai2027_canonical_tables.tex",
        "theory/theory_verification.json",
        "theory/theory_verification.md",
    ]
    figure_relpaths = [
        "figs/fig1_mdp_mechanism_and_regret.pdf",
        "figs/fig1_mdp_mechanism_and_regret.png",
        "figs/fig2_theory_verification.pdf",
        "figs/fig2_theory_verification.png",
        "figs/fig3_efficiency_and_c_ask_phase.pdf",
        "figs/fig3_efficiency_and_c_ask_phase.png",
        "figs/fig4_mediq_disjoint_clinical_blind.pdf",
        "figs/fig4_mediq_disjoint_clinical_blind.png",
    ]
    manifest_path = release_dir / "manifest_sha256.json"
    if write_manifest:
        man = {
            "release_version": RELEASE_VERSION,
            "release_date": RELEASE_DATE,
            "deterministic_outputs": {rel: _sha256_file(out_dir / rel) for rel in deterministic_relpaths},
            "figures_expected_present": figure_relpaths,
            "figure_sizes": {rel: (out_dir / rel).stat().st_size for rel in figure_relpaths},
            "trajectories_sha256": {p.name: _sha256_file(p) for p in sorted(traj_dir.glob("*.json"))},
        }
        manifest_path.write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Wrote SHA-256 manifest to {manifest_path}", flush=True)

    if verify_hashes:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest file: {manifest_path}")
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel, expected_sha in man["deterministic_outputs"].items():
            fp = out_dir / rel
            if not fp.exists():
                raise AssertionError(f"Missing reproduced file: {fp}")
            actual_sha = _sha256_file(fp)
            if actual_sha != expected_sha:
                raise AssertionError(f"SHA-256 mismatch on {rel}: expected {expected_sha}, got {actual_sha}")
        for rel in man["figures_expected_present"]:
            fp = out_dir / rel
            if not fp.exists() or fp.stat().st_size < 1024:
                raise AssertionError(f"Missing or empty figure artifact: {fp}")
            head = fp.read_bytes()[:8]
            if rel.endswith(".pdf") and not head.startswith(b"%PDF-"):
                raise AssertionError(f"Invalid PDF header in {fp}")
            if rel.endswith(".png") and not head.startswith(b"\x89PNG\r\n\x1a\n"):
                raise AssertionError(f"Invalid PNG header in {fp}")
        print(f"VERIFIED: All {len(deterministic_relpaths)} deterministic outputs match exact SHA-256 and all {len(figure_relpaths)} PDF/PNG figures valid.", flush=True)


def main() -> None:
    default_root = Path(__file__).resolve().parent
    default_rel = (default_root / "anonymized_release") if (default_root / "anonymized_release").exists() else default_root
    ap = argparse.ArgumentParser(description="Offline IJCAI 2027 End-to-End Reproducer")
    ap.add_argument("--release-dir", type=Path, default=default_rel)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--verify-hashes", action="store_true")
    ap.add_argument("--block-network", action="store_true")
    args = ap.parse_args()

    if args.block_network:
        _disable_outbound_network()
    out_dir = args.out_dir or (args.release_dir / "reproduced_results")
    _reproduce_all(
        release_dir=args.release_dir,
        out_dir=out_dir,
        workers=max(1, int(args.workers)),
        write_manifest=bool(args.write_manifest),
        verify_hashes=bool(args.verify_hashes),
    )


if __name__ == "__main__":
    main()
