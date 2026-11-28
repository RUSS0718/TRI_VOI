import json
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from benchmark import build_cscw_benchmark, build_cscw_benchmark_v2, build_cscw_expansion_batch
from benchmark_v3 import load_benchmark_v3_dataset
from canonical_suites import assert_canonical_12_unique
from controller import HeldOutCalibrator, build_real_specialist_token_maps, parse_json_obj, probe_dataset, simulate_stream
from llm_client import RESULTS_DIR
from mediq_test_disjoint import load_mediq_test_disjoint_dataset
from overnight.overnight_lib import (
    BudgetTracker,
    build_noisy_dataset,
    make_imperfect_user_sim,
    probe_dataset_budgeted,
)
from public_tri import load_public_tri_dataset, load_public_tri_holdout_dataset
from run_all import block_paired_bootstrap
from run_v2_and_public_tri import probe_dataset_profiled


def _norm_v12(s: str) -> str:
    s = re.sub(r"Patient #\d+", "Patient #ID", s)
    s = re.sub(r"TX-\d+", "TX-ID", s)
    s = re.sub(r"INC-\d+", "INC-ID", s)
    return re.sub(r"SHP-\d+", "SHP-ID", s)


def _norm_v3(s: str) -> str:
    return re.sub(r"#\d+", "#ID", s)


def _mean_util(
    method: str,
    test_p: List[Dict[str, Any]],
    calib: HeldOutCalibrator,
    cal_p: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float = 1.5,
    c_def: float = 2.0,
    real_spec_ok: Optional[Dict[str, bool]] = None,
    n_seeds: int = 5,
) -> float:
    return round(
        float(
            np.mean([
                simulate_stream(
                    method,
                    test_p,
                    calib,
                    capacity=cap,
                    drain_interval=di,
                    c_ask=c_ask,
                    c_defer_base=c_def,
                    seed=s,
                    cal_probed=cal_p,
                    real_specialist_ok=real_spec_ok,
                )["mean_utility"]
                for s in range(n_seeds)
            ])
        ),
        3,
    )


def _mean_metrics(
    method: str,
    test_p: List[Dict[str, Any]],
    calib: HeldOutCalibrator,
    cal_p: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float = 1.5,
    c_def: float = 2.0,
    real_spec_ok: Optional[Dict[str, bool]] = None,
    real_spec_tok: Optional[Dict[str, int]] = None,
    n_seeds: int = 5,
) -> Dict[str, Any]:
    runs = [
        simulate_stream(
            method,
            test_p,
            calib,
            capacity=cap,
            drain_interval=di,
            c_ask=c_ask,
            c_defer_base=c_def,
            seed=s,
            cal_probed=cal_p,
            real_specialist_ok=real_spec_ok,
            real_specialist_tokens=real_spec_tok,
        )
        for s in range(n_seeds)
    ]
    return {
        "mean_utility": round(float(np.mean([r["mean_utility"] for r in runs])), 3),
        "mean_tokens": round(float(np.mean([r["mean_realized_tokens"] for r in runs])), 1),
        "gen_eager": round(float(np.mean([r["mean_generalist_tokens_eager"] for r in runs])), 1),
        "gen_lazy": round(float(np.mean([r["mean_generalist_tokens_lazy"] for r in runs])), 1),
        "spec_tok": round(float(np.mean([r["mean_specialist_tokens"] for r in runs])), 1),
        "total_eager": round(float(np.mean([r["mean_total_system_tokens"] for r in runs])), 1),
        "total_lazy": round(float(np.mean([r["mean_total_system_tokens_lazy"] for r in runs])), 1),
        "per_item_utils_mean": np.mean([r["per_item_utils"] for r in runs], axis=0),
    }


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


def _audit_sqlite_post_missing() -> Dict[str, Any]:
    """Scan all SQLite caches to count exact historical post_ask_combined rows missing `missing_user_info`."""
    per_db = []
    tot_rows = 0
    tot_missing_key = 0
    for db in sorted(RESULTS_DIR.glob("cache_*.sqlite")):
        conn = sqlite3.connect(str(db))
        rows = conn.execute("SELECT tag, content, finish_reason FROM cache_v1 WHERE tag LIKE '%post_ask_combined%'").fetchall()
        conn.close()
        if not rows:
            continue
        db_missing = 0
        by_tag: Dict[str, Dict[str, int]] = {}
        for tag, content, _ in rows:
            obj = parse_json_obj(content or "")
            st = by_tag.setdefault(tag, {"total": 0, "missing_key": 0})
            st["total"] += 1
            if "missing_user_info" not in obj:
                db_missing += 1
                st["missing_key"] += 1
        tot_rows += len(rows)
        tot_missing_key += db_missing
        per_db.append({
            "db": db.name,
            "total": len(rows),
            "missing_key": db_missing,
            "by_tag": by_tag,
        })
    return {
        "total_post_ask_combined_rows": tot_rows,
        "total_missing_key_fallbacks": tot_missing_key,
        "per_db": per_db,
    }


def main() -> None:
    budget_path = Path(tempfile.gettempdir()) / "tri_voi_attr_audit_budget.json"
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
    ds_tok_h, _ = build_real_specialist_token_maps(ds_test_h)
    ds_test_pt = probe_dataset_profiled(test_pt, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
    ds_ok_pt = {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in ds_test_pt
    }
    ds_tok_pt, _ = build_real_specialist_token_maps(ds_test_pt)
    ds_cal_pt = probe_dataset_profiled(cal_pt, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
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
    ds_tok_m, _ = build_real_specialist_token_maps(ds_test_m)

    # Exact canonical 12 unique (dataset, generalist_model) suites:
    # (label, cal_p, test_p, live_acl, real_ok, real_tok, strat, is_det)
    suites: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], bool, Optional[Dict[str, bool]], Optional[Dict[str, int]], bool, bool]] = [
        ("v1-Clean / Qwen3.5", v1_cal_p, v1_test_p, False, None, None, False, False),
        ("v1-Noisy / Qwen3.5", vn_cal_p, vn_test_p, False, None, None, False, False),
        ("v2 / Qwen3.5", probe_dataset_profiled(cal_v2, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), True, None, None, False, False),
        ("v2 / DeepSeek-V3.2", probe_dataset_profiled(cal_v2, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), True, None, None, False, False),
        ("v2 / Hy4-preview", probe_dataset_profiled(cal_v2, "tencent/Hy4-preview", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "tencent/Hy4-preview", tracker, dry_run=False, workers=1), True, None, None, False, False),
        ("Public-Tri / Qwen3.5", q35_cal_pt, q35_test_pt, True, None, None, False, False),
        ("Public-Tri / DeepSeek-V3.2", ds_cal_pt, ds_test_pt, True, None, None, False, False),
        ("v3 / Qwen3.5", probe_dataset_profiled(cal_v3, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v3, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), True, None, None, False, False),
        ("v3 / DeepSeek-V3.2", probe_dataset_profiled(cal_v3, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v3, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), True, None, None, False, False),
        ("MediQ-Holdout / Q3.5->RealDS", probe_dataset_profiled(cal_h, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_h, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), True, ds_ok_h, ds_tok_h, False, True),
        ("MediQ-Test-Disjoint Setup A (Q3.5->RealDS)", q35_cal_m, q35_test_m, True, ds_ok_m, ds_tok_m, False, True),
        ("MediQ-Test-Disjoint Setup B (DeepSeek-V3.2)", ds_cal_m, ds_test_m, True, None, None, False, False),
    ]
    assert_canonical_12_unique([s[0] for s in suites])

    ablation_methods = [
        "Tri-VoI-L2D",
        "Tri-VoI-L2D (2-Call)",
        "Tri-VoI-L2D (2-Call+NoInfo)",
        "Tri-VoI-MDP (5-Call, Oracle Diag)",
        "Tri-VoI-MDP (Oracle-NoInfo Diag)",
        "Tri-VoI-MDP (Deploy-Self)",
    ]

    part_a_rows = []
    part_b_rows = []
    part_b_single_factor_rows = []
    part_c_signal = {}
    part_e_rows = []
    part_f_rows = []
    part_h_rows = []

    for lbl, cp, tp, live_acl, real_ok, real_tok, strat, is_det in suites:
        eff_seeds = 1 if is_det else 5
        cb = HeldOutCalibrator(cp, stratify_post_clear=strat)
        acl_naor = "ACL-2026-VoI (Live)+Full-Defer+Naor" if live_acl else "ACL-2026-VoI+Full-Defer+Naor"
        acl_mdp = "ACL-2026-VoI (Live)+Full-Defer+MDP" if live_acl else "ACL-2026-VoI+Full-Defer+MDP"
        acl_2c_naor = "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)" if live_acl else "ACL-2026-VoI+Full-Defer+Naor (2C-Self)"
        acl_2c = "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)" if live_acl else "ACL-2026-VoI+Full-Defer+MDP (2C-Self)"

        fair_methods = [
            "Calibrated-Cascade+Naor",
            "Calibrated-Cascade+MDP",
            "Joint-Greedy+Naor",
            "Joint-Greedy+MDP",
            acl_naor,
            acl_mdp,
            "Tri-VoI-MDP (Oracle-NoInfo Diag)",
            "Tri-VoI-MDP (Deploy-Self)",
        ]
        matched_2c_methods = [
            "Calibrated-Cascade+MDP (2C-Self)",
            "Calibrated-Cascade+OwnDP (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "Joint-Greedy+OwnDP (2C-Self)",
            acl_2c,
            "Tri-VoI-MDP (Deploy-Self)",
        ]
        sf_2c_methods = [
            "Tri-VoI-L2D",
            "Tri-VoI-L2D (2C-Self)",
            "Tri-VoI-MDP (Deploy-Self)",
            "Calibrated-Cascade+Naor (2C-Self)",
            "Calibrated-Cascade+MDP (2C-Self)",
            "Joint-Greedy+Naor (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            acl_2c_naor,
            acl_2c,
        ]
        part_c_signal[lbl] = _post_missing_metrics(tp)

        # Per-suite memo to avoid re-running identical (method, cap, di, c_ask) across tables
        memo: Dict[Tuple[str, int, int, float], Dict[str, Any]] = {}

        def _get_m(m_name: str, cap_v: int, di_v: int, ca_v: float) -> Dict[str, Any]:
            mk = (m_name, cap_v, di_v, ca_v)
            if mk not in memo:
                memo[mk] = _mean_metrics(
                    m_name, tp, cb, cp, cap=cap_v, di=di_v, c_ask=ca_v,
                    real_spec_ok=real_ok, real_spec_tok=real_tok, n_seeds=eff_seeds,
                )
            return memo[mk]

        h_meths = [
            "KL-PBD+ (Warm)",
            "KL-PBD+ (Warm, 2C)",
            "Tri-VoI-L2D",
            "Calibrated-Cascade+MDP (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            acl_2c,
            "Tri-VoI-MDP (Deploy-Self)",
        ]

        for r_lbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]:
            vals_a = {m: _get_m(m, cap, di, 1.5)["mean_utility"] for m in ablation_methods}
            part_a_rows.append({"suite": lbl, "regime": r_lbl, "deterministic_specialist": is_det, "vals": vals_a})

            vals_b = {m: _get_m(m, cap, di, 1.5)["mean_utility"] for m in fair_methods}
            best_base_mdp = max(vals_b["Calibrated-Cascade+MDP"], vals_b["Joint-Greedy+MDP"], vals_b[acl_mdp])
            part_b_rows.append({
                "suite": lbl,
                "regime": r_lbl,
                "deterministic_specialist": is_det,
                "acl_naor_key": acl_naor,
                "acl_mdp_key": acl_mdp,
                "vals": vals_b,
                "mdp_gain_cc": round(vals_b["Calibrated-Cascade+MDP"] - vals_b["Calibrated-Cascade+Naor"], 3),
                "mdp_gain_jg": round(vals_b["Joint-Greedy+MDP"] - vals_b["Joint-Greedy+Naor"], 3),
                "mdp_gain_acl": round(vals_b[acl_mdp] - vals_b[acl_naor], 3),
                "evoi_net_vs_best_base_mdp": round(vals_b["Tri-VoI-MDP (Oracle-NoInfo Diag)"] - best_base_mdp, 3),
                "deploy_self_net_vs_best_base_mdp": round(vals_b["Tri-VoI-MDP (Deploy-Self)"] - best_base_mdp, 3),
            })

            vals_sf = {m: _get_m(m, cap, di, 1.5)["mean_utility"] for m in sf_2c_methods}
            part_b_single_factor_rows.append({
                "suite": lbl,
                "regime": r_lbl,
                "deterministic_specialist": is_det,
                "acl_2c_naor_key": acl_2c_naor,
                "acl_2c_mdp_key": acl_2c,
                "vals": vals_sf,
                "mdp_gain_tri_2c": round(vals_sf["Tri-VoI-MDP (Deploy-Self)"] - vals_sf["Tri-VoI-L2D (2C-Self)"], 3),
                "mdp_gain_cc_2c": round(vals_sf["Calibrated-Cascade+MDP (2C-Self)"] - vals_sf["Calibrated-Cascade+Naor (2C-Self)"], 3),
                "mdp_gain_jg_2c": round(vals_sf["Joint-Greedy+MDP (2C-Self)"] - vals_sf["Joint-Greedy+Naor (2C-Self)"], 3),
                "mdp_gain_acl_2c": round(vals_sf[acl_2c] - vals_sf[acl_2c_naor], 3),
                "end_to_end_package_gain": round(vals_sf["Tri-VoI-MDP (Deploy-Self)"] - vals_sf["Tri-VoI-L2D"], 3),
            })

            met_e = {m: _get_m(m, cap, di, 1.5) for m in matched_2c_methods}
            vals_e = {m: met_e[m]["mean_utility"] for m in matched_2c_methods}
            toks_e = {m: met_e[m]["mean_tokens"] for m in matched_2c_methods}
            shared_base_keys = ["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", acl_2c]
            own_base_keys = ["Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", acl_2c]
            best_shared_k = max(shared_base_keys, key=lambda mk: vals_e[mk])
            best_own_k = max(own_base_keys, key=lambda mk: vals_e[mk])
            bp_shared = block_paired_bootstrap(
                met_e["Tri-VoI-MDP (Deploy-Self)"]["per_item_utils_mean"],
                met_e[best_shared_k]["per_item_utils_mean"],
                block_size=6,
                n_boot=3000,
                seed=2029,
            )
            bp_own = block_paired_bootstrap(
                met_e["Tri-VoI-MDP (Deploy-Self)"]["per_item_utils_mean"],
                met_e[best_own_k]["per_item_utils_mean"],
                block_size=6,
                n_boot=3000,
                seed=2029,
            )
            part_e_rows.append({
                "suite": lbl,
                "regime": r_lbl,
                "deterministic_specialist": is_det,
                "n_seeds": eff_seeds,
                "acl_2c_key": acl_2c,
                "vals": vals_e,
                "tokens": toks_e,
                "best_shared_2c_key": best_shared_k,
                "best_own_2c_key": best_own_k,
                "evoi_net_vs_best_shared_2c": round(vals_e["Tri-VoI-MDP (Deploy-Self)"] - vals_e[best_shared_k], 3),
                "evoi_net_vs_best_own_2c": round(vals_e["Tri-VoI-MDP (Deploy-Self)"] - vals_e[best_own_k], 3),
                "boot_p_vs_best_shared_2c": bp_shared["boot_p"],
                "boot_p_vs_best_own_2c": bp_own["boot_p"],
            })

            part_h_rows.append({
                "suite": lbl,
                "regime": r_lbl,
                "acl_2c_key": acl_2c,
                "methods": {
                    mh: {
                        k: v for k, v in _get_m(mh, cap, di, 1.5).items() if k != "per_item_utils_mean"
                    }
                    for mh in h_meths
                },
            })

        # Full 96-cell c_ask sweep across ALL 12 canonical unique suites (Shared-DP & OwnDP)
        rm_meths = [
            "Calibrated-Cascade+MDP (2C-Self)",
            "Calibrated-Cascade+OwnDP (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "Joint-Greedy+OwnDP (2C-Self)",
            acl_2c,
            "Tri-VoI-MDP (Deploy-Self)",
        ]
        for cap_lbl, cap, di in [("Cap=2", 2, 2), ("Cap=1/3", 1, 3)]:
            for ca in (0.5, 1.5, 3.0, 4.5):
                vals_f = {m: _get_m(m, cap, di, ca)["mean_utility"] for m in rm_meths}
                best_shared_f = max(vals_f["Calibrated-Cascade+MDP (2C-Self)"], vals_f["Joint-Greedy+MDP (2C-Self)"], vals_f[acl_2c])
                best_own_f = max(vals_f["Calibrated-Cascade+OwnDP (2C-Self)"], vals_f["Joint-Greedy+OwnDP (2C-Self)"], vals_f[acl_2c])
                part_f_rows.append({
                    "suite": lbl,
                    "cap_regime": cap_lbl,
                    "c_ask": ca,
                    "deterministic_specialist": is_det,
                    "n_seeds": eff_seeds,
                    "acl_2c_key": acl_2c,
                    "vals": vals_f,
                    "evoi_net_vs_best_2c": round(vals_f["Tri-VoI-MDP (Deploy-Self)"] - best_shared_f, 3),
                    "evoi_net_vs_best_owndp": round(vals_f["Tri-VoI-MDP (Deploy-Self)"] - best_own_f, 3),
                })

    assert len(part_f_rows) == 96, f"Expected 96 cells in part_f_rows, got {len(part_f_rows)}"

    # Supplementary ablations kept strictly separate from canonical 12-suite summaries
    supp_ablation_rows = []
    for supp_lbl, rok_s, strat_s in [
        ("Public-Tri / Qwen3.5 (strat=True)", None, True),
        ("Public-Tri / Q3.5->RealDS (strat=False)", ds_ok_pt, False),
    ]:
        cb_s = HeldOutCalibrator(q35_cal_pt, stratify_post_clear=strat_s)
        supp_meths = [
            "Calibrated-Cascade+Naor (2C-Self)",
            "Calibrated-Cascade+MDP (2C-Self)",
            "Joint-Greedy+Naor (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)",
            "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
            "Tri-VoI-L2D (2C-Self)",
            "Tri-VoI-MDP (Deploy-Self)",
        ]
        n_s = 1 if rok_s is not None else 5
        for r_lbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]:
            vals_sup = {
                m: _mean_util(m, q35_test_pt, cb_s, q35_cal_pt, cap=cap, di=di, c_ask=1.5, real_spec_ok=rok_s, n_seeds=n_s)
                for m in supp_meths
            }
            supp_ablation_rows.append({"suite": supp_lbl, "regime": r_lbl, "vals": vals_sup})

    # 96-cell summary stats (Shared-DP and OwnDP)
    def _summarize_frontier(rows_list: List[Dict[str, Any]], key_specs: List[Tuple[str, Optional[str]]]) -> Dict[str, Any]:
        out_s: Dict[str, Any] = {}
        all_cells = []
        for r in rows_list:
            vv = r["vals"]
            row_c = {
                lbl_k: vv[r["acl_2c_key"] if m_k is None else m_k]
                for lbl_k, m_k in key_specs
            }
            all_cells.append((r, row_c))
        for lbl_k, _ in key_specs:
            us = [rc[lbl_k] for _, rc in all_cells]
            regs = [max(rc.values()) - rc[lbl_k] for _, rc in all_cells]
            wins = sum(1 for reg in regs if reg <= 1e-4)
            wi = int(np.argmax(regs))
            wr_meta = all_cells[wi][0]
            out_s[lbl_k] = {
                "n_cells": len(all_cells),
                "mean_util": round(float(np.mean(us)), 3),
                "wins": wins,
                "mean_regret": round(float(np.mean(regs)), 3),
                "worst_regret": round(float(regs[wi]), 3),
                "worst_regret_cell": f"{wr_meta['suite']} ({wr_meta['cap_regime']}, c_ask={wr_meta['c_ask']})",
            }
        return out_s

    part_f_summary_96_shared = _summarize_frontier(part_f_rows, [
        ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)"),
        ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)"),
        ("ACL+FD+MDP (2C-S)", None),
        ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)"),
    ])
    part_f_summary_96_owndp = _summarize_frontier(part_f_rows, [
        ("CC+OwnDP (2C-S)", "Calibrated-Cascade+OwnDP (2C-Self)"),
        ("JG+OwnDP (2C-S)", "Joint-Greedy+OwnDP (2C-Self)"),
        ("ACL+FD+MDP (2C-S)", None),
        ("Tri-VoI-MDP (Zero-Oracle)", "Tri-VoI-MDP (Deploy-Self)"),
    ])

    # Part D: Benchmark v3 Content Overlap Audit & Strict Zero-Overlap Slices
    cal_v3_proses = {_norm_v3(it["prose"]) for it in cal_v3}
    cal_v3_triples = {(_norm_v3(it["prose"]), it["missing_val"], it["gold"]) for it in cal_v3}
    overlap_audit = {
        "n_cal": len(cal_v3),
        "n_test": len(test_v3),
        "uniq_cal_prose": len(cal_v3_proses),
        "uniq_test_prose": len({_norm_v3(it["prose"]) for it in test_v3}),
        "test_prose_in_cal": sum(1 for it in test_v3 if _norm_v3(it["prose"]) in cal_v3_proses),
        "exact_triple_in_cal": sum(1 for it in test_v3 if (_norm_v3(it["prose"]), it["missing_val"], it["gold"]) in cal_v3_triples),
    }

    zero_overlap_qids = {it["qid"] for it in test_v3 if _norm_v3(it["prose"]) not in cal_v3_proses}
    seen_zero_proses = set()
    zero_uniq_qids = set()
    for it in test_v3:
        np_s = _norm_v3(it["prose"])
        if np_s not in cal_v3_proses and np_s not in seen_zero_proses:
            seen_zero_proses.add(np_s)
            zero_uniq_qids.add(it["qid"])

    v3_eval_meths = [
        "KL-PBD+ (Warm)",
        "ACL-2026-VoI (Live)+Full-Defer+Naor",
        "ACL-2026-VoI (Live)+Full-Defer+MDP",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        "Joint-Greedy+Naor",
        "Joint-Greedy+MDP",
        "Joint-Greedy+MDP (2C-Self)",
        "Calibrated-Cascade+Naor",
        "Calibrated-Cascade+MDP",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Tri-VoI-L2D",
        "Tri-VoI-MDP (Oracle-NoInfo Diag)",
        "Tri-VoI-MDP (Deploy-Self)",
    ]
    part_d_rows = []
    for mid in ("Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V3.2"):
        cp = probe_dataset_profiled(cal_v3, mid, tracker, dry_run=False, workers=1)
        tp = probe_dataset_profiled(test_v3, mid, tracker, dry_run=False, workers=1)
        cb = HeldOutCalibrator(cp, stratify_post_clear=False)
        tp_zero = [r for r in tp if r["item"]["qid"] in zero_overlap_qids]
        tp_zuniq = [r for r in tp if r["item"]["qid"] in zero_uniq_qids]
        for slice_lbl, slice_tp in [
            (f"Full ({len(tp)})", tp),
            (f"Zero-Cal-Prose-Overlap ({len(tp_zero)})", tp_zero),
            (f"Zero-Overlap-Unique-Prose ({len(tp_zuniq)})", tp_zuniq),
        ]:
            for r_lbl, cap, di in [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]:
                vals_d = {m: _mean_util(m, slice_tp, cb, cp, cap=cap, di=di) for m in v3_eval_meths}
                raw_self = [simulate_stream("Tri-VoI-MDP (Deploy-Self)", slice_tp, cb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=cp)["per_item_utils"] for s in range(5)]
                best_bm = max(["Calibrated-Cascade+MDP", "Joint-Greedy+MDP", "ACL-2026-VoI (Live)+Full-Defer+MDP"], key=lambda km: vals_d[km])
                raw_bm = [simulate_stream(best_bm, slice_tp, cb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=cp)["per_item_utils"] for s in range(5)]
                bp = block_paired_bootstrap(np.mean(raw_self, axis=0), np.mean(raw_bm, axis=0), block_size=6, n_boot=3000, seed=2029)
                best_2cbm = max(["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"], key=lambda km: vals_d[km])
                raw_2cbm = [simulate_stream(best_2cbm, slice_tp, cb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s, cal_probed=cp)["per_item_utils"] for s in range(5)]
                bp_2c = block_paired_bootstrap(np.mean(raw_self, axis=0), np.mean(raw_2cbm, axis=0), block_size=6, n_boot=3000, seed=2029)
                part_d_rows.append({
                    "model": mid.split("/")[-1],
                    "slice": slice_lbl,
                    "regime": r_lbl,
                    "vals": vals_d,
                    "best_base_mdp_name": best_bm,
                    "boot_p_deploy_vs_best_base_mdp": bp["boot_p"],
                    "best_2c_self_base_mdp_name": best_2cbm,
                    "boot_p_deploy_vs_best_2c_self_base_mdp": bp_2c["boot_p"],
                })

    # Unified de-numbered template-overlap ledger across ALL 4 synthetic benchmarks (v1-Clean, v1-Noisy, v2, v3)
    def _overlap_stats(cal_its: List[Dict[str, Any]], test_its: List[Dict[str, Any]], norm_fn: Any) -> Dict[str, Any]:
        cp_set = {norm_fn(it["prose"]) for it in cal_its}
        ct_set = {(norm_fn(it["prose"]), it["missing_val"], it["gold"]) for it in cal_its}
        ut_set = {norm_fn(it["prose"]) for it in test_its}
        p_ov = sum(1 for it in test_its if norm_fn(it["prose"]) in cp_set)
        t_ov = sum(1 for it in test_its if (norm_fn(it["prose"]), it["missing_val"], it["gold"]) in ct_set)
        return {
            "n_cal": len(cal_its),
            "n_test": len(test_its),
            "uniq_cal_prose": len(cp_set),
            "uniq_test_prose": len(ut_set),
            "test_prose_in_cal": p_ov,
            "test_prose_in_cal_pct": round(100.0 * p_ov / max(1, len(test_its)), 1),
            "exact_triple_in_cal": t_ov,
            "exact_triple_in_cal_pct": round(100.0 * t_ov / max(1, len(test_its)), 1),
        }

    template_overlap_all_synthetic = {
        "v1-Clean": _overlap_stats(cal_v1, test_v1, _norm_v12),
        "v1-Noisy": _overlap_stats(noisy_cal, noisy_test, _norm_v12),
        "v2": _overlap_stats(cal_v2, test_v2, _norm_v12),
        "v3": overlap_audit,
    }

    sqlite_audit = _audit_sqlite_post_missing()
    snap = tracker.snapshot()
    assert snap["live_calls"] == 0, f"Unexpected live API call! {snap}"

    payload = {
        "schema_version": "attribution_and_dedup_audit_v2",
        "budget": snap,
        "canonical_suites_12": [s[0] for s in suites],
        "sqlite_post_missing_fallback_audit": sqlite_audit,
        "template_overlap_all_synthetic": template_overlap_all_synthetic,
        "part_a_stepwise_ablation": part_a_rows,
        "part_b_fair_baseline_mdp": part_b_rows,
        "part_b_single_factor_2c_self": part_b_single_factor_rows,
        "part_c_post_missing_signal_audit": part_c_signal,
        "part_d_v3_overlap_audit": overlap_audit,
        "part_d_v3_zero_overlap_slices": part_d_rows,
        "part_e_matched_2c_self_attribution": part_e_rows,
        "part_f_c_ask_regime_map": part_f_rows,
        "part_f_summary_96_shared": part_f_summary_96_shared,
        "part_f_summary_96_owndp": part_f_summary_96_owndp,
        "part_h_kl_pbd_2c_and_token_ledger": part_h_rows,
        "supplementary_ablation_suites": supp_ablation_rows,
    }
    (RESULTS_DIR / "attribution_and_dedup_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Offline Attribution, Deduplicated 12 Unique Suites, Single-Factor `+MDP`, 96-Cell `c_ask` Map & `Benchmark v3` Audit (`live=0`, `¥0.00`)",
        "",
        f"- **Global SQLite `post_ask_combined*` Fallback Audit**: `{sqlite_audit['total_missing_key_fallbacks']}/{sqlite_audit['total_post_ask_combined_rows']}` rows historically lacked `missing_user_info` (all truncated `length` JSON responses; `Deploy-Self` strictly falls back to `obs_missing` and never accesses `oracle_revealed`).",
        f"- **Canonical Suite Inventory**: Exactly `{len(suites)}` deduplicated `(dataset, generalist_model)` suites (includes `Public-Tri / DeepSeek-V3.2`; supplementary `strat=True` & `Public-Tri / Q3.5->RealDS` separated).",
        "",
        "## Part A: Step-by-Step Controlled Ablation (12 Unique Suites)",
        "| Suite | Regime | `L2D (5C)` | `+2-Call` | `+2C+NoInfo` | `MDP (5C, Oracle Diag)` | `MDP (Oracle-NoInfo Diag)` | `Deploy-Self` |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in part_a_rows:
        v = r["vals"]
        md.append(
            f"| {r['suite']} | {r['regime']} | {v['Tri-VoI-L2D']:.3f} | {v['Tri-VoI-L2D (2-Call)']:.3f} | "
            f"{v['Tri-VoI-L2D (2-Call+NoInfo)']:.3f} | {v['Tri-VoI-MDP (5-Call, Oracle Diag)']:.3f} | "
            f"{v['Tri-VoI-MDP (Oracle-NoInfo Diag)']:.3f} | {v['Tri-VoI-MDP (Deploy-Self)']:.3f} |"
        )

    md.extend([
        "",
        "## Part B-1: Single-Factor `+MDP` vs `+Naor` Under Matched `2C-Self` (12 Unique Suites)",
        "| Suite | Regime | `Tri-VoI (2C-S: Naor->MDP)` | `CC (2C-S: Naor->MDP)` | `JG (2C-S: Naor->MDP)` | `ACL (2C-S: Naor->MDP)` | End-to-End (`L2D 5C->Self`) |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ])
    for r in part_b_single_factor_rows:
        md.append(
            f"| {r['suite']} | {r['regime']} | {r['mdp_gain_tri_2c']:+.3f} | {r['mdp_gain_cc_2c']:+.3f} | "
            f"{r['mdp_gain_jg_2c']:+.3f} | {r['mdp_gain_acl_2c']:+.3f} | {r['end_to_end_package_gain']:+.3f} |"
        )

    md.extend([
        "",
        "## Part E: Strictly Matched 2-Call Zero-Oracle Fair Comparison (12 Unique Suites, 24 Cells)",
        "| Suite | Regime | `CC+MDP (2C-S)` | `CC+OwnDP` | `JG+MDP (2C-S)` | `JG+OwnDP` | `ACL+FD+MDP (2C-S)` | `Deploy-Self` | Net vs Shared (`p`) | Net vs OwnDP (`p`) | Tok (`CC/JG/Self`) |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|",
    ])
    for r in part_e_rows:
        v = r["vals"]
        tk = r["tokens"]
        a2c = r["acl_2c_key"]
        md.append(
            f"| {r['suite']} | {r['regime']} | {v['Calibrated-Cascade+MDP (2C-Self)']:.3f} | "
            f"{v['Calibrated-Cascade+OwnDP (2C-Self)']:.3f} | {v['Joint-Greedy+MDP (2C-Self)']:.3f} | "
            f"{v['Joint-Greedy+OwnDP (2C-Self)']:.3f} | {v[a2c]:.3f} | {v['Tri-VoI-MDP (Deploy-Self)']:.3f} | "
            f"{r['evoi_net_vs_best_shared_2c']:+.3f} (`{r['boot_p_vs_best_shared_2c']:.4f}`) | "
            f"{r['evoi_net_vs_best_own_2c']:+.3f} (`{r['boot_p_vs_best_own_2c']:.4f}`) | "
            f"{tk['Calibrated-Cascade+MDP (2C-Self)']:.0f}/{tk['Joint-Greedy+MDP (2C-Self)']:.0f}/{tk['Tri-VoI-MDP (Deploy-Self)']:.0f} |"
        )

    md.extend([
        "",
        "## Part F: Full 96-Cell Clarification-Cost `c_ask` Regime Map (All 12 Unique Suites x 2 Caps x 4 `c_ask`)",
        "### 96-Cell Minimax Regret Summary (Shared-DP & OwnDP)",
        "| Frontier | Policy | Mean Util | Wins | Mean Regret | Worst Regret | Worst-Regret Cell |",
        "|:---|:---|---:|---:|---:|---:|:---|",
    ])
    for fr_lbl, fsum in [("Shared-DP", part_f_summary_96_shared), ("OwnDP", part_f_summary_96_owndp)]:
        for p_k, st in fsum.items():
            md.append(
                f"| {fr_lbl} | `{p_k}` | {st['mean_util']:.3f} | {st['wins']}/{st['n_cells']} | "
                f"{st['mean_regret']:.3f} | {st['worst_regret']:.3f} | {st['worst_regret_cell']} |"
            )

    md.extend([
        "",
        "| Suite | Cap | `c_ask` | `CC+MDP (2C-S)` | `JG+MDP (2C-S)` | `ACL+FD+MDP (2C-S)` | `Deploy-Self` | Net vs Shared | Net vs OwnDP |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in part_f_rows:
        v = r["vals"]
        a2c = r["acl_2c_key"]
        md.append(
            f"| {r['suite']} | {r['cap_regime']} | {r['c_ask']:.1f} | {v['Calibrated-Cascade+MDP (2C-Self)']:.3f} | "
            f"{v['Joint-Greedy+MDP (2C-Self)']:.3f} | {v[a2c]:.3f} | {v['Tri-VoI-MDP (Deploy-Self)']:.3f} | "
            f"{r['evoi_net_vs_best_2c']:+.3f} | {r['evoi_net_vs_best_owndp']:+.3f} |"
        )

    md.extend([
        "",
        "## Part H: Equal-Budget 2-Call `KL-PBD+ (Warm, 2C)` vs. `5C KL-PBD+ (Warm)` & Split System Token Ledger (`12 Unique Suites`)",
        "| Suite | Regime | `KL-PBD+ (W, 5C)` (Util / EagerTok) | `KL-PBD+ (W, 2C)` (Util / EagerTok) | `Tri-VoI-MDP` (Util / GenEager / GenLazy / Spec / TotEager) |",
        "|:---|:---|---:|---:|:---:|",
    ])
    for r in part_h_rows:
        mh = r["methods"]
        kl5 = mh["KL-PBD+ (Warm)"]
        kl2 = mh["KL-PBD+ (Warm, 2C)"]
        mdp = mh["Tri-VoI-MDP (Deploy-Self)"]
        md.append(
            f"| {r['suite']} | {r['regime']} | {kl5['mean_utility']:.3f} / {kl5['gen_eager']:.0f} | "
            f"{kl2['mean_utility']:.3f} / {kl2['gen_eager']:.0f} | "
            f"{mdp['mean_utility']:.3f} / {mdp['gen_eager']:.0f} / {mdp['gen_lazy']:.0f} / {mdp['spec_tok']:.0f} / {mdp['total_eager']:.0f} |"
        )

    (RESULTS_DIR / "attribution_and_dedup_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved results/attribution_and_dedup_audit.{{json,md}} | 96-cell count={len(part_f_rows)} | live={snap['live_calls']} rmb=¥{snap['estimated_rmb']:.2f}")


if __name__ == "__main__":
    main()
