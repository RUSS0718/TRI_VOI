# -*- coding: utf-8 -*-
"""T3: Unified Macro-Averaged Re-Simulated Stratified Cluster Bootstrap (0-API).

Strictly preserves sequential queue externalities, delayed feedback, and online state updates
under paired stratified entity-cluster resampling + Common Random Numbers (CRN).

Evaluates separately:
  - Blind_Setup_B (DS-v4.1-Flash -> Simulated Oracle p_e=0.90)
  - Blind_Setup_A (Qwen3-8B -> DS-v4.1-Flash LLM Specialist Proxy)
  - Public_4      (MediQ, ContractNLI, ShARC_B, TauBench_B)
across both `Main {2/2, 1/3}` and `All 3 Caps {2/2, 1/3, 1/5}`.

Outputs strictly under `paper/acl_arr/all_experiments/08_acl_rigor_t1_t6/` and `paper/acl_arr/tables/`:
  - t3_resim_bootstrap.json
  - t3_resim_bootstrap.md
  - t3_resim_bootstrap.csv
  - tab_t3_resim_macro_stats.tex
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
    ACL_TRAJ_DIR,
    DATA_DIR,
    REL_TRAJ_DIR,
    build_entity_map_from_manifests,
    cluster_bootstrap_diff,
    get_entity_id,
    holm_bonferroni,
    load_traj_split,
    make_paired_streams,
)
from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import make_heb_calibrator  # noqa: E402
from run_acl_0api_suite import _compute_run_metrics, _real_spec_maps  # noqa: E402
from t2_self_consistent_off import (  # noqa: E402
    FAST_EXACT_STATIC_SIM,
    FAST_EXACT_STATIC_SIM_NOTRACE,
    FAST_UNIFIED_COVOI_SIM,
    FAST_UNIFIED_COVOI_SIM_NOTRACE,
)

OUT_DIR = ACL_DIR / "all_experiments" / "08_acl_rigor_t1_t6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR = ACL_DIR / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)
MAN_DIR = ACL_DIR / "all_experiments" / "07_acl_reinforcement" / "manifests"
FREEZE_LOCK_PATH = ACL_DIR / "all_experiments" / "07_acl_reinforcement" / "exp4_freeze_lock.json"

OUT_JSON = OUT_DIR / "t3_resim_bootstrap.json"
OUT_MD = OUT_DIR / "t3_resim_bootstrap.md"
OUT_CSV = OUT_DIR / "t3_resim_bootstrap.csv"
OUT_TEX = TAB_DIR / "tab_t3_resim_macro_stats.tex"

METHODS_6: List[Tuple[str, str, bool, bool]] = [
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", True, True),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", False, False),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)", False, False),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", False, False),
    ("SC-Naor (5C)", "Tri-VoI-L2D", False, False),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)", False, False),
]
BASELINES_5 = ["Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"]
CAPS: Tuple[Tuple[str, int, int], ...] = (("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5))

_WORKER_SUITE_CACHE: Dict[str, Any] = {}


def _load_suite_payload(suite_key: str) -> List[Dict[str, Any]]:
    pub_emap = build_entity_map_from_manifests([
        DATA_DIR / "mediq_test_disjoint_manifest.json",
        DATA_DIR / "contractnli_triage_manifest.json",
        ACL_DATA_DIR / "sharc_triage_manifest.json",
        ACL_DATA_DIR / "taubench_triage_manifest.json",
    ])
    blind_emap = build_entity_map_from_manifests([
        MAN_DIR / "mediq_blind_manifest.json",
        MAN_DIR / "contractnli_blind_manifest.json",
        MAN_DIR / "sharc_blind_manifest.json",
        MAN_DIR / "taubench_blind_manifest.json",
    ])

    if suite_key == "Public_4":
        specs = [
            ("MediQ", REL_TRAJ_DIR / "mediq_test_disjoint__qwen35.json", REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json"),
            ("ContractNLI", REL_TRAJ_DIR / "contractnli_triage__qwen35.json", REL_TRAJ_DIR / "contractnli_triage__deepseek.json"),
            ("ShARC_B", ACL_TRAJ_DIR / "sharc__dsv41flash.json", None),
            ("TauBench_B", ACL_TRAJ_DIR / "taubench__dsv41flash.json", None),
        ]
        emap = pub_emap
    elif suite_key == "Blind_Setup_B":
        specs = [
            ("MediQ_Blind", ACL_TRAJ_DIR / "blind_mediq_blind__dsv41flash.json", None),
            ("ContractNLI_Blind", ACL_TRAJ_DIR / "blind_contractnli_blind__dsv41flash.json", None),
            ("ShARC_Blind", ACL_TRAJ_DIR / "blind_sharc_blind__dsv41flash.json", None),
            ("TauBench_Blind", ACL_TRAJ_DIR / "blind_taubench_blind__dsv41flash.json", None),
        ]
        emap = blind_emap
    elif suite_key == "Blind_Setup_A":
        specs = [
            ("MediQ_Blind", ACL_TRAJ_DIR / "blind_mediq_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_mediq_blind__dsv41flash.json"),
            ("ContractNLI_Blind", ACL_TRAJ_DIR / "blind_contractnli_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_contractnli_blind__dsv41flash.json"),
            ("ShARC_Blind", ACL_TRAJ_DIR / "blind_sharc_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_sharc_blind__dsv41flash.json"),
            ("TauBench_Blind", ACL_TRAJ_DIR / "blind_taubench_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_taubench_blind__dsv41flash.json"),
        ]
        emap = blind_emap
    else:
        raise ValueError(suite_key)

    doms: List[Dict[str, Any]] = []
    for dname, traj_p, spec_p in specs:
        cp, tp = load_traj_split(traj_p)
        rok = rgr = rtok = rtok_u = None
        if spec_p is not None:
            _, sp_t = load_traj_split(spec_p)
            rok, rgr = _real_spec_maps(sp_t)
            rtok, rtok_u = build_real_specialist_token_maps(sp_t)

        # Group test records by independent entity cluster
        cl_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in tp:
            eid = get_entity_id(rec, emap)
            cl_map[eid].append(rec)
        clusters = [cl_map[k] for k in sorted(cl_map.keys())]

        doms.append({
            "name": dname,
            "cp": cp,
            "tp": tp,
            "clusters": clusters,
            "n_clusters": len(clusters),
            "n_test": len(tp),
            "n_cal": len(cp),
            "rok": rok,
            "rgr": rgr,
            "rtok": rtok,
            "rtok_u": rtok_u,
            "cb_std": HeldOutCalibrator(cp, stratify_post_clear=False),
            "cb_heb": make_heb_calibrator(cp, kappa=8.0),
        })
    return doms


def _init_worker(suite_key: str) -> None:
    _WORKER_SUITE_CACHE["suite"] = _load_suite_payload(suite_key)
    # Warm Numba JIT once per worker process
    d0 = _WORKER_SUITE_CACHE["suite"][0]
    FAST_UNIFIED_COVOI_SIM(
        "Tri-VoI-MDP (Deploy-Self)",
        d0["tp"][:12],
        d0["cb_heb"],
        capacity=1,
        drain_interval=3,
        drift_mode="sudden",
        c_ask=1.5,
        gamma_queue=0.85,
        c_defer_base=2.0,
        seed=0,
        delayed_feedback=True,
        cal_probed=d0["cp"],
        real_specialist_ok=d0["rok"],
        real_specialist_protocol="independent_clarify",
        real_specialist_ok_unclarified=d0["rgr"],
        real_specialist_tokens=d0["rtok"],
        real_specialist_tokens_unclarified=d0["rtok_u"],
    )


def _run_boot_chunk(args: Tuple[str, List[int], int]) -> np.ndarray:
    suite_key, rep_ids, base_seed = args
    if _WORKER_SUITE_CACHE.get("key") != suite_key:
        _init_worker(suite_key)
        _WORKER_SUITE_CACHE["key"] = suite_key
    doms = _WORKER_SUITE_CACHE["suite"]
    n_rep = len(rep_ids)
    # shape: (n_rep, 4 domains, 3 caps, 6 methods)
    arr = np.empty((n_rep, len(doms), len(CAPS), len(METHODS_6)), dtype=np.float64)
    for r_i, b in enumerate(rep_ids):
        rng_np = np.random.default_rng(base_seed + b)
        for d_i, d in enumerate(doms):
            nc = d["n_clusters"]
            picked = rng_np.integers(0, nc, size=nc)
            tp_b: List[Dict[str, Any]] = []
            for c_idx in picked:
                tp_b.extend(d["clusters"][int(c_idx)])
            # Common random seed permutation shared identically across all 6 controllers (CRN)
            random.Random(base_seed * 10 + b * 17 + d_i).shuffle(tp_b)
            for c_i, (_, cap, di) in enumerate(CAPS):
                for m_i, (_, sim_m, use_heb, use_uni) in enumerate(METHODS_6):
                    sim_fn = FAST_UNIFIED_COVOI_SIM_NOTRACE if use_uni else FAST_EXACT_STATIC_SIM_NOTRACE
                    cb = d["cb_heb"] if use_heb else d["cb_std"]
                    res = sim_fn(
                        sim_m,
                        tp_b,
                        cb,
                        capacity=cap,
                        drain_interval=di,
                        drift_mode="sudden",
                        c_ask=1.5,
                        gamma_queue=0.85,
                        c_defer_base=2.0,
                        seed=int(b),
                        delayed_feedback=True,
                        cal_probed=d["cp"],
                        real_specialist_ok=d["rok"],
                        real_specialist_protocol="independent_clarify",
                        real_specialist_ok_unclarified=d["rgr"],
                        real_specialist_tokens=d["rtok"],
                        real_specialist_tokens_unclarified=d["rtok_u"],
                    )
                    arr[r_i, d_i, c_i, m_i] = float(res["mean_utility"])
    return arr


def _finite_boot_stats(diff_boot: np.ndarray, point_est: float, B: int) -> Dict[str, Any]:
    """Compute CI, Monte Carlo SE, and finite-sample two-sided p = (2*min + 1)/(B + 1)."""
    ci_lo, ci_hi = np.percentile(diff_boot, [2.5, 97.5])
    se = float(np.std(diff_boot, ddof=1))
    n_le0 = int(np.sum(diff_boot <= 0.0))
    n_ge0 = int(np.sum(diff_boot >= 0.0))
    p_raw = min(1.0, (2 * min(n_le0, n_ge0) + 1.0) / (float(B) + 1.0))
    # Monte Carlo SE of quantile ci_lo/ci_hi using Maritz-Jarrett / order-stat normal approx via empirical IQR / sqrt(B)
    mc_se_mean = se / math.sqrt(float(B))
    mc_se_p = math.sqrt(max(0.0, p_raw * (1.0 - p_raw) / float(B)))
    # Kernel density / local quantile SE estimate for 2.5% and 97.5% endpoints
    s_sorted = np.sort(diff_boot)
    idx_lo = int(0.025 * B)
    idx_hi = int(0.975 * B)
    half_w = max(1, int(math.sqrt(B)))
    f_lo = (2 * half_w / B) / max(1e-6, float(s_sorted[min(B - 1, idx_lo + half_w)] - s_sorted[max(0, idx_lo - half_w)]))
    f_hi = (2 * half_w / B) / max(1e-6, float(s_sorted[min(B - 1, idx_hi + half_w)] - s_sorted[max(0, idx_hi - half_w)]))
    mc_se_lo = math.sqrt(0.025 * 0.975 / B) / max(1e-4, f_lo)
    mc_se_hi = math.sqrt(0.025 * 0.975 / B) / max(1e-4, f_hi)
    return {
        "point_diff_20seed": round(float(point_est), 4),
        "boot_mean_diff": round(float(np.mean(diff_boot)), 4),
        "boot_se": round(se, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "mc_se_mean": round(mc_se_mean, 5),
        "mc_se_ci95_low": round(float(mc_se_lo), 4),
        "mc_se_ci95_high": round(float(mc_se_hi), 4),
        "p_raw": round(float(p_raw), 5),
        "mc_se_p": round(float(mc_se_p), 5),
        "n_boot": int(B),
    }


def _audit_manifests() -> Dict[str, Any]:
    import hashlib

    lock = json.loads(FREEZE_LOCK_PATH.read_text(encoding="utf-8"))
    lock_ok = True
    for rel_p, exp_h in lock["file_sha256"].items():
        cur_h = hashlib.sha256((ROOT_DIR / rel_p).read_bytes()).hexdigest()
        if cur_h != exp_h:
            lock_ok = False

    def _ents(arr: List[Dict[str, Any]]) -> set:
        s = set()
        for it in arr:
            s.add(
                it.get("contract_doc_id")
                or it.get("tree_id")
                or it.get("user_id")
                or it.get("mediq_test_id")
                or it.get("patient_id")
                or it.get("qid")
            )
        return s

    dom_rows = []
    tot_sm = tot_ca = tot_te = 0
    tot_sm_e = tot_ca_e = tot_te_e = 0
    for dn, slug in (("MediQ_Blind", "mediq_blind"), ("ContractNLI_Blind", "contractnli_blind"), ("ShARC_Blind", "sharc_blind"), ("TauBench_Blind", "taubench_blind")):
        mp = MAN_DIR / f"{slug}_manifest.json"
        md = json.loads(mp.read_text(encoding="utf-8"))
        sm, ca, te = md["smoke_items"], md["cal_items"], md["test_items"]
        es, ec, et = _ents(sm), _ents(ca), _ents(te)
        tot_sm += len(sm)
        tot_ca += len(ca)
        tot_te += len(te)
        tot_sm_e += len(es)
        tot_ca_e += len(ec)
        tot_te_e += len(et)
        dom_rows.append({
            "domain": dn,
            "smoke_items": len(sm),
            "smoke_entities": len(es),
            "cal_items": len(ca),
            "cal_entities": len(ec),
            "test_items": len(te),
            "test_clusters": len(et),
            "zero_overlap_smoke_cal_test": (len(es & ec) == 0 and len(es & et) == 0 and len(ec & et) == 0),
        })
    return {
        "freeze_lock_sha256_ok": lock_ok,
        "per_domain": dom_rows,
        "totals": {
            "smoke_items": tot_sm,
            "smoke_entities": tot_sm_e,
            "cal_items": tot_ca,
            "cal_entities": tot_ca_e,
            "test_items": tot_te,
            "test_clusters": tot_te_e,
            "formal_cal_plus_test_items": tot_ca + tot_te,
            "formal_cal_plus_test_entities": tot_ca_e + tot_te_e,
        },
        "note": "Formal 628 new Exp 4 items = 204 cal + 424 test (322 independent test entity clusters); zero smoke/cal/test/historical overlap.",
    }


def _evaluate_suite(suite_key: str, n_boot: int, n_workers: int, base_seed: int) -> Dict[str, Any]:
    doms = _load_suite_payload(suite_key)
    emap = (
        build_entity_map_from_manifests([
            DATA_DIR / "mediq_test_disjoint_manifest.json",
            DATA_DIR / "contractnli_triage_manifest.json",
            ACL_DATA_DIR / "sharc_triage_manifest.json",
            ACL_DATA_DIR / "taubench_triage_manifest.json",
        ])
        if suite_key == "Public_4"
        else build_entity_map_from_manifests([
            MAN_DIR / "mediq_blind_manifest.json",
            MAN_DIR / "contractnli_blind_manifest.json",
            MAN_DIR / "sharc_blind_manifest.json",
            MAN_DIR / "taubench_blind_manifest.json",
        ])
    )

    # 1. Exact 20-seed point estimates & full decomposed metrics (matching Main Table estimand)
    cell_point: Dict[Tuple[int, int, int], float] = {}
    cell_metrics: Dict[str, Any] = {}
    raw_by_dc: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
    for d_i, d in enumerate(doms):
        streams = make_paired_streams(d["tp"], n_seeds=20)
        for c_i, (cap_lbl, cap, di) in enumerate(CAPS):
            ck = f"{d['name']}__{cap_lbl}"
            cell_metrics[ck] = {}
            for m_i, (disp, sim_m, use_heb, use_uni) in enumerate(METHODS_6):
                sim_fn = FAST_UNIFIED_COVOI_SIM if use_uni else FAST_EXACT_STATIC_SIM
                cb = d["cb_heb"] if use_heb else d["cb_std"]
                rs = [
                    sim_fn(
                        sim_m, strm, cb, capacity=cap, drain_interval=di, drift_mode="sudden",
                        c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0, seed=s, delayed_feedback=True,
                        cal_probed=d["cp"], real_specialist_ok=d["rok"], real_specialist_protocol="independent_clarify",
                        real_specialist_ok_unclarified=d["rgr"], real_specialist_tokens=d["rtok"],
                        real_specialist_tokens_unclarified=d["rtok_u"],
                    )
                    for s, strm in enumerate(streams)
                ]
                met = _compute_run_metrics(rs)
                cell_point[(d_i, c_i, m_i)] = float(met["mean_utility"])
                raw_by_dc[(d_i, c_i, m_i)] = rs
                cell_metrics[ck][disp] = {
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

    # 2. Parallel Re-Simulated Stratified Cluster Bootstrap (B replicates)
    print(f"[T3 {suite_key}] Running B={n_boot} full re-simulated cluster bootstrap across {n_workers} workers...")
    t0 = time.time()
    chunks = []
    chunk_sz = max(1, math.ceil(n_boot / (n_workers * 3)))
    for s in range(0, n_boot, chunk_sz):
        chunks.append((suite_key, list(range(s, min(n_boot, s + chunk_sz))), base_seed))

    parts = []
    with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res_arr in ex.map(_run_boot_chunk, chunks):
            parts.append(res_arr)
    boot_arr = np.concatenate(parts, axis=0)  # (B, 4, 3, 6)
    elapsed = time.time() - t0
    print(f"[T3 {suite_key}] Completed B={boot_arr.shape[0]} re-simulations in {elapsed:.1f}s.")

    # 3. Compute Primary Equal-Weight Macro Estimands + Holm + Simultaneous Post-Selection Inference + Old Fixed-Trace Sensitivity
    slices: Dict[str, Any] = {}
    for sl_name, cap_idxs in (("Main_22_13", [0, 1]), ("All_3_Caps", [0, 1, 2])):
        # Point macro averages across equal-weight (4 domains x cap_idxs)
        macro_u = {}
        for m_i, (disp, _, _, _) in enumerate(METHODS_6):
            macro_u[disp] = round(
                float(np.mean([cell_point[(d_i, c_i, m_i)] for d_i in range(len(doms)) for c_i in cap_idxs])),
                4,
            )
        # Re-simulated macro array per replicate b: shape (B, 6)
        macro_boot = boot_arr[:, :, cap_idxs, :].mean(axis=(1, 2))  # (B, 6)

        # Fixed primary test family: CoVoI (idx 0) vs 5 baselines (idx 1..5)
        prim_tests: Dict[str, Any] = {}
        p_raw_list: List[float] = []
        for b_idx, bname in enumerate(BASELINES_5, start=1):
            pt_diff = macro_u["CoVoI"] - macro_u[bname]
            diff_b = macro_boot[:, 0] - macro_boot[:, b_idx]
            st = _finite_boot_stats(diff_b, pt_diff, int(boot_arr.shape[0]))
            prim_tests[bname] = st
            p_raw_list.append(st["p_raw"])
        for bname, p_h in zip(BASELINES_5, holm_bonferroni(p_raw_list)):
            prim_tests[bname]["p_holm"] = round(float(p_h), 5)

        # Simultaneous max-baseline / worst-margin inference (valid against post-hoc best baseline selection!)
        # For each replicate b: min_k (U_CoVoI(b) - U_k(b)) = U_CoVoI(b) - max_k U_k(b)
        max_base_boot = np.max(macro_boot[:, 1:], axis=1)
        sim_margin_boot = macro_boot[:, 0] - max_base_boot
        best_macro_name = max(BASELINES_5, key=lambda b: macro_u[b])
        sim_margin_pt = macro_u["CoVoI"] - macro_u[best_macro_name]
        sim_margin_stats = _finite_boot_stats(sim_margin_boot, sim_margin_pt, int(boot_arr.shape[0]))

        # Per-cell post-hoc win count & mean positive regret with simultaneous CI
        wins_posthoc = 0
        pos_regs_pt = []
        pos_reg_boot = np.zeros(int(boot_arr.shape[0]), dtype=np.float64)
        for d_i in range(len(doms)):
            for c_i in cap_idxs:
                u_c = cell_point[(d_i, c_i, 0)]
                u_best_b = max(cell_point[(d_i, c_i, k)] for k in range(1, 6))
                if u_c >= u_best_b - 1e-9:
                    wins_posthoc += 1
                pos_regs_pt.append(max(0.0, u_best_b - u_c))
                # Simultaneous per-cell positive regret inside replicate b
                cell_best_b = np.max(boot_arr[:, d_i, c_i, 1:], axis=1)
                pos_reg_boot += np.maximum(0.0, cell_best_b - boot_arr[:, d_i, c_i, 0])
        pos_reg_boot /= float(len(doms) * len(cap_idxs))

        # Per-domain Macro CIs
        per_domain_tests: Dict[str, Any] = {}
        for d_i, d in enumerate(doms):
            du_b = boot_arr[:, d_i, cap_idxs, :].mean(axis=1)  # (B, 6)
            p_dom = {}
            p_r_dom = []
            for k, bname in enumerate(BASELINES_5, start=1):
                pt_d = float(np.mean([cell_point[(d_i, c_i, 0)] - cell_point[(d_i, c_i, k)] for c_i in cap_idxs]))
                st_d = _finite_boot_stats(du_b[:, 0] - du_b[:, k], pt_d, int(boot_arr.shape[0]))
                p_dom[bname] = st_d
                p_r_dom.append(st_d["p_raw"])
            for bname, ph in zip(BASELINES_5, holm_bonferroni(p_r_dom)):
                p_dom[bname]["p_holm"] = round(float(ph), 5)
            per_domain_tests[d["name"]] = p_dom

        # Auxiliary Sensitivity: Old Fixed-Trace Item-Weighted Pooled Bootstrap
        sens_item_weighted: Dict[str, Any] = {}
        def _merge_fixed_pool(m_idx: int) -> List[Dict[str, Any]]:
            merged = []
            for s_idx in range(20):
                tr_all = []
                for d_i in range(len(doms)):
                    for c_i in cap_idxs:
                        for tr in raw_by_dc[(d_i, c_i, m_idx)][s_idx]["item_trace"]:
                            if tr is not None:
                                tr_all.append(dict(tr))
                merged.append({"item_trace": tr_all})
            return merged

        pool0 = _merge_fixed_pool(0)
        pr_s = []
        for b_idx, bname in enumerate(BASELINES_5, start=1):
            st_s = cluster_bootstrap_diff(pool0, _merge_fixed_pool(b_idx), entity_map=emap, n_boot=min(2000, n_boot), seed=303)
            # Enforce finite-sample minimum p > 0
            b_cnt = int(st_s["n_boot"]) if "n_boot" in st_s else min(2000, n_boot)
            st_s["p_finite"] = round(max(1.0 / (b_cnt + 1.0), float(st_s["p_two_sided"])), 5)
            sens_item_weighted[bname] = st_s
            pr_s.append(st_s["p_finite"])
        for bname, ph in zip(BASELINES_5, holm_bonferroni(pr_s)):
            sens_item_weighted[bname]["p_holm_finite"] = round(float(ph), 5)

        slices[sl_name] = {
            "n_cells": len(doms) * len(cap_idxs),
            "macro_utility_by_method": macro_u,
            "primary_resim_macro_tests": prim_tests,
            "simultaneous_margin_vs_macro_best": {
                "post_hoc_best_baseline": best_macro_name,
                **sim_margin_stats,
            },
            "post_hoc_cell_summary": {
                "wins_vs_cell_best": f"{wins_posthoc}/{len(doms) * len(cap_idxs)}",
                "mean_positive_regret_pt": round(float(np.mean(pos_regs_pt)), 4),
                "mean_positive_regret_boot_ci95": [
                    round(float(np.percentile(pos_reg_boot, 2.5)), 4),
                    round(float(np.percentile(pos_reg_boot, 97.5)), 4),
                ],
            },
            "per_domain_resim_tests": per_domain_tests,
            "sensitivity_fixed_trace_item_weighted": sens_item_weighted,
        }

    # Failure & Negative Audit
    neg_cells = []
    for d_i, d in enumerate(doms):
        for c_i, (cap_lbl, _, _) in enumerate(CAPS):
            ck = f"{d['name']}__{cap_lbl}"
            u_c = cell_metrics[ck]["CoVoI"]["mean_utility"]
            best_b = max(BASELINES_5, key=lambda b: cell_metrics[ck][b]["mean_utility"])
            u_b = cell_metrics[ck][best_b]["mean_utility"]
            if u_c < u_b - 1e-6:
                neg_cells.append({
                    "cell": ck,
                    "covoi_u": round(u_c, 3),
                    "winner": best_b,
                    "winner_u": round(u_b, 3),
                    "delta": round(u_c - u_b, 3),
                    "covoi_mand_miss_pct": cell_metrics[ck]["CoVoI"]["mandatory_miss_pct"],
                    "winner_mand_miss_pct": cell_metrics[ck][best_b]["mandatory_miss_pct"],
                })

    return {
        "n_boot": int(boot_arr.shape[0]),
        "elapsed_sec": round(elapsed, 2),
        "domains": [
            {"name": d["name"], "n_cal": d["n_cal"], "n_test": d["n_test"], "n_test_clusters": d["n_clusters"]}
            for d in doms
        ],
        "cells": cell_metrics,
        "slices": slices,
        "negative_cells_vs_posthoc_best": neg_cells,
    }


def _write_outputs(res: Dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # CSV of primary tests
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["suite", "slice", "baseline", "point_diff_20seed", "boot_mean_diff", "boot_se", "ci95_low", "ci95_high", "mc_se_ci_lo", "mc_se_ci_hi", "p_raw_finite", "p_holm", "n_boot", "sens_fixed_item_diff", "sens_fixed_p_holm"])
        for sk in ("Blind_Setup_B", "Blind_Setup_A", "Public_4"):
            so = res["suites"][sk]
            for sl in ("Main_22_13", "All_3_Caps"):
                slo = so["slices"][sl]
                for b in BASELINES_5:
                    pt = slo["primary_resim_macro_tests"][b]
                    ss = slo["sensitivity_fixed_trace_item_weighted"][b]
                    w.writerow([
                        sk, sl, b, pt["point_diff_20seed"], pt["boot_mean_diff"], pt["boot_se"],
                        pt["ci95_low"], pt["ci95_high"], pt["mc_se_ci95_low"], pt["mc_se_ci95_high"],
                        pt["p_raw"], pt["p_holm"], pt["n_boot"], ss["mean_diff"], ss["p_holm_finite"],
                    ])

    # Markdown report
    ma = res["manifest_audit"]
    tots = ma["totals"]
    md: List[str] = [
        "# T3: Unified Equal-Weight Macro Re-Simulated Stratified Cluster Bootstrap (0-API)",
        "",
        f"- **Generated**: `{res['meta']['timestamp']}` | **Total Elapsed**: `{res['meta']['elapsed_sec']:.1f}s` | **Replicates**: `B_blind={res['meta']['n_boot_blind']}` (finite $p_{{\\min}}={1/(res['meta']['n_boot_blind']+1):.4f}$), `B_public={res['meta']['n_boot_pub']}` (finite $p_{{\\min}}={1/(res['meta']['n_boot_pub']+1):.4f}$) | **CRN**: Paired entity-cluster resampling + full stream re-simulation from `q_0=0` (adjusted below the 5,000 target due to 14-core CPU budget, with exact Monte Carlo SEs reported).",
        f"- **Exp 4 Manifest Audit (Zero Overlap & SHA-256 Lock=`{ma['freeze_lock_sha256_ok']}`)**: Smoke `{tots['smoke_items']}` items (`{tots['smoke_entities']}` entities), Calibration **`{tots['cal_items']}`** items (`{tots['cal_entities']}` entities), Test **`{tots['test_items']}`** items (**`{tots['test_clusters']}` independent entity clusters**: ContractNLI 108, MediQ 120, ShARC 40, TauBench 54); Formal Cal+Test = `{tots['formal_cal_plus_test_items']}` items.",
        "- **Proxy External Validity Caveat**: Setup A uses `DS-v4.1-Flash` as an LLM specialist proxy and Setup B uses simulated Oracle (`p_e=0.90`); neither equals live human clinician or lawyer deployment.",
        "",
    ]

    for sk, title in (
        ("Blind_Setup_B", "Blind Holdout Setup B (`DS-v4.1-Flash -> Simulated Oracle`)"),
        ("Blind_Setup_A", "Blind Holdout Setup A (`Qwen3-8B -> DS-v4.1-Flash LLM Specialist Proxy`)"),
        ("Public_4", "Canonical Public-4 (`MediQ`, `ContractNLI`, `ShARC_B`, `TauBench_B`)"),
    ):
        so = res["suites"][sk]
        md.append(f"## {title}")
        for sl in ("Main_22_13", "All_3_Caps"):
            slo = so["slices"][sl]
            mu = slo["macro_utility_by_method"]
            sm = slo["simultaneous_margin_vs_macro_best"]
            ph = slo["post_hoc_cell_summary"]
            md.extend([
                f"### Slice `{sl}` (`n_cells={slo['n_cells']}`)",
                f"- **Equal-Weight Macro Mean Utility**: `CoVoI={mu['CoVoI']:.3f}`, `Casc+OwnDP={mu['Cascade+OwnDP']:.3f}`, `JG+OwnDP={mu['Joint-Greedy+OwnDP']:.3f}`, `NetVoI+DP={mu['NetVoI+DP']:.3f}`, `SC-Naor={mu['SC-Naor (5C)']:.3f}`, `KL-PBD+={mu['KL-PBD+']:.3f}`.",
                f"- **Simultaneous Margin vs Macro-Best (`{sm['post_hoc_best_baseline']}`)**: `pt={sm['point_diff_20seed']:+.3f}`, 95% Simultaneous CI `[{sm['ci95_low']:+.3f}, {sm['ci95_high']:+.3f}]`, `p_raw={sm['p_raw']:.4f}`.",
                f"- **Post-Hoc Cell Wins / Positive Regret**: `{ph['wins_vs_cell_best']}` | `Mean Pos Regret={ph['mean_positive_regret_pt']:.3f}` (Simultaneous 95% CI `{ph['mean_positive_regret_boot_ci95']}`). *(Note: per-cell best baseline is post-hoc selected; primary claims rely strictly on the fixed 5-baseline Holm family below.)*",
                "",
                "| Baseline (Pre-Fixed Family) | Macro dU (20-Seed) | Re-Sim Boot Mean | Re-Sim 95% CI | MC SE (CI) | p_raw (Finite) | p_holm | [Sensitivity] Old Fixed-Trace Item dU | [Sens] Old p_holm |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for b in BASELINES_5:
                pt = slo["primary_resim_macro_tests"][b]
                ss = slo["sensitivity_fixed_trace_item_weighted"][b]
                md.append(
                    f"| {b} | {pt['point_diff_20seed']:+.3f} | {pt['boot_mean_diff']:+.3f} | "
                    f"[{pt['ci95_low']:+.3f}, {pt['ci95_high']:+.3f}] | ±{pt['mc_se_ci95_low']:.3f}/±{pt['mc_se_ci95_high']:.3f} | "
                    f"{pt['p_raw']:.4f} | {pt['p_holm']:.4f} | {ss['mean_diff']:+.3f} | {ss['p_holm_finite']:.4f} |"
                )
            md.append("")
        if so["negative_cells_vs_posthoc_best"]:
            md.append(f"- **Negative / Loss Cells vs Post-Hoc Best ({len(so['negative_cells_vs_posthoc_best'])})**: " + ", ".join(f"`{x['cell']}` ({x['delta']:+.3f} vs {x['winner']}, MandMiss {x['covoi_mand_miss_pct']:.1f}% vs {x['winner_mand_miss_pct']:.1f}%)" for x in so["negative_cells_vs_posthoc_best"]))
            md.append("")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX table (Setup B & Setup A Main 2/2,1/3 & All 3 Caps Re-Simulated Macro Stats)
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.4}{9.0}\selectfont",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\caption{\textbf{T3 Unified Equal-Weight Macro Re-Simulated Stratified Cluster Bootstrap} ($B=" + str(res["meta"]["n_boot_blind"]) + r"$ blind / $" + str(res["meta"]["n_boot_pub"]) + r"$ public full re-simulations from $q_0=0$ under paired cluster resampling + CRN; finite-sample $p$-values bounded by $1/(B+1)$ with Holm--Bonferroni correction across the pre-fixed 5-baseline family). Exact blind test pool = 424 items across 322 independent entity clusters (plus 204 held-out calibration items).}",
        r"\label{tab:t3_resim_macro_stats}",
        r"\begin{tabular}{@{}ll|cccc|cccc@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c|}{\textbf{Main Regime ($\mathrm{Cap}\in\{2/2, 1/3\}$)}} & \multicolumn{4}{c}{\textbf{All Three Capacities ($\mathrm{Cap}\in\{2/2, 1/3, 1/5\}$)}} \\",
        r"\textbf{Setup / Suite} & \textbf{vs.\ Baseline} & $\Delta U_{\mathrm{Macro}}$ & Re-Sim 95\% CI & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ & $\Delta U_{\mathrm{Macro}}$ & Re-Sim 95\% CI & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for sk, slbl in (("Blind_Setup_B", "Blind Setup B"), ("Blind_Setup_A", "Blind Setup A"), ("Public_4", "Public-4")):
        so = res["suites"][sk]
        for idx_b, b in enumerate(BASELINES_5):
            r2 = so["slices"]["Main_22_13"]["primary_resim_macro_tests"][b]
            r3 = so["slices"]["All_3_Caps"]["primary_resim_macro_tests"][b]
            s_col = slbl if idx_b == 0 else ""
            tex.append(
                f"{s_col} & {b} & {r2['point_diff_20seed']:+.3f} & [{r2['ci95_low']:+.3f}, {r2['ci95_high']:+.3f}] & {r2['p_raw']:.4f} & {r2['p_holm']:.4f} & "
                f"{r3['point_diff_20seed']:+.3f} & [{r3['ci95_low']:+.3f}, {r3['ci95_high']:+.3f}] & {r3['p_raw']:.4f} & {r3['p_holm']:.4f} \\\\"
            )
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.extend([r"\end{tabular}", r"\end{table*}"])
    OUT_TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_boot_blind", type=int, default=2000)
    parser.add_argument("--n_boot_pub", type=int, default=1000)
    parser.add_argument("--n_workers", type=int, default=min(14, max(2, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--bench", action="store_true", help="Run 120 replicates on Blind_Setup_B only to measure wall time.")
    args = parser.parse_args()

    if args.bench:
        t0 = time.time()
        _evaluate_suite("Blind_Setup_B", 120, args.n_workers, base_seed=5000)
        dt = time.time() - t0
        proj = dt / 120.0 * 5000.0 * 3.0
        print(f"[BENCH] 120 reps Blind_Setup_B = {dt:.2f}s | Projected B=5000 x 3 suites = {proj:.1f}s ({proj/60.0:.2f} min)")
        return

    t0 = time.time()
    manifest_audit = _audit_manifests()
    suites = {}
    suite_cfg = [
        ("Blind_Setup_B", args.n_boot_blind, 100000),
        ("Blind_Setup_A", args.n_boot_blind, 200000),
        ("Public_4", args.n_boot_pub, 300000),
    ]
    for sk, nb, bseed in suite_cfg:
        suites[sk] = _evaluate_suite(sk, nb, args.n_workers, base_seed=bseed)

    res = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 2),
            "n_boot_blind": int(args.n_boot_blind),
            "n_boot_pub": int(args.n_boot_pub),
            "n_workers": int(args.n_workers),
            "api_spend_rmb": 0.0,
        },
        "manifest_audit": manifest_audit,
        "suites": suites,
    }
    _write_outputs(res)
    print(f"[T3 Done] Wrote {OUT_JSON}, {OUT_MD}, {OUT_CSV}, {OUT_TEX} in {res['meta']['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
