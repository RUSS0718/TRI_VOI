# -*- coding: utf-8 -*-
"""Shared evaluators, entity cluster extractors, and statistical inference utilities
for ACL ARR reinforcement experiments (Exp 1-4).

Zero edits to frozen core files; strictly imports read-only helpers from root & ACL dir.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import (  # noqa: E402
    ABL_NO_GUARD_SIM,
    ABL_NO_PI_SIM,
    CONTROLLED_FULL_SIM,
    EXACT_S2OFF_SIM,
    EXACT_STATIC_SIM,
    UNIFIED_COVOI_SIM,
    make_heb_calibrator,
)
from run_acl_0api_suite import _compute_run_metrics, _real_spec_maps  # noqa: E402

REL_TRAJ_DIR = ROOT_DIR / "anonymized_release" / "trajectories"
ACL_TRAJ_DIR = ACL_DIR / "results" / "trajectories"
DATA_DIR = ROOT_DIR / "data"
ACL_DATA_DIR = ACL_DIR / "data"
REINF_OUT_DIR = ACL_DIR / "all_experiments" / "07_acl_reinforcement"
REINF_OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_traj_split(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cp = data.get("cal_probed") or data["cal"]
    tp = data.get("test_probed") or data["test"]
    return cp, tp


def build_entity_map_from_manifests(manifest_paths: Sequence[Path]) -> Dict[str, str]:
    """Map `qid` -> independent cluster entity ID (`mediq_test_id`, `contract_doc_id`, `tree_id`, `user_id`)."""
    q2e: Dict[str, str] = {}
    for mp in manifest_paths:
        if not mp.exists():
            continue
        d = json.loads(mp.read_text(encoding="utf-8"))
        for bucket in ("smoke_items", "cal_items", "test_items", "cal", "test", "items"):
            for it in d.get(bucket) or []:
                qid = str(it.get("qid", ""))
                if not qid:
                    continue
                ent = (
                    it.get("contract_doc_id")
                    or it.get("tree_id")
                    or it.get("user_id")
                    or it.get("mediq_test_id")
                    or it.get("patient_id")
                    or it.get("clinical_group")
                    or qid
                )
                q2e[qid] = f"{it.get('domain', 'dom')}::{ent}"
    return q2e


DEFAULT_ENTITY_MAP: Optional[Dict[str, str]] = None


def get_entity_id(rec_or_item: Dict[str, Any], entity_map: Optional[Dict[str, str]] = None) -> str:
    global DEFAULT_ENTITY_MAP
    if entity_map is None:
        if DEFAULT_ENTITY_MAP is None:
            DEFAULT_ENTITY_MAP = build_entity_map_from_manifests([
                DATA_DIR / "mediq_test_disjoint_manifest.json",
                DATA_DIR / "contractnli_triage_manifest.json",
                ACL_DATA_DIR / "sharc_triage_manifest.json",
                ACL_DATA_DIR / "taubench_triage_manifest.json",
            ])
        entity_map = DEFAULT_ENTITY_MAP
    it = rec_or_item.get("item", rec_or_item)
    qid = str(it.get("qid", ""))
    if qid in entity_map:
        return entity_map[qid]
    for key in ("contract_doc_id", "tree_id", "user_id", "mediq_test_id", "patient_id"):
        if it.get(key):
            return f"{it.get('domain', 'dom')}::{it[key]}"
    return f"{it.get('domain', 'dom')}::{qid}"


def get_primary_public_domains() -> List[Dict[str, Any]]:
    """Return the 4 core public evaluation domains (+ TauBench Setup A appendix) in canonical order."""
    specs = [
        ("MediQ", "Setup A (Qwen3.5-35B -> DS-V3.2)", REL_TRAJ_DIR / "mediq_test_disjoint__qwen35.json", REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json", True),
        ("ContractNLI", "Setup A (Qwen3.5-35B -> DS-V3.2)", REL_TRAJ_DIR / "contractnli_triage__qwen35.json", REL_TRAJ_DIR / "contractnli_triage__deepseek.json", True),
        ("ShARC_B", "Setup B (DS-V4.1-Flash -> Oracle)", ACL_TRAJ_DIR / "sharc__dsv41flash.json", None, True),
        ("TauBench_B", "Setup B (DS-V4.1-Flash -> Oracle)", ACL_TRAJ_DIR / "taubench__dsv41flash.json", None, True),
        ("TauBench_A", "Setup A (Qwen3-8B -> DS-V4.1-Flash)", ACL_TRAJ_DIR / "taubench__qwen8b.json", ACL_TRAJ_DIR / "taubench__dsv41flash.json", False),
    ]
    out: List[Dict[str, Any]] = []
    for name, setup_lbl, traj_p, spec_p, is_primary in specs:
        cp, tp = load_traj_split(traj_p)
        rok = rgr = rtok = rtok_u = None
        if spec_p is not None:
            _, sp_t = load_traj_split(spec_p)
            rok, rgr = _real_spec_maps(sp_t)
            rtok, rtok_u = build_real_specialist_token_maps(sp_t)
        out.append({
            "name": name,
            "setup_label": setup_lbl,
            "is_primary4": is_primary,
            "cp": cp,
            "tp": tp,
            "rok": rok,
            "rgr": rgr,
            "rtok": rtok,
            "rtok_u": rtok_u,
            "cb_std": HeldOutCalibrator(cp, stratify_post_clear=False),
            "cb_heb": make_heb_calibrator(cp, kappa=8.0),
        })
    return out


def make_paired_streams(tp: List[Dict[str, Any]], n_seeds: int = 20) -> List[List[Dict[str, Any]]]:
    """Seed 0 keeps canonical stream order (parity with published single-order results);
    seeds 1..n_seeds-1 apply deterministic paired task-order permutations."""
    streams: List[List[Dict[str, Any]]] = []
    for s in range(n_seeds):
        if s == 0:
            streams.append(tp)
        else:
            arr = list(tp)
            random.Random(10000 + s).shuffle(arr)
            streams.append(arr)
    return streams


def run_paired_seeds(
    method: str,
    tp_streams: List[List[Dict[str, Any]]],
    cb: Optional[HeldOutCalibrator],
    cp: List[Dict[str, Any]],
    *,
    cap: int,
    di: int,
    c_ask: float = 1.5,
    gamma_queue: float = 0.85,
    c_defer_base: float = 2.0,
    delayed_feedback: bool = True,
    real_ok: Optional[Dict[str, bool]] = None,
    protocol: str = "independent_clarify",
    real_ok_uncl: Optional[Dict[str, bool]] = None,
    real_tok: Optional[Dict[str, int]] = None,
    real_tok_uncl: Optional[Dict[str, int]] = None,
    sim_fn: Any = EXACT_STATIC_SIM,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run paired task streams `0..len(tp_streams)-1` on `sim_fn` and aggregate decomposed metrics."""
    rs = [
        sim_fn(
            method,
            tp_s,
            cb,
            capacity=cap,
            drain_interval=di,
            drift_mode="sudden",
            c_ask=c_ask,
            gamma_queue=gamma_queue,
            c_defer_base=c_defer_base,
            seed=s,
            delayed_feedback=delayed_feedback,
            cal_probed=cp,
            real_specialist_ok=real_ok,
            real_specialist_protocol=protocol,
            real_specialist_ok_unclarified=real_ok_uncl,
            real_specialist_tokens=real_tok,
            real_specialist_tokens_unclarified=real_tok_uncl,
        )
        for s, tp_s in enumerate(tp_streams)
    ]
    return _compute_run_metrics(rs), rs


def extract_cluster_item_scores(
    rs: List[Dict[str, Any]],
    entity_map: Optional[Dict[str, str]] = None,
    domain_prefix: str = "",
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Aggregate per-cluster paired seed utility sum & count arrays:
    returns (cluster -> sum_across_items_per_seed[n_seeds], cluster -> item_count_per_seed)."""
    n_seeds = len(rs)
    cl_sums: Dict[str, np.ndarray] = {}
    cl_cnts: Dict[str, int] = {}
    for s_idx, r in enumerate(rs):
        per_cl_sum: Dict[str, float] = defaultdict(float)
        per_cl_n: Dict[str, int] = defaultdict(int)
        for tr in r["item_trace"]:
            if tr is None:
                continue
            eid = get_entity_id(tr, entity_map)
            if domain_prefix:
                eid = f"{domain_prefix}::{eid}"
            per_cl_sum[eid] += float(tr["util"])
            per_cl_n[eid] += 1
        for eid, val in per_cl_sum.items():
            if eid not in cl_sums:
                cl_sums[eid] = np.zeros(n_seeds, dtype=float)
            cl_sums[eid][s_idx] = val
            if s_idx == 0:
                cl_cnts[eid] = per_cl_n[eid]
    return cl_sums, cl_cnts


def cluster_bootstrap_diff(
    rs_a: List[Dict[str, Any]],
    rs_b: List[Dict[str, Any]],
    *,
    entity_map: Optional[Dict[str, str]] = None,
    domain_prefix: str = "",
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified-seed paired Cluster Bootstrap for mean per-item utility difference (A - B)."""
    sums_a, cnts_a = extract_cluster_item_scores(rs_a, entity_map, domain_prefix)
    sums_b, _ = extract_cluster_item_scores(rs_b, entity_map, domain_prefix)
    clusters = sorted(sums_a.keys())
    if not clusters:
        return {"mean_diff": 0.0, "se": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_two_sided": 1.0, "n_clusters": 0}
    diff_per_seed = np.stack([sums_a[c] - sums_b[c] for c in clusters], axis=0)  # (C, S)
    cnt_vec = np.array([cnts_a[c] for c in clusters], dtype=float)  # (C,)
    # Average diff across paired seeds per cluster first -> linear in item weights
    mean_diff_cl = diff_per_seed.mean(axis=1)  # (C,)
    obs = float(mean_diff_cl.sum() / cnt_vec.sum())
    # Also incorporate seed-order variance via two-stage cluster + seed resampling
    n_cl, n_sd = diff_per_seed.shape
    rng = np.random.default_rng(seed)
    idx_cl = rng.integers(0, n_cl, size=(n_boot, n_cl))
    if n_sd > 1:
        idx_sd = rng.integers(0, n_sd, size=(n_boot, n_sd))
        # Vectorized mean over resampled seeds: compute (n_cl, n_boot) or loop over batches
        boot_vals = np.empty(n_boot, dtype=float)
        batch = 500
        for start in range(0, n_boot, batch):
            end = min(n_boot, start + batch)
            ic = idx_cl[start:end]          # (B, C)
            isd = idx_sd[start:end]         # (B, S)
            # Gather cluster x all-seed then index seeds
            sub_cl = diff_per_seed[ic]      # (B, C, S_orig)
            sub = np.take_along_axis(sub_cl, isd[:, None, :], axis=2).mean(axis=2)  # (B, C)
            w = cnt_vec[ic]                 # (B, C)
            boot_vals[start:end] = sub.sum(axis=1) / w.sum(axis=1)
    else:
        w = cnt_vec[idx_cl]
        sub = diff_per_seed[idx_cl, 0]
        boot_vals = sub.sum(axis=1) / w.sum(axis=1)

    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
    # Centered percentile / sign p-value
    p_pos = float(np.mean(boot_vals <= 0.0))
    p_neg = float(np.mean(boot_vals >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean_diff": round(obs, 4),
        "se": round(float(np.std(boot_vals, ddof=1)), 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "p_two_sided": round(p_two, 5),
        "n_clusters": int(n_cl),
        "n_items": int(cnt_vec.sum()),
        "n_seeds": int(n_sd),
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Standard Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = (m - rank) * float(pvals[orig_idx])
        val = min(1.0, max(prev_max, val))
        prev_max = val
        adj[orig_idx] = round(val, 5)
    return adj
