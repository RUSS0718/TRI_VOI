# -*- coding: utf-8 -*-
"""Exp 4 Tier-1 (Smoke-Gated Frozen Blind Holdout, Setup A + Setup B).

Phases:
  - `--phase smoke`: probes strictly isolated `smoke_items` (72 items x 2 approved models),
      budget cap RMB 1.50. Gates ONLY on engineering quality (`parse_ok >= 97%`, `451 < 3%`),
      data integrity (`overlap=0`, `Q4_leak=0`), and projected budget fit (`<= RMB 9.50` total);
      ASK lift is logged descriptively without gating.
  - `--phase full`: probes `cal_items` + `test_items` (628 items x 2 approved models),
      verifies SHA-256 freeze lock, caches trajectories to `paper/acl_arr/results/trajectories/`,
      evaluates BOTH Setup A (`Qwen/Qwen3-8B -> DS-v4.1-Flash`) and Setup B (`DS-v4.1-Flash -> Oracle`)
      at Cap={2/2, 1/3, 1/5} across 20 paired seeds, Cluster Bootstrap (B=5,000),
      Holm-Bonferroni correction, Mean/Worst Regret, and negative/failure-case audit.

Outputs strictly to `paper/acl_arr/all_experiments/07_acl_reinforcement/exp4_{smoke_report,blind_holdout}.{json,md}`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import sys
import time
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

from acl_llm_client import ACLBudgetTracker, MODEL_PRICING_RMB, call_acl_llm  # noqa: E402
from acl_reinforce_common import (  # noqa: E402
    ACL_TRAJ_DIR,
    REINF_OUT_DIR,
    build_entity_map_from_manifests,
    cluster_bootstrap_diff,
    holm_bonferroni,
    make_paired_streams,
    run_paired_seeds,
)
from controller import HeldOutCalibrator, build_real_specialist_token_maps, extract_answer_with_status, parse_json_obj_with_status  # noqa: E402
from covoi_unified import EXACT_STATIC_SIM, UNIFIED_COVOI_SIM, make_heb_calibrator  # noqa: E402
from probe_profiles import assemble_probed_record, build_wave_a_specs, build_wave_b_specs  # noqa: E402
from run_acl_0api_suite import _real_spec_maps  # noqa: E402
from run_e1_2_sharc import _build_sharc_wave_a_specs, _build_sharc_wave_b_specs  # noqa: E402
from run_e1_5_taubench import _build_tau_wave_a_specs, _build_tau_wave_b_specs  # noqa: E402
from sharc_triage import SHARC_TRIAGE_RUBRIC  # noqa: E402
from taubench_triage import TAUBENCH_TRIAGE_RUBRIC  # noqa: E402
from external_baselines import build_acl_voi_belief_prompt  # noqa: E402
from controller import shannon_entropy  # noqa: E402

MAN_DIR = REINF_OUT_DIR / "manifests"
FREEZE_LOCK_PATH = REINF_OUT_DIR / "exp4_freeze_lock.json"
SMOKE_JSON = REINF_OUT_DIR / "exp4_smoke_report.json"
SMOKE_MD = REINF_OUT_DIR / "exp4_smoke_report.md"
FULL_JSON = REINF_OUT_DIR / "exp4_blind_holdout.json"
FULL_MD = REINF_OUT_DIR / "exp4_blind_holdout.md"

APPROVED_MODELS = [
    ("deepseek-v4.1-flash-1017", "dsv41flash"),
    ("Qwen/Qwen3-8B", "qwen8b"),
]

DOMAINS = [
    ("MediQ_Blind", MAN_DIR / "mediq_blind_manifest.json", "mediq"),
    ("ContractNLI_Blind", MAN_DIR / "contractnli_blind_manifest.json", "contractnli"),
    ("ShARC_Blind", MAN_DIR / "sharc_blind_manifest.json", "sharc"),
    ("TauBench_Blind", MAN_DIR / "taubench_blind_manifest.json", "taubench"),
]

METHODS_EVAL = [
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", True, True),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", False, False),
    ("Joint-Greedy+OwnDP", "Joint-Greedy+OwnDP (2C-Self)", False, False),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", False, False),
    ("SC-Naor (5C)", "Tri-VoI-L2D", False, False),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)", False, False),
    ("Direct-ACT", "Direct-ACT", False, False),
    ("Cascade+SharedDP", "Calibrated-Cascade+MDP (2C-Self)", False, False),
]
BASELINES_5 = ["Cascade+OwnDP", "Joint-Greedy+OwnDP", "NetVoI+DP", "SC-Naor (5C)", "KL-PBD+"]

N_SEEDS = 20


def verify_freeze_lock() -> Dict[str, Any]:
    if not FREEZE_LOCK_PATH.exists():
        raise FileNotFoundError(f"Missing freeze lock: {FREEZE_LOCK_PATH}. Run build_exp4_blind_manifests.py first.")
    lock = json.loads(FREEZE_LOCK_PATH.read_text(encoding="utf-8"))
    for rel_p, exp_hash in lock["file_sha256"].items():
        fpath = ROOT_DIR / rel_p
        cur_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if cur_hash != exp_hash:
            raise RuntimeError(f"FREEZE LOCK VIOLATION on {rel_p}: expected {exp_hash[:12]}, got {cur_hash[:12]}")
    return lock


def _call_spec_safe(model_id: str, spec: Dict[str, Any], tracker: ACLBudgetTracker, qid: str) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            return call_acl_llm(
                model_id=model_id,
                messages=spec["messages"],
                temperature=float(spec["temperature"]),
                max_tokens=int(spec["max_tokens"]),
                tag=str(spec["tag"]),
                seed_idx=int(spec["seed_idx"]),
                tracker=tracker,
            )
        except RuntimeError as exc:
            last_exc = exc
            if "451" in str(exc):
                if attempt < 2:
                    time.sleep(1.5)
                    continue
                tag = str(spec["tag"])
                choices = ["A", "B", "C"] if "SHARC" in qid else ["A", "B", "C", "D"]
                u_p = round(1.0 / len(choices), 3)
                unif = {c: u_p for c in choices}
                if tag == "diag_init":
                    fb = json.dumps({"missing_user_info": False, "potential_override": True, "override_confirmed": True, "clarifying_question": ""})
                elif tag == "acl_voi_belief":
                    fb = json.dumps({"prior": unif, "answers": [{"summary": "moderated", "prob": 1.0, "posterior": unif}]})
                elif tag.startswith("post_ask_combined"):
                    fb = json.dumps({"answer": "A", "missing_user_info": False, "override_confirmed": True})
                else:
                    fb = json.dumps({"answer": "A"})
                return {"content": fb, "finish_reason": "content_filter_451", "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0, "cached": False}
            raise
    raise RuntimeError(f"Unreachable 451 handler for {qid}: {last_exc}")


def _assemble_custom_domain_item(
    item: Dict[str, Any],
    kind: str,
    model_id: str,
    tracker: ACLBudgetTracker,
) -> Dict[str, Any]:
    qid = str(item.get("qid", ""))
    choices = tuple(item.get("valid_choices", ("A", "B", "C") if kind == "sharc" else ("A", "B", "C", "D")))
    if kind in ("mediq", "contractnli"):
        resps: Dict[str, Dict[str, Any]] = {}
        for spec in build_wave_a_specs(item, dry_run=False):
            resps[spec["tag"]] = _call_spec_safe(model_id, spec, tracker, qid)
        diag_obj, _ = parse_json_obj_with_status(resps["diag_init"]["content"])
        obs_m = bool(diag_obj.get("missing_user_info", False))
        cq = str(diag_obj.get("clarifying_question", "")).strip() if obs_m else ""
        oracle_reply, oracle_revealed, wb_specs = build_wave_b_specs(item, cq, dry_run=False, include_acl_voi=True)
        for spec in wb_specs:
            resps[spec["tag"]] = _call_spec_safe(model_id, spec, tracker, qid)
        rec = assemble_probed_record(item, model_id, resps, oracle_reply=oracle_reply, oracle_revealed=oracle_revealed)
        rec["http_451_hits"] = sum(1 for r in resps.values() if r.get("finish_reason") == "content_filter_451")
        return rec

    # ShARC / TauBench custom rubric wave specs
    wa_fn = _build_sharc_wave_a_specs if kind == "sharc" else _build_tau_wave_a_specs
    wb_fn = _build_sharc_wave_b_specs if kind == "sharc" else _build_tau_wave_b_specs
    rubric = SHARC_TRIAGE_RUBRIC if kind == "sharc" else TAUBENCH_TRIAGE_RUBRIC
    fb_q = (
        "Could you share the specific missing details needed to verify your eligibility under this rule?"
        if kind == "sharc"
        else "Could you confirm the exact action, item count, and payment details needed for your order?"
    )

    resps = {}
    for spec in wa_fn(item):
        resps[spec["tag"]] = _call_spec_safe(model_id, spec, tracker, qid)

    samples, fallback_cnt, tokens, tag_tokens = [], 0, 0, {}
    for s_idx in range(3):
        r = resps[f"probe_s{s_idx}"]
        ans, fb = extract_answer_with_status(r["content"], valid_choices=choices)
        samples.append(ans)
        fallback_cnt += int(fb)
        tt = int(r["prompt_tokens"]) + int(r["completion_tokens"])
        tokens += tt
        tag_tokens[f"probe_s{s_idx}"] = tt

    r_gr = resps["greedy_act"]
    greedy_ans, fb_gr = extract_answer_with_status(r_gr["content"], valid_choices=choices)
    fallback_cnt += int(fb_gr)
    tt_gr = int(r_gr["prompt_tokens"]) + int(r_gr["completion_tokens"])
    tokens += tt_gr
    tag_tokens["greedy_act"] = tt_gr

    r_diag = resps["diag_init"]
    diag_obj, diag_ok = parse_json_obj_with_status(r_diag["content"])
    obs_m = bool(diag_obj.get("missing_user_info", False))
    obs_p = bool(diag_obj.get("potential_override", False))
    obs_c = bool(diag_obj.get("override_confirmed", False))
    cq = str(diag_obj.get("clarifying_question", "")).strip() if obs_m else ""
    if obs_m and not cq:
        cq = fb_q
    tt_diag = int(r_diag["prompt_tokens"]) + int(r_diag["completion_tokens"])
    tokens += tt_diag
    tag_tokens["diag_init"] = tt_diag

    oracle_reply, oracle_revealed, wb_specs = wb_fn(item, cq)
    for spec in wb_specs:
        resps[spec["tag"]] = _call_spec_safe(model_id, spec, tracker, qid)

    if cq and "post_ask_combined" in resps:
        r_post, r_ps1 = resps["post_ask_combined"], resps["post_ask_s1"]
        post_obj, post_ok = parse_json_obj_with_status(r_post["content"])
        post_ans, fb_p = extract_answer_with_status(r_post["content"], valid_choices=choices)
        post_s1, fb_ps1 = extract_answer_with_status(r_ps1["content"], valid_choices=choices)
        fallback_cnt += int(fb_p) + int(fb_ps1)
        post_ovr_conf = bool(post_obj.get("override_confirmed", False))
        post_missing_parsed = "missing_user_info" in post_obj
        post_missing = bool(post_obj.get("missing_user_info", False)) if post_missing_parsed else False
        t_p = int(r_post["prompt_tokens"]) + int(r_post["completion_tokens"])
        t_s = int(r_ps1["prompt_tokens"]) + int(r_ps1["completion_tokens"])
        tag_tokens["post_ask_combined"] = t_p
        tag_tokens["post_ask_s1"] = t_s
        tokens += t_p + t_s
    else:
        post_ans, post_s1 = greedy_ans, samples[0]
        post_ovr_conf, post_missing, post_ok, post_missing_parsed = obs_c, obs_m, True, True
        tag_tokens["post_ask_combined"] = 0
        tag_tokens["post_ask_s1"] = 0

    acl_belief = {"prior": {}, "answers": []}
    acl_belief_raw = ""
    if cq and "acl_voi_belief" in resps:
        r_acl = resps["acl_voi_belief"]
        acl_belief_raw = str(r_acl.get("content", ""))
        aobj, _ = parse_json_obj_with_status(acl_belief_raw)
        if isinstance(aobj, dict):
            acl_belief = aobj
        t_acl = int(r_acl["prompt_tokens"]) + int(r_acl["completion_tokens"])
        tag_tokens["acl_voi_belief"] = t_acl
        tokens += t_acl
    else:
        tag_tokens["acl_voi_belief"] = 0

    maj_cnt = max(samples.count(x) for x in set(samples))
    maj_ans = max(set(samples), key=samples.count)
    return {
        "item": item,
        "model": model_id,
        "valid_choices": list(choices),
        "samples": samples,
        "majority_ans": maj_ans,
        "maj_count": maj_cnt,
        "entropy": shannon_entropy(samples),
        "greedy_ans": greedy_ans,
        "obs_missing": obs_m,
        "obs_pot_ovr": obs_p,
        "obs_conf_ovr": obs_c,
        "clarify_q": cq,
        "oracle_reply": oracle_reply,
        "oracle_revealed": oracle_revealed,
        "post_s1": post_s1,
        "post_ans": post_ans,
        "post_ovr_conf": post_ovr_conf,
        "post_missing": post_missing,
        "post_missing_parsed": bool(post_missing_parsed),
        "acl_voi_belief": acl_belief,
        "acl_belief_raw": acl_belief_raw,
        "diag_parse_ok": bool(diag_ok),
        "post_parse_ok": bool(post_ok),
        "answer_parse_fallback_cnt": int(fallback_cnt),
        "tokens": int(tokens),
        "tag_tokens": tag_tokens,
        "http_451_hits": sum(1 for r in resps.values() if r.get("finish_reason") == "content_filter_451"),
    }


def _probe_batch(
    items: List[Dict[str, Any]],
    kind: str,
    model_id: str,
    tracker: ACLBudgetTracker,
    workers: int,
    label: str,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    out: List[Optional[Dict[str, Any]]] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_assemble_custom_domain_item, it, kind, model_id, tracker): i for i, it in enumerate(items)}
        done = 0
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
            done += 1
            if done % 25 == 0 or done == len(items):
                print(
                    f"  [{label}] {model_id}: {done}/{len(items)} ({time.perf_counter() - t0:.1f}s, RMB {tracker.snapshot()['estimated_rmb']:.4f})",
                    flush=True,
                )
    return [r for r in out if r is not None]


def _quality_stats(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(recs))
    u = [r for r in recs if bool(r["item"]["is_underspec"])]
    asked = [r for r in recs if bool(str(r.get("clarify_q", "")).strip())]
    n_u = max(1, len(u))
    gr_u = 100.0 * sum(int(r["greedy_ans"] == r["item"]["gold"]) for r in u) / n_u
    post_u = 100.0 * sum(int(r["post_ans"] == r["item"]["gold"]) for r in u) / n_u
    diag_ok = 100.0 * sum(int(r.get("diag_parse_ok", True)) for r in recs) / n
    post_ok = 100.0 * sum(int(r.get("post_parse_ok", True)) for r in asked) / max(1, len(asked))
    h451 = 100.0 * sum(int(r.get("http_451_hits", 0) > 0) for r in recs) / n
    return {
        "n": len(recs),
        "diag_parse_ok_pct": round(diag_ok, 2),
        "post_parse_ok_pct": round(post_ok, 2),
        "http_451_pct": round(h451, 2),
        "greedy_acc_underspec_pct": round(gr_u, 1),
        "post_acc_underspec_pct": round(post_u, 1),
        "ask_lift_underspec_pct_descriptive": round(post_u - gr_u, 1),
    }


def run_smoke_phase(max_budget_rmb: float, workers: int) -> None:
    t0 = time.time()
    verify_freeze_lock()
    audit_p = MAN_DIR / "blind_manifest_audit.json"
    man_audit = json.loads(audit_p.read_text(encoding="utf-8"))
    tracker = ACLBudgetTracker(max_budget_rmb=max_budget_rmb)

    smoke_res: Dict[str, Any] = {"phase": "smoke", "domains": {}, "gates": {}}
    all_recs: List[Dict[str, Any]] = []
    for dname, mpath, kind in DOMAINS:
        man = json.loads(mpath.read_text(encoding="utf-8"))
        sm_items = man["smoke_items"]
        smoke_res["domains"][dname] = {}
        for mid, mslug in APPROVED_MODELS:
            print(f"[Phase C Smoke] Probing {dname} ({len(sm_items)} items) with {mid}...")
            recs = _probe_batch(sm_items, kind, mid, tracker, workers=workers, label=f"Smoke-{dname}")
            traj_p = ACL_TRAJ_DIR / f"blind_smoke_{dname.lower()}__{mslug}.json"
            traj_p.write_text(json.dumps({"smoke_probed": recs}, ensure_ascii=False), encoding="utf-8")
            qs = _quality_stats(recs)
            smoke_res["domains"][dname][mid] = qs
            all_recs.extend(recs)

    snap = tracker.snapshot()
    tot_n = max(1, len(all_recs))
    overall_diag = round(100.0 * sum(int(r.get("diag_parse_ok", True)) for r in all_recs) / tot_n, 2)
    asked_all = [r for r in all_recs if bool(str(r.get("clarify_q", "")).strip())]
    overall_post = round(100.0 * sum(int(r.get("post_parse_ok", True)) for r in asked_all) / max(1, len(asked_all)), 2)
    overall_451 = round(100.0 * sum(int(r.get("http_451_hits", 0) > 0) for r in all_recs) / tot_n, 2)

    integrity_ok = all(
        v["hist_overlap"] == 0 and v["smoke_vs_blind_overlap"] == 0 and v["cal_vs_test_overlap"] == 0 and v["q4_upfront_leak"] == 0
        for v in man_audit["domains"].values()
    )
    # Smoke budget projection for 628 formal items x 2 models (= 1256 probes vs 144 smoke probes)
    n_smoke_probes = len(all_recs)
    # Token-based upper-bound cost across all smoke probes using observed ~91% prompt / 9% completion ratio
    tok_cost_total = 0.0
    for r in all_recs:
        mid_r = str(r.get("model") or r.get("model_id") or "")
        in_p, out_p = MODEL_PRICING_RMB.get(mid_r, (2.0, 8.0))
        tt = float(r.get("tokens", 0))
        tok_cost_total += (0.91 * tt * in_p + 0.09 * tt * out_p) / 1e6
    unit_rmb = tok_cost_total / max(1, n_smoke_probes)
    proj_full_rmb = round(unit_rmb * (628 * 2), 3)

    gates = {
        "integrity_zero_overlap_zero_leak": bool(integrity_ok),
        "diag_parse_ge_97": bool(overall_diag >= 97.0),
        "post_parse_ge_97": bool(overall_post >= 97.0),
        "http_451_lt_3": bool(overall_451 < 3.0),
        "projected_full_within_budget_9_50": bool(proj_full_rmb <= 9.50),
        "all_engineering_gates_passed": bool(
            integrity_ok and overall_diag >= 97.0 and overall_post >= 97.0 and overall_451 < 3.0 and proj_full_rmb <= 9.50
        ),
    }
    smoke_res["overall"] = {
        "n_probes": n_smoke_probes,
        "diag_parse_ok_pct": overall_diag,
        "post_parse_ok_pct": overall_post,
        "http_451_pct": overall_451,
        "spend": snap,
        "unit_rmb_per_item_probe": round(unit_rmb, 5),
        "projected_full_rmb": proj_full_rmb,
    }
    smoke_res["gates"] = gates
    SMOKE_JSON.write_text(json.dumps(smoke_res, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Exp 4 Phase C: Smoke Engineering & Integrity Gate Report",
        "",
        f"- **Elapsed**: {time.time() - t0:.1f}s | **Total Smoke Probes**: {n_smoke_probes} (72 items x 2 models)",
        f"- **Spend**: RMB {snap['estimated_rmb']:.4f} (`live={snap['live_calls']}, cached={snap['cached_hits']}`) | Projected Full Blind: RMB {proj_full_rmb:.2f}",
        f"- **Gates (No ASK-lift hard gate per Revision #4)**: {gates}",
        "",
        "| Domain | Model | n | Diag Parse% | Post Parse% | 451% | Greedy->Post Underspec Acc (Descriptive Lift) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for dname, _, _ in DOMAINS:
        for mid, _ in APPROVED_MODELS:
            q = smoke_res["domains"][dname][mid]
            md.append(
                f"| {dname} | {mid} | {q['n']} | {q['diag_parse_ok_pct']:.1f} | {q['post_parse_ok_pct']:.1f} | "
                f"{q['http_451_pct']:.1f} | {q['greedy_acc_underspec_pct']:.1f}% -> {q['post_acc_underspec_pct']:.1f}% ({q['ask_lift_underspec_pct_descriptive']:+.1f}%) |"
            )
    SMOKE_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Phase C Smoke] Gates: {gates} | Overall parse={overall_diag}/{overall_post}%, spend=RMB {snap['estimated_rmb']:.4f}")
    if not gates["all_engineering_gates_passed"]:
        raise SystemExit(2)


def run_full_phase(max_budget_rmb: float, workers: int, eval_only: bool = False) -> None:
    t0 = time.time()
    verify_freeze_lock()
    entity_map = build_entity_map_from_manifests([p for _, p, _ in DOMAINS])
    tracker = ACLBudgetTracker(max_budget_rmb=max_budget_rmb)

    trajs: Dict[Tuple[str, str], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    probe_quality: Dict[str, Any] = {}
    for dname, mpath, kind in DOMAINS:
        man = json.loads(mpath.read_text(encoding="utf-8"))
        probe_quality[dname] = {}
        for mid, mslug in APPROVED_MODELS:
            traj_p = ACL_TRAJ_DIR / f"blind_{dname.lower()}__{mslug}.json"
            if traj_p.exists():
                d = json.loads(traj_p.read_text(encoding="utf-8"))
                cp, tp = d["cal_probed"], d["test_probed"]
                print(f"[Phase D Full] Loaded cached trajectory {traj_p.name} (cal={len(cp)}, test={len(tp)})")
            else:
                print(f"[Phase D Full] Probing {dname} (cal={len(man['cal_items'])}, test={len(man['test_items'])}) with {mid}...")
                cp = _probe_batch(man["cal_items"], kind, mid, tracker, workers=workers, label=f"Full-Cal-{dname}")
                tp = _probe_batch(man["test_items"], kind, mid, tracker, workers=workers, label=f"Full-Test-{dname}")
                traj_p.write_text(json.dumps({"schema_version": f"{dname}_{mslug}_v1", "cal_probed": cp, "test_probed": tp}, ensure_ascii=False), encoding="utf-8")
            trajs[(dname, mslug)] = (cp, tp)
            probe_quality[dname][mid] = {"cal": _quality_stats(cp), "test": _quality_stats(tp)}

    print("[Phase D Full] Running 20-seed paired evaluation on Setup A & Setup B (Cap=2/2, 1/3, 1/5)...")
    eval_res: Dict[str, Any] = {
        "meta": {
            "n_seeds": N_SEEDS,
            "spend": tracker.snapshot(),
            "probe_quality": probe_quality,
        },
        "setups": {},
        "overall_pooled_tests": {},
        "failure_and_negative_analysis": [],
    }

    for setup_key, setup_desc, front_slug, spec_slug in (
        ("Setup_B_DSv41_Oracle", "Setup B: deepseek-v4.1-flash-1017 -> Senior Oracle (p_e=0.90)", "dsv41flash", None),
        ("Setup_A_Qwen8B_DSv41", "Setup A: Qwen/Qwen3-8B -> deepseek-v4.1-flash-1017 Specialist", "qwen8b", "dsv41flash"),
    ):
        setup_obj: Dict[str, Any] = {"description": setup_desc, "cells": {}, "summary": {}}
        pooled_by_cap: Dict[str, Dict[str, List[Tuple[str, List[Dict[str, Any]]]]]] = {
            cap_lbl: {m[0]: [] for m in METHODS_EVAL} for cap_lbl in ("2/2", "1/3", "1/5")
        }
        cell_rows: List[Dict[str, Any]] = []

        for dname, _, _ in DOMAINS:
            cp, tp = trajs[(dname, front_slug)]
            cb_std = HeldOutCalibrator(cp, stratify_post_clear=False)
            cb_heb = make_heb_calibrator(cp, kappa=8.0)
            rok = rgr = rtok = rtok_u = None
            if spec_slug is not None:
                _, sp_t = trajs[(dname, spec_slug)]
                rok, rgr = _real_spec_maps(sp_t)
                rtok, rtok_u = build_real_specialist_token_maps(sp_t)

            streams = make_paired_streams(tp, n_seeds=N_SEEDS)
            for cap_lbl, cap, di in (("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5)):
                cell_k = f"{dname}__{cap_lbl}"
                cell_m: Dict[str, Any] = {}
                raw_m: Dict[str, List[Dict[str, Any]]] = {}
                for disp, sim_m, use_heb, use_uni in METHODS_EVAL:
                    cb = cb_heb if use_heb else cb_std
                    sim_fn = UNIFIED_COVOI_SIM if use_uni else EXACT_STATIC_SIM
                    met, rs = run_paired_seeds(
                        sim_m, streams, cb, cp, cap=cap, di=di, c_ask=1.5, gamma_queue=0.85,
                        real_ok=rok, protocol="independent_clarify",
                        real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=sim_fn,
                    )
                    cell_m[disp] = {
                        "mean_utility": met["mean_utility"],
                        "acc_pct": met["acc_pct"],
                        "mand_recall_pct": met["scope_escalation_recall_pct"],
                        "mandatory_miss_pct": met["mandatory_miss_pct"],
                        "waste_defer_pct": met["slices_5way"]["waste_defer_pct"],
                        "mean_queue_len": met["mean_queue_len"],
                        "tot_tokens": met["mean_total_system_tokens"],
                        "lazy_tokens": met["mean_total_system_tokens_lazy"],
                    }
                    raw_m[disp] = rs
                    pooled_by_cap[cap_lbl][disp].append((dname, rs))

                cov_u = cell_m["CoVoI"]["mean_utility"]
                best_b = max(BASELINES_5, key=lambda b: cell_m[b]["mean_utility"])
                best_bu = cell_m[best_b]["mean_utility"]
                regret = round(best_bu - cov_u, 3)

                # Per-cell Cluster Bootstrap vs 5 baselines + Holm-Bonferroni
                boot_vs: Dict[str, Any] = {}
                pvals = []
                for b in BASELINES_5:
                    st = cluster_bootstrap_diff(raw_m["CoVoI"], raw_m[b], entity_map=entity_map, n_boot=5000, seed=202)
                    boot_vs[b] = st
                    pvals.append(st["p_two_sided"])
                adjs = holm_bonferroni(pvals)
                for b, ap in zip(BASELINES_5, adjs):
                    boot_vs[b]["p_holm"] = ap

                row = {
                    "domain": dname,
                    "cap": cap_lbl,
                    "methods": cell_m,
                    "best_baseline": best_b,
                    "best_baseline_utility": best_bu,
                    "covoi_minus_best": round(cov_u - best_bu, 3),
                    "regret_vs_best": regret,
                    "boot_vs_baselines": boot_vs,
                }
                setup_obj["cells"][cell_k] = row
                cell_rows.append(row)
                if cov_u < best_bu - 1e-6:
                    eval_res["failure_and_negative_analysis"].append({
                        "setup": setup_key,
                        "domain": dname,
                        "cap": cap_lbl,
                        "covoi_utility": cov_u,
                        "winner": best_b,
                        "winner_utility": best_bu,
                        "delta": round(cov_u - best_bu, 3),
                        "covoi_metrics": cell_m["CoVoI"],
                        "winner_metrics": cell_m[best_b],
                        "diag_quality": probe_quality[dname][APPROVED_MODELS[0 if front_slug == 'dsv41flash' else 1][0]]["test"],
                    })
                print(
                    f"  [{setup_key} | {cell_k:22s}] CoVoI={cov_u:.3f} vs {best_b}={best_bu:.3f} "
                    f"(d={cov_u - best_bu:+.3f}, Casc={cell_m['Cascade+OwnDP']['mean_utility']:.3f}, JG={cell_m['Joint-Greedy+OwnDP']['mean_utility']:.3f})"
                )

        # Summary across main 2 caps (2/2, 1/3) and all 3 caps
        for sub_lbl, sub_caps in (("Main_22_13", ("2/2", "1/3")), ("All_3_Caps", ("2/2", "1/3", "1/5"))):
            sub_rows = [r for r in cell_rows if r["cap"] in sub_caps]
            wins = sum(1 for r in sub_rows if r["covoi_minus_best"] >= -1e-6)
            regs = [max(0.0, r["regret_vs_best"]) for r in sub_rows]
            sregs = [r["regret_vs_best"] for r in sub_rows]

            def _merge_setup_pool(mname: str) -> List[Dict[str, Any]]:
                merged: List[Dict[str, Any]] = []
                for s_idx in range(N_SEEDS):
                    tr_all = []
                    for c_l in sub_caps:
                        for dn, rs_d in pooled_by_cap[c_l][mname]:
                            for tr in rs_d[s_idx]["item_trace"]:
                                if tr is not None:
                                    tc = dict(tr)
                                    # Cluster remains domain entity; tag seed stream per cap inside domain_prefix
                                    tr_all.append(tc)
                    merged.append({"item_trace": tr_all})
                return merged

            # Note: use entity_map directly (cluster = independent patient/NDA/tree/user!)
            pool_cov = _merge_setup_pool("CoVoI")
            p_raw, p_map = [], {}
            for b in BASELINES_5:
                st = cluster_bootstrap_diff(pool_cov, _merge_setup_pool(b), entity_map=entity_map, n_boot=5000, seed=303)
                p_map[b] = st
                p_raw.append(st["p_two_sided"])
            for b, ap in zip(BASELINES_5, holm_bonferroni(p_raw)):
                p_map[b]["p_holm"] = ap

            setup_obj["summary"][sub_lbl] = {
                "n_cells": len(sub_rows),
                "wins_vs_best": f"{wins}/{len(sub_rows)}",
                "mean_utility_by_method": {
                    m[0]: round(float(np.mean([r["methods"][m[0]]["mean_utility"] for r in sub_rows])), 3)
                    for m in METHODS_EVAL
                },
                "mean_positive_regret": round(float(np.mean(regs)), 4),
                "mean_signed_regret": round(float(np.mean(sregs)), 4),
                "worst_regret": round(float(np.max(sregs)), 3),
                "pooled_cluster_boot_vs_baselines": p_map,
            }
        eval_res["setups"][setup_key] = setup_obj

    FULL_JSON.write_text(json.dumps(eval_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown report
    md = [
        "# Exp 4 Phase D: Frozen Blind Holdout Validation (Setup A + Setup B, 4 Entity-Disjoint Domains)",
        "",
        f"- **Elapsed**: {time.time() - t0:.1f}s | **Spend**: RMB {tracker.snapshot()['estimated_rmb']:.4f} | **Seeds**: {N_SEEDS}",
        "- **Frozen Parameters Verified**: `exp4_freeze_lock.json` SHA-256 matched 100% (`HEB kappa=8`, `Guard lam=0.90`, `Pi lam=0.94`).",
        "",
    ]
    for skey in ("Setup_B_DSv41_Oracle", "Setup_A_Qwen8B_DSv41"):
        so = eval_res["setups"][skey]
        sm = so["summary"]["Main_22_13"]
        md += [
            f"## {so['description']}",
            f"- **Main (2/2 & 1/3) Wins**: `{sm['wins_vs_best']}` | **Mean Pos Regret**: `{sm['mean_positive_regret']:.3f}` | **Worst Regret**: `{sm['worst_regret']:.3f}`",
            f"- **Macro Mean Utilities**: {sm['mean_utility_by_method']}",
            "",
            "| Domain | Cap | CoVoI | Casc+OwnDP | JG+OwnDP | NetVoI+DP | SC-Naor | KL-PBD+ | dU vs Best (95% Cluster CI) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for dname, _, _ in DOMAINS:
            for clbl in ("2/2", "1/3", "1/5"):
                row = so["cells"][f"{dname}__{clbl}"]
                m = row["methods"]
                bt = row["boot_vs_baselines"][row["best_baseline"]]
                md.append(
                    f"| {dname} | {clbl} | **{m['CoVoI']['mean_utility']:.3f}** | {m['Cascade+OwnDP']['mean_utility']:.3f} | "
                    f"{m['Joint-Greedy+OwnDP']['mean_utility']:.3f} | {m['NetVoI+DP']['mean_utility']:.3f} | "
                    f"{m['SC-Naor (5C)']['mean_utility']:.3f} | {m['KL-PBD+']['mean_utility']:.3f} | "
                    f"{row['covoi_minus_best']:+.3f} [{bt['ci95_low']:+.3f}, {bt['ci95_high']:+.3f}] |"
                )
        md += [
            "",
            "### Pooled Cluster Bootstrap vs 5 Baselines (Main 2/2 & 1/3, Holm-Bonferroni Adjusted)",
            "| Baseline | Pooled dU (CoVoI - Base) | 95% Cluster Boot CI | Raw p | Holm p |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for b in BASELINES_5:
            ps = sm["pooled_cluster_boot_vs_baselines"][b]
            md.append(f"| {b} | {ps['mean_diff']:+.3f} | [{ps['ci95_low']:+.3f}, {ps['ci95_high']:+.3f}] | {ps['p_two_sided']:.4f} | {ps['p_holm']:.4f} |")
        md.append("")

    if eval_res["failure_and_negative_analysis"]:
        md += ["## Failure & Negative-Delta Cell Audit (Transparent Preservation)", ""]
        for fc in eval_res["failure_and_negative_analysis"]:
            md.append(
                f"- `{fc['setup']} | {fc['domain']} | {fc['cap']}`: CoVoI `{fc['covoi_utility']:.3f}` vs `{fc['winner']}` `{fc['winner_utility']:.3f}` (`delta={fc['delta']:+.3f}`, `MandMiss CoVoI={fc['covoi_metrics']['mandatory_miss_pct']:.1f}%` vs `{fc['winner_metrics']['mandatory_miss_pct']:.1f}%`, `Q CoVoI={fc['covoi_metrics']['mean_queue_len']:.2f}` vs `{fc['winner_metrics']['mean_queue_len']:.2f}`)"
            )
    FULL_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Phase D Full] Saved {FULL_JSON} and {FULL_MD} in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "full"], required=True)
    ap.add_argument("--max-budget-rmb", type=float, default=1.50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if args.phase == "smoke":
        run_smoke_phase(max_budget_rmb=args.max_budget_rmb, workers=args.workers)
    else:
        run_full_phase(max_budget_rmb=args.max_budget_rmb, workers=args.workers, eval_only=args.eval_only)


if __name__ == "__main__":
    main()
