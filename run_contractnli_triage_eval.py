import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from contractnli_triage import load_contractnli_pilot_dataset, load_contractnli_triage_dataset
from controller import (
    HeldOutCalibrator,
    build_real_specialist_token_maps,
    evaluate_diagnosis_metrics,
    simulate_stream,
)
from llm_client import RESULTS_DIR
from overnight.overnight_lib import BudgetTracker
from run_attribution_and_dedup_audit import _post_missing_metrics
from run_mediq_test_disjoint_eval import EVAL_METHODS, _eval_setup, _fmt_ci_md
from run_v2_and_public_tri import probe_dataset_profiled


SWEEP_C_ASKS = (0.5, 1.5, 3.0, 4.5)
SWEEP_CAPS = (("Cap=2", 2, 2), ("Cap=1/3", 1, 3))
SWEEP_COMPARE_METHODS = [
    ("KL-PBD+ (Warm, 2C)", "KL-PBD+ (Warm, 2C)"),
    ("ACL+FD+MDP (2C-S)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
    ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)"),
    ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)"),
    ("Tri-VoI-L2D (2C-S)", "Tri-VoI-L2D (2C-Self)"),
    ("Tri-VoI-MDP (Deploy-Self)", "Tri-VoI-MDP (Deploy-Self)"),
]
SWEEP_MDP_4 = [
    ("CC+MDP (2C-S)", "Calibrated-Cascade+MDP (2C-Self)"),
    ("JG+MDP (2C-S)", "Joint-Greedy+MDP (2C-Self)"),
    ("ACL+FD+MDP (2C-S)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
    ("Tri-VoI-MDP (Deploy-Self)", "Tri-VoI-MDP (Deploy-Self)"),
]


def _make_budget_tracker(max_budget_rmb: float, *, dry_run: bool, state_name: str) -> BudgetTracker:
    if (not dry_run) and float(max_budget_rmb) <= 0.05:
        budget_path = Path(tempfile.gettempdir()) / f"offline_{state_name}"
    else:
        prefix = "dry_run_" if dry_run else ""
        budget_path = RESULTS_DIR / f"{prefix}{state_name}"
    if budget_path.exists():
        budget_path.unlink()
    return BudgetTracker(max_budget_rmb=max_budget_rmb, state_path=budget_path)


def _pilot_model_summary(probed: List[Dict[str, Any]]) -> Dict[str, Any]:
    diag = evaluate_diagnosis_metrics(probed)
    pm = _post_missing_metrics(probed)
    n = max(1, len(probed))

    greedy_acc = 100.0 * sum(1 for r in probed if r["greedy_ans"] == r["item"]["gold"]) / n
    post_acc = 100.0 * sum(1 for r in probed if r["post_ans"] == r["item"]["gold"]) / n

    underspec = [r for r in probed if r["item"]["is_underspec"]]
    nu = max(1, len(underspec))
    u_greedy_acc = 100.0 * sum(1 for r in underspec if r["greedy_ans"] == r["item"]["gold"]) / nu
    u_post_acc = 100.0 * sum(1 for r in underspec if r["post_ans"] == r["item"]["gold"]) / nu

    diag_parse_ok_pct = 100.0 * sum(1 for r in probed if r.get("diag_parse_ok", True)) / n
    post_parse_ok_pct = 100.0 * sum(1 for r in probed if r.get("post_parse_ok", True)) / n
    ans_fb_cnt = int(sum(int(r.get("answer_parse_fallback_cnt", 0)) for r in probed))
    empty_q_on_missing = int(sum(1 for r in probed if r.get("obs_missing") and not str(r.get("clarify_q", "")).strip()))

    by_quad: Dict[str, Any] = {}
    for q in ("Q1_clear_easy", "Q2_underspec_easy", "Q3_clear_hard", "Q4_resolvable", "Q4_escalate"):
        sub = [r for r in probed if r["item"]["quadrant"] == q]
        k = max(1, len(sub))
        by_quad[q] = {
            "n": len(sub),
            "obs_missing_pct": round(100.0 * sum(1 for r in sub if r["obs_missing"]) / k, 1),
            "obs_pot_ovr_pct": round(100.0 * sum(1 for r in sub if r["obs_pot_ovr"]) / k, 1),
            "obs_conf_ovr_pct": round(100.0 * sum(1 for r in sub if r["obs_conf_ovr"]) / k, 1),
            "greedy_acc_pct": round(100.0 * sum(1 for r in sub if r["greedy_ans"] == r["item"]["gold"]) / k, 1),
            "post_acc_pct": round(100.0 * sum(1 for r in sub if r["post_ans"] == r["item"]["gold"]) / k, 1),
            "post_ovr_conf_pct": round(100.0 * sum(1 for r in sub if r["post_ovr_conf"]) / k, 1),
        }

    tp_po = sum(1 for r in probed if r["item"]["true_needs_expert"] and r.get("post_ovr_conf", False))
    fp_po = sum(1 for r in probed if (not r["item"]["true_needs_expert"]) and r.get("post_ovr_conf", False))
    fn_po = sum(1 for r in probed if r["item"]["true_needs_expert"] and (not r.get("post_ovr_conf", False)))
    post_ovr_f1 = (2 * tp_po) / max(1, 2 * tp_po + fp_po + fn_po)

    return {
        "n_items": len(probed),
        "missing_f1": round(float(diag["missing_f1"]), 3),
        "override_f1": round(float(diag["override_f1"]), 3),
        "post_ovr_f1": round(float(post_ovr_f1), 3),
        "missing_prec": round(float(diag.get("missing_prec", 0.0)), 3),
        "missing_rec": round(float(diag.get("missing_rec", 0.0)), 3),
        "override_prec": round(float(diag.get("override_prec", 0.0)), 3),
        "override_rec": round(float(diag.get("override_rec", 0.0)), 3),
        "post_missing_agree_pct": round(float(pm["agreement_pct"]), 2),
        "post_missing_f1": round(float(pm["f1"]), 3),
        "post_missing_unparsed_fallback": int(pm["unparsed_fallback_to_obs"]),
        "overall_greedy_acc_pct": round(greedy_acc, 2),
        "overall_post_acc_pct": round(post_acc, 2),
        "underspec_n": len(underspec),
        "underspec_greedy_acc_pct": round(u_greedy_acc, 2),
        "underspec_post_acc_pct": round(u_post_acc, 2),
        "underspec_acc_jump_pp": round(u_post_acc - u_greedy_acc, 2),
        "diag_parse_ok_pct": round(diag_parse_ok_pct, 2),
        "post_parse_ok_pct": round(post_parse_ok_pct, 2),
        "answer_parse_fallback_cnt": ans_fb_cnt,
        "empty_clarify_on_obs_missing_cnt": empty_q_on_missing,
        "total_tokens": int(sum(int(r.get("tokens", 0)) for r in probed)),
        "by_quadrant": by_quad,
    }


def _evaluate_pilot_gates(
    q35_sum: Dict[str, Any], ds_sum: Dict[str, Any], spent_rmb: float, *, dry_run: bool
) -> Dict[str, Any]:
    projected_360_rmb = round(float(spent_rmb) * 9.0, 3)
    gate1 = (
        q35_sum["missing_f1"] >= 0.75
        and q35_sum["post_ovr_f1"] >= 0.85
        and q35_sum["override_f1"] >= 0.65
        and ds_sum["missing_f1"] >= 0.75
        and ds_sum["post_ovr_f1"] >= 0.85
        and ds_sum["override_f1"] >= 0.65
    )
    gate2 = (
        q35_sum["underspec_acc_jump_pp"] >= 20.0
        and ds_sum["underspec_acc_jump_pp"] >= 20.0
    )
    gate3 = (
        q35_sum["diag_parse_ok_pct"] >= 95.0
        and q35_sum["post_parse_ok_pct"] >= 95.0
        and ds_sum["diag_parse_ok_pct"] >= 95.0
        and ds_sum["post_parse_ok_pct"] >= 95.0
        and q35_sum["answer_parse_fallback_cnt"] <= 10
        and ds_sum["answer_parse_fallback_cnt"] <= 10
        and float(spent_rmb) <= 3.0
    )
    gate4 = projected_360_rmb <= 20.0
    all_pass = bool(gate1 and gate2 and gate3 and gate4)
    return {
        "gate1_diag_signal": bool(gate1),
        "gate2_evoi_jump": bool(gate2),
        "gate3_parse_and_budget": bool(gate3),
        "gate4_projected_cost": bool(gate4),
        "projected_360_rmb": projected_360_rmb,
        "pilot_gate_pass": all_pass if not dry_run else "DRY_RUN",
        "gates_numeric_pass": all_pass,
    }


def run_pilot(args: argparse.Namespace) -> None:
    tracker = _make_budget_tracker(args.max_budget_rmb, dry_run=args.dry_run, state_name="contractnli_pilot_budget.json")
    pilot_items = load_contractnli_pilot_dataset()
    q35_p = probe_dataset_profiled(pilot_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=args.dry_run, workers=args.workers, label="cnli_pilot_q35")
    ds_p = probe_dataset_profiled(pilot_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=args.dry_run, workers=args.workers, label="cnli_pilot_ds")

    snap = tracker.snapshot()
    if args.replay_only and (not args.dry_run):
        assert snap["live_calls"] == 0, f"Expected live_calls==0 under --replay-only, got {snap}"

    q35_sum = _pilot_model_summary(q35_p)
    ds_sum = _pilot_model_summary(ds_p)
    gates = _evaluate_pilot_gates(q35_sum, ds_sum, snap["estimated_rmb"], dry_run=args.dry_run)

    payload = {
        "schema_version": "contractnli_pilot_eval_v1",
        "budget": snap,
        "models": {
            "Qwen/Qwen3.5-35B-A3B": q35_sum,
            "deepseek-ai/DeepSeek-V3.2": ds_sum,
        },
        "gates": gates,
    }

    prefix = "dry_run_" if args.dry_run else ""
    out_json = RESULTS_DIR / f"{prefix}contractnli_pilot_eval.json"
    out_md = RESULTS_DIR / f"{prefix}contractnli_pilot_eval.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# `ContractNLI-Triage` Stage 1 Pilot Feasibility Check (`N=40`)",
        f"- Live Calls: `{snap['live_calls']}`, Cached Hits: `{snap['cached_hits']}`, Spent: `¥{snap['estimated_rmb']:.3f}` (Projected 360-item spend: `¥{gates['projected_360_rmb']:.2f}`)",
        f"- **PILOT_GATE_PASS**: `{gates['pilot_gate_pass']}` (`gate1_diag={gates['gate1_diag_signal']}`, `gate2_evoi={gates['gate2_evoi_jump']}`, `gate3_parse_budget={gates['gate3_parse_and_budget']}`, `gate4_cost={gates['gate4_projected_cost']}`)",
        "",
        "## Per-Model Summary",
        "| Model | Miss-F1 | Override-F1 | Post-Ovr-F1 | `post_missing` Agree / F1 | Greedy Acc | Underspec Greedy -> Post (Jump) | Diag/Post Parse OK | Fallback | Tokens |",
        "|:---|---:|---:|---:|:---:|---:|:---:|:---:|---:|---:|",
    ]
    for mid, ms in (("Qwen/Qwen3.5-35B-A3B", q35_sum), ("deepseek-ai/DeepSeek-V3.2", ds_sum)):
        md.append(
            f"| `{mid}` | {ms['missing_f1']:.3f} | {ms['override_f1']:.3f} | {ms['post_ovr_f1']:.3f} | "
            f"{ms['post_missing_agree_pct']:.1f}% / {ms['post_missing_f1']:.3f} | "
            f"{ms['overall_greedy_acc_pct']:.1f}% | "
            f"{ms['underspec_greedy_acc_pct']:.1f}% -> {ms['underspec_post_acc_pct']:.1f}% ({ms['underspec_acc_jump_pp']:+.1f}pp) | "
            f"{ms['diag_parse_ok_pct']:.1f}% / {ms['post_parse_ok_pct']:.1f}% | "
            f"{ms['answer_parse_fallback_cnt']} | {ms['total_tokens']:,} |"
        )
    for mid, ms in (("Qwen/Qwen3.5-35B-A3B", q35_sum), ("deepseek-ai/DeepSeek-V3.2", ds_sum)):
        md.extend([
            "",
            f"### Quadrant Breakdown — `{mid}`",
            "| Quadrant | N | obs_missing% | obs_pot_ovr% | obs_conf_ovr% | Greedy Acc% | Post Acc% | post_ovr_conf% |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for q, qd in ms["by_quadrant"].items():
            md.append(
                f"| `{q}` | {qd['n']} | {qd['obs_missing_pct']:.1f}% | {qd['obs_pot_ovr_pct']:.1f}% | "
                f"{qd['obs_conf_ovr_pct']:.1f}% | {qd['greedy_acc_pct']:.1f}% | {qd['post_acc_pct']:.1f}% | {qd['post_ovr_conf_pct']:.1f}% |"
            )

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved {out_json} and {out_md} | PILOT_GATE_PASS={gates['pilot_gate_pass']} | live={snap['live_calls']} Spent RMB {snap['estimated_rmb']:.3f}")


def _run_8cell_sweep(
    cal_p: List[Dict[str, Any]],
    test_p: List[Dict[str, Any]],
    *,
    real_specialist_ok: Optional[Dict[str, bool]],
    real_specialist_protocol: str,
    real_specialist_ok_unclarified: Optional[Dict[str, bool]],
    deterministic_specialist: bool,
    n_seeds: int = 5,
) -> Dict[str, Any]:
    calib = HeldOutCalibrator(cal_p, stratify_post_clear=False)
    eff_seeds = 1 if deterministic_specialist else max(1, int(n_seeds))
    cells: List[Dict[str, Any]] = []
    for cap_lbl, cap, di in SWEEP_CAPS:
        for c_ask in SWEEP_C_ASKS:
            vals: Dict[str, float] = {}
            for short_lbl, m_name in SWEEP_COMPARE_METHODS:
                us = []
                for s in range(eff_seeds):
                    sim = simulate_stream(
                        m_name,
                        test_p,
                        calib,
                        capacity=cap,
                        drain_interval=di,
                        drift_mode="sudden",
                        c_ask=c_ask,
                        c_defer_base=2.0,
                        seed=s,
                        cal_probed=cal_p,
                        real_specialist_ok=real_specialist_ok,
                        real_specialist_protocol=real_specialist_protocol,
                        real_specialist_ok_unclarified=real_specialist_ok_unclarified,
                    )
                    us.append(float(sim["mean_utility"]))
                vals[short_lbl] = round(float(np.mean(us)), 3)
            cells.append({"cap_regime": cap_lbl, "c_ask": c_ask, "vals": vals})

    summary_mdp4: Dict[str, Any] = {}
    for short_lbl, _ in SWEEP_MDP_4:
        us = [c["vals"][short_lbl] for c in cells]
        regs = [max(c["vals"][k] for k, _ in SWEEP_MDP_4) - c["vals"][short_lbl] for c in cells]
        wins = sum(1 for rg in regs if rg <= 1e-4)
        wi = int(np.argmax(regs))
        wc = cells[wi]
        summary_mdp4[short_lbl] = {
            "n_cells": len(cells),
            "mean_util": round(float(np.mean(us)), 3),
            "wins": wins,
            "mean_regret": round(float(np.mean(regs)), 3),
            "worst_regret": round(float(regs[wi]), 3),
            "worst_regret_cell": f"{wc['cap_regime']}, c_ask={wc['c_ask']}",
        }

    deploy_vs_kl = sum(
        1 for c in cells if c["vals"]["Tri-VoI-MDP (Deploy-Self)"] >= c["vals"]["KL-PBD+ (Warm, 2C)"] - 1e-4
    )
    return {
        "cells": cells,
        "mdp4_summary": summary_mdp4,
        "deploy_self_beats_or_ties_kl2c_of_8": deploy_vs_kl,
    }


def _run_official_test_subgroup(
    q35_cal: List[Dict[str, Any]],
    q35_test: List[Dict[str, Any]],
    ds_ok_post: Dict[str, bool],
    ds_ok_greedy: Dict[str, bool],
) -> Dict[str, Any]:
    sub_test = [r for r in q35_test if r["item"].get("source_split") == "test"]
    calib = HeldOutCalibrator(q35_cal, stratify_post_clear=False)
    out: Dict[str, Any] = {"n_items": len(sub_test), "protocols": {}}
    focus_methods = [
        "KL-PBD+ (Warm, 2C)",
        "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)",
        "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        "Joint-Greedy+Naor (2C-Self)",
        "Joint-Greedy+MDP (2C-Self)",
        "Calibrated-Cascade+Naor (2C-Self)",
        "Calibrated-Cascade+MDP (2C-Self)",
        "Tri-VoI-L2D (2C-Self)",
        "Tri-VoI-MDP (Deploy-Self)",
    ]
    for proto in ("independent_clarify", "rework_charged"):
        p_obj: Dict[str, Any] = {}
        for r_lbl, cap, di in (("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)):
            p_obj[r_lbl] = {}
            for m in focus_methods:
                sim = simulate_stream(
                    m,
                    sub_test,
                    calib,
                    capacity=cap,
                    drain_interval=di,
                    drift_mode="sudden",
                    c_ask=1.5,
                    c_defer_base=2.0,
                    seed=0,
                    cal_probed=q35_cal,
                    real_specialist_ok=ds_ok_post,
                    real_specialist_protocol=proto,
                    real_specialist_ok_unclarified=ds_ok_greedy,
                )
                p_obj[r_lbl][m] = round(float(sim["mean_utility"]), 3)
        out["protocols"][proto] = p_obj
    return out


def run_full(args: argparse.Namespace) -> None:
    tracker = _make_budget_tracker(args.max_budget_rmb, dry_run=args.dry_run, state_name="contractnli_triage_budget.json")
    cal_items, test_items = load_contractnli_triage_dataset()

    q35_cal = probe_dataset_profiled(cal_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=args.dry_run, workers=args.workers, label="cnli_q35_cal")
    q35_test = probe_dataset_profiled(test_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=args.dry_run, workers=args.workers, label="cnli_q35_test")

    ds_cal = probe_dataset_profiled(cal_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=args.dry_run, workers=args.workers, label="cnli_ds_cal")
    ds_test = probe_dataset_profiled(test_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=args.dry_run, workers=args.workers, label="cnli_ds_test")

    snap = tracker.snapshot()
    if args.replay_only and (not args.dry_run):
        assert snap["live_calls"] == 0, f"Unexpected live API call during --replay-only! {snap}"

    ds_ok_post = {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in ds_test
    }
    ds_ok_greedy = {
        r["item"]["qid"]: (r["greedy_ans"] == r["item"]["gold"])
        for r in ds_test
    }
    ds_tok_post, ds_tok_greedy = build_real_specialist_token_maps(ds_test)
    offline_collection_tokens = {
        "qwen35_cal_tokens": int(sum(int(r.get("tokens", 0)) for r in q35_cal)),
        "qwen35_test_tokens": int(sum(int(r.get("tokens", 0)) for r in q35_test)),
        "deepseek_cal_tokens": int(sum(int(r.get("tokens", 0)) for r in ds_cal)),
        "deepseek_test_tokens": int(sum(int(r.get("tokens", 0)) for r in ds_test)),
        "total_cached_collection_tokens": int(sum(int(r.get("tokens", 0)) for r in (q35_cal + q35_test + ds_cal + ds_test))),
    }

    regimes = [
        ("Cap=2, c=1.5", 2, 2, 1.5, 2.0),
        ("Cap=2, c=3.0", 2, 2, 3.0, 2.0),
        ("Cap=1/3, c=1.5", 1, 3, 1.5, 2.0),
        ("Cap=1/3, c=3.0", 1, 3, 3.0, 2.0),
    ]

    proto_indep = _eval_setup(
        q35_cal, q35_test, regimes,
        real_specialist_ok=ds_ok_post,
        real_specialist_protocol="independent_clarify",
        real_specialist_ok_unclarified=ds_ok_greedy,
        real_specialist_tokens=ds_tok_post,
        real_specialist_tokens_unclarified=ds_tok_greedy,
        deterministic_specialist=True,
        n_seeds=1,
        n_permutations=30,
    )
    proto_shared = _eval_setup(
        q35_cal, q35_test, regimes,
        real_specialist_ok=ds_ok_post,
        real_specialist_protocol="shared_handoff",
        real_specialist_ok_unclarified=ds_ok_greedy,
        real_specialist_tokens=ds_tok_post,
        real_specialist_tokens_unclarified=ds_tok_greedy,
        deterministic_specialist=True,
        n_seeds=1,
        n_permutations=30,
    )
    proto_rework = _eval_setup(
        q35_cal, q35_test, regimes,
        real_specialist_ok=ds_ok_post,
        real_specialist_protocol="rework_charged",
        real_specialist_ok_unclarified=ds_ok_greedy,
        real_specialist_tokens=ds_tok_post,
        real_specialist_tokens_unclarified=ds_tok_greedy,
        deterministic_specialist=True,
        n_seeds=1,
        n_permutations=30,
    )
    res_ds_gen = _eval_setup(
        ds_cal, ds_test, regimes,
        real_specialist_ok=None,
        deterministic_specialist=False,
        n_seeds=5,
        n_permutations=0,
    )

    sweep_8 = {
        "setup_a_protocol_i": _run_8cell_sweep(
            q35_cal, q35_test,
            real_specialist_ok=ds_ok_post,
            real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=ds_ok_greedy,
            deterministic_specialist=True,
        ),
        "setup_a_protocol_ii": _run_8cell_sweep(
            q35_cal, q35_test,
            real_specialist_ok=ds_ok_post,
            real_specialist_protocol="shared_handoff",
            real_specialist_ok_unclarified=ds_ok_greedy,
            deterministic_specialist=True,
        ),
        "setup_a_protocol_iii": _run_8cell_sweep(
            q35_cal, q35_test,
            real_specialist_ok=ds_ok_post,
            real_specialist_protocol="rework_charged",
            real_specialist_ok_unclarified=ds_ok_greedy,
            deterministic_specialist=True,
        ),
        "setup_b_deepseek_gen": _run_8cell_sweep(
            ds_cal, ds_test,
            real_specialist_ok=None,
            real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=None,
            deterministic_specialist=False,
            n_seeds=5,
        ),
    }

    official_test_sub = _run_official_test_subgroup(q35_cal, q35_test, ds_ok_post, ds_ok_greedy)

    payload = {
        "schema_version": "contractnli_triage_eval_v1",
        "budget": snap,
        "offline_collection_tokens": offline_collection_tokens,
        "diagnosis": {
            "Qwen/Qwen3.5-35B-A3B": evaluate_diagnosis_metrics(q35_test),
            "deepseek-ai/DeepSeek-V3.2": evaluate_diagnosis_metrics(ds_test),
        },
        "post_ovr_f1": {
            "Qwen/Qwen3.5-35B-A3B": round((2 * sum(1 for r in q35_test if r["item"]["true_needs_expert"] and r["post_ovr_conf"])) / max(1, sum(1 for r in q35_test if r["item"]["true_needs_expert"]) + sum(1 for r in q35_test if r["post_ovr_conf"])), 3),
            "deepseek-ai/DeepSeek-V3.2": round((2 * sum(1 for r in ds_test if r["item"]["true_needs_expert"] and r["post_ovr_conf"])) / max(1, sum(1 for r in ds_test if r["item"]["true_needs_expert"]) + sum(1 for r in ds_test if r["post_ovr_conf"])), 3),
        },
        "post_missing_audit": {
            "Qwen/Qwen3.5-35B-A3B": _post_missing_metrics(q35_test),
            "deepseek-ai/DeepSeek-V3.2": _post_missing_metrics(ds_test),
        },
        "protocol_independent_clarify": proto_indep,
        "protocol_shared_handoff": proto_shared,
        "protocol_rework_charged": proto_rework,
        "setup_qwen35_to_real_ds": proto_indep,
        "setup_deepseek_generalist": res_ds_gen,
        "c_ask_sweep_8_cells": sweep_8,
        "official_test_subgroup": official_test_sub,
    }

    prefix = "dry_run_" if args.dry_run else ""
    out_json = RESULTS_DIR / f"{prefix}contractnli_triage_eval.json"
    out_md = RESULTS_DIR / f"{prefix}contractnli_triage_eval.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# `ContractNLI-Triage` Cross-Domain Legal Governance Evaluation (`N_cal=60, N_test=300`)",
        f"- Live Calls: `{snap['live_calls']}`, Cached Hits: `{snap['cached_hits']}`, Spent: `¥{snap['estimated_rmb']:.2f}`",
        f"- Offline cached collection across all `{len(q35_cal)+len(q35_test)}` items (`Qwen3.5` + `DeepSeek-V3.2`): `{offline_collection_tokens['total_cached_collection_tokens']:,}` tokens.",
        "",
        "## Diagnostic & `post_missing` Signal Audit (Zero Oracle Fallback)",
    ]
    for mid in ("Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V3.2"):
        dg = payload["diagnosis"][mid]
        pm = payload["post_missing_audit"][mid]
        pof1 = payload["post_ovr_f1"][mid]
        md.append(
            f"- **`{mid}`**: Miss-F1=`{dg['missing_f1']:.3f}`, Override-F1=`{dg['override_f1']:.3f}`, Post-Ovr-F1=`{pof1:.3f}`, "
            f"`post_missing` Agree=`{pm['agreement_pct']:.2f}%`, F1=`{pm['f1']:.3f}`, Unparsed Fallback=`{pm['unparsed_fallback_to_obs']}`."
        )

    sections = [
        ("## Setup A — Protocol I (`independent_clarify`, Deterministic Real `DeepSeek-V3.2` Specialist + 30 Permutations)", proto_indep, True),
        ("## Setup A — Protocol II (`shared_handoff`, Deterministic + 30 Permutations)", proto_shared, True),
        ("## Setup A — Protocol III (`rework_charged`, Deterministic + 30 Permutations)", proto_rework, True),
        ("## Setup B: Generalist `DeepSeek-V3.2` (5 Stochastic Seeds)", res_ds_gen, False),
    ]
    for title, sdata, is_det in sections:
        md.extend([
            "",
            title,
            "| Method | Cap=2, c=1.5 | Cap=2, c=3.0 | Cap=1/3, c=1.5 | Cap=1/3, c=3.0 | Tokens Cap=2 (Eager/Lazy/Spec/Total) |",
            "|:---|---:|---:|---:|---:|:---:|",
        ])
        for m in EVAL_METHODS:
            c1 = sdata["Cap=2, c=1.5"]["methods"][m]
            c2 = sdata["Cap=2, c=3.0"]["methods"][m]
            c3 = sdata["Cap=1/3, c=1.5"]["methods"][m]
            c4 = sdata["Cap=1/3, c=3.0"]["methods"][m]
            tok_str = (
                f"{c1['mean_generalist_tokens_eager']:.0f}/{c1['mean_generalist_tokens_lazy']:.0f}/"
                f"{c1['mean_specialist_tokens']:.0f}/{c1['mean_total_system_tokens']:.0f}"
            )
            md.append(
                f"| `{m}` | {c1['mean_utility']:.3f} ({c1['raw_answer_acc_pct']:.1f}%/{c1['scope_escalation_recall_pct']:.1f}%) | "
                f"{c2['mean_utility']:.3f} | {c3['mean_utility']:.3f} ({c3['raw_answer_acc_pct']:.1f}%/{c3['scope_escalation_recall_pct']:.1f}%) | "
                f"{c4['mean_utility']:.3f} | {tok_str} |"
            )
        md.append("")
        md.append("**Family A & Family B (`2C-Self` +MDP vs +Naor)**")
        for r_lbl, _, _, _, _ in regimes:
            fa = sdata[r_lbl]["family_a_primary"]
            fb = sdata[r_lbl]["family_b_mdp_vs_naor_2c_self"]
            md.append(
                f"- **{r_lbl} [Family A]**: vs `{sdata[r_lbl]['summary']['best_2c_shared_name']}` = {_fmt_ci_md(fa['vs_best_2c_shared'])}; "
                f"vs `Tri-VoI-L2D` = {_fmt_ci_md(fa['vs_tri_voi_l2d'])}"
            )
            md.append(
                f"- **{r_lbl} [Family B `2C-Self +MDP vs +Naor`]**: Tri-VoI {_fmt_ci_md(fb['tri_voi'])}; "
                f"CC {_fmt_ci_md(fb['cc'])}; JG {_fmt_ci_md(fb['jg'])}; ACL {_fmt_ci_md(fb['acl'])}"
            )
        if is_det:
            md.append("")
            md.append("**30 Stream-Order Permutations (`Cap=2, c=1.5` and `Cap=1/3, c=1.5`)**")
            md.append("| Regime | `Deploy-Self` | `CC+MDP (2C-S)` (MDP Wins/30) | `JG+MDP (2C-S)` (MDP Wins/30) | `ACL+MDP (2C-S)` (MDP Wins/30) |")
            md.append("|:---|:---|:---|:---|:---|")
            for r_lbl in ("Cap=2, c=1.5", "Cap=1/3, c=1.5"):
                pm = sdata[r_lbl]["order_permutations_30"]["methods"]
                ds_p = pm["Tri-VoI-MDP (Deploy-Self)"]
                cc_p = pm["Calibrated-Cascade+MDP (2C-Self)"]
                jg_p = pm["Joint-Greedy+MDP (2C-Self)"]
                ac_p = pm["ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"]
                md.append(
                    f"| {r_lbl} | {ds_p['mean']:.3f}±{ds_p['std']:.2f} `[{ds_p['p05_p95'][0]:.3f},{ds_p['p05_p95'][1]:.3f}]` | "
                    f"{cc_p['mean']:.3f}±{cc_p['std']:.2f} ({cc_p['mdp_wins_of_30']}/30) | "
                    f"{jg_p['mean']:.3f}±{jg_p['std']:.2f} ({jg_p['mdp_wins_of_30']}/30) | "
                    f"{ac_p['mean']:.3f}±{ac_p['std']:.2f} ({ac_p['mdp_wins_of_30']}/30) |"
                )

    md.extend(["", "## 8-Cell `c_ask` Sweep Frontier (`c_ask in {0.5, 1.5, 3.0, 4.5}` x `{Cap=2, Cap=1/3}`)"])
    for s_key, s_lbl in (
        ("setup_a_protocol_i", "Setup A Protocol I"),
        ("setup_a_protocol_ii", "Setup A Protocol II"),
        ("setup_a_protocol_iii", "Setup A Protocol III"),
        ("setup_b_deepseek_gen", "Setup B DeepSeek-V3.2"),
    ):
        sw = sweep_8[s_key]
        md.extend([
            f"### {s_lbl} (`Deploy-Self` vs `KL-PBD+ (Warm, 2C)` = {sw['deploy_self_beats_or_ties_kl2c_of_8']}/8)",
            "| Method | Mean Util | Wins/8 | Mean Regret | Worst Regret | Worst Cell |",
            "|:---|---:|---:|---:|---:|:---|",
        ])
        for m_lbl, _ in SWEEP_MDP_4:
            st = sw["mdp4_summary"][m_lbl]
            md.append(
                f"| `{m_lbl}` | {st['mean_util']:.3f} | {st['wins']}/8 | {st['mean_regret']:.3f} | {st['worst_regret']:.3f} | {st['worst_regret_cell']} |"
            )

    md.extend(["", f"## Official ContractNLI `test` Subgroup (`N={official_test_sub['n_items']}`)"])
    for proto_lbl in ("independent_clarify", "rework_charged"):
        md.append(f"### Subgroup Protocol `{proto_lbl}`")
        md.append("| Method | Cap=2, c=1.5 | Cap=1/3, c=1.5 |")
        md.append("|:---|---:|---:|")
        po = official_test_sub["protocols"][proto_lbl]
        for m in po["Cap=2, c=1.5"]:
            md.append(f"| `{m}` | {po['Cap=2, c=1.5'][m]:.3f} | {po['Cap=1/3, c=1.5'][m]:.3f} |")

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved {out_json} and {out_md} | live={snap['live_calls']} Spent RMB {snap['estimated_rmb']:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ContractNLI-Triage Pilot & Full Cross-Domain Evaluation")
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-budget-rmb", type=float, default=0.01)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "pilot":
        run_pilot(args)
    else:
        run_full(args)


if __name__ == "__main__":
    main()
