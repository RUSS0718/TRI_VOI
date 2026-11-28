import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from controller import HeldOutCalibrator, build_real_specialist_token_maps, evaluate_diagnosis_metrics, simulate_stream
from llm_client import RESULTS_DIR
from mediq_test_disjoint import load_mediq_test_disjoint_dataset
from overnight.overnight_lib import BudgetTracker
from run_all import block_paired_bootstrap, holm_bonferroni
from run_attribution_and_dedup_audit import _post_missing_metrics
from run_v2_and_public_tri import probe_dataset_profiled


EVAL_METHODS = [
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

# Pre-defined fixed multiple-comparison families (strictly zero post-hoc family-size selection)
FAMILY_A_NAME = "family_a_regime_primary"
FAMILY_A_SIZE = 3
FAMILY_B_NAME = "family_b_mdp_vs_naor_2c_self"
FAMILY_B_SIZE = 4
FAMILY_C_NAME = "family_c_global_setup"

PERM_METHODS = [
    "KL-PBD+ (Warm)",
    "KL-PBD+ (Warm, 2C)",
    "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
    "Joint-Greedy+MDP (2C-Self)",
    "Calibrated-Cascade+MDP (2C-Self)",
    "Tri-VoI-L2D (2C-Self)",
    "Tri-VoI-MDP (Deploy-Self)",
]


def _make_stat_entry(
    ours_vec: np.ndarray,
    base_vec: np.ndarray,
    *,
    comparison_label: str,
    family_name: str,
    family_size: int,
    block_size: int = 6,
    n_boot: int = 3000,
    seed: int = 2029,
) -> Dict[str, Any]:
    bp = block_paired_bootstrap(ours_vec, base_vec, block_size=block_size, n_boot=n_boot, seed=seed)
    return {
        "comparison": comparison_label,
        "delta_mean": round(float(np.mean(ours_vec - base_vec)), 3),
        "ci95": [round(float(bp["ci95"][0]), 3), round(float(bp["ci95"][1]), 3)],
        "raw_p": float(bp["boot_p"]),
        "holm_p": float(bp["boot_p"]),  # filled cleanly per family below
        "family_name": family_name,
        "family_size": family_size,
        "global_family_name": FAMILY_C_NAME,
        "global_family_size": 0,  # filled after collecting all regimes in setup
        "global_holm_p": float(bp["boot_p"]),
        "block_size": block_size,
        "n_boot": n_boot,
    }


def _eval_setup(
    cal_p: List[Dict[str, Any]],
    test_p: List[Dict[str, Any]],
    regimes: List[tuple],
    *,
    real_specialist_ok: Optional[Dict[str, bool]] = None,
    real_specialist_protocol: str = "independent_clarify",
    real_specialist_ok_unclarified: Optional[Dict[str, bool]] = None,
    real_specialist_tokens: Optional[Dict[str, int]] = None,
    real_specialist_tokens_unclarified: Optional[Dict[str, int]] = None,
    deterministic_specialist: bool = False,
    n_seeds: int = 5,
    n_permutations: int = 0,
) -> Dict[str, Any]:
    eff_seeds = 1 if deterministic_specialist else max(1, int(n_seeds))
    calib = HeldOutCalibrator(cal_p, stratify_post_clear=False)
    out: Dict[str, Any] = {
        "_meta": {
            "deterministic_specialist": bool(deterministic_specialist),
            "specialist_stochastic": not bool(deterministic_specialist),
            "n_seeds": eff_seeds,
            "specialist_protocol": real_specialist_protocol if real_specialist_ok is not None else "synthetic_drift",
            "n_permutations": int(n_permutations),
        }
    }

    global_raw_p: Dict[str, float] = {}
    global_refs: Dict[str, Dict[str, Any]] = {}

    for r_lbl, cap, di, c_ask, c_def in regimes:
        raw: Dict[str, List[Dict[str, Any]]] = {m: [] for m in EVAL_METHODS}
        for s in range(eff_seeds):
            for m in EVAL_METHODS:
                raw[m].append(
                    simulate_stream(
                        m,
                        test_p,
                        calib,
                        capacity=cap,
                        drain_interval=di,
                        drift_mode="sudden",
                        c_ask=c_ask,
                        c_defer_base=c_def,
                        seed=s,
                        cal_probed=cal_p,
                        real_specialist_ok=real_specialist_ok,
                        real_specialist_protocol=real_specialist_protocol,
                        real_specialist_ok_unclarified=real_specialist_ok_unclarified,
                        real_specialist_tokens=real_specialist_tokens,
                        real_specialist_tokens_unclarified=real_specialist_tokens_unclarified,
                    )
                )
        rows: Dict[str, Any] = {}
        util_vecs: Dict[str, np.ndarray] = {}
        for m in EVAL_METHODS:
            rs = raw[m]
            scope_vals = [r["scope_escalation_recall_pct"] for r in rs if r["scope_escalation_recall_pct"] is not None]
            util_vecs[m] = np.mean([r["per_item_utils"] for r in rs], axis=0)
            rows[m] = {
                "mean_utility": round(float(np.mean([r["mean_utility"] for r in rs])), 3),
                "acc_pct": round(float(np.mean([r["acc_pct"] for r in rs])), 2),
                "raw_answer_acc_pct": round(float(np.mean([r["raw_answer_acc_pct"] for r in rs])), 2),
                "scope_escalation_recall_pct": round(float(np.mean(scope_vals)), 2) if scope_vals else None,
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

        best_2c_shared = max(
            ["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"],
            key=lambda mk: rows[mk]["mean_utility"],
        )
        best_2c_own = max(
            ["Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"],
            key=lambda mk: rows[mk]["mean_utility"],
        )

        # Family A: 3 primary regime tests
        ds_vec = util_vecs["Tri-VoI-MDP (Deploy-Self)"]
        fam_a_tests = {
            "vs_best_2c_shared": _make_stat_entry(
                ds_vec, util_vecs[best_2c_shared],
                comparison_label=f"Tri-VoI-MDP (Deploy-Self) vs {best_2c_shared}",
                family_name=FAMILY_A_NAME, family_size=FAMILY_A_SIZE,
            ),
            "vs_best_2c_own": _make_stat_entry(
                ds_vec, util_vecs[best_2c_own],
                comparison_label=f"Tri-VoI-MDP (Deploy-Self) vs {best_2c_own}",
                family_name=FAMILY_A_NAME, family_size=FAMILY_A_SIZE,
            ),
            "vs_tri_voi_l2d": _make_stat_entry(
                ds_vec, util_vecs["Tri-VoI-L2D"],
                comparison_label="Tri-VoI-MDP (Deploy-Self) vs Tri-VoI-L2D",
                family_name=FAMILY_A_NAME, family_size=FAMILY_A_SIZE,
            ),
        }
        adj_a = holm_bonferroni({k: v["raw_p"] for k, v in fam_a_tests.items()})
        for k, v in fam_a_tests.items():
            v["holm_p"] = adj_a[k]
            gk = f"{r_lbl}::A::{k}"
            global_raw_p[gk] = v["raw_p"]
            global_refs[gk] = v

        # Family B: 4 matched single-factor 2C-Self (+MDP vs +Naor) tests per regime
        fam_b_pairs = [
            ("tri_voi", "Tri-VoI-MDP (Deploy-Self)", "Tri-VoI-L2D (2C-Self)"),
            ("cc", "Calibrated-Cascade+MDP (2C-Self)", "Calibrated-Cascade+Naor (2C-Self)"),
            ("jg", "Joint-Greedy+MDP (2C-Self)", "Joint-Greedy+Naor (2C-Self)"),
            ("acl", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)"),
        ]
        fam_b_tests: Dict[str, Dict[str, Any]] = {}
        for fkey, mdp_m, naor_m in fam_b_pairs:
            fam_b_tests[fkey] = _make_stat_entry(
                util_vecs[mdp_m], util_vecs[naor_m],
                comparison_label=f"{mdp_m} vs {naor_m}",
                family_name=FAMILY_B_NAME, family_size=FAMILY_B_SIZE,
            )
        adj_b = holm_bonferroni({k: v["raw_p"] for k, v in fam_b_tests.items()})
        for k, v in fam_b_tests.items():
            v["holm_p"] = adj_b[k]
            gk = f"{r_lbl}::B::{k}"
            global_raw_p[gk] = v["raw_p"]
            global_refs[gk] = v

        # Optional 30 arrival-order stream permutations (critical for deterministic Setup A)
        perm_summary: Optional[Dict[str, Any]] = None
        if n_permutations > 0:
            perm_vals: Dict[str, List[float]] = {m: [] for m in PERM_METHODS}
            for p_idx in range(n_permutations):
                shuffled = list(test_p)
                random.Random(9100 + p_idx).shuffle(shuffled)
                for m in PERM_METHODS:
                    r_perm = simulate_stream(
                        m,
                        shuffled,
                        calib,
                        capacity=cap,
                        drain_interval=di,
                        drift_mode="sudden",
                        c_ask=c_ask,
                        c_defer_base=c_def,
                        seed=0 if deterministic_specialist else (p_idx % eff_seeds),
                        cal_probed=cal_p,
                        real_specialist_ok=real_specialist_ok,
                        real_specialist_protocol=real_specialist_protocol,
                        real_specialist_ok_unclarified=real_specialist_ok_unclarified,
                    )
                    perm_vals[m].append(float(r_perm["mean_utility"]))
            ds_arr = np.asarray(perm_vals["Tri-VoI-MDP (Deploy-Self)"], dtype=float)
            per_m_perm: Dict[str, Any] = {}
            for m in PERM_METHODS:
                arr = np.asarray(perm_vals[m], dtype=float)
                p05, p95 = np.percentile(arr, [5.0, 95.0])
                per_m_perm[m] = {
                    "mean": round(float(np.mean(arr)), 3),
                    "std": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0.0,
                    "p05_p95": [round(float(p05), 3), round(float(p95), 3)],
                    "mdp_wins_of_30": int(np.sum(ds_arr > arr + 1e-4)),
                    "mdp_ties_of_30": int(np.sum(np.abs(ds_arr - arr) <= 1e-4)),
                }
            perm_summary = {"n_permutations": n_permutations, "methods": per_m_perm}

        regime_obj: Dict[str, Any] = {
            "deterministic_specialist": bool(deterministic_specialist),
            "specialist_protocol": real_specialist_protocol if real_specialist_ok is not None else "synthetic_drift",
            "n_seeds": eff_seeds,
            "methods": rows,
            "family_a_primary": fam_a_tests,
            "family_b_mdp_vs_naor_2c_self": fam_b_tests,
            "summary": {
                "best_2c_shared_name": best_2c_shared,
                "deploy_self_vs_best_2c_shared": fam_a_tests["vs_best_2c_shared"]["delta_mean"],
                "boot_p_vs_best_2c_shared": fam_a_tests["vs_best_2c_shared"]["raw_p"],
                "holm_p_vs_best_2c_shared": fam_a_tests["vs_best_2c_shared"]["holm_p"],
                "ci95_vs_best_2c_shared": fam_a_tests["vs_best_2c_shared"]["ci95"],
                "best_2c_own_name": best_2c_own,
                "deploy_self_vs_best_2c_own": fam_a_tests["vs_best_2c_own"]["delta_mean"],
                "boot_p_vs_best_2c_own": fam_a_tests["vs_best_2c_own"]["raw_p"],
                "holm_p_vs_best_2c_own": fam_a_tests["vs_best_2c_own"]["holm_p"],
                "ci95_vs_best_2c_own": fam_a_tests["vs_best_2c_own"]["ci95"],
                "deploy_self_vs_l2d": fam_a_tests["vs_tri_voi_l2d"]["delta_mean"],
                "boot_p_vs_l2d": fam_a_tests["vs_tri_voi_l2d"]["raw_p"],
                "holm_p_vs_l2d": fam_a_tests["vs_tri_voi_l2d"]["holm_p"],
                "ci95_vs_l2d": fam_a_tests["vs_tri_voi_l2d"]["ci95"],
            },
        }
        if perm_summary is not None:
            regime_obj["order_permutations_30"] = perm_summary
        out[r_lbl] = regime_obj

    # Family C global Holm correction across all tests in setup
    adj_global = holm_bonferroni(global_raw_p)
    g_size = len(global_raw_p)
    for gk, ref in global_refs.items():
        ref["global_family_size"] = g_size
        ref["global_holm_p"] = adj_global[gk]

    return out


def _fmt_ci_md(stat_obj: Dict[str, Any]) -> str:
    lo, hi = stat_obj["ci95"]
    return (
        f"{stat_obj['delta_mean']:+.3f} `[{lo:+.3f}, {hi:+.3f}]` "
        f"(raw=`{stat_obj['raw_p']:.4f}`, holm=`{stat_obj['holm_p']:.4f}`, glob=`{stat_obj['global_holm_p']:.4f}`)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-Registered Organ-System-Disjoint MediQ-Test Blind Evaluation")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-budget-rmb", type=float, default=0.01)
    args = parser.parse_args()

    if not args.dry_run and float(args.max_budget_rmb) <= 0.05:
        import tempfile
        budget_path = Path(tempfile.gettempdir()) / "mediq_test_disjoint_offline_budget_state.json"
    else:
        budget_path = RESULTS_DIR / ("dry_run_mediq_test_disjoint_budget.json" if args.dry_run else "mediq_test_disjoint_budget_state.json")
    if budget_path.exists():
        budget_path.unlink()
    tracker = BudgetTracker(max_budget_rmb=args.max_budget_rmb, state_path=budget_path)

    cal_items, test_items = load_mediq_test_disjoint_dataset()

    q35_cal = probe_dataset_profiled(cal_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=args.dry_run, workers=args.workers, label="mtd_q35_cal")
    q35_test = probe_dataset_profiled(test_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=args.dry_run, workers=args.workers, label="mtd_q35_test")

    ds_cal = probe_dataset_profiled(cal_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=args.dry_run, workers=args.workers, label="mtd_ds_cal")
    ds_test = probe_dataset_profiled(test_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=args.dry_run, workers=args.workers, label="mtd_ds_test")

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

    snap = tracker.snapshot()
    if not args.dry_run:
        assert snap["live_calls"] == 0, f"Unexpected live API call! {snap}"

    payload = {
        "schema_version": "mediq_test_disjoint_eval_v2",
        "budget": snap,
        "offline_collection_tokens": offline_collection_tokens,
        "multiple_comparison_families": {
            "family_a": {"name": FAMILY_A_NAME, "size": FAMILY_A_SIZE, "description": "Primary comparisons per regime (Deploy-Self vs Best 2C Shared, Best 2C Own, Tri-VoI-L2D)"},
            "family_b": {"name": FAMILY_B_NAME, "size": FAMILY_B_SIZE, "description": "Matched single-factor 2C-Self (+MDP vs +Naor) across 4 policy families per regime"},
            "family_c": {"name": FAMILY_C_NAME, "size": 28, "description": "Global family across all 4 regimes x (3 + 4) tests per setup/protocol"},
        },
        "diagnosis": {
            "Qwen/Qwen3.5-35B-A3B": evaluate_diagnosis_metrics(q35_test),
            "deepseek-ai/DeepSeek-V3.2": evaluate_diagnosis_metrics(ds_test),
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
    }

    prefix = "dry_run_" if args.dry_run else ""
    out_json = RESULTS_DIR / f"{prefix}mediq_test_disjoint_eval.json"
    out_md = RESULTS_DIR / f"{prefix}mediq_test_disjoint_eval.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Pre-Registered Organ-System-Disjoint `MediQ-Test-Disjoint` Blind Evaluation (`N_cal=60, N_test=180`)",
        f"- Live Calls: `{snap['live_calls']}`, Cached Hits: `{snap['cached_hits']}`, Spent: `¥{snap['estimated_rmb']:.2f}`",
        f"- **Token Accounting Scope**: Per-item columns report **cached-replay marginal inference tokens** (`Gen Eager / Gen Lazy / Real Specialist / Total System = Gen Eager + Spec`). Offline benchmark collection across all `{len(q35_cal)+len(q35_test)}` items (`Qwen3.5` + `DeepSeek-V3.2` full probes) consumed `{offline_collection_tokens['total_cached_collection_tokens']:,}` total cached tokens.",
        "",
        "## Diagnostic & `post_missing` Signal Audit (Zero Oracle Fallback)",
    ]
    for mid in ("Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V3.2"):
        dg = payload["diagnosis"][mid]
        pm = payload["post_missing_audit"][mid]
        md.append(
            f"- **`{mid}`**: Miss-F1=`{dg['missing_f1']:.3f}`, Override-F1=`{dg['override_f1']:.3f}`, "
            f"`post_missing` Agree=`{pm['agreement_pct']:.2f}%`, F1=`{pm['f1']:.3f}`, Unparsed Fallback=`{pm['unparsed_fallback_to_obs']}`."
        )

    sections = [
        ("## Setup A — Protocol I (`independent_clarify`, Deterministic Real `DeepSeek-V3.2` Specialist + 30 Stream-Order Permutations)", proto_indep, True),
        ("## Setup A — Protocol II (`shared_handoff`, Specialist Sees `greedy_ans` Without Prior `ASK`, Deterministic + 30 Permutations)", proto_shared, True),
        ("## Setup A — Protocol III (`rework_charged`, Unclarified Underspecified Deferral Pays Rework Cost `c_ask`, Deterministic + 30 Permutations)", proto_rework, True),
        ("## Setup B: Cross-Group Generalist (`DeepSeek-V3.2`, 5 Stochastic Seeds)", res_ds_gen, False),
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
        md.append("**Family A (size=3/regime, block=6, n_boot=3000) & Family B (`2C-Self` +MDP vs +Naor, size=4/regime; Global size=28)**")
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
            md.append("| Regime | `Deploy-Self` (mean±sd [p5,p95]) | `CC+MDP (2C-S)` (MDP Wins/30) | `JG+MDP (2C-S)` (MDP Wins/30) | `ACL+MDP (2C-S)` (MDP Wins/30) |")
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

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved {out_json} and {out_md} | live={snap['live_calls']} Spent RMB {snap['estimated_rmb']:.2f}")


if __name__ == "__main__":
    main()
