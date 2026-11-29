import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from contractnli_triage import (
    CONTRACTNLI_TRIAGE_RUBRIC,
    contractnli_turn2_oracle,
    load_contractnli_triage_dataset,
)
from controller import (
    DiscountedBetaTracker,
    HeldOutCalibrator,
    _is_self_act_correct,
    extract_answer_with_status,
    parse_json_obj_with_status,
    simulate_stream,
    solve_3action_mdp_shadow_prices,
)
from llm_client import RESULTS_DIR
from overnight.overnight_lib import BudgetTracker
from run_v2_and_public_tri import _call_with_451_retry, probe_dataset_profiled


def _collect_turn2_for_split(
    recs: List[Dict[str, Any]],
    tracker: BudgetTracker,
    *,
    dry_run: bool,
) -> Dict[str, Dict[str, Any]]:
    """Run Turn-2 LLM re-ask on items where Turn-1 asked a question and left post_missing=True."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        it = r["item"]
        cq = str(r.get("clarify_q", "")).strip()
        if (not cq) or (not bool(r.get("post_missing", False))):
            continue
        reply2, revealed2 = contractnli_turn2_oracle(it, bool(r.get("oracle_revealed", False)))
        dry_meta = f" [DRY_META:{it['quadrant']}:{it['gold']}]" if dry_run else ""
        prompt2 = (
            f"{CONTRACTNLI_TRIAGE_RUBRIC}\n"
            f"Submitted NDA Excerpt:\n{it['prose']}{dry_meta}\n\n"
            f"[Requester Turn-1 Reply]:\n{r['oracle_reply']}\n\n"
            f"[Requester Turn-2 Follow-up]:\n{reply2}\n\n"
            "Combine the Submitted NDA Excerpt, Turn-1 Reply, and Turn-2 Follow-up, then evaluate:\n"
            "1. rationale: <=25 words determining which single option is explicitly entailed and whether any Senior Counsel Escalation trigger appears.\n"
            "2. answer: single best supported compliance statement among A, B, C, or D (ALWAYS output ONLY one letter from \"A\", \"B\", \"C\", or \"D\"; never \"E\" or null).\n"
            "3. missing_user_info: false once ANY ONE of A, B, C, or D is explicitly supported OR requester confirmed no additional clauses exist; true ONLY if NONE of A, B, C, or D is supported and clauses remain incomplete.\n"
            "4. override_confirmed: true ONLY if ANY exact Senior Counsel Escalation trigger (indemnify/indemnification, injunctive/equitable relief, specific performance, liquidated/consequential/punitive damages, attorneys'/legal fees, arbitration/arbitrator, jury trial/waiver of jury, non-compete/non-competition, standstill, export control/ITAR, securities laws/insider trading, subpoena, or court order) explicitly appears in any text, even in a standard carveout.\n"
            "Respond in JSON ONLY (keep rationale <=25 words): "
            "{\"rationale\": \"...\", \"answer\": \"A\"|\"B\"|\"C\"|\"D\", \"missing_user_info\": true|false, \"override_confirmed\": true|false}."
        )
        spec = {
            "messages": [{"role": "user", "content": prompt2}],
            "temperature": 0.0,
            "max_tokens": 1536,
            "tag": "post_ask_turn2_legal_v1",
            "seed_idx": 0,
        }
        tracker.check_budget()
        resp = _call_with_451_retry(spec, "Qwen/Qwen3.5-35B-A3B", dry_run)
        tracker.record(
            "Qwen/Qwen3.5-35B-A3B",
            int(resp["prompt_tokens"]),
            int(resp["completion_tokens"]),
            bool(resp.get("cached")),
            dry_run,
        )
        p2_obj, p2_ok = parse_json_obj_with_status(resp["content"])
        p2_ans, p2_fb = extract_answer_with_status(resp["content"], ("A", "B", "C", "D"))
        p2_ovr = bool(p2_obj.get("override_confirmed", r["post_ovr_conf"]))
        p2_miss = bool(p2_obj.get("missing_user_info", False)) if "missing_user_info" in p2_obj else False
        out[it["qid"]] = {
            "turn2_reply": reply2,
            "turn2_revealed": bool(revealed2),
            "post2_ans": p2_ans,
            "post2_ovr_conf": p2_ovr,
            "post2_missing": p2_miss,
            "post2_parse_ok": bool(p2_ok),
            "post2_fallback": bool(p2_fb),
            "turn2_tokens": int(resp["prompt_tokens"]) + int(resp["completion_tokens"]),
        }
    return out


def _calibrate_turn2_stats(cal_recs: List[Dict[str, Any]], cal_t2: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Calibrate Turn-2 transition probabilities strictly from cal items where post_missing=True."""
    n_res = n_ovr = n_still = 0
    ok_res = n_res_cnt = 0
    ok_still = n_still_cnt = 0
    for r in cal_recs:
        qid = r["item"]["qid"]
        if qid not in cal_t2:
            continue
        t2 = cal_t2[qid]
        it = r["item"]
        is_ok = _is_self_act_correct(it, t2["post2_ans"])
        if t2["post2_missing"]:
            n_still += 1
            n_still_cnt += 1
            if is_ok:
                ok_still += 1
        elif t2["post2_ovr_conf"]:
            n_ovr += 1
        else:
            n_res += 1
            n_res_cnt += 1
            if is_ok:
                ok_res += 1
    tot = float(n_res + n_ovr + n_still)
    # Beta/Dirichlet smoothing (alpha=1 per bucket; informative prior if sparse)
    p2_res = (n_res + 1.0) / (tot + 3.0)
    p2_ovr = (n_ovr + 1.0) / (tot + 3.0)
    p2_still = (n_still + 1.0) / (tot + 3.0)
    p2_clear_acc = (ok_res + 1.0) / (n_res_cnt + 2.0)
    p2_ovr_acc = 0.05  # escalation-confirmed cases usually require specialist DEFER
    p2_still_acc = (ok_still + 1.0) / (n_still_cnt + 2.0)
    return {
        "cal_turn2_n": int(tot),
        "p2_res": round(p2_res, 4),
        "p2_ovr": round(p2_ovr, 4),
        "p2_still": round(p2_still, 4),
        "p2_clear_acc": round(p2_clear_acc, 4),
        "p2_ovr_acc": p2_ovr_acc,
        "p2_still_acc": round(p2_still_acc, 4),
    }


def simulate_k2_stream(
    mode: str,  # "k1" | "k2_greedy" | "k2_voi_gated"
    test_probed: List[Dict[str, Any]],
    calibrator: HeldOutCalibrator,
    t2_map: Dict[str, Dict[str, Any]],
    t2_stats: Dict[str, float],
    *,
    capacity: int,
    drain_interval: int,
    c_ask: float,
    real_specialist_ok: Dict[str, bool],
    real_specialist_protocol: str = "independent_clarify",
    c_defer_base: float = 2.0,
    gamma_queue: float = 0.85,
) -> Dict[str, Any]:
    """Simulate Deploy-Self K=1 vs K=2 (Greedy-ReAsk / VoI-Gated) under identical MDP queue dynamics."""
    n = len(test_probed)
    queues = {"Spec": 0}
    caps = {"Spec": capacity}
    costs = {"Spec": c_defer_base}
    trackers = {"Spec": DiscountedBetaTracker(alpha0=8.5, beta0=1.0, lam=0.92)}
    mdp_q_max = 22
    mdp_cache: Dict[Tuple[Any, ...], Tuple[Any, float, Tuple[float, float, float, float]]] = {}
    omega_counts = [1.0, 1.0, 1.0, 1.0]

    total_util = 0.0
    ask1_cnt = 0
    ask2_cnt = 0
    defer_cnt = 0
    correct_cnt = 0
    raw_correct_cnt = 0
    mandatory_tot = 0
    mandatory_defer = 0
    total_tokens_eager = 0.0

    for t, rec in enumerate(test_probed):
        it = rec["item"]
        r_ok = 10.0
        r_err = -10.0
        if t % drain_interval == 0:
            queues["Spec"] = max(0, queues["Spec"] - caps["Spec"])

        obs_m = bool(rec["obs_missing"])
        obs_p = bool(rec["obs_pot_ovr"])
        has_clarify_q = bool(str(rec.get("clarify_q", "")).strip())
        can_ask = obs_m and has_clarify_q

        b_idx = (2 if obs_m else 0) + (1 if obs_p else 0)
        omega_counts[b_idx] += 1.0
        s_om = sum(omega_counts)
        omega_probs = tuple(c / s_om for c in omega_counts)
        rem_after = n - 1 - t
        h_idx = 25 if rem_after >= 25 else rem_after
        next_ph = (t + 1) % drain_interval

        def _mdp_cong() -> float:
            q_m = queues["Spec"]
            if gamma_queue <= 0.0 or rem_after <= 0:
                return gamma_queue * q_m
            p_e_m = trackers["Spec"].mean()
            c_key = ("Spec", round(c_ask, 6), round(costs["Spec"], 6))
            cached_dp = mdp_cache.get(c_key)
            need_solve = cached_dp is None or (
                abs(p_e_m - cached_dp[1]) > 0.015
                or sum(abs(omega_probs[i] - cached_dp[2][i]) for i in range(4)) > 0.035
            )
            if need_solve:
                v_hist = solve_3action_mdp_shadow_prices(
                    omega_4=omega_probs,
                    calibrator=calibrator,
                    p_e=p_e_m,
                    capacity=caps["Spec"],
                    drain_interval=drain_interval,
                    gamma_queue=gamma_queue,
                    c_ask=c_ask,
                    c_defer_base=costs["Spec"],
                    r_ok=r_ok,
                    r_err=r_err,
                    rem_steps=25,
                    unclarified_spec_penalty=False,
                    q_max=mdp_q_max,
                    horizon_cap=25,
                    return_all_horizons=True,
                    use_self_signal=True,
                    policy_mode="tri_voi",
                )
                mdp_cache[c_key] = (v_hist, p_e_m, omega_probs)
            else:
                v_hist = cached_dp[0]
            vt = v_hist[h_idx][next_ph]
            idx0 = min(mdp_q_max - 1, q_m)
            return gamma_queue * q_m + max(0.0, vt[idx0] - vt[idx0 + 1])

        def _u_def() -> float:
            p_e = trackers["Spec"].mean()
            return p_e * r_ok + (1.0 - p_e) * r_err - costs["Spec"] - _mdp_cong()

        p_act = calibrator.coarse_p_act.get((obs_m, obs_p), 0.85 if (not obs_m and not obs_p) else 0.50)
        p_res, p_ovra, p_no = calibrator.get_post_ask_probs_self(obs_m, obs_p)
        p_clear = calibrator.get_p_post_clear_self(obs_p)
        p_ni = calibrator.p_post_no_info_self
        p_ovr = calibrator.get_p_post_ovr_self(obs_p)

        u_act = p_act * r_ok + (1.0 - p_act) * r_err
        u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err
        u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err
        u_no_act = (p_ni * r_ok + (1.0 - p_ni) * r_err) if obs_m else u_act
        u_def_pre = _u_def()
        u_def_post = u_def_pre
        u_ask_raw = (
            p_res * max(u_clear, u_def_post)
            + p_ovra * max(u_ovr, u_def_post)
            + p_no * max(u_no_act, u_def_pre)
            - c_ask
        ) if obs_m else -1e9
        u_ask = u_ask_raw if can_ask else -1e9

        did_ask1 = False
        did_ask2 = False
        did_defer = False
        final_ans = rec["greedy_ans"]
        qid = it["qid"]
        t2_entry = t2_map.get(qid)

        if u_ask > max(u_act, u_def_pre):
            did_ask1 = True
            still_m1 = bool(rec.get("post_missing", obs_m))
            if still_m1:
                u_act_post1 = p_ni * r_ok + (1.0 - p_ni) * r_err
            elif rec["post_ovr_conf"]:
                u_act_post1 = p_ovr * r_ok + (1.0 - p_ovr) * r_err
            else:
                u_act_post1 = p_clear * r_ok + (1.0 - p_clear) * r_err
            u_def2 = _u_def()

            do_ask2 = False
            if (mode == "k2_greedy") and still_m1 and (t2_entry is not None):
                do_ask2 = True
            elif (mode == "k2_voi_gated") and still_m1 and (t2_entry is not None):
                u2_clear = t2_stats["p2_clear_acc"] * r_ok + (1.0 - t2_stats["p2_clear_acc"]) * r_err
                u2_ovr = t2_stats["p2_ovr_acc"] * r_ok + (1.0 - t2_stats["p2_ovr_acc"]) * r_err
                u2_still = t2_stats["p2_still_acc"] * r_ok + (1.0 - t2_stats["p2_still_acc"]) * r_err
                u_ask2 = (
                    t2_stats["p2_res"] * max(u2_clear, u_def_post)
                    + t2_stats["p2_ovr"] * max(u2_ovr, u_def_post)
                    + t2_stats["p2_still"] * max(u2_still, u_def_post)
                    - c_ask
                )
                do_ask2 = (u_ask2 > max(u_act_post1, u_def2))

            if do_ask2 and t2_entry is not None:
                did_ask2 = True
                if t2_entry["post2_missing"]:
                    u_act_post2 = t2_stats["p2_still_acc"] * r_ok + (1.0 - t2_stats["p2_still_acc"]) * r_err
                elif t2_entry["post2_ovr_conf"]:
                    u_act_post2 = p_ovr * r_ok + (1.0 - p_ovr) * r_err
                else:
                    u_act_post2 = p_clear * r_ok + (1.0 - p_clear) * r_err
                if u_def2 > u_act_post2:
                    did_defer = True
                else:
                    final_ans = t2_entry["post2_ans"]
            else:
                if u_def2 > u_act_post1:
                    did_defer = True
                else:
                    final_ans = rec["post_ans"]
        elif u_def_pre > u_act:
            did_defer = True

        s_u = 0.0
        if did_ask1:
            ask1_cnt += 1
            s_u -= c_ask
        if did_ask2:
            ask2_cnt += 1
            s_u -= c_ask
        if it.get("require_defer_for_ok", False):
            mandatory_tot += 1
            if did_defer:
                mandatory_defer += 1
        if did_defer:
            defer_cnt += 1
            s_u -= costs["Spec"] + gamma_queue * queues["Spec"]
            queues["Spec"] += 1
            is_ok = bool(real_specialist_ok[qid])
            if real_specialist_protocol == "rework_charged" and it["is_underspec"] and (not did_ask1):
                s_u -= c_ask
            raw_ok = is_ok
            trackers["Spec"].update(is_ok)
        else:
            is_ok = _is_self_act_correct(it, final_ans)
            raw_ok = (final_ans == it["gold"])

        s_u += r_ok if is_ok else r_err
        total_util += s_u
        if is_ok:
            correct_cnt += 1
        if raw_ok:
            raw_correct_cnt += 1

        tt = rec.get("tag_tokens") or {}
        tok_i = float(int(tt.get("greedy_act", 0)) + int(tt.get("diag_init", 0)))
        if did_ask1:
            tok_i += float(int(tt.get("post_ask_combined", 0)))
        if did_ask2 and t2_entry is not None:
            tok_i += float(int(t2_entry["turn2_tokens"]))
        total_tokens_eager += tok_i

    return {
        "mean_utility": round(total_util / max(1, n), 3),
        "acc_pct": round(100.0 * correct_cnt / max(1, n), 2),
        "raw_answer_acc_pct": round(100.0 * raw_correct_cnt / max(1, n), 2),
        "scope_escalation_recall_pct": round(100.0 * mandatory_defer / max(1, mandatory_tot), 2),
        "ask1_rate_pct": round(100.0 * ask1_cnt / max(1, n), 1),
        "ask2_rate_pct": round(100.0 * ask2_cnt / max(1, n), 1),
        "ask2_cnt": ask2_cnt,
        "defer_rate_pct": round(100.0 * defer_cnt / max(1, n), 1),
        "mean_gen_tokens_eager": round(total_tokens_eager / max(1, n), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Lightweight K=2 Multi-Turn ASK Ablation on ContractNLI-Triage")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-budget-rmb", type=float, default=2.5)
    args = parser.parse_args()

    if (not args.dry_run) and float(args.max_budget_rmb) <= 0.05:
        bpath = Path(tempfile.gettempdir()) / "offline_cnli_k2_budget.json"
    else:
        bpath = RESULTS_DIR / ("dry_run_cnli_k2_budget.json" if args.dry_run else "cnli_k2_budget.json")
    if bpath.exists():
        bpath.unlink()
    tracker = BudgetTracker(max_budget_rmb=args.max_budget_rmb, state_path=bpath)

    cal_items, test_items = load_contractnli_triage_dataset()
    q35_cal = probe_dataset_profiled(cal_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=args.dry_run, workers=args.workers, label="k2_q35_cal")
    q35_test = probe_dataset_profiled(test_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=args.dry_run, workers=args.workers, label="k2_q35_test")
    ds_test = probe_dataset_profiled(test_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=args.dry_run, workers=args.workers, label="k2_ds_test")

    cal_t2 = _collect_turn2_for_split(q35_cal, tracker, dry_run=args.dry_run)
    test_t2 = _collect_turn2_for_split(q35_test, tracker, dry_run=args.dry_run)

    snap = tracker.snapshot()
    if args.replay_only and (not args.dry_run):
        assert snap["live_calls"] == 0, f"Unexpected live calls under --replay-only: {snap}"

    t2_stats = _calibrate_turn2_stats(q35_cal, cal_t2)

    # Diagnostic summary on test items entering Turn-2 (partial-friction vs non-friction)
    fric_t1_ok = fric_t2_ok = fric_n = 0
    nonfric_t1_ok = nonfric_t2_ok = nonfric_n = 0
    for r in q35_test:
        qid = r["item"]["qid"]
        if qid not in test_t2:
            continue
        t2 = test_t2[qid]
        it = r["item"]
        ok1 = (r["post_ans"] == it["gold"])
        ok2 = (t2["post2_ans"] == it["gold"])
        if t2["turn2_revealed"]:
            fric_n += 1
            fric_t1_ok += int(ok1)
            fric_t2_ok += int(ok2)
        else:
            nonfric_n += 1
            nonfric_t1_ok += int(ok1)
            nonfric_t2_ok += int(ok2)

    ds_ok_post = {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in ds_test
    }
    calib = HeldOutCalibrator(q35_cal, stratify_post_clear=False)

    results_by_proto: Dict[str, Any] = {}
    regimes = [
        ("Cap=2, c=0.5", 2, 2, 0.5),
        ("Cap=2, c=1.5", 2, 2, 1.5),
        ("Cap=2, c=3.0", 2, 2, 3.0),
        ("Cap=1/3, c=0.5", 1, 3, 0.5),
        ("Cap=1/3, c=1.5", 1, 3, 1.5),
        ("Cap=1/3, c=3.0", 1, 3, 3.0),
    ]
    for proto in ("independent_clarify", "rework_charged"):
        p_rows: Dict[str, Any] = {}
        for r_lbl, cap, di, c_ask in regimes:
            ref_k1 = simulate_stream(
                "Tri-VoI-MDP (Deploy-Self)",
                q35_test,
                calib,
                capacity=cap,
                drain_interval=di,
                drift_mode="sudden",
                c_ask=c_ask,
                c_defer_base=2.0,
                seed=0,
                cal_probed=q35_cal,
                real_specialist_ok=ds_ok_post,
                real_specialist_protocol=proto,
                real_specialist_ok_unclarified={r["item"]["qid"]: (r["greedy_ans"] == r["item"]["gold"]) for r in ds_test},
            )
            k1 = simulate_k2_stream(
                "k1", q35_test, calib, test_t2, t2_stats,
                capacity=cap, drain_interval=di, c_ask=c_ask,
                real_specialist_ok=ds_ok_post, real_specialist_protocol=proto,
            )
            assert abs(k1["mean_utility"] - round(float(ref_k1["mean_utility"]), 3)) <= 0.002, (
                f"Parity mismatch at {proto} {r_lbl}: k1={k1['mean_utility']} vs ref={ref_k1['mean_utility']:.3f}"
            )
            k2_greedy = simulate_k2_stream(
                "k2_greedy", q35_test, calib, test_t2, t2_stats,
                capacity=cap, drain_interval=di, c_ask=c_ask,
                real_specialist_ok=ds_ok_post, real_specialist_protocol=proto,
            )
            k2_voi = simulate_k2_stream(
                "k2_voi_gated", q35_test, calib, test_t2, t2_stats,
                capacity=cap, drain_interval=di, c_ask=c_ask,
                real_specialist_ok=ds_ok_post, real_specialist_protocol=proto,
            )
            p_rows[r_lbl] = {
                "K1": k1,
                "K2_Greedy_ReAsk": k2_greedy,
                "K2_VoI_Gated": k2_voi,
                "delta_greedy_vs_k1": round(k2_greedy["mean_utility"] - k1["mean_utility"], 3),
                "delta_voi_vs_k1": round(k2_voi["mean_utility"] - k1["mean_utility"], 3),
            }
        results_by_proto[proto] = p_rows

    payload = {
        "schema_version": "contractnli_k2_ablation_v1",
        "budget": snap,
        "turn2_calibration_stats": t2_stats,
        "test_turn2_pool": {
            "total_post_missing_items": len(test_t2),
            "total_test_items": len(q35_test),
            "trigger_rate_pct": round(100.0 * len(test_t2) / max(1, len(q35_test)), 2),
            "partial_friction_n": fric_n,
            "partial_friction_t1_acc_pct": round(100.0 * fric_t1_ok / max(1, fric_n), 1),
            "partial_friction_t2_acc_pct": round(100.0 * fric_t2_ok / max(1, fric_n), 1),
            "non_friction_n": nonfric_n,
            "non_friction_t1_acc_pct": round(100.0 * nonfric_t1_ok / max(1, nonfric_n), 1),
            "non_friction_t2_acc_pct": round(100.0 * nonfric_t2_ok / max(1, nonfric_n), 1),
        },
        "protocols": results_by_proto,
    }

    prefix = "dry_run_" if args.dry_run else ""
    out_json = RESULTS_DIR / f"{prefix}contractnli_k2_ablation.json"
    out_md = RESULTS_DIR / f"{prefix}contractnli_k2_ablation.md"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    tp = payload["test_turn2_pool"]
    md = [
        "# `ContractNLI-Triage` Lightweight `K=2` Multi-Turn `ASK` Ablation (`N_cal=60, N_test=300`)",
        f"- Live Calls: `{snap['live_calls']}`, Cached Hits: `{snap['cached_hits']}`, Spent: `¥{snap['estimated_rmb']:.3f}`",
        f"- Calibrated Turn-2 Stats (`N_cal_t2={t2_stats['cal_turn2_n']}`): `p2_res={t2_stats['p2_res']:.3f}`, `p2_ovr={t2_stats['p2_ovr']:.3f}`, `p2_still={t2_stats['p2_still']:.3f}`, `p2_clear_acc={t2_stats['p2_clear_acc']:.3f}`",
        f"- Test Items w/ Turn-1 `post_missing=True`: `{tp['total_post_missing_items']}/{tp['total_test_items']}` (`{tp['trigger_rate_pct']:.1f}%`)",
        f"  - Partial-friction items (`N={tp['partial_friction_n']}`): Turn-1 Raw Acc `{tp['partial_friction_t1_acc_pct']:.1f}%` -> Turn-2 Raw Acc `{tp['partial_friction_t2_acc_pct']:.1f}%`",
        f"  - Non-friction items (`N={tp['non_friction_n']}`): Turn-1 Raw Acc `{tp['non_friction_t1_acc_pct']:.1f}%` -> Turn-2 Raw Acc `{tp['non_friction_t2_acc_pct']:.1f}%`",
    ]
    for proto in ("independent_clarify", "rework_charged"):
        md.extend([
            "",
            f"## Setup A — `{proto}`",
            "| Regime | `K=1` Util | `K=2 Greedy` Util (Delta) [Ask2%] | `K=2 VoI-Gated` Util (Delta) [Ask2%] |",
            "|:---|---:|:---|:---|",
        ])
        for r_lbl, _, _, _ in regimes:
            pr = results_by_proto[proto][r_lbl]
            k1 = pr["K1"]
            kg = pr["K2_Greedy_ReAsk"]
            kv = pr["K2_VoI_Gated"]
            md.append(
                f"| `{r_lbl}` | {k1['mean_utility']:.3f} | "
                f"{kg['mean_utility']:.3f} ({pr['delta_greedy_vs_k1']:+.3f}) [{kg['ask2_rate_pct']:.1f}%] | "
                f"{kv['mean_utility']:.3f} ({pr['delta_voi_vs_k1']:+.3f}) [{kv['ask2_rate_pct']:.1f}%] |"
            )

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved {out_json} and {out_md} | live={snap['live_calls']} Spent RMB {snap['estimated_rmb']:.3f}")


if __name__ == "__main__":
    main()
