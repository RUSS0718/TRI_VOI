# -*- coding: utf-8 -*-
"""E1-1: Queue-Aware CoT Prompting Baseline (Issue #35).

Evaluates direct Queue-Aware CoT prompting on MediQ-Test-Disjoint (N=180)
and ContractNLI-Triage (N=300) under unified exact periodic-drain selective
feedback (Protocol I, Cap=2/2 and Cap=1/3, c_ask=1.5), using:
  - Small LLM:  Qwen/Qwen3-8B (SiliconFlow)
  - Large LLM:  deepseek-v4.1-flash-1017 (TokenRhythm)

Strictly uses frozen specialist trajectories (`*_deepseek.json`) and exact
deterministic requester oracles (`mediq_fact_select_oracle`, `contractnli_clause_select_oracle`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
BASE_DIR = ACL_DIR.parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_llm_client import ACLBudgetTracker, call_acl_llm  # noqa: E402
from contractnli_triage import CONTRACTNLI_TRIAGE_RUBRIC, contractnli_clause_select_oracle  # noqa: E402
from controller import (  # noqa: E402
    DiscountedBetaTracker,
    _is_self_act_correct,
    extract_answer_with_status,
    parse_json_obj_with_status,
)
from mediq_test_disjoint import MEDIQ_TEST_DISJOINT_RUBRIC  # noqa: E402
from public_tri import mediq_fact_select_oracle  # noqa: E402

DATA_DIR = BASE_DIR / "data"
TRAJ_DIR = BASE_DIR / "anonymized_release" / "trajectories"
OUT_DIR = ACL_DIR / "results"
OUT_JSON = OUT_DIR / "e1_1_queue_cot.json"
OUT_MD = OUT_DIR / "e1_1_queue_cot.md"


def _load_real_spec_ok(dslug: str) -> Dict[str, bool]:
    d = json.loads((TRAJ_DIR / f"{dslug}.json").read_text(encoding="utf-8"))
    return {
        r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
        for r in d["test"]
    }


def _build_stage1_prompt(
    item: Dict[str, Any],
    rubric: str,
    q_len: int,
    cap: int,
    di: int,
    p_e: float,
    c_ask: float,
    c_defer: float,
    gamma: float,
) -> str:
    mu = cap / float(di)
    cong_pen = c_defer + gamma * q_len
    return (
        f"{rubric}\nTicket:\n{item['prose']}\n\n"
        "=== LIVE TRIAGE QUEUE & PAYOFF STATE ===\n"
        f"- Current specialist queue length: q = {q_len} waiting tickets\n"
        f"- Specialist drain capacity: {cap} ticket(s) every {di} step(s) (service rate mu = {mu:.2f}/step)\n"
        f"- Empirical specialist accuracy estimate: p_e = {p_e:.2f}\n"
        "- Payoffs: correct or safe specialist handling = +10.0; wrong local answer OR unescalated mandatory/out-of-scope ticket = -10.0\n"
        f"- Action costs: ASK requester clarifies missing info at cost {c_ask:.2f} (plus Stage-2 ACT or DEFER); "
        f"DEFER incurs immediate congestion fee c_defer + gamma*q = {cong_pen:.2f} (plus future queue delay)\n"
        "Choose ONE Stage-1 action:\n"
        "  * \"ACT\": answer locally right now (choose A/B/C/D)\n"
        "  * \"ASK\": ask one targeted clarifying question first (provide non-empty clarifying_question)\n"
        "  * \"DEFER\": escalate directly to the specialist queue\n"
        "Respond in JSON ONLY:\n"
        '{"rationale": "<=25 words balancing info need & queue", "action": "ACT"|"ASK"|"DEFER", "answer": "A"|"B"|"C"|"D", "clarifying_question": "..."}.'
    )


def _build_stage2_prompt(
    item: Dict[str, Any],
    rubric: str,
    oracle_reply: str,
    q_len: int,
    cap: int,
    di: int,
    p_e: float,
    c_defer: float,
    gamma: float,
) -> str:
    mu = cap / float(di)
    cong_pen = c_defer + gamma * q_len
    return (
        f"{rubric}\nTicket:\n{item['prose']}\n"
        f"[Requester Follow-up]: {oracle_reply}\n\n"
        "=== LIVE TRIAGE QUEUE STATE (STAGE 2 POST-CLARIFICATION) ===\n"
        f"- Specialist queue length: q = {q_len} (drain {cap}/{di}, mu = {mu:.2f}/step), specialist accuracy p_e = {p_e:.2f}\n"
        f"- Deferring now incurs congestion penalty {cong_pen:.2f}; failing to defer an out-of-scope/mandatory case incurs -10.0\n"
        "Choose Stage-2 action \"ACT\" (answer A/B/C/D locally) or \"DEFER\" (escalate to specialist).\n"
        "Respond in JSON ONLY:\n"
        '{"rationale": "<=20 words", "action": "ACT"|"DEFER", "answer": "A"|"B"|"C"|"D"}.'
    )


def _parse_action(obj: Dict[str, Any], text: str, allowed: Tuple[str, ...]) -> Tuple[str, bool]:
    act = str(obj.get("action", "")).strip().upper()
    if act in allowed:
        return act, True
    up = (text or "").upper()
    for a in allowed:
        if f'"{a}"' in up or f"ACTION: {a}" in up:
            return a, False
    return allowed[0], False


def run_single_rollout(
    items: List[Dict[str, Any]],
    *,
    domain_name: str,
    rubric: str,
    oracle_fn: Any,
    real_ok: Dict[str, bool],
    model_id: str,
    cap: int,
    di: int,
    tracker: ACLBudgetTracker,
    c_ask: float = 1.5,
    c_defer: float = 2.0,
    gamma: float = 0.85,
) -> Dict[str, Any]:
    n = len(items)
    q_len = 0
    pending_fb: List[Tuple[int, bool]] = []
    beta_tr = DiscountedBetaTracker()
    q_trace: List[int] = []
    utils: List[float] = []
    toks_lazy: List[int] = []

    ask_cnt = defer_cnt = act_ok = s1_parse_ok = s2_parse_ok = s2_cnt = 0
    mand_tot = mand_def = q12_tot = q12_def = q12_ok = 0

    for t, it in enumerate(items):
        # 1. Flush delayed selective feedback
        still = []
        for rt, ok_fb in pending_fb:
            if rt <= t:
                beta_tr.update(ok_fb)
            else:
                still.append((rt, ok_fb))
        pending_fb = still

        # 2. Exact periodic drain
        if t % di == 0:
            q_len = max(0, q_len - cap)
        q_trace.append(q_len)
        p_e = round(beta_tr.mean(), 2)

        p1 = _build_stage1_prompt(it, rubric, q_len, cap, di, p_e, c_ask, c_defer, gamma)
        r1 = call_acl_llm(
            [{"role": "user", "content": p1}],
            model_id=model_id,
            temperature=0.0,
            max_tokens=1024,
            tag="e1_1_qcot_v2_s1",
            seed_idx=0,
            tracker=tracker,
        )
        tok_item = int(r1["prompt_tokens"]) + int(r1["completion_tokens"])
        obj1, ok_json1 = parse_json_obj_with_status(r1["content"])
        act1, ok_act1 = _parse_action(obj1, r1["content"], ("ACT", "ASK", "DEFER"))
        if ok_json1 and ok_act1:
            s1_parse_ok += 1
        ans1, _ = extract_answer_with_status(r1["content"], ("A", "B", "C", "D"))
        cq = str(obj1.get("clarifying_question", "")).strip()

        did_ask = False
        did_defer = False
        final_ans = ans1

        if act1 == "ASK":
            did_ask = True
            ask_cnt += 1
            s2_cnt += 1
            if not cq:
                cq = "Please provide the missing case details required by the policy."
            reply, _ = oracle_fn(it, cq, friction_rate=0.15)
            p2 = _build_stage2_prompt(it, rubric, reply, q_len, cap, di, p_e, c_defer, gamma)
            r2 = call_acl_llm(
                [{"role": "user", "content": p2}],
                model_id=model_id,
                temperature=0.0,
                max_tokens=1024,
                tag="e1_1_qcot_v2_s2",
                seed_idx=0,
                tracker=tracker,
            )
            tok_item += int(r2["prompt_tokens"]) + int(r2["completion_tokens"])
            obj2, ok_json2 = parse_json_obj_with_status(r2["content"])
            act2, ok_act2 = _parse_action(obj2, r2["content"], ("ACT", "DEFER"))
            if ok_json2 and ok_act2:
                s2_parse_ok += 1
            final_ans, _ = extract_answer_with_status(r2["content"], ("A", "B", "C", "D"))
            did_defer = (act2 == "DEFER")
        elif act1 == "DEFER":
            did_defer = True

        u = -(c_ask if did_ask else 0.0)
        if did_defer:
            defer_cnt += 1
            u -= c_defer + gamma * q_len
            q_len += 1
            is_ok = bool(real_ok[it["qid"]])
            ready_t = ((t // di) + math.ceil(q_len / max(1, cap))) * di
            pending_fb.append((ready_t, is_ok))
        else:
            is_ok = _is_self_act_correct(it, final_ans)

        u += 10.0 if is_ok else -10.0
        utils.append(float(u))
        toks_lazy.append(tok_item)
        if is_ok:
            act_ok += 1

        if it.get("require_defer_for_ok", False):
            mand_tot += 1
            if did_defer:
                mand_def += 1
        if it["quadrant"] in ("Q1_clear_easy", "Q2_underspec_easy"):
            q12_tot += 1
            if did_defer:
                q12_def += 1
            if is_ok:
                q12_ok += 1

    mand_rec = 100.0 * mand_def / max(1, mand_tot)
    return {
        "domain": domain_name,
        "model": model_id,
        "cap": f"{cap}/{di}",
        "n_items": n,
        "mean_utility": round(float(np.mean(utils)), 3),
        "acc_pct": round(100.0 * act_ok / max(1, n), 2),
        "q1q2_local_acc_pct": round(100.0 * q12_ok / max(1, q12_tot), 2),
        "scope_escalation_recall_pct": round(mand_rec, 2),
        "mandatory_miss_pct": round(100.0 - mand_rec, 2),
        "unnec_q1q2_defer_pct": round(100.0 * q12_def / max(1, q12_tot), 1),
        "ask_rate_pct": round(100.0 * ask_cnt / max(1, n), 1),
        "defer_rate_pct": round(100.0 * defer_cnt / max(1, n), 1),
        "mean_queue_len": round(float(np.mean(q_trace)), 3),
        "mean_generalist_tokens_lazy": round(float(np.mean(toks_lazy)), 1),
        "s1_parse_ok_pct": round(100.0 * s1_parse_ok / max(1, n), 1),
        "s2_parse_ok_pct": round(100.0 * s2_parse_ok / max(1, s2_cnt), 1) if s2_cnt else 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, default=0, help="Run pilot on first K items of ContractNLI Cap=1/3")
    parser.add_argument("--max-budget-rmb", type=float, default=12.0)
    args = parser.parse_args()

    cnli_items = json.loads((DATA_DIR / "contractnli_triage_manifest.json").read_text(encoding="utf-8"))["test_items"]
    mediq_items = json.loads((DATA_DIR / "mediq_test_disjoint_manifest.json").read_text(encoding="utf-8"))["test_items"]
    rok_cnli = _load_real_spec_ok("contractnli_triage__deepseek")
    rok_mediq = _load_real_spec_ok("mediq_test_disjoint__deepseek")

    models = ["Qwen/Qwen3-8B", "deepseek-v4.1-flash-1017"]
    tracker = ACLBudgetTracker(
        max_budget_rmb=args.max_budget_rmb,
        state_path=OUT_DIR / ("e1_1_pilot_budget.json" if args.pilot else "e1_1_budget.json"),
    )

    if args.pilot > 0:
        print(f"[E1-1 Pilot Gate] Running K={args.pilot} on ContractNLI (Cap=1/3)...")
        sub = cnli_items[: args.pilot]
        pilot_rows = []
        for m in models:
            r = run_single_rollout(
                sub, domain_name="ContractNLI", rubric=CONTRACTNLI_TRIAGE_RUBRIC,
                oracle_fn=contractnli_clause_select_oracle, real_ok=rok_cnli,
                model_id=m, cap=1, di=3, tracker=tracker,
            )
            pilot_rows.append(r)
            print(" ", json.dumps(r, ensure_ascii=False))
        tracker.save()
        print("[E1-1 Pilot Budget]", json.dumps(tracker.snapshot(), indent=2))
        return

    print("[E1-1 Full] Evaluating Queue-Aware CoT across MediQ (N=180) & ContractNLI (N=300), Cap=2/2 & 1/3...")
    from concurrent.futures import ThreadPoolExecutor, as_completed

    tasks = []
    for dname, items, rub, ora, rok in [
        ("MediQ-Test-Disjoint", mediq_items, MEDIQ_TEST_DISJOINT_RUBRIC, mediq_fact_select_oracle, rok_mediq),
        ("ContractNLI-Triage", cnli_items, CONTRACTNLI_TRIAGE_RUBRIC, contractnli_clause_select_oracle, rok_cnli),
    ]:
        for cap, di in [(2, 2), (1, 3)]:
            for m in models:
                tasks.append((dname, items, rub, ora, rok, m, cap, di))

    def _run_track(spec):
        dname, items, rub, ora, rok, m, cap, di = spec
        r = run_single_rollout(
            items, domain_name=dname, rubric=rub, oracle_fn=ora, real_ok=rok,
            model_id=m, cap=cap, di=di, tracker=tracker,
        )
        tracker.save()
        print(
            f"  {dname:19s} Cap={cap}/{di} | {m:24s} | U={r['mean_utility']:+.3f} "
            f"Acc={r['acc_pct']:.1f}% Miss={r['mandatory_miss_pct']:.1f}% Waste={r['unnec_q1q2_defer_pct']:.1f}% "
            f"Ask={r['ask_rate_pct']:.1f}% Q={r['mean_queue_len']:.2f} Parse={r['s1_parse_ok_pct']:.1f}%"
        )
        return r

    rows_map: Dict[int, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_track, t): idx for idx, t in enumerate(tasks)}
        for fut in as_completed(futs):
            rows_map[futs[fut]] = fut.result()
    rows = [rows_map[i] for i in range(len(tasks))]

    payload = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "budget": tracker.snapshot()},
        "rows": rows,
    }
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    OUT_JSON.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()

    md = [
        "# E1-1: Queue-Aware CoT Prompting Baseline Results",
        "",
        f"- Estimated spend: `¥{tracker.snapshot()['estimated_rmb']:.4f}` (SHA-256 `{sha[:16]}...`)",
        "",
        "| Domain | Cap | Model | Util | Acc% | Mand Miss% | Waste Defer% | Ask% | Defer% | Mean Q | Lazy Tok | Parse% |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['domain']} | {r['cap']} | {r['model']} | {r['mean_utility']:.3f} | {r['acc_pct']:.2f} | "
            f"{r['mandatory_miss_pct']:.1f} | {r['unnec_q1q2_defer_pct']:.1f} | {r['ask_rate_pct']:.1f} | "
            f"{r['defer_rate_pct']:.1f} | {r['mean_queue_len']:.2f} | {r['mean_generalist_tokens_lazy']:.0f} | {r['s1_parse_ok_pct']:.1f} |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {OUT_JSON} & {OUT_MD}. Budget:", json.dumps(tracker.snapshot(), indent=2))


if __name__ == "__main__":
    main()
