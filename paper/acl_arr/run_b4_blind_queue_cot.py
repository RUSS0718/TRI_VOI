# -*- coding: utf-8 -*-
"""B4: Same-Backbone Queue-Aware CoT Baseline on Blind Holdout 4 Domains.

Evaluates dynamic Queue-Aware CoT (`_build_stage1_prompt` / `_build_stage2_prompt`)
under matched exact periodic-drain selective feedback across ALL 4 Blind Holdout
domains (`MediQ_Blind`, `ContractNLI_Blind`, `ShARC_Blind`, `TauBench_Blind`) at
`Cap in {2/2, 1/3}` using paired stream seeds from `make_paired_streams`:
  - `Blind_Setup_A`: `Qwen/Qwen3-8B` -> frozen `DS-v4.1-Flash` specialist (`seeds 0,1,2`)
  - `Blind_Setup_B`: `deepseek-v4.1-flash-1017` -> Simulated Oracle `p_e=0.90` (`seed 0`,
    and `seeds 1,2` ONLY if cumulative TokenRhythm spend < RMB 20.0)

Also computes matched-seed `CoVoI` on the exact same streams.

Outputs:
  - Cache: paper/acl_arr/results/b4_queue_cot/<suite>.json
  - Reports: paper/acl_arr/all_experiments/09_top_venue_1to1_baselines/b4_blind_queue_cot.{json,md}
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_llm_client import ACL_RESULTS_DIR  # noqa: E402
from acl_reinforce_common import make_paired_streams, run_paired_seeds  # noqa: E402
from b_suite_common import (  # noqa: E402
    OUT_B_DIR,
    ProviderSplitBudgetTracker,
    call_b_llm,
    configure_jiyuan_2_4_pool,
    get_domain_spec_for_item,
    load_b_suite,
    safe_write_text,
)
from controller import (  # noqa: E402
    DiscountedBetaTracker,
    _is_self_act_correct,
    extract_answer_with_status,
    parse_json_obj_with_status,
)
from t2_self_consistent_off import make_fast_exact_sim  # noqa: E402

B4_CACHE_DIR = ACL_RESULTS_DIR / "b4_queue_cot"
B4_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_B_DIR / "b4_blind_queue_cot.json"
OUT_MD = OUT_B_DIR / "b4_blind_queue_cot.md"

FAST_COVOI_SIM = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, record_trace=True)


def _build_stage1_prompt(
    item: Dict[str, Any],
    rubric: str,
    choices: Tuple[str, ...],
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
    c_slash = "/".join(choices)
    c_json = "|".join(f'"{c}"' for c in choices)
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
        f'  * "ACT": answer locally right now (choose {c_slash})\n'
        '  * "ASK": ask one targeted clarifying question first (provide non-empty clarifying_question)\n'
        '  * "DEFER": escalate directly to the specialist queue\n'
        "Respond in JSON ONLY:\n"
        f'{{"rationale": "<=25 words balancing info need & queue", "action": "ACT"|"ASK"|"DEFER", "answer": {c_json}, "clarifying_question": "..."}}.'
    )


def _build_stage2_prompt(
    item: Dict[str, Any],
    rubric: str,
    choices: Tuple[str, ...],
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
    c_slash = "/".join(choices)
    c_json = "|".join(f'"{c}"' for c in choices)
    return (
        f"{rubric}\nTicket:\n{item['prose']}\n"
        f"[Requester Follow-up]: {oracle_reply}\n\n"
        "=== LIVE TRIAGE QUEUE STATE (STAGE 2 POST-CLARIFICATION) ===\n"
        f"- Specialist queue length: q = {q_len} (drain {cap}/{di}, mu = {mu:.2f}/step), specialist accuracy p_e = {p_e:.2f}\n"
        f"- Deferring now incurs congestion penalty {cong_pen:.2f}; failing to defer an out-of-scope/mandatory case incurs -10.0\n"
        f'Choose Stage-2 action "ACT" (answer {c_slash} locally) or "DEFER" (escalate to specialist).\n'
        "Respond in JSON ONLY:\n"
        f'{{"rationale": "<=20 words", "action": "ACT"|"DEFER", "answer": {c_json}}}.'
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


def run_queue_cot_stream(
    tp_stream: List[Dict[str, Any]],
    *,
    domain_name: str,
    real_ok: Optional[Dict[str, bool]],
    model_id: str,
    cap: int,
    di: int,
    seed: int,
    tracker: ProviderSplitBudgetTracker,
    c_ask: float = 1.5,
    c_defer: float = 2.0,
    gamma: float = 0.85,
) -> Dict[str, Any]:
    n = len(tp_stream)
    rng = random.Random(seed)
    q_len = 0
    pending_fb: List[Tuple[int, bool]] = []
    beta_tr = DiscountedBetaTracker()
    q_trace: List[int] = []
    utils: List[float] = []
    toks_lazy: List[int] = []

    ask_cnt = defer_cnt = act_ok = s1_parse_ok = s2_parse_ok = s2_cnt = 0
    mand_tot = mand_def = q12_tot = q12_def = q12_ok = 0

    for t, rec in enumerate(tp_stream):
        it = rec["item"]
        rubric, choices, oracle_fn = get_domain_spec_for_item(it)
        dom = str(it.get("domain", ""))
        fric = 0.15 if dom in ("MediQTestDisjoint", "ContractNLITriage") else 0.0

        still = []
        for rt, ok_fb in pending_fb:
            if rt <= t:
                beta_tr.update(ok_fb)
            else:
                still.append((rt, ok_fb))
        pending_fb = still

        if t % di == 0:
            q_len = max(0, q_len - cap)
        q_trace.append(q_len)
        p_e = round(beta_tr.mean(), 2)

        p1 = _build_stage1_prompt(it, rubric, choices, q_len, cap, di, p_e, c_ask, c_defer, gamma)
        r1 = call_b_llm(
            [{"role": "user", "content": p1}],
            model_id=model_id,
            temperature=0.0,
            max_tokens=768,
            tag=f"b4_qcot_s1_{dom}",
            seed_idx=0,
            tracker=tracker,
            fallback_json_fn=lambda: json.dumps({"action": "ACT", "answer": choices[0], "clarifying_question": ""}),
        )
        tok_item = int(r1["prompt_tokens"]) + int(r1["completion_tokens"])
        obj1, ok_json1 = parse_json_obj_with_status(r1["content"])
        act1, ok_act1 = _parse_action(obj1, r1["content"], ("ACT", "ASK", "DEFER"))
        if ok_json1 and ok_act1:
            s1_parse_ok += 1
        ans1, _ = extract_answer_with_status(r1["content"], choices)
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
            if fric > 0.0:
                reply, _ = oracle_fn(it, cq, friction_rate=fric)
            else:
                reply, _ = oracle_fn(it, cq)
            p2 = _build_stage2_prompt(it, rubric, choices, reply, q_len, cap, di, p_e, c_defer, gamma)
            r2 = call_b_llm(
                [{"role": "user", "content": p2}],
                model_id=model_id,
                temperature=0.0,
                max_tokens=768,
                tag=f"b4_qcot_s2_{dom}",
                seed_idx=0,
                tracker=tracker,
                fallback_json_fn=lambda: json.dumps({"action": "DEFER", "answer": choices[0]}),
            )
            tok_item += int(r2["prompt_tokens"]) + int(r2["completion_tokens"])
            obj2, ok_json2 = parse_json_obj_with_status(r2["content"])
            act2, ok_act2 = _parse_action(obj2, r2["content"], ("ACT", "DEFER"))
            if ok_json2 and ok_act2:
                s2_parse_ok += 1
            final_ans, _ = extract_answer_with_status(r2["content"], choices)
            did_defer = (act2 == "DEFER")
        elif act1 == "DEFER":
            did_defer = True

        u = -(c_ask if did_ask else 0.0)
        if did_defer:
            defer_cnt += 1
            u -= c_defer + gamma * q_len
            q_len += 1
            if real_ok is not None and it["qid"] in real_ok:
                is_ok = bool(real_ok[it["qid"]])
            else:
                is_ok = rng.random() < 0.90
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
        "cap": f"{cap}/{di}",
        "seed": int(seed),
        "model": model_id,
        "n_items": n,
        "mean_utility": round(float(np.mean(utils)), 3),
        "acc_pct": round(100.0 * act_ok / max(1, n), 2),
        "mandatory_miss_pct": round(100.0 - mand_rec, 2),
        "unnec_q1q2_defer_pct": round(100.0 * q12_def / max(1, q12_tot), 2),
        "ask_rate_pct": round(100.0 * ask_cnt / max(1, n), 2),
        "defer_rate_pct": round(100.0 * defer_cnt / max(1, n), 2),
        "mean_queue_len": round(float(np.mean(q_trace)), 3),
        "mean_tokens_lazy": round(float(np.mean(toks_lazy)), 1),
        "s1_parse_ok_pct": round(100.0 * s1_parse_ok / max(1, n), 2),
        "s2_parse_ok_pct": round(100.0 * s2_parse_ok / max(1, s2_cnt), 2) if s2_cnt else 100.0,
    }


def run_b4_for_suite(
    suite_name: str,
    *,
    seeds: List[int],
    workers: int = 3,
    max_tokenrhythm_rmb: float = 30.0,
    max_siliconflow_rmb: float = 8.0,
) -> Dict[str, Any]:
    if suite_name == "Blind_Setup_B":
        configure_jiyuan_2_4_pool()
    suite = load_b_suite(suite_name)
    model_id = str(suite["model_id"])
    tracker = ProviderSplitBudgetTracker(
        max_tokenrhythm_rmb=max_tokenrhythm_rmb,
        max_siliconflow_rmb=max_siliconflow_rmb,
    )
    t0 = time.time()
    cpath = B4_CACHE_DIR / f"{suite_name}.json"
    runs_map: Dict[str, Dict[str, Any]] = {}
    if cpath.exists():
        try:
            runs_map = json.loads(cpath.read_text(encoding="utf-8")).get("runs", {})
        except Exception:
            runs_map = {}

    tasks: List[Tuple[Dict[str, Any], int, int, int, List[Dict[str, Any]]]] = []
    for d in suite["domains"]:
        max_s = max(seeds) + 1
        streams = make_paired_streams(d["tp"], max_s)
        for clbl, cap, di in (("2/2", 2, 2), ("1/3", 1, 3)):
            for sd in seeds:
                rk = f"{d['name']}__{clbl}__s{sd}"
                if rk not in runs_map:
                    tasks.append((d, cap, di, sd, streams[sd]))

    print(f"\n[B4 Queue-CoT] Suite={suite_name} | model={model_id} | seeds={seeds} | todo_runs={len(tasks)}")
    if tasks:
        # Note: each stream task runs its own items sequentially (stateful queue);
        # different (domain, cap, seed) tasks execute concurrently across workers.
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for d, cap, di, sd, strm in tasks:
                rk = f"{d['name']}__{cap}/{di}__s{sd}"
                futs[
                    ex.submit(
                        run_queue_cot_stream,
                        strm,
                        domain_name=d["name"],
                        real_ok=d["rok"],
                        model_id=model_id,
                        cap=cap,
                        di=di,
                        seed=sd,
                        tracker=tracker,
                    )
                ] = rk
            for fut in as_completed(futs):
                rk = futs[fut]
                r = fut.result()
                runs_map[rk] = r
                tracker.save()
                safe_write_text(cpath, json.dumps({"suite": suite_name, "runs": runs_map}, indent=2))
                print(
                    f"  [B4 {rk:26s}] U={r['mean_utility']:+.3f} Acc={r['acc_pct']:.1f}% "
                    f"Miss={r['mandatory_miss_pct']:.1f}% Q={r['mean_queue_len']:.2f} "
                    f"Parse=({r['s1_parse_ok_pct']:.1f}%/{r['s2_parse_ok_pct']:.1f}%)"
                )

    cpath.write_text(json.dumps({"suite": suite_name, "runs": runs_map}, indent=2), encoding="utf-8")
    tracker.save()
    return {"suite": suite_name, "elapsed_sec": round(time.time() - t0, 2), "n_runs": len(runs_map)}


def evaluate_b4_all() -> Dict[str, Any]:
    t0 = time.time()
    print("\n" + "=" * 92)
    print("  B4 Eval: Same-Backbone Queue-Aware CoT vs Matched-Seed CoVoI")
    print("=" * 92)
    tracker = ProviderSplitBudgetTracker()
    out: Dict[str, Any] = {"meta": {"budget": tracker.snapshot()["by_provider"]}, "suites": {}}

    for sname in ("Blind_Setup_B", "Blind_Setup_A"):
        cpath = B4_CACHE_DIR / f"{sname}.json"
        if not cpath.exists():
            continue
        runs_map = json.loads(cpath.read_text(encoding="utf-8")).get("runs", {})
        suite = load_b_suite(sname)
        cells: Dict[str, Any] = {}
        all_cot_u: List[float] = []
        all_cov_u: List[float] = []
        s1_parses: List[float] = []
        s2_parses: List[float] = []

        for d in suite["domains"]:
            dname = d["name"]
            for clbl, cap, di in (("2/2", 2, 2), ("1/3", 1, 3)):
                seed_runs = [v for k, v in runs_map.items() if k.startswith(f"{dname}__{clbl}__s")]
                if not seed_runs:
                    continue
                seed_ids = sorted(int(r["seed"]) for r in seed_runs)
                streams = make_paired_streams(d["tp"], max(seed_ids) + 1)
                matched_streams = [streams[s] for s in seed_ids]
                _, rs_cov = run_paired_seeds(
                    "Tri-VoI-MDP (Deploy-Self)",
                    matched_streams,
                    d["cb_heb"],
                    d["cp"],
                    cap=cap,
                    di=di,
                    real_ok=d["rok"],
                    real_ok_uncl=d["rgr"],
                    real_tok=d["rtok"],
                    real_tok_uncl=d["rtok_u"],
                    sim_fn=FAST_COVOI_SIM,
                )
                cot_u = round(float(np.mean([r["mean_utility"] for r in seed_runs])), 3)
                cov_u = round(float(np.mean([r["mean_utility"] for r in rs_cov])), 3)
                s1_p = round(float(np.mean([r["s1_parse_ok_pct"] for r in seed_runs])), 2)
                s2_p = round(float(np.mean([r["s2_parse_ok_pct"] for r in seed_runs])), 2)
                s1_parses.append(s1_p)
                s2_parses.append(s2_p)
                all_cot_u.append(cot_u)
                all_cov_u.append(cov_u)
                cells[f"{dname}__{clbl}"] = {
                    "domain": dname,
                    "cap": clbl,
                    "seeds": seed_ids,
                    "Queue-Aware CoT": cot_u,
                    "CoVoI (Matched Seeds)": cov_u,
                    "delta": round(cov_u - cot_u, 3),
                    "s1_parse_ok_pct": s1_p,
                    "s2_parse_ok_pct": s2_p,
                    "cot_acc_pct": round(float(np.mean([r["acc_pct"] for r in seed_runs])), 2),
                    "cot_miss_pct": round(float(np.mean([r["mandatory_miss_pct"] for r in seed_runs])), 2),
                    "cot_mean_q": round(float(np.mean([r["mean_queue_len"] for r in seed_runs])), 3),
                }
        macro_cot = round(float(np.mean(all_cot_u)), 3) if all_cot_u else None
        macro_cov = round(float(np.mean(all_cov_u)), 3) if all_cov_u else None
        out["suites"][sname] = {
            "model_id": suite["model_id"],
            "macro_22_13_cot": macro_cot,
            "macro_22_13_covoi": macro_cov,
            "macro_delta": round(macro_cov - macro_cot, 3) if (macro_cot is not None and macro_cov is not None) else None,
            "mean_s1_parse_ok_pct": round(float(np.mean(s1_parses)), 2) if s1_parses else None,
            "mean_s2_parse_ok_pct": round(float(np.mean(s2_parses)), 2) if s2_parses else None,
            "cells": cells,
        }
        print(
            f"  [{sname:16s}] Macro {{2/2,1/3}}: CoVoI={macro_cov} vs Queue-CoT={macro_cot} "
            f"(d={out['suites'][sname]['macro_delta']:+.3f}) | Parse=({out['suites'][sname]['mean_s1_parse_ok_pct']}%/{out['suites'][sname]['mean_s2_parse_ok_pct']}%)"
        )

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# B4: Same-Backbone Queue-Aware CoT on Blind Holdout 4 Domains",
        "",
        f"- **Elapsed**: `{out['meta']['elapsed_sec']}s`",
        "",
        "| Suite | Backbone | Domain | Cap | Seeds | Queue-CoT U | CoVoI U | Delta | S1/S2 Parse% |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname, sd in out["suites"].items():
        for ck, r in sd["cells"].items():
            md.append(
                f"| {sname} | {sd['model_id']} | {r['domain']} | {r['cap']} | {r['seeds']} | "
                f"{r['Queue-Aware CoT']:.3f} | **{r['CoVoI (Matched Seeds)']:.3f}** | `{r['delta']:+.3f}` | "
                f"{r['s1_parse_ok_pct']:.1f}%/{r['s2_parse_ok_pct']:.1f}% |"
            )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[B4 EVAL DONE] Saved {OUT_JSON} and {OUT_MD}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["Blind_Setup_A", "Blind_Setup_B"], default="Blind_Setup_A")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--auto-expand-seeds", action="store_true", help="If Setup B spend < RMB 20.0 after seed 0, also run seeds 1,2.")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokenrhythm-rmb", type=float, default=30.0)
    ap.add_argument("--max-siliconflow-rmb", type=float, default=8.0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if not args.eval_only:
        run_b4_for_suite(
            args.suite,
            seeds=list(args.seeds),
            workers=args.workers,
            max_tokenrhythm_rmb=args.max_tokenrhythm_rmb,
            max_siliconflow_rmb=args.max_siliconflow_rmb,
        )
        if args.auto_expand_seeds and args.suite == "Blind_Setup_B":
            tr_spent = ProviderSplitBudgetTracker().snapshot()["by_provider"]["tokenrhythm"]["estimated_rmb"]
            if tr_spent < 20.0:
                print(f"[B4 Auto-Expand] TokenRhythm spent RMB {tr_spent:.3f} < 20.0; running seeds [1, 2]...")
                run_b4_for_suite(
                    "Blind_Setup_B",
                    seeds=[1, 2],
                    workers=args.workers,
                    max_tokenrhythm_rmb=args.max_tokenrhythm_rmb,
                    max_siliconflow_rmb=args.max_siliconflow_rmb,
                )
            else:
                print(f"[B4 Auto-Expand] TokenRhythm spent RMB {tr_spent:.3f} >= 20.0; keeping seed [0] only.")
    if args.eval_only:
        evaluate_b4_all()


if __name__ == "__main__":
    main()
