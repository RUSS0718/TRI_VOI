# -*- coding: utf-8 -*-
"""B3: IntentSim Baseline (Zhang & Choi, NAACL 2025 Findings, 2025.findings-naacl.306).

Replaces the 3-line `Entropy-ASK (Proxy)` heuristic with a genuine, ungated
IntentSim implementation:
1. On EVERY item in `cal_probed` + `test_probed` (NO `obs_missing` gate!):
   prompts the backbone LLM to simulate K=5 plausible distinct user intents /
   case interpretations summing to 1.0 + one targeted `clarify_question`.
2. Computes Shannon entropy H(intent) in nats (`0.01/K` smoothing).
3. Evaluates `post_ask` via authentic local requester oracle on `cal_probed`,
   selects optimal entropy cutoff `tau*` strictly inside `cal_probed`
   maximizing `{ACT, ASK}` utility (zero test leakage).
4. Evaluates `post_ask` on `test_probed` whenever `H(intent) > tau*` and
   runs 20 paired seeds x {2/2, 1/3, 1/5} across all 3 suites.

Outputs:
  - Caches: paper/acl_arr/results/b3_intentsim/<suite>__<domain>.json
  - Reports: paper/acl_arr/all_experiments/09_top_venue_1to1_baselines/b3_intentsim.{json,md}
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import threading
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
from b_sim_eval import B_EXACT_SIM  # noqa: E402
from b_suite_common import (  # noqa: E402
    OUT_B_DIR,
    ProviderSplitBudgetTracker,
    call_b_llm,
    configure_jiyuan_2_4_pool,
    eval_post_ask_for_question,
    get_domain_spec_for_item,
    load_b_suite,
    safe_write_text,
)
from controller import _is_self_act_correct, parse_json_obj_with_status  # noqa: E402
from t2_self_consistent_off import make_fast_exact_sim  # noqa: E402

B3_CACHE_DIR = ACL_RESULTS_DIR / "b3_intentsim"
B3_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_B_DIR / "b3_intentsim.json"
OUT_MD = OUT_B_DIR / "b3_intentsim.md"

FAST_COVOI_SIM = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, record_trace=True)


def _build_intentsim_prompt(item: Dict[str, Any], rubric: str) -> str:
    return (
        f"{rubric}\nTicket:\n{item['prose']}\n\n"
        "Estimate latent interpretation ambiguity before answering (IntentSim):\n"
        "List 2 to 5 distinct plausible user intents or case interpretations (e.g., whether facts are already clear vs. omitted edge-case details or specialist escalation triggers) with calibrated probabilities p_k summing to 1.0.\n"
        "- If the ticket is clear and unambiguous, assign high probability (>= 0.85) to the primary interpretation and small probability to minor edge cases.\n"
        "- If decisive information is missing or multiple interpretations compete strongly, distribute probability more evenly across the competing intents.\n"
        "Also write one concise targeted clarifying question separating the top competing intents.\n"
        "Do NOT copy placeholder numbers; estimate fresh probabilities strictly for THIS ticket.\n"
        "Respond in JSON ONLY:\n"
        '{"intents": [{"intent": "<description>", "prob": <float>}, ...], "clarify_question": "<question>"}.'
    )


def _parse_intentsim_output(raw_content: str, fallback_q: str) -> Tuple[float, str, bool]:
    obj, ok = parse_json_obj_with_status(raw_content)
    cq = ""
    probs: List[float] = []
    if ok and isinstance(obj, dict):
        cq = str(obj.get("clarify_question", "")).strip()
        intents = obj.get("intents")
        if isinstance(intents, list):
            for ent in intents[:5]:
                if isinstance(ent, dict):
                    try:
                        p = max(0.0, float(ent.get("prob", 0.0)))
                    except (TypeError, ValueError):
                        p = 0.0
                    probs.append(p)
    parsed_ok = ok and (len(probs) >= 2) and bool(cq)
    if len(probs) < 2:
        probs = [0.85, 0.15]
    # Pad/normalize strictly over returned intent probabilities (do NOT alter relative mass)
    floor = 1e-4
    sm = [max(floor, p) for p in probs]
    tot = sum(sm)
    norm = [p / tot for p in sm]
    h = -sum(p * math.log(p) for p in norm if p > 0.0)
    if not cq:
        cq = fallback_q.strip() or "Could you clarify the specific omitted details or edge conditions for this case?"
    return float(h), cq, bool(parsed_ok)


def select_intentsim_tau_on_cal(
    cp: List[Dict[str, Any]],
    cal_cache: Dict[str, Dict[str, Any]],
    *,
    r_ok: float = 10.0,
    r_err: float = -10.0,
    c_ask: float = 1.5,
) -> float:
    """Select threshold `tau*` maximizing calibration {ACT, ASK} utility strictly inside `cp`."""
    rows: List[Tuple[float, float, float]] = []
    for rec in cp:
        it = rec["item"]
        qid = str(it["qid"])
        ent = cal_cache.get(qid)
        h = float(ent["entropy"]) if ent is not None else 0.0
        u_act = r_ok if _is_self_act_correct(it, rec["greedy_ans"]) else r_err
        pr = (ent or {}).get("post_res")
        if pr is not None:
            u_ask = (r_ok if _is_self_act_correct(it, pr["post_ans"]) else r_err) - c_ask
        else:
            u_ask = u_act - c_ask
        rows.append((h, u_act, u_ask))

    hs = sorted(set(round(r[0], 6) for r in rows))
    cands = [-1e-6] + hs + [max(hs) + 0.05 if hs else 1.7]
    best_tau = 0.50
    best_u = -1e18
    for tau in cands:
        tot = sum((u_ask if h > tau else u_act) for h, u_act, u_ask in rows)
        mean_u = tot / max(1, len(rows))
        if mean_u > best_u + 1e-9:
            best_u = mean_u
            best_tau = float(tau)
    return round(best_tau, 6)


def _probe_intents_only(
    rec: Dict[str, Any],
    *,
    model_id: str,
    tracker: ProviderSplitBudgetTracker,
) -> Dict[str, Any]:
    it = rec["item"]
    qid = str(it["qid"])
    dom = str(it.get("domain", ""))
    rubric, _, _ = get_domain_spec_for_item(it)
    prompt = _build_intentsim_prompt(it, rubric)
    fb_q = str(rec.get("clarify_q", "")).strip() or "Could you clarify the omitted details and condition scope?"
    r = call_b_llm(
        [{"role": "user", "content": prompt}],
        model_id=model_id,
        temperature=0.0,
        max_tokens=512,
        tag=f"b3_intentsim_v2_{dom}_{qid}",
        seed_idx=0,
        tracker=tracker,
        fallback_json_fn=lambda: json.dumps(
            {"intents": [{"intent": "default_a", "prob": 0.8}, {"intent": "default_b", "prob": 0.2}], "clarify_question": fb_q}
        ),
    )
    h, cq, ok = _parse_intentsim_output(r["content"], fb_q)
    return {
        "qid": qid,
        "obs_missing": bool(rec.get("obs_missing", False)),
        "entropy": round(h, 6),
        "clarify_question": cq,
        "intent_parse_ok": bool(ok),
        "intent_tokens": int(r["prompt_tokens"]) + int(r["completion_tokens"]),
        "http_451": r.get("finish_reason") == "content_filter_451",
        "post_res": None,
    }


def _cache_path(suite_name: str, dom_name: str, smoke: bool) -> Path:
    suf = "__smoke" if smoke else ""
    return B3_CACHE_DIR / f"{suite_name}__{dom_name}{suf}.json"


def run_b3_live_for_suite(
    suite_name: str,
    *,
    smoke: bool = False,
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
    print(f"\n[B3 IntentSim Live] Suite={suite_name} | model={model_id} | smoke={smoke} | workers={workers}")
    summary: Dict[str, Any] = {}

    for d in suite["domains"]:
        dname = d["name"]
        cp_sub = d["cp"][:3] if smoke else d["cp"]
        tp_sub = d["tp"][:3] if smoke else d["tp"]
        cpath = _cache_path(suite_name, dname, smoke)
        cache_data: Dict[str, Any] = {"cal": {}, "test": {}, "tau_star": None}
        if cpath.exists():
            try:
                loaded = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and "cal" in loaded and "test" in loaded:
                    cache_data = loaded
            except Exception:
                pass

        lock = threading.Lock()

        def _save_atomic() -> None:
            safe_write_text(cpath, json.dumps(cache_data, ensure_ascii=False))

        # Phase 1: Intent simulation for ALL cal + test items lacking entry
        todo_p1 = [("cal", r) for r in cp_sub if str(r["item"]["qid"]) not in cache_data["cal"]] + [
            ("test", r) for r in tp_sub if str(r["item"]["qid"]) not in cache_data["test"]
        ]
        if todo_p1:
            print(f"  [{dname}] Phase 1 intent sampling: todo={len(todo_p1)}")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(_probe_intents_only, r, model_id=model_id, tracker=tracker): (sp, str(r["item"]["qid"]))
                    for sp, r in todo_p1
                }
                done_c = 0
                for fut in as_completed(futs):
                    sp, qid = futs[fut]
                    res = fut.result()
                    with lock:
                        cache_data[sp][qid] = res
                        done_c += 1
                        if done_c % 25 == 0 or done_c == len(todo_p1):
                            _save_atomic()
                            tracker.save()
                            snap = tracker.snapshot()
                            tr_r = snap["by_provider"].get("tokenrhythm", {}).get("estimated_rmb", 0.0)
                            sf_r = snap["by_provider"].get("siliconflow", {}).get("estimated_rmb", 0.0)
                            print(f"    [{dname} P1] {done_c}/{len(todo_p1)} | TR=RMB {tr_r:.3f} | SF=RMB {sf_r:.3f}", flush=True)
            _save_atomic()

        # Phase 2: Post-ASK on ALL `cal_probed` items so threshold tau* is selected strictly on cal
        cal_todo = [r for r in cp_sub if cache_data["cal"][str(r["item"]["qid"])].get("post_res") is None]
        if cal_todo:
            print(f"  [{dname}] Phase 2 cal post_ask: todo={len(cal_todo)}")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(
                        eval_post_ask_for_question,
                        r["item"],
                        cache_data["cal"][str(r["item"]["qid"])]["clarify_question"],
                        model_id=model_id,
                        tracker=tracker,
                        tag_prefix="b3_post_ask",
                        greedy_fallback=str(r.get("greedy_ans", "A")),
                    ): str(r["item"]["qid"])
                    for r in cal_todo
                }
                for fut in as_completed(futs):
                    qid = futs[fut]
                    pr = fut.result()
                    with lock:
                        cache_data["cal"][qid]["post_res"] = pr
            _save_atomic()
            tracker.save()

        # Fit tau* strictly on calibration set (always in non-smoke; in smoke keep low tau so post_ask test is exercised)
        tau_star = 0.0 if smoke else select_intentsim_tau_on_cal(cp_sub, cache_data["cal"])
        cache_data["tau_star"] = tau_star

        # Phase 3: Conditional post_ask on `test_probed` items where H > tau*
        test_todo = [
            r
            for r in tp_sub
            if float(cache_data["test"][str(r["item"]["qid"])]["entropy"]) > float(tau_star)
            and cache_data["test"][str(r["item"]["qid"])].get("post_res") is None
        ]
        if test_todo:
            print(f"  [{dname}] Phase 3 test post_ask (tau*={tau_star:.3f}): todo={len(test_todo)}")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(
                        eval_post_ask_for_question,
                        r["item"],
                        cache_data["test"][str(r["item"]["qid"])]["clarify_question"],
                        model_id=model_id,
                        tracker=tracker,
                        tag_prefix="b3_post_ask",
                        greedy_fallback=str(r.get("greedy_ans", "A")),
                    ): str(r["item"]["qid"])
                    for r in test_todo
                }
                done_c = 0
                for fut in as_completed(futs):
                    qid = futs[fut]
                    pr = fut.result()
                    with lock:
                        cache_data["test"][qid]["post_res"] = pr
                        done_c += 1
                        if done_c % 25 == 0 or done_c == len(test_todo):
                            _save_atomic()
                            tracker.save()
        _save_atomic()
        tracker.save()

        all_ent = list(cache_data["cal"].values()) + list(cache_data["test"].values())
        ent_vals = [float(e["entropy"]) for e in all_ent]
        parse_pct = 100.0 * float(np.mean([e["intent_parse_ok"] for e in all_ent])) if all_ent else 0.0
        post_list = [e["post_res"]["post_parse_ok"] for e in all_ent if e.get("post_res")]
        post_pct = 100.0 * float(np.mean(post_list)) if post_list else 100.0
        test_asks = sum(1 for e in cache_data["test"].values() if float(e["entropy"]) > float(tau_star))
        non_obs_test = [e for e in cache_data["test"].values() if not e["obs_missing"]]
        non_obs_asks = sum(1 for e in non_obs_test if float(e["entropy"]) > float(tau_star))
        summary[dname] = {
            "n_items": len(all_ent),
            "intent_parse_ok_pct": round(parse_pct, 2),
            "post_parse_ok_pct": round(post_pct, 2),
            "entropy_min": round(float(min(ent_vals)), 3) if ent_vals else 0.0,
            "entropy_max": round(float(max(ent_vals)), 3) if ent_vals else 0.0,
            "entropy_std": round(float(np.std(ent_vals)), 3) if ent_vals else 0.0,
            "tau_star": round(float(tau_star), 4),
            "test_asks": f"{test_asks}/{len(cache_data['test'])}",
            "test_non_obs_missing_asks": f"{non_obs_asks}/{len(non_obs_test)}",
        }
        print(f"  [{dname} Stats] {summary[dname]}")

    tracker.save()
    return {
        "suite": suite_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "domains": summary,
        "budget": tracker.snapshot()["by_provider"],
    }


def apply_b3_cache_to_records(
    cp: List[Dict[str, Any]],
    tp: List[Dict[str, Any]],
    cache_data: Dict[str, Any],
    cb_std: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Any, Dict[str, Any]]:
    tau_star = select_intentsim_tau_on_cal(cp, cache_data["cal"])

    def _aug(recs: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
        out_r: List[Dict[str, Any]] = []
        cmap = cache_data[split]
        for r in recs:
            rc = copy.deepcopy(r)
            ent = cmap.get(str(rc["item"]["qid"]))
            if ent is not None:
                rc["intentsim_entropy"] = float(ent["entropy"])
                rc["intentsim_question"] = str(ent["clarify_question"])
                pr = ent.get("post_res")
                if pr is not None:
                    rc["intentsim_post_ans"] = pr["post_ans"]
                    rc["intentsim_oracle_revealed"] = bool(pr["oracle_revealed"])
            out_r.append(rc)
        return out_r

    cp_aug = _aug(cp, "cal")
    tp_aug = _aug(tp, "test")
    cb_aug = copy.deepcopy(cb_std)
    cb_aug._intentsim_tau = float(tau_star)

    all_ent = list(cache_data["cal"].values()) + list(cache_data["test"].values())
    post_list = [e["post_res"]["post_parse_ok"] for e in all_ent if e.get("post_res")]
    non_obs_t = [e for e in cache_data["test"].values() if not e["obs_missing"]]
    stats = {
        "tau_star": round(float(tau_star), 4),
        "intent_parse_ok_pct": round(100.0 * float(np.mean([e["intent_parse_ok"] for e in all_ent])), 2) if all_ent else 0.0,
        "post_parse_ok_pct": round(100.0 * float(np.mean(post_list)), 2) if post_list else 100.0,
        "test_asks": sum(1 for e in cache_data["test"].values() if float(e["entropy"]) > float(tau_star)),
        "n_test": len(cache_data["test"]),
        "test_non_obs_missing_asks": sum(1 for e in non_obs_t if float(e["entropy"]) > float(tau_star)),
        "test_non_obs_missing_cnt": len(non_obs_t),
    }
    return cp_aug, tp_aug, cb_aug, stats


def evaluate_b3_all(n_seeds: int = 20) -> Dict[str, Any]:
    t0 = time.time()
    print("\n" + "=" * 92)
    print("  B3 Eval: IntentSim (Zhang & Choi, NAACL 2025 Findings) Across 3 Suites")
    print("=" * 92)
    caps = [("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5)]
    tracker = ProviderSplitBudgetTracker()
    out: Dict[str, Any] = {
        "meta": {"n_seeds": n_seeds, "budget": tracker.snapshot()["by_provider"]},
        "suites": {},
    }

    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"):
        suite = load_b_suite(sname)
        sr: Dict[str, Any] = {"model_id": suite["model_id"], "parse_and_tau": {}, "cells": {}}
        for d in suite["domains"]:
            dname = d["name"]
            cpath = _cache_path(sname, dname, smoke=False)
            if not cpath.exists():
                raise FileNotFoundError(f"Missing B3 cache {cpath}. Run live generation first.")
            cache_data = json.loads(cpath.read_text(encoding="utf-8"))
            cp_aug, tp_aug, cb_aug, st = apply_b3_cache_to_records(d["cp"], d["tp"], cache_data, d["cb_std"])
            sr["parse_and_tau"][dname] = st
            streams_b3 = make_paired_streams(tp_aug, n_seeds)
            streams_ref = make_paired_streams(d["tp"], n_seeds)
            for clbl, cap, di in caps:
                ck = f"{dname}__{clbl}"
                m_int, _ = run_paired_seeds(
                    "IntentSim (NAACL 2025)",
                    streams_b3,
                    cb_aug,
                    cp_aug,
                    cap=cap,
                    di=di,
                    real_ok=d["rok"],
                    real_ok_uncl=d["rgr"],
                    real_tok=d["rtok"],
                    real_tok_uncl=d["rtok_u"],
                    sim_fn=B_EXACT_SIM,
                )
                m_cov, _ = run_paired_seeds(
                    "Tri-VoI-MDP (Deploy-Self)",
                    streams_ref,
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
                sr["cells"][ck] = {
                    "domain": dname,
                    "cap": clbl,
                    "IntentSim (NAACL 2025)": m_int,
                    "CoVoI": m_cov,
                }

        for slbl, scaps in (("Main_22_13", ("2/2", "1/3")), ("All_3_Caps", ("2/2", "1/3", "1/5"))):
            sub = [v for v in sr["cells"].values() if v["cap"] in scaps]
            iu = round(float(np.mean([r["IntentSim (NAACL 2025)"]["mean_utility"] for r in sub])), 3)
            cu = round(float(np.mean([r["CoVoI"]["mean_utility"] for r in sub])), 3)
            sr[slbl] = {"IntentSim (NAACL 2025)": iu, "CoVoI": cu, "covoi_minus_intentsim": round(cu - iu, 3)}
        print(
            f"  [{sname:16s}] Main_22_13: CoVoI={sr['Main_22_13']['CoVoI']:.3f} vs "
            f"IntentSim={sr['Main_22_13']['IntentSim (NAACL 2025)']:.3f} (d={sr['Main_22_13']['covoi_minus_intentsim']:+.3f})"
        )
        out["suites"][sname] = sr

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# B3: IntentSim (Zhang & Choi, NAACL 2025 Findings)",
        "",
        f"- **Elapsed**: `{out['meta']['elapsed_sec']}s` | **Seeds**: `{n_seeds}`",
        "",
        "| Suite | Main IntentSim | Main CoVoI | Delta | All-3 IntentSim | All-3 CoVoI | Delta |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"):
        sr = out["suites"][sname]
        m2, a3 = sr["Main_22_13"], sr["All_3_Caps"]
        md.append(
            f"| {sname} | {m2['IntentSim (NAACL 2025)']:.3f} | **{m2['CoVoI']:.3f}** | `{m2['covoi_minus_intentsim']:+.3f}` | "
            f"{a3['IntentSim (NAACL 2025)']:.3f} | **{a3['CoVoI']:.3f}** | `{a3['covoi_minus_intentsim']:+.3f}` |"
        )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[B3 EVAL DONE] Saved {OUT_JSON} and {OUT_MD}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B", "all_sf", "all"], default="Blind_Setup_B")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokenrhythm-rmb", type=float, default=30.0)
    ap.add_argument("--max-siliconflow-rmb", type=float, default=8.0)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if not args.eval_only:
        if args.suite == "all":
            suites = ["Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"]
        elif args.suite == "all_sf":
            suites = ["Blind_Setup_A", "Public_4_Qwen8B"]
        else:
            suites = [args.suite]
        for sn in suites:
            run_b3_live_for_suite(
                sn,
                smoke=args.smoke,
                workers=args.workers,
                max_tokenrhythm_rmb=args.max_tokenrhythm_rmb,
                max_siliconflow_rmb=args.max_siliconflow_rmb,
            )
    if args.eval_only:
        evaluate_b3_all()


if __name__ == "__main__":
    main()
