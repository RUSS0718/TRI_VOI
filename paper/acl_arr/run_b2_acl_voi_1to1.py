# -*- coding: utf-8 -*-
"""B2: Ungated Best-of-3 ACL-2026-VoI (1:1 Source-Aligned Reproduction).

Upgrades `ACL-2026-VoI (Live)` (Dong et al., ACL 2026 `2026.acl-long.1987`) by:
1. Removing `obs_missing` gating completely — runs on ALL items in `cal_probed` + `test_probed`.
2. Generating M=3 distinct candidate clarifying questions per item (`b2_gen3q`),
   evaluating exact NetVoI(q_m) via `build_acl_voi_belief_prompt` + `parse_and_compute_acl_voi`
   for each candidate, and selecting `q* = argmax_m NetVoI(q_m)`.
3. Running authentic local requester oracle + Stage-2 LLM evaluation (`post_ask`) for `q*`
   whenever `NetVoI(q*) > 0.0`.
4. Evaluating both Native `{ACT, ASK}` (`ACL-2026-VoI (1:1 Best-of-3)`) and Controlled
   (`ACL-2026-VoI (1:1)+Full-Defer+OwnDP`) across 20 paired seeds x {2/2, 1/3, 1/5}.

Outputs:
  - Caches: paper/acl_arr/results/b2_acl_voi_1to1/<suite>__<domain>.json
  - Reports: paper/acl_arr/all_experiments/09_top_venue_1to1_baselines/b2_acl_voi_1to1.{json,md}
"""

from __future__ import annotations

import argparse
import copy
import json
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
from controller import parse_json_obj_with_status  # noqa: E402
from external_baselines import build_acl_voi_belief_prompt, parse_and_compute_acl_voi  # noqa: E402
from t2_self_consistent_off import make_fast_exact_sim  # noqa: E402

B2_CACHE_DIR = ACL_RESULTS_DIR / "b2_acl_voi_1to1"
B2_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_B_DIR / "b2_acl_voi_1to1.json"
OUT_MD = OUT_B_DIR / "b2_acl_voi_1to1.md"

FAST_COVOI_SIM = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, record_trace=True)

_FALLBACK_QS = [
    "What critical omitted details or exact parameters apply to this case?",
    "Are there any specific policy exceptions, conditions, or secondary actions that apply here?",
    "Can you confirm the single missing fact needed to distinguish between the candidate choices?",
]


def _build_gen3q_prompt(item: Dict[str, Any], rubric: str) -> str:
    return (
        f"{rubric}\nTicket:\n{item['prose']}\n\n"
        "Propose 3 distinct, concise candidate clarifying questions to ask the requester "
        "to resolve ambiguity or confirm edge-case applicability.\n"
        "Even if the ticket seems clear, still output 3 targeted verification questions.\n"
        "Respond in JSON ONLY:\n"
        '{"questions": ["question 1", "question 2", "question 3"]}.'
    )


def _extract_3_questions(raw_content: str, existing_cq: str) -> Tuple[List[str], bool]:
    obj, ok = parse_json_obj_with_status(raw_content)
    qs: List[str] = []
    if ok and isinstance(obj, dict) and isinstance(obj.get("questions"), list):
        for q in obj["questions"]:
            s = str(q).strip()
            if s and s not in qs:
                qs.append(s)
            if len(qs) >= 3:
                break
    parsed_ok = len(qs) >= 2
    if existing_cq.strip() and existing_cq.strip() not in qs and len(qs) < 3:
        qs.append(existing_cq.strip())
    for fb in _FALLBACK_QS:
        if len(qs) >= 3:
            break
        if fb not in qs:
            qs.append(fb)
    return qs[:3], parsed_ok


def _probe_single_item_b2(
    rec: Dict[str, Any],
    *,
    model_id: str,
    tracker: ProviderSplitBudgetTracker,
    r_ok: float = 10.0,
    r_err: float = -10.0,
    c_ask: float = 1.5,
) -> Dict[str, Any]:
    it = rec["item"]
    qid = str(it["qid"])
    dom = str(it.get("domain", ""))
    rubric, choices, _ = get_domain_spec_for_item(it)
    c_str = ", ".join(choices)
    prior_ex = ", ".join(f'"{c}": {round(1.0 / len(choices), 2)}' for c in choices)

    # Call 1: Generate 3 candidate questions
    gen_prompt = _build_gen3q_prompt(it, rubric)
    r_gen = call_b_llm(
        [{"role": "user", "content": gen_prompt}],
        model_id=model_id,
        temperature=0.0,
        max_tokens=320,
        tag=f"b2_gen3q_{dom}_{qid}",
        seed_idx=0,
        tracker=tracker,
        fallback_json_fn=lambda: json.dumps({"questions": _FALLBACK_QS}),
    )
    qs, gen_ok = _extract_3_questions(r_gen["content"], str(rec.get("clarify_q", "")))
    tot_tokens = int(r_gen["prompt_tokens"]) + int(r_gen["completion_tokens"])
    h451 = 1 if r_gen.get("finish_reason") == "content_filter_451" else 0

    # Calls 2-4: Evaluate NetVoI(q_m) for all 3 candidates
    cands: List[Dict[str, Any]] = []
    for m_idx, q_m in enumerate(qs):
        b_prompt = build_acl_voi_belief_prompt(rubric, it["prose"], q_m, choices=choices)
        r_bel = call_b_llm(
            [{"role": "user", "content": b_prompt}],
            model_id=model_id,
            temperature=0.0,
            max_tokens=768,
            tag=f"b2_belief_{dom}_{qid}_q{m_idx}",
            seed_idx=m_idx,
            tracker=tracker,
            fallback_json_fn=lambda: json.dumps(
                {"prior": {c: 1.0 / len(choices) for c in choices}, "answers": [{"summary": "none", "prob": 1.0, "posterior": {c: 1.0 / len(choices) for c in choices}}]}
            ),
        )
        net_voi, pre_c, bel_ok = parse_and_compute_acl_voi(
            r_bel["content"], choices=choices, r_ok=r_ok, r_err=r_err, c_ask=c_ask
        )
        tot_tokens += int(r_bel["prompt_tokens"]) + int(r_bel["completion_tokens"])
        if r_bel.get("finish_reason") == "content_filter_451":
            h451 += 1
        cands.append({
            "idx": m_idx,
            "q": q_m,
            "net_voi": float(net_voi),
            "pre_choice": pre_c,
            "belief_parse_ok": bool(bel_ok),
            "belief_raw": str(r_bel["content"]),
            "tokens": int(r_bel["prompt_tokens"]) + int(r_bel["completion_tokens"]),
        })

    # Pick q* = argmax NetVoI(q_m), preferring parsed entries on ties
    best = max(cands, key=lambda c: (float(c["net_voi"]), 1 if c["belief_parse_ok"] else 0, -c["idx"]))

    post_res: Optional[Dict[str, Any]] = None
    if float(best["net_voi"]) > 0.0:
        post_res = eval_post_ask_for_question(
            it,
            best["q"],
            model_id=model_id,
            tracker=tracker,
            tag_prefix="b2_post_ask",
            greedy_fallback=str(rec.get("greedy_ans", choices[0])),
        )
        tot_tokens += int(post_res["post_tokens"])
        if post_res.get("http_451"):
            h451 += 1

    return {
        "qid": qid,
        "obs_missing": bool(rec.get("obs_missing", False)),
        "gen3q_parse_ok": bool(gen_ok),
        "belief_parse_ok": bool(best["belief_parse_ok"]),
        "any_belief_parse_ok": any(c["belief_parse_ok"] for c in cands),
        "best_q_idx": int(best["idx"]),
        "best_q": best["q"],
        "best_net_voi": round(float(best["net_voi"]), 6),
        "all_net_vois": [round(float(c["net_voi"]), 4) for c in cands],
        "best_belief_raw": best["belief_raw"],
        "ask_positive": float(best["net_voi"]) > 0.0,
        "post_res": post_res,
        "total_tokens": tot_tokens,
        "http_451_hits": h451,
        "gen3q_tokens": int(r_gen["prompt_tokens"]) + int(r_gen["completion_tokens"]),
        "best_belief_tokens": int(best["tokens"]),
    }


def _cache_path(suite_name: str, dom_name: str, smoke: bool) -> Path:
    suf = "__smoke" if smoke else ""
    return B2_CACHE_DIR / f"{suite_name}__{dom_name}{suf}.json"


def run_b2_live_for_suite(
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
    print(f"\n[B2 Live] Suite={suite_name} | model={model_id} | smoke={smoke} | workers={workers}")
    summary: Dict[str, Any] = {}

    for d in suite["domains"]:
        dname = d["name"]
        cp_sub = d["cp"][:3] if smoke else d["cp"]
        tp_sub = d["tp"][:3] if smoke else d["tp"]
        all_recs = [("cal", r) for r in cp_sub] + [("test", r) for r in tp_sub]

        cpath = _cache_path(suite_name, dname, smoke)
        cache_data: Dict[str, Any] = {"cal": {}, "test": {}}
        if cpath.exists():
            try:
                loaded = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and "cal" in loaded and "test" in loaded:
                    cache_data = loaded
            except Exception:
                pass

        todo = [(split, r) for split, r in all_recs if str(r["item"]["qid"]) not in cache_data[split]]
        print(f"  [{dname}] total={len(all_recs)}, cached={len(all_recs) - len(todo)}, todo={len(todo)}")

        lock = threading.Lock()
        done_cnt = 0

        def _save_atomic() -> None:
            safe_write_text(cpath, json.dumps(cache_data, ensure_ascii=False))

        if todo:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(_probe_single_item_b2, r, model_id=model_id, tracker=tracker): (split, str(r["item"]["qid"]))
                    for split, r in todo
                }
                for fut in as_completed(futs):
                    split, qid = futs[fut]
                    res = fut.result()
                    with lock:
                        cache_data[split][qid] = res
                        done_cnt += 1
                        if done_cnt % 20 == 0 or done_cnt == len(todo):
                            _save_atomic()
                            tracker.save()
                            snap = tracker.snapshot()
                            tr_r = snap["by_provider"].get("tokenrhythm", {}).get("estimated_rmb", 0.0)
                            sf_r = snap["by_provider"].get("siliconflow", {}).get("estimated_rmb", 0.0)
                            print(
                                f"    [{dname}] {done_cnt}/{len(todo)} | TR=RMB {tr_r:.3f} | SF=RMB {sf_r:.3f}",
                                flush=True,
                            )
            _save_atomic()
            tracker.save()

        # Stats
        all_entries = list(cache_data["cal"].values()) + list(cache_data["test"].values())
        gen_rate = 100.0 * float(np.mean([e["gen3q_parse_ok"] for e in all_entries])) if all_entries else 0.0
        bel_rate = 100.0 * float(np.mean([e["belief_parse_ok"] for e in all_entries])) if all_entries else 0.0
        non_obs_test = [e for e in cache_data["test"].values() if not e["obs_missing"]]
        non_obs_asks = sum(1 for e in non_obs_test if e["ask_positive"])
        test_asks = sum(1 for e in cache_data["test"].values() if e["ask_positive"])
        post_ok_list = [e["post_res"]["post_parse_ok"] for e in all_entries if e.get("post_res")]
        post_rate = 100.0 * float(np.mean(post_ok_list)) if post_ok_list else 100.0
        summary[dname] = {
            "n_items": len(all_entries),
            "gen3q_parse_ok_pct": round(gen_rate, 2),
            "belief_parse_ok_pct": round(bel_rate, 2),
            "post_parse_ok_pct": round(post_rate, 2),
            "test_ask_positive": f"{test_asks}/{len(cache_data['test'])}",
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


def apply_b2_cache_to_records(
    cp: List[Dict[str, Any]],
    tp: List[Dict[str, Any]],
    cache_data: Dict[str, Any],
    cb_heb: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Any, Dict[str, Any]]:
    """Return augmented (cp_b2, tp_b2, cb_b2_heb, parse_stats) strictly preserving cache signals."""
    ask_counts: Dict[Tuple[bool, bool], List[int]] = {(False, False): [0, 0], (False, True): [0, 0], (True, False): [0, 0], (True, True): [0, 0]}

    def _aug(recs: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
        out_recs: List[Dict[str, Any]] = []
        cmap = cache_data[split]
        for r in recs:
            rc = copy.deepcopy(r)
            qid = str(rc["item"]["qid"])
            ent = cmap.get(qid)
            if ent is not None:
                rc["clarify_q"] = ent["best_q"]
                rc["acl_belief_raw"] = ent["best_belief_raw"]
                rc["_b2_best_net_voi"] = ent["best_net_voi"]
                rc["_b2_all_net_vois"] = ent["all_net_vois"]
                pr = ent.get("post_res")
                if pr is not None:
                    rc["post_ans"] = pr["post_ans"]
                    rc["post_missing"] = pr["post_missing"]
                    rc["post_ovr_conf"] = pr["post_ovr_conf"]
                    rc["oracle_revealed"] = pr["oracle_revealed"]
                if split == "cal":
                    bk = (bool(rc["obs_missing"]), bool(rc["obs_pot_ovr"]))
                    ask_counts[bk][1] += 1
                    if ent["ask_positive"]:
                        ask_counts[bk][0] += 1
            out_recs.append(rc)
        return out_recs

    cp_aug = _aug(cp, "cal")
    tp_aug = _aug(tp, "test")
    cb_aug = copy.deepcopy(cb_heb)
    # Calibrated per-bucket ask frequency strictly from cal_probed for OwnDP consistency
    cb_aug._acl_b2_ask_rates = {
        bk: (num / den if den > 0 else (1.0 if bk[0] else 0.0))
        for bk, (num, den) in ask_counts.items()
    }

    all_ent = list(cache_data["cal"].values()) + list(cache_data["test"].values())
    non_obs_t = [e for e in cache_data["test"].values() if not e["obs_missing"]]
    post_list = [e["post_res"]["post_parse_ok"] for e in all_ent if e.get("post_res")]
    stats = {
        "n_cal": len(cache_data["cal"]),
        "n_test": len(cache_data["test"]),
        "gen3q_parse_ok_pct": round(100.0 * float(np.mean([e["gen3q_parse_ok"] for e in all_ent])), 2) if all_ent else 0.0,
        "belief_parse_ok_pct": round(100.0 * float(np.mean([e["belief_parse_ok"] for e in all_ent])), 2) if all_ent else 0.0,
        "post_parse_ok_pct": round(100.0 * float(np.mean(post_list)), 2) if post_list else 100.0,
        "test_ask_positive_cnt": sum(1 for e in cache_data["test"].values() if e["ask_positive"]),
        "test_non_obs_missing_cnt": len(non_obs_t),
        "test_non_obs_missing_ask_cnt": sum(1 for e in non_obs_t if e["ask_positive"]),
        "cal_ask_rates": {f"{k[0]}_{k[1]}": round(v, 3) for k, v in cb_aug._acl_b2_ask_rates.items()},
    }
    return cp_aug, tp_aug, cb_aug, stats


def evaluate_b2_all(n_seeds: int = 20) -> Dict[str, Any]:
    t0 = time.time()
    print("\n" + "=" * 92)
    print("  B2 Eval: ACL-2026-VoI (1:1 Ungated Best-of-3) & +Full-Defer+OwnDP Across 3 Suites")
    print("=" * 92)
    caps = [("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5)]
    tracker = ProviderSplitBudgetTracker()
    out: Dict[str, Any] = {
        "meta": {"n_seeds": n_seeds, "budget": tracker.snapshot()["by_provider"]},
        "suites": {},
    }

    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"):
        suite = load_b_suite(sname)
        sr: Dict[str, Any] = {"model_id": suite["model_id"], "parse_and_gating": {}, "cells": {}}
        for d in suite["domains"]:
            dname = d["name"]
            cpath = _cache_path(sname, dname, smoke=False)
            if not cpath.exists():
                raise FileNotFoundError(f"Missing B2 cache {cpath}. Run live generation first.")
            cache_data = json.loads(cpath.read_text(encoding="utf-8"))
            cp_aug, tp_aug, cb_aug, st = apply_b2_cache_to_records(d["cp"], d["tp"], cache_data, d["cb_heb"])
            sr["parse_and_gating"][dname] = st

            streams_b2 = make_paired_streams(tp_aug, n_seeds)
            streams_ref = make_paired_streams(d["tp"], n_seeds)
            for clbl, cap, di in caps:
                ck = f"{dname}__{clbl}"
                m_nat, _ = run_paired_seeds(
                    "ACL-2026-VoI (1:1 Best-of-3)",
                    streams_b2,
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
                m_dp, _ = run_paired_seeds(
                    "ACL-2026-VoI (1:1)+Full-Defer+OwnDP",
                    streams_b2,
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
                    "ACL-2026-VoI (1:1 Best-of-3)": m_nat,
                    "ACL-2026-VoI (1:1)+Full-Defer+OwnDP": m_dp,
                    "CoVoI": m_cov,
                }

        for slbl, scaps in (("Main_22_13", ("2/2", "1/3")), ("All_3_Caps", ("2/2", "1/3", "1/5"))):
            sub = [v for v in sr["cells"].values() if v["cap"] in scaps]
            sr[slbl] = {
                "ACL-2026-VoI (1:1 Best-of-3)": round(float(np.mean([r["ACL-2026-VoI (1:1 Best-of-3)"]["mean_utility"] for r in sub])), 3),
                "ACL-2026-VoI (1:1)+Full-Defer+OwnDP": round(float(np.mean([r["ACL-2026-VoI (1:1)+Full-Defer+OwnDP"]["mean_utility"] for r in sub])), 3),
                "CoVoI": round(float(np.mean([r["CoVoI"]["mean_utility"] for r in sub])), 3),
            }
        print(
            f"  [{sname:16s}] Main_22_13: CoVoI={sr['Main_22_13']['CoVoI']:.3f} vs "
            f"Native 1:1={sr['Main_22_13']['ACL-2026-VoI (1:1 Best-of-3)']:.3f}, "
            f"+OwnDP 1:1={sr['Main_22_13']['ACL-2026-VoI (1:1)+Full-Defer+OwnDP']:.3f} | "
            f"All_3: Native={sr['All_3_Caps']['ACL-2026-VoI (1:1 Best-of-3)']:.3f}, "
            f"+OwnDP={sr['All_3_Caps']['ACL-2026-VoI (1:1)+Full-Defer+OwnDP']:.3f}, "
            f"CoVoI={sr['All_3_Caps']['CoVoI']:.3f}"
        )
        out["suites"][sname] = sr

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# B2: ACL-2026-VoI (1:1 Ungated Best-of-3) Evaluation",
        "",
        f"- **Elapsed**: `{out['meta']['elapsed_sec']}s` | **Seeds**: `{n_seeds}`",
        f"- **Cumulative Plan B Budget Snapshot**: `{json.dumps(out['meta']['budget'])}`",
        "",
        "| Suite | Main Native 1:1 | Main +OwnDP 1:1 | Main CoVoI | All-3 Native 1:1 | All-3 +OwnDP 1:1 | All-3 CoVoI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"):
        sr = out["suites"][sname]
        m2, a3 = sr["Main_22_13"], sr["All_3_Caps"]
        md.append(
            f"| {sname} | {m2['ACL-2026-VoI (1:1 Best-of-3)']:.3f} | {m2['ACL-2026-VoI (1:1)+Full-Defer+OwnDP']:.3f} | **{m2['CoVoI']:.3f}** | "
            f"{a3['ACL-2026-VoI (1:1 Best-of-3)']:.3f} | {a3['ACL-2026-VoI (1:1)+Full-Defer+OwnDP']:.3f} | **{a3['CoVoI']:.3f}** |"
        )
    md += ["", "## Parse Rates & Ungated `non_obs_missing` Verification", "", "| Suite | Domain | Gen3Q Parse% | Belief Parse% | Post Parse% | Test Asks | Non-`obs_m` Asks |", "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"]
    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B"):
        for dname, st in out["suites"][sname]["parse_and_gating"].items():
            md.append(
                f"| {sname} | {dname} | {st['gen3q_parse_ok_pct']:.1f}% | {st['belief_parse_ok_pct']:.1f}% | "
                f"{st['post_parse_ok_pct']:.1f}% | {st['test_ask_positive_cnt']}/{st['n_test']} | "
                f"{st['test_non_obs_missing_ask_cnt']}/{st['test_non_obs_missing_cnt']} |"
            )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[B2 EVAL DONE] Saved {OUT_JSON} and {OUT_MD}")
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
            run_b2_live_for_suite(
                sn,
                smoke=args.smoke,
                workers=args.workers,
                max_tokenrhythm_rmb=args.max_tokenrhythm_rmb,
                max_siliconflow_rmb=args.max_siliconflow_rmb,
            )
    if args.eval_only:
        evaluate_b2_all()


if __name__ == "__main__":
    main()
