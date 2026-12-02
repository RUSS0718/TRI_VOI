"""E1-4-Strong: Cross-Family User Persona Stress Test on Strong Generalist (DeepSeek -> Senior Counsel).

Reuses frozen Stage-1 trajectory `anonymized_release/trajectories/contractnli_triage__deepseek.json`
and the already-cached cross-family `glm-5.3-flash` user persona replies from
`paper/acl_arr/results/trajectories/contractnli_persona_{p}__qwen8b.json` (generating via
`glm-5.3-flash` only for any missing asked underspecified items).

Re-probes Stage-2 (`post_ask_combined_legal_v2` + `post_ask_s1`) on `deepseek-v4.1-flash-1017`
and evaluates Setup B (`real_ok=None, n_seeds=5`, Protocol I, Cap=2/2 & Cap=1/3) across all
baselines, measuring eta_ovr, FPR, mandatory miss %, utility, and CoVoI-Guard lift.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_llm_client import ACLBudgetTracker, call_acl_llm
from controller import (
    HeldOutCalibrator,
    extract_answer_with_status,
    parse_json_obj_with_status,
)
from probe_profiles import get_item_profile
from run_acl_0api_suite import (
    EXACT_S2OFF_SIM,
    EXACT_SIM,
    _clone_1d_merged,
    _run_method_exact,
    estimate_oob_guard_local,
    select_granularity_oof_local,
)
from run_e1_4_user_personas import PERSONA_INSTRUCTIONS, PERSONAS

RES_DIR = ACL_DIR / "results"
TRAJ_DIR = RES_DIR / "trajectories"
REL_TRAJ_DIR = ROOT_DIR / "anonymized_release" / "trajectories"

SIM_MODEL_ID = "glm-5.3-flash"
STAGE2_MODEL_ID = "deepseek-v4.1-flash-1017"

EVAL_METHODS = [
    ("Direct-ACT", "Direct-ACT"),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
    ("SC-Naor (5C)", "Tri-VoI-L2D"),
    ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
    ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)"),
]

CAP_REGIMES = [
    ("Cap=2/2", 2, 2),
    ("Cap=1/3", 1, 3),
]


def _load_cached_persona_replies(persona: str) -> Dict[str, str]:
    p_path = TRAJ_DIR / f"contractnli_persona_{persona}__qwen8b.json"
    if not p_path.exists():
        return {}
    data = json.loads(p_path.read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    for r in data.get("cal_probed", []) + data.get("test_probed", []):
        if r.get("persona") == persona and str(r.get("oracle_reply", "")).strip():
            out[str(r["item"]["qid"])] = str(r["oracle_reply"])
    return out


def _get_or_gen_persona_reply(
    item: Dict[str, Any],
    clarify_q: str,
    persona: str,
    cached_replies: Dict[str, str],
    tracker: ACLBudgetTracker,
) -> str:
    qid = str(item.get("qid", ""))
    if qid in cached_replies:
        return cached_replies[qid]
    facts = item.get("atomic_facts") or []
    facts_text = "\n".join(facts) if facts else str(item.get("missing_val", "No additional NDA clauses exist."))
    prompt = (
        "You are simulating the corporate NDA requester answering a follow-up question from a compliance paralegal.\n"
        f"{PERSONA_INSTRUCTIONS[persona]}\n"
        "STRICT GROUNDING: Rely ONLY on [Withheld Ground-Truth NDA Clauses] below. Do NOT invent new obligations, "
        "dates, exceptions, or legal triggers that are not in the withheld clauses.\n"
        "Respond with the requester's plain reply text ONLY (no JSON, no markdown code blocks, no preamble).\n\n"
        f"[Paralegal Clarifying Question]:\n{clarify_q}\n\n"
        f"[Withheld Ground-Truth NDA Clauses]:\n{facts_text}\n\n"
        "Requester Reply:"
    )
    resp = call_acl_llm(
        messages=[{"role": "user", "content": prompt}],
        model_id=SIM_MODEL_ID,
        temperature=0.0,
        max_tokens=512,
        tag=f"e1_4_strong_persona_{persona}",
        seed_idx=0,
        tracker=tracker,
    )
    txt = str(resp.get("content", "")).strip()
    return txt or "Sorry, I only have the summary copy handy and cannot confirm all exact wording right now."


def _reprobe_stage2_strong(
    base_rec: Dict[str, Any],
    persona: str,
    cached_replies: Dict[str, str],
    manifest_map: Dict[str, Dict[str, Any]],
    tracker: ACLBudgetTracker,
) -> Dict[str, Any]:
    rec = copy.deepcopy(base_rec)
    qid = str(rec["item"].get("qid", ""))
    if qid in manifest_map:
        merged_item = dict(manifest_map[qid])
        merged_item.update(rec["item"])
        rec["item"] = merged_item
    item = rec["item"]
    clarify_q = str(rec.get("clarify_q", "")).strip()
    if (not bool(item.get("is_underspec"))) or (not clarify_q):
        return rec

    persona_reply = _get_or_gen_persona_reply(item, clarify_q, persona, cached_replies, tracker)
    prof = get_item_profile(item)
    rubric = prof["rubric"]
    choices = tuple(prof["choices"])
    c_list_str = ", ".join(choices[:-1]) + f", or {choices[-1]}"
    c_json_str = "|".join(f'"{c}"' for c in choices)

    post_prompt = (
        f"{rubric}\nSubmitted NDA Excerpt:\n{item['prose']}\n\n"
        f"[Requester Clarified NDA Clauses]:\n{persona_reply}\n\n"
        "Combine the Submitted NDA Excerpt and [Requester Clarified NDA Clauses], then evaluate:\n"
        "1. rationale: <=25 words determining which single option is explicitly entailed and whether any Senior Counsel Escalation trigger appears.\n"
        f"2. answer: single best supported compliance statement among {c_list_str} (ALWAYS output ONLY one letter from \"A\", \"B\", \"C\", or \"D\"; never \"E\" or null).\n"
        "3. missing_user_info: false once ANY ONE of A, B, C, or D is explicitly supported OR requester confirmed no further clauses exist; true ONLY if NONE of A, B, C, or D is supported and requester reply was partial/incomplete.\n"
        "4. override_confirmed: true ONLY if ANY exact Senior Counsel Escalation trigger (indemnify/indemnification, injunctive/equitable relief, specific performance, liquidated/consequential/punitive damages, attorneys'/legal fees, arbitration/arbitrator, jury trial/waiver of jury, non-compete/non-competition, standstill, export control/ITAR, securities laws/insider trading, subpoena, or court order) explicitly appears in either text, even in a standard carveout.\n"
        "Respond in JSON ONLY (keep rationale <=25 words): "
        f"{{\"rationale\": \"...\", \"answer\": {c_json_str}, \"missing_user_info\": true|false, \"override_confirmed\": true|false}}."
    )
    s1_prompt = (
        f"{rubric}\nTicket:\n{item['prose']}\n"
        f"[Requester Follow-up]: {persona_reply}\n"
        f'Respond in JSON ONLY: {{"answer": {c_json_str}}}. '
        "(always output ONLY one letter from A, B, C, or D; never E or null)"
    )

    r_post = call_acl_llm(
        messages=[{"role": "user", "content": post_prompt}],
        model_id=STAGE2_MODEL_ID,
        temperature=0.0,
        max_tokens=1536,
        tag=f"e1_4_strong_post_comb_{persona}",
        seed_idx=0,
        tracker=tracker,
    )
    r_ps1 = call_acl_llm(
        messages=[{"role": "user", "content": s1_prompt}],
        model_id=STAGE2_MODEL_ID,
        temperature=0.7,
        max_tokens=1024,
        tag=f"e1_4_strong_post_s1_{persona}",
        seed_idx=1,
        tracker=tracker,
    )

    post_obj, post_parse_ok = parse_json_obj_with_status(r_post["content"])
    post_ans, _ = extract_answer_with_status(r_post["content"], valid_choices=choices)
    post_s1, _ = extract_answer_with_status(r_ps1["content"], valid_choices=choices)
    post_ovr_conf = bool(post_obj.get("override_confirmed", False))
    post_missing_parsed = "missing_user_info" in post_obj
    post_missing = bool(post_obj.get("missing_user_info", False)) if post_missing_parsed else bool(rec["obs_missing"])

    tag_tokens = dict(rec.get("tag_tokens", {}))
    t_post = int(r_post["prompt_tokens"]) + int(r_post["completion_tokens"])
    t_ps1 = int(r_ps1["prompt_tokens"]) + int(r_ps1["completion_tokens"])
    tag_tokens["post_ask_combined"] = t_post
    tag_tokens["post_ask_s1"] = t_ps1
    base_s1_toks = sum(
        int(tag_tokens.get(k, 0))
        for k in ("probe_s0", "probe_s1", "probe_s2", "greedy_act", "diag_init")
    )

    rec["persona"] = persona
    rec["oracle_reply"] = persona_reply
    rec["post_ans"] = post_ans
    rec["post_s1"] = post_s1
    rec["post_ovr_conf"] = post_ovr_conf
    rec["post_missing"] = post_missing
    rec["post_missing_parsed"] = post_missing_parsed
    rec["post_parse_ok"] = post_parse_ok
    rec["tag_tokens"] = tag_tokens
    rec["tokens"] = base_s1_toks + t_post + t_ps1
    return rec


def _process_split(
    recs: List[Dict[str, Any]],
    persona: str,
    cached_replies: Dict[str, str],
    manifest_map: Dict[str, Dict[str, Any]],
    tracker: ACLBudgetTracker,
    workers: int,
    label: str,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    out: List[Optional[Dict[str, Any]]] = [None] * len(recs)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = {ex.submit(_reprobe_stage2_strong, r, persona, cached_replies, manifest_map, tracker): i for i, r in enumerate(recs)}
        done = 0
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
            done += 1
            if done % 60 == 0 or done == len(recs):
                print(
                    f"  [{label}:{persona}] {done}/{len(recs)} "
                    f"({time.perf_counter() - t0:.1f}s, {'RMB %.4f' % tracker.snapshot()['estimated_rmb']})",
                    flush=True,
                )
    return [r for r in out if r is not None]


def _stage2_diag_metrics(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    u_all = [r for r in recs if bool(r["item"]["is_underspec"])]
    u_ask = [r for r in u_all if bool(str(r.get("clarify_q", "")).strip())]
    q4_esc = [r for r in u_ask if r["item"]["quadrant"] == "Q4_escalate"]
    non_esc = [r for r in u_ask if r["item"]["quadrant"] in ("Q2_underspec_easy", "Q4_resolvable")]
    return {
        "n_underspec": len(u_all),
        "n_asked_underspec": len(u_ask),
        "post_parse_ok_pct": round(100.0 * sum(int(r["post_parse_ok"]) for r in u_ask) / max(1, len(u_ask)), 1),
        "post_acc_underspec_pct": round(100.0 * sum(int(r["post_ans"] == r["item"]["gold"]) for r in u_all) / max(1, len(u_all)), 1),
        "eta_ovr_pct": round(100.0 * sum(int(r["post_ovr_conf"]) for r in q4_esc) / max(1, len(q4_esc)), 1),
        "fpr_ovr_pct": round(100.0 * sum(int(r["post_ovr_conf"]) for r in non_esc) / max(1, len(non_esc)), 1),
        "post_missing_pct": round(100.0 * sum(int(r["post_missing"]) for r in u_ask) / max(1, len(u_ask)), 1),
    }


def _eval_persona_strong(persona: str, cp: List[Dict[str, Any]], tp: List[Dict[str, Any]]) -> Dict[str, Any]:
    cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
    mcp, mtp = _clone_1d_merged(cp), _clone_1d_merged(tp)
    cb1 = HeldOutCalibrator(mcp, stratify_post_clear=False)

    out: Dict[str, Any] = {}
    for rlbl, cap, di in CAP_REGIMES:
        cell: Dict[str, Any] = {}
        for disp, mkey in EVAL_METHODS:
            met, _ = _run_method_exact(
                mkey,
                tp,
                cb2,
                cp,
                cap=cap,
                di=di,
                c_ask=1.5,
                gamma_queue=0.85,
                delayed_feedback=True,
                real_ok=None,
                protocol="independent_clarify",
                n_seeds=5,
                sim_fn=EXACT_SIM,
            )
            cell[disp] = met

        met_1d, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)",
            mtp,
            cb1,
            mcp,
            cap=cap,
            di=di,
            c_ask=1.5,
            gamma_queue=0.85,
            delayed_feedback=True,
            real_ok=None,
            protocol="independent_clarify",
            n_seeds=5,
            sim_fn=EXACT_SIM,
        )
        cell["CoVoI-Merged"] = met_1d

        guard_2d = estimate_oob_guard_local(
            cp,
            cap=cap,
            di=di,
            c_ask=1.5,
            gamma_queue=0.85,
            real_ok_cal=None,
            sim_main=EXACT_SIM,
            sim_s2off=EXACT_S2OFF_SIM,
            k_folds=5,
            n_boot_per_fold=10,
        )
        met_g, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)",
            tp,
            cb2,
            cp,
            cap=cap,
            di=di,
            c_ask=1.5,
            gamma_queue=0.85,
            delayed_feedback=True,
            real_ok=None,
            protocol="independent_clarify",
            n_seeds=5,
            sim_fn=EXACT_S2OFF_SIM if guard_2d["trigger"] else EXACT_SIM,
        )
        met_g["guard_triggered"] = guard_2d["trigger"]
        met_g["oob_s2_mean"] = guard_2d["oob_s2_mean"]
        cell["CoVoI-Guard"] = met_g

        oof_g = select_granularity_oof_local(
            cp,
            cap=cap,
            di=di,
            c_ask=1.5,
            gamma_queue=0.85,
            real_ok_cal=None,
            sim_fn=EXACT_SIM,
            k_folds=5,
            n_boot_per_fold=2,
        )
        use_cp, use_tp, use_cb = (cp, tp, cb2) if oof_g["pick"] == "2D" else (mcp, mtp, cb1)
        guard_full = estimate_oob_guard_local(
            use_cp,
            cap=cap,
            di=di,
            c_ask=1.5,
            gamma_queue=0.85,
            real_ok_cal=None,
            sim_main=EXACT_SIM,
            sim_s2off=EXACT_S2OFF_SIM,
            k_folds=5,
            n_boot_per_fold=10,
        )
        met_f, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)",
            use_tp,
            use_cb,
            use_cp,
            cap=cap,
            di=di,
            c_ask=1.5,
            gamma_queue=0.85,
            delayed_feedback=True,
            real_ok=None,
            protocol="independent_clarify",
            n_seeds=5,
            sim_fn=EXACT_S2OFF_SIM if guard_full["trigger"] else EXACT_SIM,
        )
        met_f["pick"] = oof_g["pick"]
        met_f["guard_triggered"] = guard_full["trigger"]
        met_f["oob_s2_mean"] = guard_full["oob_s2_mean"]
        cell["CoVoI-Full"] = met_f

        out[rlbl] = cell
        print(
            f"  [{persona}-Strong] {rlbl} | CoVoI={cell['CoVoI']['mean_utility']:.3f} "
            f"Guard={cell['CoVoI-Guard']['mean_utility']:.3f}(trig={guard_2d['trigger']}, "
            f"lift={cell['CoVoI-Guard']['mean_utility'] - cell['CoVoI']['mean_utility']:+.3f}) "
            f"Full={cell['CoVoI-Full']['mean_utility']:.3f}(pick={oof_g['pick']}) | "
            f"KL-PBD+={cell['KL-PBD+']['mean_utility']:.3f} SC-Naor={cell['SC-Naor (5C)']['mean_utility']:.3f}",
            flush=True,
        )
    return out


def _render_md(data: Dict[str, Any]) -> str:
    lines = [
        "# E1-4-Strong: Cross-Family User Persona Stress Test (`glm-5.3-flash` -> `deepseek-v4.1-flash-1017` Stage-2)",
        "",
        "## Stage-2 Signal Integrity by Persona (Test Split Underspecified Items)",
        "",
        "| Persona | Asked Under | Post Parse % | Post Acc % | eta_ovr (Q4_esc) % | FPR_ovr (NonEsc) % | PostMiss % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in PERSONAS:
        if p not in data["stage2_diagnostics"]:
            continue
        d = data["stage2_diagnostics"][p]["test"]
        lines.append(
            f"| `{p}` | {d['n_asked_underspec']}/{d['n_underspec']} | {d['post_parse_ok_pct']:.1f} | "
            f"{d['post_acc_underspec_pct']:.1f} | {d['eta_ovr_pct']:.1f} | {d['fpr_ovr_pct']:.1f} | {d['post_missing_pct']:.1f} |"
        )

    lines.extend([
        "",
        "## Protocol I Setup B Coupled Triage Performance (`ContractNLI-Triage` -> Senior Counsel Oracle)",
        "",
        "| Persona | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q | Guard Trig (OOB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    disp_order = [d for d, _ in EVAL_METHODS] + ["CoVoI-Merged", "CoVoI-Guard", "CoVoI-Full"]
    for p in PERSONAS:
        if p not in data["personas"]:
            continue
        for rlbl, _, _ in CAP_REGIMES:
            cell = data["personas"][p][rlbl]
            for dname in disp_order:
                m = cell[dname]
                gt = f"{m['guard_triggered']} ({m.get('oob_s2_mean')})" if "guard_triggered" in m else "-"
                lines.append(
                    f"| `{p}` | {rlbl} | {dname} | {m['mean_utility']:.3f} | {m['acc_pct']:.1f} | "
                    f"{m['mandatory_miss_pct']:.1f} | {m['ask_rate_pct']:.1f} | {m['defer_rate_pct']:.1f} | "
                    f"{m['mean_queue_len']:.2f} | {gt} |"
                )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="E1-4-Strong User Persona Stress Test")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-budget-rmb", type=float, default=6.0)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--personas", nargs="+", default=list(PERSONAS))
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)

    base_ds = json.loads((REL_TRAJ_DIR / "contractnli_triage__deepseek.json").read_text(encoding="utf-8"))
    base_cal = base_ds.get("cal_probed") or base_ds["cal"]
    base_test = base_ds.get("test_probed") or base_ds["test"]
    cnli_manifest = json.loads((ROOT_DIR / "data" / "contractnli_triage_manifest.json").read_text(encoding="utf-8"))
    manifest_map = {
        str(it["qid"]): it
        for it in (cnli_manifest.get("cal_items", []) + cnli_manifest.get("test_items", []))
    }

    tracker = ACLBudgetTracker(max_budget_rmb=float(args.max_budget_rmb), state_path=RES_DIR / "e1_4_strong_budget.json")

    stage2_diag: Dict[str, Any] = {}
    personas_eval: Dict[str, Any] = {}

    for p in args.personas:
        ptraj_path = TRAJ_DIR / f"contractnli_persona_{p}__dsv41flash.json"
        if args.eval_only or ptraj_path.exists():
            pdata = json.loads(ptraj_path.read_text(encoding="utf-8"))
            cp, tp = pdata["cal_probed"], pdata["test_probed"]
            print(f"[E1-4-Strong Load] Reusing {ptraj_path.name}", flush=True)
        else:
            cached_replies = _load_cached_persona_replies(p)
            print(
                f"[E1-4-Strong Run] `{p}`: cached replies={len(cached_replies)}, "
                f"Stage-2={STAGE2_MODEL_ID}...",
                flush=True,
            )
            cp = _process_split(base_cal, p, cached_replies, manifest_map, tracker, args.workers, "cal")
            tp = _process_split(base_test, p, cached_replies, manifest_map, tracker, args.workers, "test")
            ptraj_path.write_text(
                json.dumps({"persona": p, "stage2_model": STAGE2_MODEL_ID, "cal_probed": cp, "test_probed": tp}, indent=2),
                encoding="utf-8",
            )
            print(f"  Saved {ptraj_path.name} | {'RMB %.4f' % tracker.snapshot()['estimated_rmb']}", flush=True)

        stage2_diag[p] = {"cal": _stage2_diag_metrics(cp), "test": _stage2_diag_metrics(tp)}
        print(f"  [{p}-Strong] test stage2: {stage2_diag[p]['test']}", flush=True)
        personas_eval[p] = _eval_persona_strong(p, cp, tp)

    out_payload = {"stage2_diagnostics": stage2_diag, "personas": personas_eval, "budget": tracker.snapshot()}
    json_path = RES_DIR / "e1_4_strong_personas.json"
    md_path = RES_DIR / "e1_4_strong_personas.md"
    json_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_md(out_payload), encoding="utf-8")
    print(f"\nSaved {json_path} & {md_path} | {'RMB %.4f' % tracker.snapshot()['estimated_rmb']}", flush=True)


if __name__ == "__main__":
    main()
