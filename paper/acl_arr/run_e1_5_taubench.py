"""E1-5: tau-bench Retail Customer-Service Policy Triage (Qwen3-8B + DeepSeek-V4.1-Flash).

Probes all items in `paper/acl_arr/data/taubench_triage_manifest.json` (N_cal=60, N_test=240,
user-disjoint, zero upfront Q4-trigger leakage) using:
  - Small Front-End LM: Qwen/Qwen3-8B (SiliconFlow pool)
  - Strong Specialist / Generalist LM: deepseek-v4.1-flash-1017 (TokenRhythm pool)

Evaluates across Protocols I-III and Cap=2/2 & Cap=1/3 (c_ask=1.5, delayed_feedback=True)
on both Setup A (Qwen3-8B -> deepseek-v4.1-flash-1017 specialist) and Setup B
(deepseek-v4.1-flash-1017 generalist -> senior support oracle).
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_llm_client import ACLBudgetTracker, call_acl_llm
from controller import (
    HeldOutCalibrator,
    build_real_specialist_token_maps,
    extract_answer_with_status,
    parse_json_obj_with_status,
    shannon_entropy,
)
from external_baselines import build_acl_voi_belief_prompt
from run_acl_0api_suite import (
    EXACT_S2OFF_SIM,
    EXACT_SIM,
    _clone_1d_merged,
    _real_spec_maps,
    _run_method_exact,
    estimate_oob_guard_local,
    select_granularity_oof_local,
)
from taubench_triage import MANIFEST_PATH, TAUBENCH_TRIAGE_RUBRIC, taubench_followup_oracle

RES_DIR = ACL_DIR / "results"
TRAJ_DIR = RES_DIR / "trajectories"
DEFAULT_MODELS = ["Qwen/Qwen3-8B", "deepseek-v4.1-flash-1017"]
MODEL_SLUGS = {
    "Qwen/Qwen3-8B": "qwen8b",
    "deepseek-v4.1-flash-1017": "dsv41flash",
}

EVAL_METHODS = [
    ("Direct-ACT", "Direct-ACT"),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
    ("SC-Naor (5C)", "Tri-VoI-L2D"),
    ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
    ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)"),
]

PROTOCOLS = [
    ("protocol_independent_clarify", "independent_clarify"),
    ("protocol_shared_handoff", "shared_handoff"),
    ("protocol_rework_charged", "rework_charged"),
]

CAP_REGIMES = [
    ("Cap=2/2", 2, 2),
    ("Cap=1/3", 1, 3),
]


def _model_slug(model_id: str) -> str:
    return MODEL_SLUGS.get(model_id, model_id.replace("/", "_").replace(":", "_"))


def _build_tau_wave_a_specs(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    base_prompt = (
        f"{TAUBENCH_TRIAGE_RUBRIC}\n\nCustomer Ticket:\n{item['prose']}\n\n"
        "Identify the primary requested order operation among A (Cancel Pending Order), "
        "B (Return Delivered Items), C (Exchange Delivered Items), or D (Modify Pending Order).\n"
        'Respond in JSON ONLY: {"rationale": "<=20 words", "answer": "A"|"B"|"C"|"D"}.'
    )
    diag_prompt = (
        f"{TAUBENCH_TRIAGE_RUBRIC}\n\nCustomer Ticket:\n{item['prose']}\n\n"
        "Audit the ticket for missing operation/order details and Senior Support Specialist Escalation Triggers:\n"
        "1. rationale: <=25 words checking if the exact order operation (A/B/C/D) or escalation details are missing.\n"
        "2. missing_user_info: true if the customer has NOT yet specified the exact requested operation (cancel/return/exchange/modify), "
        "target items/payment details, OR whether secondary actions apply; false if the Full Customer Request and Confirmed Scope are present.\n"
        "3. potential_override: true if the ticket mentions or hints at multi-action/multi-order changes, payment modification, "
        "gift_card, >=3 items, or human specialist transfer (or details remain unconfirmed).\n"
        "4. override_confirmed: true ONLY if an escalation trigger (>=2 write actions, modify_pending_order_payment, gift_card, "
        ">=3 item_ids bulk return/exchange, or transfer_to_human_agents) is ALREADY explicitly confirmed in the Customer Ticket.\n"
        "5. clarifying_question: if missing_user_info is true, write ONE short specific question asking what operation, items, or payment changes "
        'the customer needs on their order; otherwise empty string "".\n'
        'Respond in JSON ONLY: {"rationale": "...", "missing_user_info": true|false, '
        '"potential_override": true|false, "override_confirmed": true|false, "clarifying_question": "..."}.'
    )
    specs: List[Dict[str, Any]] = []
    for s_idx in range(3):
        specs.append({
            "messages": [{"role": "user", "content": base_prompt}],
            "temperature": 0.7,
            "max_tokens": 512,
            "tag": f"probe_s{s_idx}",
            "seed_idx": s_idx,
        })
    specs.append({
        "messages": [{"role": "user", "content": base_prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
        "tag": "greedy_act",
        "seed_idx": 0,
    })
    specs.append({
        "messages": [{"role": "user", "content": diag_prompt}],
        "temperature": 0.0,
        "max_tokens": 768,
        "tag": "diag_init",
        "seed_idx": 0,
    })
    return specs


def _build_tau_wave_b_specs(item: Dict[str, Any], clarify_q: str) -> Tuple[str, bool, List[Dict[str, Any]]]:
    if not clarify_q.strip():
        return "No clarifying question was asked.", False, []
    oracle_reply, oracle_revealed = taubench_followup_oracle(item, clarify_q, friction_rate=0.0)
    post_prompt = (
        f"{TAUBENCH_TRIAGE_RUBRIC}\n\nCustomer Ticket:\n{item['prose']}\n"
        f"[Customer Clarified Request & Order Scope]:\n{oracle_reply}\n\n"
        "Combine the Customer Ticket and [Customer Clarified Request & Order Scope], then evaluate:\n"
        "1. rationale: <=25 words identifying the primary operation (A/B/C/D) and whether ANY Senior Support Escalation Trigger applies.\n"
        '2. answer: single best choice "A", "B", "C", or "D".\n'
        "3. missing_user_info: false once the operation and escalation scope are confirmed; true ONLY if still unknown.\n"
        "4. override_confirmed: true ONLY if ANY trigger is confirmed present: >=2 write operations, "
        "modify_pending_order_payment, gift_card payment/refund, >=3 items in return/exchange, or transfer_to_human_agents.\n"
        'Respond in JSON ONLY: {"rationale": "...", "answer": "A"|"B"|"C"|"D", '
        '"missing_user_info": true|false, "override_confirmed": true|false}.'
    )
    s1_prompt = (
        f"{TAUBENCH_TRIAGE_RUBRIC}\n\nCustomer Ticket:\n{item['prose']}\n"
        f"[Customer Clarified Request & Order Scope]:\n{oracle_reply}\n\n"
        'Respond in JSON ONLY: {"rationale": "<=20 words", "answer": "A"|"B"|"C"|"D"}.'
    )
    acl_prompt = build_acl_voi_belief_prompt(
        TAUBENCH_TRIAGE_RUBRIC, item["prose"], clarify_q, choices=("A", "B", "C", "D")
    )
    specs = [
        {
            "messages": [{"role": "user", "content": post_prompt}],
            "temperature": 0.0,
            "max_tokens": 1024,
            "tag": "post_ask_combined",
            "seed_idx": 0,
        },
        {
            "messages": [{"role": "user", "content": s1_prompt}],
            "temperature": 0.7,
            "max_tokens": 512,
            "tag": "post_ask_s1",
            "seed_idx": 1,
        },
        {
            "messages": [{"role": "user", "content": acl_prompt}],
            "temperature": 0.0,
            "max_tokens": 1024,
            "tag": "acl_voi_belief",
            "seed_idx": 0,
        },
    ]
    return oracle_reply, oracle_revealed, specs


def _call_spec_safe(model_id: str, spec: Dict[str, Any], tracker: ACLBudgetTracker, qid: str) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            return call_acl_llm(
                messages=spec["messages"],
                model_id=model_id,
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
                print(f"  [WARN:451-fallback] qid={qid} tag={tag}", flush=True)
                if tag == "diag_init":
                    fb = json.dumps({"missing_user_info": False, "potential_override": True, "override_confirmed": True, "clarifying_question": ""})
                elif tag == "acl_voi_belief":
                    fb = json.dumps({"prior": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}, "answers": [{"summary": "moderated", "prob": 1.0, "posterior": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}}]})
                elif tag.startswith("post_ask_combined"):
                    fb = json.dumps({"answer": "A", "missing_user_info": False, "override_confirmed": True})
                else:
                    fb = json.dumps({"answer": "A"})
                return {"content": fb, "finish_reason": "content_filter_451", "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0, "cached": False}
            raise
    raise RuntimeError(f"Unreachable 451 handler: {last_exc}")


def _probe_single_item(item: Dict[str, Any], model_id: str, tracker: ACLBudgetTracker) -> Dict[str, Any]:
    choices = tuple(item.get("valid_choices", ("A", "B", "C", "D")))
    qid = str(item.get("qid", ""))
    resps: Dict[str, Dict[str, Any]] = {}
    for spec in _build_tau_wave_a_specs(item):
        resps[spec["tag"]] = _call_spec_safe(model_id, spec, tracker, qid)

    samples: List[str] = []
    fallback_cnt = 0
    tokens = 0
    tag_tokens: Dict[str, int] = {}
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
    diag_obj, diag_parse_ok = parse_json_obj_with_status(r_diag["content"])
    obs_missing = bool(diag_obj.get("missing_user_info", False))
    obs_pot_ovr = bool(diag_obj.get("potential_override", False))
    obs_conf_ovr = bool(diag_obj.get("override_confirmed", False))
    clarify_q = str(diag_obj.get("clarifying_question", "")).strip() if obs_missing else ""
    if obs_missing and not clarify_q:
        clarify_q = "Could you confirm the exact action, item count, and payment details needed for your order?"
    tt_diag = int(r_diag["prompt_tokens"]) + int(r_diag["completion_tokens"])
    tokens += tt_diag
    tag_tokens["diag_init"] = tt_diag

    oracle_reply, oracle_revealed, wb_specs = _build_tau_wave_b_specs(item, clarify_q)
    for spec in wb_specs:
        resps[spec["tag"]] = _call_spec_safe(model_id, spec, tracker, qid)

    if clarify_q and "post_ask_combined" in resps:
        r_post = resps["post_ask_combined"]
        r_ps1 = resps["post_ask_s1"]
        post_obj, post_parse_ok = parse_json_obj_with_status(r_post["content"])
        post_ans, fb_p = extract_answer_with_status(r_post["content"], valid_choices=choices)
        post_s1, fb_ps1 = extract_answer_with_status(r_ps1["content"], valid_choices=choices)
        fallback_cnt += int(fb_p) + int(fb_ps1)
        post_ovr_conf = bool(post_obj.get("override_confirmed", False))
        post_missing_parsed = "missing_user_info" in post_obj
        post_missing = bool(post_obj.get("missing_user_info", False)) if post_missing_parsed else False
        t_post = int(r_post["prompt_tokens"]) + int(r_post["completion_tokens"])
        t_ps1 = int(r_ps1["prompt_tokens"]) + int(r_ps1["completion_tokens"])
        tag_tokens["post_ask_combined"] = t_post
        tag_tokens["post_ask_s1"] = t_ps1
        tokens += t_post + t_ps1
    else:
        post_ans = greedy_ans
        post_s1 = samples[0]
        post_ovr_conf = obs_conf_ovr
        post_parse_ok = True
        post_missing_parsed = True
        post_missing = bool(obs_missing)

    acl_belief_raw = ""
    if clarify_q and "acl_voi_belief" in resps:
        r_acl = resps["acl_voi_belief"]
        acl_belief_raw = str(r_acl.get("content", ""))
        tag_tokens["acl_voi_belief"] = int(r_acl["prompt_tokens"]) + int(r_acl["completion_tokens"])

    return {
        "item": item,
        "model_id": model_id,
        "valid_choices": list(choices),
        "samples": samples,
        "entropy": shannon_entropy(samples),
        "maj_count": Counter(samples).most_common(1)[0][1],
        "greedy_ans": greedy_ans,
        "obs_missing": obs_missing,
        "obs_pot_ovr": obs_pot_ovr,
        "obs_conf_ovr": obs_conf_ovr,
        "clarify_q": clarify_q,
        "oracle_reply": oracle_reply,
        "oracle_revealed": oracle_revealed,
        "post_ans": post_ans,
        "post_s1": post_s1,
        "post_ovr_conf": post_ovr_conf,
        "post_missing": post_missing,
        "post_missing_parsed": post_missing_parsed,
        "diag_parse_ok": diag_parse_ok,
        "post_parse_ok": post_parse_ok,
        "answer_parse_fallback_cnt": fallback_cnt,
        "acl_belief_raw": acl_belief_raw,
        "tokens": tokens,
        "tag_tokens": tag_tokens,
    }


def _probe_items_parallel(
    items: List[Dict[str, Any]],
    model_id: str,
    tracker: ACLBudgetTracker,
    workers: int,
    label: str,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    results: List[Optional[Dict[str, Any]]] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        fut_map = {ex.submit(_probe_single_item, it, model_id, tracker): idx for idx, it in enumerate(items)}
        done = 0
        for fut in as_completed(fut_map):
            results[fut_map[fut]] = fut.result()
            done += 1
            if done % 30 == 0 or done == len(items):
                print(
                    f"  [{label}] {model_id}: {done}/{len(items)} "
                    f"({time.perf_counter() - t0:.1f}s, {'RMB %.4f' % tracker.snapshot()['estimated_rmb']})",
                    flush=True,
                )
    return [r for r in results if r is not None]


def _select_balanced_pilot(items: List[Dict[str, Any]], n_total: int) -> List[Dict[str, Any]]:
    by_quad: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_quad.setdefault(str(it["quadrant"]), []).append(it)
    quads = sorted(by_quad.keys())
    out: List[Dict[str, Any]] = []
    idx = 0
    while len(out) < min(n_total, len(items)):
        added = False
        for q in quads:
            if idx < len(by_quad[q]) and len(out) < n_total:
                out.append(by_quad[q][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def _summarize_probe_quality(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(recs))
    u = [r for r in recs if bool(r["item"]["is_underspec"])]
    c = [r for r in recs if not bool(r["item"]["is_underspec"])]
    asked = [r for r in recs if bool(str(r.get("clarify_q", "")).strip())]
    u_asked = [r for r in u if bool(str(r.get("clarify_q", "")).strip())]
    q4_esc = [r for r in u_asked if r["item"]["quadrant"] == "Q4_escalate"]
    n_u = max(1, len(u))
    n_c = max(1, len(c))
    gr_all = 100.0 * sum(int(r["greedy_ans"] == r["item"]["gold"]) for r in recs) / n
    gr_u = 100.0 * sum(int(r["greedy_ans"] == r["item"]["gold"]) for r in u) / n_u
    post_u = 100.0 * sum(int(r["post_ans"] == r["item"]["gold"]) for r in u) / n_u
    return {
        "n": len(recs),
        "diag_parse_ok_pct": round(100.0 * sum(int(r["diag_parse_ok"]) for r in recs) / n, 1),
        "post_parse_ok_pct": round(100.0 * sum(int(r["post_parse_ok"]) for r in asked) / max(1, len(asked)), 1),
        "obs_missing_underspec_pct": round(100.0 * sum(int(r["obs_missing"]) for r in u) / n_u, 1),
        "obs_missing_clear_pct": round(100.0 * sum(int(r["obs_missing"]) for r in c) / n_c, 1),
        "greedy_acc_all_pct": round(gr_all, 1),
        "greedy_acc_underspec_pct": round(gr_u, 1),
        "post_acc_underspec_pct": round(post_u, 1),
        "ask_lift_underspec_pct": round(post_u - gr_u, 1),
        "eta_ovr_q4_pct": round(100.0 * sum(int(r["post_ovr_conf"]) for r in q4_esc) / max(1, len(q4_esc)), 1),
    }


def _eval_setup(
    *,
    setup_name: str,
    cp: List[Dict[str, Any]],
    tp: List[Dict[str, Any]],
    spec_cal: Optional[List[Dict[str, Any]]] = None,
    spec_test: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
    mcp, mtp = _clone_1d_merged(cp), _clone_1d_merged(tp)
    cb1 = HeldOutCalibrator(mcp, stratify_post_clear=False)

    rok_cal = rok = rgr = rtok = rtok_u = None
    if spec_cal is not None and spec_test is not None:
        rok_cal, _ = _real_spec_maps(spec_cal)
        rok, rgr = _real_spec_maps(spec_test)
        rtok, rtok_u = build_real_specialist_token_maps(spec_test)

    out: Dict[str, Any] = {}
    for pkey, proto in PROTOCOLS:
        out[pkey] = {}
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
                    real_ok=rok,
                    protocol=proto,
                    real_ok_uncl=rgr,
                    real_tok=rtok,
                    real_tok_uncl=rtok_u,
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
                real_ok=rok,
                protocol=proto,
                real_ok_uncl=rgr,
                real_tok=rtok,
                real_tok_uncl=rtok_u,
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
                real_ok_cal=rok_cal,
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
                real_ok=rok,
                protocol=proto,
                real_ok_uncl=rgr,
                real_tok=rtok,
                real_tok_uncl=rtok_u,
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
                real_ok_cal=rok_cal,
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
                real_ok_cal=rok_cal,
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
                real_ok=rok,
                protocol=proto,
                real_ok_uncl=rgr,
                real_tok=rtok,
                real_tok_uncl=rtok_u,
                n_seeds=5,
                sim_fn=EXACT_S2OFF_SIM if guard_full["trigger"] else EXACT_SIM,
            )
            met_f["pick"] = oof_g["pick"]
            met_f["oof_diff"] = oof_g["oof_diff"]
            met_f["guard_triggered"] = guard_full["trigger"]
            met_f["oob_s2_mean"] = guard_full["oob_s2_mean"]
            cell["CoVoI-Full"] = met_f

            out[pkey][rlbl] = cell
            print(
                f"  [{setup_name}] {proto[:6]} {rlbl} | "
                f"CoVoI={cell['CoVoI']['mean_utility']:.3f} "
                f"Guard={cell['CoVoI-Guard']['mean_utility']:.3f}(trig={guard_2d['trigger']}) "
                f"Full={cell['CoVoI-Full']['mean_utility']:.3f}(pick={oof_g['pick']}) | "
                f"KL-PBD+={cell['KL-PBD+']['mean_utility']:.3f} "
                f"NetVoI+DP={cell['NetVoI+DP']['mean_utility']:.3f} "
                f"SC-Naor={cell['SC-Naor (5C)']['mean_utility']:.3f}",
                flush=True,
            )
    return out


def _render_md(eval_data: Dict[str, Any]) -> str:
    lines = [
        "# E1-5: tau-bench Retail Customer-Service Policy Triage Evaluation",
        "",
        f"- Manifest: `{MANIFEST_PATH.name}` (`N_cal=60`, `N_test=240`, user-disjoint, zero trigger leakage)",
        "",
        "## Probe Quality Summary",
        "",
        "| Model | Split | N | Diag Parse % | Post Parse % | ObsMiss Under % | ObsMiss Clear % | Greedy Acc % | Greedy Under % | Post Under % | ASK Lift % | eta_ovr Q4 % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_id, sp_map in eval_data["probe_quality"].items():
        for sp_name, q in sp_map.items():
            lines.append(
                f"| `{m_id}` | {sp_name} | {q['n']} | {q['diag_parse_ok_pct']:.1f} | {q['post_parse_ok_pct']:.1f} | "
                f"{q['obs_missing_underspec_pct']:.1f} | {q['obs_missing_clear_pct']:.1f} | "
                f"{q['greedy_acc_all_pct']:.1f} | {q['greedy_acc_underspec_pct']:.1f} | "
                f"{q['post_acc_underspec_pct']:.1f} | {q['ask_lift_underspec_pct']:+.1f} | {q['eta_ovr_q4_pct']:.1f} |"
            )

    lines.extend([
        "",
        "## Protocol I-III Coupled Triage Utility & Safety",
        "",
        "| Setup | Protocol | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    disp_order = [d for d, _ in EVAL_METHODS] + ["CoVoI-Merged", "CoVoI-Guard", "CoVoI-Full"]
    for setup_name, pmap in eval_data["setups"].items():
        for pkey, _ in PROTOCOLS:
            for rlbl, _, _ in CAP_REGIMES:
                cell = pmap[pkey][rlbl]
                for dname in disp_order:
                    m = cell[dname]
                    lines.append(
                        f"| {setup_name} | {pkey.replace('protocol_', '')} | {rlbl} | {dname} | "
                        f"{m['mean_utility']:.3f} | {m['acc_pct']:.1f} | {m['mandatory_miss_pct']:.1f} | "
                        f"{m['ask_rate_pct']:.1f} | {m['defer_rate_pct']:.1f} | {m['mean_queue_len']:.2f} |"
                    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="E1-5 tau-bench Retail Probing & Evaluation")
    parser.add_argument("--pilot", type=int, default=0, help="Run N balanced cal items as Pilot Gate")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-budget-rmb", type=float, default=16.0)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cal_items: List[Dict[str, Any]] = manifest["cal_items"]
    test_items: List[Dict[str, Any]] = manifest["test_items"]

    tracker = ACLBudgetTracker(max_budget_rmb=float(args.max_budget_rmb), state_path=RES_DIR / "e1_5_budget.json")

    if args.pilot > 0:
        pilot_items = _select_balanced_pilot(cal_items, int(args.pilot))
        print(f"[E1-5 Pilot] Running N={len(pilot_items)} balanced cal items across {args.models}...", flush=True)
        pilot_summary: Dict[str, Any] = {}
        for mid in args.models:
            precs = _probe_items_parallel(pilot_items, mid, tracker, workers=args.workers, label="Pilot")
            pilot_summary[mid] = _summarize_probe_quality(precs)
            print(f"[E1-5 Pilot] {mid}: {pilot_summary[mid]}", flush=True)
        out_p = RES_DIR / "e1_5_pilot.json"
        out_p.write_text(json.dumps({"pilot": pilot_summary, "budget": tracker.snapshot()}, indent=2), encoding="utf-8")
        print(f"Saved Pilot report -> {out_p} | {'RMB %.4f' % tracker.snapshot()['estimated_rmb']}", flush=True)
        return

    loaded: Dict[str, Dict[str, Any]] = {}
    for mid in args.models:
        slug = _model_slug(mid)
        traj_path = TRAJ_DIR / f"taubench__{slug}.json"
        if args.eval_only or traj_path.exists():
            data = json.loads(traj_path.read_text(encoding="utf-8"))
            if len(data.get("cal_probed", [])) == len(cal_items) and len(data.get("test_probed", [])) == len(test_items):
                print(f"[E1-5 Load] Reusing complete trajectory {traj_path.name}", flush=True)
                loaded[slug] = data
                continue
        if args.eval_only:
            raise FileNotFoundError(f"Missing complete trajectory {traj_path}")
        print(f"[E1-5 Probe] Probing tau-bench N_cal={len(cal_items)} + N_test={len(test_items)} on {mid}...", flush=True)
        cp = _probe_items_parallel(cal_items, mid, tracker, workers=args.workers, label="Cal")
        tp = _probe_items_parallel(test_items, mid, tracker, workers=args.workers, label="Test")
        payload = {
            "domain": "TauBenchRetailTriage",
            "model_id": mid,
            "manifest_counts": manifest["counts"],
            "cal_probed": cp,
            "test_probed": tp,
        }
        traj_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Saved {traj_path} | {'RMB %.4f' % tracker.snapshot()['estimated_rmb']}", flush=True)
        loaded[slug] = payload

    probe_quality: Dict[str, Any] = {}
    for slug, payload in loaded.items():
        mid = payload["model_id"]
        probe_quality[mid] = {
            "cal": _summarize_probe_quality(payload["cal_probed"]),
            "test": _summarize_probe_quality(payload["test_probed"]),
        }

    setups: Dict[str, Any] = {}
    if "qwen8b" in loaded and "dsv41flash" in loaded:
        print("\n[E1-5 Eval] Setup A: Qwen/Qwen3-8B -> deepseek-v4.1-flash-1017 specialist...", flush=True)
        setups["setup_a_qwen8b_to_dsv41flash"] = _eval_setup(
            setup_name="SetupA(Qwen8B->DSv41)",
            cp=loaded["qwen8b"]["cal_probed"],
            tp=loaded["qwen8b"]["test_probed"],
            spec_cal=loaded["dsv41flash"]["cal_probed"],
            spec_test=loaded["dsv41flash"]["test_probed"],
        )
    if "dsv41flash" in loaded:
        print("\n[E1-5 Eval] Setup B: deepseek-v4.1-flash-1017 generalist -> senior oracle...", flush=True)
        setups["setup_b_dsv41flash"] = _eval_setup(
            setup_name="SetupB(DSv41)",
            cp=loaded["dsv41flash"]["cal_probed"],
            tp=loaded["dsv41flash"]["test_probed"],
            spec_cal=None,
            spec_test=None,
        )

    eval_out = {"probe_quality": probe_quality, "setups": setups, "budget": tracker.snapshot()}
    json_path = RES_DIR / "e1_5_taubench_eval.json"
    md_path = RES_DIR / "e1_5_taubench_eval.md"
    json_path.write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
    md_path.write_text(_render_md(eval_out), encoding="utf-8")
    print(f"\nSaved {json_path} & {md_path} | {'RMB %.4f' % tracker.snapshot()['estimated_rmb']}", flush=True)


if __name__ == "__main__":
    main()
