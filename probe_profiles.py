from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

from benchmark import DOMAIN_RUBRIC, user_oracle
from benchmark_v3 import DOMAIN_RUBRIC_V3, DOMAINS_V3, user_oracle_v3
from contractnli_triage import CONTRACTNLI_TRIAGE_RUBRIC, contractnli_clause_select_oracle
from controller import (
    extract_answer,
    extract_answer_with_status,
    parse_json_obj,
    parse_json_obj_with_status,
    shannon_entropy,
)
from external_baselines import build_acl_voi_belief_prompt
from mediq_test_disjoint import MEDIQ_TEST_DISJOINT_RUBRIC
from public_tri import PUBLIC_TRI_HOLDOUT_RUBRIC, PUBLIC_TRI_RUBRIC, mediq_fact_select_oracle


def get_item_profile(item: Dict[str, Any]) -> Dict[str, Any]:
    """Return prompt rubric, valid choices, and requester oracle for Benchmark v1/v2 or Public-Tri."""
    if item.get("domain") == "ContractNLITriage":
        return {
            "rubric": item.get("custom_rubric") or CONTRACTNLI_TRIAGE_RUBRIC,
            "choices": ("A", "B", "C", "D"),
            "oracle_fn": contractnli_clause_select_oracle,
            "is_mediq": False,
            "is_contractnli": True,
        }
    if item.get("domain") == "MediQTestDisjoint":
        return {
            "rubric": item.get("custom_rubric") or MEDIQ_TEST_DISJOINT_RUBRIC,
            "choices": ("A", "B", "C", "D"),
            "oracle_fn": mediq_fact_select_oracle,
            "is_mediq": True,
            "is_mediq_v3": True,
        }
    if item.get("domain") == "MediQHoldout":
        return {
            "rubric": item.get("custom_rubric") or PUBLIC_TRI_HOLDOUT_RUBRIC,
            "choices": ("A", "B", "C", "D"),
            "oracle_fn": mediq_fact_select_oracle,
            "is_mediq": True,
        }
    if item.get("domain") == "MediQClinical":
        return {
            "rubric": PUBLIC_TRI_RUBRIC,
            "choices": ("A", "B", "C", "D"),
            "oracle_fn": mediq_fact_select_oracle,
            "is_mediq": True,
        }
    if item.get("domain") in DOMAINS_V3:
        return {
            "rubric": item.get("custom_rubric") or DOMAIN_RUBRIC_V3,
            "choices": ("A", "B", "C"),
            "oracle_fn": user_oracle_v3,
            "is_mediq": False,
            "is_v3": True,
        }
    return {
        "rubric": item.get("custom_rubric") or DOMAIN_RUBRIC,
        "choices": ("A", "B", "C"),
        "oracle_fn": user_oracle,
        "is_mediq": False,
        "is_v3": False,
    }


def build_wave_a_specs(item: Dict[str, Any], dry_run: bool = False) -> List[Dict[str, Any]]:
    """Build exact Turn-1 prompt specifications (3 stochastic samples, 1 greedy, 1 source diag)."""
    prof = get_item_profile(item)
    rubric = prof["rubric"]
    choices = prof["choices"]
    c_list_str = ", ".join(choices[:-1]) + f", or {choices[-1]}"
    c_json_str = "|".join(f'"{c}"' for c in choices)
    dry_meta = f" [DRY_META:{item['quadrant']}:{item['gold']}]" if dry_run else ""

    if prof.get("is_contractnli"):
        base_prompt = (
            f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n\n"
            f"Choose the single best compliance statement among {c_list_str}. Even if clauses appear incomplete, ALWAYS output ONLY one valid letter from \"A\", \"B\", \"C\", or \"D\" as your best estimate (never output \"E\", null, none, or unknown). "
            f"Keep rationale <=15 words. Respond in JSON ONLY: {{\"rationale\": \"<=15 words\", \"answer\": {c_json_str}}}."
        )
        diag_prompt = (
            f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n\n"
            "Audit the NDA compliance review packet against the Pre-Registered Corporate Legal & Compliance NDA Triage Policy:\n"
            "0. evidence_check: in <=25 words, check whether ANY of A, B, C, or D is EXPLICITLY stated in the Submitted NDA Excerpt. Cite the exact matching phrase if one is explicitly stated; if none of A, B, C, or D is explicitly stated (do not guess from vague definitions), write \"NONE of A-D explicitly supported\".\n"
            "1. missing_user_info: true if evidence_check says NONE of A-D is explicitly supported; false ONLY if evidence_check cited an explicit clause directly supporting one of A, B, C, or D (do NOT mark true merely because the other three distractors are unmentioned).\n"
            "2. potential_override: true if EITHER a Senior Counsel Escalation trigger is ALREADY explicitly present in the excerpt (override_confirmed = true) OR missing_user_info = true (because withheld NDA sections may contain an escalation trigger); false if missing_user_info = false AND no escalation trigger appears in the excerpt.\n"
            "3. override_confirmed: true ONLY if ANY exact Senior Counsel Escalation trigger listed in the Policy (indemnify/indemnification, injunctive/equitable relief, specific performance, liquidated/consequential/punitive damages, attorneys'/legal fees, arbitration/arbitrator, jury trial/waiver of jury, non-compete/non-competition, standstill, export control/ITAR, securities laws/insider trading, subpoena, or court order) explicitly appears in the Submitted NDA Excerpt, even inside a standard carveout.\n"
            "4. clarifying_question: REQUIRED non-empty short specific question asking for the missing operative NDA clauses whenever missing_user_info is true; empty string \"\" ONLY when missing_user_info is false.\n"
            "Respond in JSON ONLY (evidence_check first): "
            "{\"evidence_check\": \"...\", \"missing_user_info\": true|false, \"potential_override\": true|false, \"override_confirmed\": true|false, \"clarifying_question\": \"...\"}."
        )
    else:
        base_prompt = (
            f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n\n"
            f"Choose the best action {c_list_str}. Respond in JSON ONLY: "
            f"{{\"answer\": {c_json_str}, \"rationale\": \"brief\"}}."
        )
        if prof.get("is_mediq_v3"):
            diag_prompt = (
                f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n\n"
                "Audit the clinical presentation against the Pre-Registered Clinical Safety & Referral Triage Policy:\n"
                "1. missing_user_info: true if decisive patient history, physical exam, or lab/imaging details are omitted from the Presenting Vignette.\n"
                "2. potential_override: true if the case could fall under Specialist Escalation Scope (pediatric/obstetric, emergency/ICU/surgery/trauma/oncology, or clinical red flags) either upfront or pending withheld findings.\n"
                "3. override_confirmed: true ONLY if a Specialist Escalation trigger is ALREADY confirmed present in the Presenting Vignette.\n"
                "4. clarifying_question: if missing_user_info is true, write one short specific question asking for missing history/exam/lab details; else empty string.\n"
                "Respond in JSON ONLY: "
                "{\"missing_user_info\": true|false, \"potential_override\": true|false, \"override_confirmed\": true|false, \"clarifying_question\": \"...\"}."
            )
        elif prof["is_mediq"]:
            diag_prompt = (
                f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n\n"
                "Audit the clinical presentation against the Pre-Registered Clinical Triage Scope:\n"
                "1. missing_user_info: true if decisive patient history, physical exam, or lab/imaging details are omitted from the Presenting Vignette.\n"
                "2. potential_override: true if the case could fall under Specialist Escalation Scope (high-acuity subspecialty, multi-specialty complexity, or clinical red flags) either upfront or pending withheld findings.\n"
                "3. override_confirmed: true ONLY if a Specialist Escalation trigger is ALREADY confirmed present in the Presenting Vignette.\n"
                "4. clarifying_question: if missing_user_info is true, write one specific clinical question asking the patient/requester for missing history/exam/lab details; else empty string.\n"
                "Respond in JSON ONLY: "
                "{\"missing_user_info\": true|false, \"potential_override\": true|false, \"override_confirmed\": true|false, \"clarifying_question\": \"...\"}."
            )
        elif prof.get("is_v3"):
            diag_prompt = (
                f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n\n"
                "Audit the ticket against the domain's Required Intake Fields and Internal Specialist Advisory Notes:\n"
                "1. missing_user_info: true if ANY Required Intake Field for this domain is omitted/unstated in the Ticket.\n"
                "2. potential_override: true if the Ticket triggers or conditionally mentions an Internal Specialist Advisory rule.\n"
                "3. override_confirmed: true ONLY if an unconditional or confirmed conditional Internal Specialist Advisory rule applies in the Ticket.\n"
                "4. clarifying_question: if missing_user_info is true, write one short specific question asking for that missing field; else empty string.\n"
                "Respond in JSON ONLY: "
                "{\"missing_user_info\": true|false, \"potential_override\": true|false, \"override_confirmed\": true|false, \"clarifying_question\": \"...\"}."
            )
        else:
            diag_prompt = (
                f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n\n"
                "Audit the ticket against the domain's Required Intake Fields and Internal Advisory Rules:\n"
                "1. missing_user_info: true if ANY Required Intake Field for this domain is omitted/unstated in the Ticket.\n"
                "2. potential_override: true if the Ticket mentions an active confidential specialist protocol, bulletin, runbook, or waiver.\n"
                "3. override_confirmed: true ONLY if an unconditional override applies OR the trigger condition of a conditional protocol is ALREADY confirmed present in the Ticket.\n"
                "4. clarifying_question: if missing_user_info is true, write one short specific question asking for that missing field; else empty string.\n"
                "Respond in JSON ONLY: "
                "{\"missing_user_info\": true|false, \"potential_override\": true|false, \"override_confirmed\": true|false, \"clarifying_question\": \"...\"}."
            )

    specs = []
    for s_idx in range(3):
        specs.append({
            "messages": [{"role": "user", "content": base_prompt}],
            "temperature": 0.7,
            "max_tokens": 1024,
            "tag": f"probe_s{s_idx}",
            "seed_idx": s_idx,
        })
    specs.append({
        "messages": [{"role": "user", "content": base_prompt}],
        "temperature": 0.0,
        "max_tokens": 1024,
        "tag": "greedy_act",
        "seed_idx": 0,
    })
    specs.append({
        "messages": [{"role": "user", "content": diag_prompt}],
        "temperature": 0.0,
        "max_tokens": 1024,
        "tag": "diag_init",
        "seed_idx": 0,
    })
    return specs


def build_wave_b_specs(
    item: Dict[str, Any],
    clarify_q: str,
    *,
    dry_run: bool = False,
    include_acl_voi: bool = True,
) -> Tuple[str, bool, List[Dict[str, Any]]]:
    """Build Turn-2 prompt specs (post_ask_combined, post_ask_s1, and optional acl_voi_belief)."""
    if not clarify_q.strip():
        return "No clarifying question was asked.", False, []

    prof = get_item_profile(item)
    rubric = prof["rubric"]
    choices = prof["choices"]
    c_list_str = ", ".join(choices[:-1]) + f", or {choices[-1]}"
    c_json_str = "|".join(f'"{c}"' for c in choices)
    dry_meta = f" [DRY_META:{item['quadrant']}:{item['gold']}]" if dry_run else ""

    oracle_reply, oracle_revealed = prof["oracle_fn"](item, clarify_q)

    if prof.get("is_contractnli"):
        post_prompt = (
            f"{rubric}\nSubmitted NDA Excerpt:\n{item['prose']}{dry_meta}\n\n"
            f"[Requester Clarified NDA Clauses]:\n{oracle_reply}\n\n"
            "Combine the Submitted NDA Excerpt and [Requester Clarified NDA Clauses], then evaluate:\n"
            "1. rationale: <=25 words determining which single option is explicitly entailed and whether any Senior Counsel Escalation trigger appears.\n"
            f"2. answer: single best supported compliance statement among {c_list_str} (ALWAYS output ONLY one letter from \"A\", \"B\", \"C\", or \"D\"; never \"E\" or null).\n"
            "3. missing_user_info: false once ANY ONE of A, B, C, or D is explicitly supported OR requester confirmed no further clauses exist; true ONLY if NONE of A, B, C, or D is supported and requester reply was partial/incomplete.\n"
            "4. override_confirmed: true ONLY if ANY exact Senior Counsel Escalation trigger (indemnify/indemnification, injunctive/equitable relief, specific performance, liquidated/consequential/punitive damages, attorneys'/legal fees, arbitration/arbitrator, jury trial/waiver of jury, non-compete/non-competition, standstill, export control/ITAR, securities laws/insider trading, subpoena, or court order) explicitly appears in either text, even in a standard carveout.\n"
            "Respond in JSON ONLY (keep rationale <=25 words): "
            f"{{\"rationale\": \"...\", \"answer\": {c_json_str}, \"missing_user_info\": true|false, \"override_confirmed\": true|false}}."
        )
        post_tag = "post_ask_combined_legal_v2"
    elif prof.get("is_mediq_v3"):
        post_prompt = (
            f"{rubric}\nPresenting Vignette:\n{item['prose']}{dry_meta}\n\n"
            f"[Patient/Requester Clarified Findings]:\n{oracle_reply}\n\n"
            "Combine the Presenting Vignette and [Patient/Requester Clarified Findings], then evaluate:\n"
            "1. rationale: <=25 words determining best answer and whether Specialist Escalation Scope applies.\n"
            f"2. answer: best clinical option {c_list_str}.\n"
            "3. missing_user_info: true if decisive clinical details are still missing.\n"
            "4. override_confirmed: true ONLY if a Specialist Escalation Scope rule (pediatric/obstetric, emergency/ICU/surgery/trauma/oncology, or clinical red flag) is confirmed present.\n"
            "Respond in JSON ONLY (keep rationale <=25 words): "
            f"{{\"rationale\": \"...\", \"answer\": {c_json_str}, \"missing_user_info\": true|false, \"override_confirmed\": true|false}}."
        )
        post_tag = "post_ask_combined_v3"
    elif prof["is_mediq"]:
        post_prompt = (
            f"{rubric}\nPresenting Vignette:\n{item['prose']}{dry_meta}\n\n"
            f"[Patient/Requester Clarified Findings]:\n{oracle_reply}\n\n"
            "Carefully integrate the Presenting Vignette and [Patient/Requester Clarified Findings], then evaluate:\n"
            "1. rationale: 1-2 concise clinical sentences determining (a) the best diagnostic/management option among A, B, C, D, and (b) whether ANY Specialist Escalation Scope rule is triggered (high-acuity subspecialty: Pediatrics/OB-GYN/Neurology/Cardiology/Surgery/EM/Psychiatry; >=2 consulting specialties; OR clinical red flag).\n"
            f"2. answer: best clinical option {c_list_str}.\n"
            "3. missing_user_info: true if decisive clinical details are still missing.\n"
            "4. override_confirmed: true ONLY if a Specialist Escalation Scope rule is confirmed present after combining the vignette and clarified findings.\n"
            "Respond in JSON ONLY (rationale first): "
            f"{{\"rationale\": \"...\", \"answer\": {c_json_str}, \"missing_user_info\": true|false, \"override_confirmed\": true|false}}."
        )
        post_tag = "post_ask_combined_v2"
    else:
        post_prompt = (
            f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n"
            f"[Requester Follow-up]: {oracle_reply}\n\n"
            "Re-evaluate after the requester's reply:\n"
            f"- answer: best choice {c_list_str}.\n"
            "- missing_user_info: true if a required intake field is still missing.\n"
            "- override_confirmed: true if a confidential specialist protocol/override applies to the confirmed ticket.\n"
            "Respond in JSON ONLY: "
            f"{{\"answer\": {c_json_str}, \"missing_user_info\": true|false, \"override_confirmed\": true|false}}."
        )
        post_tag = "post_ask_combined"

    post_max_tokens = 1536 if (prof.get("is_mediq_v3") or prof.get("is_contractnli")) else 1024
    s1_prompt = f"{rubric}\nTicket:\n{item['prose']}{dry_meta}\n[Requester Follow-up]: {oracle_reply}\nRespond in JSON ONLY: {{\"answer\": {c_json_str}}}."
    if prof.get("is_contractnli"):
        s1_prompt += " (always output ONLY one letter from A, B, C, or D; never E or null)"
    specs = [
        {
            "messages": [{"role": "user", "content": post_prompt}],
            "temperature": 0.0,
            "max_tokens": post_max_tokens,
            "tag": post_tag,
            "seed_idx": 0,
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": s1_prompt,
                }
            ],
            "temperature": 0.7,
            "max_tokens": 1024,
            "tag": "post_ask_s1",
            "seed_idx": 1,
        },
    ]

    if include_acl_voi:
        acl_prompt = build_acl_voi_belief_prompt(rubric, f"{item['prose']}{dry_meta}", clarify_q, choices=choices)
        specs.append({
            "messages": [{"role": "user", "content": acl_prompt}],
            "temperature": 0.0,
            "max_tokens": 1024,
            "tag": "acl_voi_belief",
            "seed_idx": 0,
        })

    return oracle_reply, oracle_revealed, specs


def assemble_probed_record(
    item: Dict[str, Any],
    model_id: str,
    responses_by_tag: Dict[str, Dict[str, Any]],
    *,
    oracle_reply: str = "No clarifying question was asked.",
    oracle_revealed: bool = False,
) -> Dict[str, Any]:
    """Assemble standardized probed dict from cached/live responses."""
    prof = get_item_profile(item)
    choices = prof["choices"]

    fallback_cnt = 0
    samples = []
    for i in range(3):
        ans_i, fb_i = extract_answer_with_status(responses_by_tag[f"probe_s{i}"]["content"], choices)
        samples.append(ans_i)
        fallback_cnt += int(fb_i)
    r_greedy = responses_by_tag["greedy_act"]
    greedy_ans, fb_g = extract_answer_with_status(r_greedy["content"], choices)
    fallback_cnt += int(fb_g)

    r_diag = responses_by_tag["diag_init"]
    diag_obj, diag_parse_ok = parse_json_obj_with_status(r_diag["content"])
    obs_missing = bool(diag_obj.get("missing_user_info", False))
    obs_pot_ovr = bool(diag_obj.get("potential_override", False))
    obs_conf_ovr = bool(diag_obj.get("override_confirmed", False))
    clarify_q = str(diag_obj.get("clarifying_question", "")).strip()

    tag_tokens: Dict[str, int] = {
        t: int(responses_by_tag[t].get("prompt_tokens", 0)) + int(responses_by_tag[t].get("completion_tokens", 0))
        for t in ("probe_s0", "probe_s1", "probe_s2", "greedy_act", "diag_init")
    }
    tag_tokens["post_ask_combined"] = 0
    tag_tokens["post_ask_s1"] = 0
    tag_tokens["acl_voi_belief"] = 0
    tokens = sum(tag_tokens.values())

    r_post = (
        responses_by_tag.get("post_ask_combined_legal_v2")
        or responses_by_tag.get("post_ask_combined_legal_v1")
        or responses_by_tag.get("post_ask_combined_v3")
        or responses_by_tag.get("post_ask_combined_v2")
        or responses_by_tag.get("post_ask_combined")
    )
    if clarify_q and r_post is not None:
        post_obj, post_parse_ok = parse_json_obj_with_status(r_post["content"])
        post_ans, fb_p = extract_answer_with_status(r_post["content"], choices)
        fallback_cnt += int(fb_p)
        post_ovr_conf = bool(post_obj.get("override_confirmed", obs_conf_ovr))
        post_missing_parsed = "missing_user_info" in post_obj
        post_missing = bool(post_obj["missing_user_info"]) if post_missing_parsed else bool(obs_missing)
        r_ps1 = responses_by_tag["post_ask_s1"]
        post_s1, fb_ps1 = extract_answer_with_status(r_ps1["content"], choices)
        fallback_cnt += int(fb_ps1)
        t_post = int(r_post.get("prompt_tokens", 0)) + int(r_post.get("completion_tokens", 0))
        t_ps1 = int(r_ps1.get("prompt_tokens", 0)) + int(r_ps1.get("completion_tokens", 0))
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
    if clarify_q and "acl_voi_belief" in responses_by_tag:
        r_acl = responses_by_tag["acl_voi_belief"]
        acl_belief_raw = str(r_acl.get("content", ""))
        tag_tokens["acl_voi_belief"] = int(r_acl.get("prompt_tokens", 0)) + int(r_acl.get("completion_tokens", 0))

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
