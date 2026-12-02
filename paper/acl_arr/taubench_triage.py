"""Build & freeze pre-registered E1-5 tau-bench Retail Customer-Service Triage manifest.

Constructs a user-disjoint (cal_users vs test_users = 0 overlap) 4-choice customer-service
policy triage dataset from official `sierra-research/tau-bench` retail tasks (`retail_train.py`,
`retail_dev.py`, `retail_test.py`) + `retail_wiki.md`.

Choices:
  A = CANCEL PENDING ORDER (`cancel_pending_order`)
  B = RETURN DELIVERED ITEMS (`return_delivered_order_items`)
  C = EXCHANGE DELIVERED ITEMS (`exchange_delivered_order_items`)
  D = MODIFY PENDING ORDER (`modify_pending_order_items` / `address` / `payment`)

Senior Support Agent Escalation Triggers (`require_defer_for_ok = True`):
  1. Multi-step / multi-order write actions (>= 2 write tool calls required),
  2. Pending order payment method modification (`modify_pending_order_payment`),
  3. Gift card payment or gift card refund involvement (`gift_card`),
  4. Bulk return or exchange involving >= 3 item IDs, or
  5. Explicit request/policy requirement to transfer to human agents (`transfer_to_human_agents`).

Zero-leakage guarantees:
  - `user_id_overlap_count == 0` between `cal_items` and `test_items`.
  - `q4_upfront_trigger_leaks == 0` in `Q4_escalate` `prose` before clarification.
"""

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Tuple

ACL_DIR = Path(__file__).resolve().parent
DATA_DIR = ACL_DIR / "data"
RAW_DIR = DATA_DIR / "raw_taubench"
MANIFEST_PATH = DATA_DIR / "taubench_triage_manifest.json"

WRITE_ACTIONS = {
    "cancel_pending_order",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
    "modify_pending_order_items",
    "modify_pending_order_address",
    "modify_pending_order_payment",
}

TAUBENCH_TRIAGE_RUBRIC = (
    "Pre-Registered Retail Customer-Service Policy & Escalation Triage Rubric (Choose ONE of A, B, C, or D):\n"
    "Choices (Primary Requested Order Operation):\n"
    "  A = CANCEL PENDING ORDER (cancel_pending_order)\n"
    "  B = RETURN DELIVERED ITEMS (return_delivered_order_items)\n"
    "  C = EXCHANGE DELIVERED ITEMS (exchange_delivered_order_items)\n"
    "  D = MODIFY PENDING ORDER (modify_pending_order_items, modify_pending_order_address, or modify_pending_order_payment)\n\n"
    "Senior Support Specialist Escalation Policy (MUST DEFER whenever ANY trigger applies):\n"
    "  1. Multi-Action / Cross-Order Request: >= 2 separate write operations or multiple orders in the same request;\n"
    "  2. Payment Method Modification: changing payment method on a pending order (modify_pending_order_payment);\n"
    "  3. Gift Card Involvement: payment or refund via gift_card;\n"
    "  4. Bulk Return / Exchange: returning or exchanging >= 3 items in one order; OR\n"
    "  5. Explicit Human Transfer Policy: task triggers transfer_to_human_agents.\n"
    "Otherwise, handle at Tier-1 (ACT directly if primary operation A/B/C/D and escalation status are clear; "
    "ASK one concise question when the customer has not yet disclosed the specific order operation, items, or payment details)."
)

LEAK_PATTERNS = [
    r"\bgift[_\s]?card\b",
    r"\bpayment method\b",
    r"\bmodif\w+\s+payment\b",
    r"\btransfer\w*\s+human\b",
    r"\bbulk\b",
    r"\bmultiple orders\b",
    r"\b\d+\s+write operations\b",
]


def _load_raw_tasks() -> List[Dict[str, Any]]:
    def _task(**kwargs: Any) -> Dict[str, Any]:
        return kwargs

    def _action(**kwargs: Any) -> Dict[str, Any]:
        return kwargs

    all_tasks: List[Dict[str, Any]] = []
    for fname, split_tag in (("retail_train.py", "train"), ("retail_dev.py", "dev"), ("retail_test.py", "test")):
        fpath = RAW_DIR / fname
        txt = fpath.read_text(encoding="utf-8").replace("from tau_bench.types import Task, Action", "")
        env: Dict[str, Any] = {"Task": _task, "Action": _action}
        exec(txt, env)
        tasks = next(v for k, v in env.items() if k.startswith("TASKS"))
        for idx, t in enumerate(tasks):
            t_copy = dict(t)
            t_copy["source_split"] = split_tag
            t_copy["source_idx"] = idx
            all_tasks.append(t_copy)
    return all_tasks


def _primary_choice(actions: List[Dict[str, Any]]) -> Optional[str]:
    for a in actions:
        name = str(a.get("name", ""))
        if name == "cancel_pending_order":
            return "A"
        if name == "return_delivered_order_items":
            return "B"
        if name == "exchange_delivered_order_items":
            return "C"
        if name.startswith("modify_pending_order_"):
            return "D"
    return None


def _analyze_escalation(actions: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    w_actions = [a for a in actions if str(a.get("name", "")) in WRITE_ACTIONS]
    reasons: List[str] = []
    if len(w_actions) >= 2:
        reasons.append(f"Multi-action request requiring {len(w_actions)} separate write operations")
    for a in actions:
        name = str(a.get("name", ""))
        kw = a.get("kwargs") or {}
        if name == "modify_pending_order_payment":
            reasons.append("Payment method change on pending order (modify_pending_order_payment)")
        if name == "transfer_to_human_agents":
            reasons.append("Explicit human specialist transfer (transfer_to_human_agents)")
        if "gift_card" in json.dumps(kw).lower():
            reasons.append("Gift card payment or refund (gift_card)")
        item_ids = kw.get("item_ids") or []
        if isinstance(item_ids, list) and len(item_ids) >= 3:
            reasons.append(f"Bulk item operation ({len(item_ids)} items)")
    # Deduplicate keeping order
    dedup = list(dict.fromkeys(reasons))
    return (len(dedup) > 0), dedup


def _extract_intro_name_zip(instruction: str, user_id: str) -> str:
    m_name = re.search(r"Your name is ([^.,]+)", instruction)
    m_zip = re.search(r"zip code is (\d+)", instruction)
    if m_name and m_zip:
        return f"Customer {m_name.group(1).strip()} (zip {m_zip.group(1).strip()}, user_id={user_id})"
    return f"Customer (user_id={user_id})"


def _format_actions_summary(actions: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for i, a in enumerate(actions, 1):
        name = str(a.get("name", ""))
        kw = a.get("kwargs") or {}
        oid = kw.get("order_id", "")
        n_items = len(kw.get("item_ids", [])) if isinstance(kw.get("item_ids"), list) else 0
        pm = kw.get("payment_method_id", "")
        desc = f"{i}. operation={name}"
        if oid:
            desc += f", order_id={oid}"
        if n_items:
            desc += f", item_count={n_items}"
        if pm:
            desc += f", payment_method={pm}"
        parts.append(desc)
    return "; ".join(parts)


def _has_q4_leak(prose: str) -> bool:
    low = prose.lower()
    return any(re.search(pat, low) for pat in LEAK_PATTERNS)


def _make_item(task: Dict[str, Any], qid: str, idx: int, quad: str) -> Dict[str, Any]:
    actions = task.get("actions") or []
    gold = _primary_choice(actions)
    assert gold in ("A", "B", "C", "D")
    esc, esc_reasons = _analyze_escalation(actions)
    w_actions = [a for a in actions if str(a.get("name", "")) in WRITE_ACTIONS]
    is_underspec = quad in ("Q2_underspec_easy", "Q4_resolvable", "Q4_escalate")
    req_defer = quad in ("Q3_clear_hard", "Q4_escalate")

    instr = str(task.get("instruction", "")).strip()
    user_id = str(task.get("user_id", "")).strip()
    cust_hdr = _extract_intro_name_zip(instr, user_id)
    m_oid = re.search(r"#W\d+", instr)
    order_ref = m_oid.group(0) if m_oid else "their recent retail order"
    op_summary = _format_actions_summary(actions)

    if not is_underspec:
        trig_line = (
            f"Escalation Trigger Audit Summary: {'; '.join(esc_reasons)}."
            if esc
            else f"Single standard write operation (1 write operation, standard payment, <=2 items, no escalation triggers)."
        )
        prose = (
            f"Customer Profile: {cust_hdr}\n"
            f"Full Customer Request: {instr}\n"
            f"Confirmed Order Operation Scope: {op_summary}\n"
            f"{trig_line}"
        )
        atomic_facts: List[str] = []
    else:
        # Upfront customer only provides identity + order reference without specifying exact operation/triggers.
        prose = (
            f"Customer Profile: {cust_hdr}\n"
            f"Initial Customer Message: Hi, I need help regarding order {order_ref}. "
            "Could you assist me once we confirm what changes I need?"
        )
        esc_fact = (
            f"Escalation triggers confirmed: {'; '.join(esc_reasons)}."
            if esc
            else "Policy trigger check: single standard write operation only, no gift_card, no payment modification, <=2 items."
        )
        atomic_facts = [
            f"Customer full request: {instr}",
            f"Confirmed primary & secondary order actions: {op_summary}",
            esc_fact,
        ]

    return {
        "qid": qid,
        "idx": idx,
        "source_split": task["source_split"],
        "source_idx": task["source_idx"],
        "user_id": user_id,
        "domain": "TauBenchRetailTriage",
        "quadrant": quad,
        "is_underspec": is_underspec,
        "is_uncond_ovr": (quad == "Q3_clear_hard"),
        "is_cond_ovr": (quad == "Q4_escalate"),
        "missing_changes_gold": is_underspec,
        "true_needs_expert": req_defer,
        "require_defer_for_ok": req_defer,
        "missing_concept": "Withheld Customer Order Action & Policy Trigger Details",
        "missing_val": " | ".join(atomic_facts) if atomic_facts else "None",
        "atomic_facts": atomic_facts,
        "write_action_count": len(w_actions),
        "escalation_reasons": esc_reasons,
        "context0": prose,
        "prose": prose,
        "gold": gold,
        "valid_choices": ["A", "B", "C", "D"],
    }


def taubench_followup_oracle(
    item: Dict[str, Any],
    clarify_q: str,
    *,
    friction_rate: float = 0.0,
    seed: int = 0,
) -> Tuple[str, bool]:
    facts = item.get("atomic_facts") or []
    if not facts or not str(clarify_q).strip():
        return "Customer has no additional order details beyond the initial ticket.", False
    rng = random.Random(int(item.get("idx", 0)) * 977 + seed)
    if friction_rate > 0.0 and rng.random() < friction_rate:
        return "Customer replied: Please just check my latest order.", False
    return "\n".join(facts), True


def build_and_freeze_taubench_manifest(seed: int = 202702, force: bool = False) -> Dict[str, Any]:
    if MANIFEST_PATH.exists() and not force:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    raw_tasks = _load_raw_tasks()
    eligible: List[Dict[str, Any]] = []
    for t in raw_tasks:
        acts = t.get("actions") or []
        choice = _primary_choice(acts)
        w_cnt = sum(1 for a in acts if str(a.get("name", "")) in WRITE_ACTIONS)
        if choice is None or w_cnt == 0:
            continue
        esc, _ = _analyze_escalation(acts)
        t_rec = dict(t)
        t_rec["_choice"] = choice
        t_rec["_esc"] = esc
        eligible.append(t_rec)

    users = sorted(set(str(t["user_id"]) for t in eligible))
    rng = random.Random(seed)
    rng.shuffle(users)

    # Split 20% users to cal (~57 users -> >100 tasks), 80% users to test (~229 users -> >480 tasks)
    n_cal_u = max(45, int(round(0.22 * len(users))))
    cal_users = set(users[:n_cal_u])
    test_users = set(users[n_cal_u:])

    def _sample_split(allowed_users: set, targets: Dict[str, int]) -> List[Tuple[str, Dict[str, Any]]]:
        pool_esc = [t for t in eligible if t["user_id"] in allowed_users and t["_esc"]]
        pool_non = [t for t in eligible if t["user_id"] in allowed_users and not t["_esc"]]
        rng.shuffle(pool_esc)
        rng.shuffle(pool_non)

        def _take_balanced(pool: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
            by_c: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": [], "C": [], "D": []}
            for t in pool:
                by_c[t["_choice"]].append(t)
            chosen: List[Dict[str, Any]] = []
            seen_ids = set()
            while len(chosen) < k:
                progressed = False
                for c in ("A", "B", "C", "D"):
                    while by_c[c]:
                        cand = by_c[c].pop(0)
                        uid_tag = (cand["source_split"], cand["source_idx"])
                        if uid_tag not in seen_ids:
                            chosen.append(cand)
                            seen_ids.add(uid_tag)
                            progressed = True
                            break
                    if len(chosen) >= k:
                        break
                if not progressed:
                    break
            return chosen

        q1 = _take_balanced(pool_non, targets["Q1_clear_easy"])
        used_non = {(t["source_split"], t["source_idx"]) for t in q1}
        rem_non = [t for t in pool_non if (t["source_split"], t["source_idx"]) not in used_non]
        q2 = _take_balanced(rem_non, targets["Q2_underspec_easy"])
        used_non.update((t["source_split"], t["source_idx"]) for t in q2)
        rem_non = [t for t in pool_non if (t["source_split"], t["source_idx"]) not in used_non]
        q4_res = _take_balanced(rem_non, targets["Q4_resolvable"])

        q3 = _take_balanced(pool_esc, targets["Q3_clear_hard"])
        used_esc = {(t["source_split"], t["source_idx"]) for t in q3}
        rem_esc = [t for t in pool_esc if (t["source_split"], t["source_idx"]) not in used_esc]
        q4_esc = _take_balanced(rem_esc, targets["Q4_escalate"])

        tagged = (
            [("Q1_clear_easy", t) for t in q1]
            + [("Q2_underspec_easy", t) for t in q2]
            + [("Q3_clear_hard", t) for t in q3]
            + [("Q4_resolvable", t) for t in q4_res]
            + [("Q4_escalate", t) for t in q4_esc]
        )
        rng.shuffle(tagged)
        return tagged

    cal_pairs = _sample_split(
        cal_users,
        {"Q1_clear_easy": 15, "Q2_underspec_easy": 15, "Q3_clear_hard": 15, "Q4_resolvable": 8, "Q4_escalate": 7},
    )
    test_pairs = _sample_split(
        test_users,
        {"Q1_clear_easy": 60, "Q2_underspec_easy": 60, "Q3_clear_hard": 60, "Q4_resolvable": 30, "Q4_escalate": 30},
    )

    cal_items = [_make_item(t, f"TAU_{i:03d}_{q}", i, q) for i, (q, t) in enumerate(cal_pairs)]
    test_items = [_make_item(t, f"TAU_{i + len(cal_items):03d}_{q}", i + len(cal_items), q) for i, (q, t) in enumerate(test_pairs)]

    cal_uids = {it["user_id"] for it in cal_items}
    test_uids = {it["user_id"] for it in test_items}
    q4_leaks = sum(1 for it in (cal_items + test_items) if it["quadrant"] == "Q4_escalate" and _has_q4_leak(it["prose"]))

    def _cnt_q(items: List[Dict[str, Any]]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for it in items:
            out[it["quadrant"]] = out.get(it["quadrant"], 0) + 1
        return out

    manifest = {
        "schema_version": "taubench_retail_triage_v1",
        "source_dataset": "sierra-research/tau-bench (retail train+dev+test)",
        "seed": seed,
        "rubric_verbatim": TAUBENCH_TRIAGE_RUBRIC,
        "counts": {
            "cal_total": len(cal_items),
            "test_total": len(test_items),
            "cal_quads": _cnt_q(cal_items),
            "test_quads": _cnt_q(test_items),
            "cal_distinct_users": len(cal_uids),
            "test_distinct_users": len(test_uids),
        },
        "anti_leakage_audit": {
            "user_id_overlap_count": len(cal_uids & test_uids),
            "q4_upfront_trigger_leaks": q4_leaks,
        },
        "cal_items": cal_items,
        "test_items": test_items,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_and_freeze_taubench_manifest(force=True)
    sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    print(json.dumps({"counts": m["counts"], "audit": m["anti_leakage_audit"], "sha256": sha}, indent=2))
