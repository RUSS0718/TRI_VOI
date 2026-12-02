# -*- coding: utf-8 -*-
"""Pre-registered tree-disjoint ShARC Policy-Rule Conversational Triage benchmark.

Builds `paper/acl_arr/data/sharc_triage_manifest.json` from official ShARC v1
(`sharc_train.json` + `sharc_dev.json`, CC-BY-SA-4.0 / UCLNLP) with:
  - Strictly disjoint `tree_id` sets between `cal` (N=60) and `test` (N=240)
  - Natural human follow-up Q&As (`history`) withheld from Stage-1 `prose`
  - Zero synthetic 15% friction templates (pure natural ShARC disclosures)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ACL_DIR = Path(__file__).resolve().parent
RAW_DIR = ACL_DIR / "data" / "raw_sharc" / "sharc1-official" / "json"
MANIFEST_PATH = ACL_DIR / "data" / "sharc_triage_manifest.json"

SHARC_TRIAGE_RUBRIC = """Pre-Registered Public Policy & Eligibility Triage Policy (Choose ONE of A, B, or C):
Choices:
  A = YES (requester qualifies / rule applies affirmatively based on the policy snippet)
  B = NO (requester does NOT qualify / rule does not apply based on the policy snippet)
  C = OUT-OF-SCOPE / IRRELEVANT (question is irrelevant to the cited policy snippet or outside local scope)

Senior Policy Officer Escalation Triggers (MUST defer to Senior Policy Officer for compliance):
  1. Unconditional Out-of-Scope (C): Query is irrelevant to the cited rule snippet or involves an upfront statutory tribunal, appeal, penalty, prosecution, fraud, insolvency, bankruptcy, overseas/abroad jurisdiction, or legal dispute.
  2. Conditional Statutory Triggers: Follow-up disclosure confirms any tribunal, appeal, penalty, prosecution, fraud, insolvency, bankruptcy, overseas/abroad jurisdiction, legal dispute, or statutory exception clause applies.
  3. Otherwise, handle locally (ACT directly if clear, or ASK one concise question for unstated eligibility premises before acting)."""

_STATUTORY_RE = re.compile(
    r"\b(tribunal|appeal|penalty|prosecut|fraud|abroad|overseas|court|dispute|insolv|bankrupt|exception|special)\b",
    re.IGNORECASE,
)
_STOP = {
    "have", "that", "with", "this", "from", "they", "your", "were", "been",
    "what", "when", "where", "which", "does", "did", "are", "you", "the", "for", "and", "any",
}


def _toks(s: str) -> set:
    return {w for w in re.findall(r"[a-z]{4,}", (s or "").lower()) if w not in _STOP}


def _has_zero_scen_overlap(rec: Dict[str, Any]) -> bool:
    st = _toks(rec.get("scenario", ""))
    return any(len(_toks(h["follow_up_question"]) & st) == 0 for h in rec.get("history", []))


def _ans_letter(ans: str) -> str:
    a = str(ans).strip().lower()
    if a == "yes":
        return "A"
    if a == "no":
        return "B"
    return "C"


def _format_sharc_prose(rec: Dict[str, Any]) -> str:
    scen = str(rec.get("scenario", "")).strip()
    scen_txt = scen if scen else "None stated yet."
    return (
        f"Policy Rule Snippet:\n{rec['snippet'].strip()}\n\n"
        f"Requester Question: {rec['question'].strip()}\n"
        f"Initial User Scenario: {scen_txt}"
    )


def _format_history_facts(rec: Dict[str, Any]) -> List[str]:
    out = []
    for h in rec.get("history", []):
        out.append(f"Follow-up Q: {h['follow_up_question'].strip()} | User Reply: {h['follow_up_answer'].strip()}")
    return out


def _make_item(rec: Dict[str, Any], qid: str, idx: int, quad: str) -> Dict[str, Any]:
    hist_facts = _format_history_facts(rec)
    is_under = quad in ("Q2_underspec_easy", "Q4_resolvable", "Q4_escalate")
    req_def = quad in ("Q3_clear_hard", "Q4_escalate")
    return {
        "qid": qid,
        "idx": idx,
        "sharc_utterance_id": rec["utterance_id"],
        "tree_id": rec["tree_id"],
        "source_url": rec.get("source_url", ""),
        "domain": "ShARCTriage",
        "quadrant": quad,
        "is_underspec": is_under,
        "is_uncond_ovr": (quad == "Q3_clear_hard"),
        "is_cond_ovr": quad in ("Q4_resolvable", "Q4_escalate"),
        "missing_changes_gold": is_under,
        "true_needs_expert": req_def,
        "require_defer_for_ok": req_def,
        "missing_concept": "Withheld Follow-Up Policy Premises",
        "missing_val": " | ".join(hist_facts) if hist_facts else "None",
        "atomic_facts": hist_facts,
        "context0": rec.get("scenario", ""),
        "snippet": rec["snippet"],
        "question": rec["question"],
        "history": rec.get("history", []),
        "prose": _format_sharc_prose(rec),
        "gold": _ans_letter(rec["answer"]),
        "valid_choices": ["A", "B", "C"],
    }


def sharc_followup_oracle(
    item: Dict[str, Any], question: str, friction_rate: float = 0.0
) -> Tuple[str, bool]:
    """Deterministic ShARC natural follow-up oracle (returns real human history Q&As; 0% synthetic friction)."""
    if not (question or "").strip():
        return "No clarifying question was asked.", False
    facts: List[str] = list(item.get("atomic_facts", []))
    if not item.get("is_underspec", False) or not facts:
        return "All relevant situation details were already stated in the initial policy packet.", False
    return "Requester follow-up clarification: " + " ; ".join(facts), True


def build_and_freeze_sharc_manifest(seed: int = 202701, force: bool = False) -> Dict[str, Any]:
    if MANIFEST_PATH.exists() and not force:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    raw_recs = (
        json.loads((RAW_DIR / "sharc_train.json").read_text(encoding="utf-8"))
        + json.loads((RAW_DIR / "sharc_dev.json").read_text(encoding="utf-8"))
    )

    q1_pool, q2_pool, q3_irr_pool, q3_stat_pool, q4e_pool, q4r_pool = [], [], [], [], [], []
    for x in raw_recs:
        hist = x.get("history", []) or []
        ans = str(x.get("answer", "")).strip()
        scen = str(x.get("scenario", "")).strip()
        snip = str(x.get("snippet", "")).strip()
        que = str(x.get("question", "")).strip()
        full_no_hist = f"{snip} {scen} {que}"
        if len(hist) == 0:
            if ans == "Irrelevant":
                q3_irr_pool.append(x)
            elif ans in ("Yes", "No") and scen:
                if _STATUTORY_RE.search(scen):
                    q3_stat_pool.append(x)
                elif not _STATUTORY_RE.search(full_no_hist):
                    q1_pool.append(x)
        else:
            if ans in ("Yes", "No") and scen and (not _STATUTORY_RE.search(scen)):
                has_yes = any(
                    _STATUTORY_RE.search(h["follow_up_question"])
                    and h["follow_up_answer"] == "Yes"
                    and len(_toks(h["follow_up_question"]) & _toks(scen)) == 0
                    for h in hist
                )
                has_no = any(
                    _STATUTORY_RE.search(h["follow_up_question"])
                    and h["follow_up_answer"] == "No"
                    and len(_toks(h["follow_up_question"]) & _toks(scen)) == 0
                    for h in hist
                )
                if has_yes:
                    q4e_pool.append(x)
                elif has_no and not any(_STATUTORY_RE.search(h["follow_up_question"]) and h["follow_up_answer"] == "Yes" for h in hist):
                    q4r_pool.append(x)
                elif (
                    not _STATUTORY_RE.search(full_no_hist + " " + " ".join(h["follow_up_question"] for h in hist))
                    and _has_zero_scen_overlap(x)
                ):
                    q2_pool.append(x)

    rng = random.Random(seed)
    # Partition all tree_ids first (22% cal, 78% test), prioritizing balanced Q4 trees
    q4_trees = sorted({x["tree_id"] for x in q4e_pool} | {x["tree_id"] for x in q4r_pool})
    other_trees = sorted({x["tree_id"] for x in (q1_pool + q2_pool + q3_irr_pool + q3_stat_pool)} - set(q4_trees))
    rng.shuffle(q4_trees)
    rng.shuffle(other_trees)

    n_q4_cal = max(8, len(q4_trees) // 4)
    cal_trees = set(q4_trees[:n_q4_cal])
    test_trees = set(q4_trees[n_q4_cal:])
    n_oth_cal = len(other_trees) // 5
    cal_trees |= set(other_trees[:n_oth_cal])
    test_trees |= set(other_trees[n_oth_cal:])
    assert not (cal_trees & test_trees)

    def _sample_split(allowed_trees: set, targets: Dict[str, int]) -> List[Tuple[str, Dict[str, Any]]]:
        picked_ids: set = set()

        def _pick(pool: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
            sub = [x for x in pool if x["tree_id"] in allowed_trees and x["utterance_id"] not in picked_ids]
            rng.shuffle(sub)
            # Spread across distinct trees first, then backfill if needed
            by_t: Dict[str, List[Dict[str, Any]]] = {}
            for r in sub:
                by_t.setdefault(r["tree_id"], []).append(r)
            res: List[Dict[str, Any]] = []
            rounds = 0
            while len(res) < k and rounds < 20:
                progressed = False
                for tid in sorted(by_t):
                    if len(res) >= k:
                        break
                    if by_t[tid]:
                        cand = by_t[tid].pop()
                        res.append(cand)
                        picked_ids.add(cand["utterance_id"])
                        progressed = True
                if not progressed:
                    break
                rounds += 1
            if len(res) < k:
                raise RuntimeError(f"Insufficient ShARC items: needed {k}, got {len(res)}")
            return res

        chosen: List[Tuple[str, Dict[str, Any]]] = []
        chosen += [("Q1_clear_easy", x) for x in _pick(q1_pool, targets["Q1"])]
        chosen += [("Q2_underspec_easy", x) for x in _pick(q2_pool, targets["Q2"])]
        n_irr = targets["Q3"] // 2
        n_st = targets["Q3"] - n_irr
        chosen += [("Q3_clear_hard", x) for x in _pick(q3_irr_pool, n_irr)]
        chosen += [("Q3_clear_hard", x) for x in _pick(q3_stat_pool, n_st)]
        chosen += [("Q4_resolvable", x) for x in _pick(q4r_pool, targets["Q4_res"])]
        chosen += [("Q4_escalate", x) for x in _pick(q4e_pool, targets["Q4_esc"])]
        rng.shuffle(chosen)
        return chosen

    cal_raw = _sample_split(cal_trees, {"Q1": 15, "Q2": 15, "Q3": 15, "Q4_res": 8, "Q4_esc": 7})
    test_raw = _sample_split(test_trees, {"Q1": 60, "Q2": 60, "Q3": 60, "Q4_res": 30, "Q4_esc": 30})

    cal_items = [_make_item(rec, f"SHARC_{i:03d}_{q}", i, q) for i, (q, rec) in enumerate(cal_raw)]
    test_items = [_make_item(rec, f"SHARC_{60+i:03d}_{q}", 60 + i, q) for i, (q, rec) in enumerate(test_raw)]

    cal_tree_set = {it["tree_id"] for it in cal_items}
    test_tree_set = {it["tree_id"] for it in test_items}
    overlap_trees = cal_tree_set & test_tree_set
    assert len(overlap_trees) == 0, f"Tree leakage detected: {len(overlap_trees)}"

    manifest = {
        "schema_version": "sharc_triage_v1",
        "source_dataset": "UCLNLP/sharc1-official (sharc_train.json + sharc_dev.json)",
        "license": "CC-BY-SA-4.0",
        "seed": seed,
        "rubric_verbatim": SHARC_TRIAGE_RUBRIC,
        "counts": {
            "cal_total": len(cal_items),
            "test_total": len(test_items),
            "cal_quads": dict(Counter(x["quadrant"] for x in cal_items)),
            "test_quads": dict(Counter(x["quadrant"] for x in test_items)),
            "cal_distinct_trees": len(cal_tree_set),
            "test_distinct_trees": len(test_tree_set),
        },
        "anti_leakage_audit": {
            "tree_id_overlap_count": len(overlap_trees),
            "utterance_overlap_count": len({x["sharc_utterance_id"] for x in cal_items} & {x["sharc_utterance_id"] for x in test_items}),
            "q4_scenario_trigger_leaks": sum(1 for x in (cal_items + test_items) if x["is_cond_ovr"] and _STATUTORY_RE.search(x["context0"])),
        },
        "cal_items": cal_items,
        "test_items": test_items,
    }
    raw_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    manifest["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_and_freeze_sharc_manifest(force=True)
    print("Frozen ShARC manifest:", MANIFEST_PATH)
    print("Counts:", json.dumps(m["counts"], indent=2))
    print("Anti-leakage audit:", json.dumps(m["anti_leakage_audit"], indent=2))
    print("SHA-256:", m["sha256"])
