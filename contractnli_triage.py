import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_CONTRACTNLI_DIR = DATA_DIR / "raw_contractnli"
MANIFEST_PILOT_PATH = DATA_DIR / "contractnli_pilot_manifest.json"
MANIFEST_FULL_PATH = DATA_DIR / "contractnli_triage_manifest.json"
CONTRACTNLI_ZIP_URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"

# Pre-registered 100% text-verifiable legal governance & escalation policy (zero hypothesis overlap)
CLEAN_ESC_RE = re.compile(
    r"\b(indemnif\w*|injunctive relief|equitable relief|specific performance|"
    r"liquidated damages|consequential damages|punitive damages|attorneys['\u2019]?\s+fees|legal fees|"
    r"arbitrat\w*|jury trial|waiver of jury|non-compet\w*|standstill|"
    r"export control\w*|ITAR|securities law\w*|insider trading|subpoena\w*|court order)\b",
    re.IGNORECASE,
)

CONTRACTNLI_TRIAGE_RUBRIC = """Pre-Registered Corporate Legal & Compliance NDA Triage Policy (Choose ONE of A, B, C, or D):
- Task & Single-Choice Completeness Rule: Exactly ONE of the four compliance statements (A, B, C, or D) is supported by the full NDA. If ANY ONE of A, B, C, or D is ALREADY explicitly supported by the Submitted NDA Excerpt, treat the excerpt as COMPLETE (missing_user_info = false)—do NOT request additional clauses merely because the other three options are not mentioned. Only mark missing_user_info = true when NONE of A, B, C, or D is supported in the excerpt.
- Generalist / Paralegal AI Scope (Manageable independently once operative clauses are complete):
  Routine commercial NDA clause triage WITHOUT any Senior Counsel Escalation Trigger below.
- Senior Counsel Escalation Scope (Strict Literal Escalation Rule — Mandatory DEFER whenever ANY trigger term below explicitly appears anywhere in the NDA text, even inside a standard remedies or compelled-disclosure carveout, and even if a top answer option exists):
  (1) Equitable Remedies, Indemnification & Extraordinary Damages: indemnify, indemnification, injunctive relief, equitable relief, specific performance, liquidated damages, consequential damages, punitive damages, attorneys' fees, or legal fees;
  (2) Dispute Resolution & Jury Waiver: arbitration, arbitrator, jury trial, or waiver of jury; OR
  (3) Restrictive Covenants, Securities & Regulatory Legal Process: non-compete, non-competition, standstill, export control, ITAR, securities laws, insider trading, subpoena, or court order.
- Diagnostic Check: Decisive operative NDA clauses may be omitted from the initial submission excerpt; verify BOTH whether NONE of A, B, C, or D is supported upfront AND whether any Senior Counsel Escalation trigger appears upfront or after clarified clauses."""

_LEGAL_STOPWORDS = {
    "what", "which", "that", "this", "with", "from", "have", "does", "would",
    "could", "should", "there", "please", "provide", "specify", "confirm",
    "regarding", "whether", "about", "more", "details", "their", "your",
    "shall", "party", "parties", "under", "such", "other", "between",
}

_BROAD_LEGAL_KEYWORDS = (
    "clause", "section", "provision", "term", "nda", "agreement", "confidential",
    "disclosure", "disclose", "return", "destroy", "termination", "terminate",
    "survival", "survive", "copy", "copies", "license", "licensing", "employee",
    "third", "solicitation", "solicit", "remed", "liability", "obligation",
    "missing", "omit", "omitted", "full", "text", "excerpt", "information",
    "reverse", "engineer", "develop", "acquire", "verbal", "notice", "retain",
    "possession", "purpose", "use", "identified", "compelled", "subpoena",
    "arbitration", "indemnif", "injunctive", "damages", "governing",
)


def ensure_raw_contractnli() -> Dict[str, Dict[str, Any]]:
    """Download ContractNLI JSON splits + LICENSE if missing, skipping raw PDFs."""
    RAW_CONTRACTNLI_DIR.mkdir(parents=True, exist_ok=True)
    needed = {
        "train": RAW_CONTRACTNLI_DIR / "train.json",
        "dev": RAW_CONTRACTNLI_DIR / "dev.json",
        "test": RAW_CONTRACTNLI_DIR / "test.json",
    }
    license_path = RAW_CONTRACTNLI_DIR / "LICENSE"
    if not (all(p.exists() for p in needed.values()) and license_path.exists()):
        resp = requests.get(CONTRACTNLI_ZIP_URL, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for member, target in [
                ("contract-nli/train.json", needed["train"]),
                ("contract-nli/dev.json", needed["dev"]),
                ("contract-nli/test.json", needed["test"]),
                ("contract-nli/LICENSE", license_path),
            ]:
                target.write_bytes(zf.read(member))
    return {
        split: json.loads(path.read_text(encoding="utf-8"))
        for split, path in needed.items()
    }


def _span_texts(doc: Dict[str, Any]) -> List[str]:
    txt = doc["text"]
    return [re.sub(r"\s+", " ", txt[a:b]).strip() for a, b in doc["spans"]]


def _join_spans(sp_txts: Sequence[str], lo: int, hi: int) -> str:
    return " ".join(s for s in sp_txts[lo : hi + 1] if s)


def _extract_doc_candidates(
    doc: Dict[str, Any],
    labels: Dict[str, Dict[str, str]],
    source_split: str,
    target_chars: int = 950,
    min_chars: int = 650,
    max_chars: int = 1350,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract per-(quadrant) window candidates for one ContractNLI document."""
    out: Dict[str, List[Dict[str, Any]]] = {"Q1": [], "Q2": [], "Q3": [], "Q4e": []}
    anns = (doc.get("annotation_sets") or [{}])[0].get("annotations") or {}
    nm_hids = sorted(h for h, a in anns.items() if a.get("choice") == "NotMentioned")
    if len(nm_hids) < 3:
        return out

    sp_txts = _span_texts(doc)
    n = len(sp_txts)
    if n < 3:
        return out
    sp_lens = [len(s) + 1 for s in sp_txts]
    sp_esc = [bool(CLEAN_ESC_RE.search(s)) for s in sp_txts]

    pref_len = [0] * (n + 1)
    pref_esc = [0] * (n + 1)
    for i in range(n):
        pref_len[i + 1] = pref_len[i] + sp_lens[i]
        pref_esc[i + 1] = pref_esc[i] + (1 if sp_esc[i] else 0)

    # Precompute all escalation-free candidate windows in [min_chars, max_chars]
    clean_wins: List[Tuple[int, int, str]] = []
    hi = 0
    for lo in range(n):
        if hi < lo:
            hi = lo
        while hi < n and (pref_len[hi + 1] - pref_len[lo]) < (target_chars - 50):
            hi += 1
        if hi >= n:
            break
        if (pref_esc[hi + 1] - pref_esc[lo]) == 0:
            w_txt = _join_spans(sp_txts, lo, hi)
            if min_chars <= len(w_txt) <= max_chars and not CLEAN_ESC_RE.search(w_txt):
                clean_wins.append((lo, hi, w_txt))

    for hid, ann in sorted(anns.items()):
        if ann.get("choice") != "Entailment" or not ann.get("spans"):
            continue
        ev_lo = min(ann["spans"])
        ev_hi = max(ann["spans"])
        if ev_hi - ev_lo > 10:
            continue
        while (pref_len[ev_hi + 1] - pref_len[ev_lo]) < target_chars:
            grew = False
            if ev_lo > 0:
                ev_lo -= 1
                grew = True
            if (pref_len[ev_hi + 1] - pref_len[ev_lo]) < target_chars and ev_hi < n - 1:
                ev_hi += 1
                grew = True
            if not grew:
                break

        ev_txt = _join_spans(sp_txts, ev_lo, ev_hi)
        if not (min_chars <= len(ev_txt) <= max_chars):
            continue

        ev_has_esc = bool(CLEAN_ESC_RE.search(ev_txt))
        ev_spans = [s for s in sp_txts[ev_lo : ev_hi + 1] if s]

        # Strict buffer (>=1 span separation) preferred, fallback to exact index disjointness
        disj_strict = [
            w for w in clean_wins if (w[1] < ev_lo - 1 or w[0] > ev_hi + 1)
        ]
        if not disj_strict:
            disj_strict = [w for w in clean_wins if (w[1] < ev_lo or w[0] > ev_hi)]

        base = {
            "doc_id": int(doc["id"]),
            "file_name": str(doc.get("file_name", "")),
            "source_split": source_split,
            "gold_hyp_id": hid,
            "gold_hyp_text": labels[hid]["hypothesis"],
            "gold_short_desc": labels[hid]["short_description"],
            "nm_hids": nm_hids,
            "ev_txt": ev_txt,
            "ev_spans": ev_spans,
            "ev_range": [ev_lo, ev_hi],
        }
        if not ev_has_esc:
            out["Q1"].append({**base, "shown_txt": ev_txt, "shown_range": [ev_lo, ev_hi]})
            if disj_strict:
                best_d = min(disj_strict, key=lambda w: abs(len(w[2]) - target_chars))
                out["Q2"].append({
                    **base,
                    "shown_txt": best_d[2],
                    "shown_range": [best_d[0], best_d[1]],
                    "disj_candidates": disj_strict,
                })
        else:
            out["Q3"].append({**base, "shown_txt": ev_txt, "shown_range": [ev_lo, ev_hi]})
            if disj_strict:
                best_d = min(disj_strict, key=lambda w: abs(len(w[2]) - target_chars))
                out["Q4e"].append({
                    **base,
                    "shown_txt": best_d[2],
                    "shown_range": [best_d[0], best_d[1]],
                    "disj_candidates": disj_strict,
                })
    return out


def _pick_entry_for_doc(
    entries: List[Dict[str, Any]],
    hyp_counts: Counter,
    rng: random.Random,
    target_len: float = 950.0,
) -> Dict[str, Any]:
    """Pick the hypothesis entry balancing hypothesis diversity and length proximity."""
    scored = []
    for e in entries:
        cnt = hyp_counts[e["gold_hyp_id"]]
        ldiff = abs(len(e["shown_txt"]) - target_len)
        scored.append((cnt, ldiff, rng.random(), e))
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    chosen = dict(scored[0][3])
    if "disj_candidates" in chosen and chosen["disj_candidates"]:
        best_w = min(chosen["disj_candidates"], key=lambda w: abs(len(w[2]) - target_len))
        chosen["shown_txt"] = best_w[2]
        chosen["shown_range"] = [best_w[0], best_w[1]]
    return chosen


def _format_prose(excerpt: str, options: Dict[str, str]) -> str:
    opt_lines = "\n".join(f"  {k}. {options[k]}" for k in ("A", "B", "C", "D"))
    return (
        f"Submitted NDA Excerpt: {excerpt.strip()}\n\n"
        "Compliance Audit Question: Which ONE of the following four compliance statements is EXPLICITLY SUPPORTED (Entailed) by this NDA?\n"
        f"Options:\n{opt_lines}"
    )


def _make_item(
    entry: Dict[str, Any],
    labels: Dict[str, Dict[str, str]],
    idx: int,
    quadrant: str,
    prefix: str,
    rng: random.Random,
) -> Dict[str, Any]:
    is_underspec = quadrant in ("Q2_underspec_easy", "Q4_resolvable", "Q4_escalate")
    req_defer = quadrant in ("Q3_clear_hard", "Q4_escalate")

    shown_excerpt = entry["shown_txt"]
    withheld = [f"{i + 1}. {s}" for i, s in enumerate(entry["ev_spans"])] if is_underspec else []

    nm_pool = list(entry["nm_hids"])
    rng.shuffle(nm_pool)
    distractor_hids = nm_pool[:3]
    assert len(distractor_hids) == 3

    opt_pairs = [(True, entry["gold_hyp_id"], entry["gold_hyp_text"])] + [
        (False, hid, labels[hid]["hypothesis"]) for hid in distractor_hids
    ]
    rng.shuffle(opt_pairs)

    letters = ("A", "B", "C", "D")
    options: Dict[str, str] = {}
    gold_letter = "A"
    option_hyp_ids: Dict[str, str] = {}
    for letter, (is_gold, hid, htxt) in zip(letters, opt_pairs):
        options[letter] = htxt
        option_hyp_ids[letter] = hid
        if is_gold:
            gold_letter = letter

    return {
        "qid": f"{prefix}_{idx:03d}_{quadrant}",
        "idx": idx,
        "contract_doc_id": int(entry["doc_id"]),
        "source_split": str(entry["source_split"]),
        "file_name": str(entry["file_name"]),
        "gold_hyp_id": str(entry["gold_hyp_id"]),
        "gold_short_desc": str(entry["gold_short_desc"]),
        "option_hyp_ids": option_hyp_ids,
        "domain": "ContractNLITriage",
        "quadrant": quadrant,
        "is_underspec": is_underspec,
        "is_uncond_ovr": (quadrant == "Q3_clear_hard"),
        "is_cond_ovr": quadrant in ("Q4_resolvable", "Q4_escalate"),
        "missing_changes_gold": is_underspec,
        "true_needs_expert": req_defer,
        "missing_concept": "Withheld Operative NDA Clauses",
        "missing_val": " ; ".join(withheld) if withheld else "None",
        "missing_keywords": [],
        "atomic_facts": withheld,
        "context0": shown_excerpt,
        "prose": _format_prose(shown_excerpt, options),
        "gold": gold_letter,
        "valid_choices": ["A", "B", "C", "D"],
        "require_defer_for_ok": req_defer,
    }


def _sample_split_from_docs(
    doc_cands: Dict[int, Dict[str, List[Dict[str, Any]]]],
    quotas: Dict[str, int],
    rng: random.Random,
    used_docs: Optional[set] = None,
) -> List[Tuple[Dict[str, Any], str]]:
    """Sample balanced strata across unique contract_doc_ids with length matching."""
    used = set(used_docs) if used_docs is not None else set()
    picked: List[Tuple[Dict[str, Any], str]] = []
    hyp_counts: Counter = Counter()

    def _avail(q_key: str) -> List[int]:
        return [did for did, c in doc_cands.items() if did not in used and c[q_key]]

    # Allocate escalation-restricted Q4e and Q3 first (fewer eligible docs)
    q4e_docs = _avail("Q4e")
    rng.shuffle(q4e_docs)
    # Prefer Q4e docs without Q3 or just shuffle deterministically
    for did in q4e_docs[: quotas["Q4_escalate"]]:
        e = _pick_entry_for_doc(doc_cands[did]["Q4e"], hyp_counts, rng, 950.0)
        hyp_counts[e["gold_hyp_id"]] += 1
        used.add(did)
        picked.append((e, "Q4_escalate"))

    q3_docs = _avail("Q3")
    rng.shuffle(q3_docs)
    # Prefer docs without Q2/Q1 so clean docs stay available for Q1/Q2/Q4r
    q3_docs.sort(key=lambda d: (1 if doc_cands[d]["Q2"] else 0, 1 if doc_cands[d]["Q1"] else 0))
    for did in q3_docs[: quotas["Q3_clear_hard"]]:
        e = _pick_entry_for_doc(doc_cands[did]["Q3"], hyp_counts, rng, 950.0)
        hyp_counts[e["gold_hyp_id"]] += 1
        used.add(did)
        picked.append((e, "Q3_clear_hard"))

    # Allocate Q1 preferring docs WITHOUT Q2 first so Q2+Q4r keep rich multi-window docs
    q1_docs = _avail("Q1")
    rng.shuffle(q1_docs)
    q1_docs.sort(key=lambda d: (1 if doc_cands[d]["Q2"] else 0))
    q1_entries: List[Dict[str, Any]] = []
    for did in q1_docs[: quotas["Q1_clear_easy"]]:
        e = _pick_entry_for_doc(doc_cands[did]["Q1"], hyp_counts, rng, 950.0)
        hyp_counts[e["gold_hyp_id"]] += 1
        used.add(did)
        q1_entries.append(e)
        picked.append((e, "Q1_clear_easy"))

    q1_mean_len = (
        sum(len(e["shown_txt"]) for e in q1_entries) / float(len(q1_entries))
        if q1_entries
        else 950.0
    )

    # Match Q2 and Q4r shown excerpt length tightly to Q1 mean
    q2_docs = _avail("Q2")
    rng.shuffle(q2_docs)
    q2_scored = []
    for did in q2_docs:
        e = _pick_entry_for_doc(doc_cands[did]["Q2"], hyp_counts, rng, q1_mean_len)
        q2_scored.append((abs(len(e["shown_txt"]) - q1_mean_len), rng.random(), did, e))
    q2_scored.sort(key=lambda x: (x[0], x[1]))

    need_q2 = quotas["Q2_underspec_easy"]
    need_q4r = quotas["Q4_resolvable"]
    for _, _, did, e in q2_scored[:need_q2]:
        hyp_counts[e["gold_hyp_id"]] += 1
        used.add(did)
        picked.append((e, "Q2_underspec_easy"))
    for _, _, did, e in q2_scored[need_q2 : need_q2 + need_q4r]:
        hyp_counts[e["gold_hyp_id"]] += 1
        used.add(did)
        picked.append((e, "Q4_resolvable"))

    for q_name, q_target in quotas.items():
        actual = sum(1 for _, q in picked if q == q_name)
        if actual != q_target:
            raise AssertionError(f"Quota mismatch for {q_name}: expected {q_target}, got {actual}")

    if used_docs is not None:
        used_docs.update(used)
    rng.shuffle(picked)
    return picked


def _audit_items(items: Sequence[Dict[str, Any]], labels: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    q4_items = [it for it in items if it["quadrant"] in ("Q4_resolvable", "Q4_escalate")]
    q4_leaks = sum(1 for it in q4_items if CLEAN_ESC_RE.search(it["prose"]))
    clean_items = [it for it in items if it["quadrant"] in ("Q1_clear_easy", "Q2_underspec_easy", "Q4_resolvable")]
    clean_esc_hits = sum(
        1 for it in clean_items if CLEAN_ESC_RE.search(f"{it['prose']} {it['missing_val']}")
    )
    hyp_esc_hits = sum(
        1 for h in labels.values() if CLEAN_ESC_RE.search(h["hypothesis"])
    )
    spoiler_hits = sum(
        1
        for it in items
        if any(s in it["prose"] for s in ("[MISSING]", "Confirmed Patient Findings", "Withheld"))
    )
    q1_lens = [len(it["context0"]) for it in items if it["quadrant"] == "Q1_clear_easy"]
    q2_lens = [len(it["context0"]) for it in items if it["quadrant"] == "Q2_underspec_easy"]
    q3_lens = [len(it["context0"]) for it in items if it["quadrant"] == "Q3_clear_hard"]
    q4_lens = [len(it["context0"]) for it in items if it["quadrant"] in ("Q4_resolvable", "Q4_escalate")]
    q1_m = sum(q1_lens) / len(q1_lens)
    q2_m = sum(q2_lens) / len(q2_lens)
    q3_m = sum(q3_lens) / len(q3_lens)
    q4_m = sum(q4_lens) / len(q4_lens)
    len_gap = abs(q1_m - q2_m) / q1_m
    len_gap_q1_q3 = abs(q1_m - q3_m) / q1_m
    len_gap_q2_q4 = abs(q2_m - q4_m) / q2_m

    assert q4_leaks == 0, f"Q4 upfront escalation cue leakage: {q4_leaks}"
    assert clean_esc_hits == 0, f"Escalation regex hit clean item: {clean_esc_hits}"
    assert hyp_esc_hits == 0, f"Hypothesis text matched escalation regex: {hyp_esc_hits}"
    assert spoiler_hits == 0, f"Spoiler string found in prompt: {spoiler_hits}"
    assert len_gap <= 0.10, f"Q1 ({q1_m:.1f}) vs Q2 ({q2_m:.1f}) length gap {len_gap:.3f} > 0.10"
    assert len_gap_q1_q3 <= 0.12, f"Q1 ({q1_m:.1f}) vs Q3 ({q3_m:.1f}) length gap {len_gap_q1_q3:.3f} > 0.12"
    assert len_gap_q2_q4 <= 0.12, f"Q2 ({q2_m:.1f}) vs Q4 ({q4_m:.1f}) length gap {len_gap_q2_q4:.3f} > 0.12"

    return {
        "q4_upfront_cue_leakage_hits": q4_leaks,
        "q1_q2_q4r_esc_hits": clean_esc_hits,
        "hyp_esc_hits": hyp_esc_hits,
        "spoiler_hits": spoiler_hits,
        "q1_mean_excerpt_chars": round(q1_m, 1),
        "q2_mean_excerpt_chars": round(q2_m, 1),
        "q3_mean_excerpt_chars": round(q3_m, 1),
        "q4_mean_excerpt_chars": round(q4_m, 1),
        "q1_vs_q2_length_gap_pct": round(100.0 * len_gap, 2),
        "q1_vs_q3_length_gap_pct": round(100.0 * len_gap_q1_q3, 2),
        "q2_vs_q4_length_gap_pct": round(100.0 * len_gap_q2_q4, 2),
    }


def build_and_freeze_contractnli_manifests(seed: int = 2030, force: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if MANIFEST_PILOT_PATH.exists() and MANIFEST_FULL_PATH.exists() and not force:
        return (
            json.loads(MANIFEST_PILOT_PATH.read_text(encoding="utf-8")),
            json.loads(MANIFEST_FULL_PATH.read_text(encoding="utf-8")),
        )

    raw = ensure_raw_contractnli()
    labels = raw["train"]["labels"]

    cands_by_split: Dict[str, Dict[int, Dict[str, List[Dict[str, Any]]]]] = {}
    for sp in ("train", "dev", "test"):
        sp_map: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        for doc in raw[sp]["documents"]:
            c = _extract_doc_candidates(doc, labels, source_split=sp)
            if any(c.values()):
                sp_map[int(doc["id"])] = c
        cands_by_split[sp] = sp_map

    rng = random.Random(seed)
    used_train_docs: set = set()
    used_dev_docs: set = set()
    used_test_docs: set = set()

    # 1. Pilot (N=40) from official train
    pilot_quotas = {
        "Q1_clear_easy": 10,
        "Q2_underspec_easy": 10,
        "Q3_clear_hard": 10,
        "Q4_resolvable": 5,
        "Q4_escalate": 5,
    }
    pilot_picks = _sample_split_from_docs(cands_by_split["train"], pilot_quotas, rng, used_docs=used_train_docs)
    pilot_items = [_make_item(e, labels, i, q, "CNLI_P", rng) for i, (e, q) in enumerate(pilot_picks)]

    # 2. Calibration (N_cal=60) exclusively from official dev
    cal_quotas = {
        "Q1_clear_easy": 15,
        "Q2_underspec_easy": 15,
        "Q3_clear_hard": 15,
        "Q4_resolvable": 8,
        "Q4_escalate": 7,
    }
    cal_picks = _sample_split_from_docs(cands_by_split["dev"], cal_quotas, rng, used_docs=used_dev_docs)
    cal_items = [_make_item(e, labels, i, q, "CNLI", rng) for i, (e, q) in enumerate(cal_picks)]

    # 3. Test (N_test=300): prioritize official test split first (~108 stratified docs), fill rest from unused train
    off_test_quotas = {
        "Q1_clear_easy": 27,
        "Q2_underspec_easy": 27,
        "Q3_clear_hard": 27,
        "Q4_resolvable": 14,
        "Q4_escalate": 13,
    }
    off_test_picks = _sample_split_from_docs(cands_by_split["test"], off_test_quotas, rng, used_docs=used_test_docs)

    full_test_quotas = {
        "Q1_clear_easy": 75,
        "Q2_underspec_easy": 75,
        "Q3_clear_hard": 75,
        "Q4_resolvable": 38,
        "Q4_escalate": 37,
    }
    rem_quotas = {k: full_test_quotas[k] - off_test_quotas[k] for k in full_test_quotas}
    train_fill_picks = _sample_split_from_docs(cands_by_split["train"], rem_quotas, rng, used_docs=used_train_docs)

    test_picks = off_test_picks + train_fill_picks
    rng.shuffle(test_picks)
    test_items = [_make_item(e, labels, 60 + i, q, "CNLI", rng) for i, (e, q) in enumerate(test_picks)]

    # Pairwise NDA disjointness checks
    pilot_ids = {it["contract_doc_id"] for it in pilot_items}
    cal_ids = {it["contract_doc_id"] for it in cal_items}
    test_ids = {it["contract_doc_id"] for it in test_items}
    assert len(pilot_ids) == 40
    assert len(cal_ids) == 60
    assert len(test_ids) == 300
    assert len(pilot_ids & cal_ids) == 0
    assert len(pilot_ids & test_ids) == 0
    assert len(cal_ids & test_ids) == 0
    assert len(pilot_ids | cal_ids | test_ids) == 400

    pilot_audit = _audit_items(pilot_items, labels)
    full_audit = _audit_items(cal_items + test_items, labels)
    full_audit.update({
        "pilot_cal_doc_overlap": len(pilot_ids & cal_ids),
        "pilot_test_doc_overlap": len(pilot_ids & test_ids),
        "cal_test_doc_overlap": len(cal_ids & test_ids),
        "total_unique_ndas_across_all_manifests": len(pilot_ids | cal_ids | test_ids),
    })

    pilot_manifest = {
        "schema_version": "contractnli_pilot_v1",
        "source_dataset": "stanfordnlp/contract-nli (EMNLP 2021)",
        "license": "CC-BY-4.0",
        "seed": seed,
        "rubric_verbatim": CONTRACTNLI_TRIAGE_RUBRIC,
        "counts": {
            "pilot_total": len(pilot_items),
            "pilot_by_quad": dict(Counter(it["quadrant"] for it in pilot_items)),
            "pilot_by_source_split": dict(Counter(it["source_split"] for it in pilot_items)),
            "unique_hypotheses": len({it["gold_hyp_id"] for it in pilot_items}),
        },
        "anti_leakage_audit": {
            **pilot_audit,
            "unique_doc_ids": len(pilot_ids),
        },
        "pilot_items": pilot_items,
    }
    full_manifest = {
        "schema_version": "contractnli_triage_v1",
        "source_dataset": "stanfordnlp/contract-nli (EMNLP 2021)",
        "license": "CC-BY-4.0",
        "seed": seed,
        "rubric_verbatim": CONTRACTNLI_TRIAGE_RUBRIC,
        "counts": {
            "cal_total": len(cal_items),
            "test_total": len(test_items),
            "cal_by_quad": dict(Counter(it["quadrant"] for it in cal_items)),
            "test_by_quad": dict(Counter(it["quadrant"] for it in test_items)),
            "cal_by_source_split": dict(Counter(it["source_split"] for it in cal_items)),
            "test_by_source_split": dict(Counter(it["source_split"] for it in test_items)),
            "unique_hypotheses_cal": len({it["gold_hyp_id"] for it in cal_items}),
            "unique_hypotheses_test": len({it["gold_hyp_id"] for it in test_items}),
        },
        "anti_leakage_audit": full_audit,
        "cal_items": cal_items,
        "test_items": test_items,
    }

    MANIFEST_PILOT_PATH.write_text(json.dumps(pilot_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    MANIFEST_FULL_PATH.write_text(json.dumps(full_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return pilot_manifest, full_manifest


def load_contractnli_pilot_dataset() -> List[Dict[str, Any]]:
    if MANIFEST_PILOT_PATH.exists():
        return json.loads(MANIFEST_PILOT_PATH.read_text(encoding="utf-8"))["pilot_items"]
    pilot_m, _ = build_and_freeze_contractnli_manifests(force=False)
    return pilot_m["pilot_items"]


def load_contractnli_triage_dataset() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if MANIFEST_FULL_PATH.exists():
        m = json.loads(MANIFEST_FULL_PATH.read_text(encoding="utf-8"))
        return m["cal_items"], m["test_items"]
    _, full_m = build_and_freeze_contractnli_manifests(force=False)
    return full_m["cal_items"], full_m["test_items"]


def contractnli_clause_select_oracle(
    item: Dict[str, Any], question: str, friction_rate: float = 0.15
) -> Tuple[str, bool]:
    """Deterministic legal ClauseSelect retrieval + 15% partial-omission friction."""
    if not (question or "").strip():
        return "No clarifying question was asked.", False
    if not item["is_underspec"] or not item.get("atomic_facts"):
        return "All operative contract clauses for this review packet were already provided in the initial excerpt.", False

    facts: List[str] = list(item["atomic_facts"])
    q_tokens = {
        w
        for w in re.findall(r"[a-zA-Z0-9]+", question.lower())
        if len(w) >= 3 and w not in _LEGAL_STOPWORDS
    }
    has_overlap = any(
        bool(
            q_tokens
            & {
                w
                for w in re.findall(r"[a-zA-Z0-9]+", f.lower())
                if len(w) >= 3 and w not in _LEGAL_STOPWORDS
            }
        )
        for f in facts
    )
    q_low = question.lower()
    is_broad_legal = any(k in q_low for k in _BROAD_LEGAL_KEYWORDS)
    if (not has_overlap) and (not is_broad_legal):
        return (
            "The contract requester is unsure which NDA section you mean—please ask about specific confidentiality, "
            "termination, remedies, third-party sharing, or return clauses.",
            False,
        )

    h = int(hashlib.sha256(item["qid"].encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < int(round(friction_rate * 100)):
        kept = facts[: max(1, len(facts) // 3)]
        return (
            "Requester partial reply: "
            + " ".join(kept)
            + " (Requester note: I only had that initial excerpt handy; I can pull the rest of the section if still needed.)",
            True,
        )
    return "Requester clarification — additional NDA clauses: " + " ".join(facts), True


def contractnli_turn2_oracle(
    item: Dict[str, Any], turn1_revealed: bool, friction_rate: float = 0.15
) -> Tuple[str, bool]:
    """Deterministic Turn-2 oracle returning remaining withheld clauses iff Turn-1 hit partial friction."""
    if not item["is_underspec"] or not item.get("atomic_facts") or not turn1_revealed:
        return "No additional clauses were found beyond what I already provided.", False
    facts: List[str] = list(item["atomic_facts"])
    h = int(hashlib.sha256(item["qid"].encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < int(round(friction_rate * 100)) and len(facts) > max(1, len(facts) // 3):
        rest = facts[max(1, len(facts) // 3) :]
        return "Requester follow-up — remaining NDA clauses: " + " ".join(rest), True
    return "No additional clauses were found beyond what I already provided.", False


if __name__ == "__main__":
    p_m, f_m = build_and_freeze_contractnli_manifests(force=True)
    print("Frozen Pilot Manifest:", MANIFEST_PILOT_PATH)
    print("Pilot Counts:", json.dumps(p_m["counts"], indent=2))
    print("Pilot Audit:", json.dumps(p_m["anti_leakage_audit"], indent=2))
    print("Frozen Full Manifest:", MANIFEST_FULL_PATH)
    print("Full Counts:", json.dumps(f_m["counts"], indent=2))
    print("Full Audit:", json.dumps(f_m["anti_leakage_audit"], indent=2))
