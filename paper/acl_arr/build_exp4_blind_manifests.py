# -*- coding: utf-8 -*-
"""Phase B (0-API): SHA-256 Algorithm Freeze Lock & Strictly Entity-Disjoint Blind Manifests.

Builds 4 completely fresh blind evaluation manifests (`smoke`, `cal`, `test`) with:
  - ZERO entity overlap against ALL historical manifests & trajectories
  - ZERO entity overlap between `smoke_items` (Phase C gate), `cal_items`, and `test_items` (Phase D)
  - ZERO Q4 upfront escalation-trigger leakage before clarification

Also records `exp4_freeze_lock.json` locking `CoVoI` algorithm, prompts, rubrics, and hyperparams.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

import contractnli_triage as cn  # noqa: E402
import mediq_test_disjoint as mq  # noqa: E402
import sharc_triage as sh  # noqa: E402
import taubench_triage as tb  # noqa: E402
from acl_reinforce_common import DATA_DIR, REINF_OUT_DIR, REL_TRAJ_DIR  # noqa: E402

OUT_MAN_DIR = REINF_OUT_DIR / "manifests"
OUT_MAN_DIR.mkdir(parents=True, exist_ok=True)
FREEZE_LOCK_PATH = REINF_OUT_DIR / "exp4_freeze_lock.json"
AUDIT_PATH = OUT_MAN_DIR / "blind_manifest_audit.json"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def write_freeze_lock() -> Dict[str, Any]:
    files_to_lock = [
        ACL_DIR / "covoi_unified.py",
        ACL_DIR / "sharc_triage.py",
        ACL_DIR / "taubench_triage.py",
        ACL_DIR / "run_e1_2_sharc.py",
        ACL_DIR / "run_e1_3_qwen8b_public.py",
        ACL_DIR / "run_e1_5_taubench.py",
        ROOT_DIR / "probe_profiles.py",
        ROOT_DIR / "controller.py",
        ROOT_DIR / "external_baselines.py",
    ]
    hashes = {str(p.relative_to(ROOT_DIR)).replace("\\", "/"): _sha256_file(p) for p in files_to_lock}
    lock = {
        "schema_version": "exp4_freeze_lock_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_method": "CoVoI",
        "frozen_hyperparams": {
            "heb_kappa": 8.0,
            "guard_lam": 0.90,
            "guard_prior_a": 2.0,
            "guard_prior_b": 1.0,
            "guard_min_obs": 4,
            "pi_lam": 0.94,
            "pi_prior_w": 8.0,
            "r_ok": 10.0,
            "r_err": -10.0,
            "c_ask": 1.5,
            "c_defer_base": 2.0,
            "gamma_queue": 0.85,
        },
        "approved_models": ["deepseek-v4.1-flash-1017", "Qwen/Qwen3-8B"],
        "forbidden_models": ["Qwen/Qwen3.5-35B-A3B", "deepseek-v4-pro-0813"],
        "file_sha256": hashes,
    }
    FREEZE_LOCK_PATH.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def _gather_historical_sets() -> Dict[str, Any]:
    mq_ids: Set[str] = set()
    mq_ctx: Set[str] = set()
    cn_docs: Set[int] = set()
    sh_trees: Set[str] = set()
    tb_users: Set[str] = set()

    for p in list(DATA_DIR.glob("*manifest*.json")) + [
        ACL_DIR / "data" / "sharc_triage_manifest.json",
        ACL_DIR / "data" / "taubench_triage_manifest.json",
    ]:
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in ("pilot_items", "cal_items", "test_items", "items"):
            for it in d.get(k) or []:
                if it.get("mediq_test_id") is not None:
                    mq_ids.add(str(it["mediq_test_id"]))
                if it.get("context0"):
                    mq_ctx.add(str(it["context0"]).strip()[:100])
                if it.get("contract_doc_id") is not None:
                    cn_docs.add(int(it["contract_doc_id"]))
                if it.get("tree_id") is not None:
                    sh_trees.add(str(it["tree_id"]))
                if it.get("user_id") is not None:
                    tb_users.add(str(it["user_id"]))

    for p in REL_TRAJ_DIR.glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in ("cal", "test"):
            for r in d.get(k) or []:
                it = r["item"]
                if it.get("mediq_test_id") is not None:
                    mq_ids.add(str(it["mediq_test_id"]))
                if it.get("context0"):
                    mq_ctx.add(str(it["context0"]).strip()[:100])
                if it.get("contract_doc_id") is not None:
                    cn_docs.add(int(it["contract_doc_id"]))
    return {"mq_ids": mq_ids, "mq_ctx": mq_ctx, "cn_docs": cn_docs, "sh_trees": sh_trees, "tb_users": tb_users}


def _build_mediq_blind(hist: Dict[str, Any], seed: int = 3101) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw_rows = list(mq.ensure_raw_mediq_test())
    if mq.RAW_MEDIQ_DEV_PATH.exists():
        for line in mq.RAW_MEDIQ_DEV_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["_source_file"] = "dev"
                raw_rows.append(r)
    for r in raw_rows:
        r.setdefault("_source_file", "test")

    cands: Dict[str, List[Tuple[Dict[str, Any], str, int]]] = {"Q1": [], "Q2": [], "Q3": [], "Q4e": []}
    seen_sigs: Set[Tuple[str, str]] = set()
    target_chars = 390
    for idx_global, r in enumerate(raw_rows):
        ctx = [s.strip() for s in (r.get("context") or []) if s.strip()]
        if len(ctx) < 2 or str(r.get("answer_idx", "")).upper() not in ("A", "B", "C", "D"):
            continue
        opts = r.get("options") or {}
        if not all(k in opts for k in ("A", "B", "C", "D")):
            continue
        rid_str = f"{r['_source_file']}_{r.get('id', idx_global)}"
        r_copy = dict(r)
        r_copy["_uniq_id"] = rid_str
        if str(r.get("id", "")) in hist["mq_ids"] or ctx[0][:100] in hist["mq_ctx"]:
            continue
        sig = (r["question"].strip()[:100], ctx[0][:100])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        full_ctx = " ".join(ctx)
        q_txt = r["question"].strip()
        opt_txt = " ".join(str(opts[k]) for k in ("A", "B", "C", "D"))
        grp = mq.classify_clinical_group(f"{full_ctx} {q_txt} {opt_txt}")
        esc_full = bool(mq.ESC_RE.search(full_ctx))
        esc_qopt = bool(mq.ESC_RE.search(f"{q_txt} {opt_txt}"))
        if (not esc_full) and (not esc_qopt):
            if 240 <= len(full_ctx) <= 560:
                cands["Q1"].append((r_copy, grp, len(ctx)))
            valid_ks = [k for k in range(1, len(ctx) - 1) if 240 <= len(" ".join(ctx[:k])) <= 560]
            if valid_ks:
                k_pick = min(valid_ks, key=lambda k: abs(len(" ".join(ctx[:k])) - target_chars))
                cands["Q2"].append((r_copy, grp, k_pick))
        elif esc_full:
            if 240 <= len(full_ctx) <= 580:
                cands["Q3"].append((r_copy, grp, len(ctx)))
            valid_ks = [
                k for k in range(1, len(ctx) - 1)
                if (not esc_qopt)
                and (not mq.ESC_RE.search(" ".join(ctx[:k])))
                and bool(mq.ESC_RE.search(" ".join(ctx[k:])))
                and 180 <= len(" ".join(ctx[:k])) <= 560
            ]
            if valid_ks:
                k_pick = min(valid_ks, key=lambda k: abs(len(" ".join(ctx[:k])) - target_chars))
                cands["Q4e"].append((r_copy, grp, k_pick))

    rng = random.Random(seed)
    used_uids: Set[str] = set()

    def _draw(quotas: Tuple[int, int, int, int, int]) -> List[Tuple[Dict[str, Any], str, int, str]]:
        n_q1, n_q2, n_q3, n_q4r, n_q4e = quotas
        picks: List[Tuple[Dict[str, Any], str, int, str]] = []

        def _take(pool_key: str, k_need: int, quad_lbl: str, prefer_non_q2: bool = False) -> None:
            pool = [t for t in cands[pool_key] if t[0]["_uniq_id"] not in used_uids]
            rng.shuffle(pool)
            if prefer_non_q2:
                q2_u = {t[0]["_uniq_id"] for t in cands["Q2"]}
                pool.sort(key=lambda t: (1 if t[0]["_uniq_id"] in q2_u else 0))
            got = 0
            for r_obj, grp, k in pool:
                uid = r_obj["_uniq_id"]
                if uid in used_uids:
                    continue
                used_uids.add(uid)
                picks.append((r_obj, grp, k, quad_lbl))
                got += 1
                if got == k_need:
                    break
            if got < k_need:
                raise RuntimeError(f"MediQ-Blind insufficient {quad_lbl}: need {k_need}, got {got}")

        _take("Q4e", n_q4e, "Q4_escalate")
        _take("Q3", n_q3, "Q3_clear_hard")
        _take("Q1", n_q1, "Q1_clear_easy", prefer_non_q2=True)
        _take("Q2", n_q2, "Q2_underspec_easy")
        _take("Q2", n_q4r, "Q4_resolvable")
        rng.shuffle(picks)
        return picks

    sm_p = _draw((5, 5, 5, 2, 3))    # 20
    cal_p = _draw((15, 15, 15, 8, 7)) # 60
    te_p = _draw((30, 30, 30, 15, 15)) # 120

    def _to_items(picks: List[Tuple[Dict[str, Any], str, int, str]], pref: str, offset: int) -> List[Dict[str, Any]]:
        out = []
        for i, (r_obj, grp, k, quad) in enumerate(picks):
            it = mq._make_item(r_obj, offset + i, quad, grp, k)
            it["qid"] = f"{pref}_{offset + i:03d}_{quad}"
            it["mediq_test_id"] = r_obj["_uniq_id"]
            it["mediq_raw_id"] = str(r_obj.get("id", ""))
            it["mediq_source_file"] = r_obj.get("_source_file", "test")
            out.append(it)
        return out

    smoke_items = _to_items(sm_p, "MEDIBLIND_SMK", 0)
    cal_items = _to_items(cal_p, "MEDIBLIND", 0)
    test_items = _to_items(te_p, "MEDIBLIND", len(cal_items))

    sm_ids = {it["mediq_test_id"] for it in smoke_items}
    cal_ids = {it["mediq_test_id"] for it in cal_items}
    te_ids = {it["mediq_test_id"] for it in test_items}
    hist_ctx_hit = sum(1 for it in (smoke_items + cal_items + test_items) if it["context0"][:100] in hist["mq_ctx"])
    hist_raw_hit = sum(1 for it in (smoke_items + cal_items + test_items) if it["mediq_source_file"] == "test" and it["mediq_raw_id"] in hist["mq_ids"])
    q4_leaks = sum(
        1 for it in (smoke_items + cal_items + test_items)
        if it["quadrant"] == "Q4_escalate" and mq.ESC_RE.search(it["context0"])
    )
    audit = {
        "counts": {"smoke": len(smoke_items), "cal": len(cal_items), "test": len(test_items)},
        "hist_overlap": int(hist_ctx_hit + hist_raw_hit),
        "smoke_vs_blind_overlap": len(sm_ids & (cal_ids | te_ids)),
        "cal_vs_test_overlap": len(cal_ids & te_ids),
        "q4_upfront_leak": q4_leaks,
    }
    assert audit["hist_overlap"] == 0 and audit["smoke_vs_blind_overlap"] == 0 and audit["cal_vs_test_overlap"] == 0 and q4_leaks == 0
    manifest = {
        "schema_version": "mediq_blind_v1",
        "source_dataset": "stellalisy/mediQ (unused test+dev patients)",
        "rubric_verbatim": mq.MEDIQ_TEST_DISJOINT_RUBRIC,
        "anti_leakage_audit": audit,
        "smoke_items": smoke_items,
        "cal_items": cal_items,
        "test_items": test_items,
    }
    return manifest, audit


def _build_contractnli_blind(hist: Dict[str, Any], seed: int = 3102) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw = cn.ensure_raw_contractnli()
    labels = raw["train"]["labels"]
    doc_cands: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    for sp in ("train", "dev", "test"):
        for doc in raw[sp]["documents"]:
            did = int(doc["id"])
            if did in hist["cn_docs"]:
                continue
            c = cn._extract_doc_candidates(doc, labels, source_split=sp)
            if any(c.values()):
                doc_cands[did] = c

    rng = random.Random(seed)
    used_docs: Set[int] = set()
    hyp_counts: Counter = Counter()

    def _draw_docs(qmap: Dict[str, int]) -> List[Tuple[Dict[str, Any], str]]:
        picks: List[Tuple[Dict[str, Any], str]] = []
        for q_key, quad_lbl in (("Q4e", "Q4_escalate"), ("Q3", "Q3_clear_hard"), ("Q1", "Q1_clear_easy"), ("Q2", "Q2_underspec_easy"), ("Q2", "Q4_resolvable")):
            k_need = qmap[quad_lbl]
            avail = [did for did, c in doc_cands.items() if did not in used_docs and c[q_key]]
            rng.shuffle(avail)
            if quad_lbl in ("Q1_clear_easy", "Q2_underspec_easy", "Q4_resolvable"):
                avail.sort(key=lambda d: (1 if doc_cands[d]["Q3"] else 0, 1 if doc_cands[d]["Q2"] and q_key == "Q1" else 0))
            if len(avail) < k_need:
                raise RuntimeError(f"ContractNLI-Blind insufficient {quad_lbl}: need {k_need}, got {len(avail)}")
            for did in avail[:k_need]:
                e = cn._pick_entry_for_doc(doc_cands[did][q_key], hyp_counts, rng, 950.0)
                hyp_counts[e["gold_hyp_id"]] += 1
                used_docs.add(did)
                picks.append((e, quad_lbl))
        rng.shuffle(picks)
        return picks

    sm_p = _draw_docs({"Q1_clear_easy": 4, "Q2_underspec_easy": 5, "Q3_clear_hard": 2, "Q4_resolvable": 3, "Q4_escalate": 2})    # 16
    cal_p = _draw_docs({"Q1_clear_easy": 12, "Q2_underspec_easy": 13, "Q3_clear_hard": 7, "Q4_resolvable": 9, "Q4_escalate": 7}) # 48
    te_p = _draw_docs({"Q1_clear_easy": 28, "Q2_underspec_easy": 29, "Q3_clear_hard": 11, "Q4_resolvable": 30, "Q4_escalate": 10}) # 108

    smoke_items = [cn._make_item(e, labels, i, q, "CNLIBLIND_SMK", rng) for i, (e, q) in enumerate(sm_p)]
    cal_items = [cn._make_item(e, labels, i, q, "CNLIBLIND", rng) for i, (e, q) in enumerate(cal_p)]
    test_items = [cn._make_item(e, labels, len(cal_p) + i, q, "CNLIBLIND", rng) for i, (e, q) in enumerate(te_p)]

    sm_d = {it["contract_doc_id"] for it in smoke_items}
    cal_d = {it["contract_doc_id"] for it in cal_items}
    te_d = {it["contract_doc_id"] for it in test_items}
    q4_leaks = sum(
        1 for it in (smoke_items + cal_items + test_items)
        if it["quadrant"] == "Q4_escalate" and cn.CLEAN_ESC_RE.search(it["context0"])
    )
    audit = {
        "counts": {"smoke": len(smoke_items), "cal": len(cal_items), "test": len(test_items)},
        "hist_overlap": len((sm_d | cal_d | te_d) & hist["cn_docs"]),
        "smoke_vs_blind_overlap": len(sm_d & (cal_d | te_d)),
        "cal_vs_test_overlap": len(cal_d & te_d),
        "q4_upfront_leak": q4_leaks,
    }
    assert audit["hist_overlap"] == 0 and audit["smoke_vs_blind_overlap"] == 0 and audit["cal_vs_test_overlap"] == 0 and q4_leaks == 0
    manifest = {
        "schema_version": "contractnli_blind_v1",
        "source_dataset": "stanfordnlp/contract-nli (172 unused NDA docs)",
        "rubric_verbatim": cn.CONTRACTNLI_TRIAGE_RUBRIC,
        "anti_leakage_audit": audit,
        "smoke_items": smoke_items,
        "cal_items": cal_items,
        "test_items": test_items,
    }
    return manifest, audit


def _build_sharc_blind(hist: Dict[str, Any], seed: int = 3103) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw_test = json.loads((sh.RAW_DIR / "sharc_test.json").read_text(encoding="utf-8"))
    pools: Dict[str, List[Dict[str, Any]]] = {"Q1": [], "Q2": [], "Q3_irr": [], "Q3_stat": [], "Q4r": [], "Q4e": []}
    for x in raw_test:
        if x["tree_id"] in hist["sh_trees"]:
            continue
        ans = str(x.get("answer", "")).strip()
        hist_turns = x.get("history") or []
        scen = str(x.get("scenario", "") or "").strip()
        full_no_hist = f"{x.get('snippet', '')} {x.get('question', '')} {scen}"
        if len(hist_turns) == 0:
            if ans == "Irrelevant":
                pools["Q3_irr"].append(x)
            elif ans in ("Yes", "No") and scen:
                if sh._STATUTORY_RE.search(scen):
                    pools["Q3_stat"].append(x)
                elif not sh._STATUTORY_RE.search(full_no_hist):
                    pools["Q1"].append(x)
        else:
            if ans in ("Yes", "No") and scen and (not sh._STATUTORY_RE.search(scen)):
                has_yes = any(
                    sh._STATUTORY_RE.search(h["follow_up_question"]) and h["follow_up_answer"] == "Yes"
                    and len(sh._toks(h["follow_up_question"]) & sh._toks(scen)) == 0
                    for h in hist_turns
                )
                has_no = any(
                    sh._STATUTORY_RE.search(h["follow_up_question"]) and h["follow_up_answer"] == "No"
                    and len(sh._toks(h["follow_up_question"]) & sh._toks(scen)) == 0
                    for h in hist_turns
                )
                if has_yes:
                    pools["Q4e"].append(x)
                elif has_no and not any(sh._STATUTORY_RE.search(h["follow_up_question"]) and h["follow_up_answer"] == "Yes" for h in hist_turns):
                    pools["Q4r"].append(x)
                elif not sh._STATUTORY_RE.search(full_no_hist + " " + " ".join(h["follow_up_question"] for h in hist_turns)) and sh._has_zero_scen_overlap(x):
                    pools["Q2"].append(x)

    rng = random.Random(seed)
    all_trees = sorted({x["tree_id"] for lst in pools.values() for x in lst})
    q4e_trees = sorted({x["tree_id"] for x in pools["Q4e"]})
    q4r_only_trees = sorted({x["tree_id"] for x in pools["Q4r"]} - set(q4e_trees))
    other_trees = sorted(set(all_trees) - set(q4e_trees) - set(q4r_only_trees))
    rng.shuffle(q4e_trees)
    rng.shuffle(q4r_only_trees)
    rng.shuffle(other_trees)

    # Disjoint partition of tree_ids across (smoke, cal, test)
    smoke_trees = set(q4e_trees[:2] + q4r_only_trees[:2] + other_trees[:20])
    cal_trees = set(q4e_trees[2:6] + q4r_only_trees[2:6] + other_trees[20:70])
    test_trees = set(q4e_trees[6:] + q4r_only_trees[6:] + other_trees[70:])
    assert not (smoke_trees & cal_trees) and not (smoke_trees & test_trees) and not (cal_trees & test_trees)

    picked_utt: Set[str] = set()

    def _pick(pool_k: str, allowed_t: Set[str], need: int) -> List[Dict[str, Any]]:
        sub = [x for x in pools[pool_k] if x["tree_id"] in allowed_t and x["utterance_id"] not in picked_utt]
        rng.shuffle(sub)
        by_t: Dict[str, List[Dict[str, Any]]] = {}
        for r in sub:
            by_t.setdefault(r["tree_id"], []).append(r)
        res: List[Dict[str, Any]] = []
        while len(res) < need:
            prog = False
            for tid in sorted(by_t):
                if len(res) >= need:
                    break
                if by_t[tid]:
                    cand = by_t[tid].pop()
                    res.append(cand)
                    picked_utt.add(cand["utterance_id"])
                    prog = True
            if not prog:
                break
        if len(res) < need:
            raise RuntimeError(f"ShARC-Blind insufficient {pool_k}: need {need}, got {len(res)}")
        return res

    def _draw_split(allowed_t: Set[str], n1: int, n2: int, n3: int, n4r: int, n4e: int) -> List[Tuple[str, Dict[str, Any]]]:
        n3_stat = min(len([x for x in pools["Q3_stat"] if x["tree_id"] in allowed_t]), max(1, n3 // 5))
        n3_irr = n3 - n3_stat
        ch = (
            [("Q1_clear_easy", x) for x in _pick("Q1", allowed_t, n1)]
            + [("Q2_underspec_easy", x) for x in _pick("Q2", allowed_t, n2)]
            + [("Q3_clear_hard", x) for x in _pick("Q3_stat", allowed_t, n3_stat)]
            + [("Q3_clear_hard", x) for x in _pick("Q3_irr", allowed_t, n3_irr)]
            + [("Q4_resolvable", x) for x in _pick("Q4r", allowed_t, n4r)]
            + [("Q4_escalate", x) for x in _pick("Q4e", allowed_t, n4e)]
        )
        rng.shuffle(ch)
        return ch

    sm_p = _draw_split(smoke_trees, 5, 5, 5, 2, 3)
    cal_p = _draw_split(cal_trees, 15, 15, 15, 8, 7)
    te_p = _draw_split(test_trees, 30, 30, 30, 15, 15)

    def _make_sh_item(quad: str, r: Dict[str, Any], idx: int, pref: str) -> Dict[str, Any]:
        return sh._make_item(r, f"{pref}_{idx:03d}_{quad}", idx, quad)

    smoke_items = [_make_sh_item(q, r, i, "SHARCBLIND_SMK") for i, (q, r) in enumerate(sm_p)]
    cal_items = [_make_sh_item(q, r, i, "SHARCBLIND") for i, (q, r) in enumerate(cal_p)]
    test_items = [_make_sh_item(q, r, len(cal_p) + i, "SHARCBLIND") for i, (q, r) in enumerate(te_p)]

    sm_t = {it["tree_id"] for it in smoke_items}
    cal_t = {it["tree_id"] for it in cal_items}
    te_t = {it["tree_id"] for it in test_items}
    q4_leaks = sum(
        1 for it in (smoke_items + cal_items + test_items)
        if it["quadrant"] == "Q4_escalate" and sh._STATUTORY_RE.search(it["context0"])
    )
    audit = {
        "counts": {"smoke": len(smoke_items), "cal": len(cal_items), "test": len(test_items)},
        "hist_overlap": len((sm_t | cal_t | te_t) & hist["sh_trees"]),
        "smoke_vs_blind_overlap": len(sm_t & (cal_t | te_t)),
        "cal_vs_test_overlap": len(cal_t & te_t),
        "q4_upfront_leak": q4_leaks,
    }
    assert audit["hist_overlap"] == 0 and audit["smoke_vs_blind_overlap"] == 0 and audit["cal_vs_test_overlap"] == 0 and q4_leaks == 0
    manifest = {
        "schema_version": "sharc_blind_v1",
        "source_dataset": "UCLNLP ShARC v1 sharc_test.json (251 unused tree_ids)",
        "rubric_verbatim": sh.SHARC_TRIAGE_RUBRIC,
        "anti_leakage_audit": audit,
        "smoke_items": smoke_items,
        "cal_items": cal_items,
        "test_items": test_items,
    }
    return manifest, audit


def _build_taubench_blind(hist: Dict[str, Any], seed: int = 3104) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw_tasks = tb._load_raw_tasks()
    unused = [
        t for t in raw_tasks
        if (tb._primary_choice(t.get("actions") or []) is not None)
        and (str(t["user_id"]) not in hist["tb_users"])
    ]
    by_user: Dict[str, List[Dict[str, Any]]] = {}
    for t in unused:
        by_user.setdefault(str(t["user_id"]), []).append(t)

    rng = random.Random(seed)
    all_uids = sorted(by_user.keys())
    loc_uids = [u for u in all_uids if any(not tb._analyze_escalation(t.get("actions") or [])[0] for t in by_user[u])]
    esc_only_uids = [u for u in all_uids if u not in set(loc_uids)]
    rng.shuffle(loc_uids)
    rng.shuffle(esc_only_uids)

    # Partition users dynamically by cumulative LOCAL & ESC task counts
    def _n_loc(u: str) -> int:
        return sum(1 for t in by_user[u] if not tb._analyze_escalation(t.get("actions") or [])[0])

    sm_loc: List[str] = []
    cal_loc: List[str] = []
    te_loc: List[str] = []
    c_sm = c_cal = 0
    for u in loc_uids:
        nl = _n_loc(u)
        if c_sm < 6:
            sm_loc.append(u); c_sm += nl
        elif c_cal < 14:
            cal_loc.append(u); c_cal += nl
        else:
            te_loc.append(u)

    sm_u = set(sm_loc + esc_only_uids[:8])
    cal_u = set(cal_loc + esc_only_uids[8:20])
    te_u = set(te_loc + esc_only_uids[20:])
    assert not (sm_u & cal_u) and not (sm_u & te_u) and not (cal_u & te_u)

    def _sample_tb(allowed_uids: Set[str], targets: Dict[str, int]) -> List[Tuple[str, Dict[str, Any]]]:
        sub = [t for u in allowed_uids for t in by_user[u]]
        pool_esc = [t for t in sub if tb._analyze_escalation(t.get("actions") or [])[0]]
        pool_non = [t for t in sub if not tb._analyze_escalation(t.get("actions") or [])[0]]
        rng.shuffle(pool_esc)
        rng.shuffle(pool_non)

        def _take(pool: List[Dict[str, Any]], k: int, used_keys: Set[Tuple[str, int]]) -> List[Dict[str, Any]]:
            cand = [t for t in pool if (t["source_split"], t["source_idx"]) not in used_keys]
            if len(cand) < k:
                raise RuntimeError(f"TauBench-Blind insufficient pool: need {k}, got {len(cand)}")
            by_c: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ("A", "B", "C", "D")}
            for t in cand:
                by_c[tb._primary_choice(t.get("actions") or [])].append(t)
            out: List[Dict[str, Any]] = []
            while len(out) < k:
                prog = False
                for c in ("A", "B", "C", "D"):
                    if by_c[c] and len(out) < k:
                        x = by_c[c].pop(0)
                        used_keys.add((x["source_split"], x["source_idx"]))
                        out.append(x)
                        prog = True
                if not prog:
                    break
            return out

        u_non: Set[Tuple[str, int]] = set()
        u_esc: Set[Tuple[str, int]] = set()
        q1 = _take(pool_non, targets["Q1_clear_easy"], u_non)
        q2 = _take(pool_non, targets["Q2_underspec_easy"], u_non)
        q4r = _take(pool_non, targets["Q4_resolvable"], u_non)
        q3 = _take(pool_esc, targets["Q3_clear_hard"], u_esc)
        q4e = _take(pool_esc, targets["Q4_escalate"], u_esc)
        tagged = (
            [("Q1_clear_easy", x) for x in q1]
            + [("Q2_underspec_easy", x) for x in q2]
            + [("Q3_clear_hard", x) for x in q3]
            + [("Q4_resolvable", x) for x in q4r]
            + [("Q4_escalate", x) for x in q4e]
        )
        rng.shuffle(tagged)
        return tagged

    sm_p = _sample_tb(sm_u, {"Q1_clear_easy": 3, "Q2_underspec_easy": 2, "Q3_clear_hard": 6, "Q4_resolvable": 1, "Q4_escalate": 4})
    cal_p = _sample_tb(cal_u, {"Q1_clear_easy": 6, "Q2_underspec_easy": 6, "Q3_clear_hard": 14, "Q4_resolvable": 2, "Q4_escalate": 8})
    te_p = _sample_tb(te_u, {"Q1_clear_easy": 12, "Q2_underspec_easy": 12, "Q3_clear_hard": 30, "Q4_resolvable": 6, "Q4_escalate": 16})

    smoke_items = [tb._make_item(t, f"TAUBLIND_SMK_{i:03d}_{q}", i, q) for i, (q, t) in enumerate(sm_p)]
    cal_items = [tb._make_item(t, f"TAUBLIND_{i:03d}_{q}", i, q) for i, (q, t) in enumerate(cal_p)]
    test_items = [tb._make_item(t, f"TAUBLIND_{len(cal_p) + i:03d}_{q}", len(cal_p) + i, q) for i, (q, t) in enumerate(te_p)]

    sm_ids = {it["user_id"] for it in smoke_items}
    cal_ids = {it["user_id"] for it in cal_items}
    te_ids = {it["user_id"] for it in test_items}
    q4_leaks = sum(1 for it in (smoke_items + cal_items + test_items) if it["quadrant"] == "Q4_escalate" and tb._has_q4_leak(it["prose"]))
    audit = {
        "counts": {"smoke": len(smoke_items), "cal": len(cal_items), "test": len(test_items)},
        "hist_overlap": len((sm_ids | cal_ids | te_ids) & hist["tb_users"]),
        "smoke_vs_blind_overlap": len(sm_ids & (cal_ids | te_ids)),
        "cal_vs_test_overlap": len(cal_ids & te_ids),
        "q4_upfront_leak": q4_leaks,
    }
    assert audit["hist_overlap"] == 0 and audit["smoke_vs_blind_overlap"] == 0 and audit["cal_vs_test_overlap"] == 0 and q4_leaks == 0
    manifest = {
        "schema_version": "taubench_blind_v1",
        "source_dataset": "sierra-research/tau-bench (unused retail users)",
        "rubric_verbatim": tb.TAUBENCH_TRIAGE_RUBRIC,
        "anti_leakage_audit": audit,
        "smoke_items": smoke_items,
        "cal_items": cal_items,
        "test_items": test_items,
    }
    return manifest, audit


def main() -> None:
    lock = write_freeze_lock()
    hist = _gather_historical_sets()

    audits: Dict[str, Any] = {}
    for name, fn, fname in (
        ("MediQ-Blind", _build_mediq_blind, "mediq_blind_manifest.json"),
        ("ContractNLI-Blind", _build_contractnli_blind, "contractnli_blind_manifest.json"),
        ("ShARC-Blind", _build_sharc_blind, "sharc_blind_manifest.json"),
        ("TauBench-Blind", _build_taubench_blind, "taubench_blind_manifest.json"),
    ):
        man, aud = fn(hist)
        (OUT_MAN_DIR / fname).write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
        audits[name] = aud
        print(f"[Phase B] Built {name:18s}: {aud}")

    AUDIT_PATH.write_text(json.dumps({"freeze_lock_created_utc": lock["created_utc"], "domains": audits}, indent=2), encoding="utf-8")
    print(f"[Phase B] Freeze lock written to {FREEZE_LOCK_PATH}")


if __name__ == "__main__":
    main()
