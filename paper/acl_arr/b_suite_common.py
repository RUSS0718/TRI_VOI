# -*- coding: utf-8 -*-
"""Shared infrastructure for Plan B (Issue #39): Top-Venue 1:1 Baseline Upgrade.

Guarantees:
1. TokenRhythm (`deepseek-v4.1-flash-1017`) strictly uses ONLY `JIYUAN_2`, `JIYUAN_3`, `JIYUAN_4`.
2. SiliconFlow (`Qwen/Qwen3-8B`) uses the `API_KEY*` pool.
3. Persistent dual-provider budget enforcement (`paper/acl_arr/results/b1_b4_budget_state.json`),
   defaulting to TokenRhythm <= RMB 30.0 and SiliconFlow <= RMB 8.0.
4. Zero writes to any frozen core files (`controller.py`, `external_baselines.py`,
   `probe_profiles.py`, `covoi_unified.py`, `exp4_freeze_lock.json`, `anonymized_release/*`).
5. Never logs or prints API key values.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

import acl_llm_client as acl_cli  # noqa: E402
from acl_llm_client import (  # noqa: E402
    ACL_RESULTS_DIR,
    DEFAULT_PRICING_RMB,
    MODEL_PRICING_RMB,
    TOKENRHYTHM_URL,
    ACLBudgetLimitReached,
    ProviderAuthOrBalanceError,
    _cache_get,
    _cache_put,
    _load_provider_pool,
    _log_call,
    _provider_for,
    call_acl_llm,
    make_cache_key,
    strip_thinking,
)
from acl_reinforce_common import (  # noqa: E402
    ACL_DATA_DIR,
    ACL_TRAJ_DIR,
    DATA_DIR,
    REL_TRAJ_DIR,
    build_entity_map_from_manifests,
    get_primary_public_domains,
    load_traj_split,
)
from contractnli_triage import CONTRACTNLI_TRIAGE_RUBRIC, contractnli_clause_select_oracle  # noqa: E402
from controller import (  # noqa: E402
    HeldOutCalibrator,
    build_real_specialist_token_maps,
    extract_answer_with_status,
    parse_json_obj_with_status,
)
from mediq_test_disjoint import MEDIQ_TEST_DISJOINT_RUBRIC  # noqa: E402
from probe_profiles import build_wave_b_specs, get_item_profile  # noqa: E402
from public_tri import mediq_fact_select_oracle  # noqa: E402
from run_acl_0api_suite import _real_spec_maps  # noqa: E402
from covoi_unified import make_heb_calibrator  # noqa: E402
from run_e1_2_sharc import _build_sharc_wave_b_specs  # noqa: E402
from run_e1_5_taubench import _build_tau_wave_b_specs  # noqa: E402
from sharc_triage import SHARC_TRIAGE_RUBRIC, sharc_followup_oracle  # noqa: E402
from taubench_triage import TAUBENCH_TRIAGE_RUBRIC, taubench_followup_oracle  # noqa: E402

OUT_B_DIR = ACL_DIR / "all_experiments" / "09_top_venue_1to1_baselines"
OUT_B_DIR.mkdir(parents=True, exist_ok=True)
B_CACHE_DIR = ACL_RESULTS_DIR / "b_suite_caches"
B_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAN_DIR = ACL_DIR / "all_experiments" / "07_acl_reinforcement" / "manifests"
BUDGET_STATE_PATH = ACL_RESULTS_DIR / "b1_b4_budget_state.json"

ALLOWED_JIYUAN_KEYS = ("JIYUAN_2", "JIYUAN_3", "JIYUAN_4")

_JY_LOCK = threading.Lock()
_JY_POOL: Optional[List[Tuple[str, str]]] = None
_JY_DEAD: set = set()
_JY_RR: int = 0
_JY_LAST_TS: Dict[str, float] = {}


def load_jiyuan_2_4_pool() -> List[Tuple[str, str]]:
    """Return deduplicated [(label, secret)] strictly for JIYUAN_2, JIYUAN_3, JIYUAN_4.

    Prefers HKCU registry values first (updated keys), falling back to process ENV.
    """
    hkcu = acl_cli._read_hkcu_env()
    out: List[Tuple[str, str]] = []
    seen_vals: set = set()
    for name in ALLOWED_JIYUAN_KEYS:
        if name in hkcu and hkcu[name].strip() and hkcu[name].strip() not in seen_vals:
            val = hkcu[name].strip()
            seen_vals.add(val)
            out.append((f"HKCU:{name}", val))
        elif name in os.environ and os.environ[name].strip() and os.environ[name].strip() not in seen_vals:
            val = os.environ[name].strip()
            seen_vals.add(val)
            out.append((f"ENV:{name}", val))
    return out


def configure_jiyuan_2_4_pool() -> List[str]:
    """Lock `acl_llm_client` TokenRhythm pool strictly to JIYUAN_2..4; return labels only."""
    global _JY_POOL
    pool = load_jiyuan_2_4_pool()
    if not pool:
        raise ProviderAuthOrBalanceError("None of JIYUAN_2, JIYUAN_3, JIYUAN_4 were found in HKCU or ENV.")
    with _JY_LOCK:
        _JY_POOL = list(pool)
        _JY_DEAD.clear()
    with acl_cli._POOL_LOCK:
        acl_cli._POOLS["tokenrhythm"] = list(pool)
        acl_cli._POOL_IDX["tokenrhythm"] = 0
    return [lbl for lbl, _ in pool]


def safe_write_text(path: Path, text: str) -> None:
    """Windows-safe atomic text write (per-PID/thread temp file + WinError 5/32 retry)."""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
    for attempt in range(8):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            return
        except PermissionError:
            if attempt < 7:
                time.sleep(0.05 * (attempt + 1))
            else:
                path.write_text(text, encoding="utf-8")
                return
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


class ProviderSplitBudgetTracker:
    """Persistent cumulative budget & call tracker across Plan B invocations.

    Stores per-provider files (`_tr.json`, `_sf.json`) beside `state_path` so concurrent
    TokenRhythm and SiliconFlow processes never race on writes, and merges them cleanly.
    """

    def __init__(
        self,
        *,
        max_tokenrhythm_rmb: float = 30.0,
        max_siliconflow_rmb: float = 8.0,
        state_path: Path = BUDGET_STATE_PATH,
    ) -> None:
        self.max_tokenrhythm_rmb = float(max_tokenrhythm_rmb)
        self.max_siliconflow_rmb = float(max_siliconflow_rmb)
        self.state_path = Path(state_path)
        self.prov_paths = {
            "tokenrhythm": self.state_path.with_name(f"{self.state_path.stem}_tokenrhythm.json"),
            "siliconflow": self.state_path.with_name(f"{self.state_path.stem}_siliconflow.json"),
        }
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.state = self._load_merged()

    @staticmethod
    def _empty_prov() -> Dict[str, Any]:
        return {"live_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_rmb": 0.0, "http_451_hits": 0, "cached_hits": 0, "by_model": {}, "by_tag": {}}

    def _read_prov(self, prov: str) -> Dict[str, Any]:
        p = self.prov_paths[prov]
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
        if self.state_path.exists():
            try:
                ms = json.loads(self.state_path.read_text(encoding="utf-8"))
                old = (ms.get("by_provider") or {}).get(prov)
                if isinstance(old, dict):
                    out = self._empty_prov()
                    out.update(old)
                    return out
            except Exception:
                pass
        return self._empty_prov()

    def _load_merged(self) -> Dict[str, Any]:
        tr = self._read_prov("tokenrhythm")
        sf = self._read_prov("siliconflow")
        return self._compose_state(tr, sf)

    def _compose_state(self, tr: Dict[str, Any], sf: Dict[str, Any]) -> Dict[str, Any]:
        by_model: Dict[str, Any] = {}
        by_tag: Dict[str, Any] = {}
        for d in (tr, sf):
            for k, v in (d.get("by_model") or {}).items():
                by_model[k] = v
            for k, v in (d.get("by_tag") or {}).items():
                by_tag[k] = v
        return {
            "max_tokenrhythm_rmb": self.max_tokenrhythm_rmb,
            "max_siliconflow_rmb": self.max_siliconflow_rmb,
            "live_calls": int(tr.get("live_calls", 0)) + int(sf.get("live_calls", 0)),
            "cached_hits": int(tr.get("cached_hits", 0)) + int(sf.get("cached_hits", 0)),
            "http_451_hits": int(tr.get("http_451_hits", 0)) + int(sf.get("http_451_hits", 0)),
            "estimated_rmb": round(float(tr.get("estimated_rmb", 0.0)) + float(sf.get("estimated_rmb", 0.0)), 6),
            "by_provider": {
                "tokenrhythm": {k: tr[k] for k in ("live_calls", "prompt_tokens", "completion_tokens", "estimated_rmb")},
                "siliconflow": {k: sf[k] for k in ("live_calls", "prompt_tokens", "completion_tokens", "estimated_rmb")},
            },
            "by_model": by_model,
            "by_tag": by_tag,
            "_prov_raw": {"tokenrhythm": tr, "siliconflow": sf},
        }

    def check_provider_budget(self, provider: str) -> None:
        with self._lock:
            p = self.state["_prov_raw"][provider]
            spent = float(p.get("estimated_rmb", 0.0))
            cap = self.max_tokenrhythm_rmb if provider == "tokenrhythm" else self.max_siliconflow_rmb
            if spent >= cap:
                raise ACLBudgetLimitReached(
                    f"[{provider}] budget ceiling reached: spent={spent:.4f} >= cap={cap:.4f}"
                )

    def check_budget(self) -> None:
        self.check_provider_budget("tokenrhythm")
        self.check_provider_budget("siliconflow")

    def record(self, model_id: str, pt: int, ct: int, cached: bool, tag: str = "", http_451: bool = False) -> None:
        prov = _provider_for(model_id)
        with self._lock:
            pr = self.state["_prov_raw"][prov]
            if http_451:
                pr["http_451_hits"] = int(pr.get("http_451_hits", 0)) + 1
            if cached:
                pr["cached_hits"] = int(pr.get("cached_hits", 0)) + 1
                self.state = self._compose_state(self.state["_prov_raw"]["tokenrhythm"], self.state["_prov_raw"]["siliconflow"])
                return
            pin, pout = MODEL_PRICING_RMB.get(model_id, DEFAULT_PRICING_RMB)
            cost = (int(pt) / 1e6) * pin + (int(ct) / 1e6) * pout
            pr["live_calls"] = int(pr.get("live_calls", 0)) + 1
            pr["prompt_tokens"] = int(pr.get("prompt_tokens", 0)) + int(pt)
            pr["completion_tokens"] = int(pr.get("completion_tokens", 0)) + int(ct)
            pr["estimated_rmb"] = round(float(pr.get("estimated_rmb", 0.0)) + cost, 6)
            mb = pr.setdefault("by_model", {}).setdefault(
                model_id, {"live_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_rmb": 0.0}
            )
            mb["live_calls"] += 1
            mb["prompt_tokens"] += int(pt)
            mb["completion_tokens"] += int(ct)
            mb["estimated_rmb"] = round(float(mb["estimated_rmb"]) + cost, 6)
            if tag:
                tb = pr.setdefault("by_tag", {}).setdefault(tag, {"live_calls": 0, "estimated_rmb": 0.0})
                tb["live_calls"] += 1
                tb["estimated_rmb"] = round(float(tb["estimated_rmb"]) + cost, 6)
            self.state = self._compose_state(self.state["_prov_raw"]["tokenrhythm"], self.state["_prov_raw"]["siliconflow"])
            if int(pr["live_calls"]) % 20 == 0:
                self._save_prov_unlocked(prov)

    def _save_prov_unlocked(self, prov: str) -> None:
        p = self.prov_paths[prov]
        safe_write_text(p, json.dumps(self.state["_prov_raw"][prov], indent=2, ensure_ascii=False))
        # Re-read sibling to compose accurate merged state_path
        other = "siliconflow" if prov == "tokenrhythm" else "tokenrhythm"
        other_d = self._read_prov(other)
        tr_d = self.state["_prov_raw"]["tokenrhythm"] if prov == "tokenrhythm" else other_d
        sf_d = self.state["_prov_raw"]["siliconflow"] if prov == "siliconflow" else other_d
        merged = self._compose_state(tr_d, sf_d)
        pub = {k: v for k, v in merged.items() if k != "_prov_raw"}
        pub["updated_ts"] = round(time.time(), 2)
        safe_write_text(self.state_path, json.dumps(pub, indent=2, ensure_ascii=False))

    def save(self) -> None:
        with self._lock:
            # Save only providers that had calls in this process, or both if fresh
            for prov in ("tokenrhythm", "siliconflow"):
                if self.state["_prov_raw"][prov]["live_calls"] > 0 or not self.prov_paths[prov].exists():
                    self._save_prov_unlocked(prov)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            tr = self._read_prov("tokenrhythm") if not self.state["_prov_raw"]["tokenrhythm"]["live_calls"] else self.state["_prov_raw"]["tokenrhythm"]
            sf = self._read_prov("siliconflow") if not self.state["_prov_raw"]["siliconflow"]["live_calls"] else self.state["_prov_raw"]["siliconflow"]
            comp = self._compose_state(tr, sf)
            return {k: v for k, v in comp.items() if k != "_prov_raw"}


def _call_tokenrhythm_jy24(
    messages: List[Dict[str, str]],
    *,
    model_id: str,
    temperature: float,
    max_tokens: int,
    tag: str,
    seed_idx: int,
    tracker: Optional[ProviderSplitBudgetTracker] = None,
    forced_key_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Per-key paced TokenRhythm call restricted strictly to JIYUAN_2..4."""
    global _JY_POOL, _JY_RR
    eff_max = max(int(max_tokens), 1024)
    key = make_cache_key(model_id, messages, temperature, eff_max, tag, seed_idx)
    if forced_key_label is None:
        cached = _cache_get(model_id, key)
        if cached is not None:
            if tracker is not None:
                tracker.record(model_id, cached["prompt_tokens"], cached["completion_tokens"], True, tag=tag)
            return cached

    if tracker is not None:
        tracker.check_provider_budget("tokenrhythm")

    with _JY_LOCK:
        if _JY_POOL is None:
            _JY_POOL = load_jiyuan_2_4_pool()
        pool = list(_JY_POOL)
    if not pool:
        raise ProviderAuthOrBalanceError("JIYUAN_2..4 pool is empty.")

    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": eff_max,
    }
    if "deepseek" in model_id.lower():
        payload["reasoning_effort"] = "none"

    def _pick_key(exclude: set) -> Tuple[str, str]:
        global _JY_RR
        with _JY_LOCK:
            if forced_key_label is not None:
                for lbl, val in pool:
                    if lbl == forced_key_label or lbl.endswith(f":{forced_key_label}"):
                        return lbl, val
                raise ProviderAuthOrBalanceError(f"Forced key {forced_key_label} not found in JIYUAN_2..4.")
            avail = [(lbl, val) for lbl, val in pool if lbl not in _JY_DEAD and lbl not in exclude]
            if not avail:
                avail = [(lbl, val) for lbl, val in pool if lbl not in _JY_DEAD]
            if not avail:
                raise ProviderAuthOrBalanceError("All JIYUAN_2..4 keys failed with 401/402.")
            now_ts = time.time()
            # Choose key whose per-key cooldown is earliest/ready
            best_i = 0
            best_ready = 1e18
            n_av = len(avail)
            for off in range(n_av):
                cand = avail[(_JY_RR + off) % n_av]
                r_at = _JY_LAST_TS.get(cand[0], 0.0) + 2.08
                if r_at <= now_ts:
                    _JY_RR = (_JY_RR + off + 1) % n_av
                    _JY_LAST_TS[cand[0]] = now_ts
                    return cand
                if r_at < best_ready:
                    best_ready = r_at
                    best_i = (_JY_RR + off) % n_av
            chosen = avail[best_i]
            wait_s = max(0.0, best_ready - now_ts)
            _JY_RR = (best_i + 1) % n_av
            _JY_LAST_TS[chosen[0]] = now_ts + wait_s
        if wait_s > 0:
            time.sleep(wait_s)
        return chosen

    attempts = 0
    tried_429: set = set()
    while attempts < 18:
        key_lbl, api_key = _pick_key(tried_429)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        t0 = time.time()
        try:
            resp = requests.post(TOKENRHYTHM_URL, headers=headers, json=payload, timeout=90)
        except requests.RequestException as exc:
            attempts += 1
            if attempts >= 18:
                raise RuntimeError(f"[tokenrhythm] Request failed for {model_id}: {exc}") from exc
            time.sleep(min(25.0, 2.0 * (1.5 ** (attempts - 1))))
            continue
        dt = time.time() - t0
        if resp.status_code in (401, 402):
            if forced_key_label is not None:
                raise ProviderAuthOrBalanceError(f"[tokenrhythm:{key_lbl}] HTTP {resp.status_code}: {resp.text[:220]}")
            with _JY_LOCK:
                _JY_DEAD.add(key_lbl)
                alive = [l for l, _ in pool if l not in _JY_DEAD]
            print(f"[b_suite_common:tokenrhythm] HTTP {resp.status_code} on {key_lbl}; remaining={alive}", flush=True)
            if not alive:
                raise ProviderAuthOrBalanceError(f"[tokenrhythm] All JIYUAN_2..4 keys failed HTTP {resp.status_code}")
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            attempts += 1
            if resp.status_code == 429:
                tried_429.add(key_lbl)
            if attempts >= 18:
                raise RuntimeError(f"[tokenrhythm] HTTP {resp.status_code} ({model_id}): {resp.text[:250]}")
            time.sleep(min(30.0, 2.5 * (1.5 ** min(attempts - 1, 6))))
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"[tokenrhythm] HTTP {resp.status_code} ({model_id}): {resp.text[:250]}")

        data = resp.json()
        choice = data["choices"][0]
        cleaned = strip_thinking(choice["message"].get("content") or "")
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        fr = str(choice.get("finish_reason", "stop"))

        if forced_key_label is None:
            _cache_put(model_id, key, tag, cleaned, fr, pt, ct, dt)
        _log_call({
            "ts": round(time.time(), 3),
            "provider": "tokenrhythm",
            "model": model_id,
            "tag": tag,
            "key_label": key_lbl,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "latency": round(dt, 3),
        })
        if tracker is not None:
            tracker.record(model_id, pt, ct, False, tag=tag)
        return {
            "content": cleaned,
            "finish_reason": fr,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "latency": dt,
            "cached": False,
        }
    raise RuntimeError(f"[tokenrhythm] Exhausted retries for {model_id}.")


def call_b_llm(
    messages: List[Dict[str, str]],
    *,
    model_id: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    tag: str = "b_default",
    seed_idx: int = 0,
    tracker: Optional[ProviderSplitBudgetTracker] = None,
    fallback_json_fn: Optional[Callable[[], str]] = None,
) -> Dict[str, Any]:
    """Unified cached LLM wrapper enforcing JIYUAN_2..4 for TokenRhythm & HTTP 451 fallback."""
    prov = _provider_for(model_id)
    if tracker is not None:
        tracker.check_provider_budget(prov)

    for attempt in range(3):
        try:
            if prov == "tokenrhythm":
                return _call_tokenrhythm_jy24(
                    messages,
                    model_id=model_id,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tag=tag,
                    seed_idx=seed_idx,
                    tracker=tracker,
                )
            # SiliconFlow path: check cache via acl_llm_client and update persistent tracker cleanly
            eff_max = max(int(max_tokens), 1024)
            key = make_cache_key(model_id, messages, temperature, eff_max, tag, seed_idx)
            was_cached = _cache_get(model_id, key) is not None
            res = call_acl_llm(
                messages,
                model_id=model_id,
                temperature=temperature,
                max_tokens=eff_max,
                tag=tag,
                seed_idx=seed_idx,
                tracker=None,
            )
            if tracker is not None:
                tracker.record(model_id, res["prompt_tokens"], res["completion_tokens"], was_cached, tag=tag)
            return res
        except RuntimeError as exc:
            if "451" in str(exc):
                if attempt < 2:
                    time.sleep(1.5)
                    continue
                fb = fallback_json_fn() if fallback_json_fn is not None else "{}"
                if tracker is not None:
                    tracker.record(model_id, 0, 0, True, tag=tag, http_451=True)
                return {
                    "content": fb,
                    "finish_reason": "content_filter_451",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "latency": 0.0,
                    "cached": False,
                }
            raise
    raise RuntimeError(f"Unreachable 451 fallback for {model_id}/{tag}")


def get_domain_spec_for_item(item: Dict[str, Any]) -> Tuple[str, Tuple[str, ...], Any]:
    """Return (rubric, valid_choices, oracle_fn) for any of our 4 domains (Public or Blind)."""
    dom = str(item.get("domain", ""))
    if dom == "ShARCTriage":
        return SHARC_TRIAGE_RUBRIC, ("A", "B", "C"), sharc_followup_oracle
    if dom == "TauBenchRetailTriage":
        return TAUBENCH_TRIAGE_RUBRIC, ("A", "B", "C", "D"), taubench_followup_oracle
    prof = get_item_profile(item)
    return prof["rubric"], tuple(prof["choices"]), prof["oracle_fn"]


def eval_post_ask_for_question(
    item: Dict[str, Any],
    clarify_q: str,
    *,
    model_id: str,
    tracker: Optional[ProviderSplitBudgetTracker],
    tag_prefix: str = "b_post_ask",
    greedy_fallback: str = "A",
) -> Dict[str, Any]:
    """Query the deterministic local requester oracle with `clarify_q` and run 1 cached Stage-2 LLM call."""
    rubric, choices, oracle_fn = get_domain_spec_for_item(item)
    cq = (clarify_q or "").strip() or "Please provide the remaining specific missing details needed to decide."
    dom = str(item.get("domain", ""))

    if dom == "ShARCTriage":
        oracle_reply, oracle_revealed, wb_specs = _build_sharc_wave_b_specs(item, cq)
        post_spec = wb_specs[0]
    elif dom == "TauBenchRetailTriage":
        oracle_reply, oracle_revealed, wb_specs = _build_tau_wave_b_specs(item, cq)
        post_spec = wb_specs[0]
    else:
        oracle_reply, oracle_revealed, wb_specs = build_wave_b_specs(
            item, cq, dry_run=False, include_acl_voi=False
        )
        post_spec = wb_specs[0]

    qhash = hashlib.sha256(f"{item.get('qid','')}|{cq}".encode("utf-8")).hexdigest()[:12]
    tag = f"{tag_prefix}_{dom}_{qhash}"

    def _fb() -> str:
        return json.dumps({"answer": greedy_fallback, "missing_user_info": False, "override_confirmed": False})

    resp = call_b_llm(
        post_spec["messages"],
        model_id=model_id,
        temperature=0.0,
        max_tokens=int(post_spec["max_tokens"]),
        tag=tag,
        seed_idx=0,
        tracker=tracker,
        fallback_json_fn=_fb,
    )
    obj, obj_ok = parse_json_obj_with_status(resp["content"])
    post_ans, fb_ans = extract_answer_with_status(resp["content"], valid_choices=choices)
    if fb_ans and greedy_fallback in choices:
        post_ans = greedy_fallback
    post_missing = bool(obj.get("missing_user_info", False)) if "missing_user_info" in obj else False
    post_ovr_conf = bool(obj.get("override_confirmed", False))
    toks = int(resp["prompt_tokens"]) + int(resp["completion_tokens"])
    return {
        "clarify_q": cq,
        "oracle_reply": oracle_reply,
        "oracle_revealed": bool(oracle_revealed),
        "post_ans": post_ans,
        "post_missing": post_missing,
        "post_ovr_conf": post_ovr_conf,
        "post_tokens": toks,
        "post_parse_ok": bool(obj_ok and (not fb_ans)),
        "http_451": resp.get("finish_reason") == "content_filter_451",
    }


def load_b_suite(suite_name: str) -> Dict[str, Any]:
    """Load unified suite dictionary with strict same-backbone specialist pairings."""
    if suite_name == "Blind_Setup_B":
        model_id = "deepseek-v4.1-flash-1017"
        specs = [
            ("MediQ_Blind", ACL_TRAJ_DIR / "blind_mediq_blind__dsv41flash.json", None, MAN_DIR / "mediq_blind_manifest.json", "Simulated Oracle (p_e=0.90)"),
            ("ContractNLI_Blind", ACL_TRAJ_DIR / "blind_contractnli_blind__dsv41flash.json", None, MAN_DIR / "contractnli_blind_manifest.json", "Simulated Oracle (p_e=0.90)"),
            ("ShARC_Blind", ACL_TRAJ_DIR / "blind_sharc_blind__dsv41flash.json", None, MAN_DIR / "sharc_blind_manifest.json", "Simulated Oracle (p_e=0.90)"),
            ("TauBench_Blind", ACL_TRAJ_DIR / "blind_taubench_blind__dsv41flash.json", None, MAN_DIR / "taubench_blind_manifest.json", "Simulated Oracle (p_e=0.90)"),
        ]
    elif suite_name == "Blind_Setup_A":
        model_id = "Qwen/Qwen3-8B"
        specs = [
            ("MediQ_Blind", ACL_TRAJ_DIR / "blind_mediq_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_mediq_blind__dsv41flash.json", MAN_DIR / "mediq_blind_manifest.json", "DS-v4.1-Flash LLM Proxy"),
            ("ContractNLI_Blind", ACL_TRAJ_DIR / "blind_contractnli_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_contractnli_blind__dsv41flash.json", MAN_DIR / "contractnli_blind_manifest.json", "DS-v4.1-Flash LLM Proxy"),
            ("ShARC_Blind", ACL_TRAJ_DIR / "blind_sharc_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_sharc_blind__dsv41flash.json", MAN_DIR / "sharc_blind_manifest.json", "DS-v4.1-Flash LLM Proxy"),
            ("TauBench_Blind", ACL_TRAJ_DIR / "blind_taubench_blind__qwen8b.json", ACL_TRAJ_DIR / "blind_taubench_blind__dsv41flash.json", MAN_DIR / "taubench_blind_manifest.json", "DS-v4.1-Flash LLM Proxy"),
        ]
    elif suite_name == "Public_4_Qwen8B":
        model_id = "Qwen/Qwen3-8B"
        specs = [
            ("MediQ", ACL_TRAJ_DIR / "mediq_test_disjoint__qwen8b.json", REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json", DATA_DIR / "mediq_test_disjoint_manifest.json", "DS-V3.2 LLM Proxy"),
            ("ContractNLI", ACL_TRAJ_DIR / "contractnli_triage__qwen8b.json", REL_TRAJ_DIR / "contractnli_triage__deepseek.json", DATA_DIR / "contractnli_triage_manifest.json", "DS-V3.2 LLM Proxy"),
            ("ShARC", ACL_TRAJ_DIR / "sharc__qwen8b.json", ACL_TRAJ_DIR / "sharc__dsv41flash.json", ACL_DATA_DIR / "sharc_triage_manifest.json", "DS-v4.1-Flash LLM Proxy"),
            ("TauBench", ACL_TRAJ_DIR / "taubench__qwen8b.json", ACL_TRAJ_DIR / "taubench__dsv41flash.json", ACL_DATA_DIR / "taubench_triage_manifest.json", "DS-v4.1-Flash LLM Proxy"),
        ]
    elif suite_name == "Public_4_Frozen":
        pubs = [d for d in get_primary_public_domains() if d["is_primary4"]]
        emap = build_entity_map_from_manifests([
            DATA_DIR / "mediq_test_disjoint_manifest.json",
            DATA_DIR / "contractnli_triage_manifest.json",
            ACL_DATA_DIR / "sharc_triage_manifest.json",
            ACL_DATA_DIR / "taubench_triage_manifest.json",
        ])
        spec_map = {
            "MediQ": REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json",
            "ContractNLI": REL_TRAJ_DIR / "contractnli_triage__deepseek.json",
        }
        domains = []
        for d in pubs:
            cal_rok = None
            sp_p = spec_map.get(d["name"])
            if sp_p is not None and sp_p.exists():
                sp_c, _ = load_traj_split(sp_p)
                cal_rok, _ = _real_spec_maps(sp_c)
            domains.append({
                "name": d["name"],
                "setup_label": d["setup_label"],
                "model_id": None,
                "cp": d["cp"],
                "tp": d["tp"],
                "rok": d["rok"],
                "cal_rok": cal_rok,
                "rgr": d["rgr"],
                "rtok": d["rtok"],
                "rtok_u": d["rtok_u"],
                "cb_std": d["cb_std"],
                "cb_heb": d["cb_heb"],
            })
        return {"suite_name": suite_name, "model_id": None, "entity_map": emap, "domains": domains}
    else:
        raise ValueError(f"Unknown suite_name: {suite_name}")

    emap = build_entity_map_from_manifests([sp[3] for sp in specs])
    domains: List[Dict[str, Any]] = []
    for dname, traj_p, spec_p, _, spec_lbl in specs:
        cp, tp = load_traj_split(traj_p)
        rok = rgr = rtok = rtok_u = cal_rok = None
        if spec_p is not None:
            sp_c, sp_t = load_traj_split(spec_p)
            rok, rgr = _real_spec_maps(sp_t)
            cal_rok, _ = _real_spec_maps(sp_c)
            rtok, rtok_u = build_real_specialist_token_maps(sp_t)
        domains.append({
            "name": dname,
            "setup_label": f"{model_id} -> {spec_lbl}",
            "model_id": model_id,
            "cp": cp,
            "tp": tp,
            "rok": rok,
            "cal_rok": cal_rok,
            "rgr": rgr,
            "rtok": rtok,
            "rtok_u": rtok_u,
            "cb_std": HeldOutCalibrator(cp, stratify_post_clear=False),
            "cb_heb": make_heb_calibrator(cp, kappa=8.0),
        })
    return {"suite_name": suite_name, "model_id": model_id, "entity_map": emap, "domains": domains}


def run_key_health_smoke() -> Dict[str, Any]:
    """Verify JIYUAN_2, JIYUAN_3, JIYUAN_4 individually + SiliconFlow Qwen3-8B with minimal calls."""
    labels = configure_jiyuan_2_4_pool()
    sf_labels = [lbl for lbl, _ in _load_provider_pool("siliconflow")]
    print(f"[Key Health Smoke] JIYUAN_2..4 loaded labels: {labels}")
    print(f"[Key Health Smoke] SiliconFlow pool labels: {sf_labels}")

    tracker = ProviderSplitBudgetTracker(max_tokenrhythm_rmb=30.0, max_siliconflow_rmb=8.0)
    results: Dict[str, Any] = {"tokenrhythm": {}, "siliconflow": {}}
    msg = [{"role": "user", "content": 'Respond in JSON ONLY: {"ok": true, "answer": "A"}'}]

    for lbl in labels:
        try:
            r = _call_tokenrhythm_jy24(
                msg,
                model_id="deepseek-v4.1-flash-1017",
                temperature=0.0,
                max_tokens=32,
                tag="b_key_health_probe",
                seed_idx=0,
                tracker=tracker,
                forced_key_label=lbl,
            )
            results["tokenrhythm"][lbl] = {"ok": True, "pt": r["prompt_tokens"], "ct": r["completion_tokens"]}
            print(f"  [PASS] TokenRhythm {lbl}: pt={r['prompt_tokens']} ct={r['completion_tokens']} content={r['content'][:60]!r}")
        except Exception as exc:
            results["tokenrhythm"][lbl] = {"ok": False, "error": str(exc)[:180]}
            print(f"  [FAIL] TokenRhythm {lbl}: {str(exc)[:180]}")

    try:
        r_sf = call_b_llm(
            msg,
            model_id="Qwen/Qwen3-8B",
            temperature=0.0,
            max_tokens=32,
            tag="b_key_health_probe_sf",
            seed_idx=0,
            tracker=tracker,
        )
        results["siliconflow"]["Qwen/Qwen3-8B"] = {
            "ok": True,
            "cached": r_sf["cached"],
            "pt": r_sf["prompt_tokens"],
            "ct": r_sf["completion_tokens"],
        }
        print(f"  [PASS] SiliconFlow Qwen/Qwen3-8B: cached={r_sf['cached']} content={r_sf['content'][:60]!r}")
    except Exception as exc:
        results["siliconflow"]["Qwen/Qwen3-8B"] = {"ok": False, "error": str(exc)[:180]}
        print(f"  [FAIL] SiliconFlow Qwen/Qwen3-8B: {str(exc)[:180]}")

    tracker.save()
    snap = tracker.snapshot()
    print("[Key Health Budget Snapshot]", json.dumps(snap["by_provider"], indent=2))
    ok_tr = sum(1 for v in results["tokenrhythm"].values() if v.get("ok"))
    ok_sf = bool(results["siliconflow"]["Qwen/Qwen3-8B"].get("ok"))
    if ok_tr == 0 or not ok_sf:
        raise RuntimeError(f"Key health smoke check failed: TR ok={ok_tr}/{len(labels)}, SF ok={ok_sf}")
    return results


if __name__ == "__main__":
    if "--key-smoke" in sys.argv:
        run_key_health_smoke()
