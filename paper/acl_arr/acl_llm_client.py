# -*- coding: utf-8 -*-
"""Dual-provider LLM client & budget tracker for ACL ARR experiments (Issue #35).

Routing rule (strictly obeying user approval):
  - Small open-weight models containing `/` (e.g. `Qwen/Qwen3-8B`)
      -> SiliconFlow (`https://api.siliconflow.cn/v1/chat/completions`), `API_KEY*` pool
  - Large / cross-family models without `/` (e.g. `deepseek-v4.1-flash-1017`, `glm-5.3-flash`)
      -> TokenRhythm (`https://tokenrhythm.studio/v1/chat/completions`), `JIYUAN_1..9` pool

Strictly FORBIDDEN models (excluded per user instruction):
  - `Qwen/Qwen3.5-35B-A3B`
  - `deepseek-v4-pro-0813`

Zero writes to frozen root `results/`, `anonymized_release/`, or `controller.py`.
All caches, call logs, and budget trackers live strictly under `paper/acl_arr/results/`.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

ACL_DIR = Path(__file__).resolve().parent
BASE_DIR = ACL_DIR.parents[1]
ROOT_RESULTS_DIR = BASE_DIR / "results"
ACL_RESULTS_DIR = ACL_DIR / "results"
ACL_CACHE_DIR = ACL_RESULTS_DIR / "caches"
ACL_CALLS_LOG = ACL_RESULTS_DIR / "acl_calls.jsonl"

ACL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ACL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

SILICON_URL = "https://api.siliconflow.cn/v1/chat/completions"
TOKENRHYTHM_URL = "https://tokenrhythm.studio/v1/chat/completions"

FORBIDDEN_MODELS = {
    "qwen/qwen3.5-35b-a3b",
    "deepseek-v4-pro-0813",
}

# Conservative upper-bound pricing (RMB per 1M prompt / completion tokens)
MODEL_PRICING_RMB: Dict[str, Tuple[float, float]] = {
    "Qwen/Qwen3-8B": (0.20, 0.60),
    "deepseek-v4.1-flash-1017": (2.00, 8.00),
    "glm-5.3-flash": (0.80, 2.80),
}
DEFAULT_PRICING_RMB = (2.00, 8.00)

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_LOCK = threading.Lock()
_CONNS: Dict[str, sqlite3.Connection] = {}
_RO_CONNS: Dict[str, sqlite3.Connection] = {}
_POOL_LOCK = threading.Lock()
_POOLS: Dict[str, List[Tuple[str, str]]] = {}
_POOL_IDX: Dict[str, int] = {"siliconflow": 0, "tokenrhythm": 0}
_RATE_LOCK = threading.Lock()
_LAST_LIVE_TS: Dict[str, float] = {}


class ProviderAuthOrBalanceError(RuntimeError):
    """Raised when all API keys for a provider fail with HTTP 401/402."""


class ACLBudgetLimitReached(RuntimeError):
    """Raised when non-cached live spend reaches --max-budget-rmb."""


def _provider_for(model_id: str) -> str:
    if model_id.strip().lower() in FORBIDDEN_MODELS:
        raise ValueError(f"Model '{model_id}' is explicitly excluded by user configuration.")
    return "siliconflow" if "/" in model_id else "tokenrhythm"


def _read_hkcu_env() -> Dict[str, str]:
    out: Dict[str, str] = {}
    if sys.platform != "win32":
        return out
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as rk:
            idx = 0
            while True:
                try:
                    name, val, _ = winreg.EnumValue(rk, idx)
                    idx += 1
                    if isinstance(val, str) and val.strip():
                        out[name] = val.strip()
                except OSError:
                    break
    except (ImportError, OSError):
        pass
    return out


def _load_provider_pool(provider: str) -> List[Tuple[str, str]]:
    hkcu = _read_hkcu_env()
    pool: List[Tuple[str, str]] = []
    seen: set = set()

    def _add(lbl: str, val: str) -> None:
        v = val.strip() if isinstance(val, str) else ""
        if v and v not in seen:
            seen.add(v)
            pool.append((lbl, v))

    if provider == "siliconflow":
        if "API_KEY" in os.environ:
            _add("ENV:API_KEY", os.environ["API_KEY"])
        for k in sorted(k for k in os.environ if k.startswith("API_KEY_") and len(k) > len("API_KEY_")):
            _add(f"ENV:{k}", os.environ[k])
        if "API_KEY" in hkcu:
            _add("HKCU:API_KEY", hkcu["API_KEY"])
        for k in sorted(k for k in hkcu if k.startswith("API_KEY_") and len(k) > len("API_KEY_")):
            _add(f"HKCU:{k}", hkcu[k])
    elif provider == "tokenrhythm":
        def _jy_sort(name: str) -> Tuple[int, str]:
            m = re.match(r"^JIYUAN_(\d+)$", name)
            return (int(m.group(1)), name) if m else (9999, name)

        for k in sorted((k for k in os.environ if k.startswith("JIYUAN_")), key=_jy_sort):
            _add(f"ENV:{k}", os.environ[k])
        for k in sorted((k for k in hkcu if k.startswith("JIYUAN_")), key=_jy_sort):
            _add(f"HKCU:{k}", hkcu[k])
    else:
        raise ValueError(f"Unknown provider: {provider}")
    return pool


def _get_key(provider: str) -> Tuple[str, str]:
    with _POOL_LOCK:
        if provider not in _POOLS:
            _POOLS[provider] = _load_provider_pool(provider)
            _POOL_IDX[provider] = 0
        idx = _POOL_IDX[provider]
        if idx < len(_POOLS[provider]):
            return _POOLS[provider][idx]
    raise ProviderAuthOrBalanceError(f"All keys exhausted/invalid for provider={provider}.")


def _rotate_key(provider: str, failed_label: str, status_code: int) -> Optional[Tuple[str, str]]:
    with _POOL_LOCK:
        pool = _POOLS.setdefault(provider, _load_provider_pool(provider))
        idx = _POOL_IDX.get(provider, 0)
        if idx >= len(pool):
            return None
        cur_lbl, _ = pool[idx]
        if cur_lbl == failed_label:
            idx += 1
            if idx >= len(pool):
                # Allow wrap-around once only if rate-limited (429), not on auth failure
                if status_code == 429 and len(pool) > 1:
                    _POOL_IDX[provider] = 0
                    return pool[0]
                _POOL_IDX[provider] = len(pool)
                return None
            _POOL_IDX[provider] = idx
            nxt_lbl, nxt_val = pool[idx]
            print(f"[acl_llm_client:{provider}] HTTP {status_code} on {failed_label}; rotating to {nxt_lbl}", flush=True)
            return (nxt_lbl, nxt_val)
        return pool[idx]


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip() if text else ""


def make_cache_key(
    model_id: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    tag: str,
    seed_idx: int,
) -> str:
    payload = json.dumps(
        {
            "model": model_id,
            "messages": messages,
            "temperature": round(temperature, 4),
            "max_tokens": max_tokens,
            "tag": tag,
            "seed_idx": seed_idx,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _acl_db_path(model_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)
    return ACL_CACHE_DIR / f"cache_{safe}.sqlite"


def _root_ro_db_path(model_id: str) -> Optional[Path]:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)
    p = ROOT_RESULTS_DIR / f"cache_{safe}.sqlite"
    return p if p.exists() else None


def _get_rw_conn(db_path: Path) -> sqlite3.Connection:
    kp = str(db_path.resolve())
    conn = _CONNS.get(kp)
    if conn is not None:
        return conn
    conn = sqlite3.connect(kp, timeout=60.0, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_v1 (
            key TEXT PRIMARY KEY,
            model TEXT,
            tag TEXT,
            content TEXT,
            finish_reason TEXT,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            latency REAL,
            created_at REAL
        )
        """
    )
    conn.commit()
    _CONNS[kp] = conn
    return conn


def _get_ro_conn(db_path: Path) -> sqlite3.Connection:
    kp = str(db_path.resolve())
    conn = _RO_CONNS.get(kp)
    if conn is not None:
        return conn
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=30.0, check_same_thread=False)
    _RO_CONNS[kp] = conn
    return conn


def close_connections() -> None:
    with _LOCK:
        for c in list(_CONNS.values()) + list(_RO_CONNS.values()):
            try:
                c.close()
            except sqlite3.Error:
                pass
        _CONNS.clear()
        _RO_CONNS.clear()


atexit.register(close_connections)


def _cache_get(model_id: str, key: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        conn = _get_rw_conn(_acl_db_path(model_id))
        row = conn.execute(
            "SELECT content, finish_reason, prompt_tokens, completion_tokens, latency FROM cache_v1 WHERE key=?",
            (key,),
        ).fetchone()
        if row is None:
            ro_p = _root_ro_db_path(model_id)
            if ro_p is not None:
                ro_conn = _get_ro_conn(ro_p)
                row = ro_conn.execute(
                    "SELECT content, finish_reason, prompt_tokens, completion_tokens, latency FROM cache_v1 WHERE key=?",
                    (key,),
                ).fetchone()
    if row is None:
        return None
    return {
        "content": row[0],
        "finish_reason": row[1],
        "prompt_tokens": int(row[2] or 0),
        "completion_tokens": int(row[3] or 0),
        "latency": float(row[4] or 0.0),
        "cached": True,
    }


def _cache_put(
    model_id: str,
    key: str,
    tag: str,
    content: str,
    finish_reason: str,
    pt: int,
    ct: int,
    dt: float,
) -> None:
    with _LOCK:
        conn = _get_rw_conn(_acl_db_path(model_id))
        conn.execute(
            """
            INSERT OR REPLACE INTO cache_v1
            (key, model, tag, content, finish_reason, prompt_tokens, completion_tokens, latency, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (key, model_id, tag, content, finish_reason, pt, ct, dt, time.time()),
        )
        conn.commit()


def _log_call(rec: Dict[str, Any]) -> None:
    with _LOCK:
        with open(ACL_CALLS_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


class ACLBudgetTracker:
    """Thread-safe budget & token ledger separated by provider and model."""

    def __init__(self, max_budget_rmb: float = 15.0, state_path: Optional[Path] = None):
        self.max_budget_rmb = float(max_budget_rmb)
        self.state_path = state_path or (ACL_RESULTS_DIR / "acl_budget_state.json")
        self._lock = threading.Lock()
        self.live_calls = 0
        self.cached_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.estimated_rmb = 0.0
        self.by_model: Dict[str, Dict[str, Any]] = {}
        self.by_provider: Dict[str, Dict[str, Any]] = {}
        self.started_at = time.time()

    def check_budget(self) -> None:
        with self._lock:
            if self.estimated_rmb >= self.max_budget_rmb:
                raise ACLBudgetLimitReached(
                    f"Budget ceiling reached: estimated_rmb={self.estimated_rmb:.3f} >= max={self.max_budget_rmb:.3f}"
                )

    def record(self, model_id: str, pt: int, ct: int, cached: bool) -> None:
        prov = _provider_for(model_id)
        with self._lock:
            if cached:
                self.cached_hits += 1
                return
            pin, pout = MODEL_PRICING_RMB.get(model_id, DEFAULT_PRICING_RMB)
            cost = (pt / 1e6) * pin + (ct / 1e6) * pout
            self.live_calls += 1
            self.prompt_tokens += int(pt)
            self.completion_tokens += int(ct)
            self.estimated_rmb += cost

            for bucket_map, bkey in ((self.by_model, model_id), (self.by_provider, prov)):
                b = bucket_map.setdefault(
                    bkey, {"live_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "estimated_rmb": 0.0}
                )
                b["live_calls"] += 1
                b["prompt_tokens"] += int(pt)
                b["completion_tokens"] += int(ct)
                b["estimated_rmb"] += cost
            if self.live_calls % 25 == 0:
                self._save_unlocked()

    def _snapshot_unlocked(self) -> Dict[str, Any]:
        return {
            "max_budget_rmb": round(self.max_budget_rmb, 3),
            "estimated_rmb": round(self.estimated_rmb, 4),
            "live_calls": self.live_calls,
            "cached_hits": self.cached_hits,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_min": round((time.time() - self.started_at) / 60.0, 2),
            "by_provider": {
                k: {**v, "estimated_rmb": round(v["estimated_rmb"], 4)}
                for k, v in sorted(self.by_provider.items())
            },
            "by_model": {
                k: {**v, "estimated_rmb": round(v["estimated_rmb"], 4)}
                for k, v in sorted(self.by_model.items())
            },
        }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def _save_unlocked(self) -> None:
        self.state_path.write_text(json.dumps(self._snapshot_unlocked(), indent=2), encoding="utf-8")

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()


def call_acl_llm(
    messages: List[Dict[str, str]],
    *,
    model_id: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    tag: str = "default",
    seed_idx: int = 0,
    tracker: Optional[ACLBudgetTracker] = None,
) -> Dict[str, Any]:
    """Cached dual-provider chat completion call with key rotation & budget enforcement."""
    provider = _provider_for(model_id)
    eff_max = max(int(max_tokens), 2048 if (provider == "tokenrhythm" and "glm-5" in model_id.lower()) else 1024)
    key = make_cache_key(model_id, messages, temperature, eff_max, tag, seed_idx)
    cached = _cache_get(model_id, key)
    if cached is not None:
        if tracker is not None:
            tracker.record(model_id, cached["prompt_tokens"], cached["completion_tokens"], True)
        return cached

    if tracker is not None:
        tracker.check_budget()

    url = SILICON_URL if provider == "siliconflow" else TOKENRHYTHM_URL
    key_lbl, api_key = _get_key(provider)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": eff_max,
    }
    if provider == "siliconflow" and "qwen3" in model_id.lower():
        payload["enable_thinking"] = False
    elif provider == "tokenrhythm" and "deepseek" in model_id.lower():
        payload["reasoning_effort"] = "none"

    attempts = 0
    while attempts < 18:
        if provider == "tokenrhythm":
            with _RATE_LOCK:
                now_ts = time.time()
                prev_ts = _LAST_LIVE_TS.get(provider, 0.0)
                gap = 2.05 - (now_ts - prev_ts)
                if gap > 0:
                    time.sleep(gap)
                _LAST_LIVE_TS[provider] = time.time()
        t0 = time.time()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
        except requests.RequestException as exc:
            attempts += 1
            if attempts >= 18:
                raise RuntimeError(f"[{provider}] Request failed for {model_id}: {exc}") from exc
            time.sleep(min(25.0, 2.0 * (1.5 ** (attempts - 1))))
            continue

        dt = time.time() - t0
        if resp.status_code in (401, 402):
            rot = _rotate_key(provider, key_lbl, resp.status_code)
            if rot is not None:
                key_lbl, api_key = rot
                headers["Authorization"] = f"Bearer {api_key}"
                continue
            raise ProviderAuthOrBalanceError(f"[{provider}] HTTP {resp.status_code} ({key_lbl}): {resp.text[:250]}")

        if resp.status_code == 400 and "enable_thinking" in resp.text.lower() and "enable_thinking" in payload:
            payload.pop("enable_thinking", None)
            continue

        if resp.status_code in (429, 500, 502, 503, 504):
            attempts += 1
            if attempts >= 18:
                raise RuntimeError(f"[{provider}] HTTP {resp.status_code} ({model_id}): {resp.text[:250]}")
            if resp.status_code == 429:
                retry_s = None
                try:
                    retry_s = float((resp.json().get("data") or {}).get("retryAfterSeconds"))
                except Exception:
                    retry_s = None
                rot = _rotate_key(provider, key_lbl, 429)
                if rot is not None and rot[0] != key_lbl:
                    key_lbl, api_key = rot
                    headers["Authorization"] = f"Bearer {api_key}"
                    time.sleep(2.0)
                else:
                    wait_s = min(45.0, (retry_s + 2.0) if retry_s is not None else min(35.0, 3.0 * (1.5 ** (attempts - 1))))
                    time.sleep(wait_s)
            else:
                wait_s = min(30.0, 2.0 * (1.5 ** (attempts - 1)))
                time.sleep(wait_s)
            continue

        if resp.status_code != 200:
            raise RuntimeError(f"[{provider}] HTTP {resp.status_code} ({model_id}): {resp.text[:250]}")

        data = resp.json()
        choice = data["choices"][0]
        raw_content = choice["message"].get("content") or ""
        cleaned = strip_thinking(raw_content)
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        fr = str(choice.get("finish_reason", "stop"))

        _cache_put(model_id, key, tag, cleaned, fr, pt, ct, dt)
        _log_call({
            "ts": round(time.time(), 3),
            "provider": provider,
            "model": model_id,
            "tag": tag,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "latency": round(dt, 3),
        })
        if tracker is not None:
            tracker.record(model_id, pt, ct, False)
        return {
            "content": cleaned,
            "finish_reason": fr,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "latency": dt,
            "cached": False,
        }

    raise RuntimeError(f"[{provider}] Exhausted retries calling {model_id}.")


def run_smoke_test() -> None:
    print("[Smoke Test] Verifying key pools and single JSON round-trip per selected model (keys NEVER printed)...")
    for prov in ("siliconflow", "tokenrhythm"):
        pool = _load_provider_pool(prov)
        print(f"  Provider={prov}: {len(pool)} distinct key(s) loaded ({[lbl for lbl, _ in pool]})")

    tracker = ACLBudgetTracker(max_budget_rmb=0.50, state_path=ACL_RESULTS_DIR / "smoke_budget.json")
    for m in ("Qwen/Qwen3-8B", "deepseek-v4.1-flash-1017", "glm-5.3-flash"):
        res = call_acl_llm(
            [{"role": "user", "content": 'Respond in JSON ONLY: {"ok": true, "answer": "A"}'}],
            model_id=m,
            temperature=0.0,
            max_tokens=64,
            tag="acl_smoke_v1",
            seed_idx=0,
            tracker=tracker,
        )
        print(
            f"  [PASS] {m:26s} | cached={res['cached']} | pt={res['prompt_tokens']} ct={res['completion_tokens']} "
            f"| content={res['content'][:90]!r}"
        )
    print("[Smoke Summary]", json.dumps(tracker.snapshot(), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
