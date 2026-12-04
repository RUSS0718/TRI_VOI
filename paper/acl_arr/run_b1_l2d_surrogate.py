# -*- coding: utf-8 -*-
"""B1: Cost-Sensitive L2D-Surrogate Baseline (Mozannar & Sontag, ICML 2020, PMLR 119).

Replaces the 3-line `Consensus-DEFER (Proxy)` heuristic with a genuine, leak-free
Bayes-consistent cross-entropy surrogate rejector L_CE^alpha fitted strictly on
`cal_probed` legal Turn-1 features and evaluated across all suites (0-API).
Also logs a diagnostic queue-aware variant (`L2D-Surrogate+Naor`) pairing
calibrated P(self_act_correct | x) with live Naor queue pricing.

Outputs:
  - paper/acl_arr/all_experiments/09_top_venue_1to1_baselines/b1_l2d_surrogate.{json,md}
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_reinforce_common import make_paired_streams, run_paired_seeds  # noqa: E402
from b_sim_eval import B_EXACT_SIM  # noqa: E402
from b_suite_common import OUT_B_DIR, load_b_suite  # noqa: E402
from controller import _is_self_act_correct  # noqa: E402
from t2_self_consistent_off import make_fast_exact_sim  # noqa: E402

OUT_JSON = OUT_B_DIR / "b1_l2d_surrogate.json"
OUT_MD = OUT_B_DIR / "b1_l2d_surrogate.md"

FAST_COVOI_SIM = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, record_trace=True)

FEATURE_NAMES = [
    "obs_missing",
    "obs_pot_ovr",
    "obs_conf_ovr",
    "entropy",
    "maj_frac",
    "obs_m_x_p",
    "prose_kchars",
    "n_choices_norm",
]


def extract_turn1_features(rec: Dict[str, Any]) -> np.ndarray:
    """Strictly legal Turn-1 features observable BEFORE Ask/Defer."""
    obs_m = 1.0 if bool(rec["obs_missing"]) else 0.0
    obs_p = 1.0 if bool(rec["obs_pot_ovr"]) else 0.0
    obs_c = 1.0 if bool(rec.get("obs_conf_ovr", False)) else 0.0
    ent = float(rec.get("entropy", 0.0))
    maj = float(rec.get("maj_count", 3)) / 3.0
    prose_len = len(str(rec.get("item", {}).get("prose", ""))) / 1000.0
    n_ch = len(rec.get("valid_choices", ("A", "B", "C", "D"))) / 4.0
    return np.array([obs_m, obs_p, obs_c, ent, maj, obs_m * obs_p, prose_len, n_ch], dtype=np.float64)


class L2DSurrogateRejector:
    """Bayes-consistent cost-sensitive L_CE^alpha linear rejector + calibrated p_act model."""

    def __init__(
        self,
        weights: np.ndarray,
        bias: float,
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        reg_lambda: float,
        act_weights: Optional[np.ndarray] = None,
        act_bias: float = 0.0,
    ):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.feat_mean = np.asarray(feat_mean, dtype=np.float64)
        self.feat_std = np.asarray(feat_std, dtype=np.float64)
        self.reg_lambda = float(reg_lambda)
        self.act_weights = np.zeros_like(self.weights) if act_weights is None else np.asarray(act_weights, dtype=np.float64)
        self.act_bias = float(act_bias)

    def _std_x(self, rec: Dict[str, Any]) -> np.ndarray:
        return (extract_turn1_features(rec) - self.feat_mean) / self.feat_std

    def defer_prob(self, rec: Dict[str, Any]) -> float:
        x = self._std_x(rec)
        z = float(np.clip(np.dot(self.weights, x) + self.bias, -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    def should_defer(self, rec: Dict[str, Any]) -> bool:
        return self.defer_prob(rec) > 0.5

    def predict_p_act(self, rec: Dict[str, Any]) -> float:
        x = self._std_x(rec)
        z = float(np.clip(np.dot(self.act_weights, x) + self.act_bias, -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-z)))


def _fit_surrogate_raw(
    X_std: np.ndarray,
    w_act: np.ndarray,
    w_def: np.ndarray,
    reg_lambda: float,
) -> Tuple[np.ndarray, float]:
    n, d = X_std.shape

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(X_std @ w + b, -30.0, 30.0)
        log_p_def = -np.logaddexp(0.0, -z)
        log_p_act = -np.logaddexp(0.0, z)
        p_def = 1.0 / (1.0 + np.exp(-z))
        loss = float(np.mean(-(w_act * log_p_act + w_def * log_p_def))) + 0.5 * reg_lambda * float(np.sum(w * w))
        dz = ((w_act + w_def) * p_def - w_def) / float(n)
        gw = X_std.T @ dz + reg_lambda * w
        gb = float(np.sum(dz))
        return loss, np.concatenate([gw, [gb]])

    x0 = np.zeros(d + 1, dtype=np.float64)
    res = minimize(_loss_and_grad, x0, jac=True, method="L-BFGS-B")
    return res.x[:d].copy(), float(res.x[d])


def fit_l2d_surrogate_on_cal(
    cp: List[Dict[str, Any]],
    *,
    cal_rok: Optional[Dict[str, bool]] = None,
    p_e_fallback: float = 0.90,
    r_ok: float = 10.0,
    r_err: float = -10.0,
    c_defer_base: float = 2.0,
) -> L2DSurrogateRejector:
    """Fit Mozannar & Sontag (ICML 2020) L_CE^alpha on `cp` via 5-fold cal CV over reg_lambda."""
    X = np.stack([extract_turn1_features(r) for r in cp], axis=0)
    u_act = np.empty(len(cp), dtype=np.float64)
    u_def = np.empty(len(cp), dtype=np.float64)
    y_act = np.empty(len(cp), dtype=np.float64)
    for i, rec in enumerate(cp):
        it = rec["item"]
        qid = str(it["qid"])
        ok_act = _is_self_act_correct(it, rec["greedy_ans"])
        y_act[i] = 1.0 if ok_act else 0.0
        u_act[i] = r_ok if ok_act else r_err
        p_e_i = (1.0 if cal_rok[qid] else 0.0) if (cal_rok is not None and qid in cal_rok) else float(p_e_fallback)
        u_def[i] = p_e_i * r_ok + (1.0 - p_e_i) * r_err - c_defer_base

    shift = min(float(np.min(u_act)), float(np.min(u_def))) - 1.0
    w_act = u_act - shift
    w_def = u_def - shift

    rng = np.random.default_rng(2020)
    idx_all = np.arange(len(cp))
    rng.shuffle(idx_all)
    folds = np.array_split(idx_all, min(5, len(cp)))

    best_lam = 0.1
    best_cv_u = -1e18
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        cv_utils: List[float] = []
        for f_i in range(len(folds)):
            val_idx = folds[f_i]
            tr_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != f_i])
            mu = X[tr_idx].mean(axis=0)
            sd = np.where(X[tr_idx].std(axis=0) > 1e-6, X[tr_idx].std(axis=0), 1.0)
            w, b = _fit_surrogate_raw((X[tr_idx] - mu) / sd, w_act[tr_idx], w_def[tr_idx], lam)
            z_val = ((X[val_idx] - mu) / sd) @ w + b
            defer_val = z_val > 0.0
            u_fold = np.where(defer_val, u_def[val_idx], u_act[val_idx])
            cv_utils.extend(u_fold.tolist())
        mean_cv = float(np.mean(cv_utils))
        if mean_cv > best_cv_u + 1e-9:
            best_cv_u = mean_cv
            best_lam = lam

    mu_full = X.mean(axis=0)
    sd_full = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
    X_full_std = (X - mu_full) / sd_full
    w_full, b_full = _fit_surrogate_raw(X_full_std, w_act, w_def, best_lam)
    # Also fit calibrated binary logistic P(self_act_correct | x) for L2D+Naor diagnostic
    w_pa, b_pa = _fit_surrogate_raw(X_full_std, 1.0 - y_act, y_act, best_lam)
    return L2DSurrogateRejector(w_full, b_full, mu_full, sd_full, best_lam, w_pa, b_pa)


def attach_l2d_to_calibrator(cb: Any, rejector: L2DSurrogateRejector) -> Any:
    cb_c = copy.deepcopy(cb)
    cb_c._l2d_rejector = rejector
    cb_c.l2d_should_defer = rejector.should_defer
    return cb_c


def run_b1(n_seeds: int = 20) -> Dict[str, Any]:
    t0 = time.time()
    print("=" * 92)
    print("  B1: Cost-Sensitive L2D-Surrogate (Mozannar & Sontag, ICML 2020 PMLR 119) [0-API]")
    print("=" * 92)

    caps = [("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5)]
    out: Dict[str, Any] = {
        "meta": {"method": "L2D-Surrogate (ICML 2020)", "n_seeds": n_seeds, "api_spend_rmb": 0.0},
        "suites": {},
    }

    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B", "Public_4_Frozen"):
        suite = load_b_suite(sname)
        suite_res: Dict[str, Any] = {"model_id": suite["model_id"], "cells": {}, "cal_fits": {}}
        for d in suite["domains"]:
            dname = d["name"]
            cp, tp = d["cp"], d["tp"]
            rej = fit_l2d_surrogate_on_cal(cp, cal_rok=d.get("cal_rok"))
            cb_l2d = attach_l2d_to_calibrator(d["cb_std"], rej)
            cal_def_rate = float(np.mean([rej.should_defer(r) for r in cp]))
            test_def_rate = float(np.mean([rej.should_defer(r) for r in tp]))
            suite_res["cal_fits"][dname] = {
                "reg_lambda": rej.reg_lambda,
                "bias": round(rej.bias, 4),
                "weights": {fn: round(float(wv), 4) for fn, wv in zip(FEATURE_NAMES, rej.weights)},
                "cal_defer_rate_pct": round(100.0 * cal_def_rate, 2),
                "test_defer_rate_pct": round(100.0 * test_def_rate, 2),
            }
            streams = make_paired_streams(tp, n_seeds)
            for clbl, cap, di in caps:
                ck = f"{dname}__{clbl}"
                m_l2d, _ = run_paired_seeds(
                    "L2D-Surrogate (ICML 2020)",
                    streams,
                    cb_l2d,
                    cp,
                    cap=cap,
                    di=di,
                    real_ok=d["rok"],
                    real_ok_uncl=d["rgr"],
                    real_tok=d["rtok"],
                    real_tok_uncl=d["rtok_u"],
                    sim_fn=B_EXACT_SIM,
                )
                m_l2d_naor, _ = run_paired_seeds(
                    "L2D-Surrogate+Naor",
                    streams,
                    cb_l2d,
                    cp,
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
                    streams,
                    d["cb_heb"],
                    cp,
                    cap=cap,
                    di=di,
                    real_ok=d["rok"],
                    real_ok_uncl=d["rgr"],
                    real_tok=d["rtok"],
                    real_tok_uncl=d["rtok_u"],
                    sim_fn=FAST_COVOI_SIM,
                )
                suite_res["cells"][ck] = {
                    "domain": dname,
                    "cap": clbl,
                    "L2D-Surrogate (ICML 2020)": m_l2d,
                    "L2D-Surrogate+Naor": m_l2d_naor,
                    "CoVoI": m_cov,
                    "covoi_minus_l2d": round(float(m_cov["mean_utility"]) - float(m_l2d["mean_utility"]), 3),
                    "covoi_minus_l2d_naor": round(float(m_cov["mean_utility"]) - float(m_l2d_naor["mean_utility"]), 3),
                }

        for slice_lbl, slice_caps in (("Main_22_13", ("2/2", "1/3")), ("All_3_Caps", ("2/2", "1/3", "1/5"))):
            sub = [v for v in suite_res["cells"].values() if v["cap"] in slice_caps]
            l2d_u = round(float(np.mean([r["L2D-Surrogate (ICML 2020)"]["mean_utility"] for r in sub])), 3)
            l2dn_u = round(float(np.mean([r["L2D-Surrogate+Naor"]["mean_utility"] for r in sub])), 3)
            cov_u = round(float(np.mean([r["CoVoI"]["mean_utility"] for r in sub])), 3)
            suite_res[slice_lbl] = {
                "L2D-Surrogate (ICML 2020)": l2d_u,
                "L2D-Surrogate+Naor": l2dn_u,
                "CoVoI": cov_u,
                "covoi_minus_l2d": round(cov_u - l2d_u, 3),
                "covoi_minus_l2d_naor": round(cov_u - l2dn_u, 3),
            }
        print(
            f"  [{sname:16s}] Main_22_13: CoVoI={suite_res['Main_22_13']['CoVoI']:.3f} vs "
            f"L2D-Surrogate={suite_res['Main_22_13']['L2D-Surrogate (ICML 2020)']:.3f} | "
            f"L2D+Naor={suite_res['Main_22_13']['L2D-Surrogate+Naor']:.3f} | All_3_Caps: "
            f"L2D={suite_res['All_3_Caps']['L2D-Surrogate (ICML 2020)']:.3f}, "
            f"L2D+Naor={suite_res['All_3_Caps']['L2D-Surrogate+Naor']:.3f}, "
            f"CoVoI={suite_res['All_3_Caps']['CoVoI']:.3f}"
        )
        out["suites"][sname] = suite_res

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# B1: L2D-Surrogate (Mozannar & Sontag, ICML 2020 PMLR 119) [0-API]",
        "",
        f"- **Elapsed**: `{out['meta']['elapsed_sec']}s` | **API Spend**: `RMB 0.00` | **Seeds**: `{n_seeds}`",
        "- **Formulation**: Cost-sensitive Bayes-consistent $L_{\\mathrm{CE}}^\\alpha$ linear rejector over standardized legal Turn-1 features (`obs_missing`, `obs_pot_ovr`, `obs_conf_ovr`, `entropy`, `maj_frac`, `obs_m_x_p`, `prose_kchars`, `n_choices_norm`), with 5-fold CV $\\lambda \\in \\{10^{-3},\\dots,10\\}$ strictly inside `cal_probed`. Also logs queue-aware diagnostic `L2D-Surrogate+Naor`.",
        "",
        "| Suite | Main L2D-Surrogate | Main L2D+Naor | Main CoVoI | All-3 L2D-Surrogate | All-3 L2D+Naor | All-3 CoVoI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname in ("Blind_Setup_B", "Blind_Setup_A", "Public_4_Qwen8B", "Public_4_Frozen"):
        sr = out["suites"][sname]
        m2, a3 = sr["Main_22_13"], sr["All_3_Caps"]
        md.append(
            f"| {sname} | {m2['L2D-Surrogate (ICML 2020)']:.3f} | {m2['L2D-Surrogate+Naor']:.3f} | **{m2['CoVoI']:.3f}** | "
            f"{a3['L2D-Surrogate (ICML 2020)']:.3f} | {a3['L2D-Surrogate+Naor']:.3f} | **{a3['CoVoI']:.3f}** |"
        )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[B1 DONE] Saved {OUT_JSON} and {OUT_MD} in {out['meta']['elapsed_sec']}s")
    return out


if __name__ == "__main__":
    run_b1()
