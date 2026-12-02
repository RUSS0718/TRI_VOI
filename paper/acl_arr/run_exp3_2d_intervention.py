# -*- coding: utf-8 -*-
"""Exp 3 (0-API): Dual-Factor Causal Intervention (Stage-2 Reliability x Expert Congestion).

Tests Proposition 5B on ContractNLI and MediQ:
  - 5x5 grid: Target Stage-2 override precision eta in {0.50, 0.60, 0.70, 0.80, 0.90}
    x Expert capacity in {2/2, 1/2, 1/3, 1/4, 1/5}, 10 paired (inj_seed, stream_seed) runs.
  - Controlled FP noise injection on shared `post_ovr_conf` (with real labels used strictly
    for injection & evaluation, never visible to any controller).
  - Supplementary FN Recall arm: precision fixed near ~85%, Stage-2 recall in {1.00, 0.85, 0.70, 0.55}.
  - Dual calibration regimes: `clean_cal` (domain/noise drift) & `matched_noisy_cal`.
  - Reports BOTH actual realized precision & recall, and clearly separates Prop. 5B local
    Bellman shadow-price threshold `eta_local*(q)` from global empirical reversal `eta_emp*(mu)`.

Outputs strictly to `paper/acl_arr/all_experiments/07_acl_reinforcement/exp3_2d_intervention.{json,md}`.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_reinforce_common import (  # noqa: E402
    REINF_OUT_DIR,
    REL_TRAJ_DIR,
    load_traj_split,
)
from controller import HeldOutCalibrator, _is_self_act_correct, build_real_specialist_token_maps, solve_3action_mdp_shadow_prices  # noqa: E402
from covoi_unified import ABL_NO_GUARD_SIM, EXACT_S2OFF_SIM, EXACT_STATIC_SIM, UNIFIED_COVOI_SIM, make_heb_calibrator  # noqa: E402
from run_acl_0api_suite import _compute_run_metrics, _is_true_mandatory, _real_spec_maps  # noqa: E402

OUT_JSON = REINF_OUT_DIR / "exp3_2d_intervention.json"
OUT_MD = REINF_OUT_DIR / "exp3_2d_intervention.md"

PREC_TARGETS = [0.50, 0.60, 0.70, 0.80, 0.90]
CAP_LIST = [
    ("2/2", 2, 2),
    ("1/2", 1, 2),
    ("1/3", 1, 3),
    ("1/4", 1, 4),
    ("1/5", 1, 5),
]
FN_RECALL_TARGETS = [1.00, 0.85, 0.70, 0.55]
FN_CAPS = [("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5)]

METHODS_5: List[Tuple[str, str, Any]] = [
    ("Stage-2 ON", "Tri-VoI-MDP (Deploy-Self)", EXACT_STATIC_SIM),
    ("Stage-2 OFF", "Tri-VoI-MDP (Deploy-Self)", EXACT_S2OFF_SIM),
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", UNIFIED_COVOI_SIM),
    ("CoVoI w/o Guard", "Tri-VoI-MDP (Deploy-Self)", ABL_NO_GUARD_SIM),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", EXACT_STATIC_SIM),
]

N_SEEDS = 10


def _still_missing(r: Dict[str, Any]) -> bool:
    return bool(r["post_missing"]) if "post_missing" in r else bool(r["obs_missing"])


def _inject_fp_precision(recs: List[Dict[str, Any]], eta_target: float, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Adjust `post_ovr_conf` on Stage-2 non-missing records to match target precision `eta_target`."""
    rng = random.Random(7000 + seed)
    out = copy.deepcopy(recs)
    # Candidates eligible to trigger Stage-2 override: post_missing == False and obs_missing == True (ASK-eligible)
    elig_s2 = [
        r for r in out
        if (not _still_missing(r)) and bool(r["obs_missing"])
    ]
    tp_cur = [r for r in elig_s2 if bool(r["post_ovr_conf"]) and _is_true_mandatory(r["item"])]
    fp_cur = [r for r in elig_s2 if bool(r["post_ovr_conf"]) and (not _is_true_mandatory(r["item"]))]
    n_tp = len(tp_cur)
    n_fp_want = int(round(n_tp * (1.0 - eta_target) / max(1e-6, eta_target)))

    if n_fp_want > len(fp_cur):
        pool_add = [
            r for r in elig_s2
            if (not bool(r["post_ovr_conf"])) and (not _is_true_mandatory(r["item"]))
        ]
        rng.shuffle(pool_add)
        need = min(len(pool_add), n_fp_want - len(fp_cur))
        for r in pool_add[:need]:
            r["post_ovr_conf"] = True
        # If elig_s2 (obs_missing=True) isn't enough, also flip remaining clear non-mandatory items
        if need < (n_fp_want - len(fp_cur)):
            extra_pool = [
                r for r in out
                if (not _still_missing(r)) and (not bool(r["obs_missing"])) and (not bool(r["post_ovr_conf"])) and (not _is_true_mandatory(r["item"]))
            ]
            rng.shuffle(extra_pool)
            rem = (n_fp_want - len(fp_cur)) - need
            for r in extra_pool[:rem]:
                r["post_ovr_conf"] = True
    elif n_fp_want < len(fp_cur):
        rng.shuffle(fp_cur)
        drop_n = len(fp_cur) - n_fp_want
        for r in fp_cur[:drop_n]:
            r["post_ovr_conf"] = False

    # Measure realized dataset precision & recall strictly on Stage-2 eligible (`not post_missing` & `obs_missing`)
    # plus record overall (`not post_missing`) separately for full transparency
    elig_s2_on = [r for r in elig_s2 if bool(r["post_ovr_conf"])]
    mand_elig = [r for r in elig_s2 if _is_true_mandatory(r["item"])]
    tp_elig_fin = sum(1 for r in elig_s2_on if _is_true_mandatory(r["item"]))
    all_s2_on = [r for r in out if (not _still_missing(r)) and bool(r["post_ovr_conf"])]
    tp_all_fin = sum(1 for r in all_s2_on if _is_true_mandatory(r["item"]))
    prec_real = 100.0 * tp_elig_fin / max(1, len(elig_s2_on))
    prec_all = 100.0 * tp_all_fin / max(1, len(all_s2_on))
    rec_real = 100.0 * tp_elig_fin / max(1, len(mand_elig))
    return out, {
        "realized_diag_prec_pct": round(prec_real, 2),
        "realized_all_s2_prec_pct": round(prec_all, 2),
        "realized_diag_recall_pct": round(rec_real, 2),
        "n_tp": int(tp_elig_fin),
        "n_fp": int(len(elig_s2_on) - tp_elig_fin),
    }


def _inject_fn_recall(recs: List[Dict[str, Any]], recall_frac: float, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """First set precision near ~0.85, then thin true-positive Stage-2 flags to hit `recall_frac` of baseline TP."""
    rng = random.Random(9000 + seed)
    base, _ = _inject_fp_precision(recs, eta_target=0.85, seed=seed)
    tp_flags = [r for r in base if (not _still_missing(r)) and bool(r["post_ovr_conf"]) and _is_true_mandatory(r["item"])]
    keep_tp = int(round(len(tp_flags) * recall_frac))
    rng.shuffle(tp_flags)
    for r in tp_flags[keep_tp:]:
        r["post_ovr_conf"] = False
    # Maintain ~85% precision while varying recall
    fp_flags = [r for r in base if (not _still_missing(r)) and bool(r["post_ovr_conf"]) and (not _is_true_mandatory(r["item"]))]
    want_fp = int(round(keep_tp * (1.0 - 0.85) / 0.85))
    if len(fp_flags) > want_fp:
        rng.shuffle(fp_flags)
        for r in fp_flags[want_fp:]:
            r["post_ovr_conf"] = False

    elig_s2 = [r for r in base if (not _still_missing(r)) and bool(r["obs_missing"])]
    elig_s2_on = [r for r in elig_s2 if bool(r["post_ovr_conf"])]
    mand_elig = [r for r in elig_s2 if _is_true_mandatory(r["item"])]
    tp_elig_fin = sum(1 for r in elig_s2_on if _is_true_mandatory(r["item"]))
    return base, {
        "realized_diag_prec_pct": round(100.0 * tp_elig_fin / max(1, len(elig_s2_on)), 2),
        "realized_diag_recall_pct": round(100.0 * tp_elig_fin / max(1, len(mand_elig)), 2),
    }


def _prop5b_local_threshold(
    *,
    cp: List[Dict[str, Any]],
    tp: List[Dict[str, Any]],
    cb_heb: HeldOutCalibrator,
    rok: Dict[str, bool],
    cap: int,
    di: int,
    q_mean: float,
) -> Dict[str, float]:
    """Compute Prop. 5B local theoretical threshold eta_local*(q) from exact Bellman DP shadow price."""
    # Empirical post-ASK autonomous utility on false positives (Q1/Q2) vs true overrides (Q3/Q4: acting locally = miss!)
    elig_s2 = [r for r in tp if (not _still_missing(r)) and bool(r["obs_missing"])]
    fp_items = [r for r in elig_s2 if not _is_true_mandatory(r["item"])]
    tp_items = [r for r in elig_s2 if _is_true_mandatory(r["item"])]
    acc_fp = float(np.mean([int(_is_self_act_correct(r["item"], r["post_ans"])) for r in fp_items])) if fp_items else 0.70
    acc_tp = float(np.mean([int(_is_self_act_correct(r["item"], r["post_ans"])) for r in tp_items])) if tp_items else 0.0
    u_fp = acc_fp * 10.0 + (1.0 - acc_fp) * (-10.0)
    u_tp = acc_tp * 10.0 + (1.0 - acc_tp) * (-10.0)

    # True specialist rate on test pool (or calibration Bayesian mean)
    p_e = float(np.mean(list(rok.values()))) if rok else 0.895
    # Bucket distribution
    om_cnt = [0.0, 0.0, 0.0, 0.0]
    for r in tp:
        b = (2 if r["obs_missing"] else 0) + (1 if r["obs_pot_ovr"] else 0)
        om_cnt[b] += 1.0
    s_om = max(1.0, sum(om_cnt))
    omega_4 = tuple(x / s_om for x in om_cnt)

    V = solve_3action_mdp_shadow_prices(
        omega_4=omega_4, calibrator=cb_heb, p_e=p_e, capacity=cap, drain_interval=di,
        gamma_queue=0.85, c_ask=1.5, c_defer_base=2.0, r_ok=10.0, r_err=-10.0,
        rem_steps=25, use_self_signal=True, policy_mode="tri_voi",
    )
    q_int = max(0, min(20, int(round(q_mean))))
    # Average marginal shadow price across phases
    dv_vals = []
    for ph in range(max(1, di)):
        nxt = (ph + 1) % max(1, di)
        q_after = max(0, q_int - cap) if ph == 0 else q_int
        q_after = min(21, q_after)
        dv_vals.append(float(V[nxt][q_after] - V[nxt][q_after + 1]))
    dv_starve = max(0.0, float(np.mean(dv_vals)))
    u_def_eff = (p_e * 10.0 + (1.0 - p_e) * (-10.0) - 2.0) - 0.85 * q_mean - dv_starve
    denom = max(1e-6, u_fp - u_tp)
    eta_star = float(np.clip((u_fp - u_def_eff) / denom, 0.0, 1.0))
    return {
        "eta_local_star_pct": round(100.0 * eta_star, 1),
        "dv_starve": round(dv_starve, 3),
        "u_def_eff": round(u_def_eff, 3),
        "u_fp": round(u_fp, 2),
        "u_tp": round(u_tp, 2),
        "q_eval": round(q_mean, 3),
    }


def _zero_crossing_pct(x_prec: List[float], y_du: List[float]) -> Optional[float]:
    """Find empirical zero crossing eta_emp*(mu) where DeltaU(S2-ON - S2-OFF) crosses 0."""
    pairs = sorted(zip(x_prec, y_du), key=lambda z: z[0])
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    if all(y > 0 for y in ys):
        return None  # All positive across tested range [50, 90]
    if all(y < 0 for y in ys):
        return None  # All negative across tested range [50, 90]
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 <= 0 <= y1) or (y1 <= 0 <= y0):
            if abs(y1 - y0) < 1e-9:
                return round(0.5 * (xs[i] + xs[i + 1]), 1)
            frac = -y0 / (y1 - y0)
            return round(xs[i] + frac * (xs[i + 1] - xs[i]), 1)
    return None


def main() -> None:
    t0 = time.time()
    dom_specs = [
        ("ContractNLI", "contractnli_triage__qwen35", "contractnli_triage__deepseek"),
        ("MediQ", "mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek"),
    ]

    results: Dict[str, Any] = {"meta": {"n_seeds": N_SEEDS, "prec_targets": PREC_TARGETS, "caps": [c[0] for c in CAP_LIST]}, "domains": {}}

    for dname, qslug, dslug in dom_specs:
        print(f"[Exp3] Processing {dname} ...")
        cp_clean, tp_clean = load_traj_split(REL_TRAJ_DIR / f"{qslug}.json")
        _, ds_t = load_traj_split(REL_TRAJ_DIR / f"{dslug}.json")
        rok, rgr = _real_spec_maps(ds_t)
        rtok, rtok_u = build_real_specialist_token_maps(ds_t)
        cb_clean = make_heb_calibrator(cp_clean, kappa=8.0)

        dom_out: Dict[str, Any] = {"cal_modes": {}, "fn_recall_arm": {}}

        for cal_mode in ("clean_cal", "matched_noisy_cal"):
            print(f"  [Exp3 {dname}] Calibration mode: {cal_mode}")
            grid: Dict[str, Any] = {}
            boundary_summary: Dict[str, Any] = {}

            for eta_tgt in PREC_TARGETS:
                eta_lbl = f"prec_{int(round(eta_tgt * 100))}"
                grid[eta_lbl] = {}
                # Pre-generate 10 injected streams & calibrators for this eta_tgt
                inj_tp_list, inj_cb_list, inj_cp_list = [], [], []
                diag_stats = []
                for s in range(N_SEEDS):
                    tp_noisy, dst = _inject_fp_precision(tp_clean, eta_tgt, seed=s)
                    if s > 0:
                        random.Random(10000 + s).shuffle(tp_noisy)
                    diag_stats.append(dst)
                    inj_tp_list.append(tp_noisy)
                    if cal_mode == "clean_cal":
                        inj_cp_list.append(cp_clean)
                        inj_cb_list.append(cb_clean)
                    else:
                        cp_noisy, _ = _inject_fp_precision(cp_clean, eta_tgt, seed=500 + s)
                        inj_cp_list.append(cp_noisy)
                        inj_cb_list.append(make_heb_calibrator(cp_noisy, kappa=8.0))

                real_prec_mean = round(float(np.mean([d["realized_diag_prec_pct"] for d in diag_stats])), 2)
                real_rec_mean = round(float(np.mean([d["realized_diag_recall_pct"] for d in diag_stats])), 2)

                for cap_lbl, cap, di in CAP_LIST:
                    cell: Dict[str, Any] = {
                        "target_prec_pct": int(round(eta_tgt * 100)),
                        "realized_diag_prec_pct": real_prec_mean,
                        "realized_diag_recall_pct": real_rec_mean,
                        "methods": {},
                    }
                    for disp, sim_m, sim_fn in METHODS_5:
                        rs = [
                            sim_fn(
                                sim_m, inj_tp_list[s], inj_cb_list[s],
                                capacity=cap, drain_interval=di, drift_mode="sudden",
                                c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0, seed=s,
                                delayed_feedback=True, cal_probed=inj_cp_list[s],
                                real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
                                real_specialist_ok_unclarified=rgr,
                                real_specialist_tokens=rtok, real_specialist_tokens_unclarified=rtok_u,
                            )
                            for s in range(N_SEEDS)
                        ]
                        met = _compute_run_metrics(rs)
                        cell["methods"][disp] = {
                            "mean_utility": met["mean_utility"],
                            "acc_pct": met["acc_pct"],
                            "mand_recall_pct": met["scope_escalation_recall_pct"],
                            "mandatory_miss_pct": met["mandatory_miss_pct"],
                            "waste_defer_pct": met["slices_5way"]["waste_defer_pct"],
                            "mean_queue_len": met["mean_queue_len"],
                        }
                    du_s2 = round(cell["methods"]["Stage-2 ON"]["mean_utility"] - cell["methods"]["Stage-2 OFF"]["mean_utility"], 3)
                    du_guard = round(cell["methods"]["CoVoI"]["mean_utility"] - cell["methods"]["Stage-2 ON"]["mean_utility"], 3)
                    cell["delta_U_s2_on_minus_off"] = du_s2
                    cell["delta_U_covoi_minus_s2on"] = du_guard
                    grid[eta_lbl][cap_lbl] = cell

            # Compute empirical zero-crossing boundary & Prop 5B local theoretical threshold per capacity
            for cap_lbl, cap, di in CAP_LIST:
                xs_p = [grid[f"prec_{int(round(e*100))}"][cap_lbl]["realized_diag_prec_pct"] for e in PREC_TARGETS]
                ys_du = [grid[f"prec_{int(round(e*100))}"][cap_lbl]["delta_U_s2_on_minus_off"] for e in PREC_TARGETS]
                q_s2on = float(np.mean([grid[f"prec_{int(round(e*100))}"][cap_lbl]["methods"]["Stage-2 ON"]["mean_queue_len"] for e in PREC_TARGETS]))
                eta_emp = _zero_crossing_pct(xs_p, ys_du)
                theo = _prop5b_local_threshold(
                    cp=cp_clean, tp=tp_clean, cb_heb=cb_clean, rok=rok,
                    cap=cap, di=di, q_mean=q_s2on,
                )
                boundary_summary[cap_lbl] = {
                    "empirical_global_eta_star_pct": eta_emp,
                    "empirical_status": (
                        f"crossing@{eta_emp}%" if eta_emp is not None
                        else ("all_positive(>0 across 50-90%)" if all(y > 0 for y in ys_du) else "all_negative(<0 across 50-90%)")
                    ),
                    "prop5b_local_theoretical": theo,
                    "du_curve": dict(zip([f"{round(x, 1)}%" for x in xs_p], ys_du)),
                }
                if cal_mode == "clean_cal":
                    print(
                        f"    [Cap={cap_lbl}] emp_boundary={boundary_summary[cap_lbl]['empirical_status']} | "
                        f"local_theo={theo['eta_local_star_pct']}% (Q={theo['q_eval']:.2f}, dV={theo['dv_starve']:.2f}) | "
                        f"dU@50%={ys_du[0]:+.3f}, dU@90%={ys_du[-1]:+.3f}"
                    )

            dom_out["cal_modes"][cal_mode] = {"grid": grid, "boundaries": boundary_summary}

        # Supplementary FN Recall Degradation Arm (Clean-Cal -> Noisy-Test, precision ~85%)
        print(f"  [Exp3 {dname}] Running supplementary FN recall arm...")
        fn_arm: Dict[str, Any] = {}
        for rec_frac in FN_RECALL_TARGETS:
            rlbl = f"rec_{int(round(rec_frac * 100))}"
            fn_arm[rlbl] = {}
            tp_fn_list, fn_stats = [], []
            for s in range(N_SEEDS):
                tp_fn, dst = _inject_fn_recall(tp_clean, rec_frac, seed=s)
                if s > 0:
                    random.Random(10000 + s).shuffle(tp_fn)
                tp_fn_list.append(tp_fn)
                fn_stats.append(dst)
            for cap_lbl, cap, di in FN_CAPS:
                cobj: Dict[str, Any] = {
                    "target_recall_pct": int(round(rec_frac * 100)),
                    "realized_diag_prec_pct": round(float(np.mean([d["realized_diag_prec_pct"] for d in fn_stats])), 2),
                    "realized_diag_recall_pct": round(float(np.mean([d["realized_diag_recall_pct"] for d in fn_stats])), 2),
                    "methods": {},
                }
                for disp, sim_m, sim_fn in METHODS_5:
                    rs = [
                        sim_fn(
                            sim_m, tp_fn_list[s], cb_clean,
                            capacity=cap, drain_interval=di, drift_mode="sudden",
                            c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0, seed=s,
                            delayed_feedback=True, cal_probed=cp_clean,
                            real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
                            real_specialist_ok_unclarified=rgr,
                            real_specialist_tokens=rtok, real_specialist_tokens_unclarified=rtok_u,
                        )
                        for s in range(N_SEEDS)
                    ]
                    met = _compute_run_metrics(rs)
                    cobj["methods"][disp] = {
                        "mean_utility": met["mean_utility"],
                        "mand_recall_pct": met["scope_escalation_recall_pct"],
                        "mandatory_miss_pct": met["mandatory_miss_pct"],
                        "mean_queue_len": met["mean_queue_len"],
                    }
                cobj["delta_U_s2_on_minus_off"] = round(cobj["methods"]["Stage-2 ON"]["mean_utility"] - cobj["methods"]["Stage-2 OFF"]["mean_utility"], 3)
                fn_arm[rlbl][cap_lbl] = cobj
        dom_out["fn_recall_arm"] = fn_arm
        results["domains"][dname] = dom_out

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    md = [
        "# Exp 3: Stage-2 Reliability x Expert Congestion 2D Causal Intervention (0-API, 10 Paired Seeds)",
        "",
        f"- **Elapsed**: {time.time() - t0:.1f}s | **Domains**: ContractNLI, MediQ",
        "- **Important distinction**: `Prop. 5B Local Threshold` is computed from the per-state Bellman DP marginal shadow price at realized mean queue `Q`, whereas `Global Empirical Reversal` is the full-stream zero-crossing of `U(S2-ON) - U(S2-OFF)` (which includes endogenous queue buildup across downstream items).",
        "",
    ]
    for dname in ("ContractNLI", "MediQ"):
        md.append(f"## {dname}: Clean-Cal -> Noisy-Test")
        g = results["domains"][dname]["cal_modes"]["clean_cal"]["grid"]
        b = results["domains"][dname]["cal_modes"]["clean_cal"]["boundaries"]
        md += [
            "| Target Prec | Realized Prec / Rec | Cap=2/2 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) | Cap=1/3 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) | Cap=1/5 `dU(S2)` (CoVoI / S2-ON / S2-OFF / Casc) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for eta_tgt in PREC_TARGETS:
            el = f"prec_{int(round(eta_tgt*100))}"
            c22, c13, c15 = g[el]["2/2"], g[el]["1/3"], g[el]["1/5"]
            def _fmt(c: Dict[str, Any]) -> str:
                m = c["methods"]
                return f"`{c['delta_U_s2_on_minus_off']:+.2f}` ({m['CoVoI']['mean_utility']:.2f}/{m['Stage-2 ON']['mean_utility']:.2f}/{m['Stage-2 OFF']['mean_utility']:.2f}/{m['Cascade+OwnDP']['mean_utility']:.2f})"
            md.append(
                f"| {int(eta_tgt*100)}% | {c13['realized_diag_prec_pct']:.1f}% / {c13['realized_diag_recall_pct']:.1f}% | "
                f"{_fmt(c22)} | {_fmt(c13)} | {_fmt(c15)} |"
            )
        md += [
            "",
            "| Capacity | Empirical Global Boundary | Prop. 5B Local Threshold `eta_local*` | Realized Mean Q (S2-ON) | Marginal dV_starve |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for cap_lbl, _, _ in CAP_LIST:
            bi = b[cap_lbl]
            th = bi["prop5b_local_theoretical"]
            md.append(
                f"| {cap_lbl} | {bi['empirical_status']} | {th['eta_local_star_pct']:.1f}% | {th['q_eval']:.2f} | {th['dv_starve']:.2f} |"
            )
        md.append("")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Exp3] Saved {OUT_JSON} and {OUT_MD} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
