# -*- coding: utf-8 -*-
"""Lightweight offline v3 polish audit for CoVoI manuscript revisions.

Computes strictly from frozen trajectories and cached offline JSONs (zero live API calls):
1. CoVoI-Full (CoVoI-Adapt + congestion-gated CoVoI-Guard) across all 12 Setup A public columns.
2. Congestion-gated CoVoI-Guard (triggered only under mu = C/I < 1) across 24-cell & 96-cell audits.
3. Fig 2(a) mild-rework illustrative curve (Delta_rw = 2.0 -> Q1*,rw = 2.971 > 0) showing all 3 regimes.
4. Exact Theorem 1.3 periodic-drain tight bound (40.47) & period-free sufficient bound (66.47).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
PAPER_DIR = BASE_DIR / "paper"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from controller import HeldOutCalibrator, build_real_specialist_token_maps, solve_3action_mdp_shadow_prices  # noqa: E402
import paper.run_paper_hardening_offline as rh  # noqa: E402
import paper.run_paper_v2_upgrades as v2  # noqa: E402

OUT_JSON = PAPER_DIR / "results" / "paper_v3_polish.json"


def compute_covoi_full_public_12(v2_data: Dict[str, Any]) -> Dict[str, Any]:
    wp1 = v2_data["wp1_exact_drain_public"]
    domains = [
        ("mediq_setup_a", "mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek", False),
        ("contractnli_setup_a", "contractnli_triage__qwen35", "contractnli_triage__deepseek", True),
    ]
    protocols = [
        ("protocol_independent_clarify", "independent_clarify"),
        ("protocol_shared_handoff", "shared_handoff"),
        ("protocol_rework_charged", "rework_charged"),
    ]
    caps = [("Cap=2, c=1.5", 2, 2), ("Cap=1/3, c=1.5", 1, 3)]

    out: Dict[str, Any] = {}
    for dkey, qslug, dslug, is_cnli in domains:
        cp, tp = rh._load_traj(qslug)
        ds_cal, ds_test = rh._load_traj(dslug)
        rok_cal, rgr_cal = rh._real_spec_maps(ds_cal)
        rok, rgr = rh._real_spec_maps(ds_test)
        rtok, rtok_u = build_real_specialist_token_maps(ds_test)

        mcp, mtp = rh._clone_1d_merged(cp), rh._clone_1d_merged(tp)
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb1 = HeldOutCalibrator(mcp, stratify_post_clear=False)

        out[dkey] = {}
        for pkey, proto in protocols:
            out[dkey][pkey] = {}
            for reg, cap, di in caps:
                cell = wp1[dkey][pkey][reg]
                ext_adapt = cell["extension_methods"]["CoVoI-Adapt"]
                pick = ext_adapt["oof_selector"]["pick"]
                cp_use, tp_use, cb_use = (cp, tp, cb2) if pick == "2D" else (mcp, mtp, cb1)

                mu = cap / float(di)
                if mu < 1.0 - 1e-9:
                    oob = v2.estimate_oob_thm2_counterfactual(
                        cp_use,
                        cap=cap,
                        di=di,
                        c_ask=1.5,
                        real_ok_cal=rok_cal,
                        delayed_feedback=True,
                        sim_main=v2.EXACT_DRAIN_SIM,
                        sim_s2off=v2.EXACT_DRAIN_S2OFF_SIM,
                    )
                    trig = bool(oob["guard_trigger_constrained"])
                    oob_s2 = float(oob["oob_s2_mean"])
                    n_cal_fl = int(oob["n_cal_flagged"])
                else:
                    trig = False
                    oob_s2 = None
                    n_cal_fl = sum(
                        1 for r in cp_use
                        if r["obs_missing"] and bool(str(r.get("clarify_q", "")).strip())
                        and (not bool(r.get("post_missing", r["obs_missing"]))) and bool(r["post_ovr_conf"])
                    )

                sim_use = v2.EXACT_DRAIN_S2OFF_SIM if trig else v2.EXACT_DRAIN_SIM
                res_full = v2._run_method(
                    "Tri-VoI-MDP (Deploy-Self)",
                    tp_use,
                    cb_use,
                    cp_use,
                    cap=cap,
                    di=di,
                    c_ask=1.5,
                    delayed_feedback=True,
                    real_ok=rok,
                    protocol=proto,
                    real_ok_uncl=rgr,
                    real_tok=rtok,
                    real_tok_uncl=rtok_u,
                    sim_fn=sim_use,
                )

                # Compute Holm-corrected p vs SC-Naor (5C) against the same 3-test family
                l2d_res = v2._run_method(
                    "Tri-VoI-L2D", tp, cb2, cp, cap=cap, di=di, c_ask=1.5,
                    delayed_feedback=True, real_ok=rok, protocol=proto,
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=v2.EXACT_DRAIN_SIM,
                )
                best_sh_key = max(
                    ["Calibrated-Cascade+MDP (2C-Self)", "Joint-Greedy+MDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"],
                    key=lambda mk: cell["methods"][mk]["mean_utility"],
                )
                best_ow_key = max(
                    ["Calibrated-Cascade+OwnDP (2C-Self)", "Joint-Greedy+OwnDP (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"],
                    key=lambda mk: cell["methods"][mk]["mean_utility"],
                )
                sh_res = v2._run_method(
                    best_sh_key, tp, cb2, cp, cap=cap, di=di, c_ask=1.5,
                    delayed_feedback=True, real_ok=rok, protocol=proto,
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=v2.EXACT_DRAIN_SIM,
                )
                ow_res = v2._run_method(
                    best_ow_key, tp, cb2, cp, cap=cap, di=di, c_ask=1.5,
                    delayed_feedback=True, real_ok=rok, protocol=proto,
                    real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                    sim_fn=v2.EXACT_DRAIN_SIM,
                )
                u_full = res_full["per_item_utils"]
                fam_a = {
                    "vs_best_2c_shared": v2.block_paired_bootstrap(u_full, sh_res["per_item_utils"]),
                    "vs_best_2c_own": v2.block_paired_bootstrap(u_full, ow_res["per_item_utils"]),
                    "vs_tri_voi_l2d": v2.block_paired_bootstrap(u_full, l2d_res["per_item_utils"]),
                }
                adja = v2.holm_bonferroni({k: val["raw_p"] for k, val in fam_a.items()})
                out[dkey][pkey][reg] = {
                    "mean_utility": res_full["mean_utility"],
                    "pick": pick,
                    "guard_triggered": trig,
                    "congestion_gated": True,
                    "n_cal_flagged": n_cal_fl,
                    "oob_s2_mean": round(oob_s2, 4) if oob_s2 is not None else None,
                    "mean_generalist_tokens_lazy": res_full["mean_generalist_tokens_lazy"],
                    "mean_total_system_tokens": res_full["mean_total_system_tokens"],
                    "vs_tri_voi_l2d_raw_p": fam_a["vs_tri_voi_l2d"]["raw_p"],
                    "vs_tri_voi_l2d_holm_p": adja["vs_tri_voi_l2d"],
                    "matches_adapt": abs(res_full["mean_utility"] - ext_adapt["mean_utility"]) < 1e-6,
                }
                print(
                    f"[CoVoI-Full] {dkey} {pkey} {reg}: pick={pick} trig={trig} "
                    f"u={res_full['mean_utility']:.3f} holm_p={adja['vs_tri_voi_l2d']:.4f}"
                )
    return out


def compute_guard_96_congestion_gated(v2_data: Dict[str, Any]) -> Dict[str, Any]:
    rows = v2_data["wp3_thm2_oob_and_guard"]["rows_96_with_guard"]
    gated_rows: List[Dict[str, Any]] = []
    trig_count = 0
    for r in rows:
        is_congested = r["cap_regime"] == "Cap=1/3"
        trig = bool(r["guard_triggered"]) and is_congested
        if trig:
            trig_count += 1
        u_g = r["CoVoI-Guard"] if trig else r["CoVoI (2D)"]
        gated_rows.append({**r, "CoVoI-Guard": u_g, "guard_triggered": trig})

    pols7 = ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI (2D)", "CoVoI-Merged", "CoVoI-Adapt", "CoVoI-Guard"]
    pols4 = ["NetVoI+DP", "Joint-Greedy+DP", "Cascade+DP", "CoVoI-Guard"]
    c24 = [r for r in gated_rows if abs(r["c_ask"] - 1.5) < 1e-9]
    return {
        "guard_96_trigger_count": trig_count,
        "summary_24_7pool": v2._summarize_pool(c24, pols7),
        "summary_96_7pool": v2._summarize_pool(gated_rows, pols7),
        "summary_96_4pool_guard": v2._summarize_pool(gated_rows, pols4),
    }


def compute_fig2a_mild_rework() -> Dict[str, Any]:
    cp, _ = rh._load_traj("v1_clean__qwen35")
    calib = HeldOutCalibrator(cp)
    r_ok, r_err = 10.0, -10.0
    gamma = 0.85
    c_ask, c_def = 1.5, 2.0
    p_e = 0.75

    p_act = calib.get_p_act(True, True, True)
    u_act = p_act * r_ok + (1.0 - p_act) * r_err
    u_clear = calib.p_post_clear * r_ok + (1.0 - calib.p_post_clear) * r_err
    u_ovr = calib.p_post_ovr * r_ok + (1.0 - calib.p_post_ovr) * r_err
    p_res_c, p_ovra_c, p_no_c = calib.get_post_ask_probs(True, True)
    u_def_0 = p_e * r_ok + (1.0 - p_e) * r_err - c_def
    q1_star = (u_def_0 - u_act) / gamma
    q2_star = (u_def_0 - u_ovr) / gamma

    delta_rw_mild = 2.0
    q1_rw_mild = q1_star - delta_rw_mild / gamma

    def _eval_grid(qs: np.ndarray):
        std_vals, rw_vals, errs = [], [], []
        for q in qs:
            q_f = float(q)
            ud_std = u_def_0 - gamma * q_f
            ud_rw = ud_std - delta_rw_mild
            ev_std = (
                p_res_c * max(u_clear, ud_std)
                + p_ovra_c * max(u_ovr, ud_std)
                + p_no_c * max(u_act, ud_std)
                - c_ask
                - max(u_act, ud_std)
            )
            ev_rw = (
                p_res_c * max(u_clear, ud_std)
                + p_ovra_c * max(u_ovr, ud_std)
                + p_no_c * max(u_act, ud_rw)
                - c_ask
                - max(u_act, ud_rw)
            )
            num_delta = float(ev_rw - ev_std)
            if q_f <= q1_rw_mild:
                ana_delta = (1.0 - p_no_c) * delta_rw_mild
            elif q_f < q1_star:
                ana_delta = (1.0 - p_no_c) * gamma * (q1_star - q_f)
            else:
                ana_delta = 0.0
            errs.append(abs(num_delta - ana_delta))
            std_vals.append(round(float(ev_std), 6))
            rw_vals.append(round(float(ev_rw), 6))
        return std_vals, rw_vals, float(max(errs))

    q_int = np.arange(15, dtype=float)
    q_dense = np.linspace(0.0, 14.0, 281)
    _, rw_int, err_int = _eval_grid(q_int)
    std_dense, rw_dense, err_dense = _eval_grid(q_dense)
    return {
        "delta_rw_mild": delta_rw_mild,
        "q1_star": round(q1_star, 4),
        "q2_star": round(q2_star, 4),
        "q1_rw_mild": round(q1_rw_mild, 4),
        "q_int": [int(x) for x in q_int],
        "evoi_cal_rework_mild_int": rw_int,
        "q_dense": [round(float(x), 3) for x in q_dense],
        "evoi_cal_std_dense": std_dense,
        "evoi_cal_rework_mild_dense": rw_dense,
        "max_analytic_err": max(err_int, err_dense),
    }


def compute_thm1_exact_bounds() -> Dict[str, Any]:
    cp, _ = rh._load_traj("v1_clean__qwen35")
    cb = HeldOutCalibrator(cp, zero_oracle=True)
    # In Theorem 1, remaining steps h = 26 -> h - 1 = 25 future transitions starting at phi' = 1, C = 2, I = 2
    V25 = solve_3action_mdp_shadow_prices(
        (0.25, 0.25, 0.25, 0.25), cb, 0.90, 2, 2, 0.85, 1.5, 2.0, 10.0, -10.0, 25, q_max=75, horizon_cap=25
    )
    first_zero_ph1 = next(q for q in range(74) if abs(V25[1][q] - V25[1][q + 1]) < 1e-9)
    q_max_4branch = 16.4706
    h_minus_1, C, I, phi_next = 25, 2, 2, 1
    d_exact = ((h_minus_1 - 1 + phi_next) // I) - ((phi_next - 1) // I)
    return {
        "q_max_4branch": round(q_max_4branch, 4),
        "h_minus_1": h_minus_1,
        "C": C,
        "I": I,
        "phi_next": phi_next,
        "D_h_minus_1_phi_next": d_exact,
        "tight_drain_bound": round(q_max_4branch + d_exact * C, 2),
        "period_free_sufficient_bound": round(q_max_4branch + h_minus_1 * C, 2),
        "first_zero_q_ph1": first_zero_ph1,
    }


def main() -> None:
    v2_data = json.loads((PAPER_DIR / "results" / "paper_v2_upgrades.json").read_text(encoding="utf-8"))
    out = {
        "covoi_full_public_12": compute_covoi_full_public_12(v2_data),
        "guard_96_congestion_gated": compute_guard_96_congestion_gated(v2_data),
        "fig2a_mild_rework": compute_fig2a_mild_rework(),
        "thm1_exact_bounds": compute_thm1_exact_bounds(),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")
    print("Guard 96 congestion-gated:", json.dumps(out["guard_96_congestion_gated"], ensure_ascii=False))
    print("Fig 2a mild rework:", {k: v for k, v in out["fig2a_mild_rework"].items() if not isinstance(v, list)})
    print("Thm 1.3 bounds:", out["thm1_exact_bounds"])


if __name__ == "__main__":
    main()
