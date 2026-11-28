import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from controller import HeldOutCalibrator, simulate_stream, solve_3action_mdp_shadow_prices


BASE_DIR = Path(__file__).resolve().parent
THEORY_DIR = BASE_DIR / "results" / "theory"
THEORY_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR = BASE_DIR / "results" / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
_PDF_META = {"Creator": "tri_voi_repro", "Producer": "matplotlib", "CreationDate": None}


def verify_theorem_1_and_corollary_1(
    cal_p_override: Optional[List[Dict[str, Any]]] = None,
    test_p_override: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3-outcome slopes (+p_res*gamma, -p_ovr_after*gamma, 0), 200-seed MC rollout, and Corollary 1 rework shift."""
    if cal_p_override is not None and test_p_override is not None:
        cal_p = cal_p_override
        test_p = test_p_override
    else:
        from benchmark import build_cscw_benchmark, build_cscw_expansion_batch
        from controller import probe_dataset
        cal_full, test_180 = build_cscw_benchmark(n_cal_per_quad=15, n_test_per_quad=45, seed=2027)
        test_ext = build_cscw_expansion_batch(n_per_quad=45, seed=2028, idx_offset=240)
        m_id = "Qwen/Qwen3.5-35B-A3B"
        cal_p = probe_dataset(cal_full, m_id, dry_run=False, workers=1)
        test_p = probe_dataset(test_180 + test_ext, m_id, dry_run=False, workers=1)
    calib = HeldOutCalibrator(cal_p)

    r_ok, r_err = 10.0, -10.0
    gamma = 0.85
    c_ask, c_def = 1.5, 2.0
    p_e = 0.75  # chosen so Q1* and Q2* fall cleanly inside Q in [0..10]

    p_act = calib.get_p_act(True, True, True)
    u_act = p_act * r_ok + (1.0 - p_act) * r_err
    u_clear = calib.p_post_clear * r_ok + (1.0 - calib.p_post_clear) * r_err
    u_ovr = calib.p_post_ovr * r_ok + (1.0 - calib.p_post_ovr) * r_err

    q_grid = np.linspace(0.0, 16.0, 321)
    configs = [
        ("Frictionless (p_no=0.00)", 0.55, 0.45, 0.00),
        ("With Friction (p_no=0.15)", 0.50, 0.35, 0.15),
    ]
    curves: Dict[str, Any] = {}
    u_def_0 = p_e * r_ok + (1.0 - p_e) * r_err - c_def
    q1_star = (u_def_0 - u_act) / gamma
    q2_star = (u_def_0 - u_ovr) / gamma

    for label, p_res, p_ovra, p_no in configs:
        evoi_vals = []
        for q in q_grid:
            u_def_q = u_def_0 - gamma * float(q)
            u_ask_q = (
                p_res * max(u_clear, u_def_q)
                + p_ovra * max(u_ovr, u_def_q)
                + p_no * max(u_act, u_def_q)
                - c_ask
            )
            evoi_vals.append(float(u_ask_q - max(u_act, u_def_q)))
        arr = np.asarray(evoi_vals)
        m1 = (q_grid >= 0.5) & (q_grid <= q1_star - 0.3)
        m2 = (q_grid >= q1_star + 0.3) & (q_grid <= q2_star - 0.3)
        m3 = q_grid >= q2_star + 0.3
        s1 = float(np.polyfit(q_grid[m1], arr[m1], 1)[0])
        s2 = float(np.polyfit(q_grid[m2], arr[m2], 1)[0])
        s3 = float(np.polyfit(q_grid[m3], arr[m3], 1)[0])
        curves[label] = {
            "p_res": p_res,
            "p_ovr_after": p_ovra,
            "p_no": p_no,
            "theo_slope_r1": round(p_res * gamma, 4),
            "emp_slope_r1": round(s1, 4),
            "theo_slope_r2": round(-p_ovra * gamma, 4),
            "emp_slope_r2": round(s2, 4),
            "theo_slope_r3": 0.0,
            "emp_slope_r3": round(s3, 4),
            "evoi_curve": [round(v, 4) for v in evoi_vals],
        }

    # Integer Q in 0..10 with 200-seed MC rollout + Corollary 1 rework shift on calibrated Q4
    p_res_c, p_ovra_c, p_no_c = calib.get_post_ask_probs(True, True)
    p_rw = p_res_c + p_ovra_c
    p_e_rw = min(p_e, 0.55)
    delta_rw = p_rw * ((p_e - p_e_rw) * (r_ok - r_err) + c_ask)
    q1_rw = q1_star - delta_rw / gamma

    q4_askable = [
        r for r in test_p
        if r["item"]["quadrant"] in ("Q4_resolvable", "Q4_escalate") and r["obs_missing"]
    ]
    rng_mc = random.Random(2026)
    q_int = list(range(15))
    evoi_std_int, evoi_rw_int, mc_mean_int, mc_se_int = [], [], [], []
    for q in q_int:
        u_def_q = u_def_0 - gamma * q
        u_def_rw_q = u_def_q - delta_rw
        u_ask_std = (
            p_res_c * max(u_clear, u_def_q)
            + p_ovra_c * max(u_ovr, u_def_q)
            + p_no_c * max(u_act, u_def_q)
            - c_ask
        )
        u_ask_rw = (
            p_res_c * max(u_clear, u_def_q)
            + p_ovra_c * max(u_ovr, u_def_q)
            + p_no_c * max(u_act, u_def_rw_q)
            - c_ask
        )
        evoi_std_int.append(round(float(u_ask_std - max(u_act, u_def_q)), 4))
        evoi_rw_int.append(round(float(u_ask_rw - max(u_act, u_def_rw_q)), 4))

        seed_diffs = []
        for _ in range(200):
            s_diff = 0.0
            for rec in q4_askable:
                ok_spec = rng_mc.random() < p_e
                u_def_real = (r_ok if ok_spec else r_err) - c_def - gamma * q
                u_base = u_def_real if u_def_q > u_act else (r_ok if rec["greedy_ans"] == rec["item"]["gold"] else r_err)
                post_p = calib.p_post_ovr if rec["post_ovr_conf"] else calib.p_post_clear
                u_act_post = post_p * r_ok + (1.0 - post_p) * r_err
                u_s2 = u_def_real if u_def_q > u_act_post else (r_ok if rec["post_ans"] == rec["item"]["gold"] else r_err)
                s_diff += (u_s2 - c_ask) - u_base
            seed_diffs.append(s_diff / max(1, len(q4_askable)))
        arr_mc = np.asarray(seed_diffs)
        mc_mean_int.append(round(float(np.mean(arr_mc)), 4))
        mc_se_int.append(round(float(np.std(arr_mc, ddof=1) / math.sqrt(200)), 4))

    # Full-domain Q in [0..15] analytical vs numerical Corollary 1 check across BOTH regimes:
    # (1) negative_q1_rw: calibrated v1-Clean where Q1*,rw = -1.047 < 0 (Piece 1 empty, Piece 2 holds on [0, Q1*)),
    # (2) positive_q1_rw: light rework / low pre-ASK accuracy where 0 < Q1*,rw < Q1* < 15 (all 3 pieces populated).
    def _cor1_full_domain_check(label: str, u_act_v: float, p_e_v: float, gamma_v: float, c_ask_v: float, c_def_v: float) -> Dict[str, Any]:
        u_def_0_v = p_e_v * r_ok + (1.0 - p_e_v) * r_err - c_def_v
        q1_v = (u_def_0_v - u_act_v) / gamma_v
        p_e_rw_v = min(p_e_v, 0.55)
        drw_v = (p_res_c + p_ovra_c) * ((p_e_v - p_e_rw_v) * (r_ok - r_err) + c_ask_v)
        q1_rw_v = q1_v - drw_v / gamma_v
        rows_q = []
        max_err = 0.0
        for q_v in range(16):
            ud_std = u_def_0_v - gamma_v * float(q_v)
            ud_rw = ud_std - drw_v
            ev_std = (
                p_res_c * max(u_clear, ud_std) + p_ovra_c * max(u_ovr, ud_std) + p_no_c * max(u_act_v, ud_std)
                - c_ask_v - max(u_act_v, ud_std)
            )
            ev_rw = (
                p_res_c * max(u_clear, ud_std) + p_ovra_c * max(u_ovr, ud_std) + p_no_c * max(u_act_v, ud_rw)
                - c_ask_v - max(u_act_v, ud_rw)
            )
            num_delta = float(ev_rw - ev_std)
            if float(q_v) <= q1_rw_v:
                ana_delta = (1.0 - p_no_c) * drw_v
                piece = "piece1_le_q1_rw"
            elif float(q_v) < q1_v:
                ana_delta = (1.0 - p_no_c) * gamma_v * (q1_v - float(q_v))
                piece = "piece2_between"
            else:
                ana_delta = 0.0
                piece = "piece3_ge_q1"
            err = abs(num_delta - ana_delta)
            max_err = max(max_err, err)
            assert err < 1e-9, f"Corollary 1 mismatch ({label}, q={q_v}): num={num_delta}, ana={ana_delta}"
            rows_q.append({
                "q": q_v,
                "piece": piece,
                "numeric_delta_evoi": round(num_delta, 6),
                "analytic_delta_evoi": round(ana_delta, 6),
                "abs_err": err,
            })
        return {
            "label": label,
            "q1_star": round(q1_v, 4),
            "q1_rework_star": round(q1_rw_v, 4),
            "delta_rework": round(drw_v, 4),
            "max_abs_err": max_err,
            "delta_at_q0": rows_q[0]["analytic_delta_evoi"],
            "pieces_present": sorted({r["piece"] for r in rows_q}),
            "rows": rows_q,
        }

    cor1_full_domain = {
        "negative_q1_rw": _cor1_full_domain_check("v1-Clean Calibrated (Q1*,rw < 0)", u_act, p_e, gamma, c_ask, c_def),
        "positive_q1_rw": _cor1_full_domain_check("All-Three-Pieces Regime (0 < Q1*,rw < Q1*)", 0.35 * r_ok + 0.65 * r_err, 0.75, 0.85, 0.20, 0.0),
    }

    return {
        "q1_star": round(q1_star, 3),
        "q2_star": round(q2_star, 3),
        "q1_rework_star": round(q1_rw, 3),
        "delta_rework": round(delta_rw, 3),
        "corollary_1_full_domain": cor1_full_domain,
        "q_grid": [round(float(x), 3) for x in q_grid],
        "curves_3outcome": curves,
        "q_int": q_int,
        "evoi_cal_std": evoi_std_int,
        "evoi_cal_rework": evoi_rw_int,
        "mc_mean_int": mc_mean_int,
        "mc_se_int": mc_se_int,
    }


def verify_theorem_2(
    glm_override: Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]] = (None, None),
    q8_override: Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]] = (None, None),
) -> Dict[str, Any]:
    """Verify Theorem 2 miscalibration bound & Finite-Sample EB scaling on cached GLM-4.5-Air and Qwen3-8B."""
    if glm_override[0] is not None and glm_override[1] is not None and q8_override[0] is not None and q8_override[1] is not None:
        glm_all = glm_override[0] + glm_override[1]
        qwen8b_all = q8_override[0] + q8_override[1]
    else:
        from benchmark import build_cscw_benchmark, build_cscw_expansion_batch
        from controller import probe_dataset
        cal_full, test_180 = build_cscw_benchmark(n_cal_per_quad=15, n_test_per_quad=45, seed=2027)
        test_ext = build_cscw_expansion_batch(n_per_quad=45, seed=2028, idx_offset=240)
        all_items = cal_full + test_180 + test_ext
        glm_all = probe_dataset(all_items, "zai-org/GLM-4.5-Air", dry_run=False, workers=1)
        qwen8b_all = probe_dataset(all_items, "Qwen/Qwen3-8B", dry_run=False, workers=1)

    # Exact Oracle parameter estimates on full N=420 for GLM to measure empirical eps_p and eps_pi
    by_q = defaultdict(list)
    for r in glm_all:
        by_q[r["item"]["quadrant"]].append(r)

    n_cal_grid = [32, 60, 100, 140, 180, 240]
    k_grid = [2.0, 5.0, 10.0]

    # Constant-size N_test=180 per repetition; truth_calib fitted on disjoint test_s ONLY (zero sample overlap)
    glm_curves: Dict[str, List[Dict[str, Any]]] = {}
    for k_val in k_grid:
        rows = []
        for n_cal in n_cal_grid:
            u_cap2, u_sev, eps_p_list, eps_pi_list, gap_list = [], [], [], [], []
            for rep in range(15):
                rr_split = random.Random(3000 + rep * 17)
                test_s, cal_pool = [], []
                for qk in sorted(by_q.keys()):
                    bkt = list(by_q[qk])
                    rr_split.shuffle(bkt)
                    n_t = 45 if qk in ("Q1_clear_easy", "Q2_underspec_easy", "Q3_clear_hard") else (22 if qk == "Q4_resolvable" else 23)
                    test_s.extend(bkt[:n_t])
                    cal_pool.extend(bkt[n_t:])
                rr_split.shuffle(test_s)

                rr_cal = random.Random(3000 + rep * 17 + n_cal)
                pool_by_q = defaultdict(list)
                for r in cal_pool:
                    pool_by_q[r["item"]["quadrant"]].append(r)
                cal_s = []
                per_q = max(4, n_cal // 4)
                for qk in sorted(pool_by_q.keys()):
                    bkt = list(pool_by_q[qk])
                    rr_cal.shuffle(bkt)
                    take = per_q if qk in ("Q1_clear_easy", "Q2_underspec_easy", "Q3_clear_hard") else (per_q // 2 if qk == "Q4_resolvable" else per_q - per_q // 2)
                    cal_s.extend(bkt[:take])

                eb = HeldOutCalibrator(cal_s, k=k_val, k_fine=k_val)
                truth_calib = HeldOutCalibrator(test_s, k=0.0, k_fine=0.0)

                # Measure calibration error across ALL populated fine buckets + post-ASK outcomes on disjoint test_s
                ep_cands = [
                    abs(eb.p_post_clear - truth_calib.p_post_clear),
                    abs(eb.p_post_ovr - truth_calib.p_post_ovr),
                ]
                for fk in truth_calib.p_act:
                    ep_cands.append(abs(eb.get_p_act(fk[0], fk[1], fk[2]) - truth_calib.p_act[fk]))
                ep_max = max(ep_cands)
                epi = max(
                    sum(abs(a - b) for a, b in zip(eb.get_post_ask_probs(True, pf), truth_calib.get_post_ask_probs(True, pf)))
                    for pf in (False, True)
                )
                eps_p_list.append(ep_max)
                eps_pi_list.append(epi)
                gap_list.append(20.0 * (2.0 * ep_max + epi))

                r_c2 = simulate_stream("Tri-VoI-L2D", test_s, eb, capacity=2, drain_interval=2, c_ask=1.5, seed=rep)
                r_sv = simulate_stream("Tri-VoI-L2D", test_s, eb, capacity=1, drain_interval=3, c_ask=1.5, seed=rep)
                u_cap2.append(r_c2["mean_utility"])
                u_sev.append(r_sv["mean_utility"])

            rows.append({
                "n_cal": len(cal_s),
                "u_cap2_mean": round(float(np.mean(u_cap2)), 3),
                "u_cap2_std": round(float(np.std(u_cap2, ddof=1)), 3),
                "u_sev_mean": round(float(np.mean(u_sev)), 3),
                "u_sev_std": round(float(np.std(u_sev, ddof=1)), 3),
                "mean_eps_p": round(float(np.mean(eps_p_list)), 4),
                "mean_eps_pi": round(float(np.mean(eps_pi_list)), 4),
                "theo_bound_util": round(float(np.mean(gap_list)), 3),
            })
        glm_curves[f"k={int(k_val)}"] = rows

    # Qwen3-8B F1 floor summary
    q8_cal = qwen8b_all[:60]
    q8_test = qwen8b_all[60:]
    q8_eb = HeldOutCalibrator(q8_cal)
    q8_u_cap2 = float(np.mean([
        simulate_stream("Tri-VoI-L2D", q8_test, q8_eb, capacity=2, drain_interval=2, c_ask=1.5, seed=s)["mean_utility"]
        for s in range(5)
    ]))
    q8_u_sev = float(np.mean([
        simulate_stream("Tri-VoI-L2D", q8_test, q8_eb, capacity=1, drain_interval=3, c_ask=1.5, seed=s)["mean_utility"]
        for s in range(5)
    ]))
    return {
        "glm_curves": glm_curves,
        "qwen3_8b_boundary": {
            "u_cap2": round(q8_u_cap2, 3),
            "u_sev": round(q8_u_sev, 3),
        },
    }


def verify_theorem_3(
    v1_override: Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]] = (None, None),
) -> Dict[str, Any]:
    """Verify Foster-Lyapunov stability-region expansion and non-zero ASK latency tau_ask."""
    rng = random.Random(2027)
    # Discrete-event queue stability sweep
    # Shares: alpha_spec=0.50 (Q2=0.25, Q4=0.25), alpha_epist=0.25 (Q3), Q1=0.25; p_res_bar = 0.75
    alpha_spec = 0.50
    alpha_epist = 0.25
    p_res_bar = 0.75
    mu = 0.50  # service rate: 1 completion every 2 slots (Bernoulli(0.5) or periodic)

    lam_base_crit = mu / (alpha_spec + alpha_epist)           # 0.667
    lam_tri_crit = mu / (alpha_epist + (1.0 - p_res_bar) * alpha_spec)  # 1.333

    lam_grid = [0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.45]
    t_steps = 4000
    stability_rows = []
    for lam_tot in lam_grid:
        q_base_sum = 0.0
        q_tri_sum = 0.0
        n_seeds = 10
        for s in range(n_seeds):
            rr = random.Random(700 + s)
            qb, qt = 0, 0
            sum_b, sum_t = 0.0, 0.0
            for _ in range(t_steps):
                # Poisson arrivals per slot (scaled by lam_tot)
                # Knuth exact Poisson draw
                L = math.exp(-lam_tot)
                k_arr, p_acc = 0, 1.0
                while p_acc > L:
                    k_arr += 1
                    p_acc *= rr.random()
                arr_tot = k_arr - 1

                a_base_def = 0
                a_tri_def = 0
                for _i in range(arr_tot):
                    u = rr.random()
                    if u < alpha_epist:
                        a_base_def += 1
                        a_tri_def += 1
                    elif u < alpha_epist + alpha_spec:
                        a_base_def += 1
                        if rr.random() >= p_res_bar:
                            a_tri_def += 1
                srv_b = 1 if rr.random() < mu else 0
                srv_t = 1 if rr.random() < mu else 0
                qb = max(0, qb + a_base_def - srv_b)
                qt = max(0, qt + a_tri_def - srv_t)
                sum_b += qb
                sum_t += qt
            q_base_sum += sum_b / t_steps
            q_tri_sum += sum_t / t_steps

        # Theoretical Foster-Lyapunov bound B / eps when lam_tri_def < mu
        lam_tri_def = lam_tot * (alpha_epist + (1.0 - p_res_bar) * alpha_spec)
        if lam_tri_def < mu:
            eps = mu - lam_tri_def
            # E[(A-S)^2] = Var(A) + Var(S) + (lam_tri_def - mu)^2 = lam_tri_def + mu*(1-mu) + eps^2
            B_val = 0.5 * (lam_tri_def + mu * (1.0 - mu) + eps * eps)
            lyap_bound = round(B_val / eps, 2)
        else:
            lyap_bound = None
        stability_rows.append({
            "lambda_tot": lam_tot,
            "mean_q_base_l2d": round(q_base_sum / n_seeds, 2),
            "mean_q_tri_voi": round(q_tri_sum / n_seeds, 2),
            "lyapunov_bound": lyap_bound,
        })

    # Part B: Non-zero ASK response latency tau_ask in {0, 1, 2, 4, 8}
    r_ok, r_err = 10.0, -10.0
    gamma = 0.85
    c_ask, c_def = 1.5, 2.0
    p_e = 0.88
    p_res, p_ovra, p_no = 0.50, 0.40, 0.10
    p_act, p_clear, p_ovr = 0.45, 0.90, 0.35
    u_act = p_act * r_ok + (1 - p_act) * r_err
    u_clear = p_clear * r_ok + (1 - p_clear) * r_err
    u_ovr = p_ovr * r_ok + (1 - p_ovr) * r_err
    q0 = 2.0
    u_def_q0 = p_e * r_ok + (1 - p_e) * r_err - c_def - gamma * q0
    evoi0 = (
        p_res * max(u_clear, u_def_q0)
        + p_ovra * max(u_ovr, u_def_q0)
        + p_no * max(u_act, u_def_q0)
        - c_ask
        - max(u_act, u_def_q0)
    )
    delta_bar = 0.35
    beta_wait = 0.25
    tau_max_theo = evoi0 / ((1.0 - p_res) * gamma * delta_bar + beta_wait)

    tau_grid = [0, 1, 2, 4, 6, 8]
    latency_rows = []
    for tau in tau_grid:
        # Simulated random queue drift during tau slots: Q_{t+tau} = max(0, q0 + sum_{i=1}^tau (A_i - S_i)) with mean +delta_bar*tau
        evoi_mc_vals = []
        for s in range(2000):
            rr = random.Random(9000 + tau * 100 + s)
            q_fut = q0
            for _ in range(tau):
                arr = 1 if rr.random() < 0.70 else 0
                srv = 1 if rr.random() < 0.35 else 0
                q_fut = max(0.0, q_fut + arr - srv)
            u_def_f = p_e * r_ok + (1 - p_e) * r_err - c_def - gamma * q_fut
            u_ask_f = (
                p_res * max(u_clear, u_def_f)
                + p_ovra * max(u_ovr, u_def_f)
                + p_no * max(u_act, u_def_f)
                - c_ask
                - beta_wait * tau
            )
            evoi_mc_vals.append(u_ask_f - max(u_act, u_def_q0))
        evoi_theo_r1 = evoi0 - ((1.0 - p_res) * gamma * delta_bar + beta_wait) * tau
        latency_rows.append({
            "tau_ask": tau,
            "evoi_mc": round(float(np.mean(evoi_mc_vals)), 3),
            "evoi_theo_r1": round(evoi_theo_r1, 3),
        })

    # Empirical simulate_stream queue-backlog & accuracy sweep across mu in {2.0, 1.0, 0.5, 0.33}
    if v1_override[0] is not None and v1_override[1] is not None:
        q35_cal, q35_test = v1_override
    else:
        from benchmark import build_cscw_benchmark, build_cscw_expansion_batch
        from controller import probe_dataset
        cal_v1, test_v1a = build_cscw_benchmark(15, 45, 2027)
        test_v1 = test_v1a + build_cscw_expansion_batch(45, 2028, 240)
        q35_cal = probe_dataset(cal_v1, "Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1)
        q35_test = probe_dataset(test_v1, "Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1)
    q35_eb = HeldOutCalibrator(q35_cal)
    stream_mu_rows = []
    for mu_lbl, cap, di in [("2.00", 2, 1), ("1.00", 2, 2), ("0.50", 1, 2), ("0.33", 1, 3)]:
        r_l2d = [simulate_stream("Congested-L2D-Only", q35_test, q35_eb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s) for s in range(5)]
        r_tri = [simulate_stream("Tri-VoI-L2D", q35_test, q35_eb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s) for s in range(5)]
        r_mdp = [simulate_stream("Tri-VoI-MDP (Deploy-Self)", q35_test, q35_eb, capacity=cap, drain_interval=di, c_ask=1.5, seed=s) for s in range(5)]
        stream_mu_rows.append({
            "mu": mu_lbl,
            "l2d_mean_q": round(float(np.mean([r["mean_queue_len"] for r in r_l2d])), 2),
            "l2d_acc_pct": round(float(np.mean([r["acc_pct"] for r in r_l2d])), 2),
            "l2d_util": round(float(np.mean([r["mean_utility"] for r in r_l2d])), 3),
            "tri_mean_q": round(float(np.mean([r["mean_queue_len"] for r in r_tri])), 2),
            "tri_acc_pct": round(float(np.mean([r["acc_pct"] for r in r_tri])), 2),
            "tri_util": round(float(np.mean([r["mean_utility"] for r in r_tri])), 3),
            "mdp_mean_q": round(float(np.mean([r["mean_queue_len"] for r in r_mdp])), 2),
            "mdp_acc_pct": round(float(np.mean([r["acc_pct"] for r in r_mdp])), 2),
            "mdp_util": round(float(np.mean([r["mean_utility"] for r in r_mdp])), 3),
        })

    return {
        "lam_base_crit": round(lam_base_crit, 3),
        "lam_tri_crit": round(lam_tri_crit, 3),
        "stability_rows": stability_rows,
        "stream_mu_rows": stream_mu_rows,
        "tau_max_theo": round(tau_max_theo, 2),
        "latency_rows": latency_rows,
    }


def _independent_exact_single_pool_dp(
    omega_4: Tuple[float, float, float, float],
    calibrator: HeldOutCalibrator,
    p_e: float,
    capacity: int,
    drain_interval: int,
    gamma: float,
    c_ask: float,
    c_def: float,
    r_ok: float,
    r_err: float,
    horizon: int,
    q_max: int = 80,
) -> np.ndarray:
    """Standalone NumPy reference single-pool periodic-drain Bellman DP (independent of controller.py)."""
    di = max(1, int(drain_interval))
    cap = max(0, int(capacity))
    qm = int(q_max)
    s_w = float(sum(omega_4))
    probs = np.array([float(w) / s_w for w in omega_4], dtype=float) if s_w > 0.0 else np.full(4, 0.25)
    buckets = ((False, False), (False, True), (True, False), (True, True))

    u_def0 = p_e * r_ok + (1.0 - p_e) * r_err - c_def
    u_act = np.empty((4, 1), dtype=float)
    u_clr = np.empty((4, 1), dtype=float)
    u_ovr = np.empty((4, 1), dtype=float)
    u_ni = np.empty((4, 1), dtype=float)
    pr = np.empty((4, 1), dtype=float)
    po = np.empty((4, 1), dtype=float)
    pn = np.empty((4, 1), dtype=float)
    for idx_b, (om, op) in enumerate(buckets):
        pa = calibrator.coarse_p_act.get((om, op), 0.85 if (not om and not op) else 0.50)
        p1, p2, p3 = calibrator.get_post_ask_probs_self(om, op)
        pc = calibrator.get_p_post_clear_self(op)
        pov = calibrator.get_p_post_ovr_self(op)
        pni = calibrator.p_post_no_info_self
        ua = pa * r_ok + (1.0 - pa) * r_err
        u_act[idx_b, 0] = ua
        u_clr[idx_b, 0] = pc * r_ok + (1.0 - pc) * r_err
        u_ovr[idx_b, 0] = pov * r_ok + (1.0 - pov) * r_err
        u_ni[idx_b, 0] = (pni * r_ok + (1.0 - pni) * r_err) if om else ua
        pr[idx_b, 0], po[idx_b, 0], pn[idx_b, 0] = p1, p2, p3
    is_ask = np.array([[False], [False], [True], [True]])

    V_next = np.zeros((di, qm + 1), dtype=float)
    q_pre_arr = np.arange(qm + 1)
    q_drain = np.maximum(0, q_pre_arr - cap) if cap > 0 else q_pre_arr
    q_idx_arr = [q_drain if ph == 0 else q_pre_arr for ph in range(di)]
    q_push_arr = [np.minimum(qm, q_i + 1) for q_i in q_idx_arr]
    gq_arr = [gamma * q_i for q_i in q_idx_arr]

    for _ in range(horizon):
        V_cur = np.empty((di, qm + 1), dtype=float)
        for ph in range(di):
            nxt = (ph + 1) % di
            vn = V_next[nxt]
            v_stay = vn[q_idx_arr[ph]][None, :]
            u_def_eff = (u_def0 - gq_arr[ph] + vn[q_push_arr[ph]])[None, :]
            val_na = np.maximum(u_act + v_stay, u_def_eff)
            val_ask = (
                pr * np.maximum(u_clr + v_stay, u_def_eff)
                + po * np.maximum(u_ovr + v_stay, u_def_eff)
                + pn * np.maximum(u_ni + v_stay, u_def_eff)
                - c_ask
            )
            V_cur[ph] = probs @ np.where(is_ask, np.maximum(val_na, val_ask), val_na)
        V_next = V_cur
    return V_next


def _exact_dp_action_at_state(
    rec: Dict[str, Any],
    calib: HeldOutCalibrator,
    p_e: float,
    q_m: int,
    shadow: float,
    gamma: float,
    c_ask: float,
    c_def: float,
    r_ok: float,
    r_err: float,
) -> str:
    obs_m = bool(rec["obs_missing"])
    obs_p = bool(rec["obs_pot_ovr"])
    has_cq = bool(str(rec.get("clarify_q", "")).strip())
    pa = calib.coarse_p_act.get((obs_m, obs_p), 0.85 if (not obs_m and not obs_p) else 0.50)
    pr, po, pn = calib.get_post_ask_probs_self(obs_m, obs_p)
    pc = calib.get_p_post_clear_self(obs_p)
    pov = calib.get_p_post_ovr_self(obs_p)
    pni = calib.p_post_no_info_self
    u_act = pa * r_ok + (1.0 - pa) * r_err
    u_clr = pc * r_ok + (1.0 - pc) * r_err
    u_ovr = pov * r_ok + (1.0 - pov) * r_err
    u_ni = (pni * r_ok + (1.0 - pni) * r_err) if obs_m else u_act
    u_def = p_e * r_ok + (1.0 - p_e) * r_err - c_def - (gamma * q_m + shadow)
    if obs_m and has_cq:
        u_ask = pr * max(u_clr, u_def) + po * max(u_ovr, u_def) + pn * max(u_ni, u_def) - c_ask
    else:
        u_ask = -1e9
    if u_ask > max(u_act, u_def):
        return "ASK"
    return "DEFER" if u_def > u_act else "ACT"


def _independent_exact_two_pool_joint_dp(
    omega_4: Tuple[float, float, float, float],
    calib: HeldOutCalibrator,
    p_s: float,
    p_j: float,
    cap_s: int,
    cap_j: int,
    di: int,
    gamma: float,
    c_ask: float,
    cost_s: float,
    cost_j: float,
    r_ok: float,
    r_err: float,
    horizon: int,
    q_max: int = 10,
) -> Dict[str, Any]:
    """Standalone exact 2D joint-queue DP for (q_Senior, q_Junior) in [0..q_max]^2 vs marginal per-pool DP evaluation."""
    from controller import DiscountedBetaTracker
    s_w = float(sum(omega_4))
    probs = [float(w) / s_w for w in omega_4] if s_w > 0.0 else [0.25, 0.25, 0.25, 0.25]
    buckets = ((False, False), (False, True), (True, False), (True, True))

    u_s0 = p_s * r_ok + (1.0 - p_s) * r_err - cost_s
    u_j0 = p_j * r_ok + (1.0 - p_j) * r_err - cost_j
    u_acts, tri, u_clrs, u_ovrs, u_nis = [], [], [], [], []
    for om, op in buckets:
        pa = calib.coarse_p_act.get((om, op), 0.85 if (not om and not op) else 0.50)
        ua = pa * r_ok + (1.0 - pa) * r_err
        u_acts.append(ua)
        tri.append(calib.get_post_ask_probs_self(om, op))
        u_clrs.append(calib.get_p_post_clear_self(op) * r_ok + (1.0 - calib.get_p_post_clear_self(op)) * r_err)
        pov = calib.get_p_post_ovr_self(op)
        u_ovrs.append(pov * r_ok + (1.0 - pov) * r_err)
        u_nis.append((calib.p_post_no_info_self * r_ok + (1.0 - calib.p_post_no_info_self) * r_err) if om else ua)

    qs_pre = np.arange(q_max + 1)[:, None]
    qj_pre = np.arange(q_max + 1)[None, :]
    qs_d0 = np.maximum(0, qs_pre - cap_s)
    qj_d0 = np.maximum(0, qj_pre - cap_j)

    # 1. Marginal independent per-pool DPs (H=horizon, q_max=q_max)
    V_marg_s = [np.zeros((di, q_max + 1), dtype=float)]
    V_marg_j = [np.zeros((di, q_max + 1), dtype=float)]
    # Build all horizons 1..horizon cleanly via step-by-step independent solver
    vs_cur = np.zeros((di, q_max + 1), dtype=float)
    vj_cur = np.zeros((di, q_max + 1), dtype=float)
    for h_step in range(1, horizon + 1):
        V_marg_s.append(_independent_exact_single_pool_dp(omega_4, calib, p_s, cap_s, di, gamma, c_ask, cost_s, r_ok, r_err, h_step, q_max=q_max))
        V_marg_j.append(_independent_exact_single_pool_dp(omega_4, calib, p_j, cap_j, di, gamma, c_ask, cost_j, r_ok, r_err, h_step, q_max=q_max))

    # 2. Exact 2D Joint DP + exact 2D evaluation of Marginal policy
    Vj_opt = np.zeros((di, q_max + 1, q_max + 1), dtype=float)
    Vj_marg_eval = np.zeros((di, q_max + 1, q_max + 1), dtype=float)

    for rem in range(horizon):
        rem_after = rem  # V_next corresponds to remaining steps `rem`
        Vj_opt_cur = np.zeros_like(Vj_opt)
        Vj_me_cur = np.zeros_like(Vj_marg_eval)
        for ph in range(di):
            nxt = (ph + 1) % di
            qs = np.broadcast_to(qs_d0 if ph == 0 else qs_pre, (q_max + 1, q_max + 1))
            qj = np.broadcast_to(qj_d0 if ph == 0 else qj_pre, (q_max + 1, q_max + 1))
            qs_p = np.minimum(q_max, qs + 1)
            qj_p = np.minimum(q_max, qj + 1)

            v_stay = Vj_opt[nxt, qs, qj]
            v_ps = Vj_opt[nxt, qs_p, qj]
            v_pj = Vj_opt[nxt, qs, qj_p]
            u_def_s_opt = u_s0 - gamma * qs + v_ps
            u_def_j_opt = u_j0 - gamma * qj + v_pj
            u_def_best_opt = np.maximum(u_def_s_opt, u_def_j_opt)

            # Marginal policy action selection at (rem_after, nxt, qs, qj)
            dv_s = np.maximum(0.0, V_marg_s[rem_after][nxt, qs] - V_marg_s[rem_after][nxt, qs_p])
            dv_j = np.maximum(0.0, V_marg_j[rem_after][nxt, qj] - V_marg_j[rem_after][nxt, qj_p])
            um_s = u_s0 - gamma * qs - dv_s
            um_j = u_j0 - gamma * qj - dv_j
            choose_s = um_s >= um_j
            um_def = np.maximum(um_s, um_j)

            vm_stay = Vj_marg_eval[nxt, qs, qj]
            vm_def_chosen = np.where(choose_s, u_s0 - gamma * qs + Vj_marg_eval[nxt, qs_p, qj], u_j0 - gamma * qj + Vj_marg_eval[nxt, qs, qj_p])

            tot_opt = np.zeros((q_max + 1, q_max + 1), dtype=float)
            tot_me = np.zeros((q_max + 1, q_max + 1), dtype=float)
            for idx_b, (om, _) in enumerate(buckets):
                wb = probs[idx_b]
                ua = u_acts[idx_b]
                # Exact 2D joint DP
                best_opt = np.maximum(ua + v_stay, u_def_best_opt)
                if om:
                    pr, po, pn = tri[idx_b]
                    v_ask_opt = (
                        pr * np.maximum(u_clrs[idx_b] + v_stay, u_def_best_opt)
                        + po * np.maximum(u_ovrs[idx_b] + v_stay, u_def_best_opt)
                        + pn * np.maximum(u_nis[idx_b] + v_stay, u_def_best_opt)
                        - c_ask
                    )
                    best_opt = np.maximum(best_opt, v_ask_opt)
                tot_opt += wb * best_opt

                # Exact 2D evaluation of marginal policy
                if om:
                    pr, po, pn = tri[idx_b]
                    um_ask = (
                        pr * np.maximum(u_clrs[idx_b], um_def)
                        + po * np.maximum(u_ovrs[idx_b], um_def)
                        + pn * np.maximum(u_nis[idx_b], um_def)
                        - c_ask
                    )
                    do_ask = um_ask > np.maximum(ua, um_def)
                    do_s2_c = um_def > u_clrs[idx_b]
                    do_s2_o = um_def > u_ovrs[idx_b]
                    do_s2_n = um_def > u_nis[idx_b]
                    v_ask_me = (
                        pr * np.where(do_s2_c, vm_def_chosen, u_clrs[idx_b] + vm_stay)
                        + po * np.where(do_s2_o, vm_def_chosen, u_ovrs[idx_b] + vm_stay)
                        + pn * np.where(do_s2_n, vm_def_chosen, u_nis[idx_b] + vm_stay)
                        - c_ask
                    )
                    do_def_pre = um_def > ua
                    v_noask_me = np.where(do_def_pre, vm_def_chosen, ua + vm_stay)
                    tot_me += wb * np.where(do_ask, v_ask_me, v_noask_me)
                else:
                    do_def_pre = um_def > ua
                    tot_me += wb * np.where(do_def_pre, vm_def_chosen, ua + vm_stay)

            Vj_opt_cur[ph] = tot_opt
            Vj_me_cur[ph] = tot_me
        Vj_opt = Vj_opt_cur
        Vj_marg_eval = Vj_me_cur

    # Action agreement & shadow price MAE over operating region (qs, qj) in [0..5]^2 at ph=1
    agree_cnt, tot_act_pts = 0, 0
    sh_err_s, sh_err_j = [], []
    ph_check = 1 % di
    for qsv in range(6):
        for qjv in range(6):
            dv_sj = max(0.0, float(Vj_opt[ph_check, qsv, qjv] - Vj_opt[ph_check, qsv + 1, qjv]))
            dv_jj = max(0.0, float(Vj_opt[ph_check, qsv, qjv] - Vj_opt[ph_check, qsv, qjv + 1]))
            dv_sm = max(0.0, float(V_marg_s[horizon - 1][ph_check, qsv] - V_marg_s[horizon - 1][ph_check, qsv + 1]))
            dv_jm = max(0.0, float(V_marg_j[horizon - 1][ph_check, qjv] - V_marg_j[horizon - 1][ph_check, qjv + 1]))
            sh_err_s.append(abs(dv_sj - dv_sm))
            sh_err_j.append(abs(dv_jj - dv_jm))
            uds_j, udj_j = u_s0 - gamma * qsv - dv_sj, u_j0 - gamma * qjv - dv_jj
            uds_m, udj_m = u_s0 - gamma * qsv - dv_sm, u_j0 - gamma * qjv - dv_jm
            ud_best_j = max(uds_j, udj_j)
            ud_best_m = max(uds_m, udj_m)
            for idx_b, (om, _) in enumerate(buckets):
                ua = u_acts[idx_b]
                pr, po, pn = tri[idx_b]
                if om:
                    aj = "ASK" if (pr * max(u_clrs[idx_b], ud_best_j) + po * max(u_ovrs[idx_b], ud_best_j) + pn * max(u_nis[idx_b], ud_best_j) - c_ask) > max(ua, ud_best_j) else ("DEF_S" if uds_j >= udj_j and ud_best_j > ua else ("DEF_J" if ud_best_j > ua else "ACT"))
                    am = "ASK" if (pr * max(u_clrs[idx_b], ud_best_m) + po * max(u_ovrs[idx_b], ud_best_m) + pn * max(u_nis[idx_b], ud_best_m) - c_ask) > max(ua, ud_best_m) else ("DEF_S" if uds_m >= udj_m and ud_best_m > ua else ("DEF_J" if ud_best_m > ua else "ACT"))
                else:
                    aj = "DEF_S" if uds_j >= udj_j and ud_best_j > ua else ("DEF_J" if ud_best_j > ua else "ACT")
                    am = "DEF_S" if uds_m >= udj_m and ud_best_m > ua else ("DEF_J" if ud_best_m > ua else "ACT")
                tot_act_pts += 1
                if aj == am:
                    agree_cnt += 1

    grid_gaps = (Vj_opt[1 % di, :6, :6] - Vj_marg_eval[1 % di, :6, :6]).ravel()
    joint_v0 = float(Vj_opt[0, 0, 0])
    marg_v0 = float(Vj_marg_eval[0, 0, 0])
    return {
        "horizon": horizon,
        "q_max": q_max,
        "caps": {"Senior": cap_s, "Junior": cap_j},
        "costs": {"Senior": cost_s, "Junior": cost_j},
        "p_e": {"Senior": round(p_s, 4), "Junior": round(p_j, 4)},
        "joint_opt_V0": round(joint_v0, 4),
        "marginal_policy_V0": round(marg_v0, 4),
        "total_value_gap": round(joint_v0 - marg_v0, 4),
        "per_step_value_gap": round((joint_v0 - marg_v0) / max(1, horizon), 5),
        "mean_grid_V_gap_q0_5": round(float(np.mean(grid_gaps)), 4),
        "max_grid_V_gap_q0_5": round(float(np.max(grid_gaps)), 4),
        "action_agreement_pct_grid": round(100.0 * agree_cnt / max(1, tot_act_pts), 2),
        "shadow_price_mean_abs_err_senior": round(float(np.mean(sh_err_s)), 4),
        "shadow_price_mean_abs_err_junior": round(float(np.mean(sh_err_j)), 4),
    }


def _audit_online_vs_exact_stream(
    test_p: List[Dict[str, Any]],
    calib: HeldOutCalibrator,
    *,
    cap: int,
    di: int,
    c_ask: float = 1.5,
    c_def: float = 2.0,
    gamma: float = 0.85,
    r_ok: float = 10.0,
    r_err: float = -10.0,
) -> Dict[str, Any]:
    """Compare online (q_max=22, H=25, lazy cache) vs uncached exact (q_max=80, full remaining H) on real v1-Clean stream."""
    from controller import DiscountedBetaTracker
    n = len(test_p)
    online_ref = simulate_stream("Tri-VoI-MDP (Deploy-Self)", test_p, calib, capacity=cap, drain_interval=di, drift_mode="sudden", c_ask=c_ask, c_defer_base=c_def, seed=0)

    # Exact closed-loop rollout with independent uncached exact DP across 5 seeds
    exact_utils = []
    visitation_sh_errs = []
    visitation_agree = []
    max_visited_q = 0
    exact_solves = 0
    for s in range(5):
        rng = random.Random(5000 + s)
        q = 0
        tracker_e = DiscountedBetaTracker(alpha0=8.5, beta0=1.0, lam=0.92)
        omega_cnt = [1.0, 1.0, 1.0, 1.0]
        # Lazy online shadow tracker for same-state visitation comparison on seed=0
        last_pe_on, last_om_on, V_on_cached = None, None, None
        utils_s = []
        for t, rec in enumerate(test_p):
            if t % di == 0:
                q = max(0, q - cap)
            if t == 0 or s == 0:
                max_visited_q = max(max_visited_q, q)
            p_true = 0.60 if t >= (n // 2) else 0.92
            om = bool(rec["obs_missing"])
            op = bool(rec["obs_pot_ovr"])
            has_cq = bool(str(rec.get("clarify_q", "")).strip())
            b_idx = (2 if om else 0) + (1 if op else 0)
            omega_cnt[b_idx] += 1.0
            sw = sum(omega_cnt)
            omega_p = tuple(x / sw for x in omega_cnt)
            pe = tracker_e.mean()
            rem = n - 1 - t
            nph = (t + 1) % di

            if rem <= 0:
                sh_ex = 0.0
                sh_on = 0.0
            else:
                V_ex = _independent_exact_single_pool_dp(omega_p, calib, pe, cap, di, gamma, c_ask, c_def, r_ok, r_err, rem, q_max=80)
                exact_solves += 1
                sh_ex = float(max(0.0, V_ex[nph, q] - V_ex[nph, min(80, q + 1)]))
                if s == 0:
                    need_on = (
                        V_on_cached is None
                        or abs(pe - last_pe_on) > 0.015
                        or sum(abs(a - b) for a, b in zip(omega_p, last_om_on)) > 0.035
                    )
                    if need_on:
                        V_on_cached = solve_3action_mdp_shadow_prices(
                            omega_p, calib, pe, cap, di, gamma, c_ask, c_def, r_ok, r_err, 25,
                            q_max=22, horizon_cap=25, return_all_horizons=True, use_self_signal=True, policy_mode="tri_voi",
                        )
                        last_pe_on, last_om_on = pe, omega_p
                    vt_on = V_on_cached[min(25, rem)][nph]
                    idx0 = min(21, q)
                    sh_on = float(max(0.0, vt_on[idx0] - vt_on[idx0 + 1]))
                    visitation_sh_errs.append(abs(sh_on - sh_ex))
                    act_ex = _exact_dp_action_at_state(rec, calib, pe, q, sh_ex, gamma, c_ask, c_def, r_ok, r_err)
                    act_on = _exact_dp_action_at_state(rec, calib, pe, q, sh_on, gamma, c_ask, c_def, r_ok, r_err)
                    visitation_agree.append(1 if act_ex == act_on else 0)

            pa = calib.coarse_p_act.get((om, op), 0.85 if (not om and not op) else 0.50)
            pr, po, pn = calib.get_post_ask_probs_self(om, op)
            pc = calib.get_p_post_clear_self(op)
            pov = calib.get_p_post_ovr_self(op)
            pni = calib.p_post_no_info_self
            ua = pa * r_ok + (1.0 - pa) * r_err
            uc = pc * r_ok + (1.0 - pc) * r_err
            uo = pov * r_ok + (1.0 - pov) * r_err
            uni = (pni * r_ok + (1.0 - pni) * r_err) if om else ua
            udef = pe * r_ok + (1.0 - pe) * r_err - c_def - (gamma * q + sh_ex)
            u_ask = (pr * max(uc, udef) + po * max(uo, udef) + pn * max(uni, udef) - c_ask) if (om and has_cq) else -1e9
            asked, deferred, ans = False, False, rec["greedy_ans"]
            if u_ask > max(ua, udef):
                asked = True
                still_m = bool(rec["post_missing"]) if "post_missing" in rec else om
                pp = pni if still_m else (pov if rec["post_ovr_conf"] else pc)
                if udef > (pp * r_ok + (1.0 - pp) * r_err):
                    deferred = True
                else:
                    ans = rec["post_ans"]
            elif udef > ua:
                deferred = True
            su = (-c_ask if asked else 0.0)
            if deferred:
                su -= c_def + gamma * q
                q += 1
                ok = rng.random() < p_true
                tracker_e.update(ok)
            else:
                ok = (ans == rec["item"]["gold"])
            su += r_ok if ok else r_err
            utils_s.append(su)
        exact_utils.append(float(np.mean(utils_s)))

    online_utils = [
        simulate_stream("Tri-VoI-MDP (Deploy-Self)", test_p, calib, capacity=cap, drain_interval=di, drift_mode="sudden", c_ask=c_ask, c_defer_base=c_def, seed=s)["mean_utility"]
        for s in range(5)
    ]
    return {
        "regime": f"Cap={cap}/{di}",
        "online_mean_util": round(float(np.mean(online_utils)), 3),
        "exact_mean_util": round(float(np.mean(exact_utils)), 3),
        "util_diff_online_minus_exact": round(float(np.mean(online_utils) - np.mean(exact_utils)), 4),
        "mean_abs_shadow_err": round(float(np.mean(visitation_sh_errs)), 5),
        "p95_abs_shadow_err": round(float(np.percentile(visitation_sh_errs, 95)), 5),
        "max_abs_shadow_err": round(float(np.max(visitation_sh_errs)), 5),
        "same_state_action_agreement_pct": round(100.0 * float(np.mean(visitation_agree)), 2),
        "max_visited_q": int(max_visited_q),
        "online_dp_solves": int(online_ref["dp_solve_cnt"]),
        "exact_dp_solves_per_seed": int(exact_solves // 5),
    }


def verify_theorem_4(
    v1_override: Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]] = (None, None),
) -> Dict[str, Any]:
    """Verify Theorem 4: shadow-price bounds, independent exact DP cross-check, online approx & 2-pool joint audits."""
    if v1_override[0] is not None and v1_override[1] is not None:
        q35_cal, q35_test = v1_override
    else:
        from benchmark import build_cscw_benchmark, build_cscw_expansion_batch
        from controller import probe_dataset
        cal_v1, test_v1a = build_cscw_benchmark(n_cal_per_quad=15, n_test_per_quad=45, seed=2027)
        test_v1 = test_v1a + build_cscw_expansion_batch(n_per_quad=45, seed=2028, idx_offset=240)
        q35_cal = probe_dataset(cal_v1, "Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1)
        q35_test = probe_dataset(test_v1, "Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1)
    calib = HeldOutCalibrator(q35_cal)
    omega = (0.25, 0.25, 0.25, 0.25)
    gamma = 0.85
    p_e = 0.90
    cap, di = 2, 2
    r_ok, r_err, c_ask, c_def = 10.0, -10.0, 1.5, 2.0

    # Cross-check controller's solve_3action_mdp_shadow_prices vs independent NumPy DP on matched (q_max=80, H=25, use_self_signal=True)
    V_ctrl = solve_3action_mdp_shadow_prices(omega, calib, p_e, cap, di, gamma, c_ask, c_def, r_ok, r_err, 25, q_max=80, horizon_cap=25, use_self_signal=True)
    V_indep = _independent_exact_single_pool_dp(omega, calib, p_e, cap, di, gamma, c_ask, c_def, r_ok, r_err, 25, q_max=80)
    cross_check_err = float(np.max(np.abs(np.asarray(V_ctrl) - V_indep)))
    assert cross_check_err < 1e-9, f"Independent DP cross-check failed: max_abs_err={cross_check_err}"

    V25 = solve_3action_mdp_shadow_prices(omega, calib, p_e, cap, di, gamma, c_ask, c_def, r_ok, r_err, 25, q_max=70, horizon_cap=25)
    V100 = solve_3action_mdp_shadow_prices(omega, calib, p_e, cap, di, gamma, c_ask, c_def, r_ok, r_err, 100, q_max=70, horizon_cap=100)
    sh_ph1 = [round(V25[1][q] - V25[1][q + 1], 5) for q in range(69)]
    min_sh = float(min(sh_ph1))
    max_sh = float(max(sh_ph1))
    trunc_diff = float(max(abs((V25[1][q] - V25[1][q + 1]) - (V100[1][q] - V100[1][q + 1])) for q in range(8)))

    # Compute exact 4-branch abandonment threshold Q_max^defer + (h-1)*C
    u_def_post0 = p_e * r_ok + (1.0 - p_e) * r_err - c_def
    u_act_vals = [
        (calib.coarse_p_act.get((om, op), 0.85 if (not om and not op) else 0.50) * r_ok
         + (1.0 - calib.coarse_p_act.get((om, op), 0.85 if (not om and not op) else 0.50)) * r_err)
        for om in (False, True) for op in (False, True)
    ]
    u_clear_vals = [calib.get_p_post_clear(op) * r_ok + (1.0 - calib.get_p_post_clear(op)) * r_err for op in (False, True)]
    u_ovr_val = calib.p_post_ovr * r_ok + (1.0 - calib.p_post_ovr) * r_err
    u_ni_val = calib.p_post_no_info * r_ok + (1.0 - calib.p_post_no_info) * r_err
    u_min_self = min(u_act_vals + u_clear_vals + [u_ovr_val, u_ni_val])
    q_act_only = max(0.0, (u_def_post0 - min(u_act_vals)) / gamma)
    q_max_4branch = max(0.0, (u_def_post0 - u_min_self) / gamma)
    q_aband_test = int(math.ceil(q_max_4branch)) + 25 * cap + 2
    sh_high = float(V25[1][q_aband_test] - V25[1][q_aband_test + 1])
    assert abs(sh_high) < 1e-9, f"Expected exact zero shadow price above 4-branch threshold q={q_aband_test}, got {sh_high}"

    q_witness = int(math.floor(q_act_only)) + 1
    assert q_witness < q_max_4branch, f"Expected gap between u_act ({min(u_act_vals):.2f}) and u_min_self ({u_min_self:.2f})"
    V_wit = solve_3action_mdp_shadow_prices((0.0, 0.0, 0.5, 0.5), calib, p_e, 0, 1, gamma, 0.1, c_def, r_ok, r_err, 3, q_max=40, horizon_cap=10)
    sh_witness_gap = float(V_wit[0][q_witness] - V_wit[0][q_witness + 1])
    assert sh_witness_gap > 1e-4, f"Expected Stage-2 ovr_after shadow price > 0 in gap q={q_witness}, got {sh_witness_gap}"

    V_g0 = solve_3action_mdp_shadow_prices(omega, calib, p_e, cap, di, 0.0, c_ask, c_def, r_ok, r_err, 10, q_max=10, horizon_cap=10)
    gamma0_max_sh = float(max(abs(V_g0[1][q] - V_g0[1][q + 1]) for q in range(9)))
    assert gamma0_max_sh < 1e-9, f"gamma=0 shadow price non-zero: {gamma0_max_sh}"

    V4 = solve_3action_mdp_shadow_prices(omega, calib, p_e, cap, di, gamma, c_ask, c_def, r_ok, r_err, 4, q_max=20, horizon_cap=10)
    max_sh_4 = float(max(V4[1][q] - V4[1][q + 1] for q in range(19)))
    assert min_sh >= -1e-9, f"Negative shadow price: {min_sh}"
    assert max_sh_4 <= gamma * 4.0 + 1e-6, f"Coupling upper bound violated: {max_sh_4}"

    V_deg = solve_3action_mdp_shadow_prices(omega, calib, p_e, cap, di, gamma, c_ask, 100.0, r_ok, r_err, 10, q_max=10, horizon_cap=10)
    deg_max_sh = float(max(abs(V_deg[1][q] - V_deg[1][q + 1]) for q in range(9)))
    assert deg_max_sh < 1e-9, f"Degenerate zero-defer shadow price non-zero: {deg_max_sh}"

    online_audit = {
        "cross_check_max_abs_err": cross_check_err,
        "regimes": [
            _audit_online_vs_exact_stream(q35_test, calib, cap=2, di=2),
            _audit_online_vs_exact_stream(q35_test, calib, cap=1, di=3),
        ],
    }
    two_pool_undrifted = _independent_exact_two_pool_joint_dp(
        omega, calib, p_s=9.0 / 9.6, p_j=8.0 / 9.2, cap_s=1, cap_j=2, di=2,
        gamma=gamma, c_ask=c_ask, cost_s=3.5, cost_j=1.5, r_ok=r_ok, r_err=r_err, horizon=20, q_max=10,
    )
    two_pool_drifted = _independent_exact_two_pool_joint_dp(
        omega, calib, p_s=0.94, p_j=0.60, cap_s=1, cap_j=2, di=2,
        gamma=gamma, c_ask=c_ask, cost_s=3.5, cost_j=1.5, r_ok=r_ok, r_err=r_err, horizon=20, q_max=10,
    )
    two_pool_audit = {
        **two_pool_undrifted,
        "drifted_junior": two_pool_drifted,
    }

    return {
        "shadow_phase1_q0_to_q9": [round(x, 4) for x in sh_ph1[:10]],
        "subcap_phase1_q1": round(sh_ph1[1], 4),
        "degenerate_cdef100_max_shadow": round(deg_max_sh, 6),
        "gamma0_max_shadow": round(gamma0_max_sh, 6),
        "min_shadow": round(min_sh, 6),
        "max_shadow_h25": round(max_sh, 4),
        "max_shadow_h4": round(max_sh_4, 4),
        "coupling_bound_h4": round(gamma * 4.0, 4),
        "q_act_only_thresh": round(q_act_only, 3),
        "q_max_4branch_thresh": round(q_max_4branch, 3),
        "q_witness_between": q_witness,
        "witness_gap_shadow": round(sh_witness_gap, 4),
        "q_aband_4branch": q_aband_test,
        "high_q_aband_shadow": round(sh_high, 6),
        "horizon_25_vs_100_max_diff_q0_7": round(trunc_diff, 5),
        "theorem4_online_approx_audit": online_audit,
        "theorem4_two_pool_joint_vs_marginal": two_pool_audit,
    }


def verify_proposition_5(
    v1_override: Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]] = (None, None),
) -> Dict[str, Any]:
    """Verify Proposition 5: exact one-step regret decomposition Regret_CC and Delta_opt across (c_ask, Q)."""
    if v1_override[0] is not None:
        q35_cal = v1_override[0]
    else:
        from benchmark import build_cscw_benchmark
        from controller import probe_dataset
        cal_v1, _ = build_cscw_benchmark(n_cal_per_quad=15, n_test_per_quad=45, seed=2027)
        q35_cal = probe_dataset(cal_v1, "Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1)
    calib = HeldOutCalibrator(q35_cal)
    r_ok, r_err, gamma, p_e, c_def = 10.0, -10.0, 0.85, 0.90, 2.0
    u_def0 = p_e * r_ok + (1.0 - p_e) * r_err - c_def
    omega = (0.25, 0.25, 0.25, 0.25)

    p_act = calib.coarse_p_act.get((True, True), 0.35)
    p_res, p_ovra, p_no = calib.get_post_ask_probs(True, True)
    p_clear = calib.get_p_post_clear(True)
    p_ovr = calib.p_post_ovr
    p_ni = calib.p_post_no_info
    u_act = p_act * r_ok + (1.0 - p_act) * r_err
    u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err
    u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err
    u_no = p_ni * r_ok + (1.0 - p_ni) * r_err

    rows = []
    for c_ask in (0.5, 1.5, 3.0, 4.5):
        V25 = solve_3action_mdp_shadow_prices(omega, calib, p_e, 1, 3, gamma, c_ask, c_def, r_ok, r_err, 25, q_max=30, horizon_cap=25)
        for q in (0, 3, 7, 12):
            dv = max(0.0, V25[1][q] - V25[1][q + 1])
            u_def_eff = u_def0 - gamma * q - dv
            u_ask_dp = (
                p_res * max(u_clear, u_def_eff)
                + p_ovra * max(u_ovr, u_def_eff)
                + p_no * max(u_no, u_def_eff)
                - c_ask
            )
            u_ask_jg = p_res * u_clear + p_ovra * u_ovr + p_no * u_no - c_ask
            u_opt = max(u_act, u_def_eff, u_ask_dp)
            evoi_dp = u_ask_dp - max(u_act, u_def_eff)
            regret_cc = u_opt - u_ask_dp
            assert abs(regret_cc - max(0.0, -evoi_dp)) < 1e-9

            delta_opt = (
                p_res * max(0.0, u_def_eff - u_clear)
                + p_ovra * max(0.0, u_def_eff - u_ovr)
                + p_no * max(0.0, u_def_eff - u_no)
            )
            assert abs((u_ask_dp - u_ask_jg) - delta_opt) < 1e-9

            # JG+MDP choice: ASK iff obs_m and u_ask_jg > max(u_act, u_def_eff)
            jg_val = u_ask_jg if u_ask_jg > max(u_act, u_def_eff) else max(u_act, u_def_eff)
            regret_jg = u_opt - jg_val
            assert -1e-9 <= regret_jg <= delta_opt + 1e-9
            rows.append({
                "c_ask": c_ask,
                "q": q,
                "u_def_eff": round(u_def_eff, 3),
                "evoi_dp": round(evoi_dp, 3),
                "regret_cc": round(regret_cc, 3),
                "delta_opt": round(delta_opt, 3),
                "regret_jg": round(regret_jg, 3),
            })
    return {"bucket_true_true_rows": rows}


def verify_proposition_5b(audit_path: Optional[Path] = None) -> Dict[str, Any]:
    """Verify Proposition 5B analytical identity + empirical 8-cell congestion misdiagnosis predictions."""
    u_tp, u_fp = -8.0, 8.0
    p_e, r_ok, r_err, c_def, gamma = 0.76, 10.0, -10.0, 2.0, 0.85
    u_def0 = p_e * r_ok + (1.0 - p_e) * r_err - c_def
    max_abs_err = 0.0
    grid_rows = []
    for q in (0, 2, 5):
        for dv_starve in (0.0, 1.5, 3.0):
            u_def_real = u_def0 - gamma * q
            eta_star = (u_fp - (u_def_real - dv_starve)) / (u_fp - u_tp)
            for eta_ovr in (0.0, 0.25, 0.50, 0.75, 1.0):
                g_tp = (u_def_real - dv_starve) - u_tp
                l_fp = u_fp - (u_def_real - dv_starve)
                lhs = eta_ovr * g_tp - (1.0 - eta_ovr) * l_fp
                rhs = (u_def_real - dv_starve) - (eta_ovr * u_tp + (1.0 - eta_ovr) * u_fp)
                err = abs(lhs - rhs)
                max_abs_err = max(max_abs_err, err)
                assert err < 1e-9, f"Prop 5B identity mismatch: {lhs} vs {rhs}"
                if abs(eta_ovr - eta_star) > 1e-9:
                    assert (lhs < 0.0) == (eta_ovr < eta_star)
                grid_rows.append({
                    "q": q,
                    "dv_starve": dv_starve,
                    "eta_ovr": eta_ovr,
                    "eta_star": round(eta_star, 4),
                    "delta_net_s2": round(rhs, 4),
                })

    audit_path = audit_path or (BASE_DIR / "results" / "prop5_paradox_audit.json")
    emp_rows = []
    if audit_path.exists():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        for c in audit_data.get("focal_8_cells_attribution", []):
            p5b = c["prop5b"]
            emp_rows.append({
                "role": c["role"],
                "suite": c["suite"],
                "regime": c["regime"],
                "eta_ovr": p5b["eta_ovr"],
                "eta_star": p5b["eta_star"],
                "delta_mdp_vs_jg": c["delta_mdp_vs_jg"],
                "predicted_mdp_wins": p5b["prop5b_predicts_mdp_wins"],
                "actual_mdp_wins": p5b["actual_mdp_beats_jg"],
            })
    n_correct = sum(1 for r in emp_rows if r["predicted_mdp_wins"] == r["actual_mdp_wins"])
    return {
        "max_abs_err": max_abs_err,
        "analytical_grid": grid_rows,
        "empirical_8_cell_predictions": emp_rows,
        "empirical_sign_match": {"matched": n_correct, "total": len(emp_rows)},
    }


def plot_fig2(
    t1: Dict[str, Any],
    t2: Dict[str, Any],
    t3: Dict[str, Any],
    t4: Dict[str, Any],
    p5: Dict[str, Any],
    figs_dir: Path = FIGS_DIR,
) -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)

    # Panel (a): Theorem 1 + Corollary 1
    ax = axes[0, 0]
    q_int = t1["q_int"]
    ax.plot(q_int, t1["evoi_cal_std"], "o-", color="#0072B2", lw=1.8, ms=4, label="Standard Analytical EVOI")
    ax.errorbar(q_int, t1["mc_mean_int"], yerr=t1["mc_se_int"], fmt="s--", color="#009E73", ms=3.5, lw=1.3, capsize=2, label="200-Seed MC Rollout")
    ax.plot(q_int, t1["evoi_cal_rework"], "^-.", color="#D55E00", lw=1.6, ms=4, label="Rework-Aware $U_{defer}^{rework}$ (Cor. 1)")
    ax.axvline(t1["q1_star"], color="#0072B2", ls=":", lw=1.1, label=f"$Q_1^*={t1['q1_star']:.2f}$")
    ax.axvline(t1["q1_rework_star"], color="#D55E00", ls=":", lw=1.1, label=f"$Q_1^{{*,rw}}={t1['q1_rework_star']:.2f}$")
    ax.axvline(t1["q2_star"], color="#555555", ls="--", lw=1.0, label=f"$Q_2^*={t1['q2_star']:.2f}$")
    ax.axhline(0.0, color="#888888", lw=0.8)
    ax.set_title("(a) Thm 1 & Cor 1: 3-Regime EVOI & Rework Shift ($Q\\geq 0$)")
    ax.set_xlabel("Specialist Queue Backlog $Q$")
    ax.set_ylabel("EVOI(ASK; $Q$)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True)

    # Panel (b): Theorem 3 Capacity Expansion
    ax = axes[0, 1]
    lams = [r["lambda_tot"] for r in t3["stability_rows"]]
    qb = [min(r["mean_q_base_l2d"], 400.0) for r in t3["stability_rows"]]
    qt = [r["mean_q_tri_voi"] for r in t3["stability_rows"]]
    ax.plot(lams, qb, "s--", color="#D55E00", lw=1.6, ms=4, label="{ACT, DEFER} Backlog (capped 400)")
    ax.plot(lams, qt, "o-", color="#0072B2", lw=1.8, ms=4.5, label="2-Stage Clarification Backlog")
    lyap_x = [r["lambda_tot"] for r in t3["stability_rows"] if r["lyapunov_bound"] is not None]
    lyap_y = [r["lyapunov_bound"] for r in t3["stability_rows"] if r["lyapunov_bound"] is not None]
    ax.plot(lyap_x, lyap_y, "^:", color="#009E73", lw=1.4, label="Thm 3 Lyapunov Bound $B/\\varepsilon$")
    ax.axvline(t3["lam_base_crit"], color="#D55E00", ls=":", lw=1.0, label=f"$\\lambda_{{base}}^*={t3['lam_base_crit']:.2f}$")
    ax.axvline(t3["lam_tri_crit"], color="#0072B2", ls=":", lw=1.0, label=f"$\\lambda_{{Tri}}^*={t3['lam_tri_crit']:.2f}$ (2.0x)")
    ax.set_yscale("log")
    ax.set_title("(b) Thm 3: $\\Pi_{\\mathrm{acc}}$ Foster-Lyapunov Capacity Existence")
    ax.set_xlabel("Total Arrival Rate $\\lambda_{tot}$")
    ax.set_ylabel("Steady-State Mean Queue $\\mathbb{E}[Q]$ (log)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # Panel (c): Theorem 4 Periodic-Drain Bellman Shadow Prices
    ax = axes[1, 0]
    qs = list(range(len(t4["shadow_phase1_q0_to_q9"])))
    shs = t4["shadow_phase1_q0_to_q9"]
    ax.plot(qs, shs, "o-", color="#0072B2", lw=1.8, ms=5, label=r"Bellman Shadow Price $\Delta V_{25}(1, q)$")
    ax.scatter([1], [t4["subcap_phase1_q1"]], color="#D55E00", s=55, zorder=5, label=f"Sub-capacity $q=1 < C$: {t4['subcap_phase1_q1']:.3f} > 0")
    ax.axhline(0.0, color="#888888", lw=0.8)
    r_sev = t4["theorem4_online_approx_audit"]["regimes"][1]
    ax.annotate(
        f"$\\gamma=0 \\Rightarrow \\max|\\Delta V|={t4['gamma0_max_shadow']:.1e}$\n"
        f"4-branch $Q_{{max}}^{{defer}}={t4['q_max_4branch_thresh']:.2f}$\n"
        f"Online vs Exact (1/3): agree {r_sev['same_state_action_agreement_pct']:.1f}%",
        xy=(0.97, 0.94),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
    )
    ax.set_title("(c) Thm 4: Periodic-Drain Bellman Shadow Prices")
    ax.set_xlabel("Specialist Queue Length $q$")
    ax.set_ylabel(r"Shadow Price $\Delta V_{25}(1, q)$")
    ax.set_xticks(qs)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True)

    # Panel (d): Proposition 5 One-Step Regret Decomposition
    ax = axes[1, 1]
    rows_p5 = p5["bucket_true_true_rows"]
    for q_val, marker, ls in [(0, "o", "-"), (7, "s", "--")]:
        sub = sorted([r for r in rows_p5 if r["q"] == q_val], key=lambda x: x["c_ask"])
        cs = [r["c_ask"] for r in sub]
        rcc = [r["regret_cc"] for r in sub]
        rjg = [r["regret_jg"] for r in sub]
        ax.plot(cs, rcc, marker=marker, ls=ls, color="#D55E00", lw=1.7, ms=4.5, label=f"Regret Cascade ($Q={q_val}$)")
        ax.plot(cs, rjg, marker=marker, ls=ls, color="#009E73", lw=1.7, ms=4.5, label=f"Regret Joint-Greedy ($Q={q_val}$)")
    ax.axhline(0.0, color="#0072B2", lw=1.5, ls=":", label="Tri-VoI-MDP One-Step Regret (0.0)")
    ax.set_title("(d) Prop 5: Matched 2C-Self One-Step Regret")
    ax.set_xlabel("Clarification Cost $c_{\\mathrm{ask}}$")
    ax.set_ylabel("One-Step Decision Regret vs. EVOI DP")
    ax.set_xticks([0.5, 1.5, 3.0, 4.5])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True, ncol=2, fontsize=7.0)

    out_pdf = figs_dir / "fig2_theory_verification.pdf"
    out_png = figs_dir / "fig2_theory_verification.png"
    figs_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", metadata=_PDF_META)
    fig.savefig(out_png, bbox_inches="tight", metadata={"Software": "tri_voi_repro"})
    plt.close(fig)


def run_theory_package(
    *,
    results_dir: Optional[Path] = None,
    trajectories_override: Optional[Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]] = None,
    prop5_audit_json: Optional[Path] = None,
) -> Dict[str, Any]:
    out_results = results_dir or (BASE_DIR / "results")
    theory_dir = out_results / "theory"
    figs_dir = out_results / "figs"
    theory_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    v1_c, v1_t = trajectories_override.get("v1_clean", (None, None)) if trajectories_override else (None, None)
    glm_c, glm_t = trajectories_override.get("v1_glm", (None, None)) if trajectories_override else (None, None)
    q8_c, q8_t = trajectories_override.get("v1_q8b", (None, None)) if trajectories_override else (None, None)

    t1 = verify_theorem_1_and_corollary_1(cal_p_override=v1_c, test_p_override=v1_t)
    t2 = verify_theorem_2(glm_override=(glm_c, glm_t), q8_override=(q8_c, q8_t))
    t3 = verify_theorem_3(v1_override=(v1_c, v1_t))
    t4 = verify_theorem_4(v1_override=(v1_c, v1_t))
    p5 = verify_proposition_5(v1_override=(v1_c, v1_t))
    p5b = verify_proposition_5b(audit_path=prop5_audit_json or (out_results / "prop5_paradox_audit.json"))
    plot_fig2(t1, t2, t3, t4, p5, figs_dir=figs_dir)

    payload = {
        "theorem_1": t1,
        "theorem_2": t2,
        "theorem_3": t3,
        "theorem_4": t4,
        "proposition_5": p5,
        "proposition_5b_congestion_misdiagnosis": p5b,
    }
    (theory_dir / "theory_verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cor_neg = t1["corollary_1_full_domain"]["negative_q1_rw"]
    cor_pos = t1["corollary_1_full_domain"]["positive_q1_rw"]
    oa = t4["theorem4_online_approx_audit"]
    tp = t4["theorem4_two_pool_joint_vs_marginal"]

    lines = [
        "# Offline Verification Report: IJCAI 2027 Tri-VoI-MDP Theoretical Package (Theorems 1–4 & Propositions 5–5B)",
        "",
        "## Theorem 1 & Corollary 1 (3-Outcome Three-Regime EVOI + Full-Domain Rework Shift $Q \\ge 0$)",
        f"- Boundaries ($p_e=0.75$): $Q_1^* = {t1['q1_star']}$, $Q_2^* = {t1['q2_star']}$, Rework $Q_1^{{*,rw}} = {t1['q1_rework_star']}$ ($\\Delta_{{rw}} = {t1['delta_rework']}$).",
        f"- **Corollary 1 Regime A ($Q_1^{{*,rw}}={cor_neg['q1_rework_star']:.3f} < 0$)**: Pieces `{cor_neg['pieces_present']}`, $\\Delta\\text{{EVOI}}(0)={cor_neg['delta_at_q0']:.4f} > 0$, max err across $Q\\in[0..15]$ = `{cor_neg['max_abs_err']:.2e}`.",
        f"- **Corollary 1 Regime B ($Q_1^{{*,rw}}={cor_pos['q1_rework_star']:.3f} > 0, Q_1^*={cor_pos['q1_star']:.3f}$)**: Pieces `{cor_pos['pieces_present']}`, max err across $Q\\in[0..15]$ = `{cor_pos['max_abs_err']:.2e}`.",
    ]
    for lbl, c in t1["curves_3outcome"].items():
        lines.append(
            f"- **{lbl}**: R1 slope `{c['emp_slope_r1']}` (theo `{c['theo_slope_r1']}`), "
            f"R2 slope `{c['emp_slope_r2']}` (theo `{c['theo_slope_r2']}`), "
            f"R3 slope `{c['emp_slope_r3']}` (theo `{c['theo_slope_r3']}`)"
        )
    lines.extend([
        "",
        "## Theorem 2 & Corollary 2 (GLM-4.5-Air Shrinkage & Miscalibration Bound)",
    ])
    for klbl, rows in t2["glm_curves"].items():
        r60 = rows[1]
        r240 = rows[-1]
        lines.append(
            f"- **{klbl}** (fixed $N_{{test}}=180$): `n_cal={r60['n_cal']}` Cap=1/3 `{r60['u_sev_mean']}±{r60['u_sev_std']}` ($\\epsilon_p={r60['mean_eps_p']}, \\epsilon_\\pi={r60['mean_eps_pi']}$) "
            f"-> `n_cal={r240['n_cal']}` Cap=1/3 `{r240['u_sev_mean']}±{r240['u_sev_std']}` ($\\epsilon_p={r240['mean_eps_p']}, \\epsilon_\\pi={r240['mean_eps_pi']}$)"
        )
    lines.append(f"- **Qwen3-8B F1 Floor Boundary**: Cap=2 `{t2['qwen3_8b_boundary']['u_cap2']}`, Cap=1/3 `{t2['qwen3_8b_boundary']['u_sev']}`.")
    lines.extend([
        "",
        "## Theorem 3 (Foster-Lyapunov Stability Expansion Inside $\\Pi_{\\mathrm{acc}}$ & Non-Zero ASK Latency)",
        f"- Stability Thresholds ($\\mu=0.50$): `{{ACT, DEFER}}` $\\lambda_{{base}}^* = {t3['lam_base_crit']}$ vs `Tri-VoI-L2D` $\\lambda_{{Tri}}^* = {t3['lam_tri_crit']}$ (2.0x capacity expansion).",
        f"- Latency Tolerance ($q_0=2$, $\\bar{{\\delta}}=0.35$, $\\beta_{{wait}}=0.25$): Closed-form $\\tau_{{ask}}^{{\\max}} = {t3['tau_max_theo']}$ slots.",
        "| $\\lambda_{tot}$ | `{ACT, DEFER}` Mean Q | `Tri-VoI-L2D` Mean Q | Lyapunov Bound $B/\\varepsilon$ |",
        "|---:|---:|---:|---:|",
    ])
    for r in t3["stability_rows"]:
        lb = str(r["lyapunov_bound"]) if r["lyapunov_bound"] is not None else "Unstable"
        lines.append(f"| {r['lambda_tot']:.2f} | {r['mean_q_base_l2d']:.2f} | {r['mean_q_tri_voi']:.2f} | {lb} |")
    lines.extend([
        "",
        "### Latency Sweep ($\\tau_{ask}$)",
        "| $\\tau_{ask}$ | MC EVOI | Regime-I Linear Prediction |",
        "|---:|---:|---:|",
    ])
    for r in t3["latency_rows"]:
        lines.append(f"| {r['tau_ask']} | {r['evoi_mc']:.3f} | {r['evoi_theo_r1']:.3f} |")

    lines.extend([
        "",
        "### Real `simulate_stream` Empirical Queue vs. Accuracy (`v1-Clean`, `Qwen3.5-35B-A3B`)",
        "| Service Rate $\\mu$ | `Congested-L2D-Only` $\\bar{Q}$ (Acc%, Util) | `Tri-VoI-L2D` $\\bar{Q}$ (Acc%, Util) | `Tri-VoI-MDP (Zero-Oracle)` $\\bar{Q}$ (Acc%, Util) |",
        "|---:|---:|---:|---:|",
    ])
    for r in t3["stream_mu_rows"]:
        lines.append(
            f"| {r['mu']} | {r['l2d_mean_q']:.2f} ({r['l2d_acc_pct']:.2f}%, {r['l2d_util']:.3f}) | "
            f"{r['tri_mean_q']:.2f} ({r['tri_acc_pct']:.2f}%, {r['tri_util']:.3f}) | "
            f"{r['mdp_mean_q']:.2f} ({r['mdp_acc_pct']:.2f}%, {r['mdp_util']:.3f}) |"
        )

    lines.extend([
        "",
        "## Theorem 4 (Exact 3-Action Periodic-Drain Bellman Optimality, Online Truncation & 2-Pool Joint DP Audit)",
        f"- Phase-1 shadow prices $\\Delta V_{{25}}(1, q)$ for $q=0..9$: `{t4['shadow_phase1_q0_to_q9']}` (sub-capacity $q=1 < C$: `{t4['subcap_phase1_q1']}` > 0).",
        f"- Non-negativity min $\\Delta V$: `{t4['min_shadow']}`, $\\gamma=0$ max $|\\Delta V|$: `{t4['gamma0_max_shadow']}`, Coupling bound ($h=4$): `{t4['max_shadow_h4']} <= {t4['coupling_bound_h4']}`.",
        f"- 4-branch abandonment threshold: $Q_{{act}}={t4['q_act_only_thresh']}$, $Q_{{\\max}}^{{\\text{{defer}}}}={t4['q_max_4branch_thresh']}$ (witness $q={t4['q_witness_between']}$ gap $\\Delta V={t4['witness_gap_shadow']}>0$; above 4-branch bound $q={t4['q_aband_4branch']}$: `{t4['high_q_aband_shadow']}`), Operating-queue diff ($q\\le 7$): `{t4['horizon_25_vs_100_max_diff_q0_7']}`.",
        f"- **Independent Exact DP Cross-Check ($q_{{max}}=80, H=25$)**: max $|V_{{\\text{{ctrl}}}} - V_{{\\text{{indep}}}}| = `{oa['cross_check_max_abs_err']:.2e}`.",
        "",
        "### Online (`q_max=22, H=25`, Lazy Cache) vs. Uncached Exact (`q_max=80`, Full Horizon) Audit (`v1-Clean`)",
        "| Regime | Online Util | Exact Util | `Online - Exact` | Visitation Mean $|\\Delta\\Delta V|$ | P95 | Max | Same-State Action Agree% | Max $Q$ | Solves (Onl vs Ex) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for rg in oa["regimes"]:
        lines.append(
            f"| {rg['regime']} | {rg['online_mean_util']:.3f} | {rg['exact_mean_util']:.3f} | "
            f"{rg['util_diff_online_minus_exact']:+.4f} | {rg['mean_abs_shadow_err']:.5f} | {rg['p95_abs_shadow_err']:.5f} | "
            f"{rg['max_abs_shadow_err']:.5f} | {rg['same_state_action_agreement_pct']:.2f}% | {rg['max_visited_q']} | "
            f"{rg['online_dp_solves']} vs {rg['exact_dp_solves_per_seed']} |"
        )
    tpd = tp["drifted_junior"]
    lines.extend([
        "",
        "### Independent Exact 2-Pool Joint DP `(q_S, q_J) ∈ [0..10]^2` vs. Marginal Per-Pool DP (`H=20`)",
        f"- **Pre-Drift (`p_S=0.9375, p_J=0.8696`)**: Joint $V_{{20}}(0,0,0) = `{tp['joint_opt_V0']:.4f}` vs Marginal $V_{{20}}^{{\\text{{marg}}}}(0,0,0) = `{tp['marginal_policy_V0']:.4f}` (gap `{tp['total_value_gap']:.4f}`, grid `(q_S,q_J)\\in[0..5]^2` mean gap `{tp['mean_grid_V_gap_q0_5']:.4f}`, max `{tp['max_grid_V_gap_q0_5']:.4f}`); Action agree `{tp['action_agreement_pct_grid']:.2f}%`; Shadow MAE S/J `{tp['shadow_price_mean_abs_err_senior']:.4f}` / `{tp['shadow_price_mean_abs_err_junior']:.4f}`.",
        f"- **Post-Drift (`p_S=0.9400, p_J=0.6000`)**: Joint $V_{{20}}(0,0,0) = `{tpd['joint_opt_V0']:.4f}` vs Marginal $V_{{20}}^{{\\text{{marg}}}}(0,0,0) = `{tpd['marginal_policy_V0']:.4f}` (gap `{tpd['total_value_gap']:.4f}`, per-step `{tpd['per_step_value_gap']:.5f}/step`, grid mean gap `{tpd['mean_grid_V_gap_q0_5']:.4f}`, max `{tpd['max_grid_V_gap_q0_5']:.4f}`); Action agree `{tpd['action_agreement_pct_grid']:.2f}%`; Shadow MAE S/J `{tpd['shadow_price_mean_abs_err_senior']:.4f}` / `{tpd['shadow_price_mean_abs_err_junior']:.4f}`.",
        "",
        "## Proposition 5 (Matched `2C-Self` One-Step Regret Decomposition)",
        "| $c_{\\text{ask}}$ | $Q$ | $\\widetilde{U}_{\\text{def,eff}}$ | $\\text{EVOI}_{\\text{DP}}$ | $\\text{Regret}_{\\text{CC}}$ | $\\Delta_{\\text{opt}}$ | $\\text{Regret}_{\\text{JG}}$ |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in p5["bucket_true_true_rows"]:
        lines.append(
            f"| {row['c_ask']} | {row['q']} | {row['u_def_eff']:.3f} | {row['evoi_dp']:+.3f} | "
            f"{row['regret_cc']:.3f} | {row['delta_opt']:.3f} | {row['regret_jg']:.3f} |"
        )
    lines.extend([
        "",
        "## Proposition 5B (Stage-2 Override Misdiagnosis Amplification Under Congestion)",
        f"- Analytical threshold identity max error across $(Q, \\Delta V_{{\\text{{starve}}}}, \\eta_{{\\text{{ovr}}}})$ grid: `{p5b['max_abs_err']:.2e}`.",
        f"- Empirical 8-Cell Sign Match (`results/prop5_paradox_audit.json`): **{p5b['empirical_sign_match']['matched']}/{p5b['empirical_sign_match']['total']}**.",
    ])

    (theory_dir / "theory_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved theory verification JSON, MD, and {figs_dir}/fig2_theory_verification.{{pdf,png}}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline verification of Theorems 1-4 & Propositions 5-5B")
    ap.add_argument("--results-dir", type=Path, default=None)
    args = ap.parse_args()
    run_theory_package(results_dir=args.results_dir)


if __name__ == "__main__":
    main()
