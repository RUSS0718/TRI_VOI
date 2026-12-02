# -*- coding: utf-8 -*-
"""Canonical Single-Method Unified CoVoI Implementation (HEB + Online Prop. 5B Guard + Online Pi).

This module provides the single unified CoVoI specification without mutating frozen
root `controller.py`. It combines:
  1. Hierarchical Empirical-Bayes (HEB) Calibration (`kappa=8.0`): smooth shrinkage
     from 2D `(obs_missing, obs_pot_ovr)` toward parent 1D `(obs_missing or obs_pot_ovr, False)`.
  2. Online Delayed-Feedback Proposition 5B Soft Guard (`lam=0.90, alpha0=2.0, beta0=1.0, min_obs=4`):
     under congestion (`mu = C/I < 1`), updates discounted Beta posterior `eta_hat_ovr(t)`
     strictly at drained Stage-2 `ready_step` on `post_ovr_conf` deferrals and shrinks Stage-2
     action reliability toward `p_clear`.
  3. Online Zero-Delay Self-Branch Update (`pi_lam=0.94, pi_prior_w=8.0`): updates discounted
     Dirichlet counts for `(p_res, p_ovra, p_no)` on executed `ASK` using local self-signals.
  4. Exact Periodic-Drain Finite-Horizon Bellman DP (inherited from frozen `controller.py`).
"""

from __future__ import annotations

import copy
import inspect
from typing import Any, Dict, List, Optional

import controller as ctrl
from controller import HeldOutCalibrator


def clone_1d_merged(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse 2D `(obs_missing, obs_pot_ovr)` into parent 1D `(obs_missing or obs_pot_ovr, False)`."""
    out = copy.deepcopy(recs)
    for r in out:
        u = bool(r["obs_missing"]) or bool(r["obs_pot_ovr"])
        r["obs_missing"] = u
        r["obs_pot_ovr"] = False
    return out


def make_heb_calibrator(cp: List[Dict[str, Any]], kappa: float = 8.0) -> HeldOutCalibrator:
    """Fit Hierarchical Empirical-Bayes (HEB) calibrator shrinking 2D buckets toward 1D parent."""
    cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
    mcp = clone_1d_merged(cp)
    cb1 = HeldOutCalibrator(mcp, stratify_post_clear=False)

    cb = copy.deepcopy(cb2)
    counts: Dict[tuple, int] = {}
    for r in cp:
        k = (bool(r["obs_missing"]), bool(r["obs_pot_ovr"]))
        counts[k] = counts.get(k, 0) + 1

    for obs_m in (False, True):
        for obs_p in (False, True):
            k = (obs_m, obs_p)
            pk = (obs_m or obs_p, False)
            n_b = counts.get(k, 0)
            w = n_b / (n_b + float(kappa)) if (n_b + float(kappa)) > 0 else 0.0
            p2_act = cb2.coarse_p_act.get(k, 0.85 if (not obs_m and not obs_p) else 0.50)
            p1_act = cb1.coarse_p_act.get(pk, p2_act)
            cb.coarse_p_act[k] = w * p2_act + (1.0 - w) * p1_act
            if obs_m:
                d2 = (0.45, 0.45, 0.10) if obs_p else (0.85, 0.05, 0.10)
                t2 = cb2.tri_probs_self.get(k, d2)
                t1 = cb1.tri_probs_self.get(pk, t2)
                cb.tri_probs_self[k] = tuple(w * t2[i] + (1.0 - w) * t1[i] for i in range(3))
    return cb


def make_unified_covoi_sim(
    *,
    enable_online_guard: bool = True,
    enable_online_pi: bool = True,
    apply_online_to_baselines: bool = False,
    guard_lam: float = 0.90,
    guard_prior_a: float = 2.0,
    guard_prior_b: float = 1.0,
    guard_min_obs: int = 4,
    pi_lam: float = 0.94,
    pi_prior_w: float = 8.0,
    s2_off: bool = False,
    max_defers: Optional[int] = None,
    r_err_val: Optional[float] = None,
    custom_drain_counts: Optional[Dict[int, int]] = None,
    record_trace: bool = True,
):
    """Build an in-memory exact periodic-drain `simulate_stream` without mutating `controller.py`."""
    src = inspect.getsource(ctrl.simulate_stream)

    # Patch Stage-2 delayed feedback recording BEFORE replacing ready_step expression,
    # so exact / custom ready_step replacement automatically applies to both pending_fb and pending_s2_fb.
    old_pfb = "    pending_fb: List[Tuple[int, str, bool]] = []"
    new_pfb = (
        "    pending_fb: List[Tuple[int, str, bool]] = []\n"
        "    pending_s2_fb: List[Tuple[int, bool]] = []\n"
        f"    s2_eta_tracker = DiscountedBetaTracker(alpha0={float(guard_prior_a)}, beta0={float(guard_prior_b)}, lam={float(guard_lam)})\n"
        "    s2_obs_cnt = 0\n"
        "    pi_online_counts: Dict[Tuple[bool, bool], List[float]] = {}"
    )
    assert old_pfb in src, "Missing pending_fb init in controller.simulate_stream"
    src = src.replace(old_pfb, new_pfb, 1)

    old_flush = "            pending_fb = still_pending"
    new_flush = (
        "            pending_fb = still_pending\n"
        "        if delayed_feedback and pending_s2_fb:\n"
        "            still_s2_fb = []\n"
        "            for _r_t, _y_ovr in pending_s2_fb:\n"
        "                if _r_t <= t:\n"
        "                    s2_eta_tracker.update(_y_ovr)\n"
        "                    s2_obs_cnt += 1\n"
        "                else:\n"
        "                    still_s2_fb.append((_r_t, _y_ovr))\n"
        "            pending_s2_fb = still_s2_fb"
    )
    assert old_flush in src, "Missing pending_fb flush in controller.simulate_stream"
    src = src.replace(old_flush, new_flush, 1)

    old_probs = (
        "                if use_self_mdp:\n"
        "                    p_res, p_ovra, p_no = calibrator.get_post_ask_probs_self(obs_m, obs_p)\n"
        "                    p_clear = calibrator.get_p_post_clear_self(obs_p)\n"
        "                    p_ni = calibrator.p_post_no_info_self\n"
        "                    p_ovr = calibrator.get_p_post_ovr_self(obs_p)"
    )
    new_probs = (
        "                if use_self_mdp:\n"
        "                    p_res, p_ovra, p_no = calibrator.get_post_ask_probs_self(obs_m, obs_p)\n"
        "                    p_clear = calibrator.get_p_post_clear_self(obs_p)\n"
        "                    p_ni = calibrator.p_post_no_info_self\n"
        "                    p_ovr = calibrator.get_p_post_ovr_self(obs_p)\n"
        f"                    if {bool(enable_online_pi)} and obs_m:\n"
        "                        _pk = (bool(obs_m), bool(obs_p))\n"
        "                        if _pk not in pi_online_counts:\n"
        f"                            pi_online_counts[_pk] = [p_res * {float(pi_prior_w)}, p_ovra * {float(pi_prior_w)}, p_no * {float(pi_prior_w)}]\n"
        "                        _cs = pi_online_counts[_pk]\n"
        "                        _ct = max(1e-9, _cs[0] + _cs[1] + _cs[2])\n"
        "                        p_res, p_ovra, p_no = _cs[0] / _ct, _cs[1] / _ct, _cs[2] / _ct\n"
        "                    _is_congested_stream = (caps[list(queues.keys())[0]] / float(drain_interval)) < (1.0 - 1e-9)\n"
        f"                    if {bool(enable_online_guard)} and _is_congested_stream and (s2_obs_cnt >= {int(guard_min_obs)}):\n"
        "                        _eta_hat = s2_eta_tracker.mean()\n"
        "                        p_ovr_eff = _eta_hat * p_ovr + (1.0 - _eta_hat) * p_clear\n"
        "                    else:\n"
        "                        p_ovr_eff = p_ovr"
    )
    assert old_probs in src, "Missing use_self_mdp block in controller.simulate_stream"
    src = src.replace(old_probs, new_probs, 1)

    old_else_probs = (
        "                p_res, p_ovra, p_no = ((0.45, 0.45, 0.10) if obs_p else (0.85, 0.05, 0.10)) if obs_m else (0.0, 0.0, 1.0)\n"
        "                p_clear, p_ovr, p_ni = 0.88, 0.40, 0.65"
    )
    new_else_probs = old_else_probs + "\n                p_ovr_eff = p_ovr"
    assert old_else_probs in src, "Missing fallback probs in controller.simulate_stream"
    src = src.replace(old_else_probs, new_else_probs, 1)

    old_uovr = "            u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err"
    new_uovr = "            u_ovr = (p_ovr_eff if use_self_mdp else p_ovr) * r_ok + (1.0 - (p_ovr_eff if use_self_mdp else p_ovr)) * r_err"
    assert old_uovr in src, "Missing u_ovr line in controller.simulate_stream"
    src = src.replace(old_uovr, new_uovr, 1)

    old_ask_enter = (
        "            if u_ask > max(u_act, u_def_pre):\n"
        "                did_ask = True\n"
        '                still_missing = (bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)) if use_self_mdp else (not rec["oracle_revealed"])\n'
        "                if still_missing:\n"
        "                    u_act_post = p_ni * r_ok + (1.0 - p_ni) * r_err\n"
        "                    m_best2, u_def2 = best_specialist_util_pre_ask(use_externality=use_ext_flag, p_rework=p_rework, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp)\n"
        '                elif rec["post_ovr_conf"]:\n'
        "                    u_act_post = p_ovr * r_ok + (1.0 - p_ovr) * r_err"
    )
    new_ask_enter = (
        "            if u_ask > max(u_act, u_def_pre):\n"
        "                did_ask = True\n"
        '                still_missing = (bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)) if use_self_mdp else (not rec["oracle_revealed"])\n'
        f"                if use_self_mdp and {bool(enable_online_pi)} and obs_m:\n"
        "                    _pk = (bool(obs_m), bool(obs_p))\n"
        "                    if _pk in pi_online_counts:\n"
        f"                        pi_online_counts[_pk][0] *= {float(pi_lam)}\n"
        f"                        pi_online_counts[_pk][1] *= {float(pi_lam)}\n"
        f"                        pi_online_counts[_pk][2] *= {float(pi_lam)}\n"
        "                        if still_missing:\n"
        "                            pi_online_counts[_pk][2] += 1.0\n"
        '                        elif rec["post_ovr_conf"]:\n'
        "                            pi_online_counts[_pk][1] += 1.0\n"
        "                        else:\n"
        "                            pi_online_counts[_pk][0] += 1.0\n"
        "                if still_missing:\n"
        "                    u_act_post = p_ni * r_ok + (1.0 - p_ni) * r_err\n"
        "                    m_best2, u_def2 = best_specialist_util_pre_ask(use_externality=use_ext_flag, p_rework=p_rework, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp)\n"
        '                elif rec["post_ovr_conf"]:\n'
        "                    u_act_post = (p_ovr_eff if use_self_mdp else p_ovr) * r_ok + (1.0 - (p_ovr_eff if use_self_mdp else p_ovr)) * r_err"
    )
    assert old_ask_enter in src, "Missing ASK enter block in controller.simulate_stream"
    src = src.replace(old_ask_enter, new_ask_enter, 1)

    old_push = (
        "                if delayed_feedback:\n"
        "                    mu_m = caps[spec_choice] / float(drain_interval)\n"
        "                    ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))\n"
        "                    pending_fb.append((ready_step, spec_choice, is_ok_i))\n"
        "                else:\n"
        "                    trackers[spec_choice].update(is_ok_i)"
    )
    new_push = (
        '                _still_m_s2 = bool(item_rec["post_missing"]) if "post_missing" in item_rec else bool(item_rec["obs_missing"])\n'
        '                _s2_flag_fb = bool(asked and (not _still_m_s2) and bool(item_rec["post_ovr_conf"]))\n'
        '                _true_ovr_fb = (item_q in ("Q3_clear_hard", "Q4_escalate")) or bool(item_it.get("require_defer_for_ok", False))\n'
        "                if delayed_feedback:\n"
        "                    mu_m = caps[spec_choice] / float(drain_interval)\n"
        "                    ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))\n"
        "                    pending_fb.append((ready_step, spec_choice, is_ok_i))\n"
        "                    if _s2_flag_fb:\n"
        "                        pending_s2_fb.append((ready_step, _true_ovr_fb))\n"
        "                else:\n"
        "                    trackers[spec_choice].update(is_ok_i)\n"
        "                    if _s2_flag_fb:\n"
        "                        s2_eta_tracker.update(_true_ovr_fb)\n"
        "                        s2_obs_cnt += 1"
    )
    assert old_push in src, "Missing delayed_feedback push block in controller.simulate_stream"
    src = src.replace(old_push, new_push, 1)

    # Exact periodic-drain completion clock (or custom bursty clock)
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    assert old1 in src and old2 in src, "Missing ready_step lines in controller.simulate_stream"
    if custom_drain_counts is not None:
        new1 = "ready_step_kl = _custom_ready_step(step_now, queues[spec_choice], n)"
        new2 = "ready_step = _custom_ready_step(step_now, queues[spec_choice], n)"
    else:
        new1 = "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
        new2 = "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    src = src.replace(old1, new1, 1).replace(old2, new2, 1)

    # Optional baseline online hooks (for Controlled Full 3x2 factorial fairness only)
    if apply_online_to_baselines:
        old_cc = (
            '            m_best, u_def = best_specialist_util(use_externality=use_ext_flag, use_mdp=cc_use_mdp, use_self_sig=True, policy_mode=pol_mode)\n'
            '            if can_ask:\n'
            '                did_ask = True\n'
            '                still_missing = bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)\n'
            '                post_p = p_ni if still_missing else (p_ovr if rec["post_ovr_conf"] else p_clear)'
        )
        new_cc = (
            '            m_best, u_def = best_specialist_util(use_externality=use_ext_flag, use_mdp=cc_use_mdp, use_self_sig=True, policy_mode=pol_mode)\n'
            '            _is_congested_cc = (caps[list(queues.keys())[0]] / float(drain_interval)) < (1.0 - 1e-9)\n'
            f'            if {bool(enable_online_guard)} and _is_congested_cc and (s2_obs_cnt >= {int(guard_min_obs)}):\n'
            '                _eta_hat_cc = s2_eta_tracker.mean()\n'
            '                _p_ovr_cc = _eta_hat_cc * p_ovr + (1.0 - _eta_hat_cc) * p_clear\n'
            '            else:\n'
            '                _p_ovr_cc = p_ovr\n'
            '            if can_ask:\n'
            '                did_ask = True\n'
            '                still_missing = bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)\n'
            '                post_p = p_ni if still_missing else (_p_ovr_cc if rec["post_ovr_conf"] else p_clear)'
        )
        assert old_cc in src, "Missing Calibrated-Cascade (2C-Self) block in controller.simulate_stream"
        src = src.replace(old_cc, new_cc, 1)

        old_jg = (
            '            u_act = p_act * r_ok + (1.0 - p_act) * r_err\n'
            '            u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err\n'
            '            u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err\n'
            '            u_no_act = (p_ni * r_ok + (1.0 - p_ni) * r_err) if obs_m else u_act\n'
            '            jg_use_mdp = ("+MDP" in method) or ("+OwnDP" in method)\n'
            '            pol_mode = "joint_greedy" if "OwnDP" in method else "tri_voi"\n'
            '            m_best, u_def = best_specialist_util(use_externality=use_ext_flag, use_mdp=jg_use_mdp, use_self_sig=True, policy_mode=pol_mode)\n'
            '            u_ask_myopic = p_res * u_clear + p_ovra * u_ovr + p_no * u_no_act - c_ask\n'
            '            if can_ask and u_ask_myopic > max(u_act, u_def):\n'
            '                did_ask = True\n'
            '                final_ans = rec["post_ans"]'
        )
        new_jg = (
            f'            if calibrator is not None and {bool(enable_online_pi)} and obs_m:\n'
            '                _pk_jg = (bool(obs_m), bool(obs_p))\n'
            '                if _pk_jg not in pi_online_counts:\n'
            f'                    pi_online_counts[_pk_jg] = [p_res * {float(pi_prior_w)}, p_ovra * {float(pi_prior_w)}, p_no * {float(pi_prior_w)}]\n'
            '                _cs_jg = pi_online_counts[_pk_jg]\n'
            '                _ct_jg = max(1e-9, _cs_jg[0] + _cs_jg[1] + _cs_jg[2])\n'
            '                p_res, p_ovra, p_no = _cs_jg[0] / _ct_jg, _cs_jg[1] / _ct_jg, _cs_jg[2] / _ct_jg\n'
            '            u_act = p_act * r_ok + (1.0 - p_act) * r_err\n'
            '            u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err\n'
            '            u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err\n'
            '            u_no_act = (p_ni * r_ok + (1.0 - p_ni) * r_err) if obs_m else u_act\n'
            '            jg_use_mdp = ("+MDP" in method) or ("+OwnDP" in method)\n'
            '            pol_mode = "joint_greedy" if "OwnDP" in method else "tri_voi"\n'
            '            m_best, u_def = best_specialist_util(use_externality=use_ext_flag, use_mdp=jg_use_mdp, use_self_sig=True, policy_mode=pol_mode)\n'
            '            u_ask_myopic = p_res * u_clear + p_ovra * u_ovr + p_no * u_no_act - c_ask\n'
            '            if can_ask and u_ask_myopic > max(u_act, u_def):\n'
            '                did_ask = True\n'
            f'                if calibrator is not None and {bool(enable_online_pi)} and obs_m:\n'
            '                    _pk_jg = (bool(obs_m), bool(obs_p))\n'
            '                    if _pk_jg in pi_online_counts:\n'
            '                        _sm_jg = bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)\n'
            f'                        pi_online_counts[_pk_jg][0] *= {float(pi_lam)}\n'
            f'                        pi_online_counts[_pk_jg][1] *= {float(pi_lam)}\n'
            f'                        pi_online_counts[_pk_jg][2] *= {float(pi_lam)}\n'
            '                        if _sm_jg:\n'
            '                            pi_online_counts[_pk_jg][2] += 1.0\n'
            '                        elif rec["post_ovr_conf"]:\n'
            '                            pi_online_counts[_pk_jg][1] += 1.0\n'
            '                        else:\n'
            '                            pi_online_counts[_pk_jg][0] += 1.0\n'
            '                final_ans = rec["post_ans"]'
        )
        assert old_jg in src, "Missing Joint-Greedy (2C-Self) block in controller.simulate_stream"
        src = src.replace(old_jg, new_jg, 1)

    # Optional Stage-2 override deferral disable (counterfactual ablation)
    if s2_off:
        old_ovr = (
            '                elif rec["post_ovr_conf"]:\n'
            '                    u_act_post = (p_ovr_eff if use_self_mdp else p_ovr) * r_ok + (1.0 - (p_ovr_eff if use_self_mdp else p_ovr)) * r_err'
        )
        new_ovr = (
            '                elif False and rec["post_ovr_conf"]:\n'
            '                    u_act_post = (p_ovr_eff if use_self_mdp else p_ovr) * r_ok + (1.0 - (p_ovr_eff if use_self_mdp else p_ovr)) * r_err'
        )
        assert old_ovr in src, "Missing Stage-2 post_ovr_conf execution branch"
        src = src.replace(old_ovr, new_ovr, 1)

    # Optional hard deferral budget cap (Exp 2B matched-budget simulation)
    if max_defers is not None:
        old_bsu = (
            "        def best_specialist_util(\n"
            "            use_externality: bool = False,\n"
            "            use_mdp: bool = False,\n"
            "            use_self_sig: bool = False,\n"
            '            policy_mode: str = "tri_voi",\n'
            "            r_ok_override: Optional[float] = None,\n"
            "            r_err_override: Optional[float] = None,\n"
            "            rem_after_override: Optional[int] = None,\n"
            "            next_ph_override: Optional[int] = None,\n"
            "        ) -> Tuple[str, float]:\n"
            "            eff_r_ok = r_ok if r_ok_override is None else float(r_ok_override)"
        )
        new_bsu = (
            "        def best_specialist_util(\n"
            "            use_externality: bool = False,\n"
            "            use_mdp: bool = False,\n"
            "            use_self_sig: bool = False,\n"
            '            policy_mode: str = "tri_voi",\n'
            "            r_ok_override: Optional[float] = None,\n"
            "            r_err_override: Optional[float] = None,\n"
            "            rem_after_override: Optional[int] = None,\n"
            "            next_ph_override: Optional[int] = None,\n"
            "        ) -> Tuple[str, float]:\n"
            f"            if defer_cnt >= {int(max_defers)}:\n"
            '                return list(queues.keys())[0], -1e9\n'
            "            eff_r_ok = r_ok if r_ok_override is None else float(r_ok_override)"
        )
        assert old_bsu in src, "Missing best_specialist_util header"
        src = src.replace(old_bsu, new_bsu, 1)

        old_kl_def = "            if kl_ctrl.should_defer(rec, queues[m_best], n - t, r_ok, r_err, trackers[m_best].mean()):"
        new_kl_def = f"            if (defer_cnt < {int(max_defers)}) and kl_ctrl.should_defer(rec, queues[m_best], n - t, r_ok, r_err, trackers[m_best].mean()):"
        assert old_kl_def in src, "Missing KL-PBD+ should_defer"
        src = src.replace(old_kl_def, new_kl_def, 1)

    # Optional payoff asymmetry override
    if r_err_val is not None:
        old_r1 = 'r_err = -20.0 if (asymmetric_risk and it["domain"] in ("ClinicalTriage", "FinCompliance")) else -10.0'
        old_r2 = 'r_err_i = -20.0 if (asymmetric_risk and item_it["domain"] in ("ClinicalTriage", "FinCompliance")) else -10.0'
        assert old_r1 in src and old_r2 in src, "Missing r_err lines"
        src = src.replace(old_r1, f"r_err = {float(r_err_val)}", 1)
        src = src.replace(old_r2, f"r_err_i = {float(r_err_val)}", 1)

    # Optional custom non-stationary / bursty periodic drain schedule
    if custom_drain_counts is not None:
        old_drain = (
            "        # Queue drainage\n"
            "        if t % drain_interval == 0:\n"
            "            for m in queues:\n"
            "                queues[m] = max(0, queues[m] - caps[m])"
        )
        new_drain = (
            "        # Queue drainage (custom burst schedule)\n"
            "        _d_amt = _CUSTOM_DRAIN_MAP.get(t, 0)\n"
            "        if _d_amt > 0:\n"
            "            for m in queues:\n"
            "                queues[m] = max(0, queues[m] - _d_amt)"
        )
        assert old_drain in src, "Missing drain block"
        src = src.replace(old_drain, new_drain, 1)

    # Track max_queue_len & optional per-item traces
    if record_trace:
        old_init = "    queue_trace = []"
        new_init = "    queue_trace = []\n    item_traces = [None] * n"
        assert old_init in src, "Missing queue_trace init"
        src = src.replace(old_init, new_init, 1)

        old_ut = "            per_item_utils[orig_t] = s_u"
        new_ut = (
            "            per_item_utils[orig_t] = s_u\n"
            "            item_traces[orig_t] = {\n"
            "                'idx': int(orig_t),\n"
            "                'qid': item_it['qid'],\n"
            "                'quadrant': item_q,\n"
            "                'did_ask': bool(asked),\n"
            "                'did_defer': bool(deferred),\n"
            "                'is_ok': bool(is_ok_i),\n"
            "                'util': float(s_u),\n"
            "                'q_before': float(pre_q_val),\n"
            "                'obs_missing': bool(item_rec['obs_missing']),\n"
            "                'obs_pot_ovr': bool(item_rec['obs_pot_ovr']),\n"
            "                'post_missing': bool(item_rec.get('post_missing', item_rec['obs_missing'])),\n"
            "                'post_ovr_conf': bool(item_rec['post_ovr_conf']),\n"
            "                'require_defer_for_ok': bool(item_it.get('require_defer_for_ok', False)),\n"
            "                'tokens_lazy': None,\n"
            "            }"
        )
        assert old_ut in src, "Missing per_item_utils assignment"
        src = src.replace(old_ut, new_ut, 1)

        old_tok_assign = "            per_item_total_tokens_lazy[orig_t] = float(tok_lazy_i) + float(spec_tok_i)"
        new_tok_assign = (
            "            per_item_total_tokens_lazy[orig_t] = float(tok_lazy_i) + float(spec_tok_i)\n"
            "            if item_traces[orig_t] is not None:\n"
            "                item_traces[orig_t]['tokens_lazy'] = float(tok_lazy_i)"
        )
        assert old_tok_assign in src, "Missing per_item_total_tokens_lazy"
        src = src.replace(old_tok_assign, new_tok_assign, 1)

    old_ret = '        "mean_queue_len": float(np.mean(queue_trace)),'
    new_ret = '        "mean_queue_len": float(np.mean(queue_trace)),\n        "max_queue_len": float(np.max(queue_trace)) if queue_trace else 0.0,'
    if record_trace:
        new_ret += '\n        "item_trace": item_traces,'
    assert old_ret in src, "Missing mean_queue_len return"
    src = src.replace(old_ret, new_ret, 1)

    ns: Dict[str, Any] = dict(ctrl.__dict__)
    if custom_drain_counts is not None:
        dc = dict(custom_drain_counts)
        ns["_CUSTOM_DRAIN_MAP"] = dc

        def _custom_ready_step(step_now: int, q_post: int, n_lim: int) -> int:
            rem = int(q_post)
            for s in range(step_now + 1, n_lim + 60):
                rem -= dc.get(s, 0)
                if rem <= 0:
                    return s
            return n_lim + 60

        ns["_custom_ready_step"] = _custom_ready_step

    exec(src, ns)
    return ns["simulate_stream"]


UNIFIED_COVOI_SIM = make_unified_covoi_sim(enable_online_guard=True, enable_online_pi=True, record_trace=True)
CONTROLLED_FULL_SIM = make_unified_covoi_sim(enable_online_guard=True, enable_online_pi=True, apply_online_to_baselines=True, record_trace=True)
EXACT_STATIC_SIM = make_unified_covoi_sim(enable_online_guard=False, enable_online_pi=False, record_trace=True)
EXACT_S2OFF_SIM = make_unified_covoi_sim(enable_online_guard=False, enable_online_pi=False, s2_off=True, record_trace=True)
ABL_NO_GUARD_SIM = make_unified_covoi_sim(enable_online_guard=False, enable_online_pi=True, record_trace=True)
ABL_NO_PI_SIM = make_unified_covoi_sim(enable_online_guard=True, enable_online_pi=False, record_trace=True)
