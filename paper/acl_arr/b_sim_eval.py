# -*- coding: utf-8 -*-
"""Exact periodic-drain simulator wrapper for Plan B upgraded 1:1 baselines.

Adds clean, leak-free simulator hooks (without modifying frozen `controller.py` or `covoi_unified.py`) for:
  - `L2D-Surrogate (ICML 2020)`: Mozannar & Sontag (PMLR 119) binary `{ACT, DEFER}` rejector
  - `ACL-2026-VoI (1:1 Best-of-3)`: Unconditional (`not` gated on `obs_missing`) Best-of-3 NetVoI (`{ACT, ASK}`)
  - `ACL-2026-VoI (1:1)+Full-Defer+OwnDP`: Same ungated Best-of-3 ASK + Own-Policy Bellman DP
  - `IntentSim (NAACL 2025)`: Unconditional intent-entropy `{ACT, ASK}` with cal-tuned threshold `tau*`
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

import controller as ctrl  # noqa: E402
from numba import njit  # noqa: E402
from t2_self_consistent_off import solve_3action_mdp_shadow_prices_fast  # noqa: E402


@njit(cache=True)
def _dp_bellman_ungated_netvoi(
    H: int,
    di: int,
    cap: int,
    q_max: int,
    gamma_queue: float,
    c_ask: float,
    u_def_std_0: float,
    w_arr: np.ndarray,
    ask_rate_arr: np.ndarray,
    u_act_arr: np.ndarray,
    u_clear_arr: np.ndarray,
    u_ovr_arr: np.ndarray,
    u_no_act_arr: np.ndarray,
    p_res_arr: np.ndarray,
    p_ovra_arr: np.ndarray,
    p_no_arr: np.ndarray,
    u_def_pre_base_arr: np.ndarray,
) -> np.ndarray:
    """Own-policy Bellman DP for ungated Best-of-3 ACL-2026-VoI+Full-Defer."""
    hist = np.zeros((H + 1, di, q_max + 1), dtype=np.float64)
    for h in range(1, H + 1):
        v_prev = hist[h - 1]
        v_cur = hist[h]
        for ph in range(di):
            nxt_ph = (ph + 1) % di
            vn = v_prev[nxt_ph]
            q_start = min(cap, q_max) if (ph == 0 and cap > 0) else 0
            for q_pre in range(q_start, q_max + 1):
                q = max(0, q_pre - cap) if (ph == 0 and cap > 0) else q_pre
                gq = gamma_queue * float(q)
                v_stay = vn[q]
                q_p1 = q + 1 if q + 1 <= q_max else q_max
                v_push = vn[q_p1]
                u_def_post = u_def_std_0 - gq + v_push
                delta_v = -gq + v_push
                total_v = 0.0
                for bi in range(4):
                    w_b = w_arr[bi]
                    p_ask_b = ask_rate_arr[bi]
                    val_act = u_act_arr[bi] + v_stay
                    u_def_pre = u_def_pre_base_arr[bi] + delta_v
                    best_no_ask = val_act if val_act >= u_def_pre else u_def_pre
                    if p_ask_b > 0.0:
                        c_stay = u_clear_arr[bi] + v_stay
                        o_stay = u_ovr_arr[bi] + v_stay
                        n_stay = u_no_act_arr[bi] + v_stay
                        c_best = c_stay if c_stay >= u_def_post else u_def_post
                        o_best = o_stay if o_stay >= u_def_post else u_def_post
                        n_best = n_stay if n_stay >= u_def_pre else u_def_pre
                        val_ask = (
                            p_res_arr[bi] * c_best
                            + p_ovra_arr[bi] * o_best
                            + p_no_arr[bi] * n_best
                            - c_ask
                        )
                    else:
                        val_ask = best_no_ask
                    total_v += w_b * (p_ask_b * val_ask + (1.0 - p_ask_b) * best_no_ask)
                v_cur[ph, q_pre] = total_v
            if ph == 0 and cap > 0:
                val0 = v_cur[ph, q_start]
                for q_z in range(q_start):
                    v_cur[ph, q_z] = val0
    return hist


def solve_ungated_netvoi_owndp(
    omega_4: Any,
    calibrator: Optional[Any],
    p_e: float,
    capacity: int,
    drain_interval: int,
    gamma_queue: float,
    c_ask: float,
    c_defer_base: float,
    r_ok: float,
    r_err: float,
    rem_steps: int,
    unclarified_spec_penalty: bool = False,
    q_max: int = 22,
    horizon_cap: int = 25,
    return_all_horizons: bool = False,
    use_self_signal: bool = True,
    policy_mode: str = "netvoi_ungated_owndp",
) -> Any:
    if policy_mode != "netvoi_ungated_owndp":
        return solve_3action_mdp_shadow_prices_fast(
            omega_4, calibrator, p_e, capacity, drain_interval, gamma_queue, c_ask, c_defer_base,
            r_ok, r_err, rem_steps, unclarified_spec_penalty, q_max, horizon_cap,
            return_all_horizons, use_self_signal, policy_mode,
        )
    q_max = int(q_max)
    cap = int(capacity)
    di = max(1, int(drain_interval))
    H = min(int(horizon_cap), max(0, int(rem_steps)))
    if H <= 0:
        empty = np.zeros((1, di, q_max + 1), dtype=np.float64)
        return empty if return_all_horizons else empty[0]

    s_w = float(sum(omega_4))
    probs = [float(w) / s_w for w in omega_4] if s_w > 0.0 else [0.25, 0.25, 0.25, 0.25]
    buckets = ((False, False), (False, True), (True, False), (True, True))

    u_def_std_0 = float(p_e) * float(r_ok) + (1.0 - float(p_e)) * float(r_err) - float(c_defer_base)
    p_e_rw = min(float(p_e), 0.55)
    u_def_rw_0 = p_e_rw * float(r_ok) + (1.0 - p_e_rw) * float(r_err) - float(c_defer_base) - float(c_ask)

    w_arr = np.empty(4, dtype=np.float64)
    ask_rate_arr = np.empty(4, dtype=np.float64)
    u_act_arr = np.empty(4, dtype=np.float64)
    u_clear_arr = np.empty(4, dtype=np.float64)
    u_ovr_arr = np.empty(4, dtype=np.float64)
    u_no_act_arr = np.empty(4, dtype=np.float64)
    p_res_arr = np.empty(4, dtype=np.float64)
    p_ovra_arr = np.empty(4, dtype=np.float64)
    p_no_arr = np.empty(4, dtype=np.float64)
    u_def_pre_base_arr = np.empty(4, dtype=np.float64)

    cal_ask_rates = getattr(calibrator, "_acl_b2_ask_rates", None) if calibrator is not None else None
    for idx, ((om, op), w_b) in enumerate(zip(buckets, probs)):
        if calibrator is not None:
            p_act = calibrator.coarse_p_act.get((om, op), 0.85 if (not om and not op) else 0.50)
            p_res, p_ovra, p_no = calibrator.get_post_ask_probs_self(om, op)
            p_clear = calibrator.get_p_post_clear_self(op)
            p_ni = calibrator.p_post_no_info_self
            p_ovr = calibrator.get_p_post_ovr_self(op)
        else:
            p_act = 0.85 if (not om and not op) else 0.50
            p_res, p_ovra, p_no = ((0.45, 0.45, 0.10) if op else (0.85, 0.05, 0.10)) if om else (0.0, 0.0, 1.0)
            p_clear, p_ovr, p_ni = 0.88, 0.40, 0.65

        if cal_ask_rates is not None and (om, op) in cal_ask_rates:
            p_ask_b = float(cal_ask_rates[(om, op)])
        else:
            p_ask_b = 1.0 if om else 0.0

        u_act = p_act * r_ok + (1.0 - p_act) * r_err
        u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err
        u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err
        u_no_act = (p_ni * r_ok + (1.0 - p_ni) * r_err) if om else u_act
        p_rw = (p_res + p_ovra) if (om and unclarified_spec_penalty) else 0.0
        u_def_pre_base = ((1.0 - p_rw) * u_def_std_0 + p_rw * u_def_rw_0) if p_rw > 0.0 else u_def_std_0

        w_arr[idx] = float(w_b)
        ask_rate_arr[idx] = p_ask_b
        u_act_arr[idx] = float(u_act)
        u_clear_arr[idx] = float(u_clear)
        u_ovr_arr[idx] = float(u_ovr)
        u_no_act_arr[idx] = float(u_no_act)
        p_res_arr[idx] = float(p_res)
        p_ovra_arr[idx] = float(p_ovra)
        p_no_arr[idx] = float(p_no)
        u_def_pre_base_arr[idx] = float(u_def_pre_base)

    hist = _dp_bellman_ungated_netvoi(
        H, di, cap, q_max, float(gamma_queue), float(c_ask), float(u_def_std_0),
        w_arr, ask_rate_arr, u_act_arr, u_clear_arr, u_ovr_arr, u_no_act_arr,
        p_res_arr, p_ovra_arr, p_no_arr, u_def_pre_base_arr,
    )
    return hist if return_all_horizons else hist[-1]


def build_b_exact_sim(*, record_trace: bool = True) -> Callable[..., Dict[str, Any]]:
    """Compile exact periodic-drain `simulate_stream` supporting B1/B2/B3 + all standard baselines."""
    src = inspect.getsource(ctrl.simulate_stream)

    # Exact periodic drain completion schedule
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    assert old1 in src and old2 in src
    new1 = "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    new2 = "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    src = src.replace(old1, new1, 1).replace(old2, new2, 1)

    # Inject L2D-Surrogate (ICML 2020) and IntentSim (NAACL 2025) right after Direct-ACT
    old_dact = '        if method == "Direct-ACT":\n            pass'
    new_dact = '''        if method == "Direct-ACT":
            pass
        elif method == "L2D-Surrogate (ICML 2020)":
            if calibrator is not None and calibrator.l2d_should_defer(rec):
                did_defer = True
                chosen_spec, _ = best_specialist_util()
        elif method == "L2D-Surrogate+Naor":
            if calibrator is not None and hasattr(calibrator, "_l2d_rejector"):
                p_act_l2d = calibrator._l2d_rejector.predict_p_act(rec)
                u_act_l2d = p_act_l2d * r_ok + (1.0 - p_act_l2d) * r_err
                m_best_l2d, u_def_l2d = best_specialist_util(use_externality=True)
                if u_def_l2d > u_act_l2d:
                    did_defer = True
                    chosen_spec = m_best_l2d
        elif method == "IntentSim (NAACL 2025)":
            h_int = float(rec.get("intentsim_entropy", 0.0))
            tau_int = float(getattr(calibrator, "_intentsim_tau", 0.50)) if calibrator is not None else 0.50
            has_q_int = bool(str(rec.get("intentsim_question", rec.get("clarify_q", ""))).strip())
            if has_q_int and (h_int > tau_int):
                did_ask = True
                final_ans = rec.get("intentsim_post_ans", rec.get("post_ans", rec["greedy_ans"]))'''
    assert old_dact in src
    src = src.replace(old_dact, new_dact, 1)

    # Support ungated ACL-2026-VoI (1:1 Best-of-3) and +Full-Defer+OwnDP
    old_acl_block = '''        elif method in (
            "ACL-2026-VoI (Calib)",
            "ACL-2026-VoI+Post-Defer",
            "ACL-2026-VoI+Full-Defer+Naor",
            "ACL-2026-VoI+Full-Defer+Naor (2C-Self)",
            "ACL-2026-VoI+Full-Defer+MDP",
            "ACL-2026-VoI+Full-Defer+MDP (2C-Self)",
            "ACL-2026-VoI (Live)",
            "ACL-2026-VoI (Live)+Post-Defer",
            "ACL-2026-VoI (Live)+Full-Defer+Naor",
            "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)",
            "ACL-2026-VoI (Live)+Full-Defer+MDP",
            "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
        ):'''
    new_acl_block = '''        elif method in (
            "ACL-2026-VoI (Calib)",
            "ACL-2026-VoI+Post-Defer",
            "ACL-2026-VoI+Full-Defer+Naor",
            "ACL-2026-VoI+Full-Defer+Naor (2C-Self)",
            "ACL-2026-VoI+Full-Defer+MDP",
            "ACL-2026-VoI+Full-Defer+MDP (2C-Self)",
            "ACL-2026-VoI (Live)",
            "ACL-2026-VoI (Live)+Post-Defer",
            "ACL-2026-VoI (Live)+Full-Defer+Naor",
            "ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)",
            "ACL-2026-VoI (Live)+Full-Defer+MDP",
            "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",
            "ACL-2026-VoI (1:1 Best-of-3)",
            "ACL-2026-VoI (1:1)+Full-Defer+OwnDP",
        ):'''
    assert old_acl_block in src
    src = src.replace(old_acl_block, new_acl_block, 1)

    old_live = '            use_live_acl = "Live" in method and bool(rec.get("acl_belief_raw"))'
    new_live = '            use_live_acl = ("Live" in method or "(1:1" in method) and bool(rec.get("acl_belief_raw"))'
    assert old_live in src
    src = src.replace(old_live, new_live, 1)

    old_acl_ask = '            ask_flag = bool(can_ask and raw_ask_flag)'
    new_acl_ask = (
        '            _is_ungated_b2 = method in ("ACL-2026-VoI (1:1 Best-of-3)", "ACL-2026-VoI (1:1)+Full-Defer+OwnDP")\n'
        '            ask_flag = bool((has_clarify_q if _is_ungated_b2 else can_ask) and raw_ask_flag)'
    )
    assert old_acl_ask in src
    src = src.replace(old_acl_ask, new_acl_ask, 1)

    old_acl_2c = '            acl_2c_self = ("(2C-Self)" in method)'
    new_acl_2c = '            acl_2c_self = ("(2C-Self)" in method) or ("+OwnDP" in method)'
    assert old_acl_2c in src
    src = src.replace(old_acl_2c, new_acl_2c, 1)

    old_acl_mdp = '            acl_use_mdp = ("+MDP" in method)'
    new_acl_mdp = (
        '            acl_use_mdp = ("+MDP" in method) or ("+OwnDP" in method)\n'
        '            acl_pol_mode = "netvoi_ungated_owndp" if method == "ACL-2026-VoI (1:1)+Full-Defer+OwnDP" else "tri_voi"'
    )
    assert old_acl_mdp in src
    src = src.replace(old_acl_mdp, new_acl_mdp, 1)

    old_bsu1 = (
        '                    m_best2, u_def2 = best_specialist_util(\n'
        '                        use_externality=(use_ext_flag if "Full-Defer" in method else False),\n'
        '                        use_mdp=acl_use_mdp,\n'
        '                        use_self_sig=acl_2c_self,\n'
        '                    )'
    )
    new_bsu1 = (
        '                    m_best2, u_def2 = best_specialist_util(\n'
        '                        use_externality=(use_ext_flag if "Full-Defer" in method else False),\n'
        '                        use_mdp=acl_use_mdp,\n'
        '                        use_self_sig=acl_2c_self,\n'
        '                        policy_mode=acl_pol_mode,\n'
        '                    )'
    )
    assert old_bsu1 in src
    src = src.replace(old_bsu1, new_bsu1, 1)

    old_bsu2 = (
        '                m_b0, u_d0 = best_specialist_util(\n'
        '                    use_externality=use_ext_flag,\n'
        '                    use_mdp=acl_use_mdp,\n'
        '                    use_self_sig=acl_2c_self,\n'
        '                )'
    )
    new_bsu2 = (
        '                m_b0, u_d0 = best_specialist_util(\n'
        '                    use_externality=use_ext_flag,\n'
        '                    use_mdp=acl_use_mdp,\n'
        '                    use_self_sig=acl_2c_self,\n'
        '                    policy_mode=acl_pol_mode,\n'
        '                )'
    )
    assert old_bsu2 in src
    src = src.replace(old_bsu2, new_bsu2, 1)

    # Ensure IntentSim checks its own `intentsim_oracle_revealed` for delayed rework if unclarified penalty active
    old_or_rev = 'and not (asked and item_rec["oracle_revealed"])'
    new_or_rev = 'and not (asked and (item_rec.get("intentsim_oracle_revealed", item_rec["oracle_revealed"]) if method == "IntentSim (NAACL 2025)" else item_rec["oracle_revealed"]))'
    assert old_or_rev in src
    src = src.replace(old_or_rev, new_or_rev, 1)

    # Record item trace and max_queue_len
    if record_trace:
        old_init = "    queue_trace = []"
        new_init = "    queue_trace = []\n    item_traces = [None] * n"
        assert old_init in src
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
            "                'require_defer_for_ok': bool(item_it.get('require_defer_for_ok', False)),\n"
            "            }"
        )
        assert old_ut in src
        src = src.replace(old_ut, new_ut, 1)

        old_ret = '        "mean_queue_len": float(np.mean(queue_trace)),'
        new_ret = '        "mean_queue_len": float(np.mean(queue_trace)),\n        "max_queue_len": float(np.max(queue_trace)) if queue_trace else 0.0,\n        "item_trace": item_traces,'
        assert old_ret in src
        src = src.replace(old_ret, new_ret, 1)

    ns: Dict[str, Any] = dict(ctrl.__dict__)
    ns["solve_3action_mdp_shadow_prices"] = solve_ungated_netvoi_owndp
    exec(src, ns)
    return ns["simulate_stream"]


B_EXACT_SIM = build_b_exact_sim(record_trace=True)
B_EXACT_SIM_NOTRACE = build_b_exact_sim(record_trace=False)
