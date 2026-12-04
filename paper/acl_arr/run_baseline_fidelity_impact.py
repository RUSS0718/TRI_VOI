# -*- coding: utf-8 -*-
"""Zero-API Baseline Fidelity Impact Audit.

Quantifies the exact impact of 3 baseline reproduction / configuration refinements across
Public_4, Blind_Setup_B, and Blind_Setup_A (20 paired seeds, Cap in {2/2, 1/3, 1/5}):
  1. Entropy-ASK (Cal-Tuned) & Consensus-DEFER (Cal-Tuned) vs Fixed Hardcoded Proxies (0.45, <3)
  2. NetVoI+OwnDP (self-consistent Bellman backup matching 1-step NetVoI ASK) vs NetVoI+DP (SharedDP)
  3. KL-PBD+ (Exact Periodic-Drain Phase DP, b_max=22) vs KL-PBD+ (Geometric Bernoulli DP, b_max=12)

Outputs strictly under `paper/acl_arr/all_experiments/08_acl_rigor_t1_t6/`:
  - baseline_fidelity_audit.json
  - baseline_fidelity_audit.md
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numba
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

import controller as ctrl  # noqa: E402
from acl_reinforce_common import (  # noqa: E402
    ACL_TRAJ_DIR,
    get_primary_public_domains,
    load_traj_split,
    make_paired_streams,
    run_paired_seeds,
)
from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import make_heb_calibrator  # noqa: E402
from external_baselines import KLPBDController, acl_voi_calib_decision  # noqa: E402
from run_acl_0api_suite import _real_spec_maps  # noqa: E402
from t2_self_consistent_off import (  # noqa: E402
    FAST_EXACT_STATIC_SIM,
    FAST_NATIVE_EXACT_SIM,
    FAST_UNIFIED_COVOI_SIM,
    solve_3action_mdp_shadow_prices_fast,
)

OUT_DIR = ACL_DIR / "all_experiments" / "08_acl_rigor_t1_t6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAN_DIR = ACL_DIR / "all_experiments" / "07_acl_reinforcement" / "manifests"
OUT_JSON = OUT_DIR / "baseline_fidelity_audit.json"
OUT_MD = OUT_DIR / "baseline_fidelity_audit.md"

CAPS: Tuple[Tuple[str, int, int], ...] = (("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5))
N_SEEDS = 20
ENT_CANDS = [0.0, 0.30, 0.45, 0.60, 0.90, 1.50]
MAJ_CANDS = [0, 1, 2, 3]  # defer if maj_count <= m


@numba.njit(cache=True)
def _dp_bellman_netvoi_owndp(
    H: int,
    di: int,
    cap: int,
    q_max: int,
    gamma_queue: float,
    c_ask: float,
    u_def_std_0: float,
    w_arr: np.ndarray,
    om_arr: np.ndarray,
    ask_gate_arr: np.ndarray,
    u_act_arr: np.ndarray,
    u_clear_arr: np.ndarray,
    u_ovr_arr: np.ndarray,
    u_no_act_arr: np.ndarray,
    p_res_arr: np.ndarray,
    p_ovra_arr: np.ndarray,
    p_no_arr: np.ndarray,
    u_def_pre_base_arr: np.ndarray,
) -> np.ndarray:
    """Self-consistent Bellman DP for ACL-2026-VoI (Live)+Full-Defer (2C-Self):
    ASK when 1-step calibrated NetVoI > 0, else choose max(ACT, DEFER)."""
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
                    val_act = u_act_arr[bi] + v_stay
                    u_def_pre = u_def_pre_base_arr[bi] + delta_v
                    if om_arr[bi] != 0 and ask_gate_arr[bi] != 0:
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
                        total_v += w_b * val_ask
                    else:
                        best_b = val_act if val_act >= u_def_pre else u_def_pre
                        total_v += w_b * best_b
                v_cur[ph, q_pre] = total_v
            if ph == 0 and cap > 0:
                val0 = v_cur[ph, q_start]
                for q_z in range(q_start):
                    v_cur[ph, q_z] = val0
    return hist


def solve_netvoi_owndp(
    omega_4: Tuple[float, float, float, float],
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
    policy_mode: str = "netvoi_owndp",
) -> Any:
    if policy_mode != "netvoi_owndp":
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
    om_arr = np.empty(4, dtype=np.int8)
    ask_gate_arr = np.empty(4, dtype=np.int8)
    u_act_arr = np.empty(4, dtype=np.float64)
    u_clear_arr = np.empty(4, dtype=np.float64)
    u_ovr_arr = np.empty(4, dtype=np.float64)
    u_no_act_arr = np.empty(4, dtype=np.float64)
    p_res_arr = np.empty(4, dtype=np.float64)
    p_ovra_arr = np.empty(4, dtype=np.float64)
    p_no_arr = np.empty(4, dtype=np.float64)
    u_def_pre_base_arr = np.empty(4, dtype=np.float64)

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

        should_ask, _ = acl_voi_calib_decision(
            p_act=p_act, p_res=p_res, p_ovra=p_ovra, p_no=p_no,
            p_clear=p_clear, p_ovr=p_ovr, obs_m=om, r_ok=r_ok, r_err=r_err, c_ask=c_ask,
        )
        u_act = p_act * r_ok + (1.0 - p_act) * r_err
        u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err
        u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err
        u_no_act = (p_ni * r_ok + (1.0 - p_ni) * r_err) if om else u_act
        p_rw = (p_res + p_ovra) if (om and unclarified_spec_penalty) else 0.0
        u_def_pre_base = ((1.0 - p_rw) * u_def_std_0 + p_rw * u_def_rw_0) if p_rw > 0.0 else u_def_std_0

        w_arr[idx] = float(w_b)
        om_arr[idx] = 1 if om else 0
        ask_gate_arr[idx] = 1 if should_ask else 0
        u_act_arr[idx] = float(u_act)
        u_clear_arr[idx] = float(u_clear)
        u_ovr_arr[idx] = float(u_ovr)
        u_no_act_arr[idx] = float(u_no_act)
        p_res_arr[idx] = float(p_res)
        p_ovra_arr[idx] = float(p_ovra)
        p_no_arr[idx] = float(p_no)
        u_def_pre_base_arr[idx] = float(u_def_pre_base)

    hist = _dp_bellman_netvoi_owndp(
        H, di, cap, q_max, float(gamma_queue), float(c_ask), float(u_def_std_0),
        w_arr, om_arr, ask_gate_arr, u_act_arr, u_clear_arr, u_ovr_arr, u_no_act_arr,
        p_res_arr, p_ovra_arr, p_no_arr, u_def_pre_base_arr,
    )
    return hist if return_all_horizons else hist[-1]


class KLPBDExactPeriodicController(KLPBDController):
    """Exact deterministic phase-indexed periodic-drain DP upgrade of KLPBDController (b_max=22)."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.b_max = max(22, self.cap * 6)
        di = self.drain_interval
        # Precompute exact terminal draining cost D_phase[ph][b] starting BEFORE phase ph drain check
        self.D_phase = [[0.0] * (self.b_max + 1) for _ in range(di)]
        for ph in range(di):
            for b in range(1, self.b_max + 1):
                cur_b = b
                cur_ph = ph
                cost = 0.0
                while cur_b > 0:
                    if cur_ph == 0:
                        cur_b = max(0, cur_b - self.cap)
                    cost += self.c_hold * float(cur_b)
                    cur_ph = (cur_ph + 1) % di
                self.D_phase[ph][b] = cost

    def marginal_defer_cost_exact(self, b: int, next_ph: int, rem_steps: int, c_e: float, p_e_hat: float) -> float:
        if b >= self.b_max:
            return float("inf")
        h_lcb = self.lower_bounds()
        omega = self.arrival_dist()
        c_exp = self.c_defer + (1.0 - p_e_hat) * c_e
        err_costs = [c_e * (1.0 - h_lcb[j]) for j in range(self.num_levels)]
        di = self.drain_interval
        horizon = max(1, min(rem_steps, 25))
        e_v = [list(self.D_phase[ph]) for ph in range(di)]
        cap = self.cap
        b_max = self.b_max
        c_hold = self.c_hold

        m_at_b = c_exp
        for step in range(horizon):
            new_ev = [[0.0] * (b_max + 1) for _ in range(di)]
            for ph in range(di):
                nph = (ph + 1) % di
                vn = e_v[nph]
                for b_pre in range(b_max + 1):
                    b_cur = max(0, b_pre - cap) if ph == 0 else b_pre
                    cont_0 = vn[b_cur]
                    cont_1 = vn[min(b_max, b_cur + 1)]
                    m_val = c_exp + c_hold * float(b_cur) + (cont_1 - cont_0) - c_hold * float(b_cur)
                    # Note: immediate wait c_hold*b_cur cancels in cont_1-cont_0? No! deferring pays immediate c_hold*b_cur
                    m_val = c_exp + c_hold * float(b_cur) + (cont_1 - cont_0)
                    if step == horizon - 1 and ph == next_ph and b_pre == b:
                        m_at_b = m_val
                    base_val = cont_0
                    avg_act_def = 0.0
                    for j in range(self.num_levels):
                        w_j = omega[j]
                        if w_j > 0.0:
                            ec = err_costs[j]
                            dm = m_val if m_val < ec else ec
                            avg_act_def += w_j * dm
                    new_ev[ph][b_pre] = base_val + avg_act_def
            e_v = new_ev
        # Immediate wait at current step t is paid by DEFER (c_hold * b), plus continuation V_next[next_ph][b+1] - V_next[next_ph][b]
        cont_diff = e_v[next_ph][min(b_max, b + 1)] - e_v[next_ph][b]
        return c_exp + c_hold * float(b) + cont_diff

    def should_defer_exact(self, rec: Dict[str, Any], b: int, next_ph: int, rem_steps: int, r_ok: float, r_err: float, p_e_hat: float) -> bool:
        j = self.level_of(rec)
        self.record_arrival(j)
        if b >= self.b_max:
            return False
        c_e = r_ok - r_err
        m_val = self.marginal_defer_cost_exact(b, next_ph, rem_steps, c_e, p_e_hat)
        tau = 1.0 - (m_val / max(1e-9, c_e))
        return self.lower_bounds()[j] < tau


def _make_audit_sim():
    """Compile local exact periodic-drain simulator supporting:
       - `ACL-2026-VoI (Live)+Full-Defer+OwnDP (2C-Self)` (NetVoI+OwnDP)
       - `KL-PBD+ExactPeriodic` (Exact periodic-drain DP, b_max=22)
       - `Entropy-ASK (Cal-Tuned Proxy)` (reads `calibrator._tuned_ent_tau`)
       - `Consensus-DEFER (Cal-Tuned Proxy)` (reads `calibrator._tuned_maj_m`)
    """
    src = inspect.getsource(ctrl.simulate_stream)
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    src = src.replace(
        old1,
        "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval",
        1,
    ).replace(
        old2,
        "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval",
        1,
    )

    # Support KL-PBD+ExactPeriodic init & dispatch
    old_kl_init = '    if method in ("KL-PBD", "KL-PBD+", "KL-PBD+ (Warm)", "KL-PBD+ (Warm, 2C)", "KL-PBD+ (SC-Only)"):'
    new_kl_init = '    if method in ("KL-PBD", "KL-PBD+", "KL-PBD+ (Warm)", "KL-PBD+ (Warm, 2C)", "KL-PBD+ (SC-Only)", "KL-PBD+ExactPeriodic"):'
    assert old_kl_init in src
    src = src.replace(old_kl_init, new_kl_init, 1)

    old_kl_cls = "        kl_ctrl = KLPBDController("
    new_kl_cls = (
        '        kl_cls = KLPBDExactPeriodicController if method == "KL-PBD+ExactPeriodic" else KLPBDController\n'
        "        kl_ctrl = kl_cls("
    )
    assert old_kl_cls in src
    src = src.replace(old_kl_cls, new_kl_cls, 1)

    old_kl_var = '            else ("kl_pbd_plus" if method == "KL-PBD+" else "kl_pbd_plus_warm")'
    new_kl_var = '            else ("kl_pbd_plus" if method == "KL-PBD+" else "kl_pbd_plus_warm")'
    old_kl_2c = '            two_call=(method == "KL-PBD+ (Warm, 2C)"),'
    new_kl_2c = '            two_call=(method in ("KL-PBD+ (Warm, 2C)", "KL-PBD+ExactPeriodic")),'
    assert old_kl_2c in src
    src = src.replace(old_kl_2c, new_kl_2c, 1)

    old_kl_disp = '        elif method in ("KL-PBD", "KL-PBD+", "KL-PBD+ (Warm)", "KL-PBD+ (Warm, 2C)", "KL-PBD+ (SC-Only)"):'
    new_kl_disp = '        elif method in ("KL-PBD", "KL-PBD+", "KL-PBD+ (Warm)", "KL-PBD+ (Warm, 2C)", "KL-PBD+ (SC-Only)", "KL-PBD+ExactPeriodic"):'
    assert old_kl_disp in src
    src = src.replace(old_kl_disp, new_kl_disp, 1)

    old_kl_call = "            if kl_ctrl.should_defer(rec, queues[m_best], n - t, r_ok, r_err, trackers[m_best].mean()):"
    new_kl_call = (
        '            _ok_kl = kl_ctrl.should_defer_exact(rec, queues[m_best], next_ph, rem_after, r_ok, r_err, trackers[m_best].mean()) if method == "KL-PBD+ExactPeriodic" '
        'else kl_ctrl.should_defer(rec, queues[m_best], n - t, r_ok, r_err, trackers[m_best].mean())\n'
        "            if _ok_kl:"
    )
    assert old_kl_call in src
    src = src.replace(old_kl_call, new_kl_call, 1)

    # Support Entropy-ASK & Consensus-DEFER cal-tuned proxies
    old_ent = '        elif method in ("Entropy-ASK (Proxy)", "Entropy-Clarify (ADEPT)"):\n            if ent > 0.45:'
    new_ent = (
        '        elif method in ("Entropy-ASK (Proxy)", "Entropy-Clarify (ADEPT)", "Entropy-ASK (Cal-Tuned)"):\n'
        '            _tau_ent = getattr(calibrator, "_tuned_ent_tau", 0.45) if (calibrator is not None and method == "Entropy-ASK (Cal-Tuned)") else 0.45\n'
        "            if ent > _tau_ent:"
    )
    assert old_ent in src
    src = src.replace(old_ent, new_ent, 1)

    old_drm = '        elif method in ("Consensus-DEFER (Proxy)", "Consensus-Defer (DREAM)"):\n            if not unanimous:'
    new_drm = (
        '        elif method in ("Consensus-DEFER (Proxy)", "Consensus-Defer (DREAM)", "Consensus-DEFER (Cal-Tuned)"):\n'
        '            _maj_m = getattr(calibrator, "_tuned_maj_m", 2) if (calibrator is not None and method == "Consensus-DEFER (Cal-Tuned)") else 2\n'
        '            if int(rec["maj_count"]) <= _maj_m:'
    )
    assert old_drm in src
    src = src.replace(old_drm, new_drm, 1)

    # Support NetVoI+OwnDP
    old_acl_list = '            "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",\n        ):'
    new_acl_list = (
        '            "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)",\n'
        '            "ACL-2026-VoI (Live)+Full-Defer+OwnDP (2C-Self)",\n'
        "        ):"
    )
    assert old_acl_list in src
    src = src.replace(old_acl_list, new_acl_list, 1)

    old_acl_useext = '        "ACL-2026-VoI (Live)+Post-Defer",\n    )'
    new_acl_useext = '        "ACL-2026-VoI (Live)+Post-Defer",\n    )'
    old_acl_mdp = '            acl_use_mdp = ("+MDP" in method)'
    new_acl_mdp = '            acl_use_mdp = ("+MDP" in method) or ("+OwnDP" in method)\n            acl_pol_mode = "netvoi_owndp" if "+OwnDP" in method else "tri_voi"'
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
        "                'post_missing': bool(item_rec.get('post_missing', item_rec['obs_missing'])),\n"
        "                'require_defer_for_ok': bool(item_it.get('require_defer_for_ok', False)),\n"
        "                'tokens_lazy': None,\n"
        "            }"
    )
    assert old_ut in src
    src = src.replace(old_ut, new_ut, 1)

    old_tok_assign = "            per_item_total_tokens_lazy[orig_t] = float(tok_lazy_i) + float(spec_tok_i)"
    new_tok_assign = (
        "            per_item_total_tokens_lazy[orig_t] = float(tok_lazy_i) + float(spec_tok_i)\n"
        "            if item_traces[orig_t] is not None:\n"
        "                item_traces[orig_t]['tokens_lazy'] = float(tok_lazy_i)"
    )
    assert old_tok_assign in src
    src = src.replace(old_tok_assign, new_tok_assign, 1)

    old_ret = '        "mean_queue_len": float(np.mean(queue_trace)),'
    new_ret = '        "mean_queue_len": float(np.mean(queue_trace)),\n        "max_queue_len": float(np.max(queue_trace)) if queue_trace else 0.0,\n        "item_trace": item_traces,'
    assert old_ret in src
    src = src.replace(old_ret, new_ret, 1)

    ns = dict(ctrl.__dict__)
    ns["solve_3action_mdp_shadow_prices"] = solve_netvoi_owndp
    ns["KLPBDExactPeriodicController"] = KLPBDExactPeriodicController
    exec(src, ns)
    return ns["simulate_stream"]


AUDIT_SIM = _make_audit_sim()


def _load_all_suites() -> Dict[str, List[Dict[str, Any]]]:
    pub = [d for d in get_primary_public_domains() if d["is_primary4"]]

    def _load_blind(mode: str) -> List[Dict[str, Any]]:
        out = []
        front = "dsv41flash" if mode == "B" else "qwen8b"
        for dn, slug in (("MediQ_Blind", "mediq_blind"), ("ContractNLI_Blind", "contractnli_blind"), ("ShARC_Blind", "sharc_blind"), ("TauBench_Blind", "taubench_blind")):
            cp, tp = load_traj_split(ACL_TRAJ_DIR / f"blind_{slug}__{front}.json")
            rok = rgr = rtok = rtok_u = None
            if mode == "A":
                _, sp_t = load_traj_split(ACL_TRAJ_DIR / f"blind_{slug}__dsv41flash.json")
                rok, rgr = _real_spec_maps(sp_t)
                rtok, rtok_u = build_real_specialist_token_maps(sp_t)
            out.append({
                "name": dn, "cp": cp, "tp": tp, "rok": rok, "rgr": rgr, "rtok": rtok, "rtok_u": rtok_u,
                "cb_std": HeldOutCalibrator(cp, stratify_post_clear=False),
                "cb_heb": make_heb_calibrator(cp, kappa=8.0),
            })
        return out

    return {"Public_4": pub, "Blind_Setup_B": _load_blind("B"), "Blind_Setup_A": _load_blind("A")}


def _tune_cal_thresholds(dom: Dict[str, Any], cap: int, di: int) -> Tuple[float, int]:
    cp = dom["cp"]
    cb = dom["cb_std"]
    best_tau = 0.45
    best_u_e = -1e18
    for tau in ENT_CANDS:
        cb._tuned_ent_tau = tau
        r = AUDIT_SIM("Entropy-ASK (Cal-Tuned)", cp, cb, capacity=cap, drain_interval=di, drift_mode="none", c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True, cal_probed=cp)
        if r["mean_utility"] > best_u_e:
            best_u_e = r["mean_utility"]
            best_tau = tau

    best_m = 2
    best_u_d = -1e18
    for m_v in MAJ_CANDS:
        cb._tuned_maj_m = m_v
        r = AUDIT_SIM("Consensus-DEFER (Cal-Tuned)", cp, cb, capacity=cap, drain_interval=di, drift_mode="none", c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True, cal_probed=cp)
        if r["mean_utility"] > best_u_d:
            best_u_d = r["mean_utility"]
            best_m = m_v
    return best_tau, best_m


def main() -> None:
    t0 = time.time()
    suites = _load_all_suites()
    checks = [
        ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", True, FAST_UNIFIED_COVOI_SIM),
        ("Entropy-ASK (Fixed 0.45)", "Entropy-ASK (Proxy)", False, FAST_NATIVE_EXACT_SIM),
        ("Entropy-ASK (Cal-Tuned)", "Entropy-ASK (Cal-Tuned)", False, AUDIT_SIM),
        ("Consensus-DEFER (Fixed <3)", "Consensus-DEFER (Proxy)", False, FAST_NATIVE_EXACT_SIM),
        ("Consensus-DEFER (Cal-Tuned)", "Consensus-DEFER (Cal-Tuned)", False, AUDIT_SIM),
        ("NetVoI+DP (SharedDP)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)", False, FAST_EXACT_STATIC_SIM),
        ("NetVoI+OwnDP", "ACL-2026-VoI (Live)+Full-Defer+OwnDP (2C-Self)", False, AUDIT_SIM),
        ("KL-PBD+ (Geom b_max=12)", "KL-PBD+ (Warm, 2C)", False, FAST_EXACT_STATIC_SIM),
        ("KL-PBD+ (Periodic b_max=22)", "KL-PBD+ExactPeriodic", False, AUDIT_SIM),
    ]

    res: Dict[str, Any] = {"meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_seeds": N_SEEDS, "api_spend_rmb": 0.0}, "suites": {}}
    for sk, doms in suites.items():
        print(f"\n=== Fidelity Audit: {sk} ===")
        macro_main = {c[0]: [] for c in checks}
        macro_all3 = {c[0]: [] for c in checks}
        cells = {}
        for d in doms:
            streams = make_paired_streams(d["tp"], n_seeds=N_SEEDS)
            for cap_lbl, cap, di in CAPS:
                tau, maj_m = _tune_cal_thresholds(d, cap, di)
                d["cb_std"]._tuned_ent_tau = tau
                d["cb_std"]._tuned_maj_m = maj_m
                ck = f"{d['name']}__{cap_lbl}"
                cells[ck] = {"tuned_ent_tau": tau, "tuned_maj_m": maj_m, "methods": {}}
                for disp, sim_m, use_heb, sim_fn in checks:
                    cb = d["cb_heb"] if use_heb else d["cb_std"]
                    met, _ = run_paired_seeds(
                        sim_m, streams, cb, d["cp"],
                        cap=cap, di=di, c_ask=1.5, gamma_queue=0.85,
                        real_ok=d["rok"], protocol="independent_clarify",
                        real_ok_uncl=d["rgr"], real_tok=d["rtok"], real_tok_uncl=d["rtok_u"],
                        sim_fn=sim_fn,
                    )
                    cells[ck]["methods"][disp] = {
                        "mean_utility": round(float(met["mean_utility"]), 4),
                        "mand_recall_pct": round(float(met["scope_escalation_recall_pct"]), 2),
                        "mean_queue_len": round(float(met["mean_queue_len"]), 3),
                    }
                    macro_all3[disp].append(float(met["mean_utility"]))
                    if cap_lbl in ("2/2", "1/3"):
                        macro_main[disp].append(float(met["mean_utility"]))

        m_main_mean = {k: round(float(np.mean(v)), 3) for k, v in macro_main.items()}
        m_all3_mean = {k: round(float(np.mean(v)), 3) for k, v in macro_all3.items()}
        res["suites"][sk] = {"macro_main_22_13": m_main_mean, "macro_all_3_caps": m_all3_mean, "cells": cells}
        print(f"  [{sk} Main] {m_main_mean}")

    res["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown report
    md = [
        "# Baseline Reproduction Fidelity & 0-API Sensitivity Audit",
        "",
        f"- **Generated**: `{res['meta']['timestamp']}` | **Elapsed**: `{res['meta']['elapsed_sec']:.1f}s` | **Live API Spend**: `RMB 0.00`",
        "",
        "## 1. Quantitative Before-vs-After Impact on Macro-4 Mean Utility (`20` Paired Seeds)",
        "",
        "| Suite & Regime | Entropy-ASK Fixed -> Cal-Tuned | Consensus-DEFER Fixed -> Cal-Tuned | NetVoI+DP SharedDP -> True OwnDP | KL-PBD+ Geom(b=12) -> Exact Periodic(b=22) | **CoVoI (Ref)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sk, slbl in (("Public_4", "Public-4"), ("Blind_Setup_B", "Blind Setup B"), ("Blind_Setup_A", "Blind Setup A")):
        for sl, sllbl in (("macro_main_22_13", "Main {2/2,1/3}"), ("macro_all_3_caps", "All 3 Caps")):
            m = res["suites"][sk][sl]
            d_ent = m["Entropy-ASK (Cal-Tuned)"] - m["Entropy-ASK (Fixed 0.45)"]
            d_drm = m["Consensus-DEFER (Cal-Tuned)"] - m["Consensus-DEFER (Fixed <3)"]
            d_net = m["NetVoI+OwnDP"] - m["NetVoI+DP (SharedDP)"]
            d_kl = m["KL-PBD+ (Periodic b_max=22)"] - m["KL-PBD+ (Geom b_max=12)"]
            md.append(
                f"| {slbl} {sllbl} | {m['Entropy-ASK (Fixed 0.45)']:.3f} -> {m['Entropy-ASK (Cal-Tuned)']:.3f} ({d_ent:+.3f}) | "
                f"{m['Consensus-DEFER (Fixed <3)']:.3f} -> {m['Consensus-DEFER (Cal-Tuned)']:.3f} ({d_drm:+.3f}) | "
                f"{m['NetVoI+DP (SharedDP)']:.3f} -> {m['NetVoI+OwnDP']:.3f} ({d_net:+.3f}) | "
                f"{m['KL-PBD+ (Geom b_max=12)']:.3f} -> {m['KL-PBD+ (Periodic b_max=22)']:.3f} ({d_kl:+.3f}) | **{m['CoVoI']:.3f}** |"
            )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Fidelity Audit Done] Wrote {OUT_JSON.name} & {OUT_MD.name} in {res['meta']['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
