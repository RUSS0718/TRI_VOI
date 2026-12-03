# -*- coding: utf-8 -*-
"""T2 Self-Consistent Stage-2 OFF + Numba-Accelerated Exact Bellman DP + Unified Simulator Factories.

Zero edits to frozen core files (`controller.py`, `external_baselines.py`, `covoi_unified.py`).

Provides:
  1. `solve_3action_mdp_shadow_prices_fast`: `@numba.njit` exact drop-in replacement for
     `controller.solve_3action_mdp_shadow_prices` (`max_abs_diff < 1e-12`), plus support for
     `policy_mode="s2_off_self_consistent"`.
  2. `SelfConsistentS2OffCalibrator`: held-out calibrator that merges Stage-2 non-missing outcomes
     (`obs_missing=True, post_missing=False`) without ever reading `post_ovr_conf`, with matching
     optional HEB (`kappa=8.0`) shrinkage toward the 1D parent bucket.
  3. `make_fast_exact_sim`: exact periodic-drain simulator factory using Numba DP, preserving
     bit-level parity with `covoi_unified` and adding complete hard-budget (`max_defers`) enforcement
     across all deferral paths (including `ASK -> DEFER`) while keeping `ACT` and `ASK -> ACT` legal.
  4. `make_s2off_self_consistent_sim`: self-consistent Stage-2 OFF simulator whose calibration,
     pre-ASK planning, Bellman DP, execution, and optional 2-bin online Pi update never touch
     `post_ovr_conf` and cleanly disable Online Guard.
"""

from __future__ import annotations

import copy
import inspect
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numba
import numpy as np

import controller as ctrl
from controller import HeldOutCalibrator, _is_self_act_correct
from covoi_unified import clone_1d_merged


@numba.njit(cache=True)
def _dp_bellman_core(
    H: int,
    di: int,
    cap: int,
    q_max: int,
    gamma_queue: float,
    c_ask: float,
    u_def_std_0: float,
    policy_id: int,  # 0=tri_voi, 1=cascade, 2=joint_greedy, 3=s2_off_self_consistent
    w_arr: np.ndarray,
    om_arr: np.ndarray,
    u_act_arr: np.ndarray,
    u_clear_arr: np.ndarray,
    u_ovr_arr: np.ndarray,
    u_no_act_arr: np.ndarray,
    p_res_arr: np.ndarray,
    p_ovra_arr: np.ndarray,
    p_no_arr: np.ndarray,
    u_def_pre_base_arr: np.ndarray,
) -> np.ndarray:
    """Exact finite-horizon periodic-drain 3-action Bellman DP over [h, phase, q_pre]."""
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
                    if om_arr[bi] != 0:
                        c_stay = u_clear_arr[bi] + v_stay
                        n_stay = u_no_act_arr[bi] + v_stay
                        c_best = c_stay if c_stay >= u_def_post else u_def_post
                        n_best = n_stay if n_stay >= u_def_pre else u_def_pre
                        if policy_id == 3:  # s2_off_self_consistent (2-branch merged)
                            val_ask = p_res_arr[bi] * c_best + p_no_arr[bi] * n_best - c_ask
                            best_b = val_act if val_act >= u_def_pre else u_def_pre
                            if val_ask > best_b:
                                best_b = val_ask
                            total_v += w_b * best_b
                        else:
                            o_stay = u_ovr_arr[bi] + v_stay
                            o_best = o_stay if o_stay >= u_def_post else u_def_post
                            val_ask = (
                                p_res_arr[bi] * c_best
                                + p_ovra_arr[bi] * o_best
                                + p_no_arr[bi] * n_best
                                - c_ask
                            )
                            if policy_id == 1:  # cascade
                                total_v += w_b * val_ask
                            elif policy_id == 2:  # joint_greedy
                                val_ask_jg = (
                                    p_res_arr[bi] * u_clear_arr[bi]
                                    + p_ovra_arr[bi] * u_ovr_arr[bi]
                                    + p_no_arr[bi] * u_no_act_arr[bi]
                                    - c_ask
                                ) + v_stay
                                best_b = val_act if val_act >= u_def_pre else u_def_pre
                                if val_ask_jg > best_b:
                                    best_b = val_ask_jg
                                total_v += w_b * best_b
                            else:  # tri_voi
                                best_b = val_act if val_act >= u_def_pre else u_def_pre
                                if val_ask > best_b:
                                    best_b = val_ask
                                total_v += w_b * best_b
                    else:
                        best_b = val_act if val_act >= u_def_pre else u_def_pre
                        total_v += w_b * best_b
                v_cur[ph, q_pre] = total_v
            if ph == 0 and cap > 0:
                val0 = v_cur[ph, q_start]
                for q_z in range(q_start):
                    v_cur[ph, q_z] = val0
    return hist


def solve_3action_mdp_shadow_prices_fast(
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
    use_self_signal: bool = False,
    policy_mode: str = "tri_voi",
) -> Any:
    """Exact Numba drop-in for `controller.solve_3action_mdp_shadow_prices`."""
    q_max = int(q_max)
    if q_max < 1:
        raise ValueError(f"q_max must be >= 1, got {q_max}")
    cap = int(capacity)
    if cap < 0:
        raise ValueError(f"capacity must be >= 0, got {capacity}")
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
            if use_self_signal:
                p_res, p_ovra, p_no = calibrator.get_post_ask_probs_self(om, op)
                p_clear = calibrator.get_p_post_clear_self(op)
                p_ni = calibrator.p_post_no_info_self
                p_ovr = calibrator.get_p_post_ovr_self(op)
            else:
                p_res, p_ovra, p_no = calibrator.get_post_ask_probs(om, op)
                p_clear = calibrator.get_p_post_clear(op)
                p_ni = calibrator.p_post_no_info
                p_ovr = calibrator.get_p_post_ovr(op)
        else:
            p_act = 0.85 if (not om and not op) else (0.35 if op else 0.55)
            p_res, p_ovra, p_no = ((0.45, 0.45, 0.10) if op else (0.85, 0.05, 0.10)) if om else (0.0, 0.0, 1.0)
            p_clear, p_ovr, p_ni = 0.88, 0.40, 0.65

        u_act = p_act * r_ok + (1.0 - p_act) * r_err
        u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err
        u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err
        u_no_act = (p_ni * r_ok + (1.0 - p_ni) * r_err) if om else u_act
        p_rw = (p_res + p_ovra) if (om and unclarified_spec_penalty) else 0.0
        u_def_pre_base = ((1.0 - p_rw) * u_def_std_0 + p_rw * u_def_rw_0) if p_rw > 0.0 else u_def_std_0

        w_arr[idx] = float(w_b)
        om_arr[idx] = 1 if om else 0
        u_act_arr[idx] = float(u_act)
        u_clear_arr[idx] = float(u_clear)
        u_ovr_arr[idx] = float(u_ovr)
        u_no_act_arr[idx] = float(u_no_act)
        p_res_arr[idx] = float(p_res)
        p_ovra_arr[idx] = float(p_ovra)
        p_no_arr[idx] = float(p_no)
        u_def_pre_base_arr[idx] = float(u_def_pre_base)

    pm_map = {
        "tri_voi": 0,
        "cascade": 1,
        "joint_greedy": 2,
        "s2_off_self_consistent": 3,
    }
    pid = pm_map.get(str(policy_mode), 0)
    hist = _dp_bellman_core(
        H, di, cap, q_max, float(gamma_queue), float(c_ask), float(u_def_std_0), pid,
        w_arr, om_arr, u_act_arr, u_clear_arr, u_ovr_arr, u_no_act_arr,
        p_res_arr, p_ovra_arr, p_no_arr, u_def_pre_base_arr,
    )
    return hist if return_all_horizons else hist[-1]


class SelfConsistentS2OffCalibrator:
    """Held-out calibrator for T2 Self-Consistent Stage-2 OFF.

    Merges all Stage-2 non-missing outcomes (`obs_missing=True, post_missing=False`) into
    one observable state `resolved` and NEVER accesses `post_ovr_conf`.
    """

    def __init__(
        self,
        cal_probed: List[Dict[str, Any]],
        *,
        k: float = 2.0,
        kappa_heb: float = 8.0,
        use_heb: bool = True,
    ):
        self.stratify_post_clear = False
        self.stratify_post_ovr = False
        self.has_oracle_calib = False
        self.k = float(k)
        self.kappa_heb = float(kappa_heb)
        self.use_heb = bool(use_heb)

        coarse_stats = defaultdict(lambda: [0, 0])
        post_merged_self = [0, 0]
        post_no_info_self = [0, 0]
        two_stats_self = defaultdict(lambda: [0, 0])  # [n_resolved, n_still_missing]

        for r in cal_probed:
            it_cal = r["item"]
            m_flag = bool(r["obs_missing"])
            p_flag = bool(r["obs_pot_ovr"])
            pm_flag = bool(r["post_missing"]) if "post_missing" in r else bool(m_flag)
            rk = (m_flag, p_flag)
            coarse_stats[rk][1] += 1
            if _is_self_act_correct(it_cal, r["greedy_ans"]):
                coarse_stats[rk][0] += 1

            if m_flag:
                if pm_flag:
                    post_no_info_self[1] += 1
                    if _is_self_act_correct(it_cal, r["post_ans"]):
                        post_no_info_self[0] += 1
                    two_stats_self[rk][1] += 1
                else:
                    post_merged_self[1] += 1
                    if _is_self_act_correct(it_cal, r["post_ans"]):
                        post_merged_self[0] += 1
                    two_stats_self[rk][0] += 1
            else:
                two_stats_self[rk][1] += 1

        # Pre-ASK 2D probabilities + optional HEB (identical formula to HeldOutCalibrator + make_heb_calibrator)
        coarse_2d: Dict[Tuple[bool, bool], float] = {}
        for om in (False, True):
            for op in (False, True):
                ck = (om, op)
                ok, tot = coarse_stats[ck]
                prior_c = 0.85 if ck == (False, False) else (0.35 if op else 0.55)
                coarse_2d[ck] = (ok + self.k * prior_c) / (tot + self.k)

        self.p_post_merged_self = (
            (post_merged_self[0] + self.k * 0.75) / (post_merged_self[1] + self.k)
            if (post_merged_self[1] + self.k) > 0
            else 0.75
        )
        self.p_post_no_info_self = (
            (post_no_info_self[0] + self.k * 0.65) / (post_no_info_self[1] + self.k)
            if (post_no_info_self[1] + self.k) > 0
            else 0.65
        )

        # Compatibility aliases (identical merged probability on both slots, never from post_ovr_conf)
        self.p_post_clear_self = self.p_post_merged_self
        self.p_post_ovr_self = self.p_post_merged_self
        self.p_post_clear = self.p_post_merged_self
        self.p_post_ovr = self.p_post_merged_self
        self.p_post_no_info = self.p_post_no_info_self

        # 2-branch post-ASK transition probs: (p_resolved, 0.0, p_still_missing)
        tri_2d: Dict[Tuple[bool, bool], Tuple[float, float, float]] = {}
        for om in (False, True):
            for op in (False, True):
                rk = (om, op)
                if not om:
                    tri_2d[rk] = (0.0, 0.0, 1.0)
                else:
                    s_res, s_no = two_stats_self[rk]
                    denom = s_res + s_no + self.k
                    p_r = (s_res + self.k * 0.90) / denom if denom > 0 else 0.90
                    p_n = (s_no + self.k * 0.10) / denom if denom > 0 else 0.10
                    tri_2d[rk] = (p_r, 0.0, p_n)

        if self.use_heb:
            # Exact same 1D parent shrinkage structure as covoi_unified.make_heb_calibrator
            c_1d = defaultdict(lambda: [0, 0])
            t_1d = defaultdict(lambda: [0, 0])
            counts_2d: Dict[Tuple[bool, bool], int] = {}
            for r in cal_probed:
                om = bool(r["obs_missing"])
                op = bool(r["obs_pot_ovr"])
                counts_2d[(om, op)] = counts_2d.get((om, op), 0) + 1
                u = om or op
                pk = (u, False)
                c_1d[pk][1] += 1
                if _is_self_act_correct(r["item"], r["greedy_ans"]):
                    c_1d[pk][0] += 1
                pm = bool(r["post_missing"]) if "post_missing" in r else bool(om)
                if om:
                    if pm:
                        t_1d[pk][1] += 1
                    else:
                        t_1d[pk][0] += 1
                else:
                    t_1d[pk][1] += 1

            coarse_1d: Dict[Tuple[bool, bool], float] = {}
            tri_1d: Dict[Tuple[bool, bool], Tuple[float, float, float]] = {}
            for pk in ((False, False), (True, False)):
                ok1, tot1 = c_1d[pk]
                prior_c1 = 0.85 if pk == (False, False) else 0.55
                coarse_1d[pk] = (ok1 + self.k * prior_c1) / (tot1 + self.k)
                if not pk[0]:
                    tri_1d[pk] = (0.0, 0.0, 1.0)
                else:
                    r1, n1 = t_1d[pk]
                    d1 = r1 + n1 + self.k
                    tri_1d[pk] = ((r1 + self.k * 0.90) / d1, 0.0, (n1 + self.k * 0.10) / d1) if d1 > 0 else (0.90, 0.0, 0.10)

            self.coarse_p_act = {}
            self.tri_probs_self = {}
            for om in (False, True):
                for op in (False, True):
                    k2 = (om, op)
                    pk = (om or op, False)
                    n_b = counts_2d.get(k2, 0)
                    w = n_b / (n_b + self.kappa_heb) if (n_b + self.kappa_heb) > 0 else 0.0
                    self.coarse_p_act[k2] = w * coarse_2d[k2] + (1.0 - w) * coarse_1d.get(pk, coarse_2d[k2])
                    if om:
                        t2 = tri_2d[k2]
                        t1 = tri_1d.get(pk, t2)
                        p_res_m = w * t2[0] + (1.0 - w) * t1[0]
                        p_no_m = w * t2[2] + (1.0 - w) * t1[2]
                        self.tri_probs_self[k2] = (p_res_m, 0.0, p_no_m)
                    else:
                        self.tri_probs_self[k2] = (0.0, 0.0, 1.0)
        else:
            self.coarse_p_act = dict(coarse_2d)
            self.tri_probs_self = dict(tri_2d)

        self.tri_probs = dict(self.tri_probs_self)

    def get_post_ask_probs_self(self, obs_m: bool, obs_p: bool) -> Tuple[float, float, float]:
        return self.tri_probs_self.get((bool(obs_m), bool(obs_p)), (0.90, 0.0, 0.10) if obs_m else (0.0, 0.0, 1.0))

    def get_post_ask_probs(self, obs_m: bool, obs_p: bool) -> Tuple[float, float, float]:
        return self.get_post_ask_probs_self(obs_m, obs_p)

    def get_p_post_clear_self(self, obs_p: bool) -> float:
        return self.p_post_merged_self

    def get_p_post_ovr_self(self, obs_p: bool) -> float:
        return self.p_post_merged_self

    def get_p_post_clear(self, obs_p: bool) -> float:
        return self.p_post_merged_self

    def get_p_post_ovr(self, obs_p: bool) -> float:
        return self.p_post_merged_self


def make_heb_s2off_calibrator(cp: List[Dict[str, Any]], kappa: float = 8.0) -> SelfConsistentS2OffCalibrator:
    """Fit HEB calibrator for Self-Consistent Stage-2 OFF (zero reads of `post_ovr_conf`)."""
    return SelfConsistentS2OffCalibrator(cp, k=2.0, kappa_heb=float(kappa), use_heb=True)


def _strip_trace_post_ovr_fields(src: str) -> str:
    """Helper used only when keeping trace structure compatible without reading post_ovr_conf."""
    return src


def make_fast_exact_sim(
    *,
    enable_online_guard: bool = True,
    enable_online_pi: bool = True,
    apply_online_to_baselines: bool = False,
    native_only: bool = False,
    guard_lam: float = 0.90,
    guard_prior_a: float = 2.0,
    guard_prior_b: float = 1.0,
    guard_min_obs: int = 4,
    pi_lam: float = 0.94,
    pi_prior_w: float = 8.0,
    s2_off: bool = False,
    max_defers: Optional[int] = None,
    r_err_val: Optional[float] = None,
    fast_dp: bool = True,
    record_trace: bool = True,
):
    """Build exact periodic-drain `simulate_stream` with Numba DP & full T5 hard-budget enforcement."""
    src = inspect.getsource(ctrl.simulate_stream)

    if not native_only:
        old_pfb = "    pending_fb: List[Tuple[int, str, bool]] = []"
        new_pfb = (
            "    pending_fb: List[Tuple[int, str, bool]] = []\n"
            "    pending_s2_fb: List[Tuple[int, bool]] = []\n"
            f"    s2_eta_tracker = DiscountedBetaTracker(alpha0={float(guard_prior_a)}, beta0={float(guard_prior_b)}, lam={float(guard_lam)})\n"
            "    s2_obs_cnt = 0\n"
            "    pi_online_counts: Dict[Tuple[bool, bool], List[float]] = {}"
        )
        assert old_pfb in src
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
        assert old_flush in src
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
        assert old_probs in src
        src = src.replace(old_probs, new_probs, 1)

        old_else_probs = (
            "                p_res, p_ovra, p_no = ((0.45, 0.45, 0.10) if obs_p else (0.85, 0.05, 0.10)) if obs_m else (0.0, 0.0, 1.0)\n"
            "                p_clear, p_ovr, p_ni = 0.88, 0.40, 0.65"
        )
        new_else_probs = old_else_probs + "\n                p_ovr_eff = p_ovr"
        assert old_else_probs in src
        src = src.replace(old_else_probs, new_else_probs, 1)

        # Keep exact parity with covoi_unified for CoVoI & Joint-Greedy+OwnDP
        old_uovr = "            u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err"
        new_uovr = "            u_ovr = (p_ovr_eff if use_self_mdp else p_ovr) * r_ok + (1.0 - (p_ovr_eff if use_self_mdp else p_ovr)) * r_err"
        assert old_uovr in src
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
        if s2_off:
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
                '                elif (not use_self_mdp) and rec["post_ovr_conf"]:\n'
                "                    u_act_post = p_ovr * r_ok + (1.0 - p_ovr) * r_err\n"
                "                elif False:\n"
                "                    pass"
            )
        else:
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
        assert old_ask_enter in src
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
        assert old_push in src
        src = src.replace(old_push, new_push, 1)

    # Exact periodic-drain completion clock
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    assert old1 in src and old2 in src
    new1 = "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    new2 = "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    src = src.replace(old1, new1, 1).replace(old2, new2, 1)

    if (not native_only) and apply_online_to_baselines:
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
        assert old_cc in src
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
            '            if can_ask and u_ask_myopic > max(u_act, u_def):'
        )
        new_jg = (
            f'            if {bool(enable_online_pi)} and obs_m:\n'
            '                _pk = (bool(obs_m), bool(obs_p))\n'
            '                if _pk not in pi_online_counts:\n'
            f'                    pi_online_counts[_pk] = [p_res * {float(pi_prior_w)}, p_ovra * {float(pi_prior_w)}, p_no * {float(pi_prior_w)}]\n'
            '                _cs = pi_online_counts[_pk]\n'
            '                _ct = max(1e-9, _cs[0] + _cs[1] + _cs[2])\n'
            '                p_res, p_ovra, p_no = _cs[0] / _ct, _cs[1] / _ct, _cs[2] / _ct\n'
            '            u_act = p_act * r_ok + (1.0 - p_act) * r_err\n'
            '            u_clear = p_clear * r_ok + (1.0 - p_clear) * r_err\n'
            '            u_ovr = p_ovr * r_ok + (1.0 - p_ovr) * r_err\n'
            '            u_no_act = (p_ni * r_ok + (1.0 - p_ni) * r_err) if obs_m else u_act\n'
            '            jg_use_mdp = ("+MDP" in method) or ("+OwnDP" in method)\n'
            '            pol_mode = "joint_greedy" if "OwnDP" in method else "tri_voi"\n'
            '            m_best, u_def = best_specialist_util(use_externality=use_ext_flag, use_mdp=jg_use_mdp, use_self_sig=True, policy_mode=pol_mode)\n'
            '            u_ask_myopic = p_res * u_clear + p_ovra * u_ovr + p_no * u_no_act - c_ask\n'
            '            if can_ask and u_ask_myopic > max(u_act, u_def):\n'
            f'                if {bool(enable_online_pi)} and obs_m:\n'
            '                    _pk = (bool(obs_m), bool(obs_p))\n'
            '                    _sm_jg = bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)\n'
            '                    if _pk in pi_online_counts:\n'
            f'                        pi_online_counts[_pk][0] *= {float(pi_lam)}\n'
            f'                        pi_online_counts[_pk][1] *= {float(pi_lam)}\n'
            f'                        pi_online_counts[_pk][2] *= {float(pi_lam)}\n'
            '                        if _sm_jg:\n'
            '                            pi_online_counts[_pk][2] += 1.0\n'
            '                        elif rec["post_ovr_conf"]:\n'
            '                            pi_online_counts[_pk][1] += 1.0\n'
            '                        else:\n'
            '                            pi_online_counts[_pk][0] += 1.0'
        )
        assert old_jg in src
        src = src.replace(old_jg, new_jg, 1)

    if max_defers is not None:
        mdef = int(max_defers)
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
            f"            if defer_cnt >= {mdef}:\n"
            '                return list(queues.keys())[0], -1e9\n'
            "            eff_r_ok = r_ok if r_ok_override is None else float(r_ok_override)"
        )
        assert old_bsu in src
        src = src.replace(old_bsu, new_bsu, 1)

        old_bsu_pre = (
            "            if (not unclarified_spec_penalty) or p_rework <= 0.0:"
        )
        new_bsu_pre = (
            f"            if defer_cnt >= {mdef}:\n"
            '                return list(queues.keys())[0], -1e9\n'
            "            if (not unclarified_spec_penalty) or p_rework <= 0.0:"
        )
        assert old_bsu_pre in src
        src = src.replace(old_bsu_pre, new_bsu_pre, 1)

        old_kl_def = "            if kl_ctrl.should_defer(rec, queues[m_best], n - t, r_ok, r_err, trackers[m_best].mean()):"
        new_kl_def = f"            if (defer_cnt < {mdef}) and kl_ctrl.should_defer(rec, queues[m_best], n - t, r_ok, r_err, trackers[m_best].mean()):"
        assert old_kl_def in src
        src = src.replace(old_kl_def, new_kl_def, 1)

        # Final post-decision invariant cap so NO DEFER path (including ASK->DEFER) can exceed max_defers
        old_imm = (
            "        # Online arrival-rate EMA update (traffic intensity tracker)\n"
            "        for m in queues:"
        )
        new_imm = (
            f"        if defer_cnt >= {mdef} and did_defer:\n"
            "            did_defer = False\n"
            '            final_ans = rec["post_ans"] if did_ask else rec["greedy_ans"]\n\n'
            "        # Online arrival-rate EMA update (traffic intensity tracker)\n"
            "        for m in queues:"
        )
        assert old_imm in src
        src = src.replace(old_imm, new_imm, 1)

    if r_err_val is not None:
        old_r1 = 'r_err = -20.0 if (asymmetric_risk and it["domain"] in ("ClinicalTriage", "FinCompliance")) else -10.0'
        old_r2 = 'r_err_i = -20.0 if (asymmetric_risk and item_it["domain"] in ("ClinicalTriage", "FinCompliance")) else -10.0'
        assert old_r1 in src and old_r2 in src
        src = src.replace(old_r1, f"r_err = {float(r_err_val)}", 1).replace(old_r2, f"r_err_i = {float(r_err_val)}", 1)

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
    new_ret = '        "mean_queue_len": float(np.mean(queue_trace)),\n        "max_queue_len": float(np.max(queue_trace)) if queue_trace else 0.0,'
    if record_trace:
        new_ret += '\n        "item_trace": item_traces,'
    assert old_ret in src
    src = src.replace(old_ret, new_ret, 1)

    ns: Dict[str, Any] = dict(ctrl.__dict__)
    if fast_dp:
        ns["solve_3action_mdp_shadow_prices"] = solve_3action_mdp_shadow_prices_fast
    exec(src, ns)
    return ns["simulate_stream"]


def make_s2off_self_consistent_sim(
    *,
    enable_online_pi: bool = False,
    pi_lam: float = 0.94,
    pi_prior_w: float = 8.0,
    max_defers: Optional[int] = None,
    r_err_val: Optional[float] = None,
    fast_dp: bool = True,
    record_trace: bool = True,
):
    """Build Self-Consistent Stage-2 OFF simulator (T2).

    Strict structural properties:
      1. Expects `SelfConsistentS2OffCalibrator` (p_ovra=0, p_post_merged from `not post_missing`).
      2. Uses `policy_mode='s2_off_self_consistent'` 2-branch Bellman DP (`fast_dp=True` uses Numba).
      3. Never accesses `post_ovr_conf` in calibration, DP, pre-ASK VOI, execution, or online updates.
      4. Online Guard is completely inactive; when `enable_online_pi=True`, updates strictly 2 bins
         `[resolved, still_missing]` on executed `ASK`.
      5. Stage-1 DEFER and Stage-2 merged-branch DEFER remain legal.
    """
    src = inspect.getsource(ctrl.simulate_stream)

    # Inject 2-bin online Pi tracker (zero s2_eta_tracker, zero post_ovr_conf)
    old_pfb = "    pending_fb: List[Tuple[int, str, bool]] = []"
    new_pfb = (
        "    pending_fb: List[Tuple[int, str, bool]] = []\n"
        "    pi_online_counts: Dict[Tuple[bool, bool], List[float]] = {}"
    )
    assert old_pfb in src
    src = src.replace(old_pfb, new_pfb, 1)

    # Exact periodic-drain completion clock
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    assert old1 in src and old2 in src
    new1 = "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    new2 = "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval"
    src = src.replace(old1, new1, 1).replace(old2, new2, 1)

    # Switch Tri-VoI-MDP block to strict 2-branch self-consistent OFF (zero reads of post_ovr_conf)
    old_probs = (
        "                if use_self_mdp:\n"
        "                    p_res, p_ovra, p_no = calibrator.get_post_ask_probs_self(obs_m, obs_p)\n"
        "                    p_clear = calibrator.get_p_post_clear_self(obs_p)\n"
        "                    p_ni = calibrator.p_post_no_info_self\n"
        "                    p_ovr = calibrator.get_p_post_ovr_self(obs_p)"
    )
    new_probs = (
        "                if use_self_mdp:\n"
        "                    p_res, _, p_no = calibrator.get_post_ask_probs_self(obs_m, obs_p)\n"
        "                    p_ovra = 0.0\n"
        "                    p_clear = calibrator.get_p_post_clear_self(obs_p)\n"
        "                    p_ni = calibrator.p_post_no_info_self\n"
        "                    p_ovr = p_clear\n"
        f"                    if {bool(enable_online_pi)} and obs_m:\n"
        "                        _pk = (bool(obs_m), bool(obs_p))\n"
        "                        if _pk not in pi_online_counts:\n"
        f"                            pi_online_counts[_pk] = [p_res * {float(pi_prior_w)}, 0.0, p_no * {float(pi_prior_w)}]\n"
        "                        _cs = pi_online_counts[_pk]\n"
        "                        _ct = max(1e-9, _cs[0] + _cs[2])\n"
        "                        p_res, p_ovra, p_no = _cs[0] / _ct, 0.0, _cs[2] / _ct"
    )
    assert old_probs in src
    src = src.replace(old_probs, new_probs, 1)

    # Route MDP DP policy_mode inside best_specialist_util and pre_ask for Tri-VoI-MDP to "s2_off_self_consistent"
    old_pol_pre = "            m_best, u_def_pre = best_specialist_util_pre_ask(use_externality=use_ext_flag, p_rework=p_rework, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp)"
    old_pol_post = "            _, u_def_post = best_specialist_util(use_externality=use_ext_flag, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp)"
    new_pol_pre = '            m_best, u_def_pre = best_specialist_util_pre_ask(use_externality=use_ext_flag, p_rework=p_rework, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp, policy_mode="s2_off_self_consistent")'
    new_pol_post = '            _, u_def_post = best_specialist_util(use_externality=use_ext_flag, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp, policy_mode="s2_off_self_consistent")'
    assert old_pol_pre in src and old_pol_post in src
    src = src.replace(old_pol_pre, new_pol_pre, 1).replace(old_pol_post, new_pol_post, 1)

    # Also update 2-branch u_ask_raw and 2-branch post-ASK execution (zero access to post_ovr_conf)
    old_uask = (
        "            u_ask_raw = (\n"
        "                (\n"
        "                    p_res * max(u_clear, u_def_post)\n"
        "                    + p_ovra * max(u_ovr, u_def_post)\n"
        "                    + p_no * max(u_no_act, u_def_pre)\n"
        "                    - c_ask\n"
        "                    - lat_pen\n"
        "                )\n"
        "                if obs_m\n"
        "                else -1e9\n"
        "            )"
    )
    new_uask = (
        "            u_ask_raw = (\n"
        "                (\n"
        "                    p_res * max(u_clear, u_def_post)\n"
        "                    + p_no * max(u_no_act, u_def_pre)\n"
        "                    - c_ask\n"
        "                    - lat_pen\n"
        "                )\n"
        "                if obs_m\n"
        "                else -1e9\n"
        "            )"
    )
    assert old_uask in src
    src = src.replace(old_uask, new_uask, 1)

    old_ask_enter = (
        "            if u_ask > max(u_act, u_def_pre):\n"
        "                did_ask = True\n"
        '                still_missing = (bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)) if use_self_mdp else (not rec["oracle_revealed"])\n'
        "                if still_missing:\n"
        "                    u_act_post = p_ni * r_ok + (1.0 - p_ni) * r_err\n"
        "                    m_best2, u_def2 = best_specialist_util_pre_ask(use_externality=use_ext_flag, p_rework=p_rework, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp)\n"
        '                elif rec["post_ovr_conf"]:\n'
        "                    u_act_post = p_ovr * r_ok + (1.0 - p_ovr) * r_err\n"
        "                    m_best2, u_def2 = best_specialist_util(use_externality=use_ext_flag, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp)\n"
        "                else:\n"
        "                    u_act_post = p_clear * r_ok + (1.0 - p_clear) * r_err\n"
        "                    m_best2, u_def2 = best_specialist_util(use_externality=use_ext_flag, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp)"
    )
    new_ask_enter = (
        "            if u_ask > max(u_act, u_def_pre):\n"
        "                did_ask = True\n"
        '                still_missing = (bool(rec["post_missing"]) if "post_missing" in rec else bool(obs_m)) if use_self_mdp else (not rec["oracle_revealed"])\n'
        f"                if use_self_mdp and {bool(enable_online_pi)} and obs_m:\n"
        "                    _pk = (bool(obs_m), bool(obs_p))\n"
        "                    if _pk in pi_online_counts:\n"
        f"                        pi_online_counts[_pk][0] *= {float(pi_lam)}\n"
        f"                        pi_online_counts[_pk][2] *= {float(pi_lam)}\n"
        "                        if still_missing:\n"
        "                            pi_online_counts[_pk][2] += 1.0\n"
        "                        else:\n"
        "                            pi_online_counts[_pk][0] += 1.0\n"
        "                if still_missing:\n"
        "                    u_act_post = p_ni * r_ok + (1.0 - p_ni) * r_err\n"
        '                    m_best2, u_def2 = best_specialist_util_pre_ask(use_externality=use_ext_flag, p_rework=p_rework, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp, policy_mode="s2_off_self_consistent")\n'
        "                else:\n"
        "                    u_act_post = p_clear * r_ok + (1.0 - p_clear) * r_err\n"
        '                    m_best2, u_def2 = best_specialist_util(use_externality=use_ext_flag, use_mdp=use_mdp_tri, use_self_sig=use_self_mdp, policy_mode="s2_off_self_consistent")'
    )
    assert old_ask_enter in src
    src = src.replace(old_ask_enter, new_ask_enter, 1)

    if max_defers is not None:
        mdef = int(max_defers)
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
            f"            if defer_cnt >= {mdef}:\n"
            '                return list(queues.keys())[0], -1e9\n'
            "            eff_r_ok = r_ok if r_ok_override is None else float(r_ok_override)"
        )
        assert old_bsu in src
        src = src.replace(old_bsu, new_bsu, 1)

        old_bsu_pre = "            if (not unclarified_spec_penalty) or p_rework <= 0.0:"
        new_bsu_pre = (
            f"            if defer_cnt >= {mdef}:\n"
            '                return list(queues.keys())[0], -1e9\n'
            "            if (not unclarified_spec_penalty) or p_rework <= 0.0:"
        )
        assert old_bsu_pre in src
        src = src.replace(old_bsu_pre, new_bsu_pre, 1)

        old_imm = (
            "        # Online arrival-rate EMA update (traffic intensity tracker)\n"
            "        for m in queues:"
        )
        new_imm = (
            f"        if defer_cnt >= {mdef} and did_defer:\n"
            "            did_defer = False\n"
            '            final_ans = rec["post_ans"] if did_ask else rec["greedy_ans"]\n\n'
            "        # Online arrival-rate EMA update (traffic intensity tracker)\n"
            "        for m in queues:"
        )
        assert old_imm in src
        src = src.replace(old_imm, new_imm, 1)

    if r_err_val is not None:
        old_r1 = 'r_err = -20.0 if (asymmetric_risk and it["domain"] in ("ClinicalTriage", "FinCompliance")) else -10.0'
        old_r2 = 'r_err_i = -20.0 if (asymmetric_risk and item_it["domain"] in ("ClinicalTriage", "FinCompliance")) else -10.0'
        assert old_r1 in src and old_r2 in src
        src = src.replace(old_r1, f"r_err = {float(r_err_val)}", 1).replace(old_r2, f"r_err_i = {float(r_err_val)}", 1)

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
    new_ret = '        "mean_queue_len": float(np.mean(queue_trace)),\n        "max_queue_len": float(np.max(queue_trace)) if queue_trace else 0.0,'
    if record_trace:
        new_ret += '\n        "item_trace": item_traces,'
    assert old_ret in src
    src = src.replace(old_ret, new_ret, 1)

    ns: Dict[str, Any] = dict(ctrl.__dict__)
    if fast_dp:
        ns["solve_3action_mdp_shadow_prices"] = solve_3action_mdp_shadow_prices_fast
    exec(src, ns)
    return ns["simulate_stream"]


FAST_UNIFIED_COVOI_SIM = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, fast_dp=True, record_trace=True)
FAST_UNIFIED_COVOI_SIM_NOTRACE = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, fast_dp=True, record_trace=False)
FAST_CONTROLLED_FULL_SIM = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, apply_online_to_baselines=True, fast_dp=True, record_trace=True)
FAST_CONTROLLED_FULL_SIM_NOTRACE = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, apply_online_to_baselines=True, fast_dp=True, record_trace=False)
FAST_EXACT_STATIC_SIM = make_fast_exact_sim(enable_online_guard=False, enable_online_pi=False, fast_dp=True, record_trace=True)
FAST_EXACT_STATIC_SIM_NOTRACE = make_fast_exact_sim(enable_online_guard=False, enable_online_pi=False, fast_dp=True, record_trace=False)
FAST_EXACT_S2OFF_BRANCH_SIM = make_fast_exact_sim(enable_online_guard=False, enable_online_pi=False, s2_off=True, fast_dp=True, record_trace=True)
FAST_ABL_NO_GUARD_SIM = make_fast_exact_sim(enable_online_guard=False, enable_online_pi=True, fast_dp=True, record_trace=True)
FAST_ABL_NO_PI_SIM = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=False, fast_dp=True, record_trace=True)
FAST_NATIVE_EXACT_SIM = make_fast_exact_sim(native_only=True, fast_dp=True, record_trace=True)

FAST_S2OFF_SC_STATIC_SIM = make_s2off_self_consistent_sim(enable_online_pi=False, fast_dp=True, record_trace=True)
FAST_S2OFF_SC_ONPI_SIM = make_s2off_self_consistent_sim(enable_online_pi=True, fast_dp=True, record_trace=True)
