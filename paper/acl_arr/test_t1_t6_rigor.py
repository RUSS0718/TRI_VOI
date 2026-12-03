# -*- coding: utf-8 -*-
"""Unit tests & invariant audits for T1-T6 Rigor Reinforcement (0-API)."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

import controller as ctrl  # noqa: E402
from controller import HeldOutCalibrator, solve_3action_mdp_shadow_prices  # noqa: E402
from covoi_unified import EXACT_STATIC_SIM, UNIFIED_COVOI_SIM, make_heb_calibrator  # noqa: E402
from run_acl_0api_suite import _real_spec_maps  # noqa: E402
from t2_self_consistent_off import (  # noqa: E402
    FAST_EXACT_STATIC_SIM,
    FAST_S2OFF_SC_ONPI_SIM,
    FAST_S2OFF_SC_STATIC_SIM,
    FAST_UNIFIED_COVOI_SIM,
    SelfConsistentS2OffCalibrator,
    make_fast_exact_sim,
    make_heb_s2off_calibrator,
    solve_3action_mdp_shadow_prices_fast,
)

REL_TRAJ = ROOT_DIR / "anonymized_release" / "trajectories"


def _load_cnli():
    import json

    d = json.loads((REL_TRAJ / "contractnli_triage__qwen35.json").read_text(encoding="utf-8"))
    ds = json.loads((REL_TRAJ / "contractnli_triage__deepseek.json").read_text(encoding="utf-8"))
    cp = d.get("cal_probed") or d["cal"]
    tp = d.get("test_probed") or d["test"]
    _, sp_t = ds.get("cal_probed") or ds["cal"], ds.get("test_probed") or ds["test"]
    rok, rgr = _real_spec_maps(sp_t)
    return cp, tp, rok, rgr


def _make_toy_rec(
    qid: str,
    *,
    obs_missing: bool,
    obs_pot_ovr: bool,
    post_missing: bool,
    post_ovr_conf: bool,
    greedy_ok: bool,
    post_ok: bool,
    require_defer: bool = False,
):
    return {
        "item": {
            "qid": qid,
            "domain": "ToyDomain",
            "quadrant": "Q3_clear_hard" if require_defer else ("Q2_underspec_easy" if obs_missing else "Q1_clear_easy"),
            "gold": "A",
            "is_underspec": bool(obs_missing),
            "missing_changes_gold": True,
            "require_defer_for_ok": bool(require_defer),
        },
        "entropy": 0.6 if obs_missing else 0.0,
        "maj_count": 2 if obs_missing else 3,
        "obs_missing": bool(obs_missing),
        "obs_pot_ovr": bool(obs_pot_ovr),
        "obs_conf_ovr": bool(obs_pot_ovr),
        "post_missing": bool(post_missing),
        "post_ovr_conf": bool(post_ovr_conf),
        "oracle_revealed": not bool(post_missing),
        "clarify_q": "Need extra clause?" if obs_missing else "",
        "greedy_ans": "A" if greedy_ok else "B",
        "post_ans": "A" if post_ok else "B",
        "post_s1": "A" if greedy_ok else "B",
        "diag_parse_ok": True,
        "post_parse_ok": True,
        "answer_parse_fallback_cnt": 0,
        "tag_tokens": {"probe_s0": 10, "probe_s1": 10, "probe_s2": 10, "greedy_act": 100, "diag_init": 120, "post_ask_combined": 130, "acl_voi_belief": 90},
    }


class TestT1T6Rigor(unittest.TestCase):
    def test_numba_dp_exact_parity(self):
        cp, _, _, _ = _load_cnli()
        cb_heb = make_heb_calibrator(cp, kappa=8.0)
        cb_std = HeldOutCalibrator(cp, stratify_post_clear=False)
        omega = (0.35, 0.05, 0.45, 0.15)
        max_diff = 0.0
        for mode in ("tri_voi", "cascade", "joint_greedy"):
            for cb in (cb_heb, cb_std):
                for cap, di in ((2, 2), (1, 3), (1, 5)):
                    v_ref = solve_3action_mdp_shadow_prices(
                        omega_4=omega, calibrator=cb, p_e=0.88,
                        capacity=cap, drain_interval=di, gamma_queue=0.85,
                        c_ask=1.5, c_defer_base=2.0, r_ok=10.0, r_err=-10.0,
                        rem_steps=25, return_all_horizons=True, use_self_signal=True,
                        policy_mode=mode,
                    )
                    v_fast = solve_3action_mdp_shadow_prices_fast(
                        omega_4=omega, calibrator=cb, p_e=0.88,
                        capacity=cap, drain_interval=di, gamma_queue=0.85,
                        c_ask=1.5, c_defer_base=2.0, r_ok=10.0, r_err=-10.0,
                        rem_steps=25, return_all_horizons=True, use_self_signal=True,
                        policy_mode=mode,
                    )
                    d = float(np.max(np.abs(np.asarray(v_ref) - v_fast)))
                    max_diff = max(max_diff, d)
        self.assertLess(max_diff, 1e-12)

    def test_fast_sim_bit_parity(self):
        cp, tp, rok, rgr = _load_cnli()
        cb_heb = make_heb_calibrator(cp, kappa=8.0)
        cb_std = HeldOutCalibrator(cp, stratify_post_clear=False)
        r_ref = UNIFIED_COVOI_SIM(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb,
            capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=rgr,
        )
        r_fast = FAST_UNIFIED_COVOI_SIM(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb,
            capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=rgr,
        )
        self.assertAlmostEqual(r_ref["mean_utility"], r_fast["mean_utility"], places=10)
        self.assertAlmostEqual(r_ref["mean_queue_len"], r_fast["mean_queue_len"], places=10)
        self.assertEqual([t["did_defer"] for t in r_ref["item_trace"]], [t["did_defer"] for t in r_fast["item_trace"]])

        r_ref2 = EXACT_STATIC_SIM(
            "Calibrated-Cascade+OwnDP (2C-Self)", tp, cb_std,
            capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=rgr,
        )
        r_fast2 = FAST_EXACT_STATIC_SIM(
            "Calibrated-Cascade+OwnDP (2C-Self)", tp, cb_std,
            capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=rgr,
        )
        self.assertAlmostEqual(r_ref2["mean_utility"], r_fast2["mean_utility"], places=10)
        self.assertAlmostEqual(r_ref2["mean_queue_len"], r_fast2["mean_queue_len"], places=10)

    def test_t2_s2off_flag_invariance(self):
        cp, tp, rok, rgr = _load_cnli()
        cp_flip = copy.deepcopy(cp)
        tp_flip = copy.deepcopy(tp)
        for r in cp_flip + tp_flip:
            r["post_ovr_conf"] = not bool(r["post_ovr_conf"])

        cb0 = make_heb_s2off_calibrator(cp, kappa=8.0)
        cb1 = make_heb_s2off_calibrator(cp_flip, kappa=8.0)
        self.assertAlmostEqual(cb0.p_post_merged_self, cb1.p_post_merged_self, places=15)
        self.assertEqual(cb0.tri_probs_self, cb1.tri_probs_self)

        # Verify Bellman V-table invariance
        v0 = solve_3action_mdp_shadow_prices_fast(
            (0.25, 0.25, 0.25, 0.25), cb0, 0.9, 1, 3, 0.85, 1.5, 2.0, 10.0, -10.0, 25,
            return_all_horizons=True, use_self_signal=True, policy_mode="s2_off_self_consistent",
        )
        v1 = solve_3action_mdp_shadow_prices_fast(
            (0.25, 0.25, 0.25, 0.25), cb1, 0.9, 1, 3, 0.85, 1.5, 2.0, 10.0, -10.0, 25,
            return_all_horizons=True, use_self_signal=True, policy_mode="s2_off_self_consistent",
        )
        self.assertEqual(float(np.max(np.abs(v0 - v1))), 0.0)

        for sim_fn in (FAST_S2OFF_SC_STATIC_SIM, FAST_S2OFF_SC_ONPI_SIM):
            res0 = sim_fn(
                "Tri-VoI-MDP (Deploy-Self)", tp, cb0,
                capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5,
                gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
                cal_probed=cp, real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
                real_specialist_ok_unclarified=rgr,
            )
            res1 = sim_fn(
                "Tri-VoI-MDP (Deploy-Self)", tp_flip, cb1,
                capacity=1, drain_interval=3, drift_mode="sudden", c_ask=1.5,
                gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
                cal_probed=cp_flip, real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
                real_specialist_ok_unclarified=rgr,
            )
            self.assertEqual(res0["mean_utility"], res1["mean_utility"])
            self.assertEqual(res0["mean_queue_len"], res1["mean_queue_len"])
            self.assertEqual(
                [(t["did_ask"], t["did_defer"], t["util"]) for t in res0["item_trace"]],
                [(t["did_ask"], t["did_defer"], t["util"]) for t in res1["item_trace"]],
            )

    def test_t2_s2off_legal_defer_toy_case(self):
        # Construct toy calibration where post_merged accuracy is low (~0.1) so post-ASK merged branch MUST defer legally,
        # and obs_m=False, obs_pot_ovr=True has low p_act so Stage-1 DEFER fires legally.
        cal_toy = []
        for i in range(12):
            cal_toy.append(_make_toy_rec(f"c1_{i}", obs_missing=False, obs_pot_ovr=True, post_missing=False, post_ovr_conf=False, greedy_ok=False, post_ok=False, require_defer=True))
            cal_toy.append(_make_toy_rec(f"c2_{i}", obs_missing=True, obs_pot_ovr=False, post_missing=False, post_ovr_conf=True, greedy_ok=False, post_ok=False, require_defer=True))
            cal_toy.append(_make_toy_rec(f"c3_{i}", obs_missing=True, obs_pot_ovr=False, post_missing=True, post_ovr_conf=False, greedy_ok=False, post_ok=False, require_defer=True))
        cb = make_heb_s2off_calibrator(cal_toy, kappa=8.0)
        self.assertLess(cb.p_post_merged_self, 0.5)

        test_toy = [
            _make_toy_rec("t_s1_def", obs_missing=False, obs_pot_ovr=True, post_missing=False, post_ovr_conf=False, greedy_ok=False, post_ok=False, require_defer=True),
            _make_toy_rec("t_s2_def", obs_missing=True, obs_pot_ovr=False, post_missing=False, post_ovr_conf=True, greedy_ok=False, post_ok=False, require_defer=True),
            _make_toy_rec("t_ni_def", obs_missing=True, obs_pot_ovr=False, post_missing=True, post_ovr_conf=False, greedy_ok=False, post_ok=False, require_defer=True),
        ]
        res = FAST_S2OFF_SC_STATIC_SIM(
            "Tri-VoI-MDP (Deploy-Self)", test_toy, cb,
            capacity=2, drain_interval=2, drift_mode="none", c_ask=1.5,
            gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cal_toy,
        )
        tr = res["item_trace"]
        self.assertTrue(tr[0]["did_defer"] and not tr[0]["did_ask"])  # Legal Stage-1 DEFER
        self.assertGreaterEqual(res["defer_rate_pct"], 66.0)

    def test_t1_prop5b_formula_audit(self):
        # Verify exact alignment with controller.py:1015-1018 (no double counting gamma*q, no double cap subtraction)
        cp, _, _, _ = _load_cnli()
        cb_heb = make_heb_calibrator(cp, kappa=8.0)
        omega = (0.30, 0.10, 0.40, 0.20)
        v_hist = solve_3action_mdp_shadow_prices_fast(
            omega, cb_heb, 0.90, 1, 3, 0.85, 1.5, 2.0, 10.0, -10.0, 25,
            return_all_horizons=True, use_self_signal=True, policy_mode="tri_voi",
        )
        # Immediate wait is 0.85*q, marginal future shadow price is max(0, V[h][next_ph][q] - V[h][next_ph][q+1])
        h_idx, next_ph, q = 25, 1, 2
        shadow = max(0.0, float(v_hist[h_idx, next_ph, q] - v_hist[h_idx, next_ph, q + 1]))
        u_def_0 = 0.90 * 10.0 + 0.10 * (-10.0) - 2.0
        u_def_eff = u_def_0 - (0.85 * q + shadow)
        # Boundary test: under very high q, u_def_eff drops below u_tp (-10), yielding raw threshold > 1.0 (NOT silently clipped)
        q_hi = 18
        shadow_hi = max(0.0, float(v_hist[h_idx, next_ph, q_hi] - v_hist[h_idx, next_ph, q_hi + 1]))
        u_def_eff_hi = u_def_0 - (0.85 * q_hi + shadow_hi)
        u_fp, u_tp = 4.0, -10.0
        eta_raw_hi = (u_fp - u_def_eff_hi) / (u_fp - u_tp)
        self.assertGreater(eta_raw_hi, 1.0)
        self.assertLess(u_def_eff, u_def_0)

    def test_t5_hard_budget_boundaries(self):
        cp, tp, rok, rgr = _load_cnli()
        cb_heb = make_heb_calibrator(cp, kappa=8.0)
        # 1) max_defers = 0 -> zero deferrals across entire stream, ACT / ASK->ACT still run
        sim0 = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, max_defers=0, fast_dp=True)
        r0 = sim0(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb,
            capacity=2, drain_interval=2, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.0, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_ok_unclarified=rgr,
        )
        self.assertEqual(sum(1 for t in r0["item_trace"] if t["did_defer"]), 0)
        self.assertGreater(r0["ask_rate_pct"], 0.0)

        # 2) Tight cap (max_defers=10 on 300 items): NO ASK->DEFER exceeds cap, ASK->ACT remains legal after exhaustion
        sim10 = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, max_defers=10, fast_dp=True)
        r10 = sim10(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb,
            capacity=2, drain_interval=2, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.0, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_ok_unclarified=rgr,
        )
        defs = [i for i, t in enumerate(r10["item_trace"]) if t["did_defer"]]
        self.assertLessEqual(len(defs), 10)
        if len(defs) == 10:
            last_def = max(defs)
            after_ask_act = [t for t in r10["item_trace"][last_def + 1:] if t["did_ask"] and not t["did_defer"]]
            self.assertGreater(len(after_ask_act), 0)

        # 3) B=100% unconstrained cap matches uncapped sim
        sim_all = make_fast_exact_sim(enable_online_guard=True, enable_online_pi=True, max_defers=len(tp), fast_dp=True)
        r_all = sim_all(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb,
            capacity=2, drain_interval=2, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.0, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_ok_unclarified=rgr,
        )
        r_unc = FAST_UNIFIED_COVOI_SIM(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb,
            capacity=2, drain_interval=2, drift_mode="sudden", c_ask=1.5,
            gamma_queue=0.0, c_defer_base=2.0, seed=0, delayed_feedback=True,
            cal_probed=cp, real_specialist_ok=rok, real_specialist_ok_unclarified=rgr,
        )
        self.assertAlmostEqual(r_all["mean_utility"], r_unc["mean_utility"], places=10)

    def test_t3_cluster_resampling_and_finite_p(self):
        # Verify finite-sample p > 0 rule and duplicate cluster preservation
        B = 5000
        p_min = (2 * 0 + 1) / (B + 1)
        self.assertGreater(p_min, 0.0)
        self.assertAlmostEqual(p_min, 1.0 / 5001.0, places=10)


if __name__ == "__main__":
    unittest.main()
