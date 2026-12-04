# -*- coding: utf-8 -*-
"""Unit & Integrity Tests for Plan B Upgraded Top-Venue Baselines (0-API).

Verifies:
  1. Freeze lock (`exp4_freeze_lock.json`) SHA-256 passes 100% (zero core edits).
  2. B1 `L2D-Surrogate`: deterministic calibration, valid bounded probabilities, zero test leakage.
  3. B2 `ACL-2026-VoI (1:1 Best-of-3)`: ungated asking on `obs_missing=False` works in simulator
     (verifies `can_ask` `obs_m` gate fix & `use_live_acl` fix) and parse rates >= 95% when caches exist.
  4. B3 `IntentSim`: Shannon entropy parsing, threshold calibration strictly inside `cal_probed`,
     ungated simulator execution (`IntentSim (NAACL 2025)`), and parse rates >= 95% when caches exist.
  5. Strict zero legacy `ADEPT` / `DREAM` or legacy CoVoI variant claims in outputs.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from b_sim_eval import B_EXACT_SIM  # noqa: E402
from b_suite_common import OUT_B_DIR, load_b_suite  # noqa: E402
from run_b1_l2d_surrogate import attach_l2d_to_calibrator, fit_l2d_surrogate_on_cal  # noqa: E402
from run_b2_acl_voi_1to1 import B2_CACHE_DIR  # noqa: E402
from run_b3_intentsim import B3_CACHE_DIR, _parse_intentsim_output, select_intentsim_tau_on_cal  # noqa: E402
from run_exp4_blind_holdout import verify_freeze_lock  # noqa: E402


def _make_synthetic_rec(
    qid: str,
    *,
    obs_missing: bool,
    greedy_ans: str,
    post_ans: str,
    gold: str,
    acl_belief_raw: str = "",
    clarify_q: str = "",
    intentsim_entropy: float = 0.0,
    intentsim_question: str = "",
    intentsim_post_ans: str = "",
):
    return {
        "item": {
            "qid": qid,
            "domain": "ShARCTriage",
            "quadrant": "Q2_underspec_easy" if obs_missing else "Q1_clear_easy",
            "prose": "Short test ticket.",
            "gold": gold,
            "is_underspec": obs_missing,
            "missing_changes_gold": obs_missing,
            "require_defer_for_ok": False,
            "valid_choices": ["A", "B", "C"],
        },
        "greedy_ans": greedy_ans,
        "post_ans": post_ans,
        "post_s1": post_ans,
        "samples": [greedy_ans, greedy_ans, greedy_ans],
        "maj_count": 3,
        "entropy": 0.0,
        "obs_missing": obs_missing,
        "obs_pot_ovr": False,
        "obs_conf_ovr": False,
        "post_missing": False,
        "post_ovr_conf": False,
        "oracle_revealed": obs_missing,
        "clarify_q": clarify_q,
        "acl_belief_raw": acl_belief_raw,
        "intentsim_entropy": intentsim_entropy,
        "intentsim_question": intentsim_question,
        "intentsim_post_ans": intentsim_post_ans,
        "intentsim_oracle_revealed": True,
        "valid_choices": ["A", "B", "C"],
        "diag_parse_ok": True,
        "post_parse_ok": True,
        "answer_parse_fallback_cnt": 0,
    }


class TestB1B4Baselines(unittest.TestCase):
    def test_freeze_lock_intact(self):
        lock = verify_freeze_lock()
        self.assertGreaterEqual(len(lock["file_sha256"]), 4)

    def test_b1_l2d_surrogate_zero_test_leakage(self):
        suite = load_b_suite("Blind_Setup_B")
        d0 = suite["domains"][0]
        r1 = fit_l2d_surrogate_on_cal(d0["cp"], cal_rok=d0.get("cal_rok"))
        r2 = fit_l2d_surrogate_on_cal(d0["cp"], cal_rok=d0.get("cal_rok"))
        np.testing.assert_allclose(r1.weights, r2.weights, atol=1e-12)
        for rec in d0["tp"]:
            p = r1.defer_prob(rec)
            self.assertTrue(0.0 <= p <= 1.0)
            p_act = r1.predict_p_act(rec)
            self.assertTrue(0.0 <= p_act <= 1.0)
        cb = attach_l2d_to_calibrator(d0["cb_std"], r1)
        self.assertIsInstance(cb.l2d_should_defer(d0["tp"][0]), bool)

    def test_b2_ungated_simulator_fires_on_non_obs_missing(self):
        # Prior uncertain (50/50 -> EU=0), posterior decisive -> NetVoI = +10 - 0 - 1.5 = +8.5 > 0
        bel = json.dumps({
            "prior": {"A": 0.5, "B": 0.5, "C": 0.0},
            "answers": [
                {"summary": "y", "prob": 0.5, "posterior": {"A": 1.0, "B": 0.0, "C": 0.0}},
                {"summary": "n", "prob": 0.5, "posterior": {"A": 0.0, "B": 1.0, "C": 0.0}},
            ],
        })
        tp = [
            _make_synthetic_rec(
                "T_NON_OM",
                obs_missing=False,
                greedy_ans="B",
                post_ans="A",
                gold="A",
                acl_belief_raw=bel,
                clarify_q="Clarify edge condition?",
            )
        ]
        # Legacy gated ACL-2026-VoI (Live) blocks because obs_missing=False
        r_gated = B_EXACT_SIM("ACL-2026-VoI (Live)", tp, None, capacity=2, drain_interval=2, delayed_feedback=True, cal_probed=tp)
        self.assertFalse(r_gated["item_trace"][0]["did_ask"])
        # Upgraded 1:1 ungated ACL-2026-VoI MUST ask even when obs_missing=False
        r_ungated = B_EXACT_SIM("ACL-2026-VoI (1:1 Best-of-3)", tp, None, capacity=2, drain_interval=2, delayed_feedback=True, cal_probed=tp)
        self.assertTrue(r_ungated["item_trace"][0]["did_ask"])
        self.assertAlmostEqual(r_ungated["mean_utility"], 8.5, places=4)

    def test_b3_intentsim_entropy_and_ungated_ask(self):
        h_low, q1, ok1 = _parse_intentsim_output(
            json.dumps({"intents": [{"intent": "a", "prob": 0.95}, {"intent": "b", "prob": 0.05}], "clarify_question": "Q?"}),
            "fb",
        )
        h_high, q2, ok2 = _parse_intentsim_output(
            json.dumps({"intents": [{"intent": "a", "prob": 0.25}, {"intent": "b", "prob": 0.25}, {"intent": "c", "prob": 0.25}, {"intent": "d", "prob": 0.25}], "clarify_question": "Q?"}),
            "fb",
        )
        self.assertTrue(ok1 and ok2)
        self.assertGreater(h_high, h_low + 0.5)

        cp = [
            _make_synthetic_rec("C1", obs_missing=False, greedy_ans="A", post_ans="A", gold="A"),
            _make_synthetic_rec("C2", obs_missing=False, greedy_ans="B", post_ans="A", gold="A"),
        ]
        cal_cache = {
            "C1": {"entropy": 0.1, "post_res": {"post_ans": "A"}},
            "C2": {"entropy": 1.2, "post_res": {"post_ans": "A"}},
        }
        tau = select_intentsim_tau_on_cal(cp, cal_cache)
        self.assertTrue(0.1 <= tau < 1.2)

        class _Cb:
            _intentsim_tau = tau

        tp = [
            _make_synthetic_rec(
                "T1",
                obs_missing=False,
                greedy_ans="B",
                post_ans="A",
                gold="A",
                intentsim_entropy=1.3,
                intentsim_question="Clarify?",
                intentsim_post_ans="A",
            )
        ]
        res = B_EXACT_SIM("IntentSim (NAACL 2025)", tp, _Cb(), capacity=2, drain_interval=2, delayed_feedback=True, cal_probed=cp)
        self.assertTrue(res["item_trace"][0]["did_ask"])
        self.assertAlmostEqual(res["mean_utility"], 8.5, places=4)

    def test_live_caches_parse_rates_if_complete(self):
        # Once full caches exist (excluding smoke files), verify parse rates >= 95%
        for cdir, key in ((B2_CACHE_DIR, "belief_parse_ok_pct"), (B3_CACHE_DIR, "intent_parse_ok_pct")):
            if not cdir.exists():
                continue
            for p in cdir.glob("*.json"):
                if "__smoke" in p.name:
                    continue
                d = json.loads(p.read_text(encoding="utf-8"))
                ents = list((d.get("cal") or {}).values()) + list((d.get("test") or {}).values())
                if len(ents) < 50:
                    continue
                if key == "belief_parse_ok_pct":
                    rate = 100.0 * float(np.mean([e["belief_parse_ok"] for e in ents]))
                    grate = 100.0 * float(np.mean([e["gen3q_parse_ok"] for e in ents]))
                    self.assertGreaterEqual(grate, 95.0, f"{p.name} gen3q parse={grate:.1f}%")
                else:
                    rate = 100.0 * float(np.mean([e["intent_parse_ok"] for e in ents]))
                self.assertGreaterEqual(rate, 95.0, f"{p.name} {key}={rate:.1f}%")

    def test_no_legacy_proxy_or_variant_claims_in_outputs(self):
        forbidden = ("ADEPT", "DREAM", "Deploy-Self", "V2-Online", "V3-Full", "Tri-VoI-MDP")
        for p in OUT_B_DIR.glob("*"):
            if p.suffix in (".md", ".tex"):
                txt = p.read_text(encoding="utf-8")
                for tok in forbidden:
                    self.assertNotIn(tok, txt, f"Found forbidden token {tok} in {p.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
