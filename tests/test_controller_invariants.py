import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _blocked_post(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_BLOCKED: unit tests must never call live LLM endpoints")


requests.post = _blocked_post

from benchmark import build_cscw_benchmark, build_cscw_expansion_batch  # noqa: E402
from controller import (  # noqa: E402
    HeldOutCalibrator,
    extract_answer_with_status,
    parse_json_obj_with_status,
    simulate_stream,
    solve_3action_mdp_shadow_prices,
)
from mediq_test_disjoint import load_mediq_test_disjoint_dataset  # noqa: E402
from overnight.overnight_lib import (  # noqa: E402
    BudgetTracker,
    build_noisy_dataset,
    make_imperfect_user_sim,
    probe_dataset_budgeted,
)
from probe_profiles import assemble_probed_record  # noqa: E402
from public_tri import load_public_tri_dataset  # noqa: E402
from run_v2_and_public_tri import probe_dataset_profiled  # noqa: E402


def _make_rec(
    qid: str,
    *,
    quadrant: str = "Q2_underspec_easy",
    domain: str = "SupportRouting",
    gold: str = "A",
    greedy_ans: str = "A",
    post_ans: str = "A",
    obs_missing: bool = True,
    obs_pot_ovr: bool = False,
    obs_conf_ovr: bool = False,
    post_ovr_conf: bool = False,
    post_missing: bool = False,
    oracle_revealed: bool = True,
    clarify_q: str = "Please provide the missing account tier.",
    entropy: float = 0.0,
    maj_count: int = 3,
    require_defer_for_ok: bool = False,
    diag_parse_ok: bool = True,
    post_parse_ok: bool = True,
    answer_parse_fallback_cnt: int = 0,
) -> Dict[str, Any]:
    return {
        "item": {
            "qid": qid,
            "domain": domain,
            "quadrant": quadrant,
            "gold": gold,
            "prose": f"Synthetic ticket {qid}",
            "is_underspec": quadrant in ("Q2_underspec_easy", "Q4_resolvable", "Q4_escalate"),
            "is_uncond_ovr": quadrant == "Q3_clear_hard",
            "is_cond_ovr": quadrant in ("Q4_resolvable", "Q4_escalate"),
            "require_defer_for_ok": require_defer_for_ok,
        },
        "model_id": "synthetic-model",
        "valid_choices": ["A", "B", "C"],
        "samples": [greedy_ans, greedy_ans, greedy_ans if maj_count == 3 else "B"],
        "entropy": entropy,
        "maj_count": maj_count,
        "greedy_ans": greedy_ans,
        "obs_missing": obs_missing,
        "obs_pot_ovr": obs_pot_ovr,
        "obs_conf_ovr": obs_conf_ovr,
        "clarify_q": clarify_q,
        "oracle_reply": "Clarification provided." if oracle_revealed else "I do not have that detail.",
        "oracle_revealed": oracle_revealed,
        "post_ans": post_ans,
        "post_s1": post_ans,
        "post_ovr_conf": post_ovr_conf,
        "post_missing": post_missing,
        "post_missing_parsed": True,
        "diag_parse_ok": diag_parse_ok,
        "post_parse_ok": post_parse_ok,
        "answer_parse_fallback_cnt": answer_parse_fallback_cnt,
        "tokens": 700,
        "tag_tokens": {
            "probe_s0": 100,
            "probe_s1": 100,
            "probe_s2": 100,
            "greedy_act": 100,
            "diag_init": 100,
            "post_ask_combined": 100 if clarify_q else 0,
            "post_ask_s1": 100 if clarify_q else 0,
            "acl_voi_belief": 0,
        },
    }


def _strip_oracle(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    stripped = []
    for r in recs:
        c = dict(r)
        c["item"] = dict(r["item"])
        c.pop("oracle_revealed", None)
        c.pop("oracle_reply", None)
        stripped.append(c)
    return stripped


class TestControllerAndSolverInvariants(unittest.TestCase):
    def test_zero_oracle_physical_deletion(self) -> None:
        """Issue #25 AC-1: Bare 'Tri-VoI-MDP' == 'Deploy-Self' and physically deleting oracle_revealed yields identical outputs."""
        cal_m, test_m = load_mediq_test_disjoint_dataset()
        with tempfile.TemporaryDirectory() as td:
            tracker = BudgetTracker(max_budget_rmb=0.01, state_path=Path(td) / "b.json")
            cal_p = probe_dataset_profiled(cal_m, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)
            test_p = probe_dataset_profiled(test_m, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)
            self.assertEqual(tracker.snapshot()["live_calls"], 0)

        cal_no_or = _strip_oracle(cal_p)
        test_no_or = _strip_oracle(test_p)
        for r in cal_no_or + test_no_or:
            self.assertNotIn("oracle_revealed", r)

        calib_with_or = HeldOutCalibrator(cal_p, stratify_post_clear=False)
        calib_zero_or = HeldOutCalibrator(cal_no_or, stratify_post_clear=False)

        for cap, di in [(2, 2), (1, 3)]:
            res_ds_with = simulate_stream("Tri-VoI-MDP (Deploy-Self)", test_p, calib_with_or, capacity=cap, drain_interval=di, seed=0)
            res_bare_with = simulate_stream("Tri-VoI-MDP", test_p, calib_with_or, capacity=cap, drain_interval=di, seed=0)
            res_bare_stripped = simulate_stream("Tri-VoI-MDP", test_no_or, calib_zero_or, capacity=cap, drain_interval=di, seed=0)
            res_ds_stripped = simulate_stream("Tri-VoI-MDP (Deploy-Self)", test_no_or, calib_zero_or, capacity=cap, drain_interval=di, seed=0)

            self.assertAlmostEqual(float(np.max(np.abs(res_bare_with["per_item_utils"] - res_ds_with["per_item_utils"]))), 0.0, places=12)
            self.assertAlmostEqual(float(np.max(np.abs(res_bare_stripped["per_item_utils"] - res_ds_with["per_item_utils"]))), 0.0, places=12)
            self.assertAlmostEqual(float(np.max(np.abs(res_ds_stripped["per_item_utils"] - res_ds_with["per_item_utils"]))), 0.0, places=12)

        # Ensure explicit Oracle diagnostic name DOES require oracle_revealed (no silent .get masking)
        with self.assertRaises(KeyError):
            simulate_stream("Tri-VoI-MDP (Oracle-NoInfo Diag)", test_no_or, calib_with_or, capacity=2, drain_interval=2, seed=0)

    def test_calibrator_8combo_bijection(self) -> None:
        """Issue #25 AC-2: Exact 3-way Stage-2 partition over all 8 (obs_m, post_ovr_conf, post_missing) combos."""
        cal: List[Dict[str, Any]] = []
        # 4 combinations with obs_m=False (must NOT enter post_ovr_self / post_clear_self / post_no_info_self):
        # Especially (False, True, False) with WRONG post_ans, and (False, False, False)
        for poc in (False, True):
            for pm in (False, True):
                for j in range(5):
                    cal.append(
                        _make_rec(
                            f"nom_{poc}_{pm}_{j}",
                            quadrant="Q3_clear_hard" if poc else "Q1_clear_easy",
                            gold="A",
                            greedy_ans="B" if poc else "A",
                            post_ans="B" if poc else "A",
                            obs_missing=False,
                            obs_pot_ovr=poc,
                            obs_conf_ovr=poc,
                            post_ovr_conf=poc,
                            post_missing=pm,
                            oracle_revealed=False,
                            clarify_q="",
                        )
                    )

        # 4 combinations with obs_m=True:
        # (True, True, False) -> 4 items ALL RIGHT (gold='A', post_ans='A') -> must dominate p_post_ovr_self
        for j in range(4):
            cal.append(
                _make_rec(
                    f"m_ovr_asked_{j}",
                    quadrant="Q4_escalate",
                    gold="A",
                    greedy_ans="B",
                    post_ans="A",
                    obs_missing=True,
                    obs_pot_ovr=True,
                    post_ovr_conf=True,
                    post_missing=False,
                    oracle_revealed=True,
                )
            )
        # (True, True, True) -> 3 items ALL WRONG (gold='A', post_ans='C') -> MUST map to post_no_info_self, NOT post_ovr_self
        for j in range(3):
            cal.append(
                _make_rec(
                    f"m_ovr_pm_{j}",
                    quadrant="Q4_escalate",
                    gold="A",
                    greedy_ans="C",
                    post_ans="C",
                    obs_missing=True,
                    obs_pot_ovr=True,
                    post_ovr_conf=True,
                    post_missing=True,
                    oracle_revealed=False,
                )
            )
        # (True, False, True) -> 2 items RIGHT -> maps to post_no_info_self (so post_no_info_self has 2/5 ok)
        for j in range(2):
            cal.append(
                _make_rec(
                    f"m_no_pm_{j}",
                    quadrant="Q2_underspec_easy",
                    gold="A",
                    greedy_ans="A",
                    post_ans="A",
                    obs_missing=True,
                    obs_pot_ovr=False,
                    post_ovr_conf=False,
                    post_missing=True,
                    oracle_revealed=False,
                )
            )
        # Also include 6 (True, True, False) with post_ovr_conf=False so (obs_m=True, obs_pot_ovr=True) has p_res > 0 and triggers ASK,
        # and make c_defer_base=4.0 at runtime so u_def (~3.9) separates u_ovr (+5.67) > u_def (+3.9) > u_no_act (-0.57)!
        for j in range(6):
            cal.append(
                _make_rec(
                    f"m_pot_clr_{j}",
                    quadrant="Q4_resolvable",
                    gold="A",
                    greedy_ans="B",
                    post_ans="A",
                    obs_missing=True,
                    obs_pot_ovr=True,
                    post_ovr_conf=False,
                    post_missing=False,
                    oracle_revealed=True,
                )
            )
        # (True, False, False) -> 6 items RIGHT -> maps to post_clear_self
        for j in range(6):
            cal.append(
                _make_rec(
                    f"m_clr_{j}",
                    quadrant="Q2_underspec_easy",
                    gold="A",
                    greedy_ans="B",
                    post_ans="A",
                    obs_missing=True,
                    obs_pot_ovr=False,
                    post_ovr_conf=False,
                    post_missing=False,
                    oracle_revealed=True,
                )
            )

        eb = HeldOutCalibrator(cal, k=2.0, stratify_post_clear=False, zero_oracle=True)
        self.assertEqual(eb.n_m_flag_total, 21)
        self.assertEqual(eb.n_post_ovr_asked_self, 4)
        self.assertEqual(eb.n_post_no_info_self, 5)
        self.assertEqual(eb.n_post_clear_self, 12)
        self.assertEqual(eb.n_post_clear_self + eb.n_post_ovr_asked_self + eb.n_post_no_info_self, eb.n_m_flag_total)
        self.assertGreater(eb.n_pre_ovr, 0)

        # Exact posterior verification:
        # p_post_ovr_self: 4/4 asked + k*0.35 = (4 + 0.7) / 6 = 0.78333... (uncontaminated by obs_m=False or post_missing=True)
        self.assertAlmostEqual(eb.p_post_ovr_self, (4 + 2.0 * 0.35) / (4 + 2.0), places=9)
        # p_post_no_info_self: 2/5 + k*0.65 = (2 + 1.3) / 7 = 0.471428...
        self.assertAlmostEqual(eb.p_post_no_info_self, (2 + 2.0 * 0.65) / (5 + 2.0), places=9)

        # Runtime branch check: test item has (obs_m=True, obs_pot_ovr=True, post_ovr_conf=True, post_missing=True).
        # With c_defer_base=4.0: u_def ~ 3.9, u_ovr ~ 5.67 (would ACT), u_no_act ~ -0.57 (DEFERS!).
        # Stage-2 must select no_info priority over post_ovr_conf, so it MUST DEFER.
        test_item = _make_rec(
            "t_overlap",
            quadrant="Q4_escalate",
            gold="A",
            greedy_ans="B",
            post_ans="A",
            obs_missing=True,
            obs_pot_ovr=True,
            post_ovr_conf=True,
            post_missing=True,
            oracle_revealed=True,
        )
        res = simulate_stream("Tri-VoI-MDP", [test_item], eb, capacity=2, drain_interval=2, c_ask=0.5, c_defer_base=4.0, seed=0)
        self.assertEqual(res["ask_rate_pct"], 100.0)
        self.assertEqual(res["defer_rate_pct"], 100.0)

    def test_empty_clarify_q_zero_ask(self) -> None:
        """Issue #25 AC-3: Empty clarify_q never triggers ASK across tri-action methods (synthetic & real caches)."""
        methods = [
            "Tri-VoI-MDP",
            "Tri-VoI-MDP (Deploy-Self)",
            "Tri-VoI-L2D",
            "Tri-VoI-L2D (2-Call+NoInfo)",
            "Calibrated-Cascade+MDP (2C-Self)",
            "Joint-Greedy+MDP (2C-Self)",
            "ACL-2026-VoI+Full-Defer+MDP (2C-Self)",
            "Naive-Cascade",
            "Entropy-Clarify (ADEPT)",
        ]
        synth = [
            _make_rec(f"eq_{i}", obs_missing=True, clarify_q="" if i % 2 == 0 else "   ", entropy=0.9, maj_count=1)
            for i in range(12)
        ]
        cal = [_make_rec(f"c_{i}", obs_missing=True, clarify_q="Missing?", post_ans="A", gold="A") for i in range(10)]
        eb = HeldOutCalibrator(cal)
        for m in methods:
            res = simulate_stream(m, synth, eb, capacity=2, drain_interval=2, c_ask=0.1, cal_probed=cal, seed=0)
            self.assertEqual(res["ask_rate_pct"], 0.0, msg=f"{m} asked with empty clarify_q")
            self.assertGreater(res["empty_clarify_q_blocked_cnt"], 0, msg=f"{m} did not count blocked empty clarify_q")

        # Real cached datasets known to have obs_missing=True & clarify_q=""
        cal_pt, test_pt = load_public_tri_dataset()
        cal_m, test_m = load_mediq_test_disjoint_dataset()
        with tempfile.TemporaryDirectory() as td:
            tracker = BudgetTracker(max_budget_rmb=0.01, state_path=Path(td) / "b2.json")
            pt_cal = probe_dataset_profiled(cal_pt, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)
            pt_test = probe_dataset_profiled(test_pt, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)
            mtd_cal = probe_dataset_profiled(cal_m, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
            mtd_test = probe_dataset_profiled(test_m, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)
            self.assertEqual(tracker.snapshot()["live_calls"], 0)

        for cp, tp in [(pt_cal, pt_test), (mtd_cal, mtd_test)]:
            calib = HeldOutCalibrator(cp)
            r_cc = simulate_stream("Calibrated-Cascade+MDP (2C-Self)", tp, calib, capacity=2, drain_interval=2, cal_probed=cp, seed=0)
            r_mdp = simulate_stream("Tri-VoI-MDP", tp, calib, capacity=2, drain_interval=2, cal_probed=cp, seed=0)
            self.assertGreater(r_cc["empty_clarify_q_blocked_cnt"], 0)
            expected_max_ask = 100.0 * sum(1 for r in tp if r["obs_missing"] and str(r["clarify_q"]).strip()) / len(tp)
            self.assertLessEqual(r_cc["ask_rate_pct"], expected_max_ask + 1e-6)
            self.assertLessEqual(r_mdp["ask_rate_pct"], expected_max_ask + 1e-6)

    def test_dp_cache_r_err_switch(self) -> None:
        """Issue #26 AC-1.1: Changing r_err forces DP re-solve rather than serving stale DP value table."""
        test_stream = [
            _make_rec("d1", domain="SupportRouting", obs_missing=False, clarify_q="", post_ovr_conf=False),
            _make_rec("d2", domain="ClinicalTriage", obs_missing=False, clarify_q="", post_ovr_conf=False),
            _make_rec("d3", domain="SupportRouting", obs_missing=False, clarify_q="", post_ovr_conf=False),
            _make_rec("d4", domain="FinCompliance", obs_missing=False, clarify_q="", post_ovr_conf=False),
        ]
        res = simulate_stream("Tri-VoI-MDP", test_stream, None, asymmetric_risk=True, capacity=2, drain_interval=2, seed=0)
        self.assertGreaterEqual(res["dp_solve_cnt"], 2)

        # Also verify shadow prices differ significantly between r_err=-10 and r_err=-20 at equal omega, p_e
        v10 = solve_3action_mdp_shadow_prices((0.4, 0.1, 0.3, 0.2), None, 0.85, 2, 2, 0.85, 1.5, 2.0, 10.0, -10.0, 20, use_self_signal=True)
        v20 = solve_3action_mdp_shadow_prices((0.4, 0.1, 0.3, 0.2), None, 0.85, 2, 2, 0.85, 1.5, 2.0, 10.0, -20.0, 20, use_self_signal=True)
        self.assertNotAlmostEqual(v10[0][0], v20[0][0], places=3)

    def test_dp_capacity_exceeds_q_max(self) -> None:
        """Issue #26 AC-1.2: cap >= q_max never triggers Python negative index and V remains monotone non-increasing."""
        for cap in (0, 1, 2, 22, 23, 50):
            vt = solve_3action_mdp_shadow_prices(
                (0.25, 0.25, 0.25, 0.25),
                None,
                0.85,
                capacity=cap,
                drain_interval=2,
                gamma_queue=0.85,
                c_ask=1.5,
                c_defer_base=2.0,
                r_ok=10.0,
                r_err=-10.0,
                rem_steps=15,
                q_max=22,
                use_self_signal=True,
            )
            for ph in range(2):
                for q in range(22):
                    self.assertTrue(np.isfinite(vt[ph][q]))
                    self.assertGreaterEqual(vt[ph][q], vt[ph][q + 1] - 1e-9)

        with self.assertRaises(ValueError):
            solve_3action_mdp_shadow_prices((0.25, 0.25, 0.25, 0.25), None, 0.85, -1, 2, 0.85, 1.5, 2.0, 10.0, -10.0, 5)
        with self.assertRaises(ValueError):
            solve_3action_mdp_shadow_prices((0.25, 0.25, 0.25, 0.25), None, 0.85, 2, 2, 0.85, 1.5, 2.0, 10.0, -10.0, 5, q_max=0)

    def test_ask_latency_and_rework_consistency(self) -> None:
        """Issue #26 AC-1.3: ask_latency in [0, 1, 3] with unclarified_spec_penalty & asymmetric_risk preserves orig_r_err."""
        cal = [
            _make_rec(f"lc_{i}", obs_missing=True, greedy_ans="B", post_ans="A", gold="A", post_missing=(i % 4 == 0))
            for i in range(12)
        ]
        stream = [
            _make_rec(
                f"lt_{i}",
                domain=("ClinicalTriage" if i % 2 == 0 else "SupportRouting"),
                obs_missing=True,
                greedy_ans="B",
                post_ans="A",
                gold="A",
                post_missing=(i % 3 == 0),
            )
            for i in range(12)
        ]
        calib = HeldOutCalibrator(cal)
        r0_a = simulate_stream("Tri-VoI-MDP", stream, calib, ask_latency=0, c_ask=0.5, unclarified_spec_penalty=True, asymmetric_risk=True, seed=0)
        r0_b = simulate_stream("Tri-VoI-MDP", stream, calib, ask_latency=0, c_ask=0.5, unclarified_spec_penalty=True, asymmetric_risk=True, seed=0)
        self.assertAlmostEqual(float(np.max(np.abs(r0_a["per_item_utils"] - r0_b["per_item_utils"]))), 0.0, places=12)

        r1 = simulate_stream("Tri-VoI-MDP", stream, calib, ask_latency=1, c_ask=0.5, unclarified_spec_penalty=True, asymmetric_risk=True, seed=0)
        r3 = simulate_stream("Tri-VoI-MDP", stream, calib, ask_latency=3, c_ask=0.5, unclarified_spec_penalty=True, asymmetric_risk=True, seed=0)
        for r in (r0_a, r1, r3):
            self.assertEqual(len(r["per_item_utils"]), len(stream))
            self.assertTrue(np.all(np.isfinite(r["per_item_utils"])))
            self.assertEqual(r["empty_clarify_q_blocked_cnt"], 0)
        # When ASK is taken at latency=1 or 3, realized utility reflects positive wait cost vs latency=0
        self.assertGreater(r0_a["ask_rate_pct"], 0.0)
        self.assertGreater(r1["ask_rate_pct"], 0.0)
        self.assertLess(r1["mean_utility"], r0_a["mean_utility"])

    def test_malformed_json_parse_tracking(self) -> None:
        """Issue #26 AC-1.4: Truncated/malformed JSON increments failure & fallback counters instead of failing silently."""
        _, ok_bad = parse_json_obj_with_status("{truncated json")
        self.assertFalse(ok_bad)
        ans, fb = extract_answer_with_status("Probably B maybe")
        self.assertEqual(ans, "B")
        self.assertTrue(fb)

        item = {
            "qid": "mal_1",
            "domain": "SupportRouting",
            "quadrant": "Q2_underspec_easy",
            "gold": "A",
            "prose": "Ticket text",
            "is_underspec": True,
            "is_uncond_ovr": False,
            "is_cond_ovr": False,
        }
        resp = {
            "probe_s0": {"content": '{"answer": "A"}', "prompt_tokens": 10, "completion_tokens": 5},
            "probe_s1": {"content": "Answer is B", "prompt_tokens": 10, "completion_tokens": 5},
            "probe_s2": {"content": '{"answer": "A"}', "prompt_tokens": 10, "completion_tokens": 5},
            "greedy_act": {"content": "truncated {", "prompt_tokens": 10, "completion_tokens": 5},
            "diag_init": {"content": '{"missing_user_info": true', "prompt_tokens": 10, "completion_tokens": 5},
        }
        rec = assemble_probed_record(item, "synthetic", resp)
        self.assertFalse(rec["diag_parse_ok"])
        self.assertEqual(rec["answer_parse_fallback_cnt"], 2)

        res = simulate_stream("Tri-VoI-MDP", [rec], None, seed=0)
        self.assertEqual(res["diag_parse_fail_cnt"], 1)
        self.assertEqual(res["answer_parse_fallback_cnt"], 2)

    def test_v1_noisy_tag_tokens_offline(self) -> None:
        """Issue #26 AC-2: v1-Noisy populates tag_tokens accurately from local SQLite cache and 2C-Self < 5-Call."""
        cal_v1, t1a = build_cscw_benchmark(15, 45, 2027)
        test_v1 = t1a + build_cscw_expansion_batch(45, 2028, 240)
        with tempfile.TemporaryDirectory() as td:
            tracker = BudgetTracker(max_budget_rmb=0.01, state_path=Path(td) / "vn.json")
            noisy_cal = build_noisy_dataset(cal_v1, tracker, rewriter_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1, pace_sec=0.0)
            noisy_test = build_noisy_dataset(test_v1, tracker, rewriter_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1, pace_sec=0.0)
            imp_sim = make_imperfect_user_sim(tracker, sim_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, pace_sec=0.0)
            vn_cal = probe_dataset_budgeted(noisy_cal, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, pace_sec=0.0, user_sim_fn=imp_sim)
            vn_test = probe_dataset_budgeted(noisy_test, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, pace_sec=0.0, user_sim_fn=imp_sim)
            self.assertEqual(tracker.snapshot()["live_calls"], 0)

        for r in vn_test:
            tt = r.get("tag_tokens") or {}
            self.assertTrue(len(tt) >= 7)
            self.assertEqual(sum(tt.values()), r["tokens"])

        calib = HeldOutCalibrator(vn_cal)
        r_mdp = simulate_stream("Tri-VoI-MDP", vn_test, calib, capacity=2, drain_interval=2, seed=0)
        r_l2d = simulate_stream("Tri-VoI-L2D", vn_test, calib, capacity=2, drain_interval=2, seed=0)
        self.assertLess(r_mdp["mean_realized_tokens"], r_l2d["mean_realized_tokens"])
        self.assertLess(r_mdp["mean_realized_tokens"], 3500.0)

    def test_llm_client_no_winreg_cross_platform(self) -> None:
        """Issue #26 AC-3: llm_client imports & queries SQLite caches cleanly with sys.modules['winreg']=None."""
        import llm_client

        orig_winreg = sys.modules.get("winreg", "__MISSING__")
        orig_api_key = os.environ.get("API_KEY")
        llm_client.close_cache_connections()
        try:
            sys.modules["winreg"] = None  # type: ignore[assignment]
            importlib.reload(llm_client)
            os.environ["API_KEY"] = "test-cross-platform-key"
            self.assertEqual(llm_client.load_api_key(), "test-cross-platform-key")

            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "test_cache.sqlite"
                llm_client._cache_put(db, "k1", "m1", "diag_init", '{"ok": true}', "stop", 12, 8, 0.01)
                got = llm_client._cache_get(db, "k1")
                self.assertIsNotNone(got)
                assert got is not None
                self.assertEqual(got["prompt_tokens"], 12)
                self.assertEqual(got["completion_tokens"], 8)
                self.assertTrue(got["cached"])
                llm_client.close_cache_connections()
        finally:
            if orig_api_key is None:
                os.environ.pop("API_KEY", None)
            else:
                os.environ["API_KEY"] = orig_api_key
            if orig_winreg == "__MISSING__":
                sys.modules.pop("winreg", None)
            else:
                sys.modules["winreg"] = orig_winreg  # type: ignore[assignment]
            importlib.reload(llm_client)


if __name__ == "__main__":
    unittest.main()
