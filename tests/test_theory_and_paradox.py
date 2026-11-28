import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller import HeldOutCalibrator  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def _make_cal_rec(qid: str, *, obs_pot_ovr: bool, post_correct: bool) -> Dict[str, Any]:
    post_ans = "A" if post_correct else "B"
    return {
        "item": {
            "qid": qid,
            "domain": "SynthDomain",
            "quadrant": "Q4_escalate" if obs_pot_ovr else "Q2_underspec_easy",
            "gold": "A",
            "prose": f"Item {qid}",
            "is_underspec": True,
            "is_uncond_ovr": False,
            "is_cond_ovr": bool(obs_pot_ovr),
            "require_defer_for_ok": False,
            "missing_changes_gold": True,
        },
        "model_id": "synth",
        "valid_choices": ["A", "B", "C"],
        "samples": ["C", "C", "C"],
        "entropy": 0.0,
        "maj_count": 3,
        "greedy_ans": "C",
        "obs_missing": True,
        "obs_pot_ovr": bool(obs_pot_ovr),
        "obs_conf_ovr": False,
        "clarify_q": "Need field?",
        "post_ans": post_ans,
        "post_s1": post_ans,
        "post_ovr_conf": True,
        "post_missing": False,
        "post_missing_parsed": True,
        "diag_parse_ok": True,
        "post_parse_ok": True,
        "answer_parse_fallback_cnt": 0,
        "tokens": 100,
    }


class TestTheoryAndParadox(unittest.TestCase):
    def test_no_phantom_claims_in_tracked_markdown(self) -> None:
        """Issue #29 AC-1: Active tracked Markdown files contain zero phantom claims or stale suite counts."""
        md_files = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "README_zh.md",
            REPO_ROOT / "PAPER_STORY_AND_STATUS.md",
            REPO_ROOT / "GLOSSARY.md",
            REPO_ROOT / "results" / "README.md",
            REPO_ROOT / "docs" / "theory" / "ijcai2027_three_theorem_proofs.md",
            RESULTS_DIR / "theory" / "theory_verification.md",
            RESULTS_DIR / "ijcai2027_canonical_tables.md",
            RESULTS_DIR / "attribution_and_dedup_audit.md",
            RESULTS_DIR / "mediq_test_disjoint_eval.md",
            RESULTS_DIR / "prop5_paradox_audit.md",
        ]
        forbidden = [
            re.compile(r"\\mathcal\{O\}\(\\log"),
            re.compile(r"O\(\\log\s*N\)"),
            re.compile(r"\bsubmodular", re.IGNORECASE),
            re.compile(r"次模"),
            re.compile(r"极小化极大后悔界"),
            re.compile(r"\b13 suites\b"),
            re.compile(r"13 套件|13 个评估套件|跨 13 套件"),
            re.compile(r"\b40-cell\b|40 `c_ask`|40 个 `c_ask`"),
            re.compile(r"\b5/7\b"),
            re.compile(r"所有\s*4\s*组[^\n]*p\s*<\s*0\.05|all four[^\n]*p\s*<\s*0\.05", re.IGNORECASE),
        ]
        for path in md_files:
            txt = path.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(pat.search(txt), msg=f"Phantom/stale pattern {pat.pattern!r} matched in {path}")
            for line in txt.splitlines():
                if "proposition 5" in line.lower() and "minimax" in line.lower() and "bound" in line.lower():
                    low = line.lower()
                    self.assertTrue(
                        ("not" in low) or ("does not" in low) or ("并非" in line),
                        msg=f"Unqualified Proposition 5 minimax bound claim in {path}: {line}",
                    )

    def test_corollary_1_full_domain_both_regimes(self) -> None:
        """Issue #29 AC-2: Corollary 1 matches exact 3-piece analytical formula (<1e-9) for Q1*,rw < 0 and Q1*,rw > 0."""
        tv = json.loads((RESULTS_DIR / "theory" / "theory_verification.json").read_text(encoding="utf-8"))
        cor = tv["theorem_1"]["corollary_1_full_domain"]
        neg = cor["negative_q1_rw"]
        pos = cor["positive_q1_rw"]
        self.assertLess(neg["q1_rework_star"], 0.0)
        self.assertGreater(neg["q1_star"], 0.0)
        self.assertGreater(neg["delta_at_q0"], 0.0)
        self.assertLess(neg["max_abs_err"], 1e-9)
        self.assertEqual(len(neg["rows"]), 16)

        self.assertGreater(pos["q1_rework_star"], 0.0)
        self.assertLess(pos["q1_star"], 15.0)
        self.assertEqual(len(pos["pieces_present"]), 3)
        self.assertLess(pos["max_abs_err"], 1e-9)
        self.assertEqual(len(pos["rows"]), 16)

    def test_theorem4_independent_dp_and_two_pool_audits(self) -> None:
        """Issue #29 AC-3: Independent exact single-pool DP cross-check, online approx audit, and 2-pool joint DP gap."""
        tv = json.loads((RESULTS_DIR / "theory" / "theory_verification.json").read_text(encoding="utf-8"))
        t4 = tv["theorem_4"]
        oa = t4["theorem4_online_approx_audit"]
        self.assertLess(oa["cross_check_max_abs_err"], 1e-9)
        self.assertEqual(len(oa["regimes"]), 2)
        for rg in oa["regimes"]:
            self.assertIn("mean_abs_shadow_err", rg)
            self.assertIn("max_abs_shadow_err", rg)
            self.assertIn("same_state_action_agreement_pct", rg)
            self.assertIn("util_diff_online_minus_exact", rg)
            self.assertLess(rg["online_dp_solves"], rg["exact_dp_solves_per_seed"])

        tp = t4["theorem4_two_pool_joint_vs_marginal"]
        self.assertGreaterEqual(tp["joint_opt_V0"], tp["marginal_policy_V0"] - 1e-9)
        self.assertGreater(tp["shadow_price_mean_abs_err_senior"], 0.0)
        tpd = tp["drifted_junior"]
        self.assertGreaterEqual(tpd["joint_opt_V0"], tpd["marginal_policy_V0"] - 1e-9)
        self.assertGreaterEqual(tpd["max_grid_V_gap_q0_5"], 0.0)

    def test_prop5_paradox_attribution_coverage(self) -> None:
        """Issue #30 AC-1 & AC-2: 8 focal cells covered offline + Prop 5B numerical verification."""
        audit = json.loads((RESULTS_DIR / "prop5_paradox_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["budget"]["live_calls"], 0)
        cells = audit["focal_8_cells_attribution"]
        self.assertEqual(len(cells), 8)
        self.assertEqual(sum(1 for c in cells if c["role"] == "losing"), 5)
        self.assertEqual(sum(1 for c in cells if c["role"] == "winning"), 3)
        for c in cells:
            for key in ("q3_starvation_util_loss", "q3_defer_drop_pp", "q2_stage2_defer_pct_mdp", "q2_post_ovr_fp_rate", "prop5b", "quads"):
                self.assertIn(key, c)
            self.assertEqual(len(c["quads"]), 5)

        tv = json.loads((RESULTS_DIR / "theory" / "theory_verification.json").read_text(encoding="utf-8"))
        p5b = tv["proposition_5b_congestion_misdiagnosis"]
        self.assertLess(p5b["max_abs_err"], 1e-9)
        self.assertEqual(p5b["empirical_sign_match"]["total"], 8)

    def test_stratify_post_ovr_zero_leakage_and_full_coverage(self) -> None:
        """Issue #30 AC-3: stratify_post_ovr is strictly cal_probed-only and evaluated across 96 cells + 20 resplits + MediQ."""
        cal = (
            [_make_cal_rec(f"c_f_{i}", obs_pot_ovr=False, post_correct=True) for i in range(10)]
            + [_make_cal_rec(f"c_t_{i}", obs_pot_ovr=True, post_correct=False) for i in range(10)]
        )
        eb_base = HeldOutCalibrator(cal, stratify_post_ovr=False, zero_oracle=True)
        eb_strat = HeldOutCalibrator(cal, stratify_post_ovr=True, zero_oracle=True)
        self.assertAlmostEqual(eb_base.get_p_post_ovr_self(False), eb_base.p_post_ovr_self, places=9)
        self.assertAlmostEqual(eb_base.get_p_post_ovr_self(True), eb_base.p_post_ovr_self, places=9)
        self.assertGreater(eb_strat.get_p_post_ovr_self(False), 0.75)
        self.assertLess(eb_strat.get_p_post_ovr_self(True), 0.20)

        audit = json.loads((RESULTS_DIR / "prop5_paradox_audit.json").read_text(encoding="utf-8"))
        ab = audit["calibrator_stratify_post_ovr_ablation"]
        v = ab["verdict"]
        self.assertEqual(v["improved_96"] + v["tied_96"] + v["degraded_96"], 96)
        self.assertEqual(len(ab["resplits_20_all_10"]), 10)
        self.assertEqual(len(ab["mediq_test_disjoint_all_16"]), 16)


if __name__ == "__main__":
    unittest.main()
