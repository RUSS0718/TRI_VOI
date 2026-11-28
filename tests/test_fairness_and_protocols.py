import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from canonical_suites import assert_canonical_12_unique  # noqa: E402
from controller import HeldOutCalibrator, simulate_stream  # noqa: E402
from run_all import holm_bonferroni  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def _make_synth_rec(
    qid: str,
    *,
    obs_missing: bool = True,
    clarify_q: str = "",
    greedy_ans: str = "B",
    post_ans: str = "A",
    gold: str = "A",
    require_defer_for_ok: bool = True,
) -> Dict[str, Any]:
    return {
        "item": {
            "qid": qid,
            "domain": "MediQTestDisjoint",
            "quadrant": "Q4_escalate",
            "gold": gold,
            "prose": f"Vignette {qid}",
            "is_underspec": True,
            "is_uncond_ovr": False,
            "is_cond_ovr": True,
            "require_defer_for_ok": require_defer_for_ok,
            "missing_changes_gold": True,
        },
        "model_id": "synth",
        "valid_choices": ["A", "B", "C", "D"],
        "samples": [greedy_ans, greedy_ans, greedy_ans],
        "entropy": 0.0,
        "maj_count": 3,
        "greedy_ans": greedy_ans,
        "obs_missing": obs_missing,
        "obs_pot_ovr": True,
        "obs_conf_ovr": True,
        "clarify_q": clarify_q,
        "post_ans": post_ans,
        "post_s1": post_ans,
        "post_ovr_conf": True,
        "post_missing": False,
        "post_missing_parsed": True,
        "diag_parse_ok": True,
        "post_parse_ok": True,
        "answer_parse_fallback_cnt": 0,
        "tokens": 200,
        "tag_tokens": {
            "probe_s0": 50,
            "probe_s1": 50,
            "probe_s2": 50,
            "greedy_act": 25,
            "diag_init": 25,
            "post_ask_combined": 0,
            "post_ask_s1": 0,
            "acl_voi_belief": 0,
        },
    }


class TestFairnessAndClinicalProtocols(unittest.TestCase):
    def test_three_specialist_protocols_exact(self) -> None:
        """Issue #28 AC-2: Unclarified underspecified deferral behaves distinctly across Protocols I, II, III."""
        # Test item has empty clarify_q -> ASK blocked -> did_ask=False, greedy fails (p_act=0.05) -> did_defer=True!
        cal = [_make_synth_rec(f"c_{i}", obs_missing=True, clarify_q="Ask?", greedy_ans="B", post_ans="B", gold="A") for i in range(6)]
        test = [_make_synth_rec("t_1", obs_missing=True, clarify_q="", greedy_ans="B", post_ans="A", gold="A")]
        eb = HeldOutCalibrator(cal, zero_oracle=True)

        ds_post = {"t_1": True}     # post_ans == gold
        ds_greedy = {"t_1": False}  # greedy_ans != gold

        r_indep = simulate_stream(
            "Tri-VoI-MDP (Deploy-Self)", test, eb, capacity=2, drain_interval=2,
            c_ask=1.5, c_defer_base=2.0, seed=0,
            real_specialist_ok=ds_post, real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified=ds_greedy,
        )
        r_shared = simulate_stream(
            "Tri-VoI-MDP (Deploy-Self)", test, eb, capacity=2, drain_interval=2,
            c_ask=1.5, c_defer_base=2.0, seed=0,
            real_specialist_ok=ds_post, real_specialist_protocol="shared_handoff",
            real_specialist_ok_unclarified=ds_greedy,
        )
        r_rework = simulate_stream(
            "Tri-VoI-MDP (Deploy-Self)", test, eb, capacity=2, drain_interval=2,
            c_ask=1.5, c_defer_base=2.0, seed=0,
            real_specialist_ok=ds_post, real_specialist_protocol="rework_charged",
            real_specialist_ok_unclarified=ds_greedy,
        )
        # All three deferred without asking:
        for r in (r_indep, r_shared, r_rework):
            self.assertEqual(r["ask_rate_pct"], 0.0)
            self.assertEqual(r["defer_rate_pct"], 100.0)
        # indep: +10 - 2 = +8.0; shared: -10 - 2 = -12.0; rework: +10 - 2 - 1.5 = +6.5
        self.assertAlmostEqual(r_indep["mean_utility"], 8.0, places=6)
        self.assertAlmostEqual(r_shared["mean_utility"], -12.0, places=6)
        self.assertAlmostEqual(r_rework["mean_utility"], 6.5, places=6)

        with self.assertRaises(ValueError):
            simulate_stream("Tri-VoI-MDP (Deploy-Self)", test, eb, real_specialist_protocol="bogus_proto")

    def test_single_factor_2c_self_naor_vs_mdp(self) -> None:
        """All 4 2C-Self+Naor variants operate with zero oracle_revealed and zero DP solves."""
        cal = [_make_synth_rec(f"c_{i}", obs_missing=(i % 2 == 0), clarify_q=("Missing?" if i % 2 == 0 else "")) for i in range(10)]
        test = [_make_synth_rec(f"t_{i}", obs_missing=(i % 2 == 0), clarify_q=("Missing?" if i % 2 == 0 else "")) for i in range(12)]
        eb = HeldOutCalibrator(cal, zero_oracle=True)
        for naor_m, mdp_m in [
            ("Tri-VoI-L2D (2C-Self)", "Tri-VoI-MDP (Deploy-Self)"),
            ("Calibrated-Cascade+Naor (2C-Self)", "Calibrated-Cascade+MDP (2C-Self)"),
            ("Joint-Greedy+Naor (2C-Self)", "Joint-Greedy+MDP (2C-Self)"),
            ("ACL-2026-VoI (Live)+Full-Defer+Naor (2C-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
        ]:
            rn = simulate_stream(naor_m, test, eb, capacity=1, drain_interval=3, seed=0)
            rm = simulate_stream(mdp_m, test, eb, capacity=1, drain_interval=3, seed=0)
            self.assertEqual(rn["dp_solve_cnt"], 0, msg=f"{naor_m} should not solve DP")
            self.assertGreater(rm["dp_solve_cnt"], 0, msg=f"{mdp_m} should solve DP")

    def test_section10_json_completeness_and_holm(self) -> None:
        """Issue #28 AC-1, AC-3, AC-4: 3 protocols present, Setup A deterministic+30 perms, exact Holm & CI fields."""
        mtd = json.loads((RESULTS_DIR / "mediq_test_disjoint_eval.json").read_text(encoding="utf-8"))
        self.assertEqual(mtd["budget"]["live_calls"], 0)
        for pkey in ("protocol_independent_clarify", "protocol_shared_handoff", "protocol_rework_charged", "setup_deepseek_generalist"):
            self.assertIn(pkey, mtd)

        regimes = ["Cap=2, c=1.5", "Cap=2, c=3.0", "Cap=1/3, c=1.5", "Cap=1/3, c=3.0"]
        for pkey in ("protocol_independent_clarify", "protocol_shared_handoff", "protocol_rework_charged"):
            pdata = mtd[pkey]
            self.assertTrue(pdata["_meta"]["deterministic_specialist"])
            self.assertFalse(pdata["_meta"]["specialist_stochastic"])
            self.assertEqual(pdata["_meta"]["n_seeds"], 1)
            global_raw = {}
            global_stored = {}
            for rg in regimes:
                rdat = pdata[rg]
                self.assertIn("order_permutations_30", rdat)
                self.assertEqual(rdat["order_permutations_30"]["n_permutations"], 30)
                for fkey, expected_sz in [("family_a_primary", 3), ("family_b_mdp_vs_naor_2c_self", 4)]:
                    fdict = rdat[fkey]
                    self.assertEqual(len(fdict), expected_sz)
                    raw_map = {}
                    for tk, obj in fdict.items():
                        for req in ("delta_mean", "ci95", "raw_p", "holm_p", "global_holm_p", "family_name", "family_size", "block_size", "n_boot"):
                            self.assertIn(req, obj)
                        self.assertIsInstance(obj["ci95"], list)
                        self.assertEqual(len(obj["ci95"]), 2)
                        self.assertEqual(obj["family_size"], expected_sz)
                        raw_map[tk] = obj["raw_p"]
                        global_raw[f"{rg}::{fkey}::{tk}"] = obj["raw_p"]
                        global_stored[f"{rg}::{fkey}::{tk}"] = obj["global_holm_p"]
                    re_holm = holm_bonferroni(raw_map)
                    for tk, obj in fdict.items():
                        self.assertAlmostEqual(obj["holm_p"], re_holm[tk], delta=1e-6)
            re_global = holm_bonferroni(global_raw)
            for gk, gv in global_stored.items():
                self.assertAlmostEqual(gv, re_global[gk], delta=1e-6)

    def test_canonical_12_and_96_cells(self) -> None:
        """Issue #27 AC-1 & AC-2: 12 deduplicated unique suites & strictly 96 c_ask sweep records."""
        attr = json.loads((RESULTS_DIR / "attribution_and_dedup_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(attr["budget"]["live_calls"], 0)
        assert_canonical_12_unique(attr["canonical_suites_12"])
        assert_canonical_12_unique([r["suite"] for r in attr["part_b_single_factor_2c_self"] if r["regime"] == "Cap=1/3, c=1.5"])
        assert_canonical_12_unique([r["suite"] for r in attr["part_e_matched_2c_self_attribution"] if r["regime"] == "Cap=1/3, c=1.5"])
        self.assertEqual(len(attr["part_f_c_ask_regime_map"]), 96)

    def test_section5_shared_calibrator_and_columns(self) -> None:
        """Issue #27 AC-3: Section 5 resplits share one HeldOutCalibrator and include CC/JG+MDP (2C-S)."""
        src = (REPO_ROOT / "run_deploy_self_canonical_upgrade.py").read_text(encoding="utf-8")
        self.assertNotIn("eb_unif if m ==", src)
        self.assertIn("HeldOutCalibrator(cal_s, stratify_post_clear=False)", src)

        up = json.loads((RESULTS_DIR / "deploy_self_canonical_upgrade.json").read_text(encoding="utf-8"))
        self.assertEqual(up["budget"]["live_calls"], 0)
        for row in up["resplits_20"]:
            st = row["stats"]
            self.assertIn("Calibrated-Cascade+MDP (2C-Self)", st)
            self.assertIn("Joint-Greedy+MDP (2C-Self)", st)

    def test_latex_table3_full8_and_escaping(self) -> None:
        """Issue #27 AC-4 & AC-5: Full-8 Table 3 present, valid LaTeX escaping, Fig 1(a) fixed."""
        tex = (RESULTS_DIR / "ijcai2027_canonical_tables.tex").read_text(encoding="utf-8")
        for expected_suite in [
            "v1-Clean (Q3.5)",
            "v2 (DS-V3.2)",
            "v2 (Q3.5)",
            "v2 (Hy4)",
            "PT (Q3.5, $c_{\\mathrm{def}}=2$)",
            "PT (Q3.5, $c_{\\mathrm{def}}=4$)",
            "PT (DS-V3.2, $c_{\\mathrm{def}}=2$)",
            "PT (DS-V3.2, $c_{\\mathrm{def}}=4$)",
        ]:
            self.assertIn(expected_suite, tex, msg=f"Missing suite {expected_suite} in .tex Table 3")
        self.assertNotIn("`", tex)
        self.assertNotIn("->", tex)
        # Ensure no unescaped underscore in prose outside `%` comments, `\label{...}`, and `$...$` math spans
        no_comments = re.sub(r"(?m)^%.*$", "", tex)
        no_labels = re.sub(r"\\label\{[^}]*\}", "", no_comments)
        no_math = re.sub(r"\$[^$]*\$", "", no_labels)
        self.assertIsNone(re.search(r"(?<!\\)_", no_math), msg=f"Found unescaped underscore outside math/label mode")
        self.assertEqual(tex.count("\\begin{table"), tex.count("\\end{table"))
        self.assertEqual(tex.count("\\begin{tabular}"), tex.count("\\end{tabular}"))

        fig_src = (REPO_ROOT / "generate_ijcai_figures.py").read_text(encoding="utf-8")
        self.assertIn("c_ask=1.5", fig_src)
        self.assertNotIn("c_def=1.5", fig_src)


if __name__ == "__main__":
    unittest.main()
