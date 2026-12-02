# -*- coding: utf-8 -*-
"""Offline unit & parity tests for unified CoVoI (`HEB + Online Prop. 5B Soft Guard + Online Pi`)."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import CONTROLLED_FULL_SIM, EXACT_S2OFF_SIM, EXACT_STATIC_SIM, UNIFIED_COVOI_SIM, make_heb_calibrator  # noqa: E402
from run_acl_0api_suite import _real_spec_maps, _run_method_exact  # noqa: E402

REL_TRAJ_DIR = ROOT_DIR / "anonymized_release" / "trajectories"
ACL_SUITE_JSON = ACL_DIR / "all_experiments" / "01_acl_0api_diagnostics" / "acl_0api_suite.json"
MANIFEST_DIR = ACL_DIR / "all_experiments" / "manifests"
LEGACY_RE = re.compile("CoVoI-" + "(Full|" + "Guard|" + "Merged|" + "Online)|Unified-" + "HEB")


class TestUnifiedCoVoI(unittest.TestCase):
    def test_exact_periodic_drain_parity(self) -> None:
        suite = json.loads(ACL_SUITE_JSON.read_text(encoding="utf-8"))
        checks = [
            ("contractnli_triage__qwen35", "contractnli_triage__deepseek", "contractnli_setup_a", 2.919, 1.117),
            ("mediq_test_disjoint__qwen35", "mediq_test_disjoint__deepseek", "mediq_setup_a", 3.611, 3.501),
        ]
        for qslug, dslug, dkey, exp_static, exp_kl in checks:
            q_d = json.loads((REL_TRAJ_DIR / f"{qslug}.json").read_text(encoding="utf-8"))
            d_d = json.loads((REL_TRAJ_DIR / f"{dslug}.json").read_text(encoding="utf-8"))
            cp, tp = q_d["cal"], q_d["test"]
            rok, rgr = _real_spec_maps(d_d["test"])
            rtok, rtok_u = build_real_specialist_token_maps(d_d["test"])
            cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
            cb_heb = make_heb_calibrator(cp, kappa=8.0)

            m_kl, _ = _run_method_exact(
                "KL-PBD+ (Warm, 2C)", tp, cb2, cp, cap=1, di=3, c_ask=1.5,
                real_ok=rok, protocol="independent_clarify",
                real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_STATIC_SIM,
            )
            m_st, _ = _run_method_exact(
                "Tri-VoI-MDP (Deploy-Self)", tp, cb2, cp, cap=1, di=3, c_ask=1.5,
                real_ok=rok, protocol="independent_clarify",
                real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_STATIC_SIM,
            )
            m_uni, _ = _run_method_exact(
                "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=1, di=3, c_ask=1.5,
                real_ok=rok, protocol="independent_clarify",
                real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=UNIFIED_COVOI_SIM,
            )
            self.assertAlmostEqual(m_kl["mean_utility"], exp_kl, places=3)
            self.assertAlmostEqual(m_st["mean_utility"], exp_static, places=3)
            exp_uni = suite["e01_decomposed"][dkey]["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["CoVoI"]["mean_utility"]
            self.assertAlmostEqual(m_uni["mean_utility"], exp_uni, places=3)

    def test_heb_calibrator_shrinkage_bounds(self) -> None:
        cp = json.loads((REL_TRAJ_DIR / "mediq_test_disjoint__qwen35.json").read_text(encoding="utf-8"))["cal"]
        for kappa in (2.0, 8.0, 32.0):
            cb = make_heb_calibrator(cp, kappa=kappa)
            for p_act in cb.coarse_p_act.values():
                self.assertGreaterEqual(p_act, 0.0)
                self.assertLessEqual(p_act, 1.0)
            for obs_p in (False, True):
                probs = cb.tri_probs_self[(True, obs_p)]
                self.assertEqual(len(probs), 3)
                for p in probs:
                    self.assertGreaterEqual(p, 0.0)
                    self.assertLessEqual(p, 1.0)
                self.assertAlmostEqual(sum(probs), 1.0, places=6)

    def test_acl_manifests_zero_leakage(self) -> None:
        sh = json.loads((MANIFEST_DIR / "sharc_triage_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sh["cal_items"]), 60)
        self.assertEqual(len(sh["test_items"]), 240)
        sh_c_trees = {x["tree_id"] for x in sh["cal_items"]}
        sh_t_trees = {x["tree_id"] for x in sh["test_items"]}
        self.assertEqual(len(sh_c_trees & sh_t_trees), 0)

        tau = json.loads((MANIFEST_DIR / "taubench_triage_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(tau["cal_items"]), 60)
        self.assertEqual(len(tau["test_items"]), 240)
        tau_c_users = {x["user_id"] for x in tau["cal_items"]}
        tau_t_users = {x["user_id"] for x in tau["test_items"]}
        self.assertEqual(len(tau_c_users & tau_t_users), 0)

    def test_zero_legacy_variant_strings(self) -> None:
        targets = [
            ROOT_DIR / "README.md",
            ROOT_DIR / "README_zh.md",
            ACL_DIR / "README.md",
            ACL_DIR / "all_experiments" / "README.md",
            *sorted((ACL_DIR / "all_experiments" / "01_acl_0api_diagnostics").glob("*.md")),
            *sorted((ACL_DIR / "tables").glob("*.tex")),
        ]
        for path in targets:
            txt = path.read_text(encoding="utf-8")
            m = LEGACY_RE.search(txt)
            self.assertIsNone(m, f"Found legacy variant term {m.group(0) if m else ''} in {path}")

    def test_exact_s2off_zero_stage2_override_deferrals(self) -> None:
        q_d = json.loads((REL_TRAJ_DIR / "contractnli_triage__qwen35.json").read_text(encoding="utf-8"))
        d_d = json.loads((REL_TRAJ_DIR / "contractnli_triage__deepseek.json").read_text(encoding="utf-8"))
        cp, tp = q_d["cal"], q_d["test"]
        rok, rgr = _real_spec_maps(d_d["test"])
        rtok, rtok_u = build_real_specialist_token_maps(d_d["test"])
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        m_on, r_on = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=1, di=3, c_ask=1.5,
            real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_STATIC_SIM,
        )
        m_off, r_off = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=1, di=3, c_ask=1.5,
            real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=EXACT_S2OFF_SIM,
        )
        s2_on_defer = sum(
            1 for r in r_on for tr in r["item_trace"]
            if tr is not None and tr["did_ask"] and (not tr["post_missing"]) and tr["post_ovr_conf"] and tr["did_defer"]
        )
        s2_off_defer = sum(
            1 for r in r_off for tr in r["item_trace"]
            if tr is not None and tr["did_ask"] and (not tr["post_missing"]) and tr["post_ovr_conf"] and tr["did_defer"]
        )
        self.assertGreater(s2_on_defer, 0)
        self.assertEqual(s2_off_defer, 0)
        self.assertNotAlmostEqual(m_on["mean_utility"], m_off["mean_utility"], places=4)

    def test_controlled_full_sim_parity_on_covoi(self) -> None:
        q_d = json.loads((REL_TRAJ_DIR / "contractnli_triage__qwen35.json").read_text(encoding="utf-8"))
        d_d = json.loads((REL_TRAJ_DIR / "contractnli_triage__deepseek.json").read_text(encoding="utf-8"))
        cp, tp = q_d["cal"], q_d["test"]
        rok, rgr = _real_spec_maps(d_d["test"])
        rtok, rtok_u = build_real_specialist_token_maps(d_d["test"])
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        m_uni, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=1, di=3, c_ask=1.5,
            real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=UNIFIED_COVOI_SIM,
        )
        m_full, _ = _run_method_exact(
            "Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, cp, cap=1, di=3, c_ask=1.5,
            real_ok=rok, protocol="independent_clarify",
            real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, sim_fn=CONTROLLED_FULL_SIM,
        )
        self.assertAlmostEqual(m_uni["mean_utility"], m_full["mean_utility"], places=6)


if __name__ == "__main__":
    unittest.main()
