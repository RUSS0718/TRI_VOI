import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contractnli_triage import (  # noqa: E402
    CLEAN_ESC_RE,
    MANIFEST_FULL_PATH,
    MANIFEST_PILOT_PATH,
    load_contractnli_pilot_dataset,
    load_contractnli_triage_dataset,
)
from controller import HeldOutCalibrator, simulate_stream  # noqa: E402
from llm_client import RESULTS_DIR  # noqa: E402
from overnight.overnight_lib import BudgetTracker  # noqa: E402
from run_contractnli_k2_ablation import _calibrate_turn2_stats, _collect_turn2_for_split, simulate_k2_stream  # noqa: E402
from run_v2_and_public_tri import probe_dataset_profiled  # noqa: E402


class TestContractNLITriage(unittest.TestCase):
    def test_manifests_and_anti_leakage_invariants(self) -> None:
        self.assertTrue(MANIFEST_PILOT_PATH.exists(), "Missing data/contractnli_pilot_manifest.json")
        self.assertTrue(MANIFEST_FULL_PATH.exists(), "Missing data/contractnli_triage_manifest.json")

        pilot_m = json.loads(MANIFEST_PILOT_PATH.read_text(encoding="utf-8"))
        full_m = json.loads(MANIFEST_FULL_PATH.read_text(encoding="utf-8"))

        pilot_items = load_contractnli_pilot_dataset()
        cal_items, test_items = load_contractnli_triage_dataset()
        self.assertEqual(len(pilot_items), 40)
        self.assertEqual(len(cal_items), 60)
        self.assertEqual(len(test_items), 300)

        p_ids = {it["contract_doc_id"] for it in pilot_items}
        c_ids = {it["contract_doc_id"] for it in cal_items}
        t_ids = {it["contract_doc_id"] for it in test_items}
        self.assertEqual(len(p_ids), 40)
        self.assertEqual(len(c_ids), 60)
        self.assertEqual(len(t_ids), 300)
        self.assertEqual(len(p_ids & c_ids), 0)
        self.assertEqual(len(p_ids & t_ids), 0)
        self.assertEqual(len(c_ids & t_ids), 0)
        self.assertEqual(len(p_ids | c_ids | t_ids), 400)

        all_items = pilot_items + cal_items + test_items
        q4_items = [it for it in all_items if it["quadrant"] in ("Q4_resolvable", "Q4_escalate")]
        self.assertEqual(sum(1 for it in q4_items if CLEAN_ESC_RE.search(it["prose"])), 0)

        clean_items = [it for it in all_items if it["quadrant"] in ("Q1_clear_easy", "Q2_underspec_easy", "Q4_resolvable")]
        self.assertEqual(
            sum(1 for it in clean_items if CLEAN_ESC_RE.search(f"{it['prose']} {it['missing_val']}")),
            0,
        )
        self.assertEqual(
            sum(1 for it in all_items if any(s in it["prose"] for s in ("[MISSING]", "Confirmed Patient Findings", "Withheld"))),
            0,
        )

        # Verify no ContractNLI hypothesis text triggers the escalation regex
        for it in all_items:
            for k in ("A", "B", "C", "D"):
                self.assertIn(k, it["valid_choices"])
        self.assertLessEqual(float(pilot_m["anti_leakage_audit"]["q1_vs_q2_length_gap_pct"]), 10.0)
        self.assertLessEqual(float(full_m["anti_leakage_audit"]["q1_vs_q2_length_gap_pct"]), 10.0)
        self.assertEqual(int(full_m["anti_leakage_audit"]["hyp_esc_hits"]), 0)

    def test_saved_reports_and_offline_cache_replay_zero_live(self) -> None:
        pilot_json = RESULTS_DIR / "contractnli_pilot_eval.json"
        full_json = RESULTS_DIR / "contractnli_triage_eval.json"
        k2_json = RESULTS_DIR / "contractnli_k2_ablation.json"
        for p in (pilot_json, full_json, k2_json):
            self.assertTrue(p.exists(), f"Missing result artifact: {p}")

        pilot_obj = json.loads(pilot_json.read_text(encoding="utf-8"))
        self.assertIs(pilot_obj["gates"]["pilot_gate_pass"], True)

        full_obj = json.loads(full_json.read_text(encoding="utf-8"))
        self.assertEqual(full_obj["schema_version"], "contractnli_triage_eval_v1")
        for key in (
            "protocol_independent_clarify",
            "protocol_shared_handoff",
            "protocol_rework_charged",
            "setup_deepseek_generalist",
            "c_ask_sweep_8_cells",
            "official_test_subgroup",
        ):
            self.assertIn(key, full_obj)

        k2_obj = json.loads(k2_json.read_text(encoding="utf-8"))
        self.assertEqual(k2_obj["schema_version"], "contractnli_k2_ablation_v1")
        self.assertIn("independent_clarify", k2_obj["protocols"])
        self.assertIn("rework_charged", k2_obj["protocols"])

        # Offline zero-live-call SQLite cache replay across pilot + cal + test + K=2 Turn-2
        bpath = Path(tempfile.gettempdir()) / "test_cnli_offline_budget.json"
        if bpath.exists():
            bpath.unlink()
        tracker = BudgetTracker(max_budget_rmb=0.01, state_path=bpath)

        pilot_items = load_contractnli_pilot_dataset()
        cal_items, test_items = load_contractnli_triage_dataset()

        _ = probe_dataset_profiled(pilot_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, label="t_p_q35")
        _ = probe_dataset_profiled(pilot_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1, label="t_p_ds")
        q35_cal = probe_dataset_profiled(cal_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, label="t_c_q35")
        q35_test = probe_dataset_profiled(test_items, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, label="t_t_q35")
        _ = probe_dataset_profiled(cal_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1, label="t_c_ds")
        ds_test = probe_dataset_profiled(test_items, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1, label="t_t_ds")

        cal_t2 = _collect_turn2_for_split(q35_cal, tracker, dry_run=False)
        test_t2 = _collect_turn2_for_split(q35_test, tracker, dry_run=False)

        snap = tracker.snapshot()
        self.assertEqual(snap["live_calls"], 0, f"Offline ContractNLI replay triggered live calls: {snap}")
        self.assertEqual(snap["estimated_rmb"], 0.0)

        # Spot-check parity between offline K=1 and saved Deploy-Self Cap=1/3 c=1.5
        calib = HeldOutCalibrator(q35_cal, stratify_post_clear=False)
        ds_ok_post = {
            r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"])
            for r in ds_test
        }
        ref = simulate_stream(
            "Tri-VoI-MDP (Deploy-Self)",
            q35_test,
            calib,
            capacity=1,
            drain_interval=3,
            drift_mode="sudden",
            c_ask=1.5,
            c_defer_base=2.0,
            seed=0,
            cal_probed=q35_cal,
            real_specialist_ok=ds_ok_post,
            real_specialist_protocol="independent_clarify",
            real_specialist_ok_unclarified={r["item"]["qid"]: (r["greedy_ans"] == r["item"]["gold"]) for r in ds_test},
        )
        t2_stats = _calibrate_turn2_stats(q35_cal, cal_t2)
        k1 = simulate_k2_stream(
            "k1", q35_test, calib, test_t2, t2_stats,
            capacity=1, drain_interval=3, c_ask=1.5,
            real_specialist_ok=ds_ok_post, real_specialist_protocol="independent_clarify",
        )
        saved_u = full_obj["protocol_independent_clarify"]["Cap=1/3, c=1.5"]["methods"]["Tri-VoI-MDP (Deploy-Self)"]["mean_utility"]
        self.assertAlmostEqual(round(float(ref["mean_utility"]), 3), saved_u, places=3)
        self.assertAlmostEqual(k1["mean_utility"], saved_u, delta=0.002)


if __name__ == "__main__":
    unittest.main()
