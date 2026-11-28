import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller import (  # noqa: E402
    HeldOutCalibrator,
    build_real_specialist_token_maps,
    simulate_stream,
)
from external_baselines import KLPBDController  # noqa: E402
from llm_client import _make_key  # noqa: E402
from mediq_test_disjoint import load_mediq_test_disjoint_dataset  # noqa: E402
from overnight.overnight_lib import BudgetTracker  # noqa: E402
from probe_profiles import build_wave_a_specs, build_wave_b_specs  # noqa: E402
from run_v2_and_public_tri import probe_dataset_profiled  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
ANON_DIR = REPO_ROOT / "anonymized_release"
ANONYMITY_RE = re.compile(
    r"(RUSS0718|CQX|d:\\research|d:/research|C:\\Users|C:/Users|winreg|sk-[A-Za-z0-9]{10,}|API_KEY)",
    re.IGNORECASE,
)


def _sqlite_tokens_for_spec(db_path: Path, model_id: str, spec: Dict[str, Any]) -> int:
    key = _make_key(
        model_id=model_id,
        messages=spec["messages"],
        temperature=float(spec.get("temperature", 0.0)),
        max_tokens=max(1024, int(spec.get("max_tokens", 1024))),
        tag=str(spec.get("tag", "default")),
        seed_idx=int(spec.get("seed_idx", 0)),
    )
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute("SELECT prompt_tokens, completion_tokens FROM cache_v1 WHERE key=?", (key,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise AssertionError(f"Missing cache row in {db_path.name} for tag={spec.get('tag')}")
    return int(row[0]) + int(row[1])


class TestMilestone4ParityAndRepro(unittest.TestCase):
    def test_related_work_matrix_complete_and_transparent(self) -> None:
        """Issue #31 AC-1: Related work matrix covers all 7 papers, resource tuple, code lines & transparent naming."""
        p = REPO_ROOT / "docs" / "related_work_and_baseline_matrix.md"
        self.assertTrue(p.exists(), "Missing docs/related_work_and_baseline_matrix.md")
        txt = p.read_text(encoding="utf-8")
        for ref in (
            "ACL-2026-VoI",
            "KL-PBD",
            "Lykouris & Weng",
            "Montreuil et al.",
            "Zhang & Choi",
            "Mozannar & Sontag",
            "Tri-VoI-MDP",
            "KL-PBD+ (Warm, 2C)",
            "external_baselines.py",
            "controller.py",
            "source-aligned adaptation",
        ):
            self.assertIn(ref, txt, msg=f"Missing required reference/phrase {ref!r} in capability matrix")
        for col in ("Action Space", "Nominal Call Budget", "Calibration Labels", "Queue Congestion Model"):
            self.assertIn(col, txt)
        self.assertNotIn("100% exact reproduction", txt.lower())
        self.assertNotIn("100% 原文复现", txt)

    def test_kl_pbd_2c_four_levels_no_samples_and_tables(self) -> None:
        """Issue #31 AC-2: KL-PBD+ (Warm, 2C) uses strictly 4 levels over (obs_missing, obs_pot_ovr) without samples."""
        cal_min: List[Dict[str, Any]] = []
        for idx, (om, op) in enumerate([(False, False), (False, True), (True, False), (True, True)] * 2):
            cal_min.append({
                "item": {"qid": f"c_{idx}", "gold": "A", "require_defer_for_ok": False},
                "obs_missing": om,
                "obs_pot_ovr": op,
                "greedy_ans": "A" if not om else "B",
            })
        ctrl = KLPBDController(variant="kl_pbd_plus_warm", cal_probed=cal_min, two_call=True)
        self.assertEqual(ctrl.num_levels, 4)
        levels = [ctrl.level_of(r) for r in cal_min[:4]]
        self.assertEqual(levels, [0, 1, 2, 3])

        # Verify should_defer executes without samples/maj_count keys
        res = ctrl.should_defer(
            {"obs_missing": True, "obs_pot_ovr": False, "greedy_ans": "B", "item": {"gold": "A"}},
            b=1, rem_steps=10, r_ok=10.0, r_err=-10.0, p_e_hat=0.90,
        )
        self.assertIsInstance(res, bool)

        with self.assertRaises(ValueError):
            KLPBDController(variant="kl_pbd_plus_warm", sc_only=True, two_call=True)

        tables_md = (RESULTS_DIR / "ijcai2027_canonical_tables.md").read_text(encoding="utf-8")
        self.assertIn("KL-PBD+ (W, 2C)", tables_md)
        self.assertIn("KL-PBD+ (Warm, 2C)", tables_md)

        mtd = json.loads((RESULTS_DIR / "mediq_test_disjoint_eval.json").read_text(encoding="utf-8"))
        for pkey in ("protocol_independent_clarify", "protocol_shared_handoff", "protocol_rework_charged", "setup_deepseek_generalist"):
            self.assertIn("KL-PBD+ (Warm, 2C)", mtd[pkey]["Cap=2, c=1.5"]["methods"])

        attr = json.loads((RESULTS_DIR / "attribution_and_dedup_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(len(attr["part_h_kl_pbd_2c_and_token_ledger"]), 24)

    def test_token_ledger_exact_sqlite_zero_error(self) -> None:
        """Issue #31 AC-3: Per-item eager, lazy, specialist, and total tokens match raw SQLite bytes with 0 error."""
        _, test_items = load_mediq_test_disjoint_dataset()
        cal_items, _ = load_mediq_test_disjoint_dataset()
        with tempfile.TemporaryDirectory() as td:
            bt = BudgetTracker(max_budget_rmb=0.01, state_path=Path(td) / "b.json")
            q35_cal = probe_dataset_profiled(cal_items[:20], "Qwen/Qwen3.5-35B-A3B", bt, dry_run=False, workers=1)
            q35_sub = probe_dataset_profiled(test_items[:24], "Qwen/Qwen3.5-35B-A3B", bt, dry_run=False, workers=1)
            ds_sub = probe_dataset_profiled(test_items[:24], "deepseek-ai/DeepSeek-V3.2", bt, dry_run=False, workers=1)
            self.assertEqual(bt.snapshot()["live_calls"], 0)

        db_q35 = RESULTS_DIR / "cache_Qwen_Qwen3.5-35B-A3B.sqlite"
        db_ds = RESULTS_DIR / "cache_deepseek-ai_DeepSeek-V3.2.sqlite"
        self.assertTrue(db_q35.exists() and db_ds.exists())

        # Direct byte-exact check against cache_v1 rows for every test item
        for rec_q, rec_d in zip(q35_sub, ds_sub):
            it = rec_q["item"]
            wa = build_wave_a_specs(it, dry_run=False)
            spec_by_tag = {sp["tag"]: sp for sp in wa}
            cq = rec_q["clarify_q"]
            if cq:
                _, _, wb = build_wave_b_specs(it, cq, dry_run=False, include_acl_voi=True)
                for sp in wb:
                    canonical_tag = "post_ask_combined" if sp["tag"].startswith("post_ask_combined") else sp["tag"]
                    spec_by_tag[canonical_tag] = sp
            for tag, sp in spec_by_tag.items():
                exact_tok = _sqlite_tokens_for_spec(db_q35, "Qwen/Qwen3.5-35B-A3B", sp)
                self.assertEqual(int(rec_q["tag_tokens"][tag]), exact_tok, msg=f"Q35 mismatch {it['qid']} {tag}")

            wa_d = build_wave_a_specs(it, dry_run=False)
            greedy_sp_d = next(sp for sp in wa_d if sp["tag"] == "greedy_act")
            exact_d_greedy = _sqlite_tokens_for_spec(db_ds, "deepseek-ai/DeepSeek-V3.2", greedy_sp_d)
            self.assertEqual(int(rec_d["tag_tokens"]["greedy_act"]), exact_d_greedy)

        ds_ok_post = {r["item"]["qid"]: ((r["post_ans"] if r["item"]["is_underspec"] else r["greedy_ans"]) == r["item"]["gold"]) for r in ds_sub}
        ds_ok_uncl = {r["item"]["qid"]: (r["greedy_ans"] == r["item"]["gold"]) for r in ds_sub}
        ds_tok_post, ds_tok_uncl = build_real_specialist_token_maps(ds_sub)
        calib = HeldOutCalibrator(q35_cal, zero_oracle=True)

        for proto in ("independent_clarify", "shared_handoff", "rework_charged"):
            for meth in ("Direct-ACT", "KL-PBD+ (Warm)", "KL-PBD+ (Warm, 2C)", "Tri-VoI-L2D", "Tri-VoI-MDP (Deploy-Self)", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"):
                res = simulate_stream(
                    meth, q35_sub, calib, capacity=2, drain_interval=2, seed=0, cal_probed=q35_cal,
                    real_specialist_ok=ds_ok_post, real_specialist_protocol=proto,
                    real_specialist_ok_unclarified=ds_ok_uncl,
                    real_specialist_tokens=ds_tok_post, real_specialist_tokens_unclarified=ds_tok_uncl,
                )
                ge = res["per_item_generalist_tokens_eager"]
                gl = res["per_item_generalist_tokens_lazy"]
                sp_t = res["per_item_specialist_tokens"]
                te = res["per_item_total_system_tokens"]
                tl = res["per_item_total_system_tokens_lazy"]
                self.assertTrue((gl <= ge).all(), msg=f"lazy > eager for {meth} {proto}")
                self.assertTrue(((ge - gl) >= -1e-9).all())
                self.assertAlmostEqual(float((te - (ge + sp_t)).max()), 0.0, places=9)
                self.assertAlmostEqual(float((tl - (gl + sp_t)).max()), 0.0, places=9)
                self.assertAlmostEqual(float(res["mean_total_system_tokens"]), float(res["mean_generalist_tokens_eager"] + res["mean_specialist_tokens"]), places=9)
                if meth in ("Direct-ACT", "KL-PBD+ (Warm, 2C)", "KL-PBD+ (Warm)"):
                    self.assertTrue((gl == ge).all(), msg=f"{meth} lazy must equal eager")

    def test_anonymized_release_zero_pii_and_no_sqlite(self) -> None:
        """Issue #32 AC-1: Full regex scan over anonymized_release/ yields strictly 0 hits and 0 SQLite/.git files."""
        self.assertTrue(ANON_DIR.exists(), "Run export_anonymous_artifact.py first to populate anonymized_release/")
        hits: List[str] = []
        file_count = 0
        for p in sorted(ANON_DIR.rglob("*")):
            self.assertNotIn(".git", p.parts)
            if p.is_dir():
                continue
            file_count += 1
            self.assertNotIn(p.suffix.lower(), (".sqlite", ".sqlite3", ".db"))
            if p.suffix.lower() == ".png":
                continue
            txt = p.read_bytes().decode("utf-8", errors="ignore")
            m = ANONYMITY_RE.search(txt)
            if m:
                hits.append(f"{p.relative_to(ANON_DIR)} -> {m.group(0)!r}")
        self.assertGreater(file_count, 30)
        self.assertEqual(hits, [], msg=f"Anonymity violations found: {hits}")

        for tf in (ANON_DIR / "trajectories").glob("*.json"):
            data = json.loads(tf.read_text(encoding="utf-8"))
            for split in ("cal", "test"):
                for rec in data[split]:
                    self.assertNotIn("prose", rec["item"])
                    self.assertNotIn("oracle_reply", rec)

    def test_offline_reproduce_ijcai2027_verify_hashes(self) -> None:
        """Issue #32 AC-2: reproduce_ijcai2027.py --block-network --verify-hashes exits 0 without API_KEY."""
        self.assertTrue((ANON_DIR / "reproduce_ijcai2027.py").exists())
        self.assertTrue((ANON_DIR / "manifest_sha256.json").exists())
        clean_env = dict(os.environ)
        clean_env.pop("API_KEY", None)
        clean_env["PYTHONUTF8"] = "1"
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        with tempfile.TemporaryDirectory() as td:
            cmd = [
                sys.executable,
                "-B",
                str(ANON_DIR / "reproduce_ijcai2027.py"),
                "--release-dir",
                str(ANON_DIR),
                "--out-dir",
                td,
                "--block-network",
                "--verify-hashes",
            ]
            proc = subprocess.run(cmd, cwd=str(ANON_DIR), env=clean_env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"Reproducer failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            out_p = Path(td)
            self.assertTrue((out_p / "ijcai2027_canonical_tables.md").exists())
            self.assertTrue((out_p / "ijcai2027_canonical_tables.tex").exists())
            for stem in (
                "fig1_mdp_mechanism_and_regret",
                "fig2_theory_verification",
                "fig3_efficiency_and_c_ask_phase",
                "fig4_mediq_disjoint_clinical_blind",
            ):
                self.assertTrue((out_p / "figs" / f"{stem}.pdf").exists())
                self.assertTrue((out_p / "figs" / f"{stem}.png").exists())

    def test_provenance_ledger_template_overlap_and_scope_hygiene(self) -> None:
        """Issue #32 AC-3: 6-suite provenance ledger, v1/v2/v3 template overlap, and scope-of-practice framing present."""
        story = (REPO_ROOT / "PAPER_STORY_AND_STATUS.md").read_text(encoding="utf-8")
        res_readme = (RESULTS_DIR / "README.md").read_text(encoding="utf-8")
        for doc_name, txt in [("PAPER_STORY_AND_STATUS.md", story), ("results/README.md", res_readme)]:
            for marker in (
                "MediQ-Test-Disjoint",
                "MediQ-Holdout",
                "Benchmark v3",
                "v1-Clean",
                "v1-Noisy",
                "prereg-blind-v3",
                "prereg-mediq-test-disjoint",
                "162/360",
                "89/180",
                "72/144",
                "Retrospective Policy Replay",
                "True Prospective",
                "scope-of-practice",
            ):
                self.assertIn(marker, txt, msg=f"{doc_name} missing provenance/overlap/hygiene marker {marker!r}")


if __name__ == "__main__":
    unittest.main()
