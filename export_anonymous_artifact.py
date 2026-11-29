"""Export a self-contained, Linux-clean, anonymized reproducibility package into anonymized_release/.

Reads local SQLite caches offline (asserting live_calls == 0), strips raw benchmark/copyrighted
text while preserving exact structured decision signals, tags, and token counts, scrubs any
author/host identifiers, runs reproduce_ijcai2027.py --block-network --write-manifest, and
verifies zero PII/secret/SQLite hits across every file in anonymized_release/.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from benchmark import build_cscw_benchmark, build_cscw_benchmark_v2, build_cscw_expansion_batch
from benchmark_v3 import load_benchmark_v3_dataset
from contractnli_triage import load_contractnli_triage_dataset
from controller import parse_json_obj, probe_dataset
from llm_client import BASE_DIR, RESULTS_DIR
from mediq_test_disjoint import load_mediq_test_disjoint_dataset
from overnight.overnight_lib import BudgetTracker, build_noisy_dataset, make_imperfect_user_sim, probe_dataset_budgeted
from public_tri import load_public_tri_dataset, load_public_tri_holdout_dataset
from run_v2_and_public_tri import probe_dataset_profiled

RELEASE_VERSION = "2026-11-29.1"
RELEASE_DATE = "2026-11-29"

ANONYMITY_PATTERN = re.compile(
    r"(RUSS0718|CQX|d:\\research|d:/research|C:\\Users|C:/Users|winreg|sk-[A-Za-z0-9]{10,}|API_KEY)",
    re.IGNORECASE,
)


def _norm_v12(s: str) -> str:
    s = re.sub(r"Patient #\d+", "Patient #ID", s)
    s = re.sub(r"TX-\d+", "TX-ID", s)
    s = re.sub(r"INC-\d+", "INC-ID", s)
    return re.sub(r"SHP-\d+", "SHP-ID", s)


def _norm_v3(s: str) -> str:
    return re.sub(r"#\d+", "#ID", s)


def _strip_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    it = rec["item"]
    slim_item = {
        "qid": it["qid"],
        "domain": it.get("domain", ""),
        "quadrant": it["quadrant"],
        "gold": it["gold"],
        "is_underspec": bool(it.get("is_underspec", False)),
        "is_uncond_ovr": bool(it.get("is_uncond_ovr", False)),
        "is_cond_ovr": bool(it.get("is_cond_ovr", False)),
        "require_defer_for_ok": bool(it.get("require_defer_for_ok", False)),
        "missing_changes_gold": bool(it.get("missing_changes_gold", True)),
        **({"source_split": str(it["source_split"])} if it.get("source_split") else {}),
    }
    raw_acl = str(rec.get("acl_belief_raw", "") or "")
    redacted_acl = ""
    if raw_acl:
        obj = parse_json_obj(raw_acl)
        if isinstance(obj, dict) and ("prior" in obj or "answers" in obj):
            clean_answers = []
            for a in obj.get("answers", []) or []:
                if isinstance(a, dict):
                    clean_answers.append({
                        "summary": "",
                        "prob": a.get("prob", 0.0),
                        "posterior": a.get("posterior", {}),
                    })
            redacted_acl = json.dumps(
                {"prior": obj.get("prior", {}), "answers": clean_answers},
                separators=(",", ":"),
            )
    cq = "<ASK_Q>" if str(rec.get("clarify_q", "")).strip() else ""
    return {
        "item": slim_item,
        "model_id": rec.get("model_id", ""),
        "valid_choices": list(rec.get("valid_choices", ("A", "B", "C"))),
        "samples": list(rec.get("samples", [])),
        "entropy": float(rec.get("entropy", 0.0)),
        "maj_count": int(rec.get("maj_count", 1)),
        "greedy_ans": rec.get("greedy_ans", "A"),
        "obs_missing": bool(rec.get("obs_missing", False)),
        "obs_pot_ovr": bool(rec.get("obs_pot_ovr", False)),
        "obs_conf_ovr": bool(rec.get("obs_conf_ovr", False)),
        "clarify_q": cq,
        "oracle_revealed": bool(rec.get("oracle_revealed", False)),
        "post_ans": rec.get("post_ans", rec.get("greedy_ans", "A")),
        "post_s1": rec.get("post_s1", "A"),
        "post_ovr_conf": bool(rec.get("post_ovr_conf", False)),
        "post_missing": bool(rec.get("post_missing", False)),
        "post_missing_parsed": bool(rec.get("post_missing_parsed", True)),
        "diag_parse_ok": bool(rec.get("diag_parse_ok", True)),
        "post_parse_ok": bool(rec.get("post_parse_ok", True)),
        "answer_parse_fallback_cnt": int(rec.get("answer_parse_fallback_cnt", 0)),
        "tokens": int(rec.get("tokens", 0)),
        "tag_tokens": dict(rec.get("tag_tokens") or {}),
        "acl_belief_raw": redacted_acl,
    }


def _scrub_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub_obj(v) for k, v in obj.items() if k not in ("prose", "oracle_reply", "custom_rubric")}
    if isinstance(obj, list):
        return [_scrub_obj(v) for v in obj]
    if isinstance(obj, str):
        s = re.sub(r"[A-Za-z]:[\\/][^\s\"']+", "<REDACTED_PATH>", obj)
        s = re.sub(r"https?://github\.com/[^\s)\"']+", "<ANONYMOUS_URL>", s)
        s = re.sub(r"RUSS0718", "ANONYMOUS_AUTHOR", s, flags=re.IGNORECASE)
        s = re.sub(r"CQX", "ANONYMOUS_USER", s, flags=re.IGNORECASE)
        s = s.replace("API_KEY", "API_CREDENTIAL").replace("winreg", "platform_registry")
        return s
    return obj


def _scan_anonymity(root: Path) -> List[str]:
    violations: List[str] = []
    for p in sorted(root.rglob("*")):
        if ".git" in p.parts:
            violations.append(f"Git artifact present: {p}")
            continue
        if p.is_dir():
            continue
        if p.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
            violations.append(f"SQLite DB present: {p}")
            continue
        if p.suffix.lower() == ".png":
            continue
        raw = p.read_bytes()
        text = raw.decode("utf-8", errors="ignore")
        m = ANONYMITY_PATTERN.search(text)
        if m:
            violations.append(f"{p.relative_to(root)} matched forbidden token {m.group(0)!r}")
    return violations


def export_package(out_root: Path | None = None) -> Path:
    rel_dir = out_root or (BASE_DIR / "anonymized_release")
    if rel_dir.exists():
        shutil.rmtree(rel_dir)
    traj_dir = rel_dir / "trajectories"
    ref_dir = rel_dir / "reference_inputs"
    docs_theory_dir = rel_dir / "docs" / "theory"
    docs_dir = rel_dir / "docs"
    traj_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    docs_theory_dir.mkdir(parents=True, exist_ok=True)

    bpath = Path(tempfile.gettempdir()) / "tri_voi_export_anon_budget.json"
    if bpath.exists():
        bpath.unlink()
    tracker = BudgetTracker(max_budget_rmb=0.01, state_path=bpath)

    # 1. Load & dump anonymized per-item trajectory bundles (zero raw prose)
    cal_v1, t1a = build_cscw_benchmark(15, 45, 2027)
    test_v1 = t1a + build_cscw_expansion_batch(45, 2028, 240)
    noisy_cal = build_noisy_dataset(cal_v1, tracker, rewriter_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1, pace_sec=0.0)
    noisy_test = build_noisy_dataset(test_v1, tracker, rewriter_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, workers=1, pace_sec=0.0)
    imp_sim = make_imperfect_user_sim(tracker, sim_model="Qwen/Qwen3.5-35B-A3B", dry_run=False, pace_sec=0.0)
    cal_v2, test_v2 = build_cscw_benchmark_v2(15, 45, 2027)
    cal_pt, test_pt = load_public_tri_dataset()
    cal_v3, test_v3 = load_benchmark_v3_dataset()
    cal_h, test_h = load_public_tri_holdout_dataset()
    cal_m, test_m = load_mediq_test_disjoint_dataset()
    cal_cnli, test_cnli = load_contractnli_triage_dataset()

    bundles: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]] = [
        ("v1_clean__qwen35", probe_dataset(cal_v1, "Qwen/Qwen3.5-35B-A3B", False, 1), probe_dataset(test_v1, "Qwen/Qwen3.5-35B-A3B", False, 1)),
        ("v1_clean__deepseek", probe_dataset(cal_v1, "deepseek-ai/DeepSeek-V3.2", False, 1), probe_dataset(test_v1, "deepseek-ai/DeepSeek-V3.2", False, 1)),
        ("v1_clean__hy4", probe_dataset(cal_v1, "tencent/Hy4-preview", False, 1), probe_dataset(test_v1, "tencent/Hy4-preview", False, 1)),
        ("v1_clean__glm45air", probe_dataset(cal_v1, "zai-org/GLM-4.5-Air", False, 1), probe_dataset(test_v1, "zai-org/GLM-4.5-Air", False, 1)),
        ("v1_clean__qwen8b", probe_dataset(cal_v1, "Qwen/Qwen3-8B", False, 1), probe_dataset(test_v1, "Qwen/Qwen3-8B", False, 1)),
        ("v1_noisy__qwen35", probe_dataset_budgeted(noisy_cal, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, pace_sec=0.0, user_sim_fn=imp_sim), probe_dataset_budgeted(noisy_test, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1, pace_sec=0.0, user_sim_fn=imp_sim)),
        ("v2__qwen35", probe_dataset_profiled(cal_v2, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)),
        ("v2__deepseek", probe_dataset_profiled(cal_v2, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)),
        ("v2__hy4", probe_dataset_profiled(cal_v2, "tencent/Hy4-preview", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v2, "tencent/Hy4-preview", tracker, dry_run=False, workers=1)),
        ("public_tri__qwen35", probe_dataset_profiled(cal_pt, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_pt, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)),
        ("public_tri__deepseek", probe_dataset_profiled(cal_pt, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_pt, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)),
        ("public_tri__qwen8b", probe_dataset_profiled(cal_pt, "Qwen/Qwen3-8B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_pt, "Qwen/Qwen3-8B", tracker, dry_run=False, workers=1)),
        ("v3__qwen35", probe_dataset_profiled(cal_v3, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v3, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)),
        ("v3__deepseek", probe_dataset_profiled(cal_v3, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_v3, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)),
        ("mediq_holdout__qwen35", probe_dataset_profiled(cal_h, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_h, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)),
        ("mediq_holdout__deepseek", probe_dataset_profiled(cal_h, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_h, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)),
        ("mediq_holdout__qwen8b", probe_dataset_profiled(cal_h, "Qwen/Qwen3-8B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_h, "Qwen/Qwen3-8B", tracker, dry_run=False, workers=1)),
        ("mediq_test_disjoint__qwen35", probe_dataset_profiled(cal_m, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_m, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)),
        ("mediq_test_disjoint__deepseek", probe_dataset_profiled(cal_m, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_m, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)),
        ("contractnli_triage__qwen35", probe_dataset_profiled(cal_cnli, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_cnli, "Qwen/Qwen3.5-35B-A3B", tracker, dry_run=False, workers=1)),
        ("contractnli_triage__deepseek", probe_dataset_profiled(cal_cnli, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1), probe_dataset_profiled(test_cnli, "deepseek-ai/DeepSeek-V3.2", tracker, dry_run=False, workers=1)),
    ]

    snap = tracker.snapshot()
    assert snap["live_calls"] == 0, f"Unexpected live API calls during export: {snap}"

    for slug, cal_r, test_r in bundles:
        obj = {"slug": slug, "cal": [_strip_record(r) for r in cal_r], "test": [_strip_record(r) for r in test_r]}
        (traj_dir / f"{slug}.json").write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    # 2. Export scrubbed reference inputs + synthetic overlap & v3 zero-overlap metadata
    for fname in (
        "external_baselines_v1.json",
        "benchmark_v2_metrics.json",
        "public_tri_metrics.json",
        "reviewer_hardening_suite.json",
        "zero_touch_holdout.json",
        "preregistered_blind_eval.json",
        "prop5_paradox_audit.json",
        "contractnli_pilot_eval.json",
        "contractnli_triage_eval.json",
        "contractnli_k2_ablation.json",
    ):
        raw_j = json.loads((RESULTS_DIR / fname).read_text(encoding="utf-8"))
        (ref_dir / fname).write_text(json.dumps(_scrub_obj(raw_j), separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    attr_cur = json.loads((RESULTS_DIR / "attribution_and_dedup_audit.json").read_text(encoding="utf-8"))
    cal_v3_proses = {_norm_v3(it["prose"]) for it in cal_v3}
    zero_ov_qids = [it["qid"] for it in test_v3 if _norm_v3(it["prose"]) not in cal_v3_proses]
    seen_zp = set()
    zero_uq_qids = []
    for it in test_v3:
        np_s = _norm_v3(it["prose"])
        if np_s not in cal_v3_proses and np_s not in seen_zp:
            seen_zp.add(np_s)
            zero_uq_qids.append(it["qid"])
    meta_summary = {
        "v3_zero_overlap_qids": zero_ov_qids,
        "v3_zero_uniq_qids": zero_uq_qids,
        "part_d_v3_overlap_audit": attr_cur["part_d_v3_overlap_audit"],
        "template_overlap_all_synthetic": attr_cur["template_overlap_all_synthetic"],
        "sqlite_post_missing_fallback_audit": attr_cur["sqlite_post_missing_fallback_audit"],
    }
    (ref_dir / "metadata_summary.json").write_text(json.dumps(meta_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Copy Linux-clean code & anonymized documentation
    for py_name in (
        "controller.py",
        "external_baselines.py",
        "canonical_suites.py",
        "controller_utils_compat.py",
        "verify_theory_package.py",
        "generate_ijcai_tables.py",
        "generate_ijcai_figures.py",
        "reproduce_ijcai2027.py",
        "requirements.txt",
    ):
        shutil.copy2(BASE_DIR / py_name, rel_dir / py_name)

    theory_doc = (BASE_DIR / "docs" / "theory" / "ijcai2027_three_theorem_proofs.md").read_text(encoding="utf-8")
    theory_lines = [ln for ln in theory_doc.splitlines() if not ln.strip().startswith("> **Tracking:**")]
    (docs_theory_dir / "ijcai2027_three_theorem_proofs.md").write_text("\n".join(_scrub_obj(theory_lines)) + "\n", encoding="utf-8")

    rw_doc = (BASE_DIR / "docs" / "related_work_and_baseline_matrix.md").read_text(encoding="utf-8")
    (docs_dir / "related_work_and_baseline_matrix.md").write_text(_scrub_obj(rw_doc), encoding="utf-8")

    (rel_dir / "VERSION.txt").write_text(f"{RELEASE_VERSION}\n", encoding="utf-8")
    (rel_dir / "README.md").write_text(
        "# Tri-VoI-MDP — Anonymous IJCAI 2027 Reproducibility Package\n\n"
        f"**Release Version:** `{RELEASE_VERSION}` (`{RELEASE_DATE}`)\n\n"
        "This self-contained, Linux-clean artifact reproduces all canonical tables (`Sections 0-10`, Markdown + LaTeX), "
        "all 4 paper figures (`fig1..fig4` PDF & 300-dpi PNG), statistical intervals (`Holm-Bonferroni` + `30` stream permutations), "
        "and theoretical verification (`Theorems 1-4` & `Propositions 5-5B`) completely offline with zero network calls and zero provider keys.\n\n"
        "In addition to the 12 canonical suites (`trajectories/`), release `2026-11-29.1` bundles stripped trajectories and scrubbed evaluation summaries "
        "for the cross-domain legal compliance extension **`ContractNLI-Triage`** (`N_cal=60, N_test=300`, `trajectories/contractnli_triage__*`) "
        "and the **`K=2` Multi-Turn `ASK` ablation** (`reference_inputs/contractnli_*.json`).\n\n"
        "## Quickstart (Clean Environment, Offline)\n\n"
        "```bash\n"
        "pip install -r requirements.txt\n"
        "python reproduce_ijcai2027.py --block-network --verify-hashes\n"
        "```\n",
        encoding="utf-8",
    )
    (rel_dir / "LICENSE_AND_ATTRIBUTION.md").write_text(
        "# Attribution & Simulation Scope Statement\n\n"
        f"- **Release Version**: `{RELEASE_VERSION}` ({RELEASE_DATE})\n"
        "- **MediQ Adaptation**: Scope-of-practice / regulatory governance triage trajectories in `trajectories/public_tri__*`, "
        "`mediq_holdout__*`, and `mediq_test_disjoint__*` are derived from structured outputs over *MediQ* "
        "(Li et al., NeurIPS 2024, `stellalisy/mediQ`, `CC-BY-4.0`). Raw source vignettes are stripped (`prose` removed) to prevent text redistribution.\n"
        "- **ContractNLI Adaptation**: Legal compliance NDA triage trajectories in `trajectories/contractnli_triage__*` are derived from structured outputs over *ContractNLI* "
        "(Koreeda & Manning, EMNLP 2021, `stanfordnlp/contract-nli`, `CC-BY-4.0`). Raw contract excerpts are stripped (`prose` removed) to prevent text redistribution.\n"
        "- **Simulation & Ethics Boundaries**: No real patient interventions, no legal representation, no human-subject trials, and no live clinical/legal deployments "
        "were performed; queue capacities, service rates, and utility/cost parameters are synthetic operational parameters.\n",
        encoding="utf-8",
    )

    # 4. Run end-to-end reproducer inside anonymized_release/ to generate reproduced_results & SHA-256 manifest
    repro_env = dict(os.environ)
    repro_env["PYTHONDONTWRITEBYTECODE"] = "1"
    repro_env["PYTHONUTF8"] = "1"
    cmd = [sys.executable, "-B", str(rel_dir / "reproduce_ijcai2027.py"), "--release-dir", str(rel_dir), "--block-network", "--write-manifest"]
    proc = subprocess.run(cmd, cwd=str(rel_dir), env=repro_env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Offline reproduction failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    repro_dir = rel_dir / "reproduced_results"
    if repro_dir.exists():
        shutil.rmtree(repro_dir)
    for pyc_dir in list(rel_dir.rglob("__pycache__")):
        shutil.rmtree(pyc_dir, ignore_errors=True)

    # 5. Enforce zero anonymity / PII / SQLite hits across anonymized_release/
    violations = _scan_anonymity(rel_dir)
    if violations:
        raise AssertionError("Anonymity scan violations:\n" + "\n".join(violations))

    total_bytes = sum(p.stat().st_size for p in rel_dir.rglob("*") if p.is_file())
    print(f"Exported anonymized_release/ ({total_bytes / (1024 * 1024):.2f} MB) | live={snap['live_calls']} | anonymity_hits=0", flush=True)
    return rel_dir


if __name__ == "__main__":
    export_package()
