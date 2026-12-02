"""E1-3: Small-LM Public Domain Front-End Generalization (Qwen/Qwen3-8B -> DeepSeek-V3.2).

Probes `Qwen/Qwen3-8B` via SiliconFlow (`acl_llm_client.call_acl_llm`) on:
  1. `data/mediq_test_disjoint_manifest.json` (60 cal + 180 test = 240 items)
  2. `data/contractnli_triage_manifest.json` (60 cal + 300 test = 360 items)

Pairs each saved trajectory against frozen `anonymized_release/trajectories/*__deepseek.json`
and evaluates all 8 Oracle-Free baselines + CoVoI-Merged + CoVoI-Guard + CoVoI-Full across
Protocols I-III and Cap=2/2 & Cap=1/3 under exact periodic-drain selective feedback.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from acl_llm_client import ACLBudgetTracker, call_acl_llm
from controller import HeldOutCalibrator, build_real_specialist_token_maps, parse_json_obj_with_status
from probe_profiles import assemble_probed_record, build_wave_a_specs, build_wave_b_specs
from run_acl_0api_suite import (
    EXACT_S2OFF_SIM,
    EXACT_SIM,
    _clone_1d_merged,
    _real_spec_maps,
    _run_method_exact,
    estimate_oob_guard_local,
    select_granularity_oof_local,
)

RES_DIR = ACL_DIR / "results"
TRAJ_DIR = RES_DIR / "trajectories"
REL_TRAJ_DIR = ROOT_DIR / "anonymized_release" / "trajectories"
DATA_DIR = ROOT_DIR / "data"

MODEL_ID = "Qwen/Qwen3-8B"
DOMAINS = [
    (
        "mediq_test_disjoint",
        DATA_DIR / "mediq_test_disjoint_manifest.json",
        TRAJ_DIR / "mediq_test_disjoint__qwen8b.json",
        REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json",
    ),
    (
        "contractnli_triage",
        DATA_DIR / "contractnli_triage_manifest.json",
        TRAJ_DIR / "contractnli_triage__qwen8b.json",
        REL_TRAJ_DIR / "contractnli_triage__deepseek.json",
    ),
]

EVAL_METHODS = [
    ("Direct-ACT", "Direct-ACT"),
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
    ("SC-Naor (5C)", "Tri-VoI-L2D"),
    ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
    ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)"),
]

PROTOCOLS = [
    ("protocol_independent_clarify", "independent_clarify"),
    ("protocol_shared_handoff", "shared_handoff"),
    ("protocol_rework_charged", "rework_charged"),
]

CAP_REGIMES = [
    ("Cap=2/2", 2, 2),
    ("Cap=1/3", 1, 3),
]


def _call_with_451_safe(spec: Dict[str, Any], tracker: ACLBudgetTracker, qid: str) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            return call_acl_llm(
                messages=spec["messages"],
                model_id=MODEL_ID,
                temperature=float(spec["temperature"]),
                max_tokens=int(spec["max_tokens"]),
                tag=str(spec["tag"]),
                seed_idx=int(spec["seed_idx"]),
                tracker=tracker,
            )
        except RuntimeError as exc:
            last_exc = exc
            if "451" in str(exc):
                if attempt < 2:
                    time.sleep(1.5)
                    continue
                tag = str(spec["tag"])
                print(f"  [WARN:451-fallback] qid={qid} tag={tag}", flush=True)
                if tag == "diag_init":
                    fb_content = json.dumps({
                        "missing_user_info": False,
                        "potential_override": True,
                        "override_confirmed": True,
                        "clarifying_question": "",
                    })
                elif tag == "acl_voi_belief":
                    fb_content = json.dumps({
                        "prior": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
                        "answers": [{"summary": "moderated", "prob": 1.0, "posterior": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}}],
                    })
                elif tag.startswith("post_ask_combined"):
                    fb_content = json.dumps({
                        "answer": "A",
                        "missing_user_info": False,
                        "override_confirmed": True,
                    })
                else:
                    fb_content = json.dumps({"answer": "A"})
                return {
                    "content": fb_content,
                    "finish_reason": "content_filter_451",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "latency": 0.0,
                    "cached": False,
                }
            raise
    raise RuntimeError(f"Unreachable 451 handler: {last_exc}")


def _probe_item(item: Dict[str, Any], tracker: ACLBudgetTracker) -> Dict[str, Any]:
    responses: Dict[str, Dict[str, Any]] = {}
    qid = str(item.get("qid", ""))
    for spec in build_wave_a_specs(item, dry_run=False):
        responses[spec["tag"]] = _call_with_451_safe(spec, tracker, qid)

    diag_obj, _ = parse_json_obj_with_status(responses["diag_init"]["content"])
    obs_missing = bool(diag_obj.get("missing_user_info", False))
    clarify_q = str(diag_obj.get("clarifying_question", "")).strip() if obs_missing else ""

    oracle_reply, oracle_revealed, specs_b = build_wave_b_specs(
        item, clarify_q, dry_run=False, include_acl_voi=True
    )
    for spec in specs_b:
        responses[spec["tag"]] = _call_with_451_safe(spec, tracker, qid)

    return assemble_probed_record(
        item,
        MODEL_ID,
        responses,
        oracle_reply=oracle_reply,
        oracle_revealed=oracle_revealed,
    )


def _probe_parallel(
    items: List[Dict[str, Any]],
    tracker: ACLBudgetTracker,
    workers: int,
    label: str,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    out: List[Optional[Dict[str, Any]]] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = {ex.submit(_probe_item, it, tracker): idx for idx, it in enumerate(items)}
        done = 0
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
            done += 1
            if done % 30 == 0 or done == len(items):
                print(
                    f"  [{label}] {MODEL_ID}: {done}/{len(items)} "
                    f"({time.perf_counter() - t0:.1f}s, {'RMB %.4f' % tracker.snapshot()['estimated_rmb']})",
                    flush=True,
                )
    return [r for r in out if r is not None]


def _probe_quality(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(recs))
    u = [r for r in recs if bool(r["item"]["is_underspec"])]
    c = [r for r in recs if not bool(r["item"]["is_underspec"])]
    asked = [r for r in recs if bool(str(r.get("clarify_q", "")).strip())]
    n_u = max(1, len(u))
    n_c = max(1, len(c))
    gr_all = 100.0 * sum(int(r["greedy_ans"] == r["item"]["gold"]) for r in recs) / n
    gr_u = 100.0 * sum(int(r["greedy_ans"] == r["item"]["gold"]) for r in u) / n_u
    post_u = 100.0 * sum(int(r["post_ans"] == r["item"]["gold"]) for r in u) / n_u
    return {
        "n": len(recs),
        "diag_parse_ok_pct": round(100.0 * sum(int(r["diag_parse_ok"]) for r in recs) / n, 1),
        "post_parse_ok_pct": round(100.0 * sum(int(r["post_parse_ok"]) for r in asked) / max(1, len(asked)), 1),
        "obs_missing_underspec_pct": round(100.0 * sum(int(r["obs_missing"]) for r in u) / n_u, 1),
        "obs_missing_clear_pct": round(100.0 * sum(int(r["obs_missing"]) for r in c) / n_c, 1),
        "greedy_acc_all_pct": round(gr_all, 1),
        "greedy_acc_underspec_pct": round(gr_u, 1),
        "post_acc_underspec_pct": round(post_u, 1),
        "ask_lift_underspec_pct": round(post_u - gr_u, 1),
    }


def _eval_domain(
    dname: str,
    cp: List[Dict[str, Any]],
    tp: List[Dict[str, Any]],
    ds_cal: List[Dict[str, Any]],
    ds_test: List[Dict[str, Any]],
) -> Dict[str, Any]:
    rok_cal, _ = _real_spec_maps(ds_cal)
    rok, rgr = _real_spec_maps(ds_test)
    rtok, rtok_u = build_real_specialist_token_maps(ds_test)
    cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
    mcp, mtp = _clone_1d_merged(cp), _clone_1d_merged(tp)
    cb1 = HeldOutCalibrator(mcp, stratify_post_clear=False)

    out: Dict[str, Any] = {}
    for pkey, proto in PROTOCOLS:
        out[pkey] = {}
        for rlbl, cap, di in CAP_REGIMES:
            cell: Dict[str, Any] = {}
            for disp, mkey in EVAL_METHODS:
                met, _ = _run_method_exact(
                    mkey,
                    tp,
                    cb2,
                    cp,
                    cap=cap,
                    di=di,
                    c_ask=1.5,
                    gamma_queue=0.85,
                    delayed_feedback=True,
                    real_ok=rok,
                    protocol=proto,
                    real_ok_uncl=rgr,
                    real_tok=rtok,
                    real_tok_uncl=rtok_u,
                    sim_fn=EXACT_SIM,
                )
                cell[disp] = met

            met_1d, _ = _run_method_exact(
                "Tri-VoI-MDP (Deploy-Self)",
                mtp,
                cb1,
                mcp,
                cap=cap,
                di=di,
                c_ask=1.5,
                gamma_queue=0.85,
                delayed_feedback=True,
                real_ok=rok,
                protocol=proto,
                real_ok_uncl=rgr,
                real_tok=rtok,
                real_tok_uncl=rtok_u,
                sim_fn=EXACT_SIM,
            )
            cell["CoVoI-Merged"] = met_1d

            guard_2d = estimate_oob_guard_local(
                cp,
                cap=cap,
                di=di,
                c_ask=1.5,
                gamma_queue=0.85,
                real_ok_cal=rok_cal,
                sim_main=EXACT_SIM,
                sim_s2off=EXACT_S2OFF_SIM,
                k_folds=5,
                n_boot_per_fold=10,
            )
            met_g, _ = _run_method_exact(
                "Tri-VoI-MDP (Deploy-Self)",
                tp,
                cb2,
                cp,
                cap=cap,
                di=di,
                c_ask=1.5,
                gamma_queue=0.85,
                delayed_feedback=True,
                real_ok=rok,
                protocol=proto,
                real_ok_uncl=rgr,
                real_tok=rtok,
                real_tok_uncl=rtok_u,
                sim_fn=EXACT_S2OFF_SIM if guard_2d["trigger"] else EXACT_SIM,
            )
            met_g["guard_triggered"] = guard_2d["trigger"]
            met_g["oob_s2_mean"] = guard_2d["oob_s2_mean"]
            cell["CoVoI-Guard"] = met_g

            oof_g = select_granularity_oof_local(
                cp,
                cap=cap,
                di=di,
                c_ask=1.5,
                gamma_queue=0.85,
                real_ok_cal=rok_cal,
                sim_fn=EXACT_SIM,
                k_folds=5,
                n_boot_per_fold=2,
            )
            use_cp, use_tp, use_cb = (cp, tp, cb2) if oof_g["pick"] == "2D" else (mcp, mtp, cb1)
            guard_full = estimate_oob_guard_local(
                use_cp,
                cap=cap,
                di=di,
                c_ask=1.5,
                gamma_queue=0.85,
                real_ok_cal=rok_cal,
                sim_main=EXACT_SIM,
                sim_s2off=EXACT_S2OFF_SIM,
                k_folds=5,
                n_boot_per_fold=10,
            )
            met_f, _ = _run_method_exact(
                "Tri-VoI-MDP (Deploy-Self)",
                use_tp,
                use_cb,
                use_cp,
                cap=cap,
                di=di,
                c_ask=1.5,
                gamma_queue=0.85,
                delayed_feedback=True,
                real_ok=rok,
                protocol=proto,
                real_ok_uncl=rgr,
                real_tok=rtok,
                real_tok_uncl=rtok_u,
                sim_fn=EXACT_S2OFF_SIM if guard_full["trigger"] else EXACT_SIM,
            )
            met_f["pick"] = oof_g["pick"]
            met_f["oof_diff"] = oof_g["oof_diff"]
            met_f["guard_triggered"] = guard_full["trigger"]
            met_f["oob_s2_mean"] = guard_full["oob_s2_mean"]
            cell["CoVoI-Full"] = met_f

            out[pkey][rlbl] = cell
            print(
                f"  [{dname}] {proto[:6]} {rlbl} | "
                f"CoVoI={cell['CoVoI']['mean_utility']:.3f} "
                f"Guard={cell['CoVoI-Guard']['mean_utility']:.3f}(trig={guard_2d['trigger']}) "
                f"Full={cell['CoVoI-Full']['mean_utility']:.3f}(pick={oof_g['pick']}) | "
                f"KL-PBD+={cell['KL-PBD+']['mean_utility']:.3f} "
                f"NetVoI+DP={cell['NetVoI+DP']['mean_utility']:.3f} "
                f"SC-Naor={cell['SC-Naor (5C)']['mean_utility']:.3f}",
                flush=True,
            )
    return out


def _render_md(data: Dict[str, Any]) -> str:
    lines = [
        "# E1-3: Qwen/Qwen3-8B -> DeepSeek-V3.2 Public Domain Evaluation",
        "",
        "## Probe Quality Summary (`Qwen/Qwen3-8B`)",
        "",
        "| Domain | Split | N | Diag Parse % | Post Parse % | ObsMiss Under % | ObsMiss Clear % | Greedy Acc % | Greedy Under % | Post Under % | ASK Lift % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dname, sp_map in data["probe_quality"].items():
        for sp, q in sp_map.items():
            lines.append(
                f"| `{dname}` | {sp} | {q['n']} | {q['diag_parse_ok_pct']:.1f} | {q['post_parse_ok_pct']:.1f} | "
                f"{q['obs_missing_underspec_pct']:.1f} | {q['obs_missing_clear_pct']:.1f} | "
                f"{q['greedy_acc_all_pct']:.1f} | {q['greedy_acc_underspec_pct']:.1f} | "
                f"{q['post_acc_underspec_pct']:.1f} | {q['ask_lift_underspec_pct']:+.1f} |"
            )

    lines.extend([
        "",
        "## Setup A Results (`Qwen/Qwen3-8B` Front-End -> Cached `DeepSeek-V3.2` Specialist)",
        "",
        "| Domain | Protocol | Regime | Method | Util | Acc % | Miss % | Ask % | Defer % | Avg Q |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    disp_order = [d for d, _ in EVAL_METHODS] + ["CoVoI-Merged", "CoVoI-Guard", "CoVoI-Full"]
    for dname, pmap in data["domains"].items():
        for pkey, _ in PROTOCOLS:
            for rlbl, _, _ in CAP_REGIMES:
                cell = pmap[pkey][rlbl]
                for dname_m in disp_order:
                    m = cell[dname_m]
                    lines.append(
                        f"| `{dname}` | {pkey.replace('protocol_', '')} | {rlbl} | {dname_m} | "
                        f"{m['mean_utility']:.3f} | {m['acc_pct']:.1f} | {m['mandatory_miss_pct']:.1f} | "
                        f"{m['ask_rate_pct']:.1f} | {m['defer_rate_pct']:.1f} | {m['mean_queue_len']:.2f} |"
                    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="E1-3 Qwen3-8B on MediQ & ContractNLI")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-budget-rmb", type=float, default=8.0)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    tracker = ACLBudgetTracker(max_budget_rmb=float(args.max_budget_rmb), state_path=RES_DIR / "e1_3_budget.json")

    probe_quality: Dict[str, Any] = {}
    domains_eval: Dict[str, Any] = {}

    for dname, manifest_path, out_traj_path, spec_traj_path in DOMAINS:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cal_items = manifest["cal_items"]
        test_items = manifest["test_items"]

        if args.eval_only or out_traj_path.exists():
            traj = json.loads(out_traj_path.read_text(encoding="utf-8"))
            if len(traj.get("cal_probed", [])) == len(cal_items) and len(traj.get("test_probed", [])) == len(test_items):
                print(f"[E1-3 Load] Reusing complete {out_traj_path.name}", flush=True)
                cp, tp = traj["cal_probed"], traj["test_probed"]
            else:
                if args.eval_only:
                    raise FileNotFoundError(f"Incomplete trajectory {out_traj_path}")
                cp = _probe_parallel(cal_items, tracker, args.workers, f"{dname}:cal")
                tp = _probe_parallel(test_items, tracker, args.workers, f"{dname}:test")
                out_traj_path.write_text(
                    json.dumps({"domain": dname, "model_id": MODEL_ID, "cal_probed": cp, "test_probed": tp}, indent=2),
                    encoding="utf-8",
                )
        else:
            if args.eval_only:
                raise FileNotFoundError(f"Missing trajectory {out_traj_path}")
            print(f"[E1-3 Probe] {dname}: cal={len(cal_items)}, test={len(test_items)} on {MODEL_ID}...", flush=True)
            cp = _probe_parallel(cal_items, tracker, args.workers, f"{dname}:cal")
            tp = _probe_parallel(test_items, tracker, args.workers, f"{dname}:test")
            out_traj_path.write_text(
                json.dumps({"domain": dname, "model_id": MODEL_ID, "cal_probed": cp, "test_probed": tp}, indent=2),
                encoding="utf-8",
            )
            print(f"  Saved {out_traj_path} | {'RMB %.4f' % tracker.snapshot()['estimated_rmb']}", flush=True)

        probe_quality[dname] = {"cal": _probe_quality(cp), "test": _probe_quality(tp)}
        ds_traj = json.loads(spec_traj_path.read_text(encoding="utf-8"))
        domains_eval[dname] = _eval_domain(
            dname, cp, tp, ds_traj.get("cal_probed") or ds_traj["cal"], ds_traj.get("test_probed") or ds_traj["test"]
        )

    out_payload = {"probe_quality": probe_quality, "domains": domains_eval, "budget": tracker.snapshot()}
    json_path = RES_DIR / "e1_3_qwen8b_public.json"
    md_path = RES_DIR / "e1_3_qwen8b_public.md"
    json_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_md(out_payload), encoding="utf-8")
    print(f"\nSaved {json_path} & {md_path} | {'RMB %.4f' % tracker.snapshot()['estimated_rmb']}", flush=True)


if __name__ == "__main__":
    main()
