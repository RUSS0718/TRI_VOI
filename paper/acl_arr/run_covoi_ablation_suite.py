# -*- coding: utf-8 -*-
"""Zero-API 20-Cell Component Ablation, Kappa Sensitivity, and N_cal Scaling Suite.

Evaluates unified `CoVoI` (`HEB kappa=8.0 + Online Prop. 5B Soft Guard + Online Pi`)
across:
  - 20 benchmark cells:
      * 4 Public Domains (MediQ, ContractNLI, ShARC Setup B, tau-bench Setup A & B) x {2/2, 1/3} = 10 cells
      * 3 Cross-Family Personas (cooperative, verbose_hedged, evasive) x {2/2, 1/3} = 6 cells
      * 4 High-FPR Stress Suites (v1_Noisy, v3_Stress, PublicTri Q35->DS, PublicTri DS) at 1/3 = 4 cells
  - 5 component ablation variants (`CoVoI`, `w/o HEB`, `w/o Online Guard`, `w/o Online Pi`, `w/o Online & HEB`)
  - 5 HEB shrinkage hyperparameter values (`kappa in {2.0, 4.0, 8.0, 16.0, 32.0}`)
  - Calibration size `N_cal in [20, 30, 45, 60]` scaling curve (for Figure 4c)

Outputs strictly to `paper/acl_arr/all_experiments/01_acl_0api_diagnostics/covoi_ablation_and_kappa.{json,md}`.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ACL_DIR = Path(__file__).resolve().parent
ROOT_DIR = ACL_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ACL_DIR) not in sys.path:
    sys.path.insert(0, str(ACL_DIR))

from controller import HeldOutCalibrator, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import (  # noqa: E402
    ABL_NO_GUARD_SIM,
    ABL_NO_PI_SIM,
    EXACT_STATIC_SIM,
    UNIFIED_COVOI_SIM,
    clone_1d_merged,
    make_heb_calibrator,
)
from run_acl_0api_suite import _real_spec_maps, _run_method_exact  # noqa: E402

TRAJ_DIR = ACL_DIR / "results" / "trajectories"
REL_TRAJ_DIR = ROOT_DIR / "anonymized_release" / "trajectories"
OUT_DIR = ACL_DIR / "all_experiments" / "01_acl_0api_diagnostics"
OUT_JSON = OUT_DIR / "covoi_ablation_and_kappa.json"
OUT_MD = OUT_DIR / "covoi_ablation_and_kappa.md"

EXT_METHODS = [
    ("KL-PBD+", "KL-PBD+ (Warm, 2C)"),
    ("NetVoI+DP", "ACL-2026-VoI (Live)+Full-Defer+MDP (2C-Self)"),
    ("SC-Naor (5C)", "Tri-VoI-L2D"),
    ("Joint-Greedy+DP", "Joint-Greedy+MDP (2C-Self)"),
    ("Cascade+DP", "Calibrated-Cascade+MDP (2C-Self)"),
]


def _load_traj(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return d.get("cal_probed") or d["cal"], d.get("test_probed") or d["test"]


def _build_20_cells() -> List[Dict[str, Any]]:
    q35_m_c, q35_m_t = _load_traj(REL_TRAJ_DIR / "mediq_test_disjoint__qwen35.json")
    ds_m_c, ds_m_t = _load_traj(REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json")
    q35_c_c, q35_c_t = _load_traj(REL_TRAJ_DIR / "contractnli_triage__qwen35.json")
    ds_c_c, ds_c_t = _load_traj(REL_TRAJ_DIR / "contractnli_triage__deepseek.json")
    sh_ds_c, sh_ds_t = _load_traj(TRAJ_DIR / "sharc__dsv41flash.json")
    tau_q8_c, tau_q8_t = _load_traj(TRAJ_DIR / "taubench__qwen8b.json")
    tau_ds_c, tau_ds_t = _load_traj(TRAJ_DIR / "taubench__dsv41flash.json")

    cells: List[Dict[str, Any]] = []
    for cap, di in ((2, 2), (1, 3)):
        cells.append({"group": "Public-4", "suite": f"MediQ_Q35->DS_{cap}/{di}", "cp": q35_m_c, "tp": q35_m_t, "cap": cap, "di": di, "spec_cal": ds_m_c, "spec_test": ds_m_t})
        cells.append({"group": "Public-4", "suite": f"ContractNLI_Q35->DS_{cap}/{di}", "cp": q35_c_c, "tp": q35_c_t, "cap": cap, "di": di, "spec_cal": ds_c_c, "spec_test": ds_c_t})
        cells.append({"group": "Public-4", "suite": f"ShARC_SetupB_DS_{cap}/{di}", "cp": sh_ds_c, "tp": sh_ds_t, "cap": cap, "di": di, "spec_cal": None, "spec_test": None})
        cells.append({"group": "Public-4", "suite": f"TauBench_SetupA_{cap}/{di}", "cp": tau_q8_c, "tp": tau_q8_t, "cap": cap, "di": di, "spec_cal": tau_ds_c, "spec_test": tau_ds_t})
        cells.append({"group": "Public-4", "suite": f"TauBench_SetupB_{cap}/{di}", "cp": tau_ds_c, "tp": tau_ds_t, "cap": cap, "di": di, "spec_cal": None, "spec_test": None})

    for p in ("cooperative", "verbose_hedged", "evasive"):
        cp, tp = _load_traj(TRAJ_DIR / f"contractnli_persona_{p}__dsv41flash.json")
        for cap, di in ((2, 2), (1, 3)):
            cells.append({"group": "Persona", "suite": f"{p}_{cap}/{di}", "cp": cp, "tp": tp, "cap": cap, "di": di, "spec_cal": None, "spec_test": None})

    v1n_c, v1n_t = _load_traj(REL_TRAJ_DIR / "v1_noisy__qwen35.json")
    v3_c, v3_t = _load_traj(REL_TRAJ_DIR / "v3__deepseek.json")
    pt_q_c, pt_q_t = _load_traj(REL_TRAJ_DIR / "public_tri__qwen35.json")
    pt_d_c, pt_d_t = _load_traj(REL_TRAJ_DIR / "public_tri__deepseek.json")
    cells.append({"group": "Stress-Guard", "suite": "v1_Noisy_Q35_1/3", "cp": v1n_c, "tp": v1n_t, "cap": 1, "di": 3, "spec_cal": None, "spec_test": None})
    cells.append({"group": "Stress-Guard", "suite": "v3_Stress_DS_1/3", "cp": v3_c, "tp": v3_t, "cap": 1, "di": 3, "spec_cal": None, "spec_test": None})
    cells.append({"group": "Stress-Guard", "suite": "PublicTri_Q35->DS_1/3", "cp": pt_q_c, "tp": pt_q_t, "cap": 1, "di": 3, "spec_cal": pt_d_c, "spec_test": pt_d_t})
    cells.append({"group": "Stress-Guard", "suite": "PublicTri_DS_1/3", "cp": pt_d_c, "tp": pt_d_t, "cap": 1, "di": 3, "spec_cal": None, "spec_test": None})
    return cells


def _agg_stats(rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    vals = [r[key] for r in rows]
    exts = [r["best_ext"] for r in rows]
    wins = sum(1 for v, e in zip(vals, exts) if v >= e - 1e-6)
    worst_reg = max(e - v for v, e in zip(vals, exts))
    d_ext = float(np.mean([v - e for v, e in zip(vals, exts)]))
    return {
        "mean_util": round(float(np.mean(vals)), 3),
        "wins_vs_best_ext": f"{wins}/{len(rows)}",
        "wins_count": int(wins),
        "n_cells": len(rows),
        "mean_delta_vs_best_ext": round(d_ext, 3),
        "worst_regret_vs_best_ext": round(float(worst_reg), 3),
    }


def run_ablation_and_kappa(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("[1/2] Evaluating 20-cell Component Ablation & HEB kappa sweep...", flush=True)
    ablation_rows: List[Dict[str, Any]] = []
    kappa_vals = [2.0, 4.0, 8.0, 16.0, 32.0]
    kappa_rows: List[Dict[str, Any]] = []

    for c in cells:
        cp, tp, cap, di = c["cp"], c["tp"], c["cap"], c["di"]
        cb2 = HeldOutCalibrator(cp, stratify_post_clear=False)
        cb_heb = make_heb_calibrator(cp, kappa=8.0)

        rok = rgr = rtok = rtok_u = None
        if c["spec_test"] is not None:
            rok, rgr = _real_spec_maps(c["spec_test"])
            rtok, rtok_u = build_real_specialist_token_maps(c["spec_test"])

        ext_utils: Dict[str, float] = {}
        for disp, mkey in EXT_METHODS:
            met, _ = _run_method_exact(
                mkey, tp, cb2, cp, cap=cap, di=di, c_ask=1.5, gamma_queue=0.85,
                real_ok=rok, protocol="independent_clarify",
                real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                n_seeds=5, sim_fn=EXACT_STATIC_SIM,
            )
            ext_utils[disp] = met["mean_utility"]

        best_ext_name = max(ext_utils, key=lambda k: ext_utils[k])
        best_ext_val = ext_utils[best_ext_name]

        def _eval_covoi(cb_use: HeldOutCalibrator, sim_use: Any) -> float:
            m, _ = _run_method_exact(
                "Tri-VoI-MDP (Deploy-Self)", tp, cb_use, cp,
                cap=cap, di=di, c_ask=1.5, gamma_queue=0.85,
                real_ok=rok, protocol="independent_clarify",
                real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u,
                n_seeds=5, sim_fn=sim_use,
            )
            return round(m["mean_utility"], 3)

        row_ab = {
            "group": c["group"],
            "suite": c["suite"],
            "best_ext_name": best_ext_name,
            "best_ext": round(best_ext_val, 3),
            "CoVoI": _eval_covoi(cb_heb, UNIFIED_COVOI_SIM),
            "w/o HEB": _eval_covoi(cb2, UNIFIED_COVOI_SIM),
            "w/o Online Guard": _eval_covoi(cb_heb, ABL_NO_GUARD_SIM),
            "w/o Online Pi": _eval_covoi(cb_heb, ABL_NO_PI_SIM),
            "w/o Online & HEB": _eval_covoi(cb2, EXACT_STATIC_SIM),
        }
        ablation_rows.append(row_ab)

        row_kp: Dict[str, Any] = {
            "group": c["group"],
            "suite": c["suite"],
            "best_ext": round(best_ext_val, 3),
        }
        for kv in kappa_vals:
            if kv == 8.0:
                row_kp[f"kappa={int(kv)}"] = row_ab["CoVoI"]
            else:
                cb_k = make_heb_calibrator(cp, kappa=kv)
                row_kp[f"kappa={int(kv)}"] = _eval_covoi(cb_k, UNIFIED_COVOI_SIM)
        kappa_rows.append(row_kp)

        print(
            f"  [{c['group']:12s}] {c['suite']:28s} | CoVoI={row_ab['CoVoI']:5.3f} | "
            f"noHEB={row_ab['w/o HEB']:5.3f} noGrd={row_ab['w/o Online Guard']:5.3f} "
            f"noPi={row_ab['w/o Online Pi']:5.3f} noOnl={row_ab['w/o Online & HEB']:5.3f} | "
            f"BestExt={best_ext_val:5.3f}",
            flush=True,
        )

    ab_keys = ["CoVoI", "w/o HEB", "w/o Online Guard", "w/o Online Pi", "w/o Online & HEB"]
    ab_summary = {k: _agg_stats(ablation_rows, k) for k in ab_keys}
    kp_keys = [f"kappa={int(k)}" for k in kappa_vals]
    kp_summary = {k: _agg_stats(kappa_rows, k) for k in kp_keys}
    return {
        "ablation_summary": ab_summary,
        "ablation_rows": ablation_rows,
        "kappa_summary": kp_summary,
        "kappa_rows": kappa_rows,
    }


def run_ncal_scaling() -> Dict[str, Any]:
    print("\n[2/2] Evaluating N_cal calibration-size scaling curve (for Figure 4c)...", flush=True)
    suites = [
        ("MediQ", REL_TRAJ_DIR / "mediq_test_disjoint__qwen35.json", REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json"),
        ("ContractNLI", REL_TRAJ_DIR / "contractnli_triage__qwen35.json", REL_TRAJ_DIR / "contractnli_triage__deepseek.json"),
        ("ShARC", TRAJ_DIR / "sharc__dsv41flash.json", None),
        ("TauBench", TRAJ_DIR / "taubench__dsv41flash.json", None),
    ]
    loaded = []
    for name, q_p, d_p in suites:
        cp, tp = _load_traj(q_p)
        mtp = clone_1d_merged(tp)
        rok = rgr = rtok = rtok_u = None
        if d_p is not None:
            _, ds_t = _load_traj(d_p)
            rok, rgr = _real_spec_maps(ds_t)
            rtok, rtok_u = build_real_specialist_token_maps(ds_t)
        loaded.append((name, cp, tp, mtp, rok, rgr, rtok, rtok_u))

    n_cal_list = [20, 30, 45, 60]
    n_draws = 3
    out: Dict[str, List[Dict[str, Any]]] = {"Cap=2/2": [], "Cap=1/3": []}

    for cap_lbl, cap, di in [("Cap=2/2", 2, 2), ("Cap=1/3", 1, 3)]:
        for n_cal in n_cal_list:
            vals_2d, vals_1d, vals_heb = [], [], []
            for name, cp, tp, mtp, rok, rgr, rtok, rtok_u in loaded:
                for b in range(n_draws):
                    if n_cal >= len(cp):
                        sub_cp = cp
                    else:
                        rng = random.Random(2027 + n_cal * 13 + b * 31)
                        idxs = rng.sample(range(len(cp)), n_cal)
                        sub_cp = [cp[i] for i in idxs]
                    sub_mcp = clone_1d_merged(sub_cp)
                    cb2 = HeldOutCalibrator(sub_cp, stratify_post_clear=False)
                    cb1 = HeldOutCalibrator(sub_mcp, stratify_post_clear=False)
                    cb_heb = make_heb_calibrator(sub_cp, kappa=8.0)

                    m2, _ = _run_method_exact("Tri-VoI-MDP (Deploy-Self)", tp, cb2, sub_cp, cap=cap, di=di, c_ask=1.5, real_ok=rok, protocol="independent_clarify", real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, n_seeds=2, sim_fn=UNIFIED_COVOI_SIM)
                    m1, _ = _run_method_exact("Tri-VoI-MDP (Deploy-Self)", mtp, cb1, sub_mcp, cap=cap, di=di, c_ask=1.5, real_ok=rok, protocol="independent_clarify", real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, n_seeds=2, sim_fn=UNIFIED_COVOI_SIM)
                    mh, _ = _run_method_exact("Tri-VoI-MDP (Deploy-Self)", tp, cb_heb, sub_cp, cap=cap, di=di, c_ask=1.5, real_ok=rok, protocol="independent_clarify", real_ok_uncl=rgr, real_tok=rtok, real_tok_uncl=rtok_u, n_seeds=2, sim_fn=UNIFIED_COVOI_SIM)
                    vals_2d.append(m2["mean_utility"])
                    vals_1d.append(m1["mean_utility"])
                    vals_heb.append(mh["mean_utility"])
            row = {
                "n_cal": n_cal,
                "mean_2d": round(float(np.mean(vals_2d)), 3),
                "mean_1d": round(float(np.mean(vals_1d)), 3),
                "mean_heb": round(float(np.mean(vals_heb)), 3),
            }
            out[cap_lbl].append(row)
            print(f"  {cap_lbl} N_cal={n_cal:2d} | 2D={row['mean_2d']:.3f} | 1D={row['mean_1d']:.3f} | CoVoI(HEB)={row['mean_heb']:.3f}", flush=True)
    return out


def _write_md(payload: Dict[str, Any]) -> None:
    ab_sum = payload["ablation_summary"]
    kp_sum = payload["kappa_summary"]
    lines = [
        "# CoVoI 20-Cell Component Ablation, Kappa Sensitivity, and N_cal Scaling",
        "",
        "- Zero live API calls (`¥0.00`); zero edits to frozen `controller.py`.",
        "- Single unified method **`CoVoI`**: HEB Calibration (`kappa=8.0`) + Online Prop. 5B Soft Guard (`lam=0.90, min_obs=4`) + Online Zero-Delay Self-Branch `pi` (`lam=0.94, w=8.0`).",
        "",
        "## 1. 20-Cell Component Ablation Summary",
        "",
        "| Variant | 20-Cell Mean Util | Wins vs Best Ext | Mean Delta vs Ext | Worst Regret vs Ext |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k in ("CoVoI", "w/o HEB", "w/o Online Guard", "w/o Online Pi", "w/o Online & HEB"):
        s = ab_sum[k]
        lines.append(
            f"| {k} | {s['mean_util']:.3f} | {s['wins_vs_best_ext']} | {s['mean_delta_vs_best_ext']:+.3f} | {s['worst_regret_vs_best_ext']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. HEB Prior Strength (`kappa`) Sensitivity across 20 Cells",
        "",
        "| Prior Strength | 20-Cell Mean Util | Wins vs Best Ext | Mean Delta vs Ext | Worst Regret vs Ext |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for k in ("kappa=2", "kappa=4", "kappa=8", "kappa=16", "kappa=32"):
        s = kp_sum[k]
        lines.append(
            f"| {k} | {s['mean_util']:.3f} | {s['wins_vs_best_ext']} | {s['mean_delta_vs_best_ext']:+.3f} | {s['worst_regret_vs_best_ext']:.3f} |"
        )

    lines.extend([
        "",
        "## 3. 20-Cell Breakdown Table",
        "",
        "| Group | Suite | CoVoI | w/o HEB | w/o Guard | w/o Pi | w/o Online & HEB | Best Ext (Name) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for r in payload["ablation_rows"]:
        lines.append(
            f"| {r['group']} | {r['suite']} | {r['CoVoI']:.3f} | {r['w/o HEB']:.3f} | {r['w/o Online Guard']:.3f} | "
            f"{r['w/o Online Pi']:.3f} | {r['w/o Online & HEB']:.3f} | {r['best_ext']:.3f} ({r['best_ext_name']}) |"
        )
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    cells = _build_20_cells()
    ab = run_ablation_and_kappa(cells)
    ncal = run_ncal_scaling()
    payload = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "runtime_sec": round(time.time() - t0, 2), "api_calls": 0, "api_cost_rmb": 0.0},
        **ab,
        "ncal_scaling": ncal,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_md(payload)
    print(f"[DONE] Saved {OUT_JSON} and {OUT_MD} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
