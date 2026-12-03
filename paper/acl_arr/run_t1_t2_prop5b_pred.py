# -*- coding: utf-8 -*-
"""T1 + T2: Proposition 5B Pre-Locked Prediction, Independent Cross-Domain Intervention,
and Self-Consistent Stage-2 OFF Counterfactual Planning (0-API).

Strictly executes in 4 auditable temporal phases:
  Phase A (Cal-Only Estimation)      : Reads ONLY calibration splits (`cal_probed`, + `cal` specialist if Setup A).
  Phase B (Pre-Locked Prediction)    : Freezes local Prop 5B formula & cal-only global stream predictor,
                                       writes `t1_prediction_lock.json` with UTC timestamp + SHA-256 BEFORE testing.
  Phase C (Dual-Factor Intervention) : Runs 5x5 prec x cap (10 paired seeds, Clean-Cal & Matched-Cal) + FN recall arm
                                       across 7 shared-signal controls on:
                                         - Independent Entity-Disjoint Holdout (`ShARC_Blind`, `TauBench_Blind` primary;
                                           `ContractNLI_Blind` small-TP discrete; `MediQ_Blind` exploratory)
                                         - Conditional Historical Intervention (`ContractNLI`, `ShARC_B`, `TauBench_B`; `MediQ` expl.)
  Phase D (Local & Global Verify)    : Paired counterfactual roll-forward at Stage-2 checkpoints + global sign/MAE/CI
                                       verification vs queue-blind baselines + explicit [Post-hoc Explanatory] curve.

Outputs strictly under `paper/acl_arr/all_experiments/08_acl_rigor_t1_t6/` and `paper/acl_arr/tables/`:
  - t1_prediction_lock.json
  - t1_t2_prop5b_verification.json
  - t1_t2_prop5b_verification.md
  - t1_t2_prop5b_verification.csv
  - tab_t1_prop5b_prediction.tex
  - tab_t2_self_consistent_off.tex
"""

from __future__ import annotations

import copy
import csv
import hashlib
import inspect
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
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

from acl_reinforce_common import (  # noqa: E402
    ACL_DATA_DIR,
    ACL_TRAJ_DIR,
    DATA_DIR,
    REL_TRAJ_DIR,
    build_entity_map_from_manifests,
    get_entity_id,
    load_traj_split,
)
from controller import HeldOutCalibrator, _is_self_act_correct, build_real_specialist_token_maps  # noqa: E402
from covoi_unified import make_heb_calibrator  # noqa: E402
from run_acl_0api_suite import _compute_run_metrics, _is_true_mandatory, _real_spec_maps  # noqa: E402
from t2_self_consistent_off import (  # noqa: E402
    FAST_ABL_NO_GUARD_SIM,
    FAST_EXACT_S2OFF_BRANCH_SIM,
    FAST_EXACT_STATIC_SIM,
    FAST_S2OFF_SC_ONPI_SIM,
    FAST_S2OFF_SC_STATIC_SIM,
    FAST_UNIFIED_COVOI_SIM,
    make_heb_s2off_calibrator,
    solve_3action_mdp_shadow_prices_fast,
)

OUT_DIR = ACL_DIR / "all_experiments" / "08_acl_rigor_t1_t6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR = ACL_DIR / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)
MAN_DIR = ACL_DIR / "all_experiments" / "07_acl_reinforcement" / "manifests"

LOCK_JSON = OUT_DIR / "t1_prediction_lock.json"
OUT_JSON = OUT_DIR / "t1_t2_prop5b_verification.json"
OUT_MD = OUT_DIR / "t1_t2_prop5b_verification.md"
OUT_CSV = OUT_DIR / "t1_t2_prop5b_verification.csv"
TEX_T1 = TAB_DIR / "tab_t1_prop5b_prediction.tex"
TEX_T2 = TAB_DIR / "tab_t2_self_consistent_off.tex"

PREC_TARGETS = [0.50, 0.60, 0.70, 0.80, 0.90]
CAP_LIST = [
    ("2/2", 2, 2),
    ("1/2", 1, 2),
    ("1/3", 1, 3),
    ("1/4", 1, 4),
    ("1/5", 1, 5),
]
FN_RECALL_TARGETS = [1.00, 0.85, 0.70, 0.55]
FN_CAPS = [("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5)]
N_SEEDS = 10
CAL_PRED_REPS = 30
UNCERTAIN_EPS = 0.05  # Near-zero band |dU| <= 0.05 or CI spans 0

CONTROLS_7: List[Tuple[str, str, Any, str]] = [
    # (display, sim_method, sim_fn, cal_kind: 'heb' | 'std' | 's2off')
    ("Stage-2 ON", "Tri-VoI-MDP (Deploy-Self)", FAST_EXACT_STATIC_SIM, "heb"),
    ("Branch-only OFF", "Tri-VoI-MDP (Deploy-Self)", FAST_EXACT_S2OFF_BRANCH_SIM, "heb"),
    ("Self-Consistent OFF (Static)", "Tri-VoI-MDP (Deploy-Self)", FAST_S2OFF_SC_STATIC_SIM, "s2off"),
    ("Self-Consistent OFF (Online-Pi)", "Tri-VoI-MDP (Deploy-Self)", FAST_S2OFF_SC_ONPI_SIM, "s2off"),
    ("CoVoI", "Tri-VoI-MDP (Deploy-Self)", FAST_UNIFIED_COVOI_SIM, "heb"),
    ("CoVoI w/o Guard", "Tri-VoI-MDP (Deploy-Self)", FAST_ABL_NO_GUARD_SIM, "heb"),
    ("Cascade+OwnDP", "Calibrated-Cascade+OwnDP (2C-Self)", FAST_EXACT_STATIC_SIM, "std"),
]


def _still_missing(r: Dict[str, Any]) -> bool:
    return bool(r["post_missing"]) if "post_missing" in r else bool(r["obs_missing"])


def _wilson_ci(k: int, n: int) -> List[float]:
    if n <= 0:
        return [0.0, 1.0]
    z = 1.95996
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _inject_fp_precision_strict(recs: List[Dict[str, Any]], eta_target: float, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Inject controlled FP noise STRICTLY inside the Stage-2 eligible pool (`obs_missing=True and not post_missing`).

    Never alters `obs_missing=False` items. Leaves TP count fixed on FP main arm.
    """
    rng = random.Random(7000 + seed)
    out = copy.deepcopy(recs)
    elig_s2 = [r for r in out if bool(r["obs_missing"]) and (not _still_missing(r))]
    tp_cur = [r for r in elig_s2 if bool(r["post_ovr_conf"]) and _is_true_mandatory(r["item"])]
    fp_cur = [r for r in elig_s2 if bool(r["post_ovr_conf"]) and (not _is_true_mandatory(r["item"]))]
    n_tp = len(tp_cur)
    n_fp_want = int(round(n_tp * (1.0 - eta_target) / max(1e-6, eta_target))) if n_tp > 0 else 0

    clamped = False
    if n_fp_want > len(fp_cur):
        pool_add = [r for r in elig_s2 if (not bool(r["post_ovr_conf"])) and (not _is_true_mandatory(r["item"]))]
        rng.shuffle(pool_add)
        need = n_fp_want - len(fp_cur)
        if need > len(pool_add):
            clamped = True
            need = len(pool_add)
        for r in pool_add[:need]:
            r["post_ovr_conf"] = True
    elif n_fp_want < len(fp_cur):
        rng.shuffle(fp_cur)
        drop_n = len(fp_cur) - n_fp_want
        for r in fp_cur[:drop_n]:
            r["post_ovr_conf"] = False

    elig_s2_on = [r for r in elig_s2 if bool(r["post_ovr_conf"])]
    mand_elig = [r for r in elig_s2 if _is_true_mandatory(r["item"])]
    tp_fin = sum(1 for r in elig_s2_on if _is_true_mandatory(r["item"]))
    fp_fin = len(elig_s2_on) - tp_fin
    fn_fin = len(mand_elig) - tp_fin
    prec_real = 100.0 * tp_fin / max(1, len(elig_s2_on))
    rec_real = 100.0 * tp_fin / max(1, len(mand_elig))
    return out, {
        "realized_diag_prec_pct": round(prec_real, 2),
        "realized_diag_recall_pct": round(rec_real, 2),
        "n_elig_s2": len(elig_s2),
        "n_mand_elig": len(mand_elig),
        "n_tp": int(tp_fin),
        "n_fp": int(fp_fin),
        "n_fn": int(fn_fin),
        "pool_clamped": clamped,
    }


def _inject_fn_recall_strict(recs: List[Dict[str, Any]], recall_frac: float, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Maintain ~0.85 precision inside `elig_s2` while thinning TP flags to hit `recall_frac`."""
    rng = random.Random(9000 + seed)
    base, _ = _inject_fp_precision_strict(recs, eta_target=0.85, seed=seed)
    elig_s2 = [r for r in base if bool(r["obs_missing"]) and (not _still_missing(r))]
    tp_flags = [r for r in elig_s2 if bool(r["post_ovr_conf"]) and _is_true_mandatory(r["item"])]
    keep_tp = int(round(len(tp_flags) * recall_frac))
    rng.shuffle(tp_flags)
    for r in tp_flags[keep_tp:]:
        r["post_ovr_conf"] = False

    fp_flags = [r for r in elig_s2 if bool(r["post_ovr_conf"]) and (not _is_true_mandatory(r["item"]))]
    want_fp = int(round(keep_tp * (1.0 - 0.85) / 0.85)) if keep_tp > 0 else 0
    if len(fp_flags) > want_fp:
        rng.shuffle(fp_flags)
        for r in fp_flags[: len(fp_flags) - want_fp]:
            r["post_ovr_conf"] = False

    elig_on = [r for r in elig_s2 if bool(r["post_ovr_conf"])]
    mand_elig = [r for r in elig_s2 if _is_true_mandatory(r["item"])]
    tp_fin = sum(1 for r in elig_on if _is_true_mandatory(r["item"]))
    fp_fin = len(elig_on) - tp_fin
    fn_fin = len(mand_elig) - tp_fin
    return base, {
        "realized_diag_prec_pct": round(100.0 * tp_fin / max(1, len(elig_on)), 2),
        "realized_diag_recall_pct": round(100.0 * tp_fin / max(1, len(mand_elig)), 2),
        "n_tp": int(tp_fin),
        "n_fp": int(fp_fin),
        "n_fn": int(fn_fin),
    }


def _zero_crossing_interior(x_prec: List[float], y_du: List[float]) -> Dict[str, Any]:
    """Extract interior zero crossing strictly inside [min(x), max(x)]; report boundary regime otherwise (zero extrapolation)."""
    pairs = sorted(zip(x_prec, y_du), key=lambda z: z[0])
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    if all(y > 0 for y in ys):
        return {"regime": "all_positive_below_min", "crossing_pct": None}
    if all(y < 0 for y in ys):
        return {"regime": "all_negative_above_max", "crossing_pct": None}
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if (y0 <= 0 <= y1) or (y1 <= 0 <= y0):
            if abs(y1 - y0) < 1e-9:
                return {"regime": "interior", "crossing_pct": round(0.5 * (xs[i] + xs[i + 1]), 1)}
            frac = -y0 / (y1 - y0)
            return {"regime": "interior", "crossing_pct": round(xs[i] + frac * (xs[i + 1] - xs[i]), 1)}
    return {"regime": "non_monotone_no_cross", "crossing_pct": None}


def _domain_catalog() -> List[Dict[str, Any]]:
    pub_emap = build_entity_map_from_manifests([
        DATA_DIR / "mediq_test_disjoint_manifest.json",
        DATA_DIR / "contractnli_triage_manifest.json",
        ACL_DATA_DIR / "sharc_triage_manifest.json",
        ACL_DATA_DIR / "taubench_triage_manifest.json",
    ])
    blind_emap = build_entity_map_from_manifests([
        MAN_DIR / "mediq_blind_manifest.json",
        MAN_DIR / "contractnli_blind_manifest.json",
        MAN_DIR / "sharc_blind_manifest.json",
        MAN_DIR / "taubench_blind_manifest.json",
    ])
    specs = [
        # Primary Independent Entity-Disjoint Holdout (sufficient TP >= 13)
        ("ShARC_Blind", "independent_primary", ACL_TRAJ_DIR / "blind_sharc_blind__dsv41flash.json", None, blind_emap),
        ("TauBench_Blind", "independent_primary", ACL_TRAJ_DIR / "blind_taubench_blind__dsv41flash.json", None, blind_emap),
        # Small-TP / Exploratory Entity-Disjoint Holdout
        ("ContractNLI_Blind", "independent_small_tp", ACL_TRAJ_DIR / "blind_contractnli_blind__dsv41flash.json", None, blind_emap),
        ("MediQ_Blind", "independent_exploratory", ACL_TRAJ_DIR / "blind_mediq_blind__dsv41flash.json", None, blind_emap),
        # Conditional Historical Intervention (known trajectories + fresh noise/order)
        ("ContractNLI", "conditional_historical", REL_TRAJ_DIR / "contractnli_triage__qwen35.json", REL_TRAJ_DIR / "contractnli_triage__deepseek.json", pub_emap),
        ("ShARC_B", "conditional_historical", ACL_TRAJ_DIR / "sharc__dsv41flash.json", None, pub_emap),
        ("TauBench_B", "conditional_historical", ACL_TRAJ_DIR / "taubench__dsv41flash.json", None, pub_emap),
        ("MediQ", "conditional_exploratory", REL_TRAJ_DIR / "mediq_test_disjoint__qwen35.json", REL_TRAJ_DIR / "mediq_test_disjoint__deepseek.json", pub_emap),
    ]
    out: List[Dict[str, Any]] = []
    for name, role, traj_p, spec_p, emap in specs:
        out.append({
            "name": name,
            "role": role,
            "traj_path": traj_p,
            "spec_path": spec_p,
            "entity_map": emap,
        })
    return out


def _cal_only_estimate_and_lock(catalog: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Phase A + B: Strictly reads ONLY `cal_probed` (+ cal specialist if Setup A), locks all predictors to disk BEFORE reading `test_probed`."""
    t_lock = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dom_locks: Dict[str, Any] = {}

    for entry in catalog:
        dname = entry["name"]
        # Read STRICTLY `cal_probed` here
        raw_d = json.loads(entry["traj_path"].read_text(encoding="utf-8"))
        cp_clean = raw_d.get("cal_probed") or raw_d["cal"]

        p_e_cal = 8.5 / 9.5  # exact controller.py:764 initial DiscountedBetaTracker prior
        cal_rok = cal_rgr = None
        if entry["spec_path"] is not None:
            raw_sp = json.loads(entry["spec_path"].read_text(encoding="utf-8"))
            sp_cal = raw_sp.get("cal_probed") or raw_sp["cal"]
            cal_rok, cal_rgr = _real_spec_maps(sp_cal)
            if cal_rok:
                p_e_cal = float(np.mean(list(cal_rok.values())))

        cb_heb = make_heb_calibrator(cp_clean, kappa=8.0)

        # Cal-only Prop 5B autonomous payoff parameters (zero reads of test!)
        elig_cal = [r for r in cp_clean if bool(r["obs_missing"]) and (not _still_missing(r))]
        fp_cal = [r for r in elig_cal if not _is_true_mandatory(r["item"])]
        tp_cal = [r for r in elig_cal if _is_true_mandatory(r["item"])]
        acc_fp_cal = float(np.mean([int(_is_self_act_correct(r["item"], r["post_ans"])) for r in fp_cal])) if fp_cal else 0.70
        acc_tp_cal = float(np.mean([int(_is_self_act_correct(r["item"], r["post_ans"])) for r in tp_cal])) if tp_cal else 0.0
        u_fp_cal = acc_fp_cal * 10.0 + (1.0 - acc_fp_cal) * (-10.0)
        u_tp_cal = acc_tp_cal * 10.0 + (1.0 - acc_tp_cal) * (-10.0)
        denom_cal = u_fp_cal - u_tp_cal
        prop5b_applicable = denom_cal > 1e-6

        om_cnt = [0.0, 0.0, 0.0, 0.0]
        for r in cp_clean:
            b = (2 if r["obs_missing"] else 0) + (1 if r["obs_pot_ovr"] else 0)
            om_cnt[b] += 1.0
        s_om = max(1.0, sum(om_cnt))
        omega_cal = tuple(x / s_om for x in om_cnt)

        # Pre-solve exact V-tables (horizon H=25) per capacity using ONLY cal_probed
        local_tables: Dict[str, Any] = {}
        global_stream_pred: Dict[str, Any] = {}

        # Queue-blind threshold at q=0, ph=0, h=25 (ignoring congestion state)
        V0 = solve_3action_mdp_shadow_prices_fast(
            omega_cal, cb_heb, p_e_cal, 2, 2, 0.85, 1.5, 2.0, 10.0, -10.0, 25,
            return_all_horizons=True, use_self_signal=True, policy_mode="tri_voi",
        )
        u_def_q0 = (p_e_cal * 10.0 + (1.0 - p_e_cal) * (-10.0) - 2.0) - max(0.0, float(V0[25, 0, 0] - V0[25, 0, 1]))
        eta_q0_raw = (u_fp_cal - u_def_q0) / denom_cal if prop5b_applicable else None

        # Precompute 30 cal-only bootstrap streams per cap & prec_target to lock Prediction Object 2
        cal_clusters_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in cp_clean:
            cal_clusters_map[get_entity_id(r, entry["entity_map"])].append(r)
        cal_cl_list = [cal_clusters_map[k] for k in sorted(cal_clusters_map.keys())]
        nc_cal = len(cal_cl_list)

        for cap_lbl, cap, di in CAP_LIST:
            V_cap = solve_3action_mdp_shadow_prices_fast(
                omega_cal, cb_heb, p_e_cal, cap, di, 0.85, 1.5, 2.0, 10.0, -10.0, 25,
                return_all_horizons=True, use_self_signal=True, policy_mode="tri_voi",
            )
            # Store representative local threshold curve over q in 0..8 (average phase) WITHOUT clipping away <0 or >1
            local_by_q = {}
            for q_val in range(0, 9):
                # Phase-matched average shadow price matching controller.py:1015-1017
                sh_vals = [max(0.0, float(V_cap[25, ph, q_val] - V_cap[25, ph, min(22, q_val + 1)])) for ph in range(di)]
                sh_mean = float(np.mean(sh_vals))
                u_def_eff = (p_e_cal * 10.0 + (1.0 - p_e_cal) * (-10.0) - 2.0) - (0.85 * q_val + sh_mean)
                eta_raw = (u_fp_cal - u_def_eff) / denom_cal if prop5b_applicable else None
                regime = (
                    "inapplicable" if eta_raw is None else (
                        "below_0_always_pos" if eta_raw < 0.0 else (
                            "above_1_always_neg" if eta_raw > 1.0 else "interior_0_1"
                        )
                    )
                )
                local_by_q[str(q_val)] = {
                    "u_def_eff": round(u_def_eff, 3),
                    "shadow_price_mean": round(sh_mean, 3),
                    "eta_local_raw_pct": round(100.0 * eta_raw, 2) if eta_raw is not None else None,
                    "boundary_regime": regime,
                }
            local_tables[cap_lbl] = {
                "V_h25": np.asarray(V_cap[25]).tolist(),
                "V_h12": np.asarray(V_cap[min(12, V_cap.shape[0] - 1)]).tolist(),
                "local_by_q": local_by_q,
            }

            # Cal-only stream simulator prediction across eta_tgt
            global_stream_pred[cap_lbl] = {}
            for eta_tgt in PREC_TARGETS:
                eta_k = f"prec_{int(round(eta_tgt * 100))}"
                diffs_cal = []
                for m_rep in range(CAL_PRED_REPS):
                    rng_m = np.random.default_rng(42000 + m_rep)
                    picked = rng_m.integers(0, nc_cal, size=nc_cal)
                    stream_c = []
                    for ci in picked:
                        stream_c.extend(cal_cl_list[int(ci)])
                    stream_inj, _ = _inject_fp_precision_strict(stream_c, eta_tgt, seed=m_rep)
                    random.Random(88000 + m_rep).shuffle(stream_inj)
                    cb_c_heb = make_heb_calibrator(cp_clean, kappa=8.0)
                    cb_c_off = make_heb_s2off_calibrator(cp_clean, kappa=8.0)
                    r_on = FAST_EXACT_STATIC_SIM(
                        "Tri-VoI-MDP (Deploy-Self)", stream_inj, cb_c_heb,
                        capacity=cap, drain_interval=di, drift_mode="none", c_ask=1.5,
                        gamma_queue=0.85, c_defer_base=2.0, seed=m_rep, delayed_feedback=True,
                        cal_probed=cp_clean, real_specialist_ok=cal_rok,
                        real_specialist_protocol="independent_clarify", real_specialist_ok_unclarified=cal_rgr,
                    )
                    r_off = FAST_S2OFF_SC_STATIC_SIM(
                        "Tri-VoI-MDP (Deploy-Self)", stream_inj, cb_c_off,
                        capacity=cap, drain_interval=di, drift_mode="none", c_ask=1.5,
                        gamma_queue=0.85, c_defer_base=2.0, seed=m_rep, delayed_feedback=True,
                        cal_probed=cp_clean, real_specialist_ok=cal_rok,
                        real_specialist_protocol="independent_clarify", real_specialist_ok_unclarified=cal_rgr,
                    )
                    diffs_cal.append(float(r_on["mean_utility"]) - float(r_off["mean_utility"]))

                mean_du = float(np.mean(diffs_cal))
                se_du = float(np.std(diffs_cal, ddof=1) / math.sqrt(len(diffs_cal))) if len(diffs_cal) > 1 else 0.0
                ci_lo, ci_hi = mean_du - 1.96 * se_du, mean_du + 1.96 * se_du
                if ci_lo > UNCERTAIN_EPS:
                    psign = "POS"
                elif ci_hi < -UNCERTAIN_EPS:
                    psign = "NEG"
                else:
                    psign = "UNCERTAIN"
                qblind_sign = "POS" if (eta_q0_raw is not None and eta_tgt > eta_q0_raw) else "NEG"
                global_stream_pred[cap_lbl][eta_k] = {
                    "pred_du_cal": round(mean_du, 4),
                    "pred_ci95_low": round(ci_lo, 4),
                    "pred_ci95_high": round(ci_hi, 4),
                    "pred_sign": psign,
                    "queue_blind_q0_sign": qblind_sign,
                    "always_pos_sign": "POS",
                }

        # Pre-locked calibration crossing per cap
        cal_cross = {}
        for cap_lbl, _, _ in CAP_LIST:
            xs = [float(int(round(e * 100))) for e in PREC_TARGETS]
            ys = [global_stream_pred[cap_lbl][f"prec_{int(round(e * 100))}"]["pred_du_cal"] for e in PREC_TARGETS]
            cal_cross[cap_lbl] = _zero_crossing_interior(xs, ys)

        dom_locks[dname] = {
            "role": entry["role"],
            "n_cal": len(cp_clean),
            "n_elig_cal": len(elig_cal),
            "n_pos_elig_cal": len(tp_cal),
            "n_neg_elig_cal": len(fp_cal),
            "p_e_cal": round(p_e_cal, 4),
            "u_fp_cal": round(u_fp_cal, 4),
            "u_tp_cal": round(u_tp_cal, 4),
            "denom_cal": round(denom_cal, 4),
            "prop5b_applicable": bool(prop5b_applicable),
            "omega_cal": [round(x, 4) for x in omega_cal],
            "queue_blind_q0_eta_raw_pct": round(100.0 * eta_q0_raw, 2) if eta_q0_raw is not None else None,
            "local_prop5b_tables": local_tables,
            "global_cal_stream_predictions": global_stream_pred,
            "global_cal_predicted_crossings": cal_cross,
        }

    lock_payload = {
        "schema_version": "t1_prediction_lock_v1",
        "locked_utc": t_lock,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "uncertain_band_eps": UNCERTAIN_EPS,
        "cal_pred_reps": CAL_PRED_REPS,
        "domains": dom_locks,
    }
    LOCK_JSON.write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lock_sha = hashlib.sha256(LOCK_JSON.read_bytes()).hexdigest()
    print(f"[Phase A/B Locked] Wrote {LOCK_JSON.name} at {t_lock} (SHA-256={lock_sha[:16]}) BEFORE loading any test splits.")
    lock_payload["lock_file_sha256"] = lock_sha
    return lock_payload


def _run_paired_local_cf_domain(
    dname: str,
    cp_clean: List[Dict[str, Any]],
    tp_clean: List[Dict[str, Any]],
    rok: Optional[Dict[str, bool]],
    rgr: Optional[Dict[str, bool]],
    dom_lock: Dict[str, Any],
) -> Dict[str, Any]:
    """Phase D Local Verification: Exact paired counterfactual roll-forward (DEFER vs ACT) at Stage-2 checkpoints.

    Fixes exact stream, past decisions, queue states, pending feedback, and RNG at checkpoint t,
    evaluates pre-locked Prop 5B prediction from observable (q_t, next_ph_t, rem_after_t), and computes
    exact downstream realized increment Delta_cf = U_sum(DEFER at t) - U_sum(ACT at t).
    """
    import inspect
    import controller as ctrl

    # Build a small helper that runs Stage-2 ON cleanly with an optional single-step override at checkpoint_t
    src = inspect.getsource(ctrl.simulate_stream)
    old1 = "ready_step_kl = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    old2 = "ready_step = step_now + max(1, math.ceil(queues[spec_choice] / max(1e-6, mu_m)))"
    src = src.replace(
        old1,
        "ready_step_kl = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval",
        1,
    ).replace(
        old2,
        "ready_step = ((step_now // drain_interval) + math.ceil(queues[spec_choice] / max(1, caps[spec_choice]))) * drain_interval",
        1,
    )
    old_sig = "    real_specialist_tokens_unclarified: Optional[Dict[str, int]] = None,\n) -> Dict[str, Any]:"
    new_sig = (
        "    real_specialist_tokens_unclarified: Optional[Dict[str, int]] = None,\n"
        "    forced_t: Optional[int] = None,\n"
        "    forced_defer_val: Optional[bool] = None,\n"
        "    capture_checkpoints: Optional[List[Dict[str, Any]]] = None,\n"
        ") -> Dict[str, Any]:"
    )
    assert old_sig in src
    src = src.replace(old_sig, new_sig, 1)

    old_imm = "        _realize_item(t, rec, did_ask, did_defer, chosen_spec, final_ans, t, true_acc)"
    new_imm = (
        "        _sm_chk = bool(rec['post_missing']) if 'post_missing' in rec else bool(obs_m)\n"
        "        if capture_checkpoints is not None and did_ask and (not _sm_chk) and bool(rec['post_ovr_conf']):\n"
        "            capture_checkpoints.append({\n"
        "                't': int(t),\n"
        "                'q_pre': int(queues[list(queues.keys())[0]]),\n"
        "                'next_ph': int((t + 1) % drain_interval),\n"
        "                'rem_after': int(n - 1 - t),\n"
        "                'orig_defer': bool(did_defer),\n"
        "            })\n"
        "        if forced_t is not None and t == forced_t:\n"
        "            did_defer = bool(forced_defer_val)\n"
        "            final_ans = rec['post_ans'] if did_ask else rec['greedy_ans']\n"
        "        _realize_item(t, rec, did_ask, did_defer, chosen_spec, final_ans, t, true_acc)"
    )
    assert old_imm in src
    src = src.replace(old_imm, new_imm, 1)

    ns = dict(ctrl.__dict__)
    ns["solve_3action_mdp_shadow_prices"] = solve_3action_mdp_shadow_prices_fast
    exec(src, ns)
    cf_sim = ns["simulate_stream"]

    cb_heb = make_heb_calibrator(cp_clean, kappa=8.0)
    u_fp_cal = float(dom_lock["u_fp_cal"])
    u_tp_cal = float(dom_lock["u_tp_cal"])
    denom_cal = float(dom_lock["denom_cal"])
    p_e_cal = float(dom_lock["p_e_cal"])
    u_def_0_cal = p_e_cal * 10.0 + (1.0 - p_e_cal) * (-10.0) - 2.0

    # Pre-solve V_hist per cap from calibration omega (no test access)
    omega_cal = tuple(dom_lock["omega_cal"])
    v_cals: Dict[str, np.ndarray] = {}
    for cap_lbl, cap, di in CAP_LIST:
        if cap_lbl in ("2/2", "1/3", "1/5"):
            v_cals[cap_lbl] = solve_3action_mdp_shadow_prices_fast(
                omega_cal, cb_heb, p_e_cal, cap, di, 0.85, 1.5, 2.0, 10.0, -10.0, 25,
                return_all_horizons=True, use_self_signal=True, policy_mode="tri_voi",
            )

    rows_local = []
    for eta_tgt in (0.50, 0.70, 0.90):
        tp_inj, dst = _inject_fp_precision_strict(tp_clean, eta_tgt, seed=0)
        eta_real = dst["realized_diag_prec_pct"] / 100.0
        for cap_lbl, cap, di in (("2/2", 2, 2), ("1/3", 1, 3), ("1/5", 1, 5)):
            chks: List[Dict[str, Any]] = []
            cf_sim(
                "Tri-VoI-MDP (Deploy-Self)", tp_inj, cb_heb,
                capacity=cap, drain_interval=di, drift_mode="sudden", c_ask=1.5,
                gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
                cal_probed=cp_clean, real_specialist_ok=rok,
                real_specialist_protocol="independent_clarify", real_specialist_ok_unclarified=rgr,
                capture_checkpoints=chks,
            )
            # Sample up to 25 checkpoints evenly to keep exact roll-forward fast
            if len(chks) > 25:
                idxs = np.linspace(0, len(chks) - 1, 25, dtype=int)
                chks = [chks[int(i)] for i in idxs]
            V_cal = v_cals[cap_lbl]
            for ck in chks:
                t_c = ck["t"]
                q_c = ck["q_pre"]
                nph_c = ck["next_ph"]
                h_c = min(25, max(0, ck["rem_after"]))
                # Locked Prop 5B prediction computed strictly BEFORE outcome
                q_idx = min(21, q_c)
                sh_cal = max(0.0, float(V_cal[h_c, nph_c, q_idx] - V_cal[h_c, nph_c, q_idx + 1])) if h_c > 0 else 0.0
                u_def_eff_cal = u_def_0_cal - (0.85 * q_c + sh_cal)
                pred_delta = u_def_eff_cal - (eta_real * u_tp_cal + (1.0 - eta_real) * u_fp_cal)
                pred_raw_eta = (u_fp_cal - u_def_eff_cal) / denom_cal if denom_cal > 1e-6 else None

                r_def = cf_sim(
                    "Tri-VoI-MDP (Deploy-Self)", tp_inj, cb_heb,
                    capacity=cap, drain_interval=di, drift_mode="sudden", c_ask=1.5,
                    gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
                    cal_probed=cp_clean, real_specialist_ok=rok,
                    real_specialist_protocol="independent_clarify", real_specialist_ok_unclarified=rgr,
                    forced_t=t_c, forced_defer_val=True,
                )
                r_act = cf_sim(
                    "Tri-VoI-MDP (Deploy-Self)", tp_inj, cb_heb,
                    capacity=cap, drain_interval=di, drift_mode="sudden", c_ask=1.5,
                    gamma_queue=0.85, c_defer_base=2.0, seed=0, delayed_feedback=True,
                    cal_probed=cp_clean, real_specialist_ok=rok,
                    real_specialist_protocol="independent_clarify", real_specialist_ok_unclarified=rgr,
                    forced_t=t_c, forced_defer_val=False,
                )
                realized_delta = float(r_def["net_utility"]) - float(r_act["net_utility"])
                rows_local.append({
                    "domain": dname,
                    "cap": cap_lbl,
                    "prec_target_pct": int(round(eta_tgt * 100)),
                    "q_pre": q_c,
                    "pred_delta": pred_delta,
                    "realized_delta": realized_delta,
                    "pred_eta_raw_pct": (100.0 * pred_raw_eta) if pred_raw_eta is not None else None,
                })

    n_loc = len(rows_local)
    if n_loc == 0:
        return {"n_checkpoints": 0}
    tp_s = sum(1 for r in rows_local if r["pred_delta"] > 0 and r["realized_delta"] > 0)
    tn_s = sum(1 for r in rows_local if r["pred_delta"] <= 0 and r["realized_delta"] <= 0)
    fp_s = sum(1 for r in rows_local if r["pred_delta"] > 0 and r["realized_delta"] <= 0)
    fn_s = sum(1 for r in rows_local if r["pred_delta"] <= 0 and r["realized_delta"] > 0)
    sign_acc = (tp_s + tn_s) / n_loc
    mae = float(np.mean([abs(r["pred_delta"] - r["realized_delta"]) for r in rows_local]))
    preds = np.array([r["pred_delta"] for r in rows_local])
    reals = np.array([r["realized_delta"] for r in rows_local])
    corr = float(np.corrcoef(preds, reals)[0, 1]) if (np.std(preds) > 1e-9 and np.std(reals) > 1e-9) else None
    n_oob = sum(1 for r in rows_local if r["pred_eta_raw_pct"] is not None and (r["pred_eta_raw_pct"] < 0 or r["pred_eta_raw_pct"] > 100))
    return {
        "n_checkpoints": n_loc,
        "local_sign_acc": round(sign_acc, 4),
        "local_sign_ci95": _wilson_ci(tp_s + tn_s, n_loc),
        "confusion_2x2": {"TP": tp_s, "TN": tn_s, "FP": fp_s, "FN": fn_s},
        "local_delta_mae": round(mae, 3),
        "local_corr_r": round(corr, 3) if corr is not None else None,
        "mean_pred_delta": round(float(np.mean(preds)), 3),
        "mean_realized_delta": round(float(np.mean(reals)), 3),
        "raw_threshold_oob_count": int(n_oob),
    }


def main() -> None:
    t0 = time.time()
    catalog = _domain_catalog()

    # Phase A & B: Strictly Cal-Only & Pre-Locked
    lock_payload = _cal_only_estimate_and_lock(catalog)

    # Phase C & D: Intervention & Verification
    dom_results: Dict[str, Any] = {}
    csv_rows: List[List[Any]] = []
    local_cf_summary: Dict[str, Any] = {}

    for entry in catalog:
        dname = entry["name"]
        role = entry["role"]
        cp_clean, tp_clean = load_traj_split(entry["traj_path"])
        rok = rgr = rtok = rtok_u = None
        if entry["spec_path"] is not None:
            _, sp_t = load_traj_split(entry["spec_path"])
            rok, rgr = _real_spec_maps(sp_t)
            rtok, rtok_u = build_real_specialist_token_maps(sp_t)

        emap = entry["entity_map"]
        # Count test independent entities
        pos_elig_all = [r for r in tp_clean if bool(r["obs_missing"]) and (not _still_missing(r)) and _is_true_mandatory(r["item"])]
        pos_ents = sorted({get_entity_id(r, emap) for r in pos_elig_all})
        all_test_ents = sorted({get_entity_id(r, emap) for r in tp_clean})

        print(f"\n[T1/T2 Phase C] {dname} ({role}) | Test N={len(tp_clean)} ({len(all_test_ents)} clusters) | Elig S2 Mand={len(pos_elig_all)} ({len(pos_ents)} pos entities)")

        cb_clean_heb = make_heb_calibrator(cp_clean, kappa=8.0)
        cb_clean_std = HeldOutCalibrator(cp_clean, stratify_post_clear=False)
        cb_clean_s2off = make_heb_s2off_calibrator(cp_clean, kappa=8.0)

        cal_modes_out: Dict[str, Any] = {}
        for cal_mode in ("clean_cal", "matched_noisy_cal"):
            grid: Dict[str, Any] = {}
            for eta_tgt in PREC_TARGETS:
                eta_lbl = f"prec_{int(round(eta_tgt * 100))}"
                grid[eta_lbl] = {}

                inj_tp_list, inj_cp_list = [], []
                cb_heb_list, cb_std_list, cb_off_list = [], [], []
                diag_stats = []
                for s in range(N_SEEDS):
                    tp_n, dst = _inject_fp_precision_strict(tp_clean, eta_tgt, seed=s)
                    if s > 0:
                        random.Random(10000 + s).shuffle(tp_n)
                    diag_stats.append(dst)
                    inj_tp_list.append(tp_n)
                    if cal_mode == "clean_cal":
                        inj_cp_list.append(cp_clean)
                        cb_heb_list.append(cb_clean_heb)
                        cb_std_list.append(cb_clean_std)
                        cb_off_list.append(cb_clean_s2off)
                    else:
                        cp_n, _ = _inject_fp_precision_strict(cp_clean, eta_tgt, seed=500 + s)
                        inj_cp_list.append(cp_n)
                        cb_heb_list.append(make_heb_calibrator(cp_n, kappa=8.0))
                        cb_std_list.append(HeldOutCalibrator(cp_n, stratify_post_clear=False))
                        cb_off_list.append(make_heb_s2off_calibrator(cp_n, kappa=8.0))

                real_prec = round(float(np.mean([d["realized_diag_prec_pct"] for d in diag_stats])), 2)
                real_rec = round(float(np.mean([d["realized_diag_recall_pct"] for d in diag_stats])), 2)
                mean_tp = round(float(np.mean([d["n_tp"] for d in diag_stats])), 1)
                mean_fp = round(float(np.mean([d["n_fp"] for d in diag_stats])), 1)
                mean_fn = round(float(np.mean([d["n_fn"] for d in diag_stats])), 1)
                any_clamped = any(d["pool_clamped"] for d in diag_stats)

                for cap_lbl, cap, di in CAP_LIST:
                    cell_m: Dict[str, Any] = {}
                    raw_seed_utils: Dict[str, List[float]] = {}
                    for disp, sim_m, sim_fn, ckind in CONTROLS_7:
                        cb_arr = cb_heb_list if ckind == "heb" else (cb_std_list if ckind == "std" else cb_off_list)
                        rs = [
                            sim_fn(
                                sim_m, inj_tp_list[s], cb_arr[s],
                                capacity=cap, drain_interval=di, drift_mode="sudden",
                                c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0, seed=s,
                                delayed_feedback=True, cal_probed=inj_cp_list[s],
                                real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
                                real_specialist_ok_unclarified=rgr, real_specialist_tokens=rtok,
                                real_specialist_tokens_unclarified=rtok_u,
                            )
                            for s in range(N_SEEDS)
                        ]
                        met = _compute_run_metrics(rs)
                        raw_seed_utils[disp] = [float(r["mean_utility"]) for r in rs]
                        s2_asked_n = round(float(np.mean([sum(1 for t in r["item_trace"] if t and t["did_ask"]) for r in rs])), 1)
                        s2_sig_n = round(float(np.mean([sum(1 for t in r["item_trace"] if t and t["did_ask"] and (not t["post_missing"])) for r in rs])), 1)
                        cell_m[disp] = {
                            "mean_utility": round(float(met["mean_utility"]), 4),
                            "acc_pct": round(float(met["acc_pct"]), 2),
                            "mand_recall_pct": round(float(met["scope_escalation_recall_pct"]), 2),
                            "mandatory_miss_pct": round(float(met["mandatory_miss_pct"]), 2),
                            "waste_defer_pct": round(float(met["slices_5way"]["waste_defer_pct"]), 2),
                            "mean_queue_len": round(float(met["mean_queue_len"]), 3),
                            "mean_asked_n": s2_asked_n,
                            "mean_s2_resolved_n": s2_sig_n,
                        }

                    # T2 Decomposition Deltas + Paired Seed SD/CI
                    u_on = cell_m["Stage-2 ON"]["mean_utility"]
                    u_boff = cell_m["Branch-only OFF"]["mean_utility"]
                    u_scoff = cell_m["Self-Consistent OFF (Static)"]["mean_utility"]
                    u_scoff_pi = cell_m["Self-Consistent OFF (Online-Pi)"]["mean_utility"]
                    u_cov = cell_m["CoVoI"]["mean_utility"]
                    u_nog = cell_m["CoVoI w/o Guard"]["mean_utility"]

                    diffs_on_scoff = np.array(raw_seed_utils["Stage-2 ON"]) - np.array(raw_seed_utils["Self-Consistent OFF (Static)"])
                    m_d = float(np.mean(diffs_on_scoff))
                    se_d = float(np.std(diffs_on_scoff, ddof=1) / math.sqrt(N_SEEDS))
                    ci_lo, ci_hi = m_d - 2.262 * se_d, m_d + 2.262 * se_d
                    if ci_lo > UNCERTAIN_EPS:
                        emp_sign = "POS"
                    elif ci_hi < -UNCERTAIN_EPS:
                        emp_sign = "NEG"
                    else:
                        emp_sign = "UNCERTAIN"

                    # Pre-locked prediction comparison
                    pred_obj = lock_payload["domains"][dname]["global_cal_stream_predictions"][cap_lbl][eta_lbl]
                    exec_delta = round(u_boff - u_on, 4)          # Execution intervention alone (Branch-only OFF - ON)
                    replan_delta = round(u_scoff - u_boff, 4)     # Pure counterfactual replanning value (SC-OFF - Branch-only OFF)
                    guard_delta = round(u_cov - u_nog, 4)         # Isolated Online Guard contribution
                    cov_vs_scoff = round(u_cov - u_scoff, 4)      # Remaining CoVoI gap vs static Self-Consistent OFF

                    cell_rec = {
                        "target_prec_pct": int(round(eta_tgt * 100)),
                        "realized_diag_prec_pct": real_prec,
                        "realized_diag_recall_pct": real_rec,
                        "n_tp": mean_tp,
                        "n_fp": mean_fp,
                        "n_fn": mean_fn,
                        "pool_clamped": any_clamped,
                        "methods": cell_m,
                        "du_on_minus_scoff": round(m_d, 4),
                        "du_on_minus_scoff_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                        "du_on_minus_boff": round(u_on - u_boff, 4),
                        "t2_exec_delta_boff_minus_on": exec_delta,
                        "t2_replan_delta_scoff_minus_boff": replan_delta,
                        "t2_guard_gain_covoi_minus_noguard": guard_delta,
                        "t2_covoi_minus_scoff": cov_vs_scoff,
                        "empirical_sign": emp_sign,
                        "locked_pred_sign": pred_obj["pred_sign"],
                        "locked_pred_du_cal": pred_obj["pred_du_cal"],
                        "qblind_sign": pred_obj["queue_blind_q0_sign"],
                        "always_pos_sign": pred_obj["always_pos_sign"],
                    }
                    grid[eta_lbl][cap_lbl] = cell_rec
                    csv_rows.append([
                        dname, role, cal_mode, eta_lbl, cap_lbl, real_prec, real_rec, mean_tp, mean_fp, mean_fn,
                        u_on, u_boff, u_scoff, u_scoff_pi, u_cov, u_nog, cell_m["Cascade+OwnDP"]["mean_utility"],
                        round(m_d, 4), round(ci_lo, 4), round(ci_hi, 4), emp_sign, pred_obj["pred_sign"], pred_obj["pred_du_cal"],
                        pred_obj["queue_blind_q0_sign"], exec_delta, replan_delta, guard_delta, cov_vs_scoff,
                    ])

            # Compute empirical vs locked global crossings, confusion matrix (POS/NEG/UNCERTAIN), and 2D interaction
            crossings_emp = {}
            crossings_pred = lock_payload["domains"][dname]["global_cal_predicted_crossings"]
            conf_3x3 = defaultdict(int)
            strict_non_unc_hits = strict_non_unc_tot = 0
            all_hits_cov = all_hits_qb = all_hits_ap = 0
            n_cells = 0
            xs_real_by_cap = {}
            for cap_lbl, _, _ in CAP_LIST:
                xs_r = [grid[f"prec_{int(round(e*100))}"][cap_lbl]["realized_diag_prec_pct"] for e in PREC_TARGETS]
                ys_du = [grid[f"prec_{int(round(e*100))}"][cap_lbl]["du_on_minus_scoff"] for e in PREC_TARGETS]
                xs_real_by_cap[cap_lbl] = xs_r
                crossings_emp[cap_lbl] = _zero_crossing_interior(xs_r, ys_du)

                for e in PREC_TARGETS:
                    c = grid[f"prec_{int(round(e*100))}"][cap_lbl]
                    es, ps, qb, ap = c["empirical_sign"], c["locked_pred_sign"], c["qblind_sign"], c["always_pos_sign"]
                    conf_3x3[f"{ps}->{es}"] += 1
                    n_cells += 1
                    if ps == es:
                        all_hits_cov += 1
                    if qb == es:
                        all_hits_qb += 1
                    if ap == es:
                        all_hits_ap += 1
                    if es != "UNCERTAIN":
                        strict_non_unc_tot += 1
                        if ps == es:
                            strict_non_unc_hits += 1

            # Crossing MAE strictly on capacities where BOTH pre-locked predictor and empirical curve have interior crossings
            abs_errs = []
            for cap_lbl, _, _ in CAP_LIST:
                cp = crossings_pred[cap_lbl]["crossing_pct"]
                ce = crossings_emp[cap_lbl]["crossing_pct"]
                if cp is not None and ce is not None:
                    abs_errs.append(abs(float(cp) - float(ce)))

            # 2D Interaction Effect: [dU(90%, 1/5) - dU(50%, 1/5)] - [dU(90%, 2/2) - dU(50%, 2/2)] (how much steeper prec slope is at 1/5 vs 2/2)
            du_50_22 = grid["prec_50"]["2/2"]["du_on_minus_scoff"]
            du_90_22 = grid["prec_90"]["2/2"]["du_on_minus_scoff"]
            du_50_15 = grid["prec_50"]["1/5"]["du_on_minus_scoff"]
            du_90_15 = grid["prec_90"]["1/5"]["du_on_minus_scoff"]
            inter_slope_diff = round((du_90_15 - du_50_15) - (du_90_22 - du_50_22), 4)
            # Reversal interaction: low-prec penalty jump dU(50%, 1/5) - dU(50%, 2/2)
            inter_cong_drop_at50 = round(du_50_15 - du_50_22, 4)

            cal_modes_out[cal_mode] = {
                "grid": grid,
                "crossings_empirical": crossings_emp,
                "crossings_prelocked_cal": crossings_pred,
                "interior_crossing_mae_pct": round(float(np.mean(abs_errs)), 2) if abs_errs else None,
                "n_interior_crossing_pairs": len(abs_errs),
                "global_sign_eval": {
                    "n_cells": n_cells,
                    "pred_3class_acc": round(all_hits_cov / max(1, n_cells), 4),
                    "pred_3class_ci95": _wilson_ci(all_hits_cov, n_cells),
                    "qblind_3class_acc": round(all_hits_qb / max(1, n_cells), 4),
                    "always_pos_3class_acc": round(all_hits_ap / max(1, n_cells), 4),
                    "decisive_non_uncertain_n": strict_non_unc_tot,
                    "decisive_sign_acc": round(strict_non_unc_hits / max(1, strict_non_unc_tot), 4) if strict_non_unc_tot else None,
                    "decisive_sign_ci95": _wilson_ci(strict_non_unc_hits, strict_non_unc_tot) if strict_non_unc_tot else None,
                    "confusion_3x3": dict(sorted(conf_3x3.items())),
                },
                "interaction_2d": {
                    "prec_slope_steepening_15_vs_22": inter_slope_diff,
                    "low_prec50_congestion_drop_15_vs_22": inter_cong_drop_at50,
                },
            }

        # Supplementary FN Recall arm (clean_cal)
        fn_arm: Dict[str, Any] = {}
        for r_tgt in FN_RECALL_TARGETS:
            rk_lbl = f"recall_{int(round(r_tgt * 100))}"
            fn_arm[rk_lbl] = {}
            inj_fn_list, fstats = [], []
            for s in range(N_SEEDS):
                tp_f, fst = _inject_fn_recall_strict(tp_clean, r_tgt, seed=s)
                if s > 0:
                    random.Random(10000 + s).shuffle(tp_f)
                inj_fn_list.append(tp_f)
                fstats.append(fst)
            for cap_lbl, cap, di in FN_CAPS:
                fm: Dict[str, Any] = {}
                for disp, sim_m, sim_fn, ckind in CONTROLS_7:
                    cb = cb_clean_heb if ckind == "heb" else (cb_clean_std if ckind == "std" else cb_clean_s2off)
                    rs = [
                        sim_fn(
                            sim_m, inj_fn_list[s], cb,
                            capacity=cap, drain_interval=di, drift_mode="sudden",
                            c_ask=1.5, gamma_queue=0.85, c_defer_base=2.0, seed=s,
                            delayed_feedback=True, cal_probed=cp_clean,
                            real_specialist_ok=rok, real_specialist_protocol="independent_clarify",
                            real_specialist_ok_unclarified=rgr, real_specialist_tokens=rtok,
                            real_specialist_tokens_unclarified=rtok_u,
                        )
                        for s in range(N_SEEDS)
                    ]
                    met = _compute_run_metrics(rs)
                    fm[disp] = {
                        "mean_utility": round(float(met["mean_utility"]), 4),
                        "mand_recall_pct": round(float(met["scope_escalation_recall_pct"]), 2),
                        "mean_queue_len": round(float(met["mean_queue_len"]), 3),
                    }
                fn_arm[rk_lbl][cap_lbl] = {
                    "realized_diag_prec_pct": round(float(np.mean([f["realized_diag_prec_pct"] for f in fstats])), 2),
                    "realized_diag_recall_pct": round(float(np.mean([f["realized_diag_recall_pct"] for f in fstats])), 2),
                    "methods": fm,
                }

        # Run Paired Counterfactual Local Verification on domains with sufficient TP
        if dname in ("ShARC_Blind", "TauBench_Blind", "ContractNLI", "ShARC_B"):
            local_cf_summary[dname] = _run_paired_local_cf_domain(dname, cp_clean, tp_clean, rok, rgr, lock_payload["domains"][dname])

        dom_results[dname] = {
            "role": role,
            "n_test": len(tp_clean),
            "n_test_clusters": len(all_test_ents),
            "n_pos_elig_items": len(pos_elig_all),
            "n_pos_elig_entities": len(pos_ents),
            "cal_modes": cal_modes_out,
            "fn_recall_arm": fn_arm,
        }

        ev_c = cal_modes_out["clean_cal"]["global_sign_eval"]
        print(
            f"  [T1 Global Sign Clean-Cal {dname}] 3-class={ev_c['pred_3class_acc']*100:.1f}% (QB={ev_c['qblind_3class_acc']*100:.1f}%, AP={ev_c['always_pos_3class_acc']*100:.1f}%) "
            f"| Decisive={ev_c['decisive_sign_acc']} (n={ev_c['decisive_non_uncertain_n']}) | IntCrossMAE={cal_modes_out['clean_cal']['interior_crossing_mae_pct']}"
        )

    # Aggregate Global Prediction Scorecard across Independent Primary (`ShARC_Blind`, `TauBench_Blind`) vs Conditional Historical (`ContractNLI`, `ShARC_B`, `TauBench_B`)
    def _agg_scorecard(dlist: List[str], cmode: str) -> Dict[str, Any]:
        tot_n = hit_c = hit_qb = hit_ap = dec_n = dec_hit = 0
        maes = []
        for dn in dlist:
            sub = dom_results[dn]["cal_modes"][cmode]
            ge = sub["global_sign_eval"]
            tot_n += ge["n_cells"]
            hit_c += int(round(ge["pred_3class_acc"] * ge["n_cells"]))
            hit_qb += int(round(ge["qblind_3class_acc"] * ge["n_cells"]))
            hit_ap += int(round(ge["always_pos_3class_acc"] * ge["n_cells"]))
            if ge["decisive_non_uncertain_n"] > 0 and ge["decisive_sign_acc"] is not None:
                dec_n += ge["decisive_non_uncertain_n"]
                dec_hit += int(round(ge["decisive_sign_acc"] * ge["decisive_non_uncertain_n"]))
            if sub["interior_crossing_mae_pct"] is not None:
                maes.append(sub["interior_crossing_mae_pct"])
        return {
            "domains": dlist,
            "n_cells": tot_n,
            "pred_3class_acc": round(hit_c / max(1, tot_n), 4),
            "pred_3class_ci95": _wilson_ci(hit_c, tot_n),
            "qblind_3class_acc": round(hit_qb / max(1, tot_n), 4),
            "always_pos_3class_acc": round(hit_ap / max(1, tot_n), 4),
            "decisive_n": dec_n,
            "decisive_sign_acc": round(dec_hit / max(1, dec_n), 4) if dec_n else None,
            "decisive_sign_ci95": _wilson_ci(dec_hit, dec_n) if dec_n else None,
            "interior_crossing_mae_pct": round(float(np.mean(maes)), 2) if maes else None,
        }

    scorecards = {
        "independent_primary_clean_cal": _agg_scorecard(["ShARC_Blind", "TauBench_Blind"], "clean_cal"),
        "independent_primary_matched_cal": _agg_scorecard(["ShARC_Blind", "TauBench_Blind"], "matched_noisy_cal"),
        "conditional_historical_clean_cal": _agg_scorecard(["ContractNLI", "ShARC_B", "TauBench_B"], "clean_cal"),
        "conditional_historical_matched_cal": _agg_scorecard(["ContractNLI", "ShARC_B", "TauBench_B"], "matched_noisy_cal"),
    }

    res = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 2),
            "n_seeds": N_SEEDS,
            "api_spend_rmb": 0.0,
            "lock_file": LOCK_JSON.name,
            "lock_file_sha256": lock_payload["lock_file_sha256"],
        },
        "scorecards": scorecards,
        "local_cf_verification": local_cf_summary,
        "domains": dom_results,
    }
    _write_outputs(res, lock_payload, csv_rows)
    print(f"\n[T1/T2 Done] Wrote {OUT_JSON.name}, {OUT_MD.name}, {OUT_CSV.name}, {TEX_T1.name}, {TEX_T2.name} in {res['meta']['elapsed_sec']:.1f}s")


def _write_outputs(res: Dict[str, Any], lock_payload: Dict[str, Any], csv_rows: List[List[Any]]) -> None:
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "domain", "role", "cal_mode", "prec_target", "cap", "real_prec_pct", "real_rec_pct", "tp", "fp", "fn",
            "u_s2_on", "u_branch_off", "u_sc_off_static", "u_sc_off_onpi", "u_covoi", "u_covoi_noguard", "u_cascade_dp",
            "du_on_minus_scoff", "ci95_lo", "ci95_hi", "emp_sign", "locked_pred_sign", "locked_pred_du_cal", "qblind_sign",
            "t2_exec_delta", "t2_replan_delta", "t2_guard_gain", "t2_covoi_minus_scoff",
        ])
        w.writerows(csv_rows)

    # Markdown report
    md = [
        "# T1 + T2: Proposition 5B Pre-Locked Prediction, Independent Cross-Domain Intervention & Self-Consistent Stage-2 OFF",
        "",
        f"- **Generated**: `{res['meta']['timestamp']}` | **Elapsed**: `{res['meta']['elapsed_sec']:.1f}s` | **Live API Spend**: `RMB 0.00`",
        f"- **Prediction Lock Verified**: `{LOCK_JSON.name}` locked at `{lock_payload['locked_utc']}` (SHA-256 `{res['meta']['lock_file_sha256'][:16]}...`) strictly BEFORE test runs.",
        "",
        "## 1. T1 Global Direction Prediction Scorecard (`Stage-2 ON - Self-Consistent OFF`)",
        "",
        "| Evaluation Regime | Domains | Cells | 3-Class Acc (95% CI) | Decisive-Only Acc (n) | Queue-Blind q=0 Acc | Always-POS Acc | Int. Cross MAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, sc in res["scorecards"].items():
        dec_s = f"{sc['decisive_sign_acc']*100:.1f}% ({sc['decisive_n']})" if sc["decisive_sign_acc"] is not None else "NA (0)"
        mae_s = f"{sc['interior_crossing_mae_pct']:.1f} pp" if sc["interior_crossing_mae_pct"] is not None else "NA (Out of [50,90])"
        md.append(
            f"| {k} | {', '.join(sc['domains'])} | {sc['n_cells']} | {sc['pred_3class_acc']*100:.1f}% {sc['pred_3class_ci95']} | "
            f"{dec_s} | {sc['qblind_3class_acc']*100:.1f}% | {sc['always_pos_3class_acc']*100:.1f}% | {mae_s} |"
        )
    md.extend(["", "## 2. T1 Paired Counterfactual Roll-Forward Local Verification", ""])
    md.append("| Domain | Role | Checkpoints | Local Sign Acc (95% CI) | TP/TN/FP/FN | Delta MAE | Corr r | Out-of-[0,1] Raw Thresh |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for dn, lc in res["local_cf_verification"].items():
        if not lc or lc.get("n_checkpoints", 0) == 0:
            continue
        cm = lc["confusion_2x2"]
        md.append(
            f"| {dn} | {res['domains'][dn]['role']} | {lc['n_checkpoints']} | {lc['local_sign_acc']*100:.1f}% {lc['local_sign_ci95']} | "
            f"{cm['TP']}/{cm['TN']}/{cm['FP']}/{cm['FN']} | {lc['local_delta_mae']:.3f} | {lc['local_corr_r']} | {lc['raw_threshold_oob_count']} |"
        )

    md.extend(["", "## 3. T2 Mechanism Attribution & Boundary Audit (`Clean-Cal`, Key Regimes `prec_50/70/90` x `2/2, 1/3, 1/5`)", ""])
    md.append("| Domain (Role) | Prec | Cap | ON | Branch-OFF | SC-OFF(Stat) | SC-OFF(Pi) | CoVoI | w/o Guard | Exec dU | Replan dU | Guard Gain | CoVoI-SCOFF |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for dn in ("ShARC_Blind", "TauBench_Blind", "ContractNLI", "ShARC_B", "TauBench_B", "ContractNLI_Blind", "MediQ", "MediQ_Blind"):
        dobj = res["domains"][dn]
        for pl in ("prec_50", "prec_70", "prec_90"):
            for cl in ("2/2", "1/3", "1/5"):
                c = dobj["cal_modes"]["clean_cal"]["grid"][pl][cl]
                m = c["methods"]
                md.append(
                    f"| {dn} ({dobj['role'][:5]}) | {c['realized_diag_prec_pct']:.0f}% | {cl} | "
                    f"{m['Stage-2 ON']['mean_utility']:.3f} | {m['Branch-only OFF']['mean_utility']:.3f} | "
                    f"{m['Self-Consistent OFF (Static)']['mean_utility']:.3f} | {m['Self-Consistent OFF (Online-Pi)']['mean_utility']:.3f} | "
                    f"{m['CoVoI']['mean_utility']:.3f} | {m['CoVoI w/o Guard']['mean_utility']:.3f} | "
                    f"{c['t2_exec_delta_boff_minus_on']:+.3f} | {c['t2_replan_delta_scoff_minus_boff']:+.3f} | "
                    f"{c['t2_guard_gain_covoi_minus_noguard']:+.3f} | {c['t2_covoi_minus_scoff']:+.3f} |"
                )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX T1 Prediction Verification Table
    tex1 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.4}{9.0}\selectfont",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\caption{\textbf{T1 Pre-Locked Proposition 5B Prediction Verification} (zero test leakage; calibration predictors SHA-256 locked prior to intervention execution; evaluated against exact Self-Consistent Stage-2 OFF). Primary independent entity-disjoint holdout comprises \texttt{ShARC\_Blind} and \texttt{TauBench\_Blind}; \texttt{ContractNLI} and \texttt{ShARC\_B/TauBench\_B} are conditional historical noise interventions.}",
        r"\label{tab:t1_prop5b_prediction}",
        r"\begin{tabular}{@{}ll|cccc|cc@{}}",
        r"\toprule",
        r"\textbf{Regime / Scope} & \textbf{Calibration} & \textbf{Pre-Locked 3-Class Acc} & \textbf{95\% Wilson CI} & \textbf{Queue-Blind $q{=}0$} & \textbf{Always-POS} & \textbf{Decisive Acc ($n$)} & \textbf{Cross MAE} \\",
        r"\midrule",
    ]
    for key, lbl1, lbl2 in (
        ("independent_primary_clean_cal", r"Independent Holdout (\texttt{ShARC\_B}, \texttt{Tau\_B})", "Clean-Cal"),
        ("independent_primary_matched_cal", r"Independent Holdout (\texttt{ShARC\_B}, \texttt{Tau\_B})", "Matched-Cal"),
        ("conditional_historical_clean_cal", r"Conditional Historical (\texttt{CNLI}, \texttt{ShARC}, \texttt{Tau})", "Clean-Cal"),
        ("conditional_historical_matched_cal", r"Conditional Historical (\texttt{CNLI}, \texttt{ShARC}, \texttt{Tau})", "Matched-Cal"),
    ):
        sc = res["scorecards"][key]
        dec_s = f"{sc['decisive_sign_acc']*100:.1f}\\% ({sc['decisive_n']})" if sc["decisive_sign_acc"] is not None else "NA"
        mae_s = f"{sc['interior_crossing_mae_pct']:.1f} pp" if sc["interior_crossing_mae_pct"] is not None else "NA"
        tex1.append(
            f"{lbl1} & {lbl2} & \\textbf{{{sc['pred_3class_acc']*100:.1f}\\%}} & [{sc['pred_3class_ci95'][0]*100:.1f}, {sc['pred_3class_ci95'][1]*100:.1f}]\\% & "
            f"{sc['qblind_3class_acc']*100:.1f}\\% & {sc['always_pos_3class_acc']*100:.1f}\\% & {dec_s} & {mae_s} \\\\"
        )
    tex1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    TEX_T1.write_text("\n".join(tex1) + "\n", encoding="utf-8")

    # LaTeX T2 Self-Consistent OFF Table (Key domains x prec_50 / prec_90 under Cap 2/2, 1/3, 1/5)
    tex2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\fontsize{7.2}{8.8}\selectfont",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{\textbf{T2 Self-Consistent Stage-2 OFF vs.\ Branch-Only OFF vs.\ CoVoI} (Clean-Cal $\to$ Noisy-Test; 10 paired seeds). Branch-Only OFF suppresses execution overrides only; Self-Consistent OFF reconstructs merged probabilities and Bellman DP without touching \texttt{post\_ovr\_conf}. Under severe congestion and noisy 50\% flags, CoVoI's Soft Guard substantially improves over Stage-2 ON and w/o Guard, while still exhibiting an honest negative gap vs.\ static OFF in extreme $1/5$ bottlenecks.}",
        r"\label{tab:t2_self_consistent_off}",
        r"\begin{tabular}{@{}ll|cccccc|cc@{}}",
        r"\toprule",
        r"\textbf{Domain} & \textbf{Prec / Cap} & \textbf{ON} & \textbf{Branch-OFF} & \textbf{SC-OFF (Stat)} & \textbf{SC-OFF (Pi)} & \textbf{CoVoI} & \textbf{w/o Guard} & \textbf{Replan $\Delta$} & \textbf{Guard Gain} \\",
        r"\midrule",
    ]
    for dn, dlbl in (("ShARC_Blind", r"\texttt{ShARC\_Blind}"), ("TauBench_Blind", r"\texttt{TauBench\_Blind}"), ("ContractNLI", r"\texttt{ContractNLI}")):
        for pl, plbl in (("prec_50", "50\\%"), ("prec_90", "90\\%")):
            for cl in ("2/2", "1/3", "1/5"):
                c = res["domains"][dn]["cal_modes"]["clean_cal"]["grid"][pl][cl]
                m = c["methods"]
                vals = [m[k]["mean_utility"] for k in ("Stage-2 ON", "Branch-only OFF", "Self-Consistent OFF (Static)", "Self-Consistent OFF (Online-Pi)", "CoVoI", "CoVoI w/o Guard")]
                bv = max(vals)
                fvals = [f"\\textbf{{{v:.3f}}}" if v >= bv - 5e-4 else f"{v:.3f}" for v in vals]
                tex2.append(
                    f"{dlbl} & {plbl} / {cl} & {' & '.join(fvals)} & {c['t2_replan_delta_scoff_minus_boff']:+.3f} & {c['t2_guard_gain_covoi_minus_noguard']:+.3f} \\\\"
                )
        tex2.append(r"\midrule")
    tex2[-1] = r"\bottomrule"
    tex2.extend([r"\end{tabular}", r"\end{table*}"])
    TEX_T2.write_text("\n".join(tex2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
