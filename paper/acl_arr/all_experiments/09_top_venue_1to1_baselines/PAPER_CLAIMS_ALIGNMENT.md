# Paper Claims & Related Work Alignment (Post Plan B Top-Venue 1:1 Upgrade)

## 1. Honest Citation & Implementation Ledger

All lightweight single-action heuristic proxy labels are permanently retired from paper claims and tables. Every Block-A baseline is strictly source-aligned:
- **`KL-PBD` / `KL-PBD+`** (Saketos et al., `arXiv:2610.15128`): Exact Algorithm 1 KL-LCB + delayed selective feedback + backward marginal cost DP (`+0.06..+0.17` Macro-4 sensitivity under exact periodic phase DP).
- **`ACL-2026-VoI (Best-of-3)`** (Dong et al., ACL 2026 `2026.acl-long.1987`): Unconditional (zero `obs_missing` gating) M=3 candidate question synthesis + exact Eqs. 3-5 `NetVoI` maximization (`{ACT, ASK}`), plus controlled `+Full-Defer+OwnDP` in Block B.
- **`IntentSim`** (Zhang & Choi, NAACL 2025 `2025.findings-naacl.306`): Unconditional $K\le 5$ latent intent distribution entropy $H(\text{intent})$ with threshold $\tau^*$ tuned strictly on `cal_probed` (`{ACT, ASK}`).
- **`L2D-Surrogate`** (Mozannar & Sontag, ICML 2020 `PMLR 119:7076-7087`): Bayes-consistent cost-sensitive surrogate cross-entropy $L_{\mathrm{CE}}^\alpha$ rejector trained on `cal_probed` legal Turn-1 features (`{ACT, DEFER}`), plus queue-aware diagnostic `L2D-Surrogate+Naor`.
- **`SC-Naor (5C)`** (Naor, 1969 static queue externality pricing + 5-call SC), **`Calibrated-Cascade`**, **`Joint-Greedy`**, **`Direct-ACT`**, and same-backbone **`Queue-Aware CoT`** across all 4 Blind Holdout domains.

## 2. Headline Numbers Across Strictly Same-Backbone Suites (`Main {2/2, 1/3}`)

- **Blind Setup B (`DS-v4.1-Flash -> Oracle`)**: `CoVoI = 3.189` vs `ACL-2026-VoI (1:1 Best-of-3) = -0.864`, `IntentSim = -0.870`, `L2D-Surrogate = -8.280` (`+Naor = 1.187`), `KL-PBD+ = 1.766`, `SC-Naor = 2.950`, `Cascade+OwnDP = 2.983`.
- **Blind Setup A (`Qwen3-8B -> DS-v4.1-Flash`)**: `CoVoI = 2.501` vs `ACL-2026-VoI (1:1 Best-of-3) = -2.873`, `IntentSim = -2.780`, `L2D-Surrogate = -8.121` (`+Naor = 1.403`), `KL-PBD+ = 1.845`, `Cascade+OwnDP = 2.022`.
- **Public-4 (`Qwen3-8B -> DS LLM Proxy`)**: `CoVoI = 2.689` vs `ACL-2026-VoI (1:1 Best-of-3) = -2.119`, `IntentSim = -2.652`, `L2D+Naor = 1.593`, `KL-PBD+ = 2.154`, `Cascade+OwnDP = 2.561`.

## 3. Ready-to-Paste ACL Section 4.2 Baseline Paragraph

> **Baselines.** We organize baselines into two strictly separated blocks under identical turn-1 observation budgets and same-backbone evaluation. **Block A (Native Top-Venue & Classical Baselines)** evaluates published decision rules without borrowing our Bellman pricing: `Direct-ACT`, `L2D-Surrogate` (Mozannar & Sontag, 2020; plus a queue-aware `L2D+Naor` ablation), `IntentSim` (Zhang & Choi, 2025; unconditional $K\le 5$ intent-entropy thresholding tuned on calibration data), `ACL-2026-VoI` (Dong et al., 2026; unconditional Best-of-3 candidate question selection via 1-step `NetVoI`), `KL-PBD` / `KL-PBD+` (Saketos et al., 2026; exact KL-LCB and marginal queue DP), `SC-Naor` (Naor, 1969), `Calibrated-Cascade`, `Joint-Greedy`, and live same-backbone `Queue-Aware CoT`. **Block B (Controlled DP Competitors)** equips multi-action competitors (`Cascade+OwnDP`, `Joint-Greedy+OwnDP`, `ACL-2026-VoI+Full-Defer+OwnDP`) with their own-policy Bellman DP to isolate `CoVoI`'s coupled two-stage lookahead.

## 4. Plan B API Spend Verification

```json
{
  "tokenrhythm": {
    "live_calls": 7485,
    "prompt_tokens": 5487277,
    "completion_tokens": 866190,
    "estimated_rmb": 17.9038
  },
  "siliconflow": {
    "live_calls": 15111,
    "prompt_tokens": 11047103,
    "completion_tokens": 1874084,
    "estimated_rmb": 3.3706
  }
}
```

## 5. Same-Backbone Blind Queue-Aware CoT Summary

- `Blind_Setup_B` (deepseek-v4.1-flash-1017): Queue-CoT `2.892` vs Matched-Seed `CoVoI` `3.418` (`Delta = +0.526`), S1/S2 Parse = `99.97% / 99.92%`.
- `Blind_Setup_A` (Qwen/Qwen3-8B): Queue-CoT `0.554` vs Matched-Seed `CoVoI` `2.451` (`Delta = +1.897`), S1/S2 Parse = `99.97% / 100.0%`.
