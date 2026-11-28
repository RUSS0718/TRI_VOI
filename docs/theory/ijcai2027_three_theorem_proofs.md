# Mathematical Specification and Full Proofs: IJCAI 2027 `Tri-VoI-MDP` Theoretical Package (Theorems 1–4 & Propositions 5–5B)

> **Tracking:** [`RUSS0718/TRI_VOI#8`](https://github.com/RUSS0718/TRI_VOI/issues/8), [`#15`](https://github.com/RUSS0718/TRI_VOI/issues/15), [`#29`](https://github.com/RUSS0718/TRI_VOI/issues/29), [`#30`](https://github.com/RUSS0718/TRI_VOI/issues/30)  
> **Scope:** Complete mathematical statements and proofs for the Appendix of the IJCAI 2027 **`Tri-VoI-MDP`** manuscript, paired with `¥0` offline numerical verification in [`verify_theory_package.py`](../../verify_theory_package.py). Theorems 1–3 characterize the myopic threshold predecessor (`Tri-VoI-L2D`) and Foster-Lyapunov capacity-region existence inside $\Pi_{\text{acc}}$; **Theorem 4** derives the finite-horizon periodic-drain Bellman shadow-pricing framework of primary method **`Tri-VoI-MDP`**; **Proposition 5** gives the exact one-step fixed-state EVOI regret decomposition across matched `2C-Self` controllers; **Proposition 5B** derives the congestion-dependent precision threshold explaining Stage-2 override misdiagnosis reversals under multi-step queue starvation.

---

## Notation and Standing Assumptions

At decision step $t$, the **Requester** submits a ticket $x_t$ and the **Specialist** pool (for clarity in single-pool analysis, one server with capacity $C_m$, service rate $\mu = C_m / \Delta_{\text{drain}}$, queue backlog $Q_t \in \mathbb{Z}_{\ge 0}$, marginal linear waiting penalty $\gamma > 0$, deferral fee $c_{\text{defer}} \ge 0$, and clarification cost $c_{\text{ask}} > 0$) has true reliability $p_e \in (0,1)$ and estimate $\hat{p}_e \in (0,1)$. Payoffs are $R_+ > R_-$ with reward span $\Delta R := R_+ - R_- > 0$.

For any observable diagnostic state $s = (\text{obs\_missing}, \text{obs\_pot\_ovr}, \text{unanimous})$:
- $U_{\text{act}} := \hat{p}_{\text{act}} R_+ + (1 - \hat{p}_{\text{act}}) R_-$.
- $U_{\text{clear}} := \hat{p}_{\text{post\_clear}} R_+ + (1 - \hat{p}_{\text{post\_clear}}) R_-$, $U_{\text{ovr}} := \hat{p}_{\text{post\_ovr}} R_+ + (1 - \hat{p}_{\text{post\_ovr}}) R_-$.
- Under linear congestion cost $C_{\text{cong}}(Q) = \gamma Q$, $U_{\text{defer}}(Q) := \hat{p}_e R_+ + (1 - \hat{p}_e) R_- - c_{\text{defer}} - \gamma Q = U_{\text{defer}}(0) - \gamma Q$. *(Remark on Gated Naor Externality: In the controller implementation, queued deferral replaces $Q$ with $Q_{\text{eff}}(Q) = Q + \hat{\rho}(Q+1)\mathbf{1}\{Q \ge C_m \lor \hat{\rho} \ge 0.6\}$, which introduces a single step discontinuity at $Q = C_m$ when $\hat{\rho} < 0.6$ and omits the sub-capacity cross-ticket shadow price when $Q < C_m$. Removing the indicator gate yields a smooth linear-in-$Q$ effective slope $(1 + \hat{\rho})\gamma$ for every $Q \ge 0$.)*
- Following an `ASK` action, outcomes follow the exact three-way probability partition $\pi = (p_{\text{res}}, p_{\text{ovr\_after}}, p_{\text{no}})$ with $p_{\text{res}} + p_{\text{ovr\_after}} + p_{\text{no}} = 1$, $p_{\text{res}}, p_{\text{ovr\_after}}, p_{\text{no}} \ge 0$, corresponding to: (i) missing field revealed and no override applies (`clear`), (ii) missing field revealed and specialist override is confirmed (`ovr_after`), and (iii) no useful clarification obtained (`no_info`).

The two-stage Bellman expected utility of `ASK` and its Expected Value of Information (`EVOI`) over the no-ask baseline are:
$$U_{\text{ASK}}(Q) := p_{\text{res}} \max\{U_{\text{clear}}, U_{\text{defer}}(Q)\} + p_{\text{ovr\_after}} \max\{U_{\text{ovr}}, U_{\text{defer}}(Q)\} + p_{\text{no}} \max\{U_{\text{act}}, U_{\text{defer}}(Q)\} - c_{\text{ask}},$$
$$\text{EVOI}(\text{ASK}; Q) := U_{\text{ASK}}(Q) - \max\{U_{\text{act}}, U_{\text{defer}}(Q)\}.$$

---

## Theorem 1 (General 3-Outcome Three-Regime Piecewise Queue-Relief)

### Statement
Under linear queue cost $C_{\text{cong}}(Q) = \gamma Q$ (or smoothed Naor externality $(1+\hat{\rho})\gamma Q$), suppose the standard ordering $U_{\text{ovr}} < U_{\text{act}} < U_{\text{clear}}$ holds (confirmation of an override degrades AI accuracy below pre-ASK accuracy, whereas resolving a missing user field improves AI accuracy above pre-ASK accuracy). Define the two queue regime boundaries:
$$Q_1^* := \frac{U_{\text{defer}}(0) - U_{\text{act}}}{\gamma}, \qquad Q_2^* := \frac{U_{\text{defer}}(0) - U_{\text{ovr}}}{\gamma},$$
so that $Q_1^* < Q_2^*$. Assume $Q$ is treated on $\mathbb{R}_{\ge 0}$ and further suppose $U_{\text{defer}}(Q) \le U_{\text{clear}}$ on the working region (or more generally, let $Q_0^* := (U_{\text{defer}}(0) - U_{\text{clear}})/\gamma < Q_1^*$; on $Q \in (Q_0^*, \infty)$ the resolved branch chooses `ACT`). Then $\text{EVOI}(\text{ASK}; Q)$ is continuous and piecewise linear in $Q$ across three regimes:
1. **Regime I ($Q_0^* < Q < Q_1^*$, `DEFER`-dominated baseline):**
   $$\frac{\partial\,\text{EVOI}(\text{ASK}; Q)}{\partial Q} = +p_{\text{res}}\,\gamma > 0, \qquad \frac{\partial\,\text{EVOI}(\text{ASK}; Q)}{\partial \hat{p}_e} = -p_{\text{res}}\,\Delta R < 0.$$
   Thus `ASK` acts as a **queue-relief valve** whose value increases strictly with Specialist backlog $Q$ and decreases with Specialist reliability $\hat{p}_e$.
2. **Regime II ($Q_1^* < Q < Q_2^*$, Inversion Regime):**
   $$\frac{\partial\,\text{EVOI}(\text{ASK}; Q)}{\partial Q} = -p_{\text{ovr\_after}}\,\gamma \le 0,$$
   strictly negative whenever $p_{\text{ovr\_after}} > 0$, and recovering $-(1 - p_{\text{res}})\gamma$ in the frictionless special case $p_{\text{no}} = 0$.
3. **Regime III ($Q > Q_2^*$, Saturation Regime):**
   $$\frac{\partial\,\text{EVOI}(\text{ASK}; Q)}{\partial Q} = 0.$$

### Proof
Since $U_{\text{defer}}(Q) = U_{\text{defer}}(0) - \gamma Q$ is strictly decreasing in $Q$ with slope $-\gamma$:
- $U_{\text{defer}}(Q) > U_{\text{clear}} \iff Q < Q_0^*$,
- $U_{\text{defer}}(Q) > U_{\text{act}} \iff Q < Q_1^*$,
- $U_{\text{defer}}(Q) > U_{\text{ovr}} \iff Q < Q_2^*$.
Since $U_{\text{ovr}} < U_{\text{act}} < U_{\text{clear}}$, we have $Q_0^* < Q_1^* < Q_2^*$. Note that the third term $p_{\text{no}} \max\{U_{\text{act}}, U_{\text{defer}}(Q)\}$ matches the baseline $\max\{U_{\text{act}}, U_{\text{defer}}(Q)\}$, so subtracting the baseline yields the identity:
$$\text{EVOI}(\text{ASK}; Q) = p_{\text{res}}\max\{U_{\text{clear}}, U_{\text{defer}}(Q)\} + p_{\text{ovr\_after}}\max\{U_{\text{ovr}}, U_{\text{defer}}(Q)\} - (1 - p_{\text{no}})\max\{U_{\text{act}}, U_{\text{defer}}(Q)\} - c_{\text{ask}},$$
using $1 - p_{\text{no}} = p_{\text{res}} + p_{\text{ovr\_after}}$. Evaluating on each open interval:

1. **Regime I ($Q_0^* < Q < Q_1^*$):** Here $U_{\text{ovr}} < U_{\text{act}} < U_{\text{defer}}(Q) < U_{\text{clear}}$. Substituting the maxima gives:
   $$\text{EVOI}(\text{ASK}; Q) = p_{\text{res}} U_{\text{clear}} + p_{\text{ovr\_after}} U_{\text{defer}}(Q) - (p_{\text{res}} + p_{\text{ovr\_after}}) U_{\text{defer}}(Q) - c_{\text{ask}} = p_{\text{res}}\bigl(U_{\text{clear}} - U_{\text{defer}}(Q)\bigr) - c_{\text{ask}}.$$
   Differentiating with respect to $Q$ and $\hat{p}_e$ (noting $U_{\text{defer}}(Q) = \hat{p}_e R_+ + (1-\hat{p}_e)R_- - c_{\text{defer}} - \gamma Q = R_- + \hat{p}_e\Delta R - c_{\text{defer}} - \gamma Q$) yields:
   $$\frac{\partial\,\text{EVOI}}{\partial Q} = -p_{\text{res}} \frac{\partial U_{\text{defer}}}{\partial Q} = +p_{\text{res}}\gamma > 0, \qquad \frac{\partial\,\text{EVOI}}{\partial \hat{p}_e} = -p_{\text{res}}\Delta R < 0.$$
   (Notice that friction $p_{\text{no}}$ cancels out of the no-info branch and scales the Regime-I slope through $p_{\text{res}}$.)

2. **Regime II ($Q_1^* < Q < Q_2^*$):** Here $U_{\text{ovr}} < U_{\text{defer}}(Q) < U_{\text{act}} < U_{\text{clear}}$. Thus the baseline switches to $U_{\text{act}}$, the `clear` branch stays at $U_{\text{clear}}$, and the `ovr_after` branch still defers at $U_{\text{defer}}(Q)$:
   $$\text{EVOI}(\text{ASK}; Q) = p_{\text{res}} U_{\text{clear}} + p_{\text{ovr\_after}} U_{\text{defer}}(Q) - (p_{\text{res}} + p_{\text{ovr\_after}}) U_{\text{act}} - c_{\text{ask}}.$$
   Differentiating with respect to $Q$ gives:
   $$\frac{\partial\,\text{EVOI}}{\partial Q} = p_{\text{ovr\_after}} \frac{\partial U_{\text{defer}}}{\partial Q} = -p_{\text{ovr\_after}}\gamma.$$
   When $p_{\text{no}} = 0$, $p_{\text{ovr\_after}} = 1 - p_{\text{res}}$, recovering $-(1 - p_{\text{res}})\gamma$.

3. **Regime III ($Q > Q_2^*$):** Here $U_{\text{defer}}(Q) < U_{\text{ovr}} < U_{\text{act}} < U_{\text{clear}}$, so every post-ASK branch and the baseline select direct execution (`ACT`), eliminating dependence on $Q$:
   $$\text{EVOI}(\text{ASK}; Q) = p_{\text{res}} U_{\text{clear}} + p_{\text{ovr\_after}} U_{\text{ovr}} - (p_{\text{res}} + p_{\text{ovr\_after}}) U_{\text{act}} - c_{\text{ask}}, \qquad \frac{\partial\,\text{EVOI}}{\partial Q} = 0.$$
Continuity at $Q_1^*$ and $Q_2^*$ follows immediately from continuity of $\max(\cdot,\cdot)$. $\blacksquare$

---

### Corollary 1 (Unclarified Rework Boundary Shift on the Full Domain $Q \ge 0$)
Consider the unclarified-ticket rework setting where deferring an unclarified underspecified ticket incurs an expected rework probability $p_{\text{rework}} = p_{\text{res}} + p_{\text{ovr\_after}} > 0$, extra round-trip cost $c_{\text{ask}} > 0$, and capped specialist reliability $\tilde{p}_e^{\text{rw}} = \min(\hat{p}_e, p_{\text{cap}}) \le \hat{p}_e$ (with $p_{\text{cap}} = 0.55$ in Stage 5f). Pre-ASK deferral utility becomes:
$$U_{\text{defer}}^{\text{rework}}(Q) = (1 - p_{\text{rework}})U_{\text{defer}}(Q) + p_{\text{rework}}\Bigl(R_- + \tilde{p}_e^{\text{rw}}\Delta R - c_{\text{defer}} - c_{\text{ask}} - \gamma Q\Bigr) = U_{\text{defer}}(Q) - \Delta_{\text{rw}},$$
where $\Delta_{\text{rw}} := p_{\text{rework}}\bigl[(\hat{p}_e - \tilde{p}_e^{\text{rw}})\Delta R + c_{\text{ask}}\bigr] > 0$, while **clarified** Stage-2 post-ASK deferral utility on the `clear` and `ovr_after` branches remains $U_{\text{defer}}(Q)$ (and the unclarified `no_info` branch uses $U_{\text{defer}}^{\text{rework}}(Q)$). Then for all $Q \ge 0$:
1. The Regime I $\leftrightarrow$ II boundary shifts strictly left: $Q_1^{*,\text{rework}} = Q_1^* - \frac{\Delta_{\text{rw}}}{\gamma} < Q_1^*$.
2. The Regime II $\leftrightarrow$ III boundary $Q_2^*$ is invariant on the clarified post-ASK `ovr_after` branch (`DEFER` is chosen iff $Q < Q_2^*$).
3. Define $\Delta\text{EVOI}_{\text{rw}}(Q) := \text{EVOI}^{\text{rework}}(\text{ASK}; Q) - \text{EVOI}(\text{ASK}; Q)$. Across the entire non-negative queue domain $Q \ge 0$ (regardless of the sign of $Q_1^{*,\text{rework}}$), $\Delta\text{EVOI}_{\text{rw}}(Q)$ admits the exact three-piece closed form:
   $$\Delta\text{EVOI}_{\text{rw}}(Q) = (1 - p_{\text{no}})\Bigl[\max\{U_{\text{act}}, U_{\text{defer}}(Q)\} - \max\{U_{\text{act}}, U_{\text{defer}}^{\text{rework}}(Q)\}\Bigr] = \begin{cases} (1 - p_{\text{no}})\,\Delta_{\text{rw}} > 0, & 0 \le Q \le Q_1^{*,\text{rework}}\;\text{(non-empty iff } Q_1^{*,\text{rework}} \ge 0\text{)}, \\ (1 - p_{\text{no}})\bigl(U_{\text{defer}}(Q) - U_{\text{act}}\bigr) = (1 - p_{\text{no}})\gamma(Q_1^* - Q) > 0, & \max(0, Q_1^{*,\text{rework}}) < Q < Q_1^*, \\ 0, & Q \ge Q_1^*. \end{cases}$$
   In particular, even when heavy rework penalty yields $Q_1^{*,\text{rework}} < 0$ (making the first piece empty on $\mathbb{R}_{\ge 0}$, as in our calibrated `v1-Clean` parameter point $Q_1^{*,\text{rework}} = -1.047 < 0 < Q_1^* = 5.324$), the middle piece $[0, Q_1^*)$ remains strictly non-empty whenever $Q_1^* > 0$, strictly increasing $\text{EVOI}(\text{ASK}; Q)$ and expanding the `ASK` trigger region at $Q = 0$ and throughout $Q \in [0, Q_1^*)$.

#### Proof
Subtracting $U_{\text{defer}}^{\text{rework}}(Q)$ from $U_{\text{defer}}(Q)$ yields $\Delta_{\text{rw}} = p_{\text{rework}}[(\hat{p}_e - \tilde{p}_e^{\text{rw}})\Delta R + c_{\text{ask}}] > 0$, and $U_{\text{defer}}^{\text{rework}}(Q) = U_{\text{act}} \iff Q = Q_1^* - \Delta_{\text{rw}}/\gamma =: Q_1^{*,\text{rework}} < Q_1^*$. On the clarified `clear` and `ovr_after` branches inside `ASK`, post-ASK deferral remains $U_{\text{defer}}(Q)$, so their contributions cancel identically in $U_{\text{ASK}}^{\text{rework}}(Q) - U_{\text{ASK}}(Q)$ for every $Q \ge 0$, leaving:
$$U_{\text{ASK}}^{\text{rework}}(Q) - U_{\text{ASK}}(Q) = p_{\text{no}}\Bigl[\max\{U_{\text{act}}, U_{\text{defer}}^{\text{rework}}(Q)\} - \max\{U_{\text{act}}, U_{\text{defer}}(Q)\}\Bigr],$$
while the pre-ASK baseline change is $\max\{U_{\text{act}}, U_{\text{defer}}^{\text{rework}}(Q)\} - \max\{U_{\text{act}}, U_{\text{defer}}(Q)\}$. Subtracting baseline change from $U_{\text{ASK}}$ change gives the global identity:
$$\Delta\text{EVOI}_{\text{rw}}(Q) = (1 - p_{\text{no}})\Bigl[\max\{U_{\text{act}}, U_{\text{defer}}(Q)\} - \max\{U_{\text{act}}, U_{\text{defer}}^{\text{rework}}(Q)\}\Bigr].$$
Now evaluate the two maxima across all $Q \ge 0$ using $U_{\text{defer}}^{\text{rework}}(Q) = U_{\text{defer}}(Q) - \Delta_{\text{rw}} < U_{\text{defer}}(Q)$:
- On $0 \le Q \le Q_1^{*,\text{rework}}$ (if $Q_1^{*,\text{rework}} \ge 0$): $U_{\text{act}} \le U_{\text{defer}}^{\text{rework}}(Q) < U_{\text{defer}}(Q)$, so the bracket equals $U_{\text{defer}}(Q) - U_{\text{defer}}^{\text{rework}}(Q) = \Delta_{\text{rw}} > 0$.
- On $\max(0, Q_1^{*,\text{rework}}) < Q < Q_1^*$ (non-empty whenever $Q_1^* > 0$): $U_{\text{defer}}^{\text{rework}}(Q) < U_{\text{act}} < U_{\text{defer}}(Q)$, so the bracket equals $U_{\text{defer}}(Q) - U_{\text{act}} = \gamma(Q_1^* - Q) > 0$. Notice that here $U_{\text{defer}}^{\text{rework}}$ has already switched to `ACT`, while the standard baseline is still on `DEFER`, so EVOI still gains $(1-p_{\text{no}})\gamma(Q_1^*-Q) > 0$ even when $Q_1^{*,\text{rework}} < 0$.
- On $Q \ge Q_1^*$: $U_{\text{defer}}^{\text{rework}}(Q) < U_{\text{defer}}(Q) \le U_{\text{act}}$, so both maxima equal $U_{\text{act}}$ and $\Delta\text{EVOI}_{\text{rw}}(Q) = 0$. $\blacksquare$

---

## Theorem 2 (Single-Step Fixed-State Miscalibration Sensitivity Upper Bound & Empirical Bayes Corollary)

### Statement
Fix queue state $Q$, diagnostic bucket $b = (\text{obs\_missing}, \text{obs\_pot\_ovr})$ (for coarse 2-Call `Tri-VoI-MDP`) or $b = (\text{obs\_missing}, \text{obs\_pot\_ovr}, \text{unanimous})$ (for fine `Tri-VoI-L2D`, held fixed; bucket-assignment error from imperfect diagnosis induces an additional bucket-mixing bias noted below), true specialist reliability $p_e$, and tracker estimate $\hat{p}_e$. Let $U_{\text{defer}} := U_{\text{defer}}(Q; p_e)$ and $\widehat{U}_{\text{defer}} := U_{\text{defer}}(Q; \hat{p}_e)$. Suppose true parameters $(p, \pi, p_e)$ and estimates $(\hat{p}, \hat{\pi}, \hat{p}_e)$ satisfy:
$$\max_{a \in \{\text{act}, \text{clear}, \text{ovr}, \text{no\_info}\}} |\hat{p}_a - p_a| \le \epsilon_p, \qquad \|\hat{\pi} - \pi\|_1 = \sum_{k=1}^3 |\hat{\pi}_k - \pi_k| \le \epsilon_\pi, \qquad |\hat{p}_e - p_e| \le \epsilon_e.$$
Let $a^* \in \arg\max_{a \in \{\text{ACT}, \text{ASK}, \text{DEFER}\}} U(a)$ be the true-parameter optimal two-stage policy and $\hat{a} \in \arg\max_{a \in \{\text{ACT}, \text{ASK}, \text{DEFER}\}} \hat{U}(a)$ be the implemented calibrated policy whose Stage-2 choice on outcome $k \in \{\text{clear}, \text{ovr}, \text{no\_info}\}$ (identifying $\text{no\_info}$ with calibrated post-unrevealed execution $\hat{p}_{\text{no\_info}}$ in `Tri-VoI-MDP`) executes `ACT` iff $\hat{U}_k \ge \widehat{U}_{\text{defer}}$, attaining true expected utility $U_{\text{exec}}(\hat{a})$. Define $M_k := \max\{U_k, U_{\text{defer}}\}$, $\widehat{M}_k := \max\{\hat{U}_k, \widehat{U}_{\text{defer}}\}$, $\text{Span}(Q) := \max_k M_k - \min_k M_k$, and $\text{Span}_{\text{exec}}(Q) := \max_k U_{\text{exec},k} - \min_k U_{\text{exec},k}$. Then the single-step suboptimality gap satisfies:
$$U(a^*) - U_{\text{exec}}(\hat{a}) \le 2\,\Delta R\,(\epsilon_p + \epsilon_e) + \frac{\text{Span}(Q) + \text{Span}_{\text{exec}}(Q)}{2}\,\epsilon_\pi \le \Delta R\,(2\,\epsilon_p + 2\,\epsilon_e + \epsilon_\pi),$$
where the last inequality holds whenever $U_{\text{defer}}, U_{\text{exec},k} \in [R_- - c_{\text{defer}}, R_+]$ or $\text{Span}, \text{Span}_{\text{exec}} \le \Delta R$.

### Proof
For $a \in \{\text{act}, \text{clear}, \text{ovr}\}$, $|\hat{U}_a - U_a| \le \Delta R\,\epsilon_p$, and $|\widehat{U}_{\text{defer}} - U_{\text{defer}}| \le \Delta R\,\epsilon_e$. By 1-Lipschitzness of $\max(\cdot,\cdot)$, $|\widehat{M}_k - M_k| \le \max\{|\hat{U}_k - U_k|, |\widehat{U}_{\text{defer}} - U_{\text{defer}}|\} \le \Delta R\max\{\epsilon_p, \epsilon_e\} \le \Delta R(\epsilon_p + \epsilon_e)$ for every $k$.

1. **Exact 4-case one-sided bound on Stage-2 execution gap $\widehat{M}_k - U_{\text{exec},k}$:** Under implemented Stage-2 branching, $U_{\text{exec},k} = U_k$ if $\hat{U}_k \ge \widehat{U}_{\text{defer}}$, and $U_{\text{exec},k} = U_{\text{defer}}$ if $\hat{U}_k < \widehat{U}_{\text{defer}}$. Checking all 4 sign combinations of $(\text{true Stage-2} \times \text{estimated Stage-2})$:
   - Case 1 ($\hat{U}_k \ge \widehat{U}_{\text{defer}},\, U_k \ge U_{\text{defer}}$): $\widehat{M}_k - U_{\text{exec},k} = \hat{U}_k - U_k \le \Delta R\,\epsilon_p \le \Delta R(\epsilon_p + \epsilon_e)$.
   - Case 2 ($\hat{U}_k < \widehat{U}_{\text{defer}},\, U_k < U_{\text{defer}}$): $\widehat{M}_k - U_{\text{exec},k} = \widehat{U}_{\text{defer}} - U_{\text{defer}} \le \Delta R\,\epsilon_e \le \Delta R(\epsilon_p + \epsilon_e)$.
   - Case 3 ($\hat{U}_k \ge \widehat{U}_{\text{defer}}$ so `ACT` is executed, yet $U_k < U_{\text{defer}}$): $\widehat{M}_k - U_{\text{exec},k} = \hat{U}_k - U_k \le \Delta R\,\epsilon_p \le \Delta R(\epsilon_p + \epsilon_e)$ (even though the decision switched!).
   - Case 4 ($\hat{U}_k < \widehat{U}_{\text{defer}}$ so `DEFER` is executed, yet $U_k \ge U_{\text{defer}}$): $\widehat{M}_k - U_{\text{exec},k} = \widehat{U}_{\text{defer}} - U_{\text{defer}} \le \Delta R\,\epsilon_e \le \Delta R(\epsilon_p + \epsilon_e)$.
   In ALL 4 cases, $\widehat{M}_k - U_{\text{exec},k} \le \Delta R(\epsilon_p + \epsilon_e)$ (without incurring a double penalty!).

2. **Upper-bounding $U(a^*) - \hat{U}(a^*)$:** Let $\bar{M} := \frac{1}{2}(\max_k M_k + \min_k M_k)$. Since $\sum_k (\pi_k - \hat{\pi}_k) = 0$:
   - For $a^* = \text{ACT}$: $U(\text{ACT}) - \hat{U}(\text{ACT}) \le \Delta R\,\epsilon_p$.
   - For $a^* = \text{DEFER}$: $U(\text{DEFER}) - \hat{U}(\text{DEFER}) \le \Delta R\,\epsilon_e$.
   - For $a^* = \text{ASK}$:
     $$U(\text{ASK}) - \hat{U}(\text{ASK}) = \sum_k \hat{\pi}_k(M_k - \widehat{M}_k) + \sum_k (\pi_k - \hat{\pi}_k)(M_k - \bar{M}) \le \Delta R(\epsilon_p + \epsilon_e) + \frac{\text{Span}(Q)}{2}\epsilon_\pi.$$

3. **Upper-bounding $\hat{U}(\hat{a}) - U_{\text{exec}}(\hat{a})$:** Let $\bar{M}_{\text{exec}} := \frac{1}{2}(\max_k U_{\text{exec},k} + \min_k U_{\text{exec},k})$.
   - For $\hat{a} = \text{ACT}$: $\hat{U}(\text{ACT}) - U(\text{ACT}) \le \Delta R\,\epsilon_p$.
   - For $\hat{a} = \text{DEFER}$: $\hat{U}(\text{DEFER}) - U(\text{DEFER}) \le \Delta R\,\epsilon_e$.
   - For $\hat{a} = \text{ASK}$:
     $$\hat{U}(\text{ASK}) - U_{\text{exec}}(\text{ASK}) = \sum_k \hat{\pi}_k(\widehat{M}_k - U_{\text{exec},k}) + \sum_k (\hat{\pi}_k - \pi_k)(U_{\text{exec},k} - \bar{M}_{\text{exec}}) \le \Delta R(\epsilon_p + \epsilon_e) + \frac{\text{Span}_{\text{exec}}(Q)}{2}\epsilon_\pi,$$
     using Step 1 on every branch $k$.

4. **Combining via $\hat{U}(a^*) - \hat{U}(\hat{a}) \le 0$:**
   $$U(a^*) - U_{\text{exec}}(\hat{a}) = \bigl(U(a^*) - \hat{U}(a^*)\bigr) + \bigl(\hat{U}(a^*) - \hat{U}(\hat{a})\bigr) + \bigl(\hat{U}(\hat{a}) - U_{\text{exec}}(\hat{a})\bigr) \le 2\,\Delta R\,(\epsilon_p + \epsilon_e) + \frac{\text{Span}(Q) + \text{Span}_{\text{exec}}(Q)}{2}\,\epsilon_\pi.$$
   *(Scope Note: This is a single-step, fixed-queue, fixed-bucket bound. Multi-step cross-ticket queue drift amplification and bucket-assignment misdiagnosis errors—such as `Qwen3-8B` mixing `Q2` into `Q1`—are not absorbed into $(\epsilon_p, \epsilon_\pi)$ and constitute empirical boundary conditions.)* $\blacksquare$

### Corollary 2 (Finite-Sample Empirical Bayes Scaling)
Consider a held-out calibration bucket $b$ containing $n_b \ge 1$ i.i.d. samples, estimated with Dirichlet/Beta shrinkage prior strength $k > 0$ toward prior mean $\mu_0$ (as in `HeldOutCalibrator`). With probability at least $1 - \delta$ ($\delta \in (0,1)$):
$$\epsilon_p(n_b, k),\, \epsilon_\pi(n_b, k) = O\!\left(\sqrt{\frac{\log(1/\delta)}{n_b}} + \frac{k}{n_b + k}\right).$$

#### Proof
For a scalar binomial proportion $\hat{p}_{\text{EB}} = \frac{\sum_{i=1}^{n_b} Z_i + k\mu_0}{n_b + k}$ with $Z_i \in \{0,1\}$ and true mean $p = \mathbb{E}[Z_i]$:
$$|\hat{p}_{\text{EB}} - p| \le \frac{n_b}{n_b + k}\left|\frac{1}{n_b}\sum_{i=1}^{n_b} Z_i - p\right| + \frac{k}{n_b + k}|\mu_0 - p|.$$
By Hoeffding's inequality, $\left|\frac{1}{n_b}\sum_{i=1}^{n_b} Z_i - p\right| \le \sqrt{\frac{\log(2/\delta)}{2n_b}}$ with probability at least $1 - \delta$, while $|\mu_0 - p| \le 1$. Applying a union bound across the 3 multinomial coordinates of $\hat{\pi}$ (each with $|\mu_{0,j} - \pi_j| \le 1$, $\sum |\mu_{0,j} - \pi_j| \le 2$) gives $\|\hat{\pi}_{\text{EB}} - \pi\|_1 \le 3\sqrt{\frac{\log(6/\delta)}{2n_b}} + \frac{2k}{n_b + k}$. Together, both errors scale as $O\bigl(\sqrt{\log(1/\delta)/n_b} + k/(n_b+k)\bigr)$. This explains three key phenomena: (i) `GLM-4.5-Air` variance under small calibration buckets ($n_{\text{cal}}=60 \implies n_b \approx 7\text{--}15$), (ii) why coarse 2-Call bucketing (`b = (obs_missing, obs_pot_ovr)` in `Tri-VoI-MDP`) roughly doubles effective bucket size $n_b$ while cutting LLM probe tokens by $54\%\text{--}58\%$, reducing finite-sample variance when diagnostic flags are informative, and (iii) `Qwen3-8B` diagnostic floor (low Missing-F1 violates the fixed-bucket assumption by mixing `Q2` and `Q1`). $\blacksquare$

---

## Theorem 3 (Accuracy-Constrained Throughput Stability Existence & Non-Zero `ASK` Response Latency)

### Part A — Existence of Accuracy-Constrained Capacity-Region Expansion Inside $\Pi_{\text{acc}}$

#### Statement
Consider a discrete-time ticket stream arriving at rate $\lambda_{\text{tot}} > 0$ per slot under the following **Standing Conditional Independence Assumption**: at each slot $t$, the arrival batch size $A_t^{\text{tot}}$, the realized ticket types/clarification resolutions, and the Specialist service completions $S_t$ are mutually independent of the queue history $\mathcal{F}_t = \sigma(Q_0, A_s^{\text{tot}}, S_s : s < t)$ (and hence conditionally independent of $Q_t = q$), with stationary finite first and second moments ($\mathbb{E}[A_t^{\text{tot}}] = \lambda_{\text{tot}}$, $\mathbb{E}[(A_t^{\text{tot}})^2] < \infty$, $\mu := \mathbb{E}[S_t] > 0$, $\mathbb{E}[S_t^2] < \infty$). Tickets belong to:
- AI-solvable clear (`Q1`, share $1 - \alpha_{\text{spec}} - \alpha_{\text{epist}}$),
- Requester-underspecified (`Q2` and `Q4`, share $\alpha_{\text{spec}}$), of which a fraction $\bar{p}_{\text{res}} \in (0,1]$ resolves to `ACT` after `ASK` and $(1 - \bar{p}_{\text{res}})$ still requires Specialist `DEFER`,
- Unconditional Specialist-only (`Q3`, share $\alpha_{\text{epist}}$).

Under queue evolution $Q_{t+1} = \max\{0, Q_t + A_t^{\text{defer}} - S_t\}$, compare stationary routing rules inside the idealized **accuracy-preserving class $\Pi_{\text{acc}}$** that must defer every unresolvable Specialist-only or unclarified-underspecified ticket rather than falling back to low-accuracy `ACT`:
1. **Binary `{ACT, DEFER}` Existence Bound in $\Pi_{\text{acc}}$:** Every policy in $\Pi_{\text{acc}}$ without an `ASK` channel must defer expected rate $\lambda_{\text{base}}^{\text{defer}} = \lambda_{\text{tot}}(\alpha_{\text{spec}} + \alpha_{\text{epist}})$, so positive recurrence in $\Pi_{\text{acc}}$ is impossible unless $\lambda_{\text{tot}} < \lambda_{\text{base}}^* := \frac{\mu}{\alpha_{\text{spec}} + \alpha_{\text{epist}}}$.
2. **Ternary `{ACT, ASK, DEFER}` Stability Existence in $\Pi_{\text{acc}}$:** Clarifying `Q2`/`Q4` resolves share $\bar{p}_{\text{res}}\alpha_{\text{spec}}$ via `ASK -> ACT`, yielding a stationary $\Pi_{\text{acc}}$ policy whose induced Specialist arrival stream $A_t^{\text{defer}}$ is conditionally independent of $Q_t$ with mean:
   $$\lambda_{\text{Tri}}^{\text{defer}} = \lambda_{\text{tot}}\bigl(\alpha_{\text{epist}} + (1 - \bar{p}_{\text{res}})\alpha_{\text{spec}}\bigr) < \lambda_{\text{base}}^{\text{defer}},$$
   expanding the $\Pi_{\text{acc}}$ stability ceiling to $\lambda_{\text{Tri}}^* := \frac{\mu}{\alpha_{\text{epist}} + (1 - \bar{p}_{\text{res}})\alpha_{\text{spec}}} > \lambda_{\text{base}}^*$. Whenever $\lambda_{\text{Tri}}^{\text{defer}} < \mu$, quadratic Lyapunov function $V(Q) = \frac{1}{2}Q^2$ establishes positive recurrence with drift gap $\varepsilon := \mu - \lambda_{\text{Tri}}^{\text{defer}} > 0$ and steady-state mean-queue bound:
   $$\limsup_{T \to \infty} \frac{1}{T}\sum_{t=0}^{T-1} \mathbb{E}[Q_t] \le \frac{B}{\varepsilon}, \qquad B := \frac{1}{2}\mathbb{E}\bigl[(A_t^{\text{defer}} - S_t)^2\bigr].$$
   Hence across $\lambda_{\text{tot}} \in (\lambda_{\text{base}}^*, \lambda_{\text{Tri}}^*)$, there exists a ternary $\Pi_{\text{acc}}$ policy preserving both $\Pi_{\text{acc}}$ accuracy and bounded queue backlog, whereas no binary `{ACT, DEFER}` policy in $\Pi_{\text{acc}}$ can stabilize the queue.

*(Implementation Gap Remark: This theorem characterizes existence inside the idealized exogenous-routing class $\Pi_{\text{acc}}$ rather than the closed-loop finite-penalty controllers `Tri-VoI-L2D` and `Tri-VoI-MDP` in `controller.py`. Because any threshold controller with $\gamma > 0$ caps deferral above $Q_{\max}^{\text{defer}}$, its closed-loop queue stays bounded even for $\lambda_{\text{tot}} > \lambda_{\text{Tri}}^*$, but only by shedding unclarified or hard tickets onto lower-accuracy `ACT`—explaining the accuracy vs. queue trade-off measured empirically in `verify_theory_package.py`.)*

#### Proof
By $Q_{t+1} = \max\{0, Q_t + A_t^{\text{defer}} - S_t\}$ and $x_+^2 \le x^2$, conditional independence of $(A_t^{\text{defer}}, S_t)$ from $Q_t = q$ gives:
$$\mathbb{E}\bigl[A_t^{\text{defer}} - S_t \mid Q_t = q\bigr] = \lambda_{\text{Tri}}^{\text{defer}} - \mu = -\varepsilon, \qquad \mathbb{E}\bigl[(A_t^{\text{defer}} - S_t)^2 \mid Q_t = q\bigr] = \mathbb{E}\bigl[(A_t^{\text{defer}} - S_t)^2\bigr] = 2B.$$
Expanding $V(Q_{t+1}) - V(Q_t) \le Q_t(A_t^{\text{defer}} - S_t) + \frac{1}{2}(A_t^{\text{defer}} - S_t)^2$ and taking conditional expectations given $Q_t = q$ yields:
$$\mathbb{E}\bigl[V(Q_{t+1}) - V(Q_t) \mid Q_t = q\bigr] \le -\varepsilon q + B.$$
Since $\varepsilon > 0$ and $B < \infty$, the Foster-Lyapunov drift criterion implies positive recurrence of the irreducible Markov chain $\{Q_t\}$ (periodic/Bernoulli service with positive atom at $0$), and telescoping over $t=0,\dots,T-1$ yields $\frac{1}{T}\sum_{t=0}^{T-1}\mathbb{E}[Q_t] \le \frac{\mathbb{E}[V(Q_0)]}{\varepsilon T} + \frac{B}{\varepsilon} \to \frac{B}{\varepsilon}$. Conversely, for any `{ACT, DEFER}` policy in $\Pi_{\text{acc}}$ when $\lambda_{\text{tot}} > \lambda_{\text{base}}^*$, $\mathbb{E}[A_t^{\text{defer}} - S_t \mid Q_t = q] \ge \lambda_{\text{base}}^{\text{defer}} - \mu > 0$ implies transience ($Q_t \to \infty$ a.s.). $\blacksquare$

---

### Part B — Non-Zero `ASK` Response Latency ($\tau_{\text{ask}} > 0$)

#### Statement
Suppose an `ASK` reply returns after $\tau_{\text{ask}} \ge 0$ slots, incurring explicit requester waiting penalty $\beta_{\text{wait}} \tau_{\text{ask}}$ ($\beta_{\text{wait}} \ge 0$), while during $[t, t+\tau_{\text{ask}}]$ (incorporating arrival of any in-flight tickets over $\tau_{\text{ask}}$ slots) the Specialist queue evolves randomly to $Q_{t+\tau_{\text{ask}}}$ with conditional expectation $\mathbb{E}[Q_{t+\tau_{\text{ask}}} \mid Q_t] = Q_t + \Delta_{\text{drift}}(\tau_{\text{ask}}, Q_t)$. Let:
$$U_{\text{ASK}}^{(\tau_{\text{ask}})}(Q_t) := \mathbb{E}\Bigl[p_{\text{res}}\max\{U_{\text{clear}}, U_{\text{defer}}(Q_{t+\tau_{\text{ask}}})\} + p_{\text{ovr\_after}}\max\{U_{\text{ovr}}, U_{\text{defer}}(Q_{t+\tau_{\text{ask}}})\} + p_{\text{no}}\max\{U_{\text{act}}, U_{\text{defer}}(Q_{t+\tau_{\text{ask}}})\}\Bigr] - c_{\text{ask}} - \beta_{\text{wait}}\tau_{\text{ask}}.$$
1. **Convexity-Jensen Lower Bound (General Regimes):** Because $q \mapsto \max\{u, U_{\text{defer}}(0) - \gamma q\}$ is convex in $q$, Jensen's inequality gives:
   $$U_{\text{ASK}}^{(\tau_{\text{ask}})}(Q_t) \ge U_{\text{ASK}}\!\bigl(Q_t + \Delta_{\text{drift}}(\tau_{\text{ask}}, Q_t)\bigr) - \beta_{\text{wait}}\tau_{\text{ask}}.$$
2. **Exact Regime-I Shift & Maximum Tolerable Latency:** Whenever $Q_t$ and $Q_{t+\tau_{\text{ask}}}$ remain in Regime I ($Q_0^* < Q < Q_1^*$):
   $$\Delta\text{EVOI}(\tau_{\text{ask}}) := \text{EVOI}^{(\tau_{\text{ask}})}(\text{ASK}; Q_t) - \text{EVOI}^{(0)}(\text{ASK}; Q_t) = -(1 - p_{\text{res}})\,\gamma\,\Delta_{\text{drift}}(\tau_{\text{ask}}, Q_t) - \beta_{\text{wait}}\tau_{\text{ask}},$$
   with closed-form maximum tolerable delay under drift $\bar{\delta}\tau_{\text{ask}}$ ($\bar{\delta} \ge 0$):
   $$\tau_{\text{ask}}^{\max}(Q_t) = \frac{\text{EVOI}^{(0)}(\text{ASK}; Q_t)}{(1 - p_{\text{res}})\,\gamma\,\bar{\delta} + \beta_{\text{wait}}}.$$
   *(Implementation alignment: `Tri-VoI-L2D (Latency-Aware)` approximates this online using EMA-estimated positive backlog growth $\hat{\Delta}_{\text{drift}} = \max(0, \hat{\lambda}_{\text{defer}} - \mu)\tau_{\text{ask}}$.)*

#### Proof
By convexity of $f_u(q) = \max\{u, U_{\text{defer}}(0)-\gamma q\}$ and linearity inside Regime I, both bounds follow immediately as above. $\blacksquare$

---

## Theorem 4 (Finite-Horizon Periodic-Drain 3-Action Bellman Optimality & Shadow-Price Monotonicity)

### Setup
Consider the finite-horizon periodic-drain tri-party queue MDP (`Tri-VoI-MDP` in `solve_3action_mdp_shadow_prices`) with service batch size $C \ge 0$ drained whenever slot index $t \equiv 0 \pmod I$ ($I \ge 1$ drain interval). Let $h = N - 1 - t \ge 0$ denote remaining steps after step $t$, $\phi \in \{0,\dots,I-1\}$ denote the phase $t \bmod I$, $\phi' := (\phi + 1) \bmod I$, and $q_{\text{pre}} \ge 0$ denote pre-drain queue backlog, giving post-drain queue $q = \max\{0, q_{\text{pre}} - C\,\mathbf{1}[\phi = 0]\}$. Given coarse type distribution $\omega \in \Delta^4$ over $b = (\text{obs\_missing}, \text{obs\_pot\_ovr})$, calibrate Stage-1/Stage-2 utilities $(u_{\text{act}, b}, u_{\text{clear}, b}, u_{\text{ovr}, b}, u_{\text{no\_info}, b})$, post-clarification defer base reward $u_{\text{def,post}, 0} := \hat{p}_e R_+ + (1-\hat{p}_e)R_- - c_{\text{defer}}$, and pre-clarification/unclarified defer base reward $u_{\text{def,pre}, b, 0} \le u_{\text{def,post}, 0}$ (accounting for rework penalty $p_{\text{rw}, b}$ when active). Setting $V_0(\phi, q_{\text{pre}}) \equiv 0$, define backward for $h \ge 1$:
$$V_h(\phi, q_{\text{pre}}) = \sum_{b} \omega_b \max\bigl\{u_{\text{act}, b} + V_{h-1}(\phi', q),\; u_{\text{def,pre}, b, 0} - \gamma q + V_{h-1}(\phi', q+1),\; Q_h^{\text{ASK}}(\phi, q; b)\bigr\},$$
where for $\text{obs\_missing}(b) = \text{True}$,
$$Q_h^{\text{ASK}}(\phi, q; b) = p_{\text{res}, b}\max\bigl\{u_{\text{clear}, b} + V_{h-1}(\phi', q),\; u_{\text{def,post}, 0} - \gamma q + V_{h-1}(\phi', q+1)\bigr\} + p_{\text{ovra}, b}\max\bigl\{u_{\text{ovr}, b} + V_{h-1}(\phi', q),\; u_{\text{def,post}, 0} - \gamma q + V_{h-1}(\phi', q+1)\bigr\} + p_{\text{no}, b}\max\bigl\{u_{\text{no\_info}, b} + V_{h-1}(\phi', q),\; u_{\text{def,pre}, b, 0} - \gamma q + V_{h-1}(\phi', q+1)\bigr\} - c_{\text{ask}}$$
(and $\text{ASK}$ is infeasible when $\text{obs\_missing}(b) = \text{False}$). Define the exact one-step marginal shadow price at phase $\phi$ and post-drain queue $q$:
$$\Delta V_{h-1}(\phi', q) := V_{h-1}(\phi', q) - V_{h-1}(\phi', q+1).$$

### Statement
Under the idealized single-pool finite-horizon MDP assumptions above (known stationary type distribution $\omega$ and specialist reliability $\hat{p}_e$, unbounded queue domain $q \ge 0$, and exact per-step horizon indexing $h \ge 1$), for all phases $\phi \in \{0,\dots,I-1\}$ and queue states $q \ge 0$:
1. **Shadow-Price Threshold Equivalence:** The Bellman-optimal action at $(\phi, q, b)$ coincides with choosing `ACT`, pre-ASK `DEFER`, or 3-outcome `ASK` using effective deferral utilities $\widetilde{U}_{\text{defer,post}}(\phi, q) := u_{\text{def,post}, 0} - \gamma q - \Delta V_{h-1}(\phi', q)$ and $\widetilde{U}_{\text{defer,pre}, b}(\phi, q) := u_{\text{def,pre}, b, 0} - \gamma q - \Delta V_{h-1}(\phi', q)$.
2. **Non-Negativity, Non-Degenerate Strict Sub-Capacity Positivity & Four-Branch Abandonment Saturation:** $q_{\text{pre}} \mapsto V_h(\phi, q_{\text{pre}})$ is monotonically non-increasing in $q_{\text{pre}}$. If $\gamma = 0$, $\Delta V_{h-1}(\phi', q) \equiv 0$. For any $\gamma > 0$, the marginal shadow price satisfies:
   $$0 \le \Delta V_{h-1}(\phi', q) \le \gamma\,\mathbb{E}_{\pi^*_q}\!\left[\sum_{s=0}^{h-2}\mathbf{1}[\text{defer}_s]\right] \le \gamma(h-1), \qquad \Delta V_{h-1}(\phi', q) = 0 \;\;\forall q > Q_{\max}^{\text{defer}} + (h-1)C,$$
   where $Q_{\max}^{\text{defer}} := \gamma^{-1}\max\bigl\{0,\, u_{\text{def,post}, 0} - u_{\min}^{\text{self}}\bigr\}$ and $u_{\min}^{\text{self}} := \min_b \min\{u_{\text{act}, b},\, u_{\text{clear}, b},\, u_{\text{ovr}, b},\, u_{\text{no\_info}, b}\}$ takes the minimum across Stage-1 `ACT` and all three Stage-2 autonomous branches inside `ASK`. Moreover, whenever $\gamma > 0$ AND an optimal policy $\pi^*_{q+1}$ from $(\phi', q+1)$ has strictly positive probability of executing at least one `DEFER` step before the coupled queue trajectories coalesce at $0$ (non-degeneracy: e.g., $q < C$ with $I > 1$ or non-empty post-drain inter-arrival deferrals where `DEFER` strictly dominates `ACT`/`ASK` on at least one bucket/branch), $\Delta V_{h-1}(\phi', q) > 0$. Conversely, if `DEFER` is never optimal over $h-1$ steps (e.g., excessive $c_{\text{defer}}$), $\Delta V_{h-1} \equiv 0$ even when $I > 1$. Above the four-branch abandonment threshold, the Bellman shadow price saturates cleanly to $0$ (avoiding unbounded linear Naor proxies $\gamma\rho(q+1) \to \infty$).
3. **Finite-Horizon Value Dominance:** Under matched queue dynamics and known stationary parameters $(\omega, p, \pi, \hat{p}_e)$, $V_h(\phi, q_{\text{pre}}) \ge V_h^\pi(\phi, q_{\text{pre}})$ for any myopic single-step policy $\pi$ (including `Direct-ACT`, `Joint-Greedy+Naor`, `Calibrated-Cascade+Naor`, and gated-Naor `Tri-VoI-L2D`).

### Proof
1. **Part 1:** Subtract $V_{h-1}(\phi', q)$ inside every $\max\{\cdot,\cdot\}$ in $V_h$ and $Q_h^{\text{ASK}}$. Since $u_{\text{def}, 0} - \gamma q + V_{h-1}(\phi', q+1) - V_{h-1}(\phi', q) = u_{\text{def}, 0} - \gamma q - \Delta V_{h-1}(\phi', q)$ and all coefficients $(\omega_b, p_{\text{res}, b}, p_{\text{ovra}, b}, p_{\text{no}, b}) \ge 0$, the maximizing Stage-1 and Stage-2 branches remain invariant.
2. **Part 2 (Two-Sided Sample-Path Coupling):**
   When $\gamma = 0$, the Bellman operator shifts identically with $q$ (no holding cost anywhere), so by induction $V_h(\phi, q_{\text{pre}})$ is constant in $q_{\text{pre}}$ and $\Delta V_{h-1} \equiv 0$. Now fix $\gamma > 0$, any $\phi'$, and $q \ge 0$. Notice that periodic drain $x \mapsto \max\{0, x - C\,\mathbf{1}[\phi_s=0]\}$ and unit arrival $x \mapsto x + 1$ are $1$-Lipschitz monotone maps satisfying $0 \le x' - x \le 1 \implies 0 \le f(x') - f(x) \le 1$, and once trajectories meet ($Q_s' = Q_s$, e.g. at queue zero after drain), they stay equal forever under coupled actions.
   - *Lower bound & strict positivity ($\Delta V_{h-1}(\phi', q) \ge 0$):* Let $\pi^*_{q+1}$ be an optimal Markov policy from $(\phi', q+1)$ attaining $V_{h-1}(\phi', q+1) = \mathbb{E}[R^{(q+1)}(\pi^*_{q+1})]$. Apply the exact same state-free action sequence from $\pi^*_{q+1}$ (on coupled bucket $b_s$ and Stage-2 realizations) starting at $(\phi', q)$, producing queue trajectory $\{Q_s^{(q)}\}$ with $0 \le Q_s^{(q+1)} - Q_s^{(q)} \le 1$ and payoff sum $R^{(q)}(\pi^*_{q+1})$. Every non-`DEFER` step yields identical immediate reward across both trajectories, whereas every `DEFER` step at $Q_s^{(q+1)} = Q_s^{(q)} + 1$ pays exactly $\gamma$ less holding cost on the $q$-path. By optimality of $V_{h-1}(\phi', q) \ge \mathbb{E}[R^{(q)}(\pi^*_{q+1})]$,
     $$\Delta V_{h-1}(\phi', q) \ge \mathbb{E}\bigl[R^{(q)}(\pi^*_{q+1}) - R^{(q+1)}(\pi^*_{q+1})\bigr] = \gamma\,\mathbb{E}_{\pi^*_{q+1}}\!\left[\sum_{s=0}^{h-2}\mathbf{1}\bigl[\text{defer}_s \land (Q_s^{(q+1)} = Q_s^{(q)} + 1)\bigr]\right] \ge 0,$$
     which is strictly positive whenever $\gamma > 0$ and non-degeneracy holds before coalescence. Inductively this matches non-increasing monotonicity of $V_h(\phi, q_{\text{pre}})$.
   - *Upper bound ($\Delta V_{h-1}(\phi', q) \le \gamma(h-1)$):* Symmetrically, let $\pi^*_q$ be an optimal Markov policy starting from the **low-queue** state $(\phi', q)$ attaining $V_{h-1}(\phi', q) = \mathbb{E}[R^{(q)}(\pi^*_q)]$, and couple the exact same action sequence onto $(\phi', q+1)$, attaining feasible sub-optimal payoff $\mathbb{E}[R^{(q+1)}(\pi^*_q)] \le V_{h-1}(\phi', q+1)$. Again $0 \le Q_s^{(q+1)} - Q_s^{(q)} \le 1$ at all steps $s = 0,\dots,h-2$, so each coupled `DEFER` step loses at most $\gamma$ in immediate waiting cost on the $q+1$ path (and $0$ when queues have coalesced or on `ACT`/`ASK` steps). Subtracting yields:
     $$\Delta V_{h-1}(\phi', q) = \mathbb{E}[R^{(q)}(\pi^*_q)] - V_{h-1}(\phi', q+1) \le \mathbb{E}\bigl[R^{(q)}(\pi^*_q) - R^{(q+1)}(\pi^*_q)\bigr] \le \gamma\,\mathbb{E}_{\pi^*_q}\!\left[\sum_{s=0}^{h-2}\mathbf{1}[\text{defer}_s]\right] \le \gamma(h-1).$$
   - *Four-branch abandonment limit:* Let $u_{\min}^{\text{self}} := \min_b \min\{u_{\text{act}, b},\, u_{\text{clear}, b},\, u_{\text{ovr}, b},\, u_{\text{no\_info}, b}\}$ and $Q_{\max}^{\text{defer}} := \gamma^{-1}\max\{0,\, u_{\text{def,post}, 0} - u_{\min}^{\text{self}}\}$ ($\gamma > 0$). Notice that when $u_{\text{ovr}, b} < u_{\text{act}, b}$, thresholding only against $u_{\text{act}, b}$ is insufficient because Stage-2 `DEFER` on the `ovr_after` branch inside `ASK` remains optimal on $(\gamma^{-1}(u_{\text{def,post},0}-u_{\text{act},b}),\, \gamma^{-1}(u_{\text{def,post},0}-u_{\text{ovr},b}))$. Instead, choose $q > Q_{\max}^{\text{defer}} + (h-1)C$. We verify by backward induction on $k = 1,\dots,h-1$ that $V_k(\psi, x) = V_k(\psi, x+1)$ for all $\psi$ and $x > Q_{\max}^{\text{defer}} + (k-1)C$ (post-drain $q_s \ge x - C > Q_{\max}^{\text{defer}}$ at every step, and $q_s$ shrinks by at most $(k-1)C$ over $k-1$ remaining steps). Base case $k=0$ holds since $V_0 \equiv 0$. Given the induction hypothesis at $k-1$: because $q_{\text{post}} = \max\{0, x - C\,\mathbf{1}[\psi=0]\} > Q_{\max}^{\text{defer}} + \max\{0, k-2\}C$, we have both $q_{\text{post}} > Q_{\max}^{\text{defer}}$ and $\Delta V_{k-1}(\psi', q_{\text{post}}) = 0$ (and $V_{k-1}(\psi', q_{\text{post}}) = V_{k-1}(\psi', q_{\text{post}}+1)$). Since $u_{\text{def,pre}, b, 0} \le u_{\text{def,post}, 0}$, for every bucket $b$:
     $$u_{\text{def,post}, 0} - \gamma q_{\text{post}} < u_{\min}^{\text{self}} \le \min\bigl\{u_{\text{act}, b},\, u_{\text{clear}, b},\, u_{\text{ovr}, b},\, u_{\text{no\_info}, b}\bigr\}.$$
     Adding $V_{k-1}(\psi', q_{\text{post}}) = V_{k-1}(\psi', q_{\text{post}}+1)$ shows that `DEFER` is strictly dominated in Stage 1 AND in all three Stage-2 branches (`clear`, `ovr_after`, `no_info`) of $Q_k^{\text{ASK}}$ for both $x$ and $x+1$. Thus neither path ever takes `DEFER`, every remaining term is independent of $q_{\text{post}}$, and $V_k(\psi, x) = V_k(\psi, x+1)$. Setting $k = h-1$ and $x = q$ gives $\Delta V_{h-1}(\phi', q) = 0$.
3. **Part 3:** Immediate from Bellman's Principle of Optimality, as $V_h$ maximizes expected $h$-step cumulative reward over the full Markov policy class containing all stationary myopic threshold policies $\pi$. $\blacksquare$

### Scope Remark (Idealized MDP vs. Online `Tri-VoI-MDP` Approximations)
Theorem 4 governs the idealized known-parameter single-pool finite-horizon MDP. The deployed online controller `Tri-VoI-MDP` in `controller.py` introduces five tractable approximations:
1. **Queue truncation** ($Q_{\max} = 22$, clamping `idx0 = min(Q_max - 1, q)` above `21`, whereas empirical max queue across `v1-Clean` stays $\le 3$);
2. **Horizon truncation & lazy cache** ($H_{\text{cap}} = 25$ instead of exact full remaining horizon $N-1-t$, plus lazy re-solve gates $|\Delta\hat{p}_e| > 0.015$ or $\|\Delta\hat{\omega}\|_1 > 0.035$). On high-capacity `v1-Clean Cap=2/2` where backlog empties frequently, truncation matches exact uncached `q_max=80` DP tightly (visitation shadow MAE `0.0028`, action agreement `100.00%`, utility diff `+0.011`). On severe-congestion `Cap=1/3`, however, `H_{\text{cap}}=25` underestimates long-horizon backlog coalescence (visitation shadow MAE `1.542`, `94.99%` same-state action agreement, exact uncached utility `4.366` vs. online `4.048`, trading `-0.318` utility to cut DP solves from `359` to `114`);
3. **Online plug-in parameter updates** ($\hat{\omega}_t$ from running bucket counts and drifting $\hat{p}_{e,t}$ from `DiscountedBetaTracker`);
4. **Threshold-triggered lazy cache reuse** (coupled with item 2 above);
5. **Independent per-pool DP approximation** when `drift_mode == "multi_pool"` (`Senior` and `Junior` shadow prices are solved marginally per pool rather than as a 2D joint-queue DP). Against an independent 2D joint-queue DP on `(q_S, q_J) ∈ [0..10]^2, H=20`, pre-drift `V(0,0,0)` matches (`121.8642 vs 121.8642`) while operating grid `(q_S,q_J) ∈ [0..5]^2` exhibits mean/max value gap `0.236 / 1.353`, `86.81%` action agreement, and Senior/Junior shadow MAE `3.841 / 0.817` (post-drift Junior `p_J=0.60`: `V(0,0,0)` gap `0.0022`, grid mean/max `0.085 / 0.619`, `97.22%` action agreement).

Consequently, Theorem 4 proves exact monotonicity, coupling bounds, and optimality **conditional on the idealized single-pool DP formulation**, while the Scope Audit explicitly quantifies the severe-congestion truncation gap and multi-pool approximation gap.

---

## Proposition 5 (Exact One-Step Regret Decomposition Under Matched `2C-Self` Dynamic Shadow Pricing)

### Motivation & Setup
Why do matched-pricing baselines (`Calibrated-Cascade+MDP (2C-S)`, `Joint-Greedy+MDP (2C-S)`) tie or slightly outperform `Tri-VoI-MDP` in certain congestion/cost regimes while losing strictly in others? Proposition 5 isolates the **exact single-step fixed-state mechanism** restricted strictly to the **matched `2C-Self` controller family** (`Tri-VoI-MDP`, `Calibrated-Cascade+MDP (2C-Self)`, `Joint-Greedy+MDP (2C-Self)`), where all three methods observe identical 2-Call coarse buckets $b = (\text{obs\_missing}, \text{obs\_pot\_ovr})$, share identical post-`no_info` self-execution utility $u_{\text{no\_info}, b}$ (calibrated from `post_missing`), and face identical Bellman-adjusted deferral thresholds $\widetilde{U}_{\text{def,pre}, b}(q) \le \widetilde{U}_{\text{def,post}}(q)$ from Theorem 4. *(Legacy 5-Call baselines differ in fine bucket granularity and omit the `no_info` branch in `JG`/`CC`, so they lie outside this exact single-step identity.)*

For any askable bucket $b$ (`obs_missing = True`) at effective deferral utilities $\widetilde{U}_{\text{def,pre}, b}(q), \widetilde{U}_{\text{def,post}}(q)$, define the two-stage DP-priced `ASK` value and its `EVOI`:
$$U_{\text{ASK}}^{\text{DP}}(b; q) := p_{\text{res}, b}\max\bigl\{u_{\text{clear}, b},\, \widetilde{U}_{\text{def,post}}(q)\bigr\} + p_{\text{ovra}, b}\max\bigl\{u_{\text{ovr}, b},\, \widetilde{U}_{\text{def,post}}(q)\bigr\} + p_{\text{no}, b}\max\bigl\{u_{\text{no\_info}, b},\, \widetilde{U}_{\text{def,pre}, b}(q)\bigr\} - c_{\text{ask}},$$
$$\text{EVOI}_{\text{DP}}(b; q) := U_{\text{ASK}}^{\text{DP}}(b; q) - \max\bigl\{u_{\text{act}, b},\, \widetilde{U}_{\text{def,pre}, b}(q)\bigr\}.$$

### Statement (Exact Regret Characterization & Non-Dominance Conditions)
Under identical `2C-Self` calibration, true bucket probabilities, and equal Bellman shadow pricing $\widetilde{U}_{\text{def}}$:
1. **Regret of `Calibrated-Cascade+MDP (2C-S)` (Unconditional Clarification Gap):** On any bucket $b$ with `obs_missing = True`, `Calibrated-Cascade+MDP (2C-S)` forces `ASK` unconditionally and then takes Stage-2 optimal action, suffering exact one-step Bellman regret relative to `Tri-VoI-MDP`:
   $$\text{Regret}_{\text{CC}}(b; q) = \bigl[-\text{EVOI}_{\text{DP}}(b; q)\bigr]_+ = \max\Bigl\{0,\; \max\bigl\{u_{\text{act}, b}, \widetilde{U}_{\text{def,pre}, b}(q)\bigr\} - U_{\text{ASK}}^{\text{DP}}(b; q)\Bigr\}.$$
   - *Near-parity regime:* Whenever clarification is cheap ($c_{\text{ask}}$ small), `no_info` friction $p_{\text{no}, b}$ is small, and pre-ASK `ACT`/`DEFER` cannot match post-ASK recourse ($\text{EVOI}_{\text{DP}}(b; q) \ge 0$), $\text{Regret}_{\text{CC}}(b; q) = 0$.
   - *Strict separation regime:* As $c_{\text{ask}}$ rises above the information-gain margin or severe congestion drives $\widetilde{U}_{\text{def,post}}(q) \le u_{\text{ovr}, b}$ with low $u_{\text{clear}, b} - u_{\text{act}, b}$ (Regime II/III inversion of Theorem 1), $\text{EVOI}_{\text{DP}} < 0$ and `CC+MDP` incurs strictly positive regret $\text{Regret}_{\text{CC}} > 0$ from wasted clarifications.
2. **Regret of `Joint-Greedy+MDP (2C-S)` (Lost Stage-2 Recourse Option Value):** `Joint-Greedy+MDP (2C-S)` evaluates `ASK` without post-clarification deferral recourse:
   $$U_{\text{ASK}}^{\text{JG}}(b; q) := p_{\text{res}, b} u_{\text{clear}, b} + p_{\text{ovra}, b} u_{\text{ovr}, b} + p_{\text{no}, b} u_{\text{no\_info}, b} - c_{\text{ask}} = U_{\text{ASK}}^{\text{DP}}(b; q) - \Delta_{\text{opt}}(b; q),$$
   where the **Stage-2 recourse option value** is:
   $$\Delta_{\text{opt}}(b; q) := p_{\text{res}, b}\bigl[\widetilde{U}_{\text{def,post}}(q) - u_{\text{clear}, b}\bigr]_+ + p_{\text{ovra}, b}\bigl[\widetilde{U}_{\text{def,post}}(q) - u_{\text{ovr}, b}\bigr]_+ + p_{\text{no}, b}\bigl[\widetilde{U}_{\text{def,pre}, b}(q) - u_{\text{no\_info}, b}\bigr]_+ \ge 0.$$
   Whenever `JG+MDP (2C-S)` still chooses `ASK` ($U_{\text{ASK}}^{\text{JG}} > \max\{u_{\text{act}, b}, \widetilde{U}_{\text{def,pre}, b}\}$), its exact one-step Bellman regret equals $\Delta_{\text{opt}}(b; q)$ (and in general $\text{Regret}_{\text{JG}}(b; q) \in [0,\, \Delta_{\text{opt}}(b; q)]$, equaling $\Delta_{\text{opt}}$ on `ASK` and $\max\{0, \text{EVOI}_{\text{DP}}\}$ when `JG+MDP (2C-S)` prematurely abandons `ASK` due to under-valuing it by $\Delta_{\text{opt}}$).
   - *High-congestion parity:* Under severe backlog where $\widetilde{U}_{\text{def,post}}(q) \le \min\{u_{\text{ovr}, b}, u_{\text{no\_info}, b}, u_{\text{clear}, b}\}$, $\Delta_{\text{opt}}(b; q) = 0$ identically, explaining why `JG+MDP (2C-S)` matches `Tri-VoI-MDP` at extreme queue load.
   - *Mandatory-escalation / conditional-override separation:* Whenever $\widetilde{U}_{\text{def,post}}(q) > u_{\text{ovr}, b}$ and $p_{\text{ovra}, b} > 0$ (or `post_missing` fails clarification so $u_{\text{no\_info}, b} < \widetilde{U}_{\text{def,pre}, b}(q)$)—precisely the clinical scope-compliance setting of `MediQ-Holdout` and `MediQ-Test-Disjoint`—$\Delta_{\text{opt}}(b; q) > 0$ strictly separates two-stage EVOI from myopic `JG+MDP (2C-S)`.

*(Scope Remark — Why Cross-Regime Minimax Robustness Remains Empirical & Can Invert Multi-Step: Proposition 5 proves fixed-state, single-step optimality **assuming exact calibrated parameters**. It does **not** prove an analytical distribution-free cross-regime minimax regret bound; cross-regime minimax stability in Section 0B and Table 3 is an empirical finding across 96 `(suite, cap, c_ask)` cells. Moreover, whenever finite-sample Stage-2 misdiagnosis induces estimation error in pooled $u_{\text{ovr}}$, multi-step queue feedback can amplify false-positive deferrals into downstream queue starvation, inverting Proposition 5's ordering as characterized next in Proposition 5B.)*

### Proof
For (1), on `obs_missing = True`, `Tri-VoI-MDP` achieves $\max\{u_{\text{act}, b}, \widetilde{U}_{\text{def,pre}, b}(q), U_{\text{ASK}}^{\text{DP}}(b; q)\} = U_{\text{ASK}}^{\text{DP}}(b; q) + [-\text{EVOI}_{\text{DP}}(b; q)]_+$, whereas `Calibrated-Cascade+MDP (2C-S)` commits to `ASK` and thereafter takes the optimal Stage-2 choice, attaining $U_{\text{ASK}}^{\text{DP}}(b; q)$; subtracting yields $[-\text{EVOI}_{\text{DP}}(b; q)]_+$.
For (2), applying the identity $\max\{x, y\} - x = [y - x]_+$ term-by-term across all three branches of $U_{\text{ASK}}^{\text{DP}}(b; q) - U_{\text{ASK}}^{\text{JG}}(b; q)$ yields $\Delta_{\text{opt}}(b; q) \ge 0$. Comparing the realized value of the `JG+MDP (2C-S)` decision against $\max\{u_{\text{act}, b}, \widetilde{U}_{\text{def,pre}, b}(q), U_{\text{ASK}}^{\text{DP}}(b; q)\}$ immediately yields $\text{Regret}_{\text{JG}} = \Delta_{\text{opt}}$ when `JG+MDP (2C-S)` selects `ASK`, $\text{Regret}_{\text{JG}} = [\text{EVOI}_{\text{DP}}]_+$ when `JG+MDP (2C-S)` selects `ACT`/`DEFER` (noting $U_{\text{ASK}}^{\text{DP}} - \max\{u_{\text{act},b}, \widetilde{U}_{\text{def,pre},b}\} \le \Delta_{\text{opt}}$ whenever $U_{\text{ASK}}^{\text{JG}} \le \max\{u_{\text{act},b}, \widetilde{U}_{\text{def,pre},b}\}$), and zero otherwise. $\blacksquare$

---

## Proposition 5B (Stage-2 Override Misdiagnosis Amplification Under Congestion)

### Statement
Fix queue backlog $q \ge 0$ and suppose an asked, clarified ticket in coarse bucket $b$ triggers Stage-2 override confirmation (`post_ovr_conf = True`) with empirical conditional override precision:
$$\eta_{\text{ovr}} := \mathbb{P}\bigl(\text{true override} \mid \text{post\_ovr\_conf}=1, b\bigr) \in [0, 1], \qquad \text{FPR}_{\text{ovr}} := 1 - \eta_{\text{ovr}} > 0.$$
Let true autonomous post-ASK utility be $u_{\text{tp}}$ on true overrides (`Q4_escalate`) and $u_{\text{fp}} > u_{\text{tp}}$ on false-positive overrides (`Q2_underspec_easy` / `Q4_resolvable`), with realized immediate deferral reward $u_{\text{def,real}}(q) := \hat{p}_e R_+ + (1-\hat{p}_e)R_- - c_{\text{defer}} - \gamma q$ and multi-step marginal queue-starvation externality $\Delta V_{\text{starve}}(q) \ge 0$ (measuring downstream backlog/crowding cost on high-priority tickets such as `Q3_clear_hard`). Relative to executing `post_ans` without Stage-2 deferral (as `JG+MDP (2C-S)` does after `ASK`):
1. Every true-positive Stage-2 deferral gains $G_{\text{tp}}(q) := \bigl(u_{\text{def,real}}(q) - \Delta V_{\text{starve}}(q)\bigr) - u_{\text{tp}}$, whereas every false-positive Stage-2 deferral loses $L_{\text{fp}}(q) := u_{\text{fp}} - \bigl(u_{\text{def,real}}(q) - \Delta V_{\text{starve}}(q)\bigr)$.
2. Exercising the Stage-2 pooled deferral option on `post_ovr_conf = True` yields net multi-step expected gain:
   $$\Delta_{\text{net}}^{\text{S2}}(q) = \eta_{\text{ovr}} G_{\text{tp}}(q) - (1 - \eta_{\text{ovr}}) L_{\text{fp}}(q) = \bigl(u_{\text{def,real}}(q) - \Delta V_{\text{starve}}(q)\bigr) - \Bigl[\eta_{\text{ovr}} u_{\text{tp}} + (1 - \eta_{\text{ovr}}) u_{\text{fp}}\Bigr].$$
   Consequently, Stage-2 deferral strictly **underperforms** `JG+MDP` ($\Delta_{\text{net}}^{\text{S2}}(q) < 0$) whenever $\eta_{\text{ovr}}$ falls below the congestion-dependent precision threshold:
   $$\eta_{\text{ovr}} < \eta^*(q) := \frac{u_{\text{fp}} - \bigl(u_{\text{def,real}}(q) - \Delta V_{\text{starve}}(q)\bigr)}{u_{\text{fp}} - u_{\text{tp}}},$$
   which is strictly **increasing** in both backlog $q$ and starvation externality $\Delta V_{\text{starve}}(q)$:
   $$\frac{\partial\,\eta^*(q)}{\partial\,\Delta V_{\text{starve}}} = \frac{1}{u_{\text{fp}} - u_{\text{tp}}} > 0, \qquad \frac{\partial\,\eta^*(q)}{\partial q} = \frac{\gamma}{u_{\text{fp}} - u_{\text{tp}}} > 0.$$

### Proof
Conditioning on `post_ovr_conf = True`, autonomous execution achieves expected utility $\bar{u}_{\text{auto}}(\eta_{\text{ovr}}) = \eta_{\text{ovr}} u_{\text{tp}} + (1 - \eta_{\text{ovr}}) u_{\text{fp}}$, whereas pooled Stage-2 deferral achieves effective social value $u_{\text{def,real}}(q) - \Delta V_{\text{starve}}(q)$ once downstream congestion externality $\Delta V_{\text{starve}}(q)$ is accounted for. Writing:
$$\eta_{\text{ovr}}\bigl(u_{\text{def,real}}(q) - \Delta V_{\text{starve}}(q) - u_{\text{tp}}\bigr) - (1 - \eta_{\text{ovr}})\bigl(u_{\text{fp}} - u_{\text{def,real}}(q) + \Delta V_{\text{starve}}(q)\bigr) = \bigl(u_{\text{def,real}}(q) - \Delta V_{\text{starve}}(q)\bigr) - \bigl[\eta_{\text{ovr}} u_{\text{tp}} + (1 - \eta_{\text{ovr}}) u_{\text{fp}}\bigr]$$
yields part (2) identically. Setting $\Delta_{\text{net}}^{\text{S2}}(q) < 0$ and solving for $\eta_{\text{ovr}}$ (using $u_{\text{fp}} - u_{\text{tp}} > 0$) gives $\eta_{\text{ovr}} < \eta^*(q)$, and differentiating $u_{\text{def,real}}(q) = u_{\text{def,post},0} - \gamma q$ immediately yields the strictly positive partial derivatives in $\Delta V_{\text{starve}}$ and $q$. *(Insight: Whenever a pooled Stage-2 scalar $\hat{p}_{\text{post\_ovr}}$ falls below $\widetilde{U}_{\text{def,post}}(q)$ even on low-precision `Q2` false positives, Stage-2 deferral fires blindly—harming little at `Cap=2` where $\Delta V_{\text{starve}} \approx 0$, yet amplifying into `Q3` starvation under `Cap=1/3` where $\eta^*(q)$ surges.)* $\blacksquare$
