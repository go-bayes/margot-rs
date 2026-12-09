# Discrete-time survival and competing risks under longitudinal modified treatment policies

Suppose an investigator tracks a baseline-eligible cohort over $\tau$ discrete intervals to estimate how a longitudinal modified treatment policy alters the probability of an event by horizon $h \in \{1, \dots, \tau\}$, when participants can drop out or experience a competing event such as death from another cause. Here, we derive the identification boundary, the backward sequentially doubly robust (SDR) recursion, the weighted and clustered influence-function inference for curves and restricted-time summaries, and the lean engine contract for `margot-rs`.

## S1. Variables, ordering and causal estimands

Consider $n$ baseline-eligible participants indexed by $i$ and $\tau \ge 1$ discrete follow-up intervals indexed by $t \in \{1, \dots, \tau\}$. Let $T_A \in \{0, 1, \dots, \tau\}$ denote the number of intervals carrying an exposure node: $T_A = \tau$ is a time-varying exposure across every interval, $T_A = 1$ is a baseline point exposure with longitudinal follow-up, $1 < T_A < \tau$ is an initial multi-wave exposure followed by post-exposure follow-up, and $T_A = 0$ is a censoring-only survival cohort with no exposure intervention.

Within each interval $t \in \{1, \dots, \tau\}$, the temporal order is
$$
L_t \longrightarrow A_t \ (\text{when } t \le T_A) \longrightarrow R_{t+1} \longrightarrow (Y_t, D_t).
$$
Here $L_t$ denotes covariates measured at the start of interval $t$, with baseline history $H_1 = L_1$, recorded pre-exposure history $H_t = (H_{t-1}, A_{t-1}, L_t)$ for $2 \le t \le T_A + 1$, and $H_t = (H_{t-1}, L_t)$ for $t > T_A + 1$. Write $v_t$ for a realised value of $H_t$ so that history values remain distinct from the horizon index $h$. Set $R_1 = 1$, $Y_0 = 0$ and $D_0 = 0$ for every baseline-eligible participant.

The binary indicator $Y_t \in \{0, 1\}$ equals $1$ if the event of interest has occurred by the end of interval $t$ and $0$ otherwise. The optional binary indicator $D_t \in \{0, 1\}$ equals $1$ if a competing event has occurred by the end of interval $t$ and $0$ otherwise (set $D_t \equiv 0$ when no competing event is declared). Both events are monotone absorbing and mutually exclusive: once $Y_s = 1$, every later non-missing value satisfies $Y_t = 1$ and $D_t = 0$; once $D_s = 1$, every later non-missing value satisfies $D_t = 1$ and $Y_t = 0$; and simultaneous $Y_t = D_t = 1$ in the same interval is rejected during validation so that investigators explicitly resolve interval ties or declare a composite endpoint before estimation.

Define the *at-risk* indicator $E_t$ entering interval $t$ and the *completed-interval* indicator $F_t$ at the end of interval $t$ inductively:
$$
E_1 = 1,
\qquad
F_t =
\begin{cases}
R_{t+1}, & E_t = 1,\\
0, & E_t = 0,
\end{cases}
\qquad
E_{t+1} =
\begin{cases}
\mathbf{1}\{Y_t = 0,\, D_t = 0\}, & F_t = 1,\\
0, & F_t = 0.
\end{cases}
$$
Because $R_{t+1}$ is inspected only when $E_t = 1$, and $(Y_t, D_t)$ are inspected only when $F_t = 1$, post-exit cells are never read and may be missing after censoring or absorption. By construction, the risk sets are nested:
$$
1 = E_1 \ge F_1 \ge E_2 \ge F_2 \ge \dots \ge E_\tau \ge F_\tau.
$$
Because no separate censoring node separates $(Y_t, D_t)$ from $(L_{t+1}, A_{t+1})$, observing $F_t = 1$ guarantees complete ascertainment of $(Y_t, D_t)$ and, whenever $Y_t = D_t = 0$ and $t < \tau$, complete ascertainment of $(L_{t+1}, A_{t+1})$ (and $R_{t+2}$). Data validation fails closed on non-monotone censoring before absorption ($E_t = 1, R_{t+1} = 0$ followed by any $R_{s+1} = 1$), on an observed event or competing event coded alongside $R_{t+1} = 0$ (preventing deaths from being silently relabelled as dropout), on missing $(Y_t, D_t)$ when censoring is omitted, and on post-absorption reversals in non-missing later event indicators.

Let $w = w(L_1) > 0$ be a known baseline weight depending only on declared baseline covariates in $L_1$, with finite positive expectation $\mu_w = E_P[w]$ under the baseline-eligible participant law $P$ (or the pooled-participant law induced by independent clusters, as in [Mathematical foundations, M1 and M5](mathematics.md)). For a policy $d = (d_1, \dots, d_{T_A})$ and continued observation $\bar R = 1$, let $Y_h^{d, \bar R = 1}$ denote the counterfactual cumulative event indicator at horizon $h \in \{1, \dots, \tau\}$.

The primary causal estimand on the cumulative-incidence scale is
$$
\theta_d^{\mathrm{CI}}(h) = \frac{E_P\!\left\{w(L_1)\, Y_h^{d, \bar R = 1}\right\}}{\mu_w}.
$$
The complementary event-free probability is
$$
\theta_d^{\mathrm{S}}(h) = 1 - \theta_d^{\mathrm{CI}}(h) = \frac{E_P\!\left\{w(L_1)\,(1 - Y_h^{d, \bar R = 1})\right\}}{\mu_w}.
$$
When no competing event is declared ($D_t \equiv 0$), $\theta_d^{\mathrm{S}}(h)$ is the all-cause survival probability $P_w(T^d > h)$ and $\theta_d^{\mathrm{CI}}(h)$ is the cumulative risk $P_w(T^d \le h)$. When a competing event is declared, $\theta_d^{\mathrm{CI}}(h)$ is the *cause-specific cumulative incidence* (the total policy effect on the event of interest without intervening to eliminate the competing event), and $\theta_d^{\mathrm{S}}(h)$ is the probability of remaining free of the event of interest through interval $h$ (either alive and event-free or having experienced the competing event first). Competing events are never relabelled as right-censoring: censoring at death would target a hypothetical controlled direct effect eliminating death, which requires distinct scientific justification and stronger assumptions.

For a comparison policy $e$ (by default the natural course, permitted only when $T_A \ge 1$) on the same baseline population, paired horizon contrasts are the cumulative-incidence difference $\Delta^{\mathrm{CI}}(h) = \theta_d^{\mathrm{CI}}(h) - \theta_e^{\mathrm{CI}}(h)$, the event-free (or survival) difference $\Delta^{\mathrm{S}}(h) = \theta_d^{\mathrm{S}}(h) - \theta_e^{\mathrm{S}}(h) = -\Delta^{\mathrm{CI}}(h)$, the cumulative-incidence risk ratio $\mathrm{RR}^{\mathrm{CI}}(h) = \theta_d^{\mathrm{CI}}(h) / \theta_e^{\mathrm{CI}}(h)$, and the survival ratio (labelled *event-free ratio* when competing events are declared) $\mathrm{RR}^{\mathrm{S}}(h) = \theta_d^{\mathrm{S}}(h) / \theta_e^{\mathrm{S}}(h)$. Ratio estimates and intervals are undefined whenever either arm estimate on that scale is non-positive.

For a contiguous horizon grid $h = 1, \dots, \tau$ with fixed positive interval widths $\Delta_1, \dots, \Delta_\tau > 0$ (default $\Delta_h = 1$), define the discrete right-endpoint restricted mean time lost (RMTL) to the event of interest and, strictly in the absence of competing events ($D_t \equiv 0$), the discrete right-endpoint restricted mean survival time (RMST):
$$
\mathrm{RMTL}_d(\tau) = \sum_{h=1}^\tau \Delta_h\, \theta_d^{\mathrm{CI}}(h),
\qquad
\mathrm{RMST}_d(\tau) = \sum_{h=1}^\tau \Delta_h\, \theta_d^{\mathrm{S}}(h) = \sum_{h=1}^\tau \Delta_h - \mathrm{RMTL}_d(\tau) \quad (D_t \equiv 0).
$$
Under equal unit widths $\Delta_h = 1$, right-endpoint RMST equals $E_w[\sum_{h=1}^\tau \mathbf{1}\{T^d > h\}] = E_w[\min(T^d - 1, \tau)]$, counting the full interval in which an event occurs as time lost (so $\mathrm{RMST}_d(\tau) + \mathrm{RMTL}_d(\tau) = \sum_h \Delta_h$ identically, whereas the left-endpoint convention $\sum_{h=1}^\tau \Delta_h S_d(h-1)$ with $S_d(0)=1$ differs in a paired contrast by $\Delta\,\Delta^{\mathrm{S}}(\tau)$ under equal widths). Output tables label these quantities explicitly as right-endpoint discrete summaries. When competing events are present, only cause-specific $\mathrm{RMTL}_d(\tau)$ is computed and RMST is withheld, because $\sum_h \Delta_h - \mathrm{RMTL}_d(\tau)$ counts post-competing-event intervals as event-free time rather than all-cause survival.

## S2. Identification boundary

For any horizon $h \in \{1, \dots, \tau\}$ and interval $t \in \{1, \dots, h\}$, write $d_{t..h}$ for the tail policy applied from interval $t$ through $\min(h, T_A)$ (empty if $t > T_A$), $\bar R_{t..h} = 1$ for continued observation from interval $t$ through $h$, $Y_h^{(a_t, d_{t+1..h}), \bar R_{t..h} = 1}$ for the continuation counterfactual that sets exposure at interval $t$ to $a_t$ (when $t \le T_A$), follows $d_{t+1..h}$ thereafter and prevents censoring from $t$ onward (keeping earlier history $\bar A_{t-1}$ at its realised value), and $Y_h^{(d_{t..h}), \bar R_{t..h} = 1}$ for the continuation counterfactual that applies $d_{t..h}$ from $t$ onward. Write $N_s^{(a_t, d_{t+1..s-1}), \bar R_{t..s-1} = 1}$ for the corresponding future natural exposure at $s \in \{t + 1, \dots, \min(h, T_A)\}$.

Causal identification of $\theta_d^{\mathrm{CI}}(h)$ requires five conditions for every interval $t \in \{1, \dots, h\}$:

1. *Consistency and absorbing exclusivity.* Whenever observed exposures and observation indicators match an intervention from interval $t$ through $h$, observed covariates and outcomes equal their counterfactual counterparts, with $Y_s D_s = 0$ and monotone absorption once either event occurs.
2. *Sequential treatment exchangeability on the at-risk set.* For each exposure interval $t \le \min(h, T_A)$, conditional on $(H_t, E_t = 1)$, the natural exposure $A_t$ satisfies the strong sequential randomisation condition of [Díaz et al.](https://arxiv.org/html/2006.01366v3) and the [Williams–Díaz identification erratum](https://pmc.ncbi.nlm.nih.gov/articles/PMC13155344/) (or an explicitly justified Richardson–Robins SWIG modularity condition) with respect to the continuation counterfactuals $(L_{t+1..h}, N_{t+1..\min(h, T_A)}, Y_{t..h}, D_{t..h})$ indexed by $(a_t, d_{t+1..h}, \bar R_{t..h} = 1)$ across all supported $a_t$.
3. *Sequential censoring exchangeability on the at-risk set.* For each $t \le \min(h, T_A)$ and each $a_t$ in the support of $g_t^d(\cdot \mid H_t)$, conditional on $(A_t = a_t, H_t, E_t = 1)$, remaining uncensored $R_{t+1}$ is independent of the continuation counterfactuals $(L_{t+1..h}, N_{t+1..\min(h, T_A)}, Y_{t..h}, D_{t..h})$ under $(a_t, d_{t+1..h}, \bar R_{t..h} = 1)$ (and for $t > T_A$, conditional on $(H_t, E_t = 1)$, $R_{t+1}$ is independent of the continuation counterfactuals under $\bar R_{t..h} = 1$). Stating exchangeability for the fixed-$a_t$ continuation rules out censoring that depends on the outcome under the observed exposure $A_t$ while appearing independent of $Y^{d(A_t)}$. No independence between $Y_t$ and $D_t$ is required: competing events may share arbitrary unmeasured causes with the event of interest.
4. *Exposure and censoring positivity.* For every history $v_t$ reachable under $(d, \bar R = 1)$ with $E_t = 1$: when $t \le T_A$, $g_t^d(\cdot \mid v_t)$ is absolutely continuous with respect to $g_t(\cdot \mid v_t)$ and $q_t(a, v_t) = P(R_{t+1} = 1 \mid A_t = a, H_t = v_t, E_t = 1) > 0$ for $g_t^d(\cdot \mid v_t)$-almost every $a$; when $t > T_A$, $q_t(v_t) = P(R_{t+1} = 1 \mid H_t = v_t, E_t = 1) > 0$. Asymptotic rate conditions further require uniform positivity bounds ($q_t \ge \varepsilon > 0$ and bounded $r_t^d$).
5. *No interference and declared weight meaning.* Known baseline weights $w(L_1) > 0$ depending only on $L_1$ tilt the baseline-eligible cohort as in [M1 and M5](mathematics.md); independent-cluster asymptotics require finite second moments of weighted cluster totals.

On $E_t = 1$, all earlier indicators satisfy $Y_1 = \dots = Y_{t-1} = 0$ and $D_1 = \dots = D_{t-1} = 0$ identically, so prior event indicators are constant on the at-risk population and carry no additional information beyond $H_t$ and $E_t = 1$.

## S3. Exposure laws, censoring laws and step factors

Among participants with $E_t = 1$, define:
- for $t \le T_A$, the exposure law $g_t(a \mid v_t) = P(A_t = a \mid H_t = v_t, E_t = 1)$ (or density for continuous exposures) and the policy ratio $r_t^d(a, v_t) = dg_t^d(a \mid v_t) / dg_t(a \mid v_t)$ computed by exact finite-domain pushforward (discrete) or paired binary density-ratio classification (continuous);
- for $t > T_A$, no exposure model is fitted and $r_t^d \equiv 1$;
- the censoring probability $q_t(a, v_t) = P(R_{t+1} = 1 \mid A_t = a, H_t = v_t, E_t = 1)$ (conditioning on $H_t$ alone when $t > T_A$). When the training risk set $E_t = 1$ is non-empty and $R_{t+1} = 1$ for every row in that training partition, $q_t \equiv 1$ without fitting a degenerate classifier. If $E_t = 1$ is empty in a training partition while held-out rows reach interval $t$, estimation fails closed with an explicit support error; if $E_t = 1$ is globally empty across the cohort, interval $t$ is structurally unreached and skipped.

The raw joint step factor for interval $t \in \{1, \dots, h\}$ is
$$
J_t^d =
\begin{cases}
\dfrac{r_t^d(A_t, H_t)}{q_t(A_t, H_t)}, & F_t = 1,\\
0, & F_t = 0.
\end{cases}
$$
Zero entries arise from five mutually exclusive states tracked separately in diagnostics via the carried-forward exit state: censored at interval $t$ ($E_t = 1, R_{t+1} = 0$), unreached after earlier censoring, absorbed earlier by the event of interest ($Y_{s} = 1$ for some $s < t$), absorbed earlier by a competing event ($D_s = 1$ for some $s < t$), or a policy-induced zero ($F_t = 1, r_t^d = 0$).

A key computational property follows immediately: **for a fixed survival cohort, outer/inner partition and policy, the raw stage-one quantities $(g_t, q_t, r_t^d, J_t^d)$ at interval $t$ do not depend on the target horizon $h \ge t$.** Estimating a multi-horizon survival curve across $\mathcal{H} \subseteq \{1, \dots, \tau\}$ therefore fits $(g_t, q_t)$ once per occasion and partition rather than separately for each horizon.

When trimming is enabled ($p < 1$), `margot-rs` supports all three existing `trim_scope` rules, with **`per_occasion_positive` as the survival default**:
- `per_occasion_positive` (survival default): type-7 quantile at $p$ over strictly positive raw step factors separately within each interval $t$. Absorption does not dilute the quantile, and capped step factors $\widetilde J_t^d$ remain invariant across all horizons $h \ge t$ on the same partition. An empty positive pool at occasion $t$ leaves its zero factors untouched (no cap applied).
- `pooled_positive`: type-7 quantile at $p$ over strictly positive raw step factors pooled across $t = 1, \dots, h$, recomputed per horizon $h$ and per training/final partition.
- `pooled_all`: type-7 quantile at $p$ over all $m = n \times h$ raw step factors for horizon $h$, including structural zeros from censoring and prior absorption (matching CRAN `lmtp`'s per-horizon pooling). With $z_h$ zeros ($\pi_h = z_h / m$), this approximates the positive-factor quantile at level $(p - \pi_h)/(1 - \pi_h)$, tightens as absorption accumulates, and collapses to $0$ in finite samples whenever $z_h - 1 \ge (m - 1) p$ (asymptotically $\pi_h > p$). Consistent with [M7](mathematics.md), `margot-rs` records $\pi_h$ and the effective positive-quantile level per horizon, and fails closed on a zero cap (regularisation degeneracy).

Final cohort caps are never fed back into training partitions; within every outer or nested training split, caps are estimated strictly from that split's raw step factors.

## S4. Backward SDR recursion and sequential double robustness

Fix a target horizon $h \in \{1, \dots, \tau\}$ and policy $d$. We derive the recursion directly on the cumulative-incidence scale $\Phi_t^{d,(h)}$ so that $h = 1$ and $h > 1$ obey one uniform equation with no special-case sign flip at $h = 1$.

For each interval $t = h, h - 1, \dots, 1$, define the downstream response on the completed-interval risk set $F_t = 1$:
$$
\Psi_{t+1}^{d,(h)} =
\begin{cases}
Y_h, & t = h,\\
1, & t < h \text{ and } Y_t = 1,\\
0, & t < h \text{ and } D_t = 1,\\
\Phi_{t+1}^{d,(h)}, & t < h \text{ and } Y_t = 0,\, D_t = 0 \quad (\text{equivalently } E_{t+1} = 1).
\end{cases}
$$
Define the population sequential regression on $F_t = 1$:
$$
Q_t^{d,(h)}(a, v_t) = E_P\!\left[\Psi_{t+1}^{d,(h)} \mid A_t = a, H_t = v_t, F_t = 1\right]
$$
(omitting $A_t$ when $t > T_A$). For every participant with $E_t = 1$, define the backward augmented score:
$$
\Phi_t^{d,(h)} =
\begin{cases}
Q_t^{d,(h)}\!\left(d_t(A_t, H_t), H_t\right) + J_t^d\!\left\{\Psi_{t+1}^{d,(h)} - Q_t^{d,(h)}(A_t, H_t)\right\}, & F_t = 1,\\
Q_t^{d,(h)}\!\left(d_t(A_t, H_t), H_t\right), & E_t = 1 \text{ and } R_{t+1} = 0.
\end{cases}
$$
When $t > T_A$, $Q_t^{d,(h)}(d_t(A_t, H_t), H_t)$ and $Q_t^{d,(h)}(A_t, H_t)$ both simplify to $Q_t^{d,(h)}(H_t)$. During score evaluation, whenever $J_t^d = 0$, the residual branch is skipped without multiplying by $\Psi_{t+1}^{d,(h)}$ (while rows with $F_t = 1$ and $r_t^d = 0$ still retain their $\widehat\Psi_{t+1}^{d,(h)}$ target for fitting $\widehat Q_t^{d,(h)}$). Because $E_1 = 1$ for every baseline-eligible participant, $\Phi_1^{d,(h)}$ is defined for the entire baseline cohort.

For example, consider two intervals ($\tau = h = 2$) with a competing event $D_t$. A participant who experiences the event of interest in interval $1$ ($F_1 = 1, Y_1 = 1, D_1 = 0$) contributes $\Psi_2^{d,(2)} = 1$ to the regression $Q_1^{d,(2)}$ and to $\Phi_1^{d,(2)}$, and exits the interval-$2$ risk set. A participant who dies of a competing cause in interval $1$ ($F_1 = 1, Y_1 = 0, D_1 = 1$) contributes $\Psi_2^{d,(2)} = 0$ to $Q_1^{d,(2)}$ and $\Phi_1^{d,(2)}$, and likewise exits the interval-$2$ risk set. A participant who drops out before observing $(Y_1, D_1)$ ($E_1 = 1, R_2 = 0$) contributes only $Q_1^{d,(2)}(d_1(A_1, H_1), H_1)$ to $\Phi_1^{d,(2)}$ without reading any interval-$2$ variable. Only participants observed event-free and competing-risk-free at interval $1$ ($E_2 = 1$) proceed to interval $2$.

**Proposition 1 (Statistical g-functional, causal identification and survival duality).**
1. *Statistical g-functional.* Define $m_h(a, v_h) = E_P[Y_h \mid A_h = a, H_h = v_h, F_h = 1]$ and recursively for $t = h - 1, \dots, 1$,
   $$
   \mu_{t+1}(v_{t+1}) = \int m_{t+1}(a, v_{t+1})\, dg_{t+1}^d(a \mid v_{t+1}),
   $$
   $$
   m_t(a, v_t) = E_P\!\left[\mathbf{1}\{Y_t = 1\} + \mathbf{1}\{Y_t = 0, D_t = 0\}\,\mu_{t+1}(H_{t+1}) \;\middle|\; A_t = a, H_t = v_t, F_t = 1\right],
   $$
   (omitting $a$ and the integral over $g_s^d$ whenever $s > T_A$). Under uncapped oracle laws $(g_t, q_t)$ and regressions $Q_t^{d,(h)} = m_t$, we have $E_P[\Phi_t^{d,(h)} \mid H_t = v_t, E_t = 1] = \mu_t(v_t)$ for every $t \in \{1, \dots, h\}$, so $E_P[w \Phi_1^{d,(h)}] / \mu_w = E_P[w \mu_1(L_1)] / \mu_w$.
2. *Causal identification.* Under S2, for every $t \in \{1, \dots, h\}$ and reachable $(a, v_t)$ with $E_t = 1$, $m_t(a, v_t) = P(Y_h^{(a, d_{t+1..h}), \bar R_{t..h} = 1} = 1 \mid A_t = a, H_t = v_t, E_t = 1)$ (or without $a$ when $t > T_A$) and $\mu_t(v_t) = P(Y_h^{(d_{t..h}), \bar R_{t..h} = 1} = 1 \mid H_t = v_t, E_t = 1)$. Setting $t = 1$ and weighting by $w(L_1)$ yields $E_P[w \Phi_1^{d,(h)}] / \mu_w = \theta_d^{\mathrm{CI}}(h)$.
3. *Survival duality.* Defining $\Phi_t^{\mathrm{S}, d,(h)} = 1 - \Phi_t^{d,(h)}$ yields the exact survival-scale recursion with terminal response $1 - Y_h$, absorbing boundary $0$ when $Y_t = 1$ and $1$ when $D_t = 1$, and $E_P[w \Phi_1^{\mathrm{S}, d,(h)}] / \mu_w = \theta_d^{\mathrm{S}}(h)$.

**Proof.** For (1), at any $t \in \{1, \dots, h\}$, the residual $\Psi_{t+1}^{d,(h)} - Q_t^{d,(h)}(A_t, H_t)$ has conditional mean zero given $(A_t, H_t, F_t = 1)$ by definition of $Q_t^{d,(h)}$, so $E_P[\Phi_t^{d,(h)} \mid H_t, E_t = 1] = \int Q_t^{d,(h)}(a, H_t)\, dg_t^d(a \mid H_t)$. At $t = h$, $\Psi_{h+1}^{d,(h)} = Y_h$, so $Q_h^{d,(h)} = m_h$ and $E_P[\Phi_h^{d,(h)} \mid H_h, E_h = 1] = \mu_h(H_h)$. For $t < h$, partitioning $F_t = 1$ into $\{Y_t = 1\} \sqcup \{D_t = 1\} \sqcup \{Y_t = 0, D_t = 0\}$ and applying the induction hypothesis on $\{F_t = 1, Y_t = 0, D_t = 0\} = \{E_{t+1} = 1\}$ gives $Q_t^{d,(h)} = m_t$ and $E_P[\Phi_t^{d,(h)} \mid H_t, E_t = 1] = \mu_t(H_t)$. Since $w(L_1)$ is $H_1$-measurable, $E_P[w \Phi_1^{d,(h)}] = E_P[w \mu_1(L_1)]$.

For (2), induct backward from $t = h$. At $t = h$, S2.1 (consistency) and S2.3 (censoring exchangeability for the fixed-$a$ continuation) give $m_h(a, v_h) = P(Y_h^{(a), \bar R_h = 1} = 1 \mid A_h = a, H_h = v_h, E_h = 1)$. When $h \le T_A$, S2.2 (sequential treatment exchangeability) and S2.4 (positivity) justify integrating $m_h(a, v_h)$ against $g_h^d(a \mid v_h)$ (equivalently evaluating $m_h(d_h(A_h, v_h), v_h)$ under $g_h$, following Theorem 2 of Díaz et al. and the Williams–Díaz erratum) to obtain $\mu_h(v_h) = P(Y_h^{(d_h), \bar R_h = 1} = 1 \mid H_h = v_h, E_h = 1)$; when $h > T_A$, $\mu_h(v_h) = m_h(v_h)$ directly. For $t < h$, by the induction hypothesis $\mu_{t+1}(H_{t+1}) = P(Y_h^{(d_{t+1..h}), \bar R_{t+1..h} = 1} = 1 \mid H_{t+1}, E_{t+1} = 1)$. Under absorbing exclusivity and consistency (S2.1), on $F_t = 1$ the continuation indicator equals $1$ when $Y_t = 1$ and $0$ when $D_t = 1$. Conditioning on $(A_t = a, H_t = v_t, F_t = 1)$ and dropping $R_{t+1} = 1$ via S2.3 gives $m_t(a, v_t) = P(Y_h^{(a, d_{t+1..h}), \bar R_{t..h} = 1} = 1 \mid A_t = a, H_t = v_t, E_t = 1)$. Applying S2.2 (when $t \le T_A$) yields $\mu_t(v_t) = P(Y_h^{(d_{t..h}), \bar R_{t..h} = 1} = 1 \mid H_t = v_t, E_t = 1)$. At $t = 1$, $E_1 = 1$ and $H_1 = L_1$, giving $\theta_d^{\mathrm{CI}}(h)$.

For (3), substituting $Q_t^{\mathrm{S}} = 1 - Q_t^{d,(h)}$ and $\Psi_{t+1}^{\mathrm{S}} = 1 - \Psi_{t+1}^{d,(h)}$ gives
$$
(1 - Q_t(d_t)) + J_t^d\{(1 - \Psi_{t+1}) - (1 - Q_t(A_t))\}
= 1 - \left[Q_t(d_t) + J_t^d\{\Psi_{t+1} - Q_t(A_t)\}\right],
$$
proving the exact affine duality $\Phi_t^{\mathrm{S}, d,(h)} = 1 - \Phi_t^{d,(h)}$. $\square$

**Proposition 2 (One-step error propagation and sequential double robustness).** Hold all fitted nuisance functions $(\widehat g_s, \widehat q_s, \widehat Q_s^{d,(h)})_{s=t}^h$ fixed on a training partition and evaluate on an independent unit with $E_t = 1$. Let $\widehat\Psi_{t+1}^{d,(h)}$ denote the fitted downstream response on $F_t = 1$, let $m_t^*(a, v_t) = E_P[\widehat\Psi_{t+1}^{d,(h)} \mid A_t = a, H_t = v_t, F_t = 1]$, and let $\widehat j_t(a, v_t)$ denote the fitted step factor used on $F_t = 1$. Then
$$
E_P\!\left[\widehat\Phi_t^{d,(h)} - \Phi_t^{d,(h)} \mid H_t, E_t = 1\right]
= \int P(Y_t = 0, D_t = 0 \mid a, H_t, F_t = 1)\, E_P\!\left[\widehat\Phi_{t+1}^{d,(h)} - \Phi_{t+1}^{d,(h)} \mid a, H_t, E_{t+1} = 1\right]\, dg_t^d(a \mid H_t)
+ \int (q_t \widehat j_t - r_t^d)(m_t^* - \widehat Q_t^{d,(h)})\, dg_t(a \mid H_t),
$$
where the first term is identically zero at $t = h$, and when $t > T_A$ the integrals simplify to point evaluation with $r_t^d = 1$.

**Proof.** Averaging the fitted score over $(A_t, R_{t+1})$ given $(H_t, E_t = 1)$ gives $\int \widehat Q_t\, dg_t^d + \int q_t \widehat j_t (m_t^* - \widehat Q_t)\, dg_t$. Adding and subtracting $\int m_t^*\, dg_t^d$ and subtracting $\int Q_t\, dg_t^d$ produces $\int (m_t^* - Q_t)\, dg_t^d + \int (q_t \widehat j_t - r_t^d)(m_t^* - \widehat Q_t)\, dg_t$. At $t = h$, $\widehat\Psi_{h+1} = \Psi_{h+1} = Y_h$, so $m_h^* = Q_h$. For $t < h$, $\widehat\Psi_{t+1} - \Psi_{t+1}$ equals $0$ on both $\{Y_t = 1\}$ and $\{D_t = 1\}$, and equals $\widehat\Phi_{t+1} - \Phi_{t+1}$ on $\{Y_t = 0, D_t = 0\}$, yielding the attenuation factor $P(Y_t = 0, D_t = 0 \mid a, H_t, F_t = 1)$. $\square$

Proposition 2 shows that under uncapped factors ($\widehat j_t = \widehat r_t^d / \widehat q_t$), the current-interval bias vanishes whenever either $(g_t, q_t)$ is consistent on $E_t = 1$ (so $q_t \widehat j_t = r_t^d$) or $\widehat Q_t^{d,(h)}$ recovers $m_t^*$ on $F_t = 1$, while downstream error is attenuated by the event-free retention probability. Under persistent trimming ($p < 1$ with binding cap), $q_t \widehat j_t$ need not equal $r_t^d$ even with oracle mechanisms, so mechanism-side cancellation is lost at capped rows and accuracy there rests on $\widehat Q_t^{d,(h)}$.

In finite-sample fitting, the terminal regression $Q_h^{d,(h)}$ uses binary loss on $Y_h \in \{0, 1\}$; if $Y_h$ is constant ($0$ or $1$) across every $F_h = 1$ training row (common at early horizons with rare events), the engine emits that constant probability directly instead of calling a binary learner on a single-class response. If $E_t = 1$ is non-empty in a training fold while $F_t = 1$ is empty (complete censoring in that interval), estimation fails closed. Earlier regressions $Q_t^{d,(h)}$ ($t < h$) use real-valued loss on $\widehat\Psi_{t+1}^{d,(h)}$ because the augmented score can lie outside $[0, 1]$. Outer cross-fitting (shared across all horizons $\mathcal{H}$) and inner nested target construction (`nesting_depth_limit`) follow the isolation rules of [M4](mathematics.md) and [t-wave generalisation](../design/t-wave-generalisation.md).

## S5. Weighted and clustered inference, RMST/RMTL and monotone projection

For each requested horizon $h \in \mathcal{H}$, the point estimate and weighted cluster-robust influence-function estimator follow [M5](mathematics.md) verbatim with $\hat\phi_i^{d,(h)} = \widehat\Phi_{i,1}^{d,(h)}$:
$$
\hat\theta_d^{\mathrm{CI}}(h) = \frac{\sum_{i=1}^n w_i \hat\phi_i^{d,(h)}}{S_w},
\qquad
U_k^{d,(h)} = \sum_{i : c(i) = k} w_i \left(\hat\phi_i^{d,(h)} - \hat\theta_d^{\mathrm{CI}}(h)\right),
$$
with $S_w = \sum_i w_i$ and cluster covariance
$$
\widehat{\mathrm{Cov}}\!\left(\hat\theta_d^{\mathrm{CI}}(h),\, \hat\theta_e^{\mathrm{CI}}(h')\right)
= \frac{K}{K - 1} \frac{\sum_{k=1}^K \left(U_k^{d,(h)} - \bar U^{d,(h)}\right)\left(U_k^{e,(h')} - \bar U^{e,(h')}\right)}{S_w^2}.
$$
Setting $h = h'$ gives paired variance and contrasts at horizon $h$, including log-scale delta-method intervals for $\mathrm{RR}^{\mathrm{CI}}(h)$ and $\mathrm{RR}^{\mathrm{S}}(h)$ whenever both arm estimates on that scale are strictly positive. Under independent participant sampling ($K = n$), each cluster is a singleton.

Regularisation status from [M7](mathematics.md) and [v0.2 trimming](../design/v0-2-trimming-positivity-kernels.md) applies uniformly to all horizon estimates, contrasts, ratios and restricted-time summaries: uncapped runs ($p = 1$) carry asymptotic causal Wald intervals under the stated nuisance-rate and moment conditions, whereas trimmed runs ($p < 1$) record `trim_binding_warning` and label intervals `approximate_binding_trim` whenever more than 1% of positive completed step factors at any occasion exceed the fitted cap.

**Proposition 3 (Influence-function inference for right-endpoint RMTL and RMST).** When contiguous prefix horizons $h = 1, \dots, H$ ($H \le \tau$) are estimated on the same baseline cohort and outer partition with fixed positive widths $\Delta_1, \dots, \Delta_H > 0$, the plug-in right-endpoint RMTL estimator (and, strictly when $D_t \equiv 0$, the right-endpoint RMST estimator)
$$
\widehat{\mathrm{RMTL}}_d(H) = \sum_{h=1}^H \Delta_h\, \hat\theta_d^{\mathrm{CI}}(h),
\qquad
\widehat{\mathrm{RMST}}_d(H) = \sum_{h=1}^H \Delta_h\, \hat\theta_d^{\mathrm{S}}(h) \quad (D_t \equiv 0)
$$
have participant augmented scores
$$
\hat\phi_i^{\mathrm{RMTL}, d} = \sum_{h=1}^H \Delta_h\, \hat\phi_i^{d,(h)},
\qquad
\hat\phi_i^{\mathrm{RMST}, d} = \sum_{h=1}^H \Delta_h\left(1 - \hat\phi_i^{d,(h)}\right) \quad (D_t \equiv 0).
$$
Passing these linear scores into the weighted cluster-robust estimator of [M5](mathematics.md) yields influence-function-based cross-horizon variance and paired-contrast intervals for $\mathrm{RMTL}_d(H) - \mathrm{RMTL}_e(H)$ and (when $D_t \equiv 0$) $\mathrm{RMST}_d(H) - \mathrm{RMST}_e(H)$.

**Proof.** Linearity of weighted averages and of the efficient influence function under finite-dimensional linear combinations gives $D_i(\sum_h \Delta_h \theta_d(h)) = \sum_h \Delta_h D_i(\theta_d(h)) = \frac{w_i}{\bar w}(\hat\phi_i^{\mathrm{RMTL}, d} - \widehat{\mathrm{RMTL}}_d(\tau))$. Subtracting arm scores before centring accounts for both within-participant and within-cluster cross-horizon covariance. $\square$

### Monotone (isotonic) curve projection

Because unconstrained SDR horizon estimates can exhibit small finite-sample non-monotonicity ($\hat\theta_d^{\mathrm{CI}}(h) < \hat\theta_d^{\mathrm{CI}}(h-1)$) or drift slightly outside $[0, 1]$, `margot-rs` optionally computes the Euclidean projection onto the bounded monotone polytope $\{x \in [0, 1]^m : 0 \le x_1 \le \dots \le x_m \le 1\}$ via the pool-adjacent-violators algorithm (PAVA) followed by clamping to $[0, 1]$. Both raw and projected point estimates are preserved, together with a boolean indicator of whether projection changed any horizon. Ratios, RMTL and RMST are always computed from the raw SDR curve.

Inference qualification: when the true cumulative incidence is strictly increasing across every requested horizon ($0 < \theta_d^{\mathrm{CI}}(h_1) < \dots < \theta_d^{\mathrm{CI}}(h_m) < 1$), the unconstrained $\sqrt{K}$-consistent vector lies in the strict interior of the polytope with probability tending to $1$, so the projected estimator is asymptotically identical to the raw estimator and shares its influence-function variance. At a zero-increment boundary ($\theta_d^{\mathrm{CI}}(h_j) = \theta_d^{\mathrm{CI}}(h_{j-1})$) or boundary $0$ or $1$, the projection map is directionally differentiable rather than Hadamard differentiable, so naive raw-EIF intervals around projected points can mis-cover; `margot-rs` therefore attaches Wald intervals to the raw SDR curve and reports projected points alongside an explicit diagnostic indicator whenever projection binds.

## S6. Relationship to CRAN `lmtp 1.5.4`

The survival recursion in S3–S5 targets the same statistical functional as `lmtp::lmtp_survival()` and `lmtp::lmtp_sdr(..., outcome_type = "survival", compete = ...)` in CRAN `lmtp 1.5.4` (noting that finite-sample predictions may differ slightly when learners are not affine-equivariant between $Y$ and $1 - Y$), with five deliberate engineering and methodological refinements:

1. *Uniform horizon equation.* Working on the cumulative-incidence scale $Y_h$ and reporting event-free probability via $1 - \theta_d^{\mathrm{CI}}(h)$ removes the `h = 1` sign flip (`fix_surv_time1`) while maintaining exact affine duality from a single fit.
2. *Single-pass raw stage-one laws.* Fitting $(g_t, q_t)$ once per occasion and partition and reusing raw step factors across all horizons $h \ge t$ eliminates the $O(\tau^2)$ redundant propensity and censoring refits in `lmtp_survival()`.
3. *Strict isolation and absorption hygiene.* Post-exit cells are never read (`0 * NaN` safety), absorbed rows exit later propensity, censoring and regression risk sets, and non-monotone absorbing or censoring contradictions fail closed during validation.
4. *Weighted and clustered centring.* Cluster-robust standard errors centre inside baseline weights per [M5](mathematics.md), avoiding the uncentred handoff defect in `lmtp` issue 191.
5. *Joint RMTL/RMST inference and explicit projection tracking.* Cross-horizon influence-function covariance is computed in closed form, and raw estimates remain distinct from optional PAVA-projected curves.

## S7. Lean engine and R interface outline

To avoid code churn and duplication, survival reuses `margot-learners`, `margot-core`, `margot-data::policy`, `margot-data::factors`, `margot-engine::ensemble`, and `margot-sdr`'s weighted and clustered inference core. All Rust array indices below are 0-based ($j = t - 1 \in \{0, \dots, \tau - 1\}$):

- **`margot-data` (`survival.rs`):** `SurvivalCohortColumns` and `SurvivalCohort` validate the absorbing trajectory, derive inductive $(E_j, F_j)$ masks, allow any exposure prefix $0 \le T_A \le \tau$ (exposure present iff $j < T_A$), and expose `PredictionView` and `FoldAssignment` for `Role::Exposure(j)` ($j < T_A$), `Role::Observation(j)`, and `Role::Outcome(j)`. Ordinary non-survival contracts (`ObservationReason::Death | CompetingEvent` rejection) remain untouched.
- **`margot-sdr`:** One lean backward survival score builder (`survival_arm_scores`) feeds the existing `finish_paired` and `finish_single_arm` pipelines for cumulative incidence, survival / event-free probability, ratios, and linear RMTL / RMST scores (withholding RMST whenever competing events are declared), plus a compact `isotonic_pava_unit` helper.
- **`margot-engine` (`survival.rs` + `margot-rs run-survival`):** fixes outer folds once across all requested 1-based horizons $\mathcal{H} \subseteq \{1, \dots, \tau\}$, fits shared raw $(g_j, q_j)$ once over $j \in 0..\max(\mathcal{H})$ (with $g_j$ only for $j < \min(T_A, \max(\mathcal{H}))$), applies `per_occasion_positive` (default), `pooled_positive`, or `pooled_all` trimming per partition and horizon, runs backward SDR per $h \in \mathcal{H}$ with `nesting_depth_limit` isolation and constant-$Y_h$ rare-event handling, computes contiguous right-endpoint RMTL (and RMST when $D \equiv 0$) and optional PAVA projections, and writes a compact/eif/full JSON report.
- **R package (`r/margotrs`):**
  - `margotrs_lmtp_survival_spec(...)`: survival cohort specification accepting `events` ($Y_1 \dots Y_\tau$), optional `competing` ($D_1 \dots D_\tau$), `exposures` (`NULL` or length $1 \dots \tau$, discrete or continuous), `censoring` (`NULL` or length $\tau$), `baseline`, `time_varying` (length $\tau - 1$ or $\tau$), `weight`, `weight_mechanism`, `weight_dependencies`, and `cluster`.
  - `margotrs_lmtp_survival(...)`: estimates paired contrasts (requiring $T_A \ge 1$) or single-arm curves across `horizons` (default `seq_len(tau)`), paired cumulative-incidence differences, risk ratios, survival / event-free ratios, optional monotone PAVA projection, and contiguous right-endpoint RMTL (plus RMST when `competing = NULL`, with optional `interval_widths`); supports existing S3 accessors (`margotrs_effects()`, `margotrs_contrast()`, `margotrs_diagnostics()`, `margotrs_eif()`, `margotrs_read()`).
