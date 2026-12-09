# Discrete-time survival and competing risks under longitudinal modified treatment policies

Suppose an investigator tracks a baseline-eligible cohort over $\tau$ discrete intervals to estimate how a longitudinal modified treatment policy alters the probability of an event by horizon $h \in \{1, \dots, \tau\}$, when participants can drop out or experience a competing event such as death from another cause. Here, we derive the identification boundary, the backward sequentially doubly robust (SDR) recursion, the weighted and clustered influence-function inference for curves and restricted mean summaries, and the lean engine contract for `margot-rs`.

## S1. Variables, ordering and causal estimands

Consider $n$ baseline-eligible participants indexed by $i$ and $\tau \ge 1$ discrete follow-up intervals indexed by $t \in \{1, \dots, \tau\}$. Let $T_A \in \{0, 1, \dots, \tau\}$ denote the number of intervals carrying an exposure node: $T_A = \tau$ is a time-varying exposure across every interval, $T_A = 1$ is a baseline point exposure with longitudinal follow-up, and $T_A = 0$ is a censoring-only survival cohort with no exposure intervention.

Within each interval $t \in \{1, \dots, \tau\}$, the temporal order is
$$
L_t \longrightarrow A_t \ (\text{when } t \le T_A) \longrightarrow R_{t+1} \longrightarrow (Y_t, D_t).
$$
Here $L_t$ denotes covariates measured at the start of interval $t$, with baseline history $H_1 = L_1$ and recorded pre-exposure history $H_t = (H_{t-1}, A_{t-1}, L_t)$ for $t \le T_A + 1$ and $H_t = (H_{t-1}, L_t)$ for $t > T_A + 1$. Set $R_1 = 1$, $Y_0 = 0$ and $D_0 = 0$ for every baseline-eligible participant.

The binary indicator $Y_t \in \{0, 1\}$ equals $1$ if the event of interest has occurred by the end of interval $t$ and $0$ otherwise. The optional binary indicator $D_t \in \{0, 1\}$ equals $1$ if a competing event has occurred by the end of interval $t$ and $0$ otherwise (set $D_t \equiv 0$ when no competing event is declared). Both events are monotone absorbing and mutually exclusive: once $Y_s = 1$, every later value satisfies $Y_t = 1$ and $D_t = 0$; once $D_s = 1$, every later value satisfies $D_t = 1$ and $Y_t = 0$; and $Y_t D_t = 0$ at every observed interval.

Define the *at-risk* indicator entering interval $t$ and the *completed-interval* indicator at the end of interval $t$:
$$
E_t = R_t \mathbf{1}\{Y_{t-1} = 0,\, D_{t-1} = 0\},
\qquad
F_t = E_t R_{t+1}.
$$
At baseline $E_1 = 1$. Whenever a participant enters interval $t$ at risk ($E_t = 1$), $R_{t+1} \in \{0, 1\}$ records whether the participant remains uncensored through the end of interval $t$ so that $(Y_t, D_t)$ is observed. Censoring before absorption is monotone: if $E_t = 1$ and $R_{t+1} = 0$, the participant is unreached for all $s > t$ ($E_s = F_s = 0$). Once $Y_t = 1$ or $D_t = 1$ is observed at $F_t = 1$, the participant is absorbed ($E_s = F_s = 0$ for all $s > t$), so later covariates, exposures and censoring indicators are not required and never enter any model or recursion. The risk sets are therefore nested:
$$
1 = E_1 \ge F_1 \ge E_2 \ge F_2 \ge \dots \ge E_\tau \ge F_\tau.
$$

Let $w = w(L_1) > 0$ be a known baseline weight with finite positive expectation $\mu_w = E_P[w]$ under the baseline-eligible participant law $P$ (or the pooled-participant law induced by independent clusters, as in [Mathematical foundations, M1 and M5](mathematics.md)). For a policy $d = (d_1, \dots, d_{T_A})$ and continued observation $\bar R = 1$, let $Y_h^{d, \bar R = 1}$ denote the counterfactual cumulative event indicator at horizon $h \in \{1, \dots, \tau\}$.

The primary causal estimand on the cumulative-incidence scale is
$$
\theta_d^{\mathrm{CI}}(h) = \frac{E_P\!\left\{w(L_1)\, Y_h^{d, \bar R = 1}\right\}}{\mu_w}.
$$
The complementary event-free probability is
$$
\theta_d^{\mathrm{S}}(h) = 1 - \theta_d^{\mathrm{CI}}(h) = \frac{E_P\!\left\{w(L_1)\,(1 - Y_h^{d, \bar R = 1})\right\}}{\mu_w}.
$$
When no competing event is declared ($D_t \equiv 0$), $\theta_d^{\mathrm{S}}(h)$ is the all-cause survival probability $P_w(T^d > h)$ and $\theta_d^{\mathrm{CI}}(h)$ is the cumulative risk $P_w(T^d \le h)$. When a competing event is declared, $\theta_d^{\mathrm{CI}}(h)$ is the *cause-specific cumulative incidence* (total effect on the event of interest without intervening to eliminate the competing event), and $\theta_d^{\mathrm{S}}(h)$ is the probability of remaining free of the event of interest through interval $h$ (either alive and event-free or having experienced the competing event first). Competing events are never relabelled as right-censoring: censoring at death would target a hypothetical controlled direct effect eliminating death, which requires distinct scientific justification and stronger assumptions.

For a comparison policy $e$ (by default the natural course) on the same baseline population, paired horizon contrasts are the cumulative-incidence difference $\Delta^{\mathrm{CI}}(h) = \theta_d^{\mathrm{CI}}(h) - \theta_e^{\mathrm{CI}}(h)$, the event-free (survival) difference $\Delta^{\mathrm{S}}(h) = \theta_d^{\mathrm{S}}(h) - \theta_e^{\mathrm{S}}(h) = -\Delta^{\mathrm{CI}}(h)$, the cumulative-incidence risk ratio $\mathrm{RR}^{\mathrm{CI}}(h) = \theta_d^{\mathrm{CI}}(h) / \theta_e^{\mathrm{CI}}(h)$, and the survival (event-free) ratio $\mathrm{RR}^{\mathrm{S}}(h) = \theta_d^{\mathrm{S}}(h) / \theta_e^{\mathrm{S}}(h)$.

For a contiguous horizon grid $h = 1, \dots, \tau$ with fixed positive interval widths $\Delta_1, \dots, \Delta_\tau > 0$ (default $\Delta_h = 1$), define the discrete right-endpoint restricted mean time lost (RMTL) to the event of interest and, in the absence of competing events, the restricted mean survival time (RMST):
$$
\mathrm{RMTL}_d(\tau) = \sum_{h=1}^\tau \Delta_h\, \theta_d^{\mathrm{CI}}(h),
\qquad
\mathrm{RMST}_d(\tau) = \sum_{h=1}^\tau \Delta_h\, \theta_d^{\mathrm{S}}(h) = \sum_{h=1}^\tau \Delta_h - \mathrm{RMTL}_d(\tau).
$$
When competing events are present, only cause-specific $\mathrm{RMTL}_d(\tau)$ is reported; $\sum_{h=1}^\tau \Delta_h - \mathrm{RMTL}_d(\tau)$ is not all-cause RMST because it counts time after a competing event as event-free.

## S2. Identification boundary

Causal identification of $\theta_d^{\mathrm{CI}}(h)$ requires five conditions for every interval $t \in \{1, \dots, h\}$:

1. *Consistency and absorbing exclusivity.* For every participant whose observed exposure and observation history matches the regime through interval $t$, observed covariates and outcomes equal their counterfactual counterparts, with $Y_t^{d, \bar R = 1} D_t^{d, \bar R = 1} = 0$ and monotone absorption once either event occurs.
2. *Sequential treatment exchangeability on the at-risk set.* For each exposure interval $t \le \min(h, T_A)$, conditional on $(H_t, E_t = 1)$, the natural exposure distribution satisfies the strong sequential randomisation condition of [Díaz et al.](https://arxiv.org/html/2006.01366v3) and the [Williams–Díaz identification erratum](https://pmc.ncbi.nlm.nih.gov/articles/PMC13155344/) (or an explicitly justified Richardson–Robins SWIG modularity condition) with respect to future counterfactual covariates, natural exposures and absorbing outcomes $(L_{t+1..h}^d, N_{t+1..T_A}^d, Y_{t..h}^d, D_{t..h}^d)$.
3. *Sequential censoring exchangeability on the at-risk set.* Conditional on $(A_t, H_t, E_t = 1)$ (or $(H_t, E_t = 1)$ when $t > T_A$), remaining uncensored $R_{t+1}$ is independent of future counterfactuals $(Y_{t..h}^d, D_{t..h}^d, L_{t+1..h}^d, N_{t+1..T_A}^d)$. Crucially, no independence between $Y_t$ and $D_t$ is required: competing risks may share arbitrary unmeasured causes with the event of interest.
4. *Exposure and censoring positivity.* For every history $h_t$ reachable under $(d, \bar R = 1)$ with $E_t = 1$, the transformed exposure law $g_t^d(\cdot \mid h_t)$ is absolutely continuous with respect to $g_t(\cdot \mid h_t)$ when $t \le T_A$, and $q_t(a, h_t) = P(R_{t+1} = 1 \mid A_t = a, H_t = h_t, E_t = 1) > 0$.
5. *No interference and declared weight meaning.* Known baseline weights $w(L_1) > 0$ tilt the baseline-eligible cohort as in [M1 and M5](mathematics.md); independent-cluster asymptotics require finite second moments of weighted cluster totals.

Note that on $E_t = 1$, all earlier indicators satisfy $Y_1 = \dots = Y_{t-1} = 0$ and $D_1 = \dots = D_{t-1} = 0$ identically, so prior event indicators are constant on the at-risk population and carry no additional information beyond $H_t$ and $E_t = 1$.

## S3. Exposure laws, censoring laws and step factors

Among participants with $E_t = 1$, define:
- for $t \le T_A$, the exposure law $g_t(a \mid h) = P(A_t = a \mid H_t = h, E_t = 1)$ (or density for continuous exposures) and the policy ratio $r_t^d(a, h) = dg_t^d(a \mid h) / dg_t(a \mid h)$ computed by exact finite-domain pushforward (discrete) or paired binary density-ratio classification (continuous);
- for $t > T_A$, no exposure model is fitted and $r_t^d \equiv 1$;
- the censoring probability $q_t(a, h) = P(R_{t+1} = 1 \mid A_t = a, H_t = h, E_t = 1)$ (conditioning on $H_t$ alone when $t > T_A$). When $R_{t+1} = 1$ for every at-risk row in the training partition, $q_t \equiv 1$ without fitting a degenerate classifier.

The raw joint step factor for interval $t \in \{1, \dots, h\}$ is
$$
J_t^d =
\begin{cases}
\dfrac{r_t^d(A_t, H_t)}{q_t(A_t, H_t)}, & F_t = 1,\\
0, & F_t = 0.
\end{cases}
$$
A stored zero arises from five distinct states that diagnostics record separately: censored at interval $t$ ($E_t = 1, R_{t+1} = 0$), unreached after earlier censoring, absorbed earlier by the event of interest ($Y_{t-1} = 1$), absorbed earlier by a competing event ($D_{t-1} = 1$), or a policy-induced zero ($F_t = 1, r_t^d = 0$).

A key computational property follows immediately: **for a fixed survival cohort and policy, $(g_t, q_t, r_t^d, J_t^d)$ at interval $t$ does not depend on the target horizon $h \ge t$.** Estimating a full survival curve across $h = 1, \dots, \tau$ fits $(g_t, q_t)$ once per occasion and outer fold rather than $\tau - t + 1$ times.

When trimming is enabled ($p < 1$), `margot-rs` supports all three existing `trim_scope` rules:
- `pooled_all`: type-7 quantile at $p$ over all $n \times h$ raw step factors for horizon $h$, including structural zeros from censoring and prior absorption (matching CRAN `lmtp`'s per-horizon pooling);
- `pooled_positive`: type-7 quantile at $p$ over strictly positive step factors across $t = 1, \dots, h$, preventing early absorbing events from diluting the cap pool;
- `per_occasion_positive`: type-7 quantile at $p$ over strictly positive step factors separately within each interval $t$, which also makes capped step factors $\widetilde J_t^d$ invariant across horizons $h \ge t$.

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
Q_t^{d,(h)}(a, h_t) = E_P\!\left[\Psi_{t+1}^{d,(h)} \mid A_t = a, H_t = h_t, F_t = 1\right]
$$
(omitting $A_t$ when $t > T_A$). For every participant with $E_t = 1$, define the backward augmented score:
$$
\Phi_t^{d,(h)} =
\begin{cases}
Q_t^{d,(h)}\!\left(d_t(A_t, H_t), H_t\right) + J_t^d\!\left\{\Psi_{t+1}^{d,(h)} - Q_t^{d,(h)}(A_t, H_t)\right\}, & F_t = 1,\\
Q_t^{d,(h)}\!\left(d_t(A_t, H_t), H_t\right), & E_t = 1 \text{ and } R_{t+1} = 0.
\end{cases}
$$
When $t > T_A$, $Q_t^{d,(h)}(d_t(A_t, H_t), H_t)$ and $Q_t^{d,(h)}(A_t, H_t)$ both simplify to $Q_t^{d,(h)}(H_t)$. When $J_t^d = 0$, the residual branch is skipped without touching $\Psi_{t+1}^{d,(h)}$. Because $E_1 = 1$ for every baseline-eligible participant, $\Phi_1^{d,(h)}$ is defined for the entire baseline cohort.

For example, consider two intervals ($\tau = h = 2$) with a competing event $D_t$. A participant who experiences the event of interest in interval $1$ ($F_1 = 1, Y_1 = 1, D_1 = 0$) contributes $\Psi_2^{d,(2)} = 1$ to the regression $Q_1^{d,(2)}$ and to $\Phi_1^{d,(2)}$, and never appears in $g_2, q_2$ or $Q_2^{d,(2)}$. A participant who dies of a competing cause in interval $1$ ($F_1 = 1, Y_1 = 0, D_1 = 1$) contributes $\Psi_2^{d,(2)} = 0$ to $Q_1^{d,(2)}$ and $\Phi_1^{d,(2)}$, and likewise exits the interval-$2$ risk set. A participant who drops out before observing $(Y_1, D_1)$ ($E_1 = 1, R_2 = 0$) contributes only $Q_1^{d,(2)}(d_1(A_1, H_1), H_1)$ to $\Phi_1^{d,(2)}$ without evaluating any interval-$2$ variable. Only participants observed event-free and competing-risk-free at interval $1$ ($E_2 = 1$) proceed to interval $2$.

**Proposition 1 (Identification and survival duality).** Under S2, $E_P[\Phi_1^{d,(h)} \mid L_1] = P(Y_h^{d, \bar R = 1} = 1 \mid L_1)$ almost surely, so $E_P[w \Phi_1^{d,(h)}] / \mu_w = \theta_d^{\mathrm{CI}}(h)$. Furthermore, defining $\Phi_t^{\mathrm{S}, d,(h)} = 1 - \Phi_t^{d,(h)}$ yields the exact survival-scale recursion with terminal response $1 - Y_h$, absorbing boundary $0$ when $Y_t = 1$ and $1$ when $D_t = 1$, and $E_P[w \Phi_1^{\mathrm{S}, d,(h)}] / \mu_w = \theta_d^{\mathrm{S}}(h)$.

**Proof.** Fix $t \in \{1, \dots, h\}$ and condition on $(H_t, E_t = 1)$. By definition of $Q_t^{d,(h)}$ on $F_t = 1$, the residual $\Psi_{t+1}^{d,(h)} - Q_t^{d,(h)}(A_t, H_t)$ has conditional mean zero given $(A_t, H_t, F_t = 1)$, so $E_P[\Phi_t^{d,(h)} \mid H_t, E_t = 1] = \int Q_t^{d,(h)}(a, H_t)\, dg_t^d(a \mid H_t)$. At $t = h$, censoring exchangeability gives $Q_h^{d,(h)}(a, H_h) = P(Y_h^{d, \bar R = 1} = 1 \mid A_h = a, H_h, E_h = 1)$. For $t < h$, assuming inductively that $E_P[\Phi_{t+1}^{d,(h)} \mid H_{t+1}, E_{t+1} = 1] = P(Y_h^{d, \bar R = 1} = 1 \mid H_{t+1}, E_{t+1} = 1)$, partitioning $F_t = 1$ into $\{Y_t = 1\} \sqcup \{D_t = 1\} \sqcup \{Y_t = 0, D_t = 0\}$ yields
$$
Q_t^{d,(h)}(a, H_t)
= P(Y_t = 1 \mid a, H_t, F_t = 1)\cdot 1
+ P(D_t = 1 \mid a, H_t, F_t = 1)\cdot 0
+ P(Y_t = 0, D_t = 0 \mid a, H_t, F_t = 1)\, E_P\!\left[\Phi_{t+1}^{d,(h)} \mid a, H_t, E_{t+1} = 1\right].
$$
Under consistency, absorbing exclusivity, and sequential treatment and censoring exchangeability, the right-hand side equals $P(Y_h^{d, \bar R = 1} = 1 \mid A_t = a, H_t, E_t = 1)$. Integrating against $g_t^d$ and inducting backward to $t = 1$ gives $E_P[\Phi_1^{d,(h)} \mid L_1] = P(Y_h^{d, \bar R = 1} = 1 \mid L_1)$. Multiplying by $w(L_1)$ and taking expectations gives $\theta_d^{\mathrm{CI}}(h)$. Finally, substituting $Q_t^{\mathrm{S}} = 1 - Q_t^{d,(h)}$ and $\Psi_{t+1}^{\mathrm{S}} = 1 - \Psi_{t+1}^{d,(h)}$ gives
$$
(1 - Q_t(d_t)) + J_t^d\{(1 - \Psi_{t+1}) - (1 - Q_t(A_t))\}
= 1 - \left[Q_t(d_t) + J_t^d\{\Psi_{t+1} - Q_t(A_t)\}\right],
$$
proving the exact affine duality $\Phi_t^{\mathrm{S}, d,(h)} = 1 - \Phi_t^{d,(h)}$. $\square$

**Proposition 2 (One-step error propagation and sequential double robustness).** Hold fitted nuisance functions $(\widehat g_t, \widehat q_t, \widehat Q_t^{d,(h)})$ fixed on a training partition and evaluate on an independent unit with $E_t = 1$. Let $\widehat\Psi_{t+1}^{d,(h)}$ denote the fitted downstream response on $F_t = 1$, let $m_t^*(a, h_t) = E_P[\widehat\Psi_{t+1}^{d,(h)} \mid A_t = a, H_t = h_t, F_t = 1]$, and let $\widehat j_t(a, h_t)$ denote the fitted step factor used on $F_t = 1$. Then
$$
E_P\!\left[\widehat\Phi_t^{d,(h)} - \Phi_t^{d,(h)} \mid H_t, E_t = 1\right]
= \int P(Y_t = 0, D_t = 0 \mid a, H_t, F_t = 1)\, E_P\!\left[\widehat\Phi_{t+1}^{d,(h)} - \Phi_{t+1}^{d,(h)} \mid a, H_t, E_{t+1} = 1\right]\, dg_t^d(a \mid H_t)
+ \int (q_t \widehat j_t - r_t^d)(m_t^* - \widehat Q_t^{d,(h)})\, dg_t(a \mid H_t),
$$
where the first term is identically zero at $t = h$.

**Proof.** Averaging the fitted score over $(A_t, R_{t+1})$ given $(H_t, E_t = 1)$ gives $\int \widehat Q_t\, dg_t^d + \int q_t \widehat j_t (m_t^* - \widehat Q_t)\, dg_t$. Adding and subtracting $\int m_t^*\, dg_t^d$ and subtracting $\int Q_t\, dg_t^d$ produces $\int (m_t^* - Q_t)\, dg_t^d + \int (q_t \widehat j_t - r_t^d)(m_t^* - \widehat Q_t)\, dg_t$. At $t = h$, $\widehat\Psi_{h+1} = \Psi_{h+1} = Y_h$, so $m_h^* = Q_h$. For $t < h$, $\widehat\Psi_{t+1} - \Psi_{t+1}$ equals $0$ on both $\{Y_t = 1\}$ and $\{D_t = 1\}$, and equals $\widehat\Phi_{t+1} - \Phi_{t+1}$ on $\{Y_t = 0, D_t = 0\}$, giving the attenuation factor $P(Y_t = 0, D_t = 0 \mid a, H_t, F_t = 1)$. $\square$

Proposition 2 establishes two properties: first, at each interval $t \in \{1, \dots, h\}$, the current-interval bias vanishes if either the joint mechanism $(g_t, q_t)$ is consistent on $E_t = 1$ or $\widehat Q_t^{d,(h)}$ recovers $m_t^*$ on $F_t = 1$; second, downstream error propagates backward strictly through the event-free retention probability.

In finite-sample fitting, the terminal regression $Q_h^{d,(h)}$ uses binary loss on $Y_h \in \{0, 1\}$, while earlier regressions $Q_t^{d,(h)}$ ($t < h$) use real-valued loss on $\widehat\Psi_{t+1}^{d,(h)}$ because the augmented score can lie outside $[0, 1]$. Outer cross-fitting and inner nested target construction (`nesting_depth_limit`) follow the exact isolation rules of [M4](mathematics.md) and [t-wave generalisation](../design/t-wave-generalisation.md).

## S5. Weighted and clustered inference, RMST/RMTL and monotone projection

For each requested horizon $h$, the point estimate and weighted cluster-robust influence function follow [M5](mathematics.md) verbatim with $\hat\phi_i^{d,(h)} = \widehat\Phi_{i,1}^{d,(h)}$:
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

**Proposition 3 (Exact RMST and RMTL influence functions).** When all contiguous horizons $h = 1, \dots, \tau$ are estimated on the same baseline cohort and outer partition with fixed widths $\Delta_1, \dots, \Delta_\tau > 0$, the plug-in RMTL and RMST estimators
$$
\widehat{\mathrm{RMTL}}_d(\tau) = \sum_{h=1}^\tau \Delta_h\, \hat\theta_d^{\mathrm{CI}}(h),
\qquad
\widehat{\mathrm{RMST}}_d(\tau) = \sum_{h=1}^\tau \Delta_h\, \hat\theta_d^{\mathrm{S}}(h)
$$
have participant augmented scores
$$
\hat\phi_i^{\mathrm{RMTL}, d} = \sum_{h=1}^\tau \Delta_h\, \hat\phi_i^{d,(h)},
\qquad
\hat\phi_i^{\mathrm{RMST}, d} = \sum_{h=1}^\tau \Delta_h\left(1 - \hat\phi_i^{d,(h)}\right).
$$
Passing these linear scores into the weighted cluster-robust estimator of [M5](mathematics.md) yields exact cross-horizon variance and paired-contrast inference for $\mathrm{RMTL}_d(\tau) - \mathrm{RMTL}_e(\tau)$ and $\mathrm{RMST}_d(\tau) - \mathrm{RMST}_e(\tau)$.

**Proof.** Linearity of weighted averages and of the efficient influence function under finite-dimensional linear combinations gives $D_i(\sum_h \Delta_h \theta_d(h)) = \sum_h \Delta_h D_i(\theta_d(h)) = \frac{w_i}{\bar w}(\hat\phi_i^{\mathrm{RMTL}, d} - \widehat{\mathrm{RMTL}}_d(\tau))$. Subtracting arm scores before centring preserves both within-participant and within-cluster cross-horizon covariance. $\square$

### Monotone (isotonic) curve projection

Because unconstrained SDR horizon estimates can exhibit small finite-sample non-monotonicity ($\hat\theta_d^{\mathrm{CI}}(h) < \hat\theta_d^{\mathrm{CI}}(h-1)$) or drift slightly outside $[0, 1]$, `margot-rs` optionally computes the Euclidean projection onto the bounded monotone cone $\{x \in [0, 1]^\tau : 0 \le x_1 \le \dots \le x_\tau \le 1\}$ via the pool-adjacent-violators algorithm (PAVA) followed by clamping to $[0, 1]$. Both raw and projected point estimates are preserved, together with a boolean indicator of whether projection changed any horizon.

Inference qualification: when the true cumulative incidence is strictly increasing across every interval ($0 < \theta_d^{\mathrm{CI}}(1) < \dots < \theta_d^{\mathrm{CI}}(\tau) < 1$), the unconstrained $\sqrt{K}$-consistent vector lies in the strict interior of the cone with probability tending to $1$, so the projected estimator is asymptotically identical to the raw estimator and shares its EIF variance. At a flat-hazard boundary ($\theta_d^{\mathrm{CI}}(h) = \theta_d^{\mathrm{CI}}(h-1)$) or boundary $0$ or $1$, the projection map is directionally differentiable rather than Hadamard differentiable, so naive raw-EIF intervals around projected points can mis-cover; `margot-rs` therefore attaches Wald intervals to the raw SDR curve and reports projected points alongside a clear diagnostic flag whenever projection binds.

## S6. Relationship to CRAN `lmtp 1.5.4`

The survival recursion in S3–S5 targets the exact same statistical functional as `lmtp::lmtp_survival()` and `lmtp::lmtp_sdr(..., outcome_type = "survival", compete = ...)` in CRAN `lmtp 1.5.4`, with five deliberate engineering and methodological refinements:

1. *Uniform horizon equation.* Working on the cumulative-incidence scale $Y_h$ and reporting survival via $1 - \theta_d^{\mathrm{CI}}(h)$ removes the `h = 1` sign flip (`fix_surv_time1`) while preserving exact affine duality.
2. *Single-pass stage-one laws.* Fitting $(g_t, q_t)$ once per occasion and outer fold and reusing them across all horizons $h \ge t$ eliminates the $O(\tau^2)$ redundant propensity and censoring refits in `lmtp_survival()`.
3. *Strict isolation and absorption hygiene.* Censored downstream rows are never accessed (`0 * NaN` safety), absorbed rows never enter later propensity, censoring or regression risk sets, and non-monotone absorbing contradictions fail closed during validation.
4. *Weighted and clustered centring.* Cluster-robust standard errors centre inside baseline weights per [M5](mathematics.md), avoiding the uncentred handoff defect in `lmtp` issue 191.
5. *Joint RMST/RMTL inference and explicit projection provenance.* Cross-horizon EIF covariance is computed directly in closed form, and raw estimates remain distinct from optional PAVA-projected curves.

## S7. Lean engine and R interface outline

To avoid code churn and duplication, survival reuses `margot-learners`, `margot-core`, `margot-data::policy`, `margot-data::factors`, `margot-engine::ensemble`, and `margot-sdr`'s weighted/clustered inference core:

- **`margot-data` (`survival.rs`):** `SurvivalCohortColumns` and `SurvivalCohort` validate the absorbing trajectory, derive nested $(E_t, F_t)$ masks, and expose the existing `PredictionView` and `FoldAssignment` abstractions for `Role::Exposure(t)` ($t < T_A$), `Role::Observation(t)`, and `Role::Outcome(t)`. Ordinary non-survival contracts (`ObservationReason::Death | CompetingEvent` rejection) remain untouched.
- **`margot-sdr`:** `evaluate_survival_paired`, `evaluate_survival_single_arm`, `evaluate_survival_rmst`, and `isotonic_pava_unit` reuse `Baseline`, `ArmScores`, `finish_paired`, `finish_single_arm`, and `risk_ratio`.
- **`margot-engine` (`survival.rs` + `margot-rs run-survival`):** fits shared $(g_t, q_t)$ once across $t = 0..\max(H)$, runs backward SDR per requested horizon $h \in H$ with `nesting_depth_limit` isolation, computes optional RMST/RMTL and PAVA projections, and writes a compact/eif/full JSON report.
- **R package (`r/margotrs`):**
  - `margotrs_lmtp_survival_spec(...)`: outcome-aware survival cohort specification accepting `events` ($Y_1 \dots Y_\tau$), optional `competing` ($D_1 \dots D_\tau$), `exposures` (`NULL`, length $1$, or length $\tau$, discrete or continuous), `censoring` (`NULL` or length $\tau$), `baseline`, `time_varying`, `weight`, `cluster`.
  - `margotrs_lmtp_survival(...)`: estimates paired or single-arm survival and cumulative-incidence curves across `horizons` (default `seq_len(tau)`), paired RD/RR/survival ratios, optional monotone PAVA projection, and contiguous RMST/RMTL with cluster-robust EIFs; supports existing S3 accessors (`margotrs_effects()`, `margotrs_contrast()`, `margotrs_diagnostics()`, `margotrs_eif()`, `margotrs_read()`).
