# Mathematical foundations for the first LMTP profile

The equations define the reference contract for the two-occasion profile.

## M1. Variables, ordering and causal target

Let there be $n$ baseline-eligible participants, indexed by $i$, and $T$ exposure occasions, indexed by $t$. The first acceptance profile has $T=2$. Let $L_1$ contain the baseline history, $A_t$ the recorded exposure, and $L_t$ the covariates before exposure $t$. Define the recorded history $H_t=(L_1,A_1,L_2,\ldots,A_{t-1},L_t)$, with $H_1=L_1$. Calendar intervals need not be equal; ordering is explicit.

Let $R_t$ indicate observation through exposure occasion $t$. Eligibility implies $R_1=1$. After $A_t$, the indicator $R_{t+1}$ determines observation of the next block; for $t=T$, the next block is the terminal outcome $Y$. The indicators are cumulative: $R_{t+1}\le R_t$. Histories and exposures beyond dropout are unavailable. All expectations below refer to the baseline-eligible law $P$ unless another law is stated.

Under independent, identically distributed cluster sampling, $P$ is the participant law induced by pooling eligible participants across those clusters, with finite positive expected cluster size. It is size-weighted relative to the cluster distribution and gives the ratio of expected weighted cluster totals stated in M5, rather than an equally weighted average of cluster-specific targets.

For a policy $d$, let $N_t^d$ be the natural exposure that would arise under earlier policy assignments and continued observation. The policy assigns $A_t^d=d_t(N_t^d)$. The first profile uses current-value rules only: $d_t^{\mathrm{lower}}(a)=\max(a-1,0)$ and $d_t^{\mathrm{natural}}(a)=a$ on $\{0,1,2\}$. Let $Y^{d,\bar R=1}$ be the terminal outcome under the policy and continued observation. Let $w(L_1)>0$ be a known baseline weight function with finite positive expectation $\mu_w=E_P[w(L_1)]$ and sufficient moments for the stated variance.

The causal estimand for each arm and the additive contrast are

$$
\theta_d=\frac{E_P\{w(L_1)Y^{d,\bar R=1}\}}{\mu_w},
\qquad \Delta=\theta_{\mathrm{lower}}-\theta_{\mathrm{natural}}.
$$

The weight defines a tilt of the baseline-eligible population. Interpreting that tilt as a specified external population requires a separate sampling or transport argument. Baseline weights are neither re-estimated after a shift nor renormalised over the uncensored participants.

## M2. Identification requirements

The causal interpretation requires consistency, an established sufficient treatment-exchangeability assumption for natural-value-dependent policies, observation exchangeability, exposure and observation positivity, and the stated weight interpretation. No-interference assumptions must match the application; clustered standard errors do not correct interference or confounding.

The treatment premise must account for future natural exposures under the regime. One sufficient route is the structural model and strong sequential randomisation condition used by Díaz and colleagues. A separately justified route is the Richardson–Robins graphical criterion under its causal-model, factorisation and modularity conditions. The regime-specific independence implied by such a graphical criterion, stated only for one distribution, is not itself a sufficient identification premise. The corrected Williams–Díaz identification assumptions must be consulted when using their formulation. Applications must record the sufficient premise they adopt and its justification. [S1, S2, S3]

Observation exchangeability means that, conditional on the declared history and current exposure among participants still observed, dropout does not select unmeasured determinants of the relevant future full-data counterfactuals. Observation must represent coarsening of well-defined future variables, or a separately justified continued-observation intervention. Later measured predictors cannot be moved before an observation event merely to improve prediction.

The equations below define an observed-data statistical functional even when the causal assumptions are unsupported. Schema validation cannot certify those assumptions. The initial contracts therefore distinguish data validation, causal justification and numerical validation.

For the independent reference fixtures, a deliberately strong sufficient model is explicit. Let $U_{L1},U_{A1},U_{L2},U_{A2},U_Y,U_{R2},U_{R3}$ be mutually independent exogenous variables. Let the $f$ functions be fixed deterministic structural functions. The complete-data system is

$$
L_1=f_{L1}(U_{L1}),\quad A_1=f_{A1}(L_1,U_{A1}),\quad
L_2=f_{L2}(L_1,A_1,U_{L2}),
$$
$$
A_2=f_{A2}(L_1,A_1,L_2,U_{A2}),\qquad
Y=f_Y(L_1,A_1,L_2,A_2,U_Y).
$$

Independent uniform observation variables give $R_2=\mathbf1\{U_{R2}\le q_1(H_1,A_1)\}$ and $R_3=R_2\mathbf1\{U_{R3}\le q_2(H_2,A_2)\}$. These events coarsen the complete data; they do not cause the complete-data outcome. Exposure and observation support must hold for the selected structural functions and policy.

Under intervention, compute $N_1^d=f_{A1}(L_1,U_{A1})$, assign $A_1^d=d_1(N_1^d)$, compute $L_2^d=f_{L2}(L_1,A_1^d,U_{L2})$, then compute $N_2^d=f_{A2}(L_1,A_1^d,L_2^d,U_{A2})$, assign $A_2^d=d_2(N_2^d)$ and evaluate $Y^d=f_Y(L_1,A_1^d,L_2^d,A_2^d,U_Y)$. This supplies a causal truth independently of the estimator's regression recursion. Exact enumeration integrates over all finite exogenous and observation atoms using their joint probability masses; it does not sample a cohort. Observation atoms are the induced binary events, integrated with probabilities $q$ and $1-q$; the continuous observation uniforms are not discretised. Oracle $g$, $q$ and recursive conditional targets are computed from that same probability law. Population normalisation uses $E_P[w]$. Atom probabilities are integration weights, distinct from the baseline population weights in the target.

The independent-error system is a sufficient fixture construction, not a necessary identification assumption or an assertion about real studies. Cluster fixtures may share fully observed baseline cluster variables, with independent errors conditional on those variables and independent clusters. An application using another sufficient identification route must document that route; the fixture does not establish equivalence between the structural, graphical and recorded-history formulations.

## M3. Exposure laws and observation probabilities

Let $\mathcal A_t$ be the declared finite exposure domain. Among participants with $R_t=1$, define

$$
g_t(a\mid h)=P(A_t=a\mid H_t=h,R_t=1),
\qquad q_t(a,h)=P(R_{t+1}=1\mid H_t=h,A_t=a,R_t=1).
$$

The policy-transformed mass at a candidate value $a$ is the sum over its complete preimage:

$$
g_t^d(a\mid h)=\sum_{b\in\mathcal A_t:\ d_t(b)=a} g_t(b\mid h),
\qquad r_t^d(a,h)=\frac{g_t^d(a\mid h)}{g_t(a\mid h)}.
$$

For the lower policy, $(g_t^d(0),g_t^d(1),g_t^d(2))=(g_t(0)+g_t(1),g_t(2),0)$ at a fixed history. For example, masses $(0.2,0.5,0.3)$ give ratios $(3.5,0.6,0)$. Evaluating only the density at the shifted value would give the wrong numerator at the floor.

Exposure positivity requires a positive denominator wherever the transformed law assigns positive mass on histories relevant to the target. Observation positivity requires $q_t>0$ on the relevant histories and exposure values. Neither a positive softmax output nor a marginal category count proves adequate conditional support. Missing classes, empty risk sets, small probabilities and extreme ratios require explicit records; no automatic probability floor changes the requested estimator.

Define the raw joint step factor for an observed transition as $J_t^d=r_t^d(A_t,H_t)/q_t(A_t,H_t)$. When $R_{t+1}=0$, define $J_t^d=0$ without evaluating any unavailable future variable. Storage positions after earlier dropout also contain structural zeros and a separate reached mask. A stored zero must remain distinguishable from a zero induced by the policy.

The numerical ratio follows three ordered rules at a reached observed exposure value $a$. First, an empty policy preimage gives a policy-induced zero ratio without division. Second, a preimage equal to exactly $\{a\}$ gives an identity ratio of one without division, because numerator and denominator represent the same mass. The natural-course comparator therefore has an exposure ratio of one even if a fitted mass is zero; the zero predicted exposure mass remains a separate diagnostic. Third, every other nonempty preimage requires a positive fitted denominator. A zero denominator in that third case is a support failure even if the fitted numerator is also zero. These rules cover policy-induced zeros and fitted `0/0` without inventing a probability floor. A correction term with a zero factor can be skipped while still evaluating the required shifted regression prediction. A positive observation probability is still required whenever the observation correction is used.

## M4. Backward SDR recursion and censoring

Let $Q_t^d(a,h)$ denote a regression of the subsequent augmented outcome on $(A_t,H_t)$ among $R_{t+1}=1$. Initialise $\Phi_{T+1}^d=Y$ where the outcome is observed. Proceed backward, defining

$$
Q_t^d(a,h)=E_P\{\Phi_{t+1}^d\mid A_t=a,H_t=h,R_{t+1}=1\},
$$

and, for every participant with $R_t=1$,

$$
\Phi_t^d=
\begin{cases}
Q_t^d\{d_t(A_t),H_t\}+J_t^d\{\Phi_{t+1}^d-Q_t^d(A_t,H_t)\},&R_{t+1}=1,\\
Q_t^d\{d_t(A_t),H_t\},&R_{t+1}=0.
\end{cases}
$$

With estimated functions, this is the proposed augmented recursion: the regression target at an earlier occasion is the subsequent estimated augmented outcome, which can lie outside the terminal outcome's range. Its dependence on the later fitted functions must be recorded. The displayed conditional expectation is the regression target, not a claim that an imperfect learner recovers that expectation.

The branch is part of the computational contract. Multiplying an unavailable value by zero is unsafe: `0 * NaN` remains `NaN`. At $R_{t+1}=0$, the implementation must avoid evaluating the residual and any downstream histories. At $R_t=0$, it must not evaluate that occasion's regression at all. Earlier regressions retain the participant's contribution.

For a participant with $(R_1,R_2,R_3)=(1,0,0)$, the contribution is $\Phi_1^d=Q_1^d\{d_1(A_1),H_1\}$. With pattern $(1,1,0)$, $\Phi_2^d$ is the shifted second regression prediction, which is used in the first recursion. Thus terminal complete cases are not the denominator of the final estimator.

At the population truth, consistency and the identification premises connect $E_P[w\Phi_1^d]/\mu_w$ to the causal estimand. The treatment-ratio and censoring factors appear once per step. Under the uncapped SDR construction, suitable correctness of each outcome regression or the corresponding joint treatment-and-observation mechanism supports sequential robustness; correct treatment probabilities alone do not compensate for a wrong censoring model. Valid confidence intervals additionally require the relevant nuisance rates, moments and independent-unit asymptotics. [S1]

The one-step cancellation explains the roles of the nuisance functions. At a fixed reached history $h$, write $m(a,h)=E_P(\Phi_{t+1}^d\mid A_t=a,H_t=h,R_{t+1}=1)$ for the regression target, and let $Q$ be any proposed regression. With correct $g_t$ and $q_t$, the conditional expectation of the correction is

$$
E_P\!\left[\frac{R_{t+1}r_t^d(A_t,H_t)}{q_t(A_t,H_t)}\{\Phi_{t+1}^d-Q(A_t,H_t)\}\mid H_t=h,R_t=1\right]
=\sum_a g_t^d(a\mid h)\{m(a,h)-Q(a,h)\}.
$$

The conditional average of the shifted prediction is $\sum_a g_t^d(a\mid h)Q(a,h)$. Their sum is $\sum_a g_t^d(a\mid h)m(a,h)$. Alternatively, if $Q=m$, the correction has conditional average zero for any finite factor depending only on the reached history, current exposure and observation indicator. Backward application gives the population recursion. The weight $w(L_1)$ is measurable in every history, so multiplying by that weight preserves each conditional cancellation. This algebra concerns the appropriate recursive target; it does not turn an ordinary outcome regression at every wave into an SDR estimator.

The candidate finite-sample fitting algorithm must construct an entire recursion inside each outer training partition, predict on the held-out partition, and restore canonical row order. For both profiles, training-row factors come from exposure and observation models fitted within that training partition and predicted on its own rows; final held-out factors come from models trained without those held-out rows. The initial two-occasion reference design chooses strict inner isolation too: selecting an earlier regression requires downstream fits and targets constructed inside the corresponding inner training partition. Selected downstream models from the full outer training set cannot be reused to construct an inner training target. Fixed, predeclared learner settings can avoid selection work; they do not relax outer isolation. G6 must document the exact splitting algorithm and match its theoretical requirements before claiming an SDR theorem for the implementation.

## M5. Weighted estimation and paired inference

Write $w_i=w(L_{1i})$, $S_w=\sum_iw_i$ and $\bar w=S_w/n$. Let $\hat\phi_i^d$ be the held-out prediction of the full augmented outcome $\Phi_1^d$ for participant $i$. The proposed point estimate is

$$
\hat\theta_d=\frac{\sum_iw_i\hat\phi_i^d}{S_w}.
$$

For the uncapped statistical functional with a known baseline weight rule, the corresponding influence-function form is

$$
D_i^d=\frac{w_i}{\bar w}(\hat\phi_i^d-\hat\theta_d).
$$

The centring belongs inside the weighting. The expression $w_i\hat\phi_i^d-\hat\theta_d$ is generally different. A constant augmented outcome must give zero linearised variance even with unequal weights or unequal cluster sizes. This requirement responds to the documented weighted/clustered centring defect in the R reference interface. [S4]

The normalising denominator is estimated from the same baseline cohort. For the ratio of numerator expectation to weight expectation, linearisation combines the numerator term $w\Phi_1^d-\mu_w\theta_d$ with the denominator term $-\theta_d(w-\mu_w)$. Dividing their sum by $\mu_w$ gives $w(\Phi_1^d-\theta_d)/\mu_w$. Keeping the denominator term is what places the centring inside the weight.

For independent participants, the variance estimate is

$$
\widehat{\operatorname{Var}}(\hat\theta_d)=\frac{1}{n(n-1)}\sum_i(D_i^d-\bar D^d)^2,
\qquad \bar D^d=n^{-1}\sum_iD_i^d.
$$

For $K$ independent clusters, let $c(i)$ identify participant $i$'s cluster and define $U_k^d=\sum_{i:c(i)=k}w_i(\hat\phi_i^d-\hat\theta_d)$. With $\bar U^d=K^{-1}\sum_kU_k^d$, the proposed covariance estimator for two arms $d,e$ is

$$
\widehat{\operatorname{Cov}}(\hat\theta_d,\hat\theta_e)
=\frac{K}{K-1}\frac{\sum_k(U_k^d-\bar U^d)(U_k^e-\bar U^e)}{S_w^2}.
$$

Singleton clusters recover the independent-participant formula. The target remains a weighted participant average; cluster aggregation does not change it to an equally weighted average of cluster averages. A declared cluster design with $K<2$ cannot yield this standard error and must return unavailable inference rather than fall back to participant independence.

A sufficient clustered asymptotic regime uses an increasing number of independent, identically distributed clusters, a finite positive expected cluster weight total, and suitable finite moments of cluster totals of weighted centred contributions. The contribution of the largest cluster must be negligible relative to the aggregate variance. For random cluster sizes, the participant target is the ratio of expected weighted outcome total per cluster to expected weight total per cluster. Finite participant-level moments alone do not establish the needed cluster-level conditions. More general independent-cluster regimes require their own justification. Observed cluster sizes and contribution summaries are diagnostics, not proof of population moments or non-dominance.

For a contrast, subtract the aligned augmented outcomes before centring: $\hat\phi_i^\Delta=\hat\phi_i^{\mathrm{lower}}-\hat\phi_i^{\mathrm{natural}}$. Use the same formulas with $\hat\Delta$. This retains within-participant and within-cluster covariance. Matching only array lengths is insufficient: IDs, target, weights, scale and row alignment must agree.

For the uncapped reference functional under the stated assumptions, the proposed first interval is a two-sided 95% asymptotic normal interval, with its critical-value convention explicitly recorded. A finite-cluster correction to the variance does not establish reliable coverage with few clusters. Weight-estimation uncertainty and complex survey-design variance remain outside this first derivation. The regularised profile below withholds a nominal causal interval pending a separate justification.

## M6. Population weights in nuisance learning

Let $v_i$ be the case weight for an eligible learner row, $\ell$ its task-specific loss, $f$ a candidate predictor, $\lambda$ a penalty parameter and $\mathcal P(f)$ the declared penalty. The fitting contract minimises

$$
\frac{\sum_{i\in\mathcal I}v_i\ell(y_i,f(x_i))}{\sum_{i\in\mathcal I}v_i}+\lambda\mathcal P(f),
$$

where $\mathcal I$ is the declared training risk set. The first profile takes $v_i=w_i$. Normalisation makes uniform positive rescaling of case weights leave the objective unchanged, including the meaning of $\lambda$.

The exposure model uses rows with $R_t=1$. The observation model uses those same at-risk rows and response $R_{t+1}$. The backward outcome regression uses rows with $R_{t+1}=1$ and the subsequent augmented outcome as response. Each loss uses the baseline case weight; the joint factor is used in the augmented recursion. Adding inverse-observation weights to those losses would define a different fitting procedure and requires an explicit derivation.

Because $w$ is measurable in the retained baseline history, reweighting by $w$ does not change a conditional distribution given that history at the population truth. Finite fitted models can differ under weighted and unweighted losses. The selected fitting measure is therefore part of the reproducibility record and must match ensemble validation losses.

## M7. The proposed 0.99 regularisation profile

For final contribution evaluation in each arm, assemble the raw $n\times T$ matrix $J^d$ of held-out factors in baseline row order, including structural zeros after censoring. Compute a single type-7 empirical quantile $c_d$ at probability 0.99 over its finite entries. Define $\widetilde J_{it}^d=\min(J_{it}^d,c_d)$. The proposed profile uses $\widetilde J^d$ once in the final backward evaluation. It caps the step factors before their products arise through recursion; it does not cap the cumulative product or multiply in population weights before choosing the threshold.

Training targets require a separate scope. Within each outer training partition, and within any inner training partition used for selection, fit the exposure and observation models using only that partition. For the first proposed algorithm, obtain training-row factors by predicting those fitted models on their own training rows; these are in-sample training factors, not out-of-fold factors. Compute the partition's pooled type-7 0.99 threshold from those raw factors, including structural zeros, and use those once-capped factors to construct its training targets. Apply that training threshold when evaluating that fitted candidate on its inner validation rows. Held-out rows must not determine a training threshold or an earlier training target. In-sample training factors can be optimistic and require their own diagnostics; held-out final factors remain separate.

After all outer fitted functions and tuning choices are frozen, the final pooled threshold $c_d$ may use the complete matrix of held-out factors for final contribution evaluation. It is not fed back into training. The result therefore records both training-partition thresholds and the final-cohort threshold, with their distinct component identities. A factor is capped once for its stated role; a training-capped value is never used as the raw input to final capping.

Raw $g,q,r,J$ values and reached masks remain available for support diagnostics. Raw and regularised factors have distinct types and digests, so a supplied regularised factor cannot be capped again. A non-finite required raw factor is an error, not an omitted quantile entry. A zero cap or complete removal of a needed correction triggers an explicit regularisation-degeneracy failure.

The pool includes zeros from a reached but censored transition, positions unreached after earlier dropout, and the policy itself. Because the zero fraction can differ between arms and occasions, 0.99 of the full pool is not generally 0.99 of its positive entries. Record each zero type and the realised fraction of positive reached factors strictly greater than the threshold, by arm and occasion. Values equal to the computed threshold are retained. Type-7 interpolation determines the exact boundary behaviour; a zero fraction of exactly 0.99 does not universally imply a zero cap in a finite sample.

The final cap operation retains the specified pooled 0.99 rule. Partition-specific training thresholds are a new proposed Rust fitting choice, introduced to satisfy the isolation contract. Capping does not repair positivity failure. It can alter bias and the censoring correction, and an empirical threshold may introduce additional statistical issues. The uncapped influence-function argument does not by itself justify confidence intervals after persistent capping.

The result must distinguish `UncappedReference` from `PooledQuantile99`. The latter returns its point estimate with `causal_interval_unavailable_regularisation` until a target-specific inferential justification is established. A dispersion summary computed from its centred augmented outcomes may be retained as a diagnostic; it is not labelled a standard error for $\theta_d$ or used to claim 95% causal coverage. Nor is it automatically a valid interval for a different capped functional, because the threshold and fitted targets are data-dependent. Simulation evidence can assess a declared inferential proposal but cannot by itself establish a general theorem. The uncapped mode supplies the reference for mathematical and software fixtures.

## Sources and derivation boundary

- S1: Díaz, Williams, Hoffman and Schenck, [Nonparametric causal effects based on longitudinal modified treatment policies](https://arxiv.org/html/2006.01366v3), particularly the influence function and SDR sections. The censoring, weight and cluster equations here are the proposed adaptation to be reviewed, rather than a claim that every formula is stated in that article.
- S2: Williams and Díaz, [2025 identification erratum](https://pmc.ncbi.nlm.nih.gov/articles/PMC13155344/).
- S3: Richardson and Robins, [SWIG working paper](https://csss.uw.edu/files/working-papers/2013/wp128.pdf), sections 5.6–5.7. A full application-specific identification argument remains required.
- S4: [lmtp issue 191](https://github.com/nt-williams/lmtp/issues/191), verified historical weighted/clustered centring defect. A reference implementation is comparison evidence, not the definition of correctness.
