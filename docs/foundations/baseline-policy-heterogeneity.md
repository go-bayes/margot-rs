# How does a longitudinal policy effect vary with baseline characteristics?

Suppose a policy raises an exposure at two occasions. Does the expected benefit vary with age at entry? A full paired report contains one augmented outcome per participant for each policy and for their difference. The proofs below show when those scores identify subgroup means and a prespecified curve. Effects are differences on the outcome scale.

## What the participant score estimates

Let $W$ be baseline history and $V$ a prespecified function of $W$, measured before the first exposure. Let $Y^d$ denote the outcome under a fixed modified treatment policy $d$ and continued observation. Let $e$ denote the comparison policy with the same observation intervention. Under the baseline-eligible participant law $P$, write $E$ for expectation. A positive, known baseline weight $w=w(W)$ with finite expectation defines the population of interest. The conditional effect in that population is
$$
\tau_w(v)=\frac{E[w(Y^d-Y^e)\mid V=v]}{E[w\mid V=v]}.
$$
A variable measured after the first exposure would require a separate causal question. Conditional effects describe averages among people with the same baseline characteristics.

**Proposition 1.** Under the consistency, exchangeability, support and observation conditions in [Mathematical foundations, M1–M4](mathematics.md), the difference of the two untrimmed oracle augmented outcomes has weighted conditional mean $\tau_w(v)$ for almost every supported $v$. An *oracle* score uses the population outcome regressions and treatment and observation laws. Assume $E[w|Y^d|]$, $E[w|Y^e|]$ and the corresponding absolute weighted score moments are finite. For inference assume finite second moments of the weighted cluster size and the cluster total of absolute weighted scores. Under independent participant sampling each cluster contains one participant. We prove the result for a finite exposure domain and a prespecified map from natural to assigned exposure. Extending the result to a continuous exposure requires absolute continuity of the transformed law and regularity of the map. A law-dependent stochastic intervention requires its own score.

**Proof.** Consider one arm $d$. Number the occasions $t=1,\ldots,T$. Let $H_t$ be the history before exposure $A_t$, with $H_1=W$, and let $R_t$ indicate observation through occasion $t$. Among those observed at $t$, let $g_t$ be the conditional exposure distribution and $g_t^d$ its distribution after applying $d_t$ at that history. Let $r_t=dg_t^d/dg_t$ be the density ratio and $q_t$ the conditional probability of remaining observed given exposure and history. Observation is monotone, so dropout ends follow-up.

Set $\Phi_{T+1}=Y$ when observed. Among those with $R_t=1$, define $m_t(a,h)=E[\Phi_{t+1}\mid A_t=a,H_t=h,R_{t+1}=1]$. The oracle recursion is
$$
\Phi_t =
\begin{cases}
m_t(d_t(A_t,H_t),H_t)+\dfrac{r_t(A_t,H_t)}{q_t(A_t,H_t)}
\{\Phi_{t+1}-m_t(A_t,H_t)\}, & R_{t+1}=1,\\
m_t(d_t(A_t,H_t),H_t), & R_{t+1}=0.
\end{cases}
$$
At dropout, only the assigned regression enters the score. Conditional on $A_t,H_t$ and a completed transition, the residual has expectation zero by the definition of $m_t$. Thus $E[\Phi_t\mid H_t=h,R_t=1]=\int m_t(a,h)\,dg_t^d(a\mid h)$. Work backwards from the terminal outcome. The integral at each preceding occasion averages the next policy value over the transition law. Under the identification conditions this is the policy g-formula conditional on baseline, so $E[\Phi_1^d\mid W]=E[Y^d\mid W]$. Subtract the corresponding identity for $e$, and write $S=\Phi_1^d-\Phi_1^e$. Multiply by $w(W)$, condition on $V$, and divide by $E[w\mid V]$. If $w$ varies at a given $V$, weighting can change the conditional effect itself. For example, let a binary baseline characteristic $Z$ have probability one half in each age group. If the conditional effect given $V=v,Z=z$ is $v+z$, its average at age $v$ is $v+1/2$. With $w=1+Z$, that average becomes $v+2/3$. [Díaz et al.](https://arxiv.org/abs/2006.01366)

## What changes when the nuisance functions are fitted?

**Proposition 2.** For a fixed training sample, the one-step error at a reached history consists of propagated downstream error and a product of two current errors.

**Proof.** Denote the fitted downstream score by $\widehat\Phi_{t+1}$ and its actual conditional mean on an observed transition by $m_t^*(a,h)$. Let $\widehat Q_t$ be the fitted regression and $\widehat j_t$ the fitted joint treatment and observation factor used on a completed transition. Evaluate on an independent cluster, holding the fits fixed. Conditional on $H_t=h,R_t=1$, average the fitted recursive score over the natural exposure and observation laws. The assigned regression averages to $\int\widehat Q_t\,dg_t^d$. The correction averages to $\int q_t\widehat j_t(m_t^*-\widehat Q_t)\,dg_t$. Adding and subtracting $\int m_t^*\,dg_t^d$ and subtracting the oracle value gives
$$
E[\widehat\Phi_t-\Phi_t\mid H_t=h,R_t=1]
=\int (m_t^*-m_t)\,dg_t^d
 +\int (q_t\widehat j_t-r_t)(m_t^*-\widehat Q_t)\,dg_t .
$$
The first integral transports the downstream conditional error to the current history. The next history contains the current history and exposure, so iterated conditioning propagates that error backwards. At the terminal transition the downstream error is zero. At each occasion the second integral vanishes if the joint factor is correct or the regression recovers the conditional mean of the fitted downstream score. Induction gives the sequential cancellation. Cauchy–Schwarz bounds the second integral by the product of the corresponding conditional root mean squared errors. Earlier policy transitions determine the distribution over histories in the propagated error. To use product-rate bounds after integration, take norms under that transported history distribution, or justify a bound on the cumulative change of measure to the observed law. Clipping the fitted joint factor changes the product in this identity.

For the inference below, let $C$ be the number of independent clusters, and let $f(W)$ be each bounded subgroup indicator or basis component in the analysis. For each held-out fold, sufficient conditions include $E[w f(W)(\widehat S-S)\mid\mathrm{training}]=o_p(C^{-1/2})$, where $\widehat S$ denotes the fitted score difference. Assume also that the corresponding cluster sums of score errors converge to zero in mean square, the folds have comparable sizes, evaluation clusters are independent of the training sample, and the number of folds is fixed. Conditional variance then makes the centred held-out error negligible at the $C^{-1/2}$ scale in the cluster average. The bias condition controls the expectation of that error. Summing the folds gives the oracle first-order expansion. These conditions explain why cross-fitting alone gives no claim about bias at a particular age.

Consider a single occasion. Let baseline $V$ be equally likely to be $-1$ or $1$, let $A$ be an independent fair binary exposure, and set $Y=AV$. Observe $Y$ with constant probability $q>0$, independently of $A,V$. Compare setting $A=1$ with natural course. The true effect at $V=v$ is $v/2$. Suppose the fitted outcome regression is zero in both arms and the fitted observation probability is $\widehat q$. The treatment ratios are $2A$ and $1$, respectively. Let $R$ indicate observation. The score difference is $R(2A-1)Y/\widehat q$. Its conditional expectation on a fresh participant is $qv/(2\widehat q)$. An error of order $C^{-1/2}$ in $\widehat q$ thus produces conditional bias of that order even though the marginal bias is zero. Treating the fitted scores as observed responses can miss first-order uncertainty in the subgroup contrast. The example establishes a failure of the first-order approximation. Actual coverage depends on the joint variability of the omitted term and the score.

## Subgroup effects, contrasts and standard errors

For a fixed baseline group $g$, let $I_g$ indicate membership, let $\mu_g=E[wI_g]>0$, and define $\theta_g=E[wI_g S]/\mu_g$. Proposition 1 identifies the weighted policy effect in the group. Estimate the numerator and denominator from the same baseline participants, retaining all those eligible at entry.

**Proposition 3.** The participant influence function for $\theta_g$ is $wI_g(S-\theta_g)/\mu_g$ under independent participant sampling and the nonparametric model of Proposition 1 with known, prespecified weights. For independent clusters use a cluster total with a cluster-level normalisation. Subtract the two contributions within each cluster for a difference of subgroup effects.

**Proof.** For a fixed nonnegative baseline function $f$ with $E[f]>0$, tilting the participant law by $f/E[f]$ preserves the conditional post-baseline laws wherever the tilt is positive. The longitudinal influence-function result gives $S-\theta_f$ as the unweighted contrast gradient under the tilted law, where $\theta_f=E[fS]/E[f]$. Along a differentiable submodel with score $\ell$, the tilted law has score $\ell-E[f\ell]/E[f]$. The derivative of $\theta_f$ is therefore $E[f(S-\theta_f)\ell]/E[f]$. Setting $f=wI_g$ gives the claimed participant gradient. By the product rule the numerator $E[fS]$ has gradient $fS-E[fS]$. The latter identity extends to fixed signed $f$ by decomposing it into positive and negative parts. [Díaz et al.](https://arxiv.org/abs/2006.01366)

For independent, identically distributed clusters, let $E_c$ denote cluster expectation and let $\sum_{i\in c}$ sum over eligible participants in cluster $c$. The pooled-participant target is the ratio of expected cluster totals. Write $B_g=E_c[\sum_{i\in c}w_iI_{ig}]$. A first-order expansion of the empirical ratio gives the cluster contribution
$$
U_{cg}=\frac{\sum_{i\in c}w_iI_{ig}(S_i-\theta_g)}{B_g}.
$$
Replacing population quantities by sample counterparts gives $\widehat U_{cg}$. For fixed groups $g,k$, the estimated covariance of the two estimates is $\sum_c\widehat U_{cg}\widehat U_{ck}/[C(C-1)]$, with $B_g$ estimated by the **mean** denominator total across clusters. Linearity gives $U_{cg}-U_{ck}$ for the difference. The covariance term accounts for different people in one cluster belonging to different groups. The cluster central limit theorem requires finite second moments of cluster totals and a growing number of independent clusters. A small or poorly supported subgroup can give unreliable intervals.

## A prespecified curve across age

Let $b=b(V)$ be a prespecified, finite vector of bounded basis functions on the baseline support. For age the vector might contain an intercept, age and a hinge at a fixed age. Assume $E[w\tau_w(V)^2]<\infty$ and that $M=E[wbb^\top]$ is nonsingular. Let $\beta$ minimise $E[w\{\tau_w(V)-b^\top\beta\}^2]$.

**Proposition 4.** Weighted least squares of the participant score on $b(V)$ estimates $\beta$. The cluster sandwich estimates the covariance of the fitted coefficients under the conditions above.

**Proof.** Weighted conditional expectation implies $E[wbS]=E[wb\tau_w(V)]$. Differentiating the quadratic objective therefore gives $M\beta=E[wbS]$. Apply the signed baseline moment result to each component of $wb$ and differentiate the normal equation. The participant gradient is $M^{-1}wb(S-b^\top\beta)$. With independent clusters, put $\bar M=E_c[\sum_{i\in c}w_i b_i b_i^\top]$. The estimating-equation expansion gives the cluster contribution
$$
U_c=\bar M^{-1}\sum_{i\in c}w_i b_i(S_i-b_i^\top\beta).
$$
Estimate $\bar M$ by averaging the design cross-products over clusters, then invert the resulting matrix. The sample covariance of the fitted contributions divided by $C$ estimates the covariance of the coefficients. At a fixed age $v$, premultiplication by $b(v)^\top$ gives the influence function for the projected value. Pointwise intervals cover the projection under the stated assumptions. For a finite vector of active reported targets $\widehat\theta\in\mathbb{R}^m$ (curve grid points $b(v_j)^\top\widehat\beta$, subgroup estimates or contrasts, or fixed-cutpoint targeting tiers, calibrated separately within each reported family) with estimated cluster-sandwich covariance $\widehat\Sigma$ and positive standard errors $\widehat\sigma_j=\widehat\Sigma_{jj}^{1/2}$, simultaneous sup-$t$ confidence bands replace the pointwise normal quantile $z_{1-\alpha/2}$ with a Monte Carlo approximation $\widehat c_{1-\alpha}$ to the $(1-\alpha)$-quantile of $\max_{1\le j\le m}|Z_j|$, where $Z\sim\mathcal{N}(0,\widehat R)$ and $\widehat R_{jk}=\widehat\Sigma_{jk}/(\widehat\sigma_j\widehat\sigma_k)$, bounded below by $z_{1-\alpha/2}$ and above by the exact Šidák critical value $\Phi^{-1}(\{1+(1-\alpha)^{1/m}\}/2)$. Under the cluster central limit theorem, the exact Gaussian sup-$t$ quantile attains asymptotic simultaneous coverage $1-\alpha$ across the active reported vector (with simulation error $O(B^{-1/2})$ in the draw count $B$), is no wider than the Scheffé bound (and strictly sharper at rank $\ge 2$), and collapses identically to $z_{1-\alpha/2}$ when the active correlation matrix has rank $1$. Simultaneous bands inherit the most conservative interval status across active coordinates, withhold bands when $\widehat\sigma_j=0$, and cover the projected parameter vector rather than removing basis approximation bias or omitted-interaction nuisance error. [Semenova and Chernozhukov](https://arxiv.org/abs/1702.06240); [Montiel Olea and Plagborg-Møller](https://doi.org/10.1002/jae.2656)

## Held-out evaluation of a fixed policy rule

Suppose a binary policy rule $\pi:\mathcal{W}\to\{0,1\}$ and a benefit threshold $c\in\mathbb{R}$ are frozen before looking at evaluation outcomes, either by prespecification or by fitting on a separate development cohort whose clusters do not overlap the evaluation cohort. Splitting a single cross-fitted cohort leaks evaluation outcomes into development nuisance models; independent development and evaluation fits are required. Condition throughout on the frozen $(\pi,c)$. Let $\Phi_i^d$ and $\Phi_i^e$ denote the untrimmed oracle augmented outcomes for the treated policy $d$ and reference policy $e$ in the evaluation cohort, with $S_i=\Phi_i^d-\Phi_i^e$. Let $B=E_c[\sum_{i\in c}w_i]>0$ and write $E_w[g]=E_c[\sum_{i\in c}w_ig_i]/B$ for expectation under the pooled weighted participant law $P_w$.

Subtracting $c$ from the treated reward before weighting gives the participant gross and net policy scores
$$
\Gamma_i(\pi)=(1-\pi_i)\Phi_i^e+\pi_i\Phi_i^d,\qquad
\Gamma_i^{\mathrm{net}}(\pi;c)=\Phi_i^e+\pi_i(S_i-c),
$$
with target net value $V^{\mathrm{net}}(\pi;c)=E_w[\Gamma^{\mathrm{net}}(\pi;c)]$ and paired net-value gains over the two prespecified uniform comparators:
$$
\Delta_{\mathrm{ctrl}}(\pi;c)=V^{\mathrm{net}}(\pi;c)-V^{\mathrm{net}}(0;c)=E_w[\pi(S-c)],\qquad
\Delta_{\mathrm{trt}}(\pi;c)=V^{\mathrm{net}}(\pi;c)-V^{\mathrm{net}}(1;c)=E_w[(\pi-1)(S-c)].
$$
The two gains satisfy the exact identity $\Delta_{\mathrm{ctrl}}(\pi;c)-\Delta_{\mathrm{trt}}(\pi;c)=E_w[S]-c$. Writing $p=E_w[\pi]$, $\theta_1=E_w[\pi S]/p$, $\theta_0=E_w[(1-\pi)S]/(1-p)$ and $\theta_E=E_w[S]$ (for $p\in(0,1)$), each paired gain decomposes identically into a between-stratum heterogeneity term and a threshold-gap term:
$$
\Delta_{\mathrm{ctrl}}(\pi;c)=p(1-p)(\theta_1-\theta_0)+p(\theta_E-c),\qquad
\Delta_{\mathrm{trt}}(\pi;c)=p(1-p)(\theta_1-\theta_0)-(1-p)(\theta_E-c).
$$
Under a homogeneous effect $\theta_1=\theta_0=\theta_E$, the heterogeneity term vanishes, yet $\Delta_{\mathrm{ctrl}}$ and $\Delta_{\mathrm{trt}}$ have opposite signs whenever $c\neq\theta_E$. Consequently, when $c$ is an estimated development-cohort average effect, a positive gain against a single comparator does not establish effect heterogeneity; direct evidence of heterogeneity requires comparing $\theta_1-\theta_0$ (Proposition 3) or establishing positive gain against both universal comparators simultaneously.

**Proposition 5.** Conditional on fixed $(\pi,c)$, under Propositions 1–3 on $C$ independent evaluation clusters and finite second moments of the weighted cluster totals, the cluster influence contribution for any linear functional $\mu_D=E_w[D]$ (taking $D=\Gamma(\pi)$, $\Gamma^{\mathrm{net}}(\pi;c)$, $\pi(S-c)$ or $(\pi-1)(S-c)$) is
$$
U_c=\frac{1}{B}\sum_{i\in c}w_i(D_i-\mu_D).
$$
Replacing population quantities by sample counterparts (with $\widehat B=C^{-1}\sum_{c=1}^C\sum_{i\in c}w_i$) yields the analytic cluster-robust asymptotic variance estimator $\sum_{c=1}^C\widehat U_c^2/[C(C-1)]$.

**Proof.** Apply Proposition 1 to each arm conditional on $W$: because $\pi(W)$ and $c$ depend only on baseline history and frozen development data, $E[\Gamma^{\mathrm{net}}(\pi;c)\mid W]=E[Y^e\mid W]+\pi(W)\{\tau(W)-c\}$, and likewise for the uniform comparators. Subtracting within participant before taking expectations preserves linearity and within-cluster pairing. Expanding the empirical ratio $\big(\sum_c\sum_{i\in c}w_iD_i\big)/\big(\sum_c\sum_{i\in c}w_i\big)$ as in Proposition 3 gives $U_c$. With fitted evaluation nuisances, Proposition 2 requires the foldwise $o_p(C^{-1/2})$ weighted bias and vanishing cluster mean-square error conditions on the selected arm scores over their assigned strata for policy levels, and on $\pi(W)$ and $1-\pi(W)$ for the paired gains. When $c$ is set to a multiple of the development-cohort average effect, inference remains conditional on the realised development rule and threshold.

## Held-out prioritisation, calibration and prediction error

Now let $s:\mathcal{W}\to\mathbb{R}$ be a fixed baseline priority score or outcome-scale conditional-effect prediction, frozen before evaluation. Define the antisymmetric midrank kernel
$$
H(s_1,s_2)=\mathbf{1}\{s_2<s_1\}+\tfrac{1}{2}\mathbf{1}\{s_2=s_1\}-\tfrac{1}{2},
$$
so $H(s_1,s_2)=-H(s_2,s_1)$ and $E_{P_w\otimes P_w}[H(s_1,s_2)]=0$ even under arbitrary ties. Write $R_w^{\mathrm{mid}}(s)=E_{P_w}[\mathbf{1}\{s_2<s\}+\tfrac{1}{2}\mathbf{1}\{s_2=s\}]$ for the weighted mid-CDF and $\theta=E_w[S]$ for the evaluation average effect. Define the weighted Qini targeting area
$$
\psi_{\mathrm{Qini}}=E_{P_w\otimes P_w}[H(s_1,s_2)S_1]=E_w\!\left[\big(R_w^{\mathrm{mid}}(s(W))-\tfrac{1}{2}\big)(S-\theta)\right],
$$
where the two arguments are drawn independently from the pooled weighted participant law $P_w$ (equivalently, summing $w_iw_jH(s_i,s_j)S_i$ over two independent clusters, taking expectations, and dividing by $B^2$). When $s(W)$ is continuous, $\psi_{\mathrm{Qini}}=\int_0^1 q\,\mathrm{TOC}(q)\,dq=\int_0^1 Q(q)\,dq$ on unit scale, matching the Qini target of [Yadlowsky et al.](https://arxiv.org/abs/2111.07966); fractionally allocating weighted boundary ties extends this area identity to discrete scores.

**Proposition 6.** Conditional on a fixed baseline function $s(W)$, under independent evaluation clusters and finite second moments of the cluster contributions below:

1. *Weighted Qini area.* Let $G_w(s)=E_{P_w}[(S_1-\theta)H(s_1,s)]$. The cluster influence contribution of $\psi_{\mathrm{Qini}}$ is
   $$
   U_c^{\mathrm{Qini}}=\frac{1}{B}\sum_{i\in c}w_i\Big[\big(R_w^{\mathrm{mid}}(s_i)-\tfrac{1}{2}\big)(S_i-\theta)+G_w(s_i)-2\psi_{\mathrm{Qini}}\Big].
   $$
   Both $\psi_{\mathrm{Qini}}$ and $U_c^{\mathrm{Qini}}$ are invariant to adding a constant to $S$. The empirical V-statistic plug-in drops no self-pairs (since $H(s_i,s_i)=0$); retaining within-cluster pairs changes the point estimate only by $O_p(C^{-1})$ without altering the first-order derivative. Computing $\widehat\psi_{\mathrm{Qini}}$ and $\widehat U_c^{\mathrm{Qini}}$ by sorting tied score blocks takes $O(N\log N)$ time and $O(N)$ memory with no density estimation. Under fitted evaluation nuisances, Proposition 2 applies in the bounded direction $R_w^{\mathrm{mid}}(s)-\tfrac{1}{2}$ together with $L_1$-consistency of $\widehat S$ for the empirical-rank cross term. Under a constant conditional effect where $\psi_{\mathrm{Qini}}=0$, rank-independent (common-factor) multiplicative nuisance bias cancels at the null, making the test of $\psi_{\mathrm{Qini}}=0$ more robust than the interval away from zero against uniform scaling error (though rank-varying bias can still induce nonzero $\psi_{\mathrm{Qini}}$).
2. *Fixed-cutpoint versus evaluation-quantile targeting curves.* For a frozen tier indicator $A=A(W)\in[0,1]$ (such as $A=\mathbf{1}\{s(W)\ge t_q^{\mathrm{dev}}\}$ from a development cutpoint, with $A\equiv 1$ at $q=1$), let $p=E_w[A]>0$, $\mu_A=E_w[AS]/p$, $T=\mu_A-\theta$, and $Q=pT=E_w[A(S-\theta)]$. Applying Proposition 3 to the paired cluster totals gives
   $$
   U_c^T=\frac{1}{B}\sum_{i\in c}w_i\left\{\frac{A_i}{p}(S_i-\mu_A)-(S_i-\theta)\right\},\qquad
   U_c^Q=p\,U_c^T+T\,U_c^p=\frac{1}{B}\sum_{i\in c}w_i\big[(A_i-p)(S_i-\theta)-Q\big],
   $$
   where $U_c^p=B^{-1}\sum_{i\in c}w_i(A_i-p)$ accounts for variation in the realised evaluation share $p$. When cutpoints $\hat t_q$ are instead estimated as quantiles of the evaluation cohort, the derivative of $\widehat Q(q)$ involves the conditional effect $\tau_w(t_q)$ at the cutoff (or random boundary allocation at an atom); evaluation-quantile curves are therefore reported descriptively without naive fixed-tier intervals.
3. *Calibration slope and held-out MSPE reduction.* Regressing $S$ on $(1,s)$ with baseline weights (Proposition 4) yields a cluster-robust calibration slope $\beta_1$ that is invariant to constant shifts of $s$. Centring $s$ at its **evaluation** sample mean sets the fitted intercept to $\widehat\theta$, whose variance must be taken from the marginal score influence function rather than the fixed-design sandwich (which omits the estimation error of $\bar s_w$). When $s$ is an outcome-scale conditional-effect prediction, testing $\beta_1=1$ alongside mean prediction error $E_w[S-s]$ diagnoses magnitude miscalibration. For any fixed constant comparator $c_0\in\mathbb{R}$ (such as the development average effect), the weighted loss difference
   $$
   \mathrm{MSPE}_{\mathrm{red}}(c_0)=E_w\!\big[(S-c_0)^2-(S-s)^2\big]=E_w\!\big[(s-c_0)(2S-s-c_0)\big]
   $$
   is linear in $S$ and under Proposition 1 equals $E_w[(\tau_w(W)-c_0)^2-(\tau_w(W)-s(W))^2]$, cancelling irreducible score variance identically. Positive values favour $s$ over $c_0$; its cluster influence contribution follows from Proposition 5 with $D=(s-c_0)(2S-s-c_0)$. Taking $c_0=\theta$ satisfies the envelope condition $\partial_{c_0}E_w[(S-c_0)^2]\big|_{c_0=\theta}=0$, so plugging in $\widehat\theta$ leaves the first-order influence function unchanged, though $\widehat{\mathrm{MSPE}}_{\mathrm{red}}(\widehat\theta)-\widehat{\mathrm{MSPE}}_{\mathrm{red}}(\theta)=-(\widehat\theta-\theta)^2\le 0$ introduces an $O_p(C^{-1})$ finite-sample penalty against $s$. At the boundary where $s(W)\equiv k$ is constant and $c_0=\widehat\theta$, $\widehat{\mathrm{MSPE}}_{\mathrm{red}}(\widehat\theta)=-(\widehat\theta-k)^2$ has a vanishing first-order influence function at $k=\theta$, so first-order Wald inference is suppressed while retaining the point estimate. Moreover,
   $$
   \widehat{\mathrm{MSPE}}_{\mathrm{red}}(\widehat\theta)=\mathrm{Var}_w(s)(2\widehat\beta_1-1)-(\bar s_w-\widehat\theta)^2,
   $$
   showing that an outcome-scale predictor improves on the evaluation average effect only when its calibration slope exceeds $1/2$ by enough to offset squared mean bias.

**Proof.** For (1), write $\psi_{\mathrm{Qini}}=N(P)/B(P)^2$ where $N(P)=E_{c,c'}[\sum_{i\in c}\sum_{j\in c'}w_iw_jH(s_i,s_j)S_i]$ over two independent clusters $c,c'$. Along a cluster-level submodel $P_\varepsilon=(1-\varepsilon)P+\varepsilon\delta_c$, the derivative of $B(P_\varepsilon)$ is $\sum_{i\in c}w_i-B$, and differentiating $N(P_\varepsilon)$ in each argument gives
$$
N'(c)=\sum_{i\in c}w_iB\big[(R_w^{\mathrm{mid}}(s_i)-\tfrac{1}{2})S_i+G_w^0(s_i)\big]-2N,
$$
where $G_w^0(s)=E_{P_w}[S_1H(s_1,s)]$. Applying the quotient rule cancels $-2N$ against $+2(N/B)B$, yielding $U_c^{\mathrm{Qini}}=B^{-1}\sum_{i\in c}w_i[(R_w^{\mathrm{mid}}(s_i)-\tfrac{1}{2})S_i+G_w^0(s_i)-2\psi_{\mathrm{Qini}}]$. Since $H$ is antisymmetric, $E_{P_w}[H(s_1,s)]=-(R_w^{\mathrm{mid}}(s)-\tfrac{1}{2})$, so $G_w(s)=G_w^0(s)+\theta(R_w^{\mathrm{mid}}(s)-\tfrac{1}{2})$ and replacing $S_i$ by $S_i-\theta$ leaves the bracket identically unchanged. For (2), $Q=E_w[AS]-E_w[A]E_w[S]$, and differentiating the three weighted expectations directly yields $B^{-1}\sum_{i\in c}w_i[(A_i-p)(S_i-\theta)-Q]=pU_c^T+TU_c^p$. For (3), expanding $(S-c_0)^2-(S-s)^2$ eliminates $S^2$, leaving $(s-c_0)(2S-s-c_0)$; conditioning on $W$ under Proposition 1 replaces $S$ with $\tau_w(W)$. The algebraic identity for $\widehat{\mathrm{MSPE}}_{\mathrm{red}}(\widehat\theta)$ follows from $\widehat\beta_1=\mathrm{Cov}_w(s,S)/\mathrm{Var}_w(s)$ and $E_w[(s-\widehat\theta)(2S-s-\widehat\theta)]=2\mathrm{Cov}_w(s,S)-\mathrm{Var}_w(s)-(\bar s_w-\widehat\theta)^2$.

## Discrete-time survival, competing risks, and harm-outcome orientation

Participant-level score extraction extends directly to discrete-time survival and competing-risks fits (`margotrs_lmtp_survival()` with `report_detail = "scores"`). For each follow-up horizon $h \in \{1, \dots, \tau\}$, the engine computes the untrimmed sequentially doubly robust augmented outcome $\Phi_i^{(h)}$ for the horizon-$h$ cause-specific cumulative incidence $F(h)$ under each arm. Reflecting $1 - \Phi_i^{(h)}$ yields survival ($S(h)$ without competing events) or event-free probability ($1 - F_Y(h)$ under competing risks); weighted sums across horizons yield restricted mean time lost $\mathrm{RMTL} = \sum_{k=1}^{\tau} \Delta_k F(k)$ and restricted mean survival time $\mathrm{RMST} = \sum_{k=1}^{\tau} \Delta_k S(k)$ under the right-endpoint discrete convention. Even when marginal curves use `monotone_projection = TRUE`, participant scores always correspond to the unprojected horizon SDR functional so linearity, marginal reconciliation, and Propositions 1–6 hold without projection bias.

When lower outcomes are beneficial—such as mortality, cumulative incidence $F(h)$, or RMTL—setting `direction = "lower"` in `margotrs_policy_value()` and `margotrs_targeting()` defines participant benefit $B_i = -S_i$ (risk or harm reduction). Policy values (`values$gross_value` and `values$net_value`) remain on the natural outcome scale (with positive benefit threshold $c$ entering `net_value` as added harm), whereas paired net-value gains, the direct between-leaf contrast $E_w[B \mid \pi = 1] - E_w[B \mid \pi = 0]$, Qini area, and targeting curves are oriented in benefit units so positive values favour the policy rule or prioritisation score. When `score_scale = "outcome"`, `direction = "lower"` prioritises the most negative predicted contrasts first and expresses cutpoints as `score <= cutpoint`; when `score_scale = "rank"`, higher rank scores always retain higher priority.

For discrete baseline subgroups, `margotrs_subgroups()` also reports an asymptotic cluster-robust omnibus Wald $\chi^2_{K-1}$ test of equal subgroup effects computed directly from the cluster influence matrix $(U_c C^\top)$ so perfectly collinear subgroup influences fail closed as `singular_restriction_covariance`.

## Using a saved `scores` or `full` report

Saved `report_detail = "scores"` and `report_detail = "full"` reports store the unweighted arm scores in `shift.augmented_outcome` and `natural.augmented_outcome` (or `policy.augmented_outcome` for single-arm fits) keyed by participant ID, together with `outer_membership`. Check the outcome, policy, trim, inference status and ID set before matching scores to baseline weights, modifiers, clusters and outer folds. Apply weights once. Check the weighted average against the engine's marginal additive contrast, the intercept-only cluster standard error against the engine's standard error, and for policy-value evaluation both arm means and standard errors against the engine's arm estimates. The R influence-function accessor returns centred contributions for marginal inference; a compact cluster total loses the information needed to distinguish people in different groups within that cluster.

A flexible regression or policy tree can use the same participant score, provided development and evaluation cohorts are cluster-disjoint and fitted independently. A ranking statistic such as $\psi_{\mathrm{Qini}}$ measures prioritisation even when predicted magnitudes are miscalibrated; reading Qini alongside calibration slope, mean prediction error, held-out MSPE reduction and cluster variance leverage separates useful ranking from weak-support magnitude blow-up. A guarantee about the pointwise error of a learned longitudinal conditional-effect curve still requires additional conditions on local nuisance error, overlap, smoothness and the second-stage learner. [Kennedy](https://arxiv.org/abs/2004.14497)
