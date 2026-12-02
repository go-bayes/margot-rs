# Outer cross-fitting and confidence intervals

## I1. What outer cross-fitting contributes

Outer cross-fitting makes each participant's fitted nuisance functions independent of that participant's entire held-out record, conditional on the fixed split under independent sampling and a split independent of the sampled values. For clustered data, the corresponding unit is an entire independent cluster. Fit every preprocessing step, nuisance model, tuning decision and recursive training target on the other folds; evaluate the score on the held-out fold. A prediction may use that held-out participant's declared history, but the function being evaluated was learned elsewhere.

Cross-fitting controls the contribution of overfitting to the empirical score. An orthogonal score also reduces first-order sensitivity to nuisance estimation near the true functions. Both ingredients matter. Cross-fitting alone does not remove bias from a wrong score, unmeasured confounding, persistent truncation, unsupported target weights or insufficient nuisance convergence. The distinction between selection within training and final held-out evaluation underlies [double/debiased machine learning](https://arxiv.org/abs/1608.00060).

Inner validation and outer cross-fitting have different purposes. Inner validation selects learners using data inside the outer training set. Outer cross-fitting supports inference for the resulting score. Strict inner isolation is the present algorithm's design choice; the need for outer isolation does not establish that every valid alternative must use this expensive inner construction. Any cheaper construction would require its own contract and review.

## I2. A sufficient asymptotic target for the fully uncapped route

This argument concerns E6's UncappedReference graph, which uses raw factors in both training targets and final evaluation.

Let K denote the number of independent clusters; singleton clusters include independent participants. For cluster k define its baseline weight total W_k and true weighted augmented-outcome total Z_k^d for arm d. Let a=E[W_k]>0 and theta_d=E[Z_k^d]/a. The G1 participant target under iid cluster sampling equals this ratio of cluster expectations. Define the cluster influence contribution

$$
\xi_k^d=\{Z_k^d-\theta_d W_k\}/a.
$$

The implementation-specific inferential goal is the joint expansion

$$
\sqrt K(\widehat\theta_d-\theta_d)
=K^{-1/2}\sum_{k=1}^K\xi_k^d+o_P(1)
$$

for both arms, with consistently estimated covariance. The same expansion for their difference supplies paired inference. Folds are not independent replicates: their training sets overlap. Standard errors therefore come from aligned participant/cluster score contributions, not the standard deviation of F fold estimates divided by the square root of F.

A deliberately restricted sufficient route would use iid clusters of uniformly bounded size, bounded known positive baseline weights, bounded outcomes or adequate higher moments, fixed F with nonvanishing validation proportions, and bounded required true and fitted inverse probabilities. Histories retain the variables defining the weight. These are assumptions for a theorem, not automatic data checks or a request to insert numerical probability floors. More general cluster-size or weight regimes require corresponding cluster-level conditions.

The decomposition can be stated exactly before taking limits. Let $I_v$ be validation fold $v$, $K_v$ its cluster count and $P_v$ its empirical average. For each $v$, let $P$ integrate a fresh independent cluster while treating that fold's training fit as fixed. This conditioning is fold-specific, not joint conditioning on every fold's fitted functions. Write $\widehat Z_v$ for that fold's fitted uncapped weighted augmented-outcome total, and define $\delta_v=\widehat Z_v-Z$ using the true total $Z$ for the same arm. With $\overline W$ the observed average cluster weight, the ratio estimator obeys

$$
\widehat\theta-\theta=\frac{1}{\overline W}\left[\frac1K\sum_k(Z_k-\theta W_k)+\sum_v\frac{K_v}{K}(P_v-P)\delta_v+\sum_v\frac{K_v}{K}P\delta_v\right].
$$

The first term supplies the limiting cluster influence contribution. Outer isolation controls the second, centred validation fluctuation under L2 convergence. The last term is the training-conditional drift that needs a sufficiently small remainder. The decomposition does not assume independence of fold estimates.

Condition on each fold's training data. Require the estimated cluster score to converge in L2 to the true cluster score and require the mean drift of that score to be o_P(K^-1/2). The held-out empirical fluctuation of the score difference is then negligible for fixed F under the stated moment conditions; a cluster central limit theorem supplies the leading term. Ratio linearisation also requires convergence of the mean weight total. An ordinary standardised normal interval requires a finite, non-zero limiting variance for the reported contrast; a degenerate variance receives an explicit status. The G1 variance uses centred weighted cluster totals and estimates the covariance of that leading term.

The unresolved statistical obligation is to prove the required drift bound for the precise uncapped recursive fitting algorithm. A familiar sufficient pattern is that the sum of appropriate nuisance-error products is o_P(K^-1/2), with each factor converging and the score satisfying the required moment bounds. Two errors of order o_P(K^-1/4) satisfy a product requirement; two errors merely of order O_P(K^-1/4) need not. In longitudinal SDR, the regression error is relative to the correct recursively defined conditional target, and the mechanism includes observation as well as exposure. The applicable norms, propagation factors and remainder must be derived for this algorithm; generic prediction accuracy or a reported cross-validation loss cannot certify them.

The [LMTP paper, section 5.3 and its remainder results](https://arxiv.org/html/2006.01366v3) provides the relevant SDR framework. The proposed weighted, censored and clustered implementation still needs the stated adaptation. Sequential robustness of consistency alone does not establish a normal limit or a valid plug-in variance under every mixed-correctness configuration. The first inferential development should therefore prove and test a bounded all-correct nuisance regime before claiming broader robustness of confidence intervals.

## I3. Persistent caps require an additional argument

The present pooled 0.99 profile does not inherit an uncapped influence-function interval simply because its nuisance fits are cross-fitted. Its final threshold uses the complete held-out factor matrix, so the final score has an extra dependence on evaluation data. Learning a threshold entirely in training would remove that particular dependence, but would define a different profile and would not itself eliminate regularisation bias.

A one-occasion algebraic example shows the distinction. Take complete observation, unit weights, exposure probabilities (0.005, 0.795, 0.2), the same lower-by-one policy, and outcome Y equal to one at exposure zero and zero otherwise. The causal mean under the policy is 0.8. The raw exposure ratios are (160, 0.2/0.795, 0). With a deliberately wrong regression Q=0 and the correct mechanism, the uncapped mean score equals 0.8. The population 0.99 quantile of the ratio is 0.2/0.795, because the ratio of 160 occupies only 0.5% of the distribution. Capping at that quantile gives mean score 0.005 times (0.2/0.795), approximately 0.001258. Independent training and validation samples do not repair this population discrepancy. This is an analytic failure example, not a fitted study or a claim that every capped analysis has this bias.

Even when the outcome regression converges to truth, a fixed active cap can leave first-order sensitivity to its estimation error. In a one-stage setting with complete observation, true ratio r, capped ratio r_c, true conditional outcome mean m and fitted Q, the mean drift is E[(r_c-r)(m-Q)] when r is otherwise correct. A persistent difference r_c-r need not make that drift smaller than K^-1/2. That is why a cap learned only in training does not automatically recover the usual orthogonal-score result.

For the current profile, retain `causal_interval_unavailable_regularisation`. Candidate future routes are a separately specified uncapped inferential analysis; a regularisation sequence whose additional bias and score difference are proved negligible at the required rate; or an estimator-specific analysis that accounts for the cap and its estimation. Each route needs a named statistical contract and proof, followed by simulations. Bootstrap resampling, even with the complete pipeline refitted, does not generally remove persistent bias relative to the causal target.

## I4. Requirements exposed in the plan

`InferencePlan` records the target and profile, independent sampling unit, outer membership digest, score definition, weight-mechanism premise, theorem/reference identity, asserted moment/rate conditions, variance aggregation, nominal confidence level, critical value and implementation-validation status. An assumption can be declared and reviewed, but never marked empirically verified merely because a validator passes.

The present capped plan returns point estimates with unavailable causal intervals. For the fully uncapped reference, inference_basis is unknown until the algorithm-specific theorem and corresponding implementation validation exist. The theoretical plan can describe a candidate influence-function interval conditional on its named assumptions; it cannot label a computed interval validated or reach execution_candidate for an interval-required request. An uncapped reference interval cannot be attached to a capped point estimate. Known-rule weight inference does not automatically cover a weight model estimated using all participants. Such estimation may require extra influence terms or a separately derived cross-fitting strategy; simply splitting the weight model would also require a precise target definition.

Both policies use identical outer folds, baseline IDs and target weights. Contributions are paired before variance calculation. Repeated outer splits would be a separate method with a declared aggregation and uncertainty rule; selecting the split with the smallest standard error is prohibited. Few independent clusters, estimated weights, unresolved causal justification and missing numerical validation remain distinct limitations even when outer cross-fitting is correctly implemented.
