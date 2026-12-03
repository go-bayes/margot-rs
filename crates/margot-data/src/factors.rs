use crate::{DataError, Result};
use margot_core::Trim;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub fn check_probabilities(p: &[f64]) -> Result<()> {
    if p.is_empty()
        || p.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        || (p.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        return Err(DataError("invalid ordered probability vector"));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct PolicySpec {
    domain: Vec<i32>,
    images: Vec<i32>,
}
impl PolicySpec {
    pub fn domain(&self) -> &[i32] {
        &self.domain
    }
    pub fn images(&self) -> &[i32] {
        &self.images
    }
    pub fn is_identity(&self) -> bool {
        self.images == self.domain
    }
    /// For an identity map the singleton preimage gives one without a fitted denominator.
    pub fn identity_ratio(&self, observed: i32) -> Result<RawExposureRatio> {
        if !self.is_identity() || !self.domain.contains(&observed) {
            return Err(DataError(
                "identity ratio requires an identity map and a known level",
            ));
        }
        Ok(RawExposureRatio {
            value: 1.0,
            state: PolicyRatioState::Identity,
            observed_mass_zero: false,
        })
    }
    pub fn new(domain: Vec<i32>, images: Vec<i32>) -> Result<Self> {
        let levels: BTreeSet<_> = domain.iter().copied().collect();
        if levels.is_empty()
            || domain.len() != levels.len()
            || images.len() != domain.len()
            || images.iter().any(|v| !levels.contains(v))
        {
            return Err(DataError("invalid finite-domain policy"));
        }
        Ok(Self { domain, images })
    }
    pub fn assign(&self, natural: i32) -> Result<i32> {
        self.domain
            .iter()
            .position(|&x| x == natural)
            .map(|i| self.images[i])
            .ok_or(DataError("unknown exposure level"))
    }
    pub fn preimage(&self, value: i32) -> Result<Vec<i32>> {
        if !self.domain.contains(&value) {
            return Err(DataError("unknown exposure level"));
        }
        Ok(self
            .domain
            .iter()
            .zip(&self.images)
            .filter_map(|(&x, &y)| (y == value).then_some(x))
            .collect())
    }
    pub fn ratio(&self, observed: i32, probabilities: &[f64]) -> Result<RawExposureRatio> {
        if probabilities.len() != self.domain.len() {
            return Err(DataError("probability width differs from policy domain"));
        }
        check_probabilities(probabilities)?;
        let i = self
            .domain
            .iter()
            .position(|&x| x == observed)
            .ok_or(DataError("unknown exposure level"))?;
        let denominator = probabilities[i];
        let mut indices = self
            .images
            .iter()
            .enumerate()
            .filter(|(_, image)| **image == observed)
            .map(|(i, _)| i);
        let (value, state) = match (indices.next(), indices.next()) {
            (None, _) => (0.0, PolicyRatioState::PolicyZero),
            (Some(j), None) if j == i => (1.0, PolicyRatioState::Identity),
            _ if denominator == 0.0 => {
                return Err(DataError(
                    "nonidentity preimage requires positive denominator",
                ))
            }
            _ => {
                let mass: f64 = self
                    .images
                    .iter()
                    .zip(probabilities)
                    .filter_map(|(&image, &p)| (image == observed).then_some(p))
                    .sum();
                let ratio = mass / denominator;
                if !ratio.is_finite() {
                    return Err(DataError("nonfinite raw exposure ratio"));
                }
                (
                    ratio,
                    if ratio == 0.0 {
                        PolicyRatioState::PolicyZero
                    } else {
                        PolicyRatioState::Positive
                    },
                )
            }
        };
        Ok(RawExposureRatio {
            value,
            state,
            observed_mass_zero: denominator == 0.0,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyRatioState {
    PolicyZero,
    Identity,
    Positive,
}
#[derive(Clone, Copy, Debug)]
pub struct RawExposureRatio {
    value: f64,
    state: PolicyRatioState,
    observed_mass_zero: bool,
}
impl RawExposureRatio {
    pub fn value(self) -> f64 {
        self.value
    }
    pub fn state(self) -> PolicyRatioState {
        self.state
    }
    pub fn observed_mass_zero(self) -> bool {
        self.observed_mass_zero
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationState {
    Unreached,
    ReachedCensored,
    TransitionObserved,
}
#[derive(Clone, Copy, Debug)]
pub struct RawJointStepFactor<'a> {
    arm: &'a str,
    cap_scope: &'a CapScope,
    value: f64,
    observation: ObservationState,
    ratio: Option<RawExposureRatio>,
}
impl<'a> RawJointStepFactor<'a> {
    pub fn arm(&self) -> &'a str {
        self.arm
    }
    pub fn cap_scope(&self) -> &'a CapScope {
        self.cap_scope
    }
    pub fn unreached(arm: &'a str, cap_scope: &'a CapScope) -> Self {
        Self {
            arm,
            cap_scope,
            value: 0.0,
            observation: ObservationState::Unreached,
            ratio: None,
        }
    }
    pub fn censored(arm: &'a str, cap_scope: &'a CapScope) -> Self {
        Self {
            arm,
            cap_scope,
            value: 0.0,
            observation: ObservationState::ReachedCensored,
            ratio: None,
        }
    }
    /// Import an externally computed joint factor on an observed transition.
    /// Separate exposure-ratio diagnostics are available only when supplied through `observed`.
    pub fn from_observed_value(arm: &'a str, cap_scope: &'a CapScope, value: f64) -> Result<Self> {
        if !value.is_finite() || value < 0.0 {
            return Err(DataError("invalid supplied joint factor"));
        }
        Ok(Self {
            arm,
            cap_scope,
            value,
            observation: ObservationState::TransitionObserved,
            ratio: None,
        })
    }
    pub fn observed(
        arm: &'a str,
        cap_scope: &'a CapScope,
        ratio: RawExposureRatio,
        q: f64,
    ) -> Result<Self> {
        if !q.is_finite() || q <= 0.0 || q > 1.0 {
            return Err(DataError("invalid observation denominator"));
        }
        let value = ratio.value / q;
        if !value.is_finite() {
            return Err(DataError("nonfinite raw joint factor"));
        }
        Ok(Self {
            arm,
            cap_scope,
            value,
            observation: ObservationState::TransitionObserved,
            ratio: Some(ratio),
        })
    }
    pub fn value(self) -> f64 {
        self.value
    }
    pub fn observation(self) -> ObservationState {
        self.observation
    }
    pub fn ratio(self) -> Option<RawExposureRatio> {
        self.ratio
    }
}
#[derive(Clone, Copy, Debug)]
pub struct RegularisedJointStepFactor<'a> {
    raw: RawJointStepFactor<'a>,
    threshold: f64,
    trim: Trim,
}
impl<'a> RegularisedJointStepFactor<'a> {
    pub fn raw(self) -> RawJointStepFactor<'a> {
        self.raw
    }
    pub fn threshold(self) -> f64 {
        self.threshold
    }
    pub fn trim(self) -> Trim {
        self.trim
    }
    pub fn value(self) -> f64 {
        self.raw.value.min(self.threshold)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FactorCounts {
    pub unreached: usize,
    pub reached_censored: usize,
    pub policy_zero: usize,
    pub positive: usize,
    pub above_cap: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapScope {
    Training(String),
    FinalCohort,
}
#[derive(Debug)]
pub struct PooledCap<C = [FactorCounts; 2]> {
    arm: String,
    scope: CapScope,
    threshold: f64,
    trim: Trim,
    counts: C,
}
impl PooledCap {
    /// One arm, one training context or frozen final cohort. Include both occasions for every baseline row.
    pub fn fit(
        arm: &str,
        scope: CapScope,
        rows: &[[RawJointStepFactor; 2]],
        trim: f64,
    ) -> Result<Option<Self>> {
        let trim = Trim::try_from(trim).map_err(DataError)?;
        if !trim.is_trimmed() {
            return Ok(None);
        }
        let (threshold, counts) = pooled_threshold(arm, &scope, rows, 2, trim.value())?;
        Ok(Some(Self {
            arm: arm.into(),
            scope,
            threshold,
            trim,
            counts: counts.try_into().expect("two occasions"),
        }))
    }
}

pub type MultiWaveCap = PooledCap<Vec<FactorCounts>>;
impl MultiWaveCap {
    pub fn fit_multi_wave(
        arm: &str,
        scope: CapScope,
        rows: &[Vec<RawJointStepFactor>],
        trim: f64,
    ) -> Result<Option<Self>> {
        let trim = Trim::try_from(trim).map_err(DataError)?;
        if !trim.is_trimmed() {
            return Ok(None);
        }
        let waves = rows.first().map_or(0, Vec::len);
        if !(2..=crate::MAX_OCCASIONS).contains(&waves) {
            return Err(DataError("invalid cap pool width"));
        }
        let (threshold, counts) = pooled_threshold(arm, &scope, rows, waves, trim.value())?;
        Ok(Some(Self {
            arm: arm.into(),
            scope,
            threshold,
            trim,
            counts,
        }))
    }
}

fn pooled_threshold<'a, R: AsRef<[RawJointStepFactor<'a>]>>(
    arm: &str,
    scope: &CapScope,
    rows: &[R],
    waves: usize,
    trim: f64,
) -> Result<(f64, Vec<FactorCounts>)> {
    if arm.is_empty() || rows.is_empty() {
        return Err(DataError("empty cap identity or pool"));
    }
    if matches!(scope, CapScope::Training(id) if id.is_empty()) {
        return Err(DataError("empty training partition identity"));
    }
    for row in rows {
        let steps = row.as_ref();
        if steps.len() != waves || steps.iter().any(|s| s.arm != arm || s.cap_scope != scope) {
            return Err(DataError("factor arm or cap scope differs from pool"));
        }
        let mut reached = true;
        for step in steps {
            if reached == (step.observation == ObservationState::Unreached) {
                return Err(DataError(
                    "cap row conflicts with cumulative observation masks",
                ));
            }
            reached = step.observation == ObservationState::TransitionObserved;
        }
    }
    let mut values: Vec<_> = rows
        .iter()
        .flat_map(|r| r.as_ref())
        .map(|raw| raw.value)
        .collect();
    values.sort_unstable_by(f64::total_cmp);
    let rank = (values.len() - 1) as f64 * trim;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let h = rank - rank.floor();
    let threshold = if h > 0.0 && values[hi] != values[lo] {
        (1.0 - h) * values[lo] + h * values[hi]
    } else {
        values[lo]
    };
    if threshold <= 0.0 {
        return Err(DataError("degenerate zero cap"));
    }
    let mut counts = vec![FactorCounts::default(); waves];
    for row in rows {
        for (raw, count) in row.as_ref().iter().zip(&mut counts) {
            match raw.observation {
                ObservationState::Unreached => count.unreached += 1,
                ObservationState::ReachedCensored => count.reached_censored += 1,
                ObservationState::TransitionObserved if raw.value == 0.0 => count.policy_zero += 1,
                ObservationState::TransitionObserved => {
                    count.positive += 1;
                    count.above_cap += usize::from(raw.value > threshold);
                }
            }
        }
    }
    Ok((threshold, counts))
}
impl<C> PooledCap<C> {
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    pub fn scope(&self) -> &CapScope {
        &self.scope
    }
    pub fn arm(&self) -> &str {
        &self.arm
    }
    pub fn counts(&self) -> &C {
        &self.counts
    }
    /// ```compile_fail
    /// use margot_data::{PooledCap, RawJointStepFactor};
    /// fn twice(cap: &PooledCap, raw: RawJointStepFactor) { cap.apply(cap.apply(raw).unwrap()); }
    /// ```
    pub fn apply<'a>(&self, raw: RawJointStepFactor<'a>) -> Result<RegularisedJointStepFactor<'a>> {
        if raw.arm != self.arm || raw.cap_scope != &self.scope {
            return Err(DataError("factor arm or cap scope differs from fitted cap"));
        }
        Ok(RegularisedJointStepFactor {
            raw,
            threshold: self.threshold,
            trim: self.trim,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Law {
    /// Ordered fitted probabilities. Empty when both policies use the exact identity ratio.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub g: Vec<f64>,
    pub q: f64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Support {
    /// If true, no observed exposure mass was estimated at this occasion.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub skipped_identity_exposure_law: bool,
    pub reached: usize,
    pub observed: usize,
    pub zero_observed_mass: usize,
    pub unreached: usize,
    pub reached_censored: usize,
    pub policy_zero_on_observed: usize,
    pub positive: usize,
    pub cap_threshold: Option<f64>,
    pub positive_above_cap: usize,
    pub fraction_positive_above_cap: Option<f64>,
    /// Fraction of the raw positive observed step-factor mass retained by the cap.
    pub retained_factor_mass_fraction: Option<f64>,
    /// Fraction among reached rows with raw exposure ratio outside [0.1,10].
    pub exposure_ratio_outside_fraction: Option<f64>,
    /// All baseline rows, including structural zeros.
    pub raw_joint_outside_fraction: f64,
    /// Kish ESS of baseline weights times the cumulative uncapped joint factor.
    pub effective_sample_size: Option<f64>,
}

pub fn occasion_support<
    'a,
    J: AsRef<[RawJointStepFactor<'a>]>,
    R: AsRef<[Option<RawExposureRatio>]>,
>(
    weights: impl ExactSizeIterator<Item = f64>,
    steps: &[J],
    ratios: &[R],
    skip: &[bool],
    cap: Option<f64>,
) -> Result<Vec<Support>> {
    let waves = skip.len();
    if weights.len() == 0
        || weights.len() != steps.len()
        || steps.len() != ratios.len()
        || steps.iter().any(|v| v.as_ref().len() != waves)
        || ratios.iter().any(|v| v.as_ref().len() != waves)
    {
        return Err(DataError("support dimensions differ from factor rows"));
    }
    let mut support: Vec<_> = (0..waves).map(|_| Support::default()).collect();
    // Use log weights for ESS so that rescaling the baseline weights cannot overflow products.
    let mut logs = vec![Vec::new(); waves];
    let mut extreme_ratio = vec![0usize; waves];
    let mut extreme_joint = vec![0usize; waves];
    let mut max_joint = vec![0.0_f64; waves];
    let n = weights.len();
    for ((weight, joint), ratio) in weights.zip(steps).zip(ratios) {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(DataError("invalid baseline population weight"));
        }
        let (joint, ratio) = (joint.as_ref(), ratio.as_ref());
        let mut log_w = Some(weight.ln());
        for (t, stats) in support.iter_mut().enumerate() {
            let v = joint[t].value();
            if let Some(r) = ratio[t] {
                stats.reached += 1;
                stats.zero_observed_mass += usize::from(r.observed_mass_zero());
                extreme_ratio[t] += usize::from(!(0.1..=10.0).contains(&r.value()));
            }
            match joint[t].observation() {
                ObservationState::Unreached => stats.unreached += 1,
                ObservationState::ReachedCensored => stats.reached_censored += 1,
                ObservationState::TransitionObserved => {
                    stats.observed += 1;
                    if v == 0.0 {
                        stats.policy_zero_on_observed += 1;
                    } else {
                        stats.positive += 1;
                        max_joint[t] = max_joint[t].max(v);
                    }
                }
            }
            stats.positive_above_cap += usize::from(cap.is_some_and(|c| v > c));
            extreme_joint[t] += usize::from(!(0.1..=10.0).contains(&v));
            // A zero step removes this row from the current and later cumulative ESS.
            if v == 0.0 {
                log_w = None;
            } else if let Some(log_w) = &mut log_w {
                *log_w += v.ln();
                logs[t].push(*log_w);
            }
        }
    }
    for (t, stats) in support.iter_mut().enumerate() {
        stats.skipped_identity_exposure_law = skip[t];
        stats.exposure_ratio_outside_fraction =
            (stats.reached > 0).then(|| extreme_ratio[t] as f64 / stats.reached as f64);
        stats.raw_joint_outside_fraction = extreme_joint[t] as f64 / n as f64;
        stats.cap_threshold = cap;
        stats.fraction_positive_above_cap = cap.and_then(|_| {
            (stats.positive > 0).then(|| stats.positive_above_cap as f64 / stats.positive as f64)
        });
        if max_joint[t] > 0.0 {
            stats.retained_factor_mass_fraction = Some(match cap {
                Some(cap) if stats.positive_above_cap > 0 => {
                    // Both sums use the same scale to avoid overflow.
                    let scale = max_joint[t];
                    let (raw, capped) = steps
                        .iter()
                        .map(|row| row.as_ref()[t].value())
                        .fold((0.0, 0.0), |(raw, capped), v| {
                            (raw + v / scale, capped + v.min(cap) / scale)
                        });
                    capped / raw
                }
                _ => 1.0,
            });
        }
        if let Some(max) = logs[t].iter().copied().reduce(f64::max) {
            let (sum, sq) = logs[t]
                .iter()
                .map(|l| (l - max).exp())
                .fold((0.0, 0.0), |(s, q), v| (s + v, q + v * v));
            stats.effective_sample_size = Some(sum * sum / sq);
        }
    }
    Ok(support)
}
/// Raw steps and exposure diagnostics in the supplied baseline row order.
pub struct MultiWaveArmFactors<'a> {
    pub steps: Vec<Vec<RawJointStepFactor<'a>>>,
    pub raw_exposure_ratios: Vec<Vec<Option<f64>>>,
    pub support: Vec<Support>,
    pub cap: Option<MultiWaveCap>,
}

impl<'a> MultiWaveArmFactors<'a> {
    pub fn raw_joint_steps(&self) -> impl Iterator<Item = Vec<f64>> + use<'_, 'a> {
        self.steps
            .iter()
            .map(|row| row.iter().map(|s| s.value()).collect())
    }
}

/// A training or final cap is fitted only when requested. A caller constructing
/// validation targets applies the cap fitted on the complementary training rows.
pub fn compute_multi_wave_factors<'a>(
    rows: &[crate::MultiWaveRow<'_>],
    laws: &BTreeMap<String, Vec<Option<Law>>>,
    policies: &[PolicySpec],
    skip: &[bool],
    arm: &'a str,
    scope: &'a CapScope,
    trim: f64,
) -> Result<MultiWaveArmFactors<'a>> {
    multi_wave_factor_window(
        rows,
        laws,
        policies,
        skip,
        arm,
        scope,
        FactorWindow::Whole { trim },
    )
}

/// A pooled cap and its cumulative support always use all occasions. An
/// uncapped target suffix needs only the steps from its first regression.
#[derive(Clone, Copy)]
pub enum FactorWindow {
    Whole { trim: f64 },
    UncappedFrom(usize),
}

pub fn multi_wave_factor_window<'a>(
    rows: &[crate::MultiWaveRow<'_>],
    laws: &BTreeMap<String, Vec<Option<Law>>>,
    policies: &[PolicySpec],
    skip: &[bool],
    arm: &'a str,
    scope: &'a CapScope,
    window: FactorWindow,
) -> Result<MultiWaveArmFactors<'a>> {
    let (start, trim) = match window {
        FactorWindow::Whole { trim } => (0, trim),
        FactorWindow::UncappedFrom(start) => (start, 1.0),
    };
    let waves = policies.len();
    if !(2..=crate::MAX_OCCASIONS).contains(&waves)
        || start >= waves
        || skip.len() != waves
        || rows.is_empty()
        || rows.len() != laws.len()
    {
        return Err(DataError("factor dimensions differ from the cohort"));
    }
    if rows.iter().map(|row| row.id).collect::<BTreeSet<_>>().len() != rows.len() {
        return Err(DataError("duplicate factor participant ID"));
    }
    let mut steps = Vec::with_capacity(rows.len());
    let mut ratios = Vec::with_capacity(rows.len());
    for row in rows {
        let law = laws
            .get(row.id)
            .ok_or(DataError("missing participant law"))?;
        if row.observed.len() != waves + 1
            || row.exposure.len() != waves
            || law.len() != waves
            || !row.observed[0]
            || row.observed.windows(2).any(|w| !w[0] && w[1])
        {
            return Err(DataError("invalid factor row dimensions or masks"));
        }
        let mut joint = Vec::with_capacity(waves - start);
        let mut exposure = Vec::with_capacity(waves - start);
        for t in start..waves {
            if !row.observed[t] {
                exposure.push(None);
                joint.push(RawJointStepFactor::unreached(arm, scope));
                continue;
            }
            let law = law[t].as_ref().ok_or(DataError("missing reached law"))?;
            let observed = row.exposure[t].ok_or(DataError("missing reached exposure"))?;
            let ratio = if skip[t] {
                policies[t].identity_ratio(observed)?
            } else {
                policies[t].ratio(observed, &law.g)?
            };
            exposure.push(Some(ratio));
            joint.push(if row.observed[t + 1] {
                RawJointStepFactor::observed(arm, scope, ratio, law.q)?
            } else {
                RawJointStepFactor::censored(arm, scope)
            });
        }
        steps.push(joint);
        ratios.push(exposure);
    }
    let cap = MultiWaveCap::fit_multi_wave(arm, scope.clone(), &steps, trim)?;
    let support = occasion_support(
        rows.iter().map(|r| r.weight),
        &steps,
        &ratios,
        &skip[start..],
        cap.as_ref().map(PooledCap::threshold),
    )?;
    let raw_exposure_ratios = ratios
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|r| r.map(RawExposureRatio::value))
                .collect()
        })
        .collect();
    Ok(MultiWaveArmFactors {
        steps,
        raw_exposure_ratios,
        support,
        cap,
    })
}
