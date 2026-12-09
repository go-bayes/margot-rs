use crate::{ArmPolicy, DataError, PolicyRatioState, RawExposureRatio, Result, TransitionKernel};
use margot_core::{Trim, TrimScope};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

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
        let value = ratio.value() / q;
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
    threshold: Option<f64>,
    occasion: Option<usize>,
    trim: Trim,
}
impl<'a> RegularisedJointStepFactor<'a> {
    pub fn raw(self) -> RawJointStepFactor<'a> {
        self.raw
    }
    /// Legacy scalar threshold for pooled-all caps.
    ///
    /// # Panics
    /// Panics if the cap had no shared scalar threshold (e.g. an empty positive-only pool).
    /// Prefer [`Self::threshold_opt`] for scope-aware callers.
    pub fn threshold(self) -> f64 {
        self.threshold.expect("scalar threshold")
    }
    pub fn threshold_opt(self) -> Option<f64> {
        self.threshold
    }
    /// Applied 0-based occasion index when created from a per-occasion cap.
    pub fn occasion(self) -> Option<usize> {
        self.occasion
    }
    pub fn trim(self) -> Trim {
        self.trim
    }
    pub fn value(self) -> f64 {
        match self.threshold {
            Some(cap) => self.raw.value.min(cap),
            None => self.raw.value,
        }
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
#[derive(Clone, Debug, PartialEq)]
enum CapThresholds {
    Shared(Option<f64>),
    PerOccasion(Vec<Option<f64>>),
}
impl CapThresholds {
    fn shared(&self) -> Option<f64> {
        match self {
            Self::Shared(t) => *t,
            Self::PerOccasion(_) => None,
        }
    }
    fn at(&self, occasion: usize) -> Result<Option<f64>> {
        match self {
            Self::Shared(t) => Ok(*t),
            Self::PerOccasion(ts) => ts
                .get(occasion)
                .copied()
                .ok_or(DataError("cap occasion index out of range")),
        }
    }
    fn by_occasion(&self, waves: usize) -> Vec<Option<f64>> {
        match self {
            Self::Shared(t) => vec![*t; waves],
            Self::PerOccasion(ts) => ts.clone(),
        }
    }
}
#[derive(Debug)]
pub struct PooledCap<C = [FactorCounts; 2]> {
    arm: String,
    scope: CapScope,
    thresholds: CapThresholds,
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
        Self::fit_with_trim(arm, scope, rows, trim)
    }

    pub fn fit_with_trim(
        arm: &str,
        scope: CapScope,
        rows: &[[RawJointStepFactor; 2]],
        trim: Trim,
    ) -> Result<Option<Self>> {
        if !trim.is_trimmed() {
            return Ok(None);
        }
        let (thresholds, counts) =
            fit_cap_thresholds(arm, &scope, rows, 2, trim, false, false)?;
        Ok(Some(Self {
            arm: arm.into(),
            scope,
            thresholds,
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
        Self::fit_multi_wave_with_trim(arm, scope, rows, trim)
    }

    pub fn fit_multi_wave_with_trim(
        arm: &str,
        scope: CapScope,
        rows: &[Vec<RawJointStepFactor>],
        trim: Trim,
    ) -> Result<Option<Self>> {
        if !trim.is_trimmed() {
            return Ok(None);
        }
        let waves = rows.first().map_or(0, Vec::len);
        if !(1..=crate::MAX_OCCASIONS).contains(&waves) {
            return Err(DataError("invalid cap pool width"));
        }
        let (thresholds, counts) = fit_cap_thresholds(arm, &scope, rows, waves, trim, false, false)?;
        Ok(Some(Self {
            arm: arm.into(),
            scope,
            thresholds,
            trim,
            counts,
        }))
    }

    /// Fit caps for discrete-time survival step factors where an observed interval
    /// may transition to `Unreached` on the next interval via an absorbing event.
    /// Set `allow_initial_unreached = true` when fitting a suffix window starting after
    /// interval 0 where some rows have already exited.
    pub fn fit_survival_with_trim(
        arm: &str,
        scope: CapScope,
        rows: &[Vec<RawJointStepFactor>],
        trim: Trim,
        allow_initial_unreached: bool,
    ) -> Result<Option<Self>> {
        if !trim.is_trimmed() {
            return Ok(None);
        }
        let waves = rows.first().map_or(0, Vec::len);
        if !(1..=crate::MAX_OCCASIONS).contains(&waves) {
            return Err(DataError("invalid cap pool width"));
        }
        let (thresholds, counts) = fit_cap_thresholds(
            arm,
            &scope,
            rows,
            waves,
            trim,
            allow_initial_unreached,
            true,
        )?;
        Ok(Some(Self {
            arm: arm.into(),
            scope,
            thresholds,
            trim,
            counts,
        }))
    }

    fn fit_multi_wave_window(
        arm: &str,
        scope: CapScope,
        rows: &[Vec<RawJointStepFactor>],
        trim: Trim,
        allow_initial_unreached: bool,
    ) -> Result<Option<Self>> {
        if !trim.is_trimmed() {
            return Ok(None);
        }
        let waves = rows.first().map_or(0, Vec::len);
        if !(1..=crate::MAX_OCCASIONS).contains(&waves) {
            return Err(DataError("invalid cap pool width"));
        }
        let (thresholds, counts) =
            fit_cap_thresholds(arm, &scope, rows, waves, trim, allow_initial_unreached, false)?;
        Ok(Some(Self {
            arm: arm.into(),
            scope,
            thresholds,
            trim,
            counts,
        }))
    }
}

fn type7_quantile(sorted: &[f64], p: f64) -> f64 {
    let rank = (sorted.len() - 1) as f64 * p;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let h = rank - rank.floor();
    if h > 0.0 && sorted[hi] != sorted[lo] {
        (1.0 - h) * sorted[lo] + h * sorted[hi]
    } else {
        sorted[lo]
    }
}

fn fit_cap_thresholds<'a, R: AsRef<[RawJointStepFactor<'a>]>>(
    arm: &str,
    scope: &CapScope,
    rows: &[R],
    waves: usize,
    trim: Trim,
    allow_initial_unreached: bool,
    allow_absorbing_unreached: bool,
) -> Result<(CapThresholds, Vec<FactorCounts>)> {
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
        let mut reached = !allow_initial_unreached
            || steps
                .first()
                .is_some_and(|s| s.observation != ObservationState::Unreached);
        for (idx, step) in steps.iter().enumerate() {
            let is_unreached = step.observation == ObservationState::Unreached;
            let conflict = if allow_absorbing_unreached && idx > 0 {
                !reached && !is_unreached
            } else {
                reached == is_unreached
            };
            if conflict {
                return Err(DataError(
                    "cap row conflicts with cumulative observation masks",
                ));
            }
            reached = step.observation == ObservationState::TransitionObserved;
        }
    }
    let thresholds = match trim.scope() {
        TrimScope::PooledAll => {
            let mut values: Vec<_> = rows
                .iter()
                .flat_map(|r| r.as_ref())
                .map(|raw| raw.value)
                .collect();
            values.sort_unstable_by(f64::total_cmp);
            let threshold = type7_quantile(&values, trim.value());
            if threshold <= 0.0 {
                return Err(DataError("degenerate zero cap"));
            }
            CapThresholds::Shared(Some(threshold))
        }
        TrimScope::PooledPositive => {
            let mut values: Vec<_> = rows
                .iter()
                .flat_map(|r| r.as_ref())
                .map(|raw| raw.value)
                .filter(|&v| v > 0.0)
                .collect();
            if values.is_empty() {
                CapThresholds::Shared(None)
            } else {
                values.sort_unstable_by(f64::total_cmp);
                let threshold = type7_quantile(&values, trim.value());
                if !threshold.is_finite() || threshold <= 0.0 {
                    return Err(DataError("degenerate zero cap"));
                }
                CapThresholds::Shared(Some(threshold))
            }
        }
        TrimScope::PerOccasionPositive => {
            let mut buf = Vec::with_capacity(rows.len());
            let mut per_wave = Vec::with_capacity(waves);
            for t in 0..waves {
                buf.clear();
                for row in rows {
                    let v = row.as_ref()[t].value;
                    if v > 0.0 {
                        buf.push(v);
                    }
                }
                if buf.is_empty() {
                    per_wave.push(None);
                } else {
                    buf.sort_unstable_by(f64::total_cmp);
                    let threshold = type7_quantile(&buf, trim.value());
                    if !threshold.is_finite() || threshold <= 0.0 {
                        return Err(DataError("degenerate zero cap"));
                    }
                    per_wave.push(Some(threshold));
                }
            }
            CapThresholds::PerOccasion(per_wave)
        }
    };
    let mut counts = vec![FactorCounts::default(); waves];
    for row in rows {
        for (t, (raw, count)) in row.as_ref().iter().zip(&mut counts).enumerate() {
            match raw.observation {
                ObservationState::Unreached => count.unreached += 1,
                ObservationState::ReachedCensored => count.reached_censored += 1,
                ObservationState::TransitionObserved if raw.value == 0.0 => count.policy_zero += 1,
                ObservationState::TransitionObserved => {
                    count.positive += 1;
                    let cap = thresholds.at(t)?;
                    count.above_cap += usize::from(cap.is_some_and(|c| raw.value > c));
                }
            }
        }
    }
    Ok((thresholds, counts))
}
impl<C> PooledCap<C> {
    /// Legacy shared scalar threshold for pooled-all caps.
    ///
    /// # Panics
    /// Panics if called on a per-occasion cap or an empty positive-only pool.
    /// Prefer [`Self::shared_threshold`] or [`Self::threshold_at`].
    pub fn threshold(&self) -> f64 {
        self.shared_threshold().expect("shared scalar threshold")
    }
    pub fn shared_threshold(&self) -> Option<f64> {
        self.thresholds.shared()
    }
    pub fn threshold_at(&self, occasion: usize) -> Result<Option<f64>> {
        self.thresholds.at(occasion)
    }
    pub fn thresholds_for_waves(&self, waves: usize) -> Vec<Option<f64>> {
        self.thresholds.by_occasion(waves)
    }
    pub fn trim(&self) -> Trim {
        self.trim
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
        let threshold = match &self.thresholds {
            CapThresholds::Shared(t) => *t,
            CapThresholds::PerOccasion(_) => {
                return Err(DataError("per-occasion cap requires occasion index"));
            }
        };
        Ok(RegularisedJointStepFactor {
            raw,
            threshold,
            occasion: None,
            trim: self.trim,
        })
    }
    pub fn apply_at<'a>(
        &self,
        occasion: usize,
        raw: RawJointStepFactor<'a>,
    ) -> Result<RegularisedJointStepFactor<'a>> {
        if raw.arm != self.arm || raw.cap_scope != &self.scope {
            return Err(DataError("factor arm or cap scope differs from fitted cap"));
        }
        let threshold = self.thresholds.at(occasion)?;
        Ok(RegularisedJointStepFactor {
            raw,
            threshold,
            occasion: matches!(self.thresholds, CapThresholds::PerOccasion(_)).then_some(occasion),
            trim: self.trim,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Law {
    /// Ordered fitted probabilities. Empty when both policies use the exact identity ratio or for continuous exposures.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub g: Vec<f64>,
    /// Continuous density-ratio classifier probability P(Lambda = 1 | H_t, A_t) on factual rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_shift: Option<f64>,
    pub q: f64,
}

fn is_zero_usize(value: &usize) -> bool {
    *value == 0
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
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub estimated_zero_on_observed: usize,
    pub positive: usize,
    pub cap_threshold: Option<f64>,
    pub positive_above_cap: usize,
    pub fraction_positive_above_cap: Option<f64>,
    /// Fraction of the raw positive observed step-factor mass retained by the cap.
    pub retained_factor_mass_fraction: Option<f64>,
    /// Fraction among reached rows with raw exposure ratio outside [0.1,10].
    pub exposure_ratio_outside_fraction: Option<f64>,
    /// Weighted mean of raw exposure ratios among reached rows (continuous exposures).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted_mean_exposure_ratio: Option<f64>,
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
    let caps = vec![cap; skip.len()];
    occasion_support_with_caps(weights, steps, ratios, skip, &caps)
}

pub fn occasion_support_with_caps<
    'a,
    J: AsRef<[RawJointStepFactor<'a>]>,
    R: AsRef<[Option<RawExposureRatio>]>,
>(
    weights: impl ExactSizeIterator<Item = f64>,
    steps: &[J],
    ratios: &[R],
    skip: &[bool],
    caps: &[Option<f64>],
) -> Result<Vec<Support>> {
    occasion_support_inner(weights, steps, ratios, skip, caps, false)
}

fn occasion_support_inner<
    'a,
    J: AsRef<[RawJointStepFactor<'a>]>,
    R: AsRef<[Option<RawExposureRatio>]>,
>(
    weights: impl ExactSizeIterator<Item = f64>,
    steps: &[J],
    ratios: &[R],
    skip: &[bool],
    caps: &[Option<f64>],
    split_estimated_zero: bool,
) -> Result<Vec<Support>> {
    let waves = skip.len();
    if weights.len() == 0
        || caps.len() != waves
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
                        if split_estimated_zero
                            && ratio[t]
                                .is_some_and(|r| r.state() == PolicyRatioState::EstimatedZero)
                        {
                            stats.estimated_zero_on_observed += 1;
                        } else {
                            stats.policy_zero_on_observed += 1;
                        }
                    } else {
                        stats.positive += 1;
                        max_joint[t] = max_joint[t].max(v);
                    }
                }
            }
            stats.positive_above_cap += usize::from(caps[t].is_some_and(|c| v > c));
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
        let cap = caps[t];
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
    policies: &[impl AsRef<TransitionKernel>],
    skip: &[bool],
    arm: &'a str,
    scope: &'a CapScope,
    trim: f64,
) -> Result<MultiWaveArmFactors<'a>> {
    let trim = Trim::try_from(trim).map_err(DataError)?;
    compute_multi_wave_factors_with_trim(rows, laws, policies, skip, arm, scope, trim)
}

pub fn compute_multi_wave_factors_with_trim<'a>(
    rows: &[crate::MultiWaveRow<'_>],
    laws: &BTreeMap<String, Vec<Option<Law>>>,
    policies: &[impl AsRef<TransitionKernel>],
    skip: &[bool],
    arm: &'a str,
    scope: &'a CapScope,
    trim: Trim,
) -> Result<MultiWaveArmFactors<'a>> {
    multi_wave_factor_window(
        rows,
        laws,
        policies,
        skip,
        arm,
        scope,
        FactorWindow::WholeTrim(trim),
    )
}

/// A pooled cap and its cumulative support always use all occasions. An
/// uncapped or per-occasion target suffix needs only the steps from its first regression.
#[derive(Clone, Copy)]
pub enum FactorWindow {
    Whole { trim: f64 },
    WholeTrim(Trim),
    TrimFrom { start: usize, trim: Trim },
    UncappedFrom(usize),
}

#[allow(clippy::too_many_arguments)]
fn build_multi_wave_factors<'a>(
    rows: &[crate::MultiWaveRow<'_>],
    laws: &BTreeMap<String, Vec<Option<Law>>>,
    waves: usize,
    skip: &[bool],
    arm: &'a str,
    scope: &'a CapScope,
    window: FactorWindow,
    is_continuous: bool,
    mut ratio_at: impl FnMut(&crate::MultiWaveRow<'_>, usize, &Law) -> Result<RawExposureRatio>,
) -> Result<MultiWaveArmFactors<'a>> {
    let (start, trim) = match window {
        FactorWindow::Whole { trim } => (0, Trim::try_from(trim).map_err(DataError)?),
        FactorWindow::WholeTrim(trim) => (0, trim),
        FactorWindow::TrimFrom { start, trim } => (start, trim),
        FactorWindow::UncappedFrom(start) => (start, Trim::UNTRIMMED),
    };
    if !(1..=crate::MAX_OCCASIONS).contains(&waves)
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
    let span = waves - start;
    let mut steps = Vec::with_capacity(rows.len());
    let mut ratios = Vec::with_capacity(rows.len());
    let mut ratio_w_sum = vec![0.0_f64; span];
    let mut reached_w_sum = vec![0.0_f64; span];
    for row in rows {
        let law = laws
            .get(row.id)
            .ok_or(DataError("missing participant law"))?;
        let exp_len = if is_continuous {
            row.exposure_continuous.len()
        } else {
            row.exposure.len()
        };
        if row.observed.len() != waves + 1
            || exp_len != waves
            || law.len() != waves
            || !row.observed[0]
            || row.observed.windows(2).any(|w| !w[0] && w[1])
        {
            return Err(DataError("invalid factor row dimensions or masks"));
        }
        let mut joint = Vec::with_capacity(span);
        let mut exposure = Vec::with_capacity(span);
        for t in start..waves {
            if !row.observed[t] {
                exposure.push(None);
                joint.push(RawJointStepFactor::unreached(arm, scope));
                continue;
            }
            let law = law[t].as_ref().ok_or(DataError("missing reached law"))?;
            let ratio = ratio_at(row, t, law)?;
            if is_continuous {
                let idx = t - start;
                reached_w_sum[idx] += row.weight;
                ratio_w_sum[idx] += row.weight * ratio.value();
            }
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
    let cap = MultiWaveCap::fit_multi_wave_window(arm, scope.clone(), &steps, trim, start > 0)?;
    let caps = cap
        .as_ref()
        .map_or_else(|| vec![None; span], |c| c.thresholds_for_waves(span));
    let mut support = occasion_support_inner(
        rows.iter().map(|r| r.weight),
        &steps,
        &ratios,
        &skip[start..],
        &caps,
        is_continuous,
    )?;
    if is_continuous {
        for (idx, stats) in support.iter_mut().enumerate() {
            if reached_w_sum[idx] > 0.0 {
                let mean = ratio_w_sum[idx] / reached_w_sum[idx];
                if mean.is_finite() {
                    stats.weighted_mean_exposure_ratio = Some(mean);
                }
            }
        }
    }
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

pub fn multi_wave_factor_window<'a>(
    rows: &[crate::MultiWaveRow<'_>],
    laws: &BTreeMap<String, Vec<Option<Law>>>,
    policies: &[impl AsRef<TransitionKernel>],
    skip: &[bool],
    arm: &'a str,
    scope: &'a CapScope,
    window: FactorWindow,
) -> Result<MultiWaveArmFactors<'a>> {
    build_multi_wave_factors(
        rows,
        laws,
        policies.len(),
        skip,
        arm,
        scope,
        window,
        false,
        |row, t, law| {
            let observed = row.exposure[t].ok_or(DataError("missing reached exposure"))?;
            if skip[t] {
                policies[t].as_ref().identity_ratio(observed)
            } else {
                policies[t].as_ref().ratio(observed, &law.g)
            }
        },
    )
}

pub fn multi_wave_arm_factor_window<'a>(
    rows: &[crate::MultiWaveRow<'_>],
    laws: &BTreeMap<String, Vec<Option<Law>>>,
    policy: &ArmPolicy,
    skip: &[bool],
    arm: &'a str,
    scope: &'a CapScope,
    window: FactorWindow,
) -> Result<MultiWaveArmFactors<'a>> {
    match policy {
        ArmPolicy::Discrete(kernels) => {
            multi_wave_factor_window(rows, laws, kernels, skip, arm, scope, window)
        }
        ArmPolicy::Continuous(cont) => build_multi_wave_factors(
            rows,
            laws,
            cont.waves().len(),
            skip,
            arm,
            scope,
            window,
            true,
            |row, t, law| {
                let wave = &cont.waves()[t];
                if skip[t] || wave.is_identity() {
                    Ok(wave.identity_ratio())
                } else {
                    let p = law
                        .p_shift
                        .ok_or(DataError("missing continuous density-ratio probability"))?;
                    wave.ratio(row.row_index, p)
                }
            },
        ),
    }
}
