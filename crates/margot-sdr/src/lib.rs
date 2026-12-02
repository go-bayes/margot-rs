#![forbid(unsafe_code)]
//! Two-occasion SDR from supplied cross-fitted predictions in baseline row order.
//! The caller supplies both policies for the same target, outcome scale and validation rows.
//! Intervals for the uncapped functional assume the M5 nuisance-rate and sampling conditions.

pub use margot_core::{
    InferenceRequest, OutcomeKind as OutcomeScale, Profile, SamplingUnit, WeightMechanism,
};
use margot_data::{
    CapScope, DataError, ObservationState, RawJointStepFactor, RegularisedJointStepFactor,
};
use std::collections::{BTreeMap, BTreeSet};

/// Two-sided asymptotic normal interval with confidence level 0.95.
pub const NORMAL_975: f64 = 1.959963984540054;
type Result<T> = std::result::Result<T, DataError>;

#[derive(Clone, Copy, Debug)]
pub enum StepFactor<'a> {
    Uncapped(RawJointStepFactor<'a>),
    Capped(RegularisedJointStepFactor<'a>),
}
impl StepFactor<'_> {
    fn checked(
        self,
        arm: &str,
        profile: Profile,
        state: ObservationState,
        cap: &mut Option<f64>,
    ) -> Result<f64> {
        let (raw, value) = match (profile, self) {
            (Profile::UncappedReference, Self::Uncapped(raw)) => (raw, raw.value()),
            (Profile::PooledQuantile99, Self::Capped(f)) => {
                if cap.is_some_and(|c| c != f.threshold()) {
                    return Err(DataError("multiple final thresholds for one arm"));
                }
                *cap = Some(f.threshold());
                (f.raw(), f.value())
            }
            _ => return Err(DataError("step factor does not match requested profile")),
        };
        if raw.arm() != arm
            || raw.cap_scope() != &CapScope::FinalCohort
            || raw.observation() != state
        {
            return Err(DataError(
                "step factor disagrees with arm, scope or observation transition",
            ));
        }
        Ok(value)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ArmPredictions<'a> {
    pub factors: [StepFactor<'a>; 2],
    /// Natural and shifted evaluations of this arm's fitted regressions.
    pub m1_nat: Option<f64>,
    pub m1_shift: f64,
    pub m2_nat: Option<f64>,
    pub m2_shift: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Participant<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub baseline_population_weight: f64,
    pub observed: [bool; 3],
    pub outcome: Option<f64>,
    pub shifted: ArmPredictions<'a>,
    pub natural: ArmPredictions<'a>,
}

#[derive(Clone, Copy, Debug)]
pub struct Specification<'a> {
    pub shifted_arm: &'a str,
    pub natural_arm: &'a str,
    pub profile: Profile,
    pub sampling_unit: SamplingUnit,
    pub weight_mechanism: WeightMechanism,
}

#[derive(Debug)]
pub struct Contribution<'a> {
    pub participant_id: &'a str,
    /// Full augmented outcome at baseline (shifted minus natural for the contrast).
    pub phi: f64,
    /// Baseline weight times the centred augmented outcome, divided by the mean baseline weight.
    pub d: f64,
}
#[derive(Debug)]
pub struct Estimate<'a> {
    pub point: f64,
    pub standard_error: Option<f64>,
    pub confidence_interval: Option<[f64; 2]>,
    pub contributions: Vec<Contribution<'a>>,
    /// U for each declared independent unit (singleton totals for participant sampling).
    pub unit_totals: BTreeMap<&'a str, f64>,
}
/// Restore the fixed diagnostic labels carried in saved estimates.
pub fn read_interval_reasons<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Vec<&'static str>, D::Error> {
    const REASONS: &[&str] = &[
        "causal_interval_unavailable_regularisation",
        "causal_interval_unavailable_weight_mechanism",
        "causal_interval_unavailable_too_few_units",
        "point_only_requested",
        "risk_ratio_nonpositive_arm_mean",
        "risk_ratio_nonfinite_log_variance",
        "risk_ratio_interval_out_of_range",
    ];
    <Vec<String> as serde::Deserialize>::deserialize(de)?
        .iter()
        .map(|s| {
            REASONS
                .iter()
                .copied()
                .find(|r| *r == s)
                .ok_or_else(|| serde::de::Error::unknown_variant(s, REASONS))
        })
        .collect()
}

/// Ratio of paired arm means with inference on the log scale.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct RiskRatioEstimate {
    pub ratio: Option<f64>,
    pub log_ratio: Option<f64>,
    pub log_variance: Option<f64>,
    pub log_standard_error: Option<f64>,
    pub confidence_interval: Option<[f64; 2]>,
    #[serde(deserialize_with = "read_interval_reasons")]
    pub interval_unavailable_reasons: Vec<&'static str>,
}

pub type PairedResult<'a> = PairedSdrEstimate<'a>;

#[derive(Debug)]
pub struct PairedSdrEstimate<'a> {
    pub specification: Specification<'a>,
    pub shifted: Estimate<'a>,
    pub natural: Estimate<'a>,
    pub contrast: Estimate<'a>,
    /// Covariance of the two arm estimates using the declared independent units.
    pub arm_covariance: Option<f64>,
    pub risk_ratio: Option<RiskRatioEstimate>,
    pub independent_units: usize,
    pub interval_unavailable_reasons: Vec<&'static str>,
    pub shifted_threshold: Option<f64>,
    pub natural_threshold: Option<f64>,
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DataError("nonfinite SDR arithmetic"))
    }
}
fn required(value: Option<f64>) -> Result<f64> {
    value.filter(|v| v.is_finite()).ok_or(DataError(
        "missing or nonfinite required nuisance prediction or outcome",
    ))
}
fn augmented(shift: f64, factor: f64, next: Option<f64>, natural: Option<f64>) -> Result<f64> {
    if factor == 0.0 {
        return finite(shift);
    }
    finite(shift + factor * (required(next)? - required(natural)?))
}
fn phi(
    row: &Participant<'_>,
    predictions: ArmPredictions<'_>,
    arm: &str,
    profile: Profile,
    cap: &mut Option<f64>,
) -> Result<f64> {
    let [_, r2, r3] = row.observed;
    use ObservationState::{ReachedCensored, TransitionObserved, Unreached};
    let first = if r2 {
        TransitionObserved
    } else {
        ReachedCensored
    };
    let second = if !r2 {
        Unreached
    } else if r3 {
        TransitionObserved
    } else {
        ReachedCensored
    };
    let h1 = predictions.factors[0].checked(arm, profile, first, cap)?;
    let h2 = predictions.factors[1].checked(arm, profile, second, cap)?;
    if !r2 || h1 == 0.0 {
        return finite(predictions.m1_shift);
    }
    let phi2 = augmented(
        required(predictions.m2_shift)?,
        h2,
        row.outcome,
        predictions.m2_nat,
    )?;
    augmented(predictions.m1_shift, h1, Some(phi2), predictions.m1_nat)
}

struct WeightedId<'a> {
    id: &'a str,
    cluster: Option<&'a str>,
    baseline_population_weight: f64,
}
struct Baseline<'a> {
    rows: Vec<WeightedId<'a>>,
    units: Vec<&'a str>,
    scale: f64,
    scaled_total: f64,
}
impl<'a> Baseline<'a> {
    fn new(rows: Vec<WeightedId<'a>>, sampling: SamplingUnit) -> Result<Self> {
        if rows.is_empty() {
            return Err(DataError("empty baseline cohort"));
        }
        let mut ids = BTreeSet::new();
        let mut units = Vec::with_capacity(rows.len());
        let mut scale = 0.0_f64;
        for row in &rows {
            if row.id.is_empty() || !ids.insert(row.id) {
                return Err(DataError("missing or duplicate participant identity"));
            }
            let w = row.baseline_population_weight;
            if !w.is_finite() || w <= 0.0 {
                return Err(DataError("invalid baseline population weight"));
            }
            let unit = match sampling {
                SamplingUnit::Participant => row.id,
                SamplingUnit::Cluster => row
                    .cluster
                    .filter(|id| !id.is_empty())
                    .ok_or(DataError("missing cluster identity"))?,
            };
            units.push(unit);
            scale = scale.max(w);
        }
        let scaled_total = rows
            .iter()
            .map(|r| r.baseline_population_weight / scale)
            .sum();
        Ok(Self {
            rows,
            units,
            scale,
            scaled_total,
        })
    }
    fn influence(&self, weight: f64, residual: f64) -> f64 {
        (weight / self.scale) * (self.rows.len() as f64 / self.scaled_total) * residual
    }

    fn estimate(&self, values: &[f64], retain_contributions: bool) -> Result<Estimate<'a>> {
        // Normalise before multiplying by the outcome. Preserve constant responses exactly.
        let point = if values.iter().all(|&v| v == values[0]) {
            values[0]
        } else {
            let mut sum = 0.0;
            let mut correction = 0.0;
            for (row, &v) in self.rows.iter().zip(values) {
                let term = (row.baseline_population_weight / self.scale / self.scaled_total) * v;
                let next = sum + term;
                correction += if f64::abs(sum) >= term.abs() {
                    (sum - next) + term
                } else {
                    (term - next) + sum
                };
                sum = next;
            }
            finite(sum + correction)?
        };
        let mut contributions = Vec::with_capacity(if retain_contributions {
            values.len()
        } else {
            0
        });
        let mut unit_totals = BTreeMap::new();
        for ((row, &phi), &unit) in self.rows.iter().zip(values).zip(&self.units) {
            let w = row.baseline_population_weight;
            let residual = phi - point;
            let d = finite(self.influence(w, residual))?;
            if retain_contributions {
                contributions.push(Contribution {
                    participant_id: row.id,
                    phi,
                    d,
                });
            }
            let total = unit_totals.entry(unit).or_insert(0.0);
            *total = finite(*total + w * residual)?;
        }
        Ok(Estimate {
            point,
            contributions,
            unit_totals,
            standard_error: None,
            confidence_interval: None,
        })
    }

    // Scale unit totals before their cross-products to avoid squaring the raw weight scale.
    fn covariance(&self, a: &Estimate<'_>, b: &Estimate<'_>) -> Result<f64> {
        let k = a.unit_totals.len() as f64;
        let normalise = |u: &f64| (u / self.scale) / self.scaled_total;
        let mean_a = a.unit_totals.values().map(normalise).sum::<f64>() / k;
        let mean_b = b.unit_totals.values().map(normalise).sum::<f64>() / k;
        let sum: f64 = a
            .unit_totals
            .values()
            .zip(b.unit_totals.values())
            .map(|(a, b)| (normalise(a) - mean_a) * (normalise(b) - mean_b))
            .sum();
        finite(k / (k - 1.0) * sum)
    }

    fn risk_ratio(
        &self,
        a: f64,
        b: f64,
        shifted_phi: &[f64],
        natural_phi: &[f64],
        inference_reasons: &[&'static str],
    ) -> RiskRatioEstimate {
        let ratio = (b > 0.0).then(|| a / b).filter(|r| r.is_finite());
        let log_ratio = (a > 0.0 && b > 0.0).then(|| match ratio {
            Some(r) if r > 0.0 => r.ln(),
            _ => a.ln() - b.ln(),
        });
        let mut rr = RiskRatioEstimate {
            ratio,
            log_ratio,
            log_variance: None,
            log_standard_error: None,
            confidence_interval: None,
            interval_unavailable_reasons: inference_reasons.to_vec(),
        };
        let Some(log_rr) = log_ratio else {
            rr.interval_unavailable_reasons
                .push("risk_ratio_nonpositive_arm_mean");
            return rr;
        };
        if !rr.interval_unavailable_reasons.is_empty() {
            return rr;
        }
        // Work with weight-normalised participant influences so raw unit totals need
        // neither be squared nor divided back from subnormal weight scales.
        let n = self.rows.len() as f64;
        let mut totals = BTreeMap::new();
        for (i, &unit) in self.units.iter().enumerate() {
            let w = self.rows[i].baseline_population_weight;
            let s = self.influence(w, shifted_phi[i] - a);
            let t = self.influence(w, natural_phi[i] - b);
            *totals.entry(unit).or_insert(0.0) += (s / n) / a - (t / n) / b;
        }
        let k = totals.len() as f64;
        let mean = totals.values().sum::<f64>() / k;
        let variance = k / (k - 1.0) * totals.values().map(|u| (u - mean).powi(2)).sum::<f64>();
        if !variance.is_finite() {
            rr.interval_unavailable_reasons
                .push("risk_ratio_nonfinite_log_variance");
            return rr;
        }
        let se = variance.sqrt();
        rr.log_variance = Some(variance);
        rr.log_standard_error = Some(se);
        let interval = [
            (log_rr - NORMAL_975 * se).exp(),
            (log_rr + NORMAL_975 * se).exp(),
        ];
        if interval[0] > 0.0 && interval[1].is_finite() {
            rr.confidence_interval = Some(interval);
        } else {
            rr.interval_unavailable_reasons
                .push("risk_ratio_interval_out_of_range");
        }
        rr
    }
}

/// Subtract aligned augmented outcomes before centring and aggregating by independent unit.
pub fn estimate_paired<'a>(
    spec: Specification<'a>,
    rows: &[Participant<'a>],
) -> Result<PairedResult<'a>> {
    estimate_paired_sdr(spec, rows, InferenceRequest::PointAllowed)
}

/// Evaluate the paired functional and compute covariance only for requested, eligible intervals.
pub fn estimate_paired_sdr<'a>(
    spec: Specification<'a>,
    rows: &[Participant<'a>],
    inference: InferenceRequest,
) -> Result<PairedResult<'a>> {
    estimate_paired_for_outcome(spec, rows, inference, OutcomeScale::Continuous, false)
}

/// Binary outcomes include the risk ratio. Other scales can explicitly request a ratio of means.
pub fn estimate_paired_for_outcome<'a>(
    spec: Specification<'a>,
    rows: &[Participant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    request_risk_ratio: bool,
) -> Result<PairedSdrEstimate<'a>> {
    estimate_paired_with_contributions(
        spec,
        rows,
        inference,
        outcome_scale,
        request_risk_ratio,
        true,
    )
}

/// Select whether to return participant contributions and independent-unit totals after inference.
pub fn estimate_paired_with_contributions<'a>(
    spec: Specification<'a>,
    rows: &[Participant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    request_risk_ratio: bool,
    retain_contributions: bool,
) -> Result<PairedSdrEstimate<'a>> {
    if outcome_scale == OutcomeScale::Binary
        && rows
            .iter()
            .filter(|row| row.observed[2])
            .filter_map(|row| row.outcome)
            .any(|y| y != 0.0 && y != 1.0)
    {
        return Err(DataError("binary outcomes must be zero or one"));
    }
    if spec.shifted_arm.is_empty()
        || spec.natural_arm.is_empty()
        || spec.shifted_arm == spec.natural_arm
    {
        return Err(DataError("two distinct arm identities required"));
    }
    let ids = rows
        .iter()
        .map(|row| {
            if !row.observed[0] || row.observed[2] && !row.observed[1] {
                return Err(DataError("non-monotone observation masks"));
            }
            Ok(WeightedId {
                id: row.id,
                cluster: row.cluster,
                baseline_population_weight: row.baseline_population_weight,
            })
        })
        .collect::<Result<_>>()?;
    let cohort = Baseline::new(ids, spec.sampling_unit)?;
    let mut shifted_threshold = None;
    let mut natural_threshold = None;
    let mut shifted_phi = Vec::with_capacity(rows.len());
    let mut natural_phi = Vec::with_capacity(rows.len());

    for row in rows {
        let shifted = phi(
            row,
            row.shifted,
            spec.shifted_arm,
            spec.profile,
            &mut shifted_threshold,
        )?;
        let natural = phi(
            row,
            row.natural,
            spec.natural_arm,
            spec.profile,
            &mut natural_threshold,
        )?;
        shifted_phi.push(shifted);
        natural_phi.push(natural);
    }
    finish_paired(
        spec,
        cohort,
        [shifted_phi, natural_phi],
        [shifted_threshold, natural_threshold],
        inference,
        outcome_scale == OutcomeScale::Binary || request_risk_ratio,
        retain_contributions,
    )
}

fn finish_paired<'a>(
    spec: Specification<'a>,
    cohort: Baseline<'a>,
    [shifted_phi, natural_phi]: [Vec<f64>; 2],
    [shifted_threshold, natural_threshold]: [Option<f64>; 2],
    inference: InferenceRequest,
    ratio: bool,
    retain_contributions: bool,
) -> Result<PairedSdrEstimate<'a>> {
    let difference = shifted_phi
        .iter()
        .zip(&natural_phi)
        .map(|(s, n)| finite(s - n))
        .collect::<Result<Vec<_>>>()?;
    let mut shifted = cohort.estimate(&shifted_phi, retain_contributions)?;
    let mut natural = cohort.estimate(&natural_phi, retain_contributions)?;
    let mut contrast = cohort.estimate(&difference, retain_contributions)?;
    drop(difference);
    let independent_units = contrast.unit_totals.len();
    let mut reasons = Vec::new();
    if spec.profile == Profile::PooledQuantile99 {
        reasons.push("causal_interval_unavailable_regularisation");
    }
    if spec.weight_mechanism != WeightMechanism::KnownBaselineRule {
        reasons.push("causal_interval_unavailable_weight_mechanism");
    }
    if independent_units < 2 {
        reasons.push("causal_interval_unavailable_too_few_units");
    }
    if inference == InferenceRequest::PointOnly {
        reasons.push("point_only_requested");
    }
    if inference == InferenceRequest::IntervalRequired && !reasons.is_empty() {
        return Err(DataError("required causal interval unavailable"));
    }
    let mut arm_covariance = None;
    if reasons.is_empty() {
        arm_covariance = Some(cohort.covariance(&shifted, &natural)?);
        for estimate in [&mut shifted, &mut natural, &mut contrast] {
            let se = cohort.covariance(estimate, estimate)?.sqrt();
            estimate.standard_error = Some(se);
            estimate.confidence_interval = Some([
                finite(estimate.point - NORMAL_975 * se)?,
                finite(estimate.point + NORMAL_975 * se)?,
            ]);
        }
    }
    let risk_ratio = ratio.then(|| {
        cohort.risk_ratio(
            shifted.point,
            natural.point,
            &shifted_phi,
            &natural_phi,
            &reasons,
        )
    });
    if !retain_contributions {
        for estimate in [&mut shifted, &mut natural, &mut contrast] {
            estimate.unit_totals.clear();
        }
    }
    Ok(PairedSdrEstimate {
        risk_ratio,
        specification: spec,
        shifted,
        natural,
        contrast,
        independent_units,
        interval_unavailable_reasons: reasons,
        arm_covariance,
        shifted_threshold,
        natural_threshold,
    })
}

/// One participant's predictions from models fitted outside the participant's outer fold.
pub struct MultiWaveArmPredictions<'a> {
    pub factors: Vec<StepFactor<'a>>,
    pub m_natural: Vec<Option<f64>>,
    pub m_shifted: Vec<Option<f64>>,
}

pub struct MultiWaveParticipant<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub baseline_population_weight: f64,
    pub observed: Vec<bool>,
    pub outcome: Option<f64>,
    pub shifted: MultiWaveArmPredictions<'a>,
    pub natural: MultiWaveArmPredictions<'a>,
}

/// Shared backward step for split-local target construction and the final SDR.
pub fn backward_step(
    shifted: Option<f64>,
    h: f64,
    next: Option<f64>,
    natural: Option<f64>,
) -> Result<f64> {
    if !h.is_finite() || h < 0.0 {
        return Err(DataError("invalid recursion factor"));
    }
    augmented(required(shifted)?, h, next, natural)
}

pub fn evaluate_multi_wave<'a>(
    spec: Specification<'a>,
    rows: &[MultiWaveParticipant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    request_risk_ratio: bool,
    retain_contributions: bool,
) -> Result<PairedSdrEstimate<'a>> {
    if spec.shifted_arm.is_empty()
        || spec.natural_arm.is_empty()
        || spec.shifted_arm == spec.natural_arm
    {
        return Err(DataError("two distinct arm identities required"));
    }
    let waves = rows
        .first()
        .ok_or(DataError("empty baseline cohort"))?
        .shifted
        .factors
        .len();
    if !(2..=margot_data::MAX_OCCASIONS).contains(&waves) {
        return Err(DataError("invalid occasion count"));
    }
    let mut ids = Vec::with_capacity(rows.len());
    let mut values = [
        Vec::with_capacity(rows.len()),
        Vec::with_capacity(rows.len()),
    ];
    let mut caps = [None, None];
    let mut factors = vec![0.0; waves];
    for row in rows {
        if row.observed.len() != waves + 1
            || !row.observed[0]
            || row.observed.windows(2).any(|w| !w[0] && w[1])
        {
            return Err(DataError("invalid observation masks"));
        }
        if row.outcome.is_some() != row.observed[waves]
            || row.outcome.is_some_and(|y| {
                !y.is_finite() || outcome_scale == OutcomeScale::Binary && y != 0.0 && y != 1.0
            })
        {
            return Err(DataError("invalid terminal outcome"));
        }
        ids.push(WeightedId {
            id: row.id,
            cluster: row.cluster,
            baseline_population_weight: row.baseline_population_weight,
        });
        for (a, (arm, p)) in [
            (spec.shifted_arm, &row.shifted),
            (spec.natural_arm, &row.natural),
        ]
        .into_iter()
        .enumerate()
        {
            if [p.factors.len(), p.m_shifted.len(), p.m_natural.len()]
                .iter()
                .any(|&n| n != waves)
            {
                return Err(DataError("predictions must cover every occasion"));
            }
            for (t, h) in factors.iter_mut().enumerate() {
                let state = if !row.observed[t] {
                    ObservationState::Unreached
                } else if row.observed[t + 1] {
                    ObservationState::TransitionObserved
                } else {
                    ObservationState::ReachedCensored
                };
                *h = p.factors[t].checked(arm, spec.profile, state, &mut caps[a])?;
            }
            // The first zero step discards the response from all subsequent occasions.
            let last = factors.iter().position(|&h| h == 0.0).unwrap_or(waves - 1);
            let mut next = row.outcome;
            for t in (0..=last).rev() {
                next = Some(if row.observed[t] {
                    backward_step(p.m_shifted[t], factors[t], next, p.m_natural[t])?
                } else {
                    0.0
                });
            }
            values[a].push(required(next)?);
        }
    }
    finish_paired(
        spec,
        Baseline::new(ids, spec.sampling_unit)?,
        values,
        caps,
        inference,
        outcome_scale == OutcomeScale::Binary || request_risk_ratio,
        retain_contributions,
    )
}
