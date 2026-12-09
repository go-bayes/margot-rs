#![forbid(unsafe_code)]
//! Two-occasion SDR from supplied cross-fitted predictions in baseline row order.
//! The caller supplies both policies for the same target, outcome scale and validation rows.
//! Intervals for the uncapped functional assume the M5 nuisance-rate and sampling conditions.
//! Trimmed Wald intervals and correction-shift standard errors hold the fitted nuisance
//! functions and empirical cap thresholds fixed.

pub use margot_core::{
    InferenceRequest, OutcomeKind as OutcomeScale, SamplingUnit, Trim, TrimScope, WeightMechanism,
};
use margot_data::{
    CapScope, DataError, ObservationState, RawJointStepFactor, RegularisedJointStepFactor,
};
use std::collections::{BTreeMap, BTreeSet};

mod survival;
pub use survival::*;

/// Two-sided asymptotic normal interval with confidence level 0.95.
pub const NORMAL_975: f64 = 1.959963984540054;
type Result<T> = std::result::Result<T, DataError>;

#[derive(Clone, Copy, Debug)]
pub enum StepFactor<'a> {
    Uncapped(RawJointStepFactor<'a>),
    Capped(RegularisedJointStepFactor<'a>),
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum ThresholdSlot {
    Unseen,
    Empty,
    Numeric(f64),
}

impl StepFactor<'_> {
    fn raw_value(self) -> f64 {
        match self {
            Self::Uncapped(raw) => raw.value(),
            Self::Capped(factor) => factor.raw().value(),
        }
    }

    fn value(self) -> f64 {
        match self {
            Self::Uncapped(raw) => raw.value(),
            Self::Capped(factor) => factor.value(),
        }
    }

    fn checked(
        self,
        arm: &str,
        occasion: usize,
        trim: Trim,
        state: ObservationState,
        slot: &mut ThresholdSlot,
    ) -> Result<f64> {
        let raw = match (trim.is_trimmed(), self) {
            (false, Self::Uncapped(raw)) => raw,
            (true, Self::Capped(f)) if f.trim() == trim => {
                if trim.scope().is_per_occasion() && f.occasion() != Some(occasion) {
                    return Err(DataError("step factor was capped for a different occasion"));
                }
                let raw = f.raw();
                match f.threshold_opt() {
                    Some(t) => {
                        if !t.is_finite() || t <= 0.0 {
                            return Err(DataError("invalid final threshold"));
                        }
                        match *slot {
                            ThresholdSlot::Unseen => *slot = ThresholdSlot::Numeric(t),
                            ThresholdSlot::Numeric(existing) if existing == t => {}
                            _ => return Err(DataError("multiple final thresholds for one arm")),
                        }
                    }
                    None => {
                        if !trim.scope().is_positive_only() || raw.value() != 0.0 {
                            return Err(DataError(
                                "empty final threshold requires zero raw step factor under positive-only trim_scope",
                            ));
                        }
                        match *slot {
                            ThresholdSlot::Unseen => *slot = ThresholdSlot::Empty,
                            ThresholdSlot::Empty => {}
                            ThresholdSlot::Numeric(_) => {
                                return Err(DataError("multiple final thresholds for one arm"));
                            }
                        }
                    }
                }
                raw
            }
            _ => return Err(DataError("step factor does not match requested trim")),
        };
        if raw.arm() != arm
            || raw.cap_scope() != &CapScope::FinalCohort
            || raw.observation() != state
        {
            return Err(DataError(
                "step factor disagrees with arm, scope or observation transition",
            ));
        }
        Ok(self.value())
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
    pub trim: Trim,
    pub sampling_unit: SamplingUnit,
    pub weight_mechanism: WeightMechanism,
}

#[derive(Clone, Copy, Debug)]
pub struct SingleArmSpecification<'a> {
    pub arm: &'a str,
    pub trim: Trim,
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
    /// Unit-scaled centred influence D_c = C * (T_c - mean(T)) for each independent unit when intervals are eligible.
    pub unit_d: BTreeMap<&'a str, f64>,
    pub diagnostics: EstimateDiagnostics,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct EstimateDiagnostics {
    pub max_cumulative_weight_unweighted: Option<f64>,
    pub max_cumulative_weight_weighted: Option<f64>,
    pub top_1pct_contrast_variance_share: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_unit_contrast_variance_share: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast_n_var: Option<f64>,
    pub untrimmed_correction_shift: Option<f64>,
    pub untrimmed_correction_shift_se: Option<f64>,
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

#[derive(Debug)]
pub struct SingleArmSdrEstimate<'a> {
    pub specification: SingleArmSpecification<'a>,
    pub estimate: Estimate<'a>,
    pub independent_units: usize,
    pub interval_unavailable_reasons: Vec<&'static str>,
    pub threshold: Option<f64>,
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
    trim: Trim,
    scores: &mut ArmScores,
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
    let h1 = predictions.factors[0].checked(arm, 0, trim, first, scores.threshold_slot(0))?;
    let h2 = predictions.factors[1].checked(arm, 1, trim, second, scores.threshold_slot(1))?;
    let next_shifted = [predictions.m2_shift, row.outcome];
    let natural = [predictions.m1_nat, predictions.m2_nat];
    scores.record(&predictions.factors, row.baseline_population_weight, |t| {
        Ok(required(next_shifted[t])? - required(natural[t])?)
    });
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

struct ArmScores {
    augmented: Vec<f64>,
    thresholds: Vec<ThresholdSlot>,
    trim_scope: TrimScope,
    max_unweighted: Option<f64>,
    max_weighted: Option<f64>,
    correction_shift: Option<Vec<f64>>,
}

impl ArmScores {
    fn new(n: usize, waves: usize, trim: Trim) -> Self {
        let slots = if trim.scope().is_per_occasion() {
            waves
        } else {
            1
        };
        Self {
            augmented: Vec::with_capacity(n),
            thresholds: vec![ThresholdSlot::Unseen; slots],
            trim_scope: trim.scope(),
            max_unweighted: Some(0.0),
            max_weighted: Some(0.0),
            correction_shift: trim.is_trimmed().then(|| Vec::with_capacity(n)),
        }
    }

    fn threshold_slot(&mut self, occasion: usize) -> &mut ThresholdSlot {
        if self.trim_scope.is_per_occasion() {
            &mut self.thresholds[occasion]
        } else {
            &mut self.thresholds[0]
        }
    }

    fn shared_threshold(&self) -> Option<f64> {
        if self.trim_scope.is_per_occasion() {
            None
        } else {
            match self.thresholds.first().copied() {
                Some(ThresholdSlot::Numeric(t)) => Some(t),
                _ => None,
            }
        }
    }

    fn record(
        &mut self,
        steps: &[StepFactor<'_>],
        weight: f64,
        residual: impl Fn(usize) -> Result<f64>,
    ) {
        let log_cumulative: f64 = steps.iter().map(|step| step.value().ln()).sum();
        let update_max = |max: Option<f64>, candidate: f64| {
            max.zip(finite(candidate).ok()).map(|(a, b)| a.max(b))
        };
        self.max_unweighted = update_max(self.max_unweighted, log_cumulative.exp());
        self.max_weighted = update_max(self.max_weighted, (weight.ln() + log_cumulative).exp());
        if let Some(scores) = &mut self.correction_shift {
            match correction_shift(steps, residual) {
                Ok(score) => scores.push(score),
                Err(_) => self.correction_shift = None,
            }
        }
    }
}

// Evaluate the telescoping difference backwards on the same held-out regressions.
fn correction_shift(
    steps: &[StepFactor<'_>],
    residual: impl Fn(usize) -> Result<f64>,
) -> Result<f64> {
    let reachable = steps.iter().take_while(|step| step.value() != 0.0).count();
    let steps = &steps[..reachable];
    let Some(first_binding) = steps
        .iter()
        .position(|step| step.raw_value() != step.value())
    else {
        return Ok(0.0);
    };
    let (mut raw_tail, mut shift) = (0.0, 0.0);
    for t in (first_binding..steps.len()).rev() {
        let step = steps[t];
        let raw = step.raw_value();
        let capped = step.value();
        let tail = residual(t)? + raw_tail;
        shift *= capped;
        if raw != capped {
            shift += (raw - capped) * tail;
        }
        if t > first_binding {
            raw_tail = raw * tail;
        }
    }
    for step in steps[..first_binding].iter().rev() {
        shift *= step.value();
    }
    finite(shift)
}

#[derive(Clone, Copy)]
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

struct ScoredEstimate<'a> {
    estimate: Estimate<'a>,
    unit_ids: Vec<&'a str>,
    centred_unit_totals: Vec<f64>,
}

fn centre(mut totals: Vec<f64>) -> Vec<f64> {
    let mean = totals.iter().sum::<f64>() / totals.len() as f64;
    for total in &mut totals {
        *total -= mean;
    }
    totals
}

fn max_abs(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()))
}

fn sample_adjustment(units: usize) -> f64 {
    let k = units as f64;
    k / (k - 1.0)
}

fn standard_error(centred: &[f64]) -> f64 {
    let scale = max_abs(centred);
    if scale == 0.0 {
        return 0.0;
    }
    let squares: f64 = centred.iter().map(|x| (x / scale).powi(2)).sum();
    scale * (sample_adjustment(centred.len()) * squares).sqrt()
}

fn covariance(a: &[f64], b: &[f64]) -> Result<f64> {
    let scale_a = max_abs(a);
    let scale_b = max_abs(b);
    if scale_a == 0.0 || scale_b == 0.0 {
        return Ok(0.0);
    }
    let cross_products: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x / scale_a) * (y / scale_b))
        .sum();
    let scaled = sample_adjustment(a.len()) * cross_products;
    let (small, large) = (scale_a.min(scale_b), scale_a.max(scale_b));
    finite(if scaled.abs() < 1.0 {
        (scaled * large) * small
    } else {
        (scaled * small) * large
    })
}

fn contrast_variance_leverage(centred: &[f64]) -> (Option<f64>, Option<f64>, Option<f64>) {
    let units = centred.len();
    let scale = max_abs(centred);
    if units < 2 || scale == 0.0 {
        return (None, None, None);
    }
    let mut magnitudes: Vec<_> = centred.iter().map(|x| x.abs()).collect();
    magnitudes.sort_unstable_by(|a, b| b.total_cmp(a));
    let top_k = units.div_ceil(100);
    let mut top = 0.0;
    let mut rest = 0.0;
    let mut fourth = 0.0;
    for (idx, &m) in magnitudes.iter().enumerate() {
        let q = (m / scale).powi(2);
        if idx < top_k {
            top += q;
        } else {
            rest += q;
        }
        fourth += q * q;
    }
    let total = top + rest;
    let top_1pct = Some(top / total);
    let max_unit = Some(1.0 / total);
    let n_var = (fourth > 0.0).then_some((total * total) / fourth);
    (top_1pct, max_unit, n_var)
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
    fn weight_share(&self, weight: f64) -> f64 {
        (weight / self.scale) / self.scaled_total
    }

    fn estimate(
        &self,
        values: &[f64],
        retain_audit: bool,
        retain_scores: bool,
    ) -> Result<ScoredEstimate<'a>> {
        // Normalise before multiplying by the outcome. Preserve constant responses exactly.
        let point = if values.iter().all(|&v| v == values[0]) {
            values[0]
        } else {
            let mut sum = 0.0;
            let mut correction = 0.0;
            for (row, &v) in self.rows.iter().zip(values) {
                let term = self.weight_share(row.baseline_population_weight) * v;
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
        let keep_vec = retain_audit || retain_scores;
        let mut contributions = Vec::with_capacity(if keep_vec { values.len() } else { 0 });
        let mut unit_totals = BTreeMap::new();
        let mut normalised_totals = BTreeMap::new();
        for ((row, &phi), &unit) in self.rows.iter().zip(values).zip(&self.units) {
            let w = row.baseline_population_weight;
            let residual = phi - point;
            let weighted_residual = finite(self.weight_share(w) * residual)?;
            let normalised = normalised_totals.entry(unit).or_insert(0.0);
            *normalised = finite(*normalised + weighted_residual)?;
            if retain_audit || retain_scores {
                contributions.push(Contribution {
                    participant_id: row.id,
                    phi,
                    d: finite(
                        (w / self.scale) * (self.rows.len() as f64 / self.scaled_total) * residual,
                    )?,
                });
            }
            if retain_audit {
                let total = unit_totals.entry(unit).or_insert(0.0);
                *total = finite(*total + w * residual)?;
            }
        }
        let unit_ids: Vec<_> = normalised_totals.keys().copied().collect();
        Ok(ScoredEstimate {
            estimate: Estimate {
                point,
                contributions,
                unit_totals,
                unit_d: BTreeMap::new(),
                standard_error: None,
                confidence_interval: None,
                diagnostics: EstimateDiagnostics::default(),
            },
            unit_ids,
            centred_unit_totals: centre(normalised_totals.into_values().collect()),
        })
    }

    fn report_correction_shift(
        &self,
        est: &mut Estimate<'_>,
        scores: Option<&[f64]>,
        emit_se: bool,
    ) {
        if let Some(shift) = scores.and_then(|scores| self.estimate(scores, false, false).ok()) {
            est.diagnostics.untrimmed_correction_shift = Some(shift.estimate.point);
            if emit_se && shift.centred_unit_totals.len() >= 2 {
                est.diagnostics.untrimmed_correction_shift_se =
                    finite(standard_error(&shift.centred_unit_totals)).ok();
            }
        }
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
        let mut totals = BTreeMap::new();
        for (i, &unit) in self.units.iter().enumerate() {
            let w = self.weight_share(self.rows[i].baseline_population_weight);
            let s = w * (shifted_phi[i] - a) / a;
            let t = w * (natural_phi[i] - b) / b;
            *totals.entry(unit).or_insert(0.0) += s - t;
        }
        let centred = centre(totals.into_values().collect());
        let se = standard_error(&centred);
        let variance = se.powi(2);
        if centred.iter().any(|v| !v.is_finite()) || !variance.is_finite() {
            rr.interval_unavailable_reasons
                .push("risk_ratio_nonfinite_log_variance");
            return rr;
        }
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
    let mut shifted_scores = ArmScores::new(rows.len(), 2, spec.trim);
    let mut natural_scores = ArmScores::new(rows.len(), 2, spec.trim);

    for row in rows {
        let shifted = phi(
            row,
            row.shifted,
            spec.shifted_arm,
            spec.trim,
            &mut shifted_scores,
        )?;
        let natural = phi(
            row,
            row.natural,
            spec.natural_arm,
            spec.trim,
            &mut natural_scores,
        )?;
        shifted_scores.augmented.push(shifted);
        natural_scores.augmented.push(natural);
    }
    finish_paired(
        spec,
        cohort,
        [shifted_scores, natural_scores],
        inference,
        outcome_scale == OutcomeScale::Binary || request_risk_ratio,
        retain_contributions,
        retain_contributions,
        retain_contributions,
    )
}

fn inference_reasons(
    weight_mechanism: WeightMechanism,
    independent_units: usize,
    inference: InferenceRequest,
) -> Result<Vec<&'static str>> {
    let mut reasons = Vec::new();
    if weight_mechanism != WeightMechanism::KnownBaselineRule {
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
    Ok(reasons)
}

fn attach_interval(scored: &mut ScoredEstimate<'_>) -> Result<()> {
    let se = finite(standard_error(&scored.centred_unit_totals))?;
    let estimate = &mut scored.estimate;
    estimate.standard_error = Some(se);
    estimate.confidence_interval = Some([
        finite(estimate.point - NORMAL_975 * se)?,
        finite(estimate.point + NORMAL_975 * se)?,
    ]);
    Ok(())
}

fn attach_unit_d<'a>(scored: &mut ScoredEstimate<'a>, independent_units: usize) -> Result<()> {
    let units = independent_units as f64;
    for (&id, &centred) in scored.unit_ids.iter().zip(&scored.centred_unit_totals) {
        scored.estimate.unit_d.insert(id, finite(units * centred)?);
    }
    Ok(())
}

fn attach_arm_diagnostics(
    cohort: &Baseline<'_>,
    estimate: &mut Estimate<'_>,
    scores: &ArmScores,
    emit_shift_se: bool,
) {
    estimate.diagnostics.max_cumulative_weight_unweighted = scores.max_unweighted;
    estimate.diagnostics.max_cumulative_weight_weighted = scores.max_weighted;
    cohort.report_correction_shift(estimate, scores.correction_shift.as_deref(), emit_shift_se);
}

#[allow(clippy::too_many_arguments)]
fn finish_paired<'a>(
    spec: Specification<'a>,
    cohort: Baseline<'a>,
    [shifted_scores, natural_scores]: [ArmScores; 2],
    inference: InferenceRequest,
    ratio: bool,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
) -> Result<PairedSdrEstimate<'a>> {
    let shifted_phi = &shifted_scores.augmented;
    let natural_phi = &natural_scores.augmented;
    let difference = shifted_phi
        .iter()
        .zip(natural_phi)
        .map(|(s, n)| finite(s - n))
        .collect::<Result<Vec<_>>>()?;
    let mut shifted = cohort.estimate(shifted_phi, retain_audit, retain_scores)?;
    let mut natural = cohort.estimate(natural_phi, retain_audit, retain_scores)?;
    let mut contrast = cohort.estimate(&difference, retain_audit, false)?;
    drop(difference);
    let independent_units = contrast.centred_unit_totals.len();
    let reasons = inference_reasons(spec.weight_mechanism, independent_units, inference)?;
    let mut arm_covariance = None;
    if reasons.is_empty() {
        arm_covariance = Some(covariance(
            &shifted.centred_unit_totals,
            &natural.centred_unit_totals,
        )?);
        for scored in [&mut shifted, &mut natural, &mut contrast] {
            attach_interval(scored)?;
        }
        if retain_unit_d {
            for scored in [&mut shifted, &mut natural] {
                attach_unit_d(scored, independent_units)?;
            }
        }
    }
    let risk_ratio = ratio.then(|| {
        cohort.risk_ratio(
            shifted.estimate.point,
            natural.estimate.point,
            shifted_phi,
            natural_phi,
            &reasons,
        )
    });
    let emit_shift_se = reasons.is_empty();
    for (estimate, scores) in [
        (&mut shifted.estimate, &shifted_scores),
        (&mut natural.estimate, &natural_scores),
    ] {
        attach_arm_diagnostics(&cohort, estimate, scores, emit_shift_se);
    }
    let (top_1pct, max_unit, n_var) = contrast_variance_leverage(&contrast.centred_unit_totals);
    contrast
        .estimate
        .diagnostics
        .top_1pct_contrast_variance_share = top_1pct;
    contrast
        .estimate
        .diagnostics
        .max_unit_contrast_variance_share = max_unit;
    contrast.estimate.diagnostics.contrast_n_var = n_var;
    let shifted_threshold = shifted_scores.shared_threshold();
    let natural_threshold = natural_scores.shared_threshold();
    if let (Some(shifted), Some(natural)) = (
        shifted_scores.correction_shift,
        natural_scores.correction_shift,
    ) {
        let paired: Vec<_> = shifted.iter().zip(&natural).map(|(s, n)| s - n).collect();
        cohort.report_correction_shift(&mut contrast.estimate, Some(&paired), emit_shift_se);
    }
    Ok(PairedSdrEstimate {
        risk_ratio,
        specification: spec,
        shifted: shifted.estimate,
        natural: natural.estimate,
        contrast: contrast.estimate,
        independent_units,
        interval_unavailable_reasons: reasons,
        arm_covariance,
        shifted_threshold,
        natural_threshold,
    })
}

fn finish_single_arm<'a>(
    spec: SingleArmSpecification<'a>,
    cohort: Baseline<'a>,
    scores: ArmScores,
    inference: InferenceRequest,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
) -> Result<SingleArmSdrEstimate<'a>> {
    let mut policy = cohort.estimate(&scores.augmented, retain_audit, retain_scores)?;
    let independent_units = policy.centred_unit_totals.len();
    let reasons = inference_reasons(spec.weight_mechanism, independent_units, inference)?;
    if reasons.is_empty() {
        attach_interval(&mut policy)?;
        if retain_unit_d {
            attach_unit_d(&mut policy, independent_units)?;
        }
    }
    attach_arm_diagnostics(&cohort, &mut policy.estimate, &scores, reasons.is_empty());
    Ok(SingleArmSdrEstimate {
        specification: spec,
        estimate: policy.estimate,
        independent_units,
        interval_unavailable_reasons: reasons,
        threshold: scores.shared_threshold(),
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

pub struct MultiWaveSingleArmParticipant<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub baseline_population_weight: f64,
    pub observed: Vec<bool>,
    pub outcome: Option<f64>,
    pub policy: MultiWaveArmPredictions<'a>,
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

fn validate_multi_wave_row(
    waves: usize,
    observed: &[bool],
    outcome: Option<f64>,
    outcome_scale: OutcomeScale,
) -> Result<()> {
    if observed.len() != waves + 1 || !observed[0] || observed.windows(2).any(|w| !w[0] && w[1]) {
        return Err(DataError("invalid observation masks"));
    }
    if outcome.is_some() != observed[waves]
        || outcome.is_some_and(|y| {
            !y.is_finite() || outcome_scale == OutcomeScale::Binary && y != 0.0 && y != 1.0
        })
    {
        return Err(DataError("invalid terminal outcome"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_multi_wave_arm(
    waves: usize,
    observed: &[bool],
    outcome: Option<f64>,
    weight: f64,
    arm: &str,
    trim: Trim,
    p: &MultiWaveArmPredictions<'_>,
    factors: &mut [f64],
    arm_scores: &mut ArmScores,
) -> Result<()> {
    if [p.factors.len(), p.m_shifted.len(), p.m_natural.len()]
        .iter()
        .any(|&n| n != waves)
    {
        return Err(DataError("predictions must cover every occasion"));
    }
    for (t, h) in factors.iter_mut().enumerate() {
        let state = if !observed[t] {
            ObservationState::Unreached
        } else if observed[t + 1] {
            ObservationState::TransitionObserved
        } else {
            ObservationState::ReachedCensored
        };
        *h = p.factors[t].checked(arm, t, trim, state, arm_scores.threshold_slot(t))?;
    }
    arm_scores.record(&p.factors, weight, |t| {
        let next = if t + 1 == waves {
            outcome
        } else {
            p.m_shifted[t + 1]
        };
        Ok(required(next)? - required(p.m_natural[t])?)
    });
    // The first zero step discards the response from all subsequent occasions.
    let last = factors.iter().position(|&h| h == 0.0).unwrap_or(waves - 1);
    let mut next = outcome;
    for t in (0..=last).rev() {
        next = Some(if observed[t] {
            backward_step(p.m_shifted[t], factors[t], next, p.m_natural[t])?
        } else {
            0.0
        });
    }
    arm_scores.augmented.push(required(next)?);
    Ok(())
}

pub fn evaluate_multi_wave<'a>(
    spec: Specification<'a>,
    rows: &[MultiWaveParticipant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    request_risk_ratio: bool,
    retain_contributions: bool,
) -> Result<PairedSdrEstimate<'a>> {
    evaluate_multi_wave_with_detail(
        spec,
        rows,
        inference,
        outcome_scale,
        request_risk_ratio,
        retain_contributions,
        retain_contributions,
    )
}

pub fn evaluate_multi_wave_with_detail<'a>(
    spec: Specification<'a>,
    rows: &[MultiWaveParticipant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    request_risk_ratio: bool,
    retain_contributions: bool,
    retain_unit_d: bool,
) -> Result<PairedSdrEstimate<'a>> {
    evaluate_multi_wave_with_scores(
        spec,
        rows,
        inference,
        outcome_scale,
        request_risk_ratio,
        retain_contributions,
        retain_contributions,
        retain_unit_d,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_multi_wave_with_scores<'a>(
    spec: Specification<'a>,
    rows: &[MultiWaveParticipant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    request_risk_ratio: bool,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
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
    if !(1..=margot_data::MAX_OCCASIONS).contains(&waves) {
        return Err(DataError("invalid occasion count"));
    }
    let mut ids = Vec::with_capacity(rows.len());
    let mut scores = std::array::from_fn(|_| ArmScores::new(rows.len(), waves, spec.trim));
    let mut factors = vec![0.0; waves];
    for row in rows {
        validate_multi_wave_row(waves, &row.observed, row.outcome, outcome_scale)?;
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
            eval_multi_wave_arm(
                waves,
                &row.observed,
                row.outcome,
                row.baseline_population_weight,
                arm,
                spec.trim,
                p,
                &mut factors,
                &mut scores[a],
            )?;
        }
    }
    finish_paired(
        spec,
        Baseline::new(ids, spec.sampling_unit)?,
        scores,
        inference,
        outcome_scale == OutcomeScale::Binary || request_risk_ratio,
        retain_audit,
        retain_scores,
        retain_unit_d,
    )
}

pub fn evaluate_multi_wave_single_arm<'a>(
    spec: SingleArmSpecification<'a>,
    rows: &[MultiWaveSingleArmParticipant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    retain_contributions: bool,
) -> Result<SingleArmSdrEstimate<'a>> {
    evaluate_multi_wave_single_arm_with_detail(
        spec,
        rows,
        inference,
        outcome_scale,
        retain_contributions,
        retain_contributions,
    )
}

pub fn evaluate_multi_wave_single_arm_with_detail<'a>(
    spec: SingleArmSpecification<'a>,
    rows: &[MultiWaveSingleArmParticipant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    retain_contributions: bool,
    retain_unit_d: bool,
) -> Result<SingleArmSdrEstimate<'a>> {
    evaluate_multi_wave_single_arm_with_scores(
        spec,
        rows,
        inference,
        outcome_scale,
        retain_contributions,
        retain_contributions,
        retain_unit_d,
    )
}

pub fn evaluate_multi_wave_single_arm_with_scores<'a>(
    spec: SingleArmSpecification<'a>,
    rows: &[MultiWaveSingleArmParticipant<'a>],
    inference: InferenceRequest,
    outcome_scale: OutcomeScale,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
) -> Result<SingleArmSdrEstimate<'a>> {
    if spec.arm.is_empty() {
        return Err(DataError("nonempty arm identity required"));
    }
    let waves = rows
        .first()
        .ok_or(DataError("empty baseline cohort"))?
        .policy
        .factors
        .len();
    if !(1..=margot_data::MAX_OCCASIONS).contains(&waves) {
        return Err(DataError("invalid occasion count"));
    }
    let mut ids = Vec::with_capacity(rows.len());
    let mut scores = ArmScores::new(rows.len(), waves, spec.trim);
    let mut factors = vec![0.0; waves];
    for row in rows {
        validate_multi_wave_row(waves, &row.observed, row.outcome, outcome_scale)?;
        ids.push(WeightedId {
            id: row.id,
            cluster: row.cluster,
            baseline_population_weight: row.baseline_population_weight,
        });
        eval_multi_wave_arm(
            waves,
            &row.observed,
            row.outcome,
            row.baseline_population_weight,
            spec.arm,
            spec.trim,
            &row.policy,
            &mut factors,
            &mut scores,
        )?;
    }
    finish_single_arm(
        spec,
        Baseline::new(ids, spec.sampling_unit)?,
        scores,
        inference,
        retain_audit,
        retain_scores,
        retain_unit_d,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use margot_data::PooledCap;

    #[test]
    fn zero_refit_shift_matches_one_wave_score_difference() {
        let scope = CapScope::FinalCohort;
        let raw = |v| RawJointStepFactor::from_observed_value("shift", &scope, v).unwrap();
        let cap = PooledCap::fit("shift", scope.clone(), &[[raw(2.0), raw(4.0)]], 0.5)
            .unwrap()
            .unwrap();
        let step = StepFactor::Capped(cap.apply(raw(4.0)).unwrap());
        let (assigned, outcome, observed) = (7.0, 11.0, 9.0);
        let augmented = |factor| assigned + factor * (outcome - observed);
        assert_eq!(
            correction_shift(&[step], |_| Ok(outcome - observed)).unwrap(),
            augmented(4.0) - augmented(3.0),
        );
        let huge = StepFactor::Capped(cap.apply(raw(f64::MAX)).unwrap());
        assert_eq!(correction_shift(&[huge, huge], |_| Ok(0.0)).unwrap(), 0.0);
        assert!(correction_shift(&[huge, huge], |_| Ok(2.0)).is_err());
    }

    #[test]
    fn retain_scores_without_audit_computes_exact_contribution_d() {
        let ids = vec![
            WeightedId {
                id: "p1",
                cluster: None,
                baseline_population_weight: 1.0,
            },
            WeightedId {
                id: "p2",
                cluster: None,
                baseline_population_weight: 3.0,
            },
        ];
        let baseline = Baseline::new(ids, SamplingUnit::Participant).unwrap();
        let vals = [1.0, 5.0];
        let full = baseline.estimate(&vals, true, true).unwrap();
        let scores_only = baseline.estimate(&vals, false, true).unwrap();
        assert_eq!(full.estimate.contributions.len(), scores_only.estimate.contributions.len());
        for (a, b) in full
            .estimate
            .contributions
            .iter()
            .zip(&scores_only.estimate.contributions)
        {
            assert_eq!(a.participant_id, b.participant_id);
            assert_eq!(a.phi, b.phi);
            assert_eq!(a.d, b.d);
        }
        assert!(scores_only.estimate.unit_totals.is_empty());
        assert!(!full.estimate.unit_totals.is_empty());
    }
}
