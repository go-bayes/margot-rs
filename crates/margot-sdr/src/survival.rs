//! Discrete-time survival and competing-risks SDR evaluation, linear RMST/RMTL summaries,
//! and bounded monotone PAVA projection.
use super::*;

pub struct SurvivalParticipant<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub baseline_population_weight: f64,
    pub at_risk: Vec<bool>,
    pub completed: Vec<bool>,
    pub event: Vec<u8>,
    pub competing: Vec<u8>,
    pub shifted: MultiWaveArmPredictions<'a>,
    pub natural: MultiWaveArmPredictions<'a>,
}

pub struct SurvivalSingleArmParticipant<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub baseline_population_weight: f64,
    pub at_risk: Vec<bool>,
    pub completed: Vec<bool>,
    pub event: Vec<u8>,
    pub competing: Vec<u8>,
    pub policy: MultiWaveArmPredictions<'a>,
}

pub struct SurvivalPairedHorizon<'a> {
    pub cumulative_incidence: PairedSdrEstimate<'a>,
    pub event_free_ratio: RiskRatioEstimate,
    pub shifted_ci_scores: Vec<f64>,
    pub natural_ci_scores: Vec<f64>,
}

pub struct SurvivalSingleArmHorizon<'a> {
    pub cumulative_incidence: SingleArmSdrEstimate<'a>,
    pub policy_ci_scores: Vec<f64>,
}

pub struct SurvivalBaselineUnit<'a> {
    pub id: &'a str,
    pub cluster: Option<&'a str>,
    pub baseline_population_weight: f64,
}

fn validate_survival_row(
    horizon: usize,
    at_risk: &[bool],
    completed: &[bool],
    event: &[u8],
    competing: &[u8],
) -> Result<()> {
    if [at_risk.len(), completed.len(), event.len(), competing.len()]
        .iter()
        .any(|&n| n != horizon)
        || !at_risk[0]
    {
        return Err(DataError("invalid survival horizon row lengths or baseline risk"));
    }
    for t in 0..horizon {
        if completed[t] && !at_risk[t] {
            return Err(DataError("completed interval without being at risk"));
        }
        if event[t] > 1 || competing[t] > 1 || (event[t] == 1 && competing[t] == 1) {
            return Err(DataError("invalid or simultaneous event and competing indicators"));
        }
        if t + 1 < horizon {
            let expected_next = completed[t] && event[t] == 0 && competing[t] == 0;
            if at_risk[t + 1] != expected_next {
                return Err(DataError("survival at-risk indicators are not inductively consistent"));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_survival_arm(
    horizon: usize,
    at_risk: &[bool],
    completed: &[bool],
    event: &[u8],
    competing: &[u8],
    weight: f64,
    arm: &str,
    trim: Trim,
    p: &MultiWaveArmPredictions<'_>,
    factors: &mut [f64],
    arm_scores: &mut ArmScores,
) -> Result<()> {
    if [p.factors.len(), p.m_shifted.len(), p.m_natural.len()]
        .iter()
        .any(|&n| n != horizon)
    {
        return Err(DataError("survival predictions must cover every interval up to horizon"));
    }
    for (t, h) in factors.iter_mut().enumerate() {
        let state = if !at_risk[t] {
            ObservationState::Unreached
        } else if completed[t] {
            ObservationState::TransitionObserved
        } else {
            ObservationState::ReachedCensored
        };
        *h = p.factors[t].checked(arm, t, trim, state, arm_scores.threshold_slot(t))?;
    }
    // Record cumulative weight over the at-risk prefix so early-absorbed rows retain their
    // true cumulative factor rather than multiplying by post-absorption structural zeros.
    let active_len = at_risk.iter().take(horizon).take_while(|&&ar| ar).count();
    arm_scores.record(&p.factors[..active_len], weight, |t| {
        let next = if t + 1 == horizon {
            Some(f64::from(event[t]))
        } else if event[t] == 1 {
            Some(1.0)
        } else if competing[t] == 1 {
            Some(0.0)
        } else {
            p.m_shifted[t + 1]
        };
        Ok(required(next)? - required(p.m_natural[t])?)
    });
    let mut next: Option<f64> = None;
    for t in (0..horizon).rev() {
        if !at_risk[t] {
            next = None;
            continue;
        }
        let psi_next = if !completed[t] {
            None
        } else if t + 1 == horizon {
            Some(f64::from(event[t]))
        } else if event[t] == 1 {
            Some(1.0)
        } else if competing[t] == 1 {
            Some(0.0)
        } else {
            next
        };
        next = Some(backward_step(
            p.m_shifted[t],
            factors[t],
            psi_next,
            p.m_natural[t],
        )?);
    }
    arm_scores.augmented.push(required(next)?);
    Ok(())
}

/// Evaluate paired cumulative incidence, additive contrast, risk ratio, and event-free ratio
/// for one discrete-time survival horizon `h >= 1`.
pub fn evaluate_survival_paired<'a>(
    spec: Specification<'a>,
    rows: &[SurvivalParticipant<'a>],
    inference: InferenceRequest,
    retain_contributions: bool,
    retain_unit_d: bool,
) -> Result<SurvivalPairedHorizon<'a>> {
    evaluate_survival_paired_with_scores(
        spec,
        rows,
        inference,
        retain_contributions,
        retain_contributions,
        retain_unit_d,
    )
}

/// Evaluate paired cumulative incidence, additive contrast, risk ratio, and event-free ratio
/// for one discrete-time survival horizon `h >= 1`, controlling audit and participant-score
/// retention separately.
pub fn evaluate_survival_paired_with_scores<'a>(
    spec: Specification<'a>,
    rows: &[SurvivalParticipant<'a>],
    inference: InferenceRequest,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
) -> Result<SurvivalPairedHorizon<'a>> {
    if spec.shifted_arm.is_empty()
        || spec.natural_arm.is_empty()
        || spec.shifted_arm == spec.natural_arm
    {
        return Err(DataError("two distinct arm identities required"));
    }
    let horizon = rows
        .first()
        .ok_or(DataError("empty baseline cohort"))?
        .at_risk
        .len();
    if !(1..=margot_data::MAX_OCCASIONS).contains(&horizon) {
        return Err(DataError("invalid survival horizon"));
    }
    let mut ids = Vec::with_capacity(rows.len());
    let mut scores = std::array::from_fn(|_| ArmScores::new(rows.len(), horizon, spec.trim));
    let mut factors = vec![0.0; horizon];
    for row in rows {
        validate_survival_row(
            horizon,
            &row.at_risk,
            &row.completed,
            &row.event,
            &row.competing,
        )?;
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
            eval_survival_arm(
                horizon,
                &row.at_risk,
                &row.completed,
                &row.event,
                &row.competing,
                row.baseline_population_weight,
                arm,
                spec.trim,
                p,
                &mut factors,
                &mut scores[a],
            )?;
        }
    }
    let cohort = Baseline::new(ids, spec.sampling_unit)?;
    let shifted_ci_scores = scores[0].augmented.clone();
    let natural_ci_scores = scores[1].augmented.clone();
    let surv_shifted: Vec<f64> = shifted_ci_scores.iter().map(|&v| 1.0 - v).collect();
    let surv_natural: Vec<f64> = natural_ci_scores.iter().map(|&v| 1.0 - v).collect();
    let ci_est = finish_paired(
        spec,
        Baseline::new(cohort.rows.clone(), spec.sampling_unit)?,
        scores,
        inference,
        true,
        retain_audit,
        retain_scores,
        retain_unit_d,
    )?;
    let event_free_ratio = cohort.risk_ratio(
        1.0 - ci_est.shifted.point,
        1.0 - ci_est.natural.point,
        &surv_shifted,
        &surv_natural,
        &ci_est.interval_unavailable_reasons,
    );
    Ok(SurvivalPairedHorizon {
        cumulative_incidence: ci_est,
        event_free_ratio,
        shifted_ci_scores,
        natural_ci_scores,
    })
}

/// Evaluate single-arm cumulative incidence for one discrete-time survival horizon `h >= 1`.
pub fn evaluate_survival_single_arm<'a>(
    spec: SingleArmSpecification<'a>,
    rows: &[SurvivalSingleArmParticipant<'a>],
    inference: InferenceRequest,
    retain_contributions: bool,
    retain_unit_d: bool,
) -> Result<SurvivalSingleArmHorizon<'a>> {
    evaluate_survival_single_arm_with_scores(
        spec,
        rows,
        inference,
        retain_contributions,
        retain_contributions,
        retain_unit_d,
    )
}

/// Evaluate single-arm cumulative incidence for one discrete-time survival horizon `h >= 1`,
/// controlling audit and participant-score retention separately.
pub fn evaluate_survival_single_arm_with_scores<'a>(
    spec: SingleArmSpecification<'a>,
    rows: &[SurvivalSingleArmParticipant<'a>],
    inference: InferenceRequest,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
) -> Result<SurvivalSingleArmHorizon<'a>> {
    if spec.arm.is_empty() {
        return Err(DataError("nonempty arm identity required"));
    }
    let horizon = rows
        .first()
        .ok_or(DataError("empty baseline cohort"))?
        .at_risk
        .len();
    if !(1..=margot_data::MAX_OCCASIONS).contains(&horizon) {
        return Err(DataError("invalid survival horizon"));
    }
    let mut ids = Vec::with_capacity(rows.len());
    let mut scores = ArmScores::new(rows.len(), horizon, spec.trim);
    let mut factors = vec![0.0; horizon];
    for row in rows {
        validate_survival_row(
            horizon,
            &row.at_risk,
            &row.completed,
            &row.event,
            &row.competing,
        )?;
        ids.push(WeightedId {
            id: row.id,
            cluster: row.cluster,
            baseline_population_weight: row.baseline_population_weight,
        });
        eval_survival_arm(
            horizon,
            &row.at_risk,
            &row.completed,
            &row.event,
            &row.competing,
            row.baseline_population_weight,
            spec.arm,
            spec.trim,
            &row.policy,
            &mut factors,
            &mut scores,
        )?;
    }
    let policy_ci_scores = scores.augmented.clone();
    let cumulative_incidence = finish_single_arm(
        spec,
        Baseline::new(ids, spec.sampling_unit)?,
        scores,
        inference,
        retain_audit,
        retain_scores,
        retain_unit_d,
    )?;
    Ok(SurvivalSingleArmHorizon {
        cumulative_incidence,
        policy_ci_scores,
    })
}

/// Evaluate a paired linear functional of participant augmented scores (such as right-endpoint
/// RMTL or RMST across contiguous horizons) using the weighted cluster-robust influence core.
pub fn evaluate_linear_paired<'a>(
    spec: Specification<'a>,
    units: &[SurvivalBaselineUnit<'a>],
    shifted_phi: &[f64],
    natural_phi: &[f64],
    inference: InferenceRequest,
    retain_contributions: bool,
    retain_unit_d: bool,
) -> Result<PairedSdrEstimate<'a>> {
    evaluate_linear_paired_with_scores(
        spec,
        units,
        shifted_phi,
        natural_phi,
        inference,
        retain_contributions,
        retain_contributions,
        retain_unit_d,
    )
}

/// Evaluate a paired linear functional of participant augmented scores, controlling audit and
/// participant-score retention separately.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_linear_paired_with_scores<'a>(
    spec: Specification<'a>,
    units: &[SurvivalBaselineUnit<'a>],
    shifted_phi: &[f64],
    natural_phi: &[f64],
    inference: InferenceRequest,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
) -> Result<PairedSdrEstimate<'a>> {
    if units.len() != shifted_phi.len() || units.len() != natural_phi.len() {
        return Err(DataError("linear score length differs from baseline cohort"));
    }
    let ids = units
        .iter()
        .map(|u| WeightedId {
            id: u.id,
            cluster: u.cluster,
            baseline_population_weight: u.baseline_population_weight,
        })
        .collect();
    let mut s_scores = ArmScores::new(units.len(), 1, spec.trim);
    let mut n_scores = ArmScores::new(units.len(), 1, spec.trim);
    s_scores.correction_shift = None;
    n_scores.correction_shift = None;
    s_scores.max_unweighted = None;
    s_scores.max_weighted = None;
    n_scores.max_unweighted = None;
    n_scores.max_weighted = None;
    for (&s, &n) in shifted_phi.iter().zip(natural_phi) {
        s_scores.augmented.push(finite(s)?);
        n_scores.augmented.push(finite(n)?);
    }
    finish_paired(
        spec,
        Baseline::new(ids, spec.sampling_unit)?,
        [s_scores, n_scores],
        inference,
        false,
        retain_audit,
        retain_scores,
        retain_unit_d,
    )
}

/// Evaluate a single-arm linear functional of participant augmented scores (RMTL or RMST).
pub fn evaluate_linear_single_arm<'a>(
    spec: SingleArmSpecification<'a>,
    units: &[SurvivalBaselineUnit<'a>],
    policy_phi: &[f64],
    inference: InferenceRequest,
    retain_contributions: bool,
    retain_unit_d: bool,
) -> Result<SingleArmSdrEstimate<'a>> {
    evaluate_linear_single_arm_with_scores(
        spec,
        units,
        policy_phi,
        inference,
        retain_contributions,
        retain_contributions,
        retain_unit_d,
    )
}

/// Evaluate a single-arm linear functional of participant augmented scores (RMTL or RMST),
/// controlling audit and participant-score retention separately.
pub fn evaluate_linear_single_arm_with_scores<'a>(
    spec: SingleArmSpecification<'a>,
    units: &[SurvivalBaselineUnit<'a>],
    policy_phi: &[f64],
    inference: InferenceRequest,
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
) -> Result<SingleArmSdrEstimate<'a>> {
    if units.len() != policy_phi.len() {
        return Err(DataError("linear score length differs from baseline cohort"));
    }
    let ids = units
        .iter()
        .map(|u| WeightedId {
            id: u.id,
            cluster: u.cluster,
            baseline_population_weight: u.baseline_population_weight,
        })
        .collect();
    let mut scores = ArmScores::new(units.len(), 1, spec.trim);
    scores.correction_shift = None;
    scores.max_unweighted = None;
    scores.max_weighted = None;
    for &v in policy_phi {
        scores.augmented.push(finite(v)?);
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

/// Euclidean projection onto the bounded monotone polytope
/// `{x in [0, 1]^m : 0 <= x_1 <= ... <= x_m <= 1}` via pool-adjacent-violators (PAVA)
/// followed by unit-interval clamping. Returns `(projected, changed)`.
pub fn isotonic_pava_unit(raw: &[f64]) -> Result<(Vec<f64>, bool)> {
    if raw.iter().any(|v| !v.is_finite()) {
        return Err(DataError("nonfinite horizon estimate in isotonic projection"));
    }
    // Each block stores (sum, count).
    let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(raw.len());
    for &x in raw {
        blocks.push((x, 1));
        while blocks.len() >= 2 {
            let n = blocks.len();
            let (s1, c1) = blocks[n - 2];
            let (s2, c2) = blocks[n - 1];
            if s1 / (c1 as f64) > s2 / (c2 as f64) {
                blocks[n - 2] = (s1 + s2, c1 + c2);
                blocks.pop();
            } else {
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(raw.len());
    for (sum, count) in blocks {
        let val = (sum / (count as f64)).clamp(0.0, 1.0);
        for _ in 0..count {
            out.push(val);
        }
    }
    let changed = raw
        .iter()
        .zip(&out)
        .any(|(&r, &p)| (r - p).abs() > 1e-12);
    Ok((out, changed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use margot_data::{CapScope, RawJointStepFactor};

    #[test]
    fn pava_projects_nonmonotone_and_out_of_range_curves_onto_unit_polytope() {
        let (proj, changed) = isotonic_pava_unit(&[0.2, 0.1, 0.5, 1.05]).unwrap();
        assert!(changed);
        assert!((proj[0] - 0.15).abs() < 1e-12);
        assert!((proj[1] - 0.15).abs() < 1e-12);
        assert!((proj[2] - 0.5).abs() < 1e-12);
        assert!((proj[3] - 1.0).abs() < 1e-12);

        let (mono, changed2) = isotonic_pava_unit(&[0.1, 0.2, 0.4]).unwrap();
        assert!(!changed2);
        assert_eq!(mono, vec![0.1, 0.2, 0.4]);
    }

    #[test]
    fn survival_backward_recursion_respects_event_competing_and_censoring_boundaries() {
        let scope = CapScope::FinalCohort;
        let obs = |v| StepFactor::Uncapped(RawJointStepFactor::from_observed_value("p", &scope, v).unwrap());
        let unr = || StepFactor::Uncapped(RawJointStepFactor::unreached("p", &scope));
        let cen = || StepFactor::Uncapped(RawJointStepFactor::censored("p", &scope));
        let rows = vec![
            // Event at interval 1 -> psi_2 = 1.0, never reads interval 2!
            SurvivalSingleArmParticipant {
                id: "e1",
                cluster: None,
                baseline_population_weight: 1.0,
                at_risk: vec![true, false],
                completed: vec![true, false],
                event: vec![1, 0],
                competing: vec![0, 0],
                policy: MultiWaveArmPredictions {
                    factors: vec![obs(2.0), unr()],
                    m_natural: vec![Some(0.3), None],
                    m_shifted: vec![Some(0.4), None],
                },
            },
            // Competing event at interval 1 -> psi_2 = 0.0, never reads interval 2!
            SurvivalSingleArmParticipant {
                id: "d1",
                cluster: None,
                baseline_population_weight: 1.0,
                at_risk: vec![true, false],
                completed: vec![true, false],
                event: vec![0, 0],
                competing: vec![1, 0],
                policy: MultiWaveArmPredictions {
                    factors: vec![obs(2.0), unr()],
                    m_natural: vec![Some(0.3), None],
                    m_shifted: vec![Some(0.4), None],
                },
            },
            // Censored at interval 1 -> contributes m1_shifted = 0.4 only
            SurvivalSingleArmParticipant {
                id: "c1",
                cluster: None,
                baseline_population_weight: 1.0,
                at_risk: vec![true, false],
                completed: vec![false, false],
                event: vec![0, 0],
                competing: vec![0, 0],
                policy: MultiWaveArmPredictions {
                    factors: vec![cen(), unr()],
                    m_natural: vec![Some(0.3), None],
                    m_shifted: vec![Some(0.4), None],
                },
            },
            // At risk through interval 2, event at interval 2 -> full 2-step recursion
            SurvivalSingleArmParticipant {
                id: "e2",
                cluster: None,
                baseline_population_weight: 1.0,
                at_risk: vec![true, true],
                completed: vec![true, true],
                event: vec![0, 1],
                competing: vec![0, 0],
                policy: MultiWaveArmPredictions {
                    factors: vec![obs(1.5), obs(2.0)],
                    m_natural: vec![Some(0.3), Some(0.2)],
                    m_shifted: vec![Some(0.4), Some(0.5)],
                },
            },
        ];
        let spec = SingleArmSpecification {
            arm: "p",
            trim: Trim::with_scope(1.0, TrimScope::PooledAll).unwrap(),
            sampling_unit: SamplingUnit::Participant,
            weight_mechanism: WeightMechanism::KnownBaselineRule,
        };
        let out = evaluate_survival_single_arm(
            spec,
            &rows,
            InferenceRequest::IntervalRequired,
            true,
            true,
        )
        .unwrap();
        // e1: 0.4 + 2.0*(1.0 - 0.3) = 1.8
        assert!((out.policy_ci_scores[0] - 1.8).abs() < 1e-12);
        // d1: 0.4 + 2.0*(0.0 - 0.3) = -0.2
        assert!((out.policy_ci_scores[1] - (-0.2)).abs() < 1e-12);
        // c1: 0.4
        assert!((out.policy_ci_scores[2] - 0.4).abs() < 1e-12);
        // e2: phi2 = 0.5 + 2.0*(1.0 - 0.2) = 2.1; phi1 = 0.4 + 1.5*(2.1 - 0.3) = 3.1
        assert!((out.policy_ci_scores[3] - 3.1).abs() < 1e-12);
    }
}
