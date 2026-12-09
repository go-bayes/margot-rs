//! Discrete-time survival and competing-risks LMTP SDR engine.
//! Fits raw stage-one exposure and observation laws once per occasion and partition,
//! then runs backward SDR across requested horizons with strict outer/nested isolation.
use crate::ensemble::{
    degraded_exposure_laws, degraded_nuisance_laws, fit_with, map_ordered_budgeted,
    DegradedExposureLaw, Ensemble, FitOptions, LearningRecord, ThreadBudget, Views,
};
use crate::pipeline::{
    ensemble_spec, predict, predict_continuous_shift, thread_budget, PipelineConfig,
    PipelineOptions,
};
use crate::{EngineError, Estimate, MultiWavePolicyImages, Result, RiskRatioEstimate};
use margot_core::{
    encoding::ordered_digest, OutcomeKind, RegularisationStatus, SamplingUnit, Trim,
    WeightMechanism,
};
use margot_data::*;
use margot_learners::ResponseKind;
use margot_sdr::{
    backward_step, evaluate_linear_paired, evaluate_linear_single_arm, evaluate_survival_paired,
    evaluate_survival_single_arm, isotonic_pava_unit, MultiWaveArmPredictions,
    SingleArmSpecification, Specification, StepFactor, SurvivalBaselineUnit, SurvivalParticipant,
    SurvivalSingleArmParticipant,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Instant,
};

pub const SURVIVAL_SCHEMA: u32 = 1;
const ARMS_PAIRED: [&str; 2] = ["natural", "shift"];
const ARMS_SINGLE: [&str; 1] = ["policy"];
const SIDES: [Side; 2] = [Side::Training, Side::Validation];
type CapResult = (Option<PooledCap<Vec<FactorCounts>>>, Vec<Vec<f64>>);
type ArmTargets<const A: usize> = [BTreeMap<String, f64>; A];
type PredMap<const A: usize> = BTreeMap<String, Vec<[Option<[f64; 2]>; A]>>;

#[derive(Clone, Debug, Serialize)]
pub struct SurvivalRunConfig {
    /// 1-based requested horizons in `1..=tau`. Defaults to `1..=tau` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub horizons: Option<Vec<usize>>,
    /// Positive interval widths for contiguous right-endpoint RMTL/RMST (default 1.0 per interval).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_widths: Option<Vec<f64>>,
    /// Compute bounded monotone PAVA projection alongside raw SDR horizon curves.
    #[serde(default = "default_true")]
    pub monotone_projection: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nesting_depth_limit: Option<usize>,
    #[serde(flatten)]
    pub fitting: PipelineConfig,
}

impl<'de> Deserialize<'de> for SurvivalRunConfig {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        use serde_json::Value;

        let Value::Object(mut config) = margot_core::encoding::deserialize_unique_json(de)? else {
            return Err(D::Error::custom("expected a survival configuration object"));
        };
        let horizons = serde_json::from_value(config.remove("horizons").unwrap_or(Value::Null))
            .map_err(D::Error::custom)?;
        let interval_widths =
            serde_json::from_value(config.remove("interval_widths").unwrap_or(Value::Null))
                .map_err(D::Error::custom)?;
        let monotone_projection = match config.remove("monotone_projection") {
            None | Some(Value::Null) => true,
            Some(v) => serde_json::from_value(v).map_err(D::Error::custom)?,
        };
        let nesting_depth_limit =
            serde_json::from_value(config.remove("nesting_depth_limit").unwrap_or(Value::Null))
                .map_err(D::Error::custom)?;
        let fitting =
            PipelineConfig::deserialize(Value::Object(config)).map_err(D::Error::custom)?;
        Ok(Self {
            horizons,
            interval_widths,
            monotone_projection,
            nesting_depth_limit,
            fitting,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurvivalRunInput {
    pub schema_version: u32,
    pub cohort: SurvivalCohortColumns,
    #[serde(default)]
    pub natural: Option<MultiWavePolicyImages>,
    #[serde(default)]
    pub shift: Option<MultiWavePolicyImages>,
    #[serde(default)]
    pub policy: Option<MultiWavePolicyImages>,
    pub config: SurvivalRunConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurvivalSupportCounts {
    pub occasion: usize,
    pub at_risk_observed: usize,
    pub at_risk_censored: usize,
    pub unreached_censored: usize,
    pub absorbed_event: usize,
    pub absorbed_competing: usize,
    pub policy_zero: usize,
    pub positive: usize,
    pub above_cap: usize,
    pub threshold: Option<f64>,
    pub effective_positive_quantile_level: Option<f64>,
    pub max_raw_factor: f64,
    pub min_observation_prob: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SurvivalHorizonPairedReport {
    pub horizon: usize,
    pub shifted_ci: Estimate,
    pub natural_ci: Estimate,
    pub contrast_ci: Estimate,
    pub shifted_event_free: f64,
    pub natural_event_free: f64,
    pub contrast_event_free: f64,
    pub risk_ratio_ci: RiskRatioEstimate,
    pub event_free_ratio: RiskRatioEstimate,
    pub projected_shifted_ci: Option<f64>,
    pub projected_natural_ci: Option<f64>,
    pub projected_shifted_event_free: Option<f64>,
    pub projected_natural_event_free: Option<f64>,
    pub estimate_out_of_range: bool,
    pub interval_unavailable_reasons: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SurvivalHorizonSingleArmReport {
    pub horizon: usize,
    pub policy_ci: Estimate,
    pub policy_event_free: f64,
    pub projected_policy_ci: Option<f64>,
    pub projected_policy_event_free: Option<f64>,
    pub estimate_out_of_range: bool,
    pub interval_unavailable_reasons: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SurvivalHorizonReport {
    Paired(Box<SurvivalHorizonPairedReport>),
    SingleArm(Box<SurvivalHorizonSingleArmReport>),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SurvivalLinearSummary {
    Paired {
        convention: String,
        shifted: Box<Estimate>,
        natural: Box<Estimate>,
        contrast: Box<Estimate>,
        interval_unavailable_reasons: Vec<String>,
    },
    SingleArm {
        convention: String,
        policy: Box<Estimate>,
        interval_unavailable_reasons: Vec<String>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SurvivalTimings {
    pub stage_one_laws_seconds: f64,
    pub backward_sdr_seconds: f64,
    pub total_seconds: f64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SurvivalRunReport {
    pub schema_version: u32,
    pub estimation_mode: String,
    pub status: String,
    pub engine_version: String,
    pub occasions: usize,
    pub exposure_waves: usize,
    pub has_competing: bool,
    pub horizons: Vec<usize>,
    pub interval_widths: Vec<f64>,
    pub regularisation_status: RegularisationStatus,
    pub regularisation_note: Option<String>,
    pub cohort_digest: String,
    pub domain: Vec<i32>,
    pub sampling_unit: SamplingUnit,
    pub independent_units: usize,
    pub fold_digest: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outer_membership: BTreeMap<String, u16>,
    pub effective_nesting_depth: usize,
    pub monotone_projection_requested: bool,
    pub monotone_projection_applied: BTreeMap<String, bool>,
    pub trim_binding_warning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_status: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_exposure_laws: Vec<DegradedExposureLaw>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_nuisance_laws: Vec<DegradedExposureLaw>,
    pub support: BTreeMap<String, Vec<SurvivalSupportCounts>>,
    pub horizon_results: Vec<SurvivalHorizonReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmtl: Option<SurvivalLinearSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmst: Option<SurvivalLinearSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<SurvivalTimings>,
}

enum SurvivalPolicy {
    None,
    Discrete(Vec<TransitionKernel>),
    Continuous(ContinuousPolicy),
}

impl SurvivalPolicy {
    fn resolve(cohort: &SurvivalCohort, raw: Option<&MultiWavePolicyImages>) -> Result<Self> {
        let t_a = cohort.exposure_waves();
        if t_a == 0 {
            if raw.is_some() {
                return Err(EngineError::Invalid(
                    "censoring-only survival cohort (exposure_waves = 0) must omit policies".into(),
                ));
            }
            return Ok(Self::None);
        }
        let Some(img) = raw else {
            return Err(EngineError::Invalid(
                "policy specification required when exposure_waves >= 1".into(),
            ));
        };
        if cohort.is_continuous() {
            let cont = match img {
                MultiWavePolicyImages::CompactContinuous(ContinuousPolicyReport::Natural) => {
                    cohort.resolve_continuous_policy(&PolicyInput::Natural)?
                }
                MultiWavePolicyImages::Tagged(policy) => cohort.resolve_continuous_policy(policy)?,
                _ => {
                    return Err(EngineError::Invalid(
                        "continuous survival cohort requires natural or shifted_exposure policy"
                            .into(),
                    ))
                }
            };
            Ok(Self::Continuous(cont))
        } else {
            let domain = cohort.exposure_domain();
            let kernels = match img {
                MultiWavePolicyImages::Shared(map) => {
                    vec![TransitionKernel::deterministic_map(domain, map.clone())?; t_a]
                }
                MultiWavePolicyImages::ByOccasion(maps) if maps.len() == t_a => maps
                    .iter()
                    .map(|m| Ok(TransitionKernel::deterministic_map(domain, m.clone())?))
                    .collect::<Result<Vec<_>>>()?,
                MultiWavePolicyImages::Tagged(policy) => policy.resolve(domain, t_a)?,
                _ => {
                    return Err(EngineError::Invalid(
                        "expected policy matching exposure_waves and exposure_domain".into(),
                    ))
                }
            };
            Ok(Self::Discrete(kernels))
        }
    }

    fn is_identity_at(&self, t: usize) -> bool {
        match self {
            Self::None => true,
            Self::Discrete(ks) => ks.get(t).is_none_or(TransitionKernel::is_identity),
            Self::Continuous(c) => c.waves().get(t).is_none_or(ShiftedWave::is_identity),
        }
    }

    fn continuous_shift_at(&self, t: usize) -> Option<&[Option<f64>]> {
        match self {
            Self::Continuous(c) => c.waves().get(t).and_then(ShiftedWave::values),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct IntervalLaw {
    g: Vec<f64>,
    q: f64,
}

/// Fitted outcome regression or constant shortcut (for rare-event single-class binary Y_h).
enum OutcomeModel {
    Constant(f64),
    Fitted(Ensemble),
}

impl OutcomeModel {
    fn predict_pair(
        &self,
        view: &PredictionView<'_>,
        policy: &SurvivalPolicy,
        t: usize,
        t_a: usize,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let m = view.len();
        match self {
            Self::Constant(c) => Ok((vec![*c; m], vec![*c; m])),
            Self::Fitted(model) => {
                let nat = predict(model, view, None)?;
                if t >= t_a || policy.is_identity_at(t) {
                    return Ok((nat.clone(), nat));
                }
                let shifted = match policy {
                    SurvivalPolicy::None => nat.clone(),
                    SurvivalPolicy::Discrete(ks) => predict(model, view, Some(&ks[t]))?,
                    SurvivalPolicy::Continuous(c) => {
                        let vals = c.waves()[t]
                            .values()
                            .ok_or_else(|| EngineError::Invalid("missing shifted values".into()))?;
                        predict_continuous_shift(model, view, vals)?
                    }
                };
                Ok((nat, shifted))
            }
        }
    }
}

/// Per-partition raw stage-one laws for occasions `0..max_h` on training (`[0]`) and validation (`[1]`).
struct PartitionStageOne {
    /// Side -> participant_id -> Vec<Option<IntervalLaw>> of length `max_h`.
    laws: [BTreeMap<String, Vec<Option<IntervalLaw>>>; 2],
    learning: Vec<LearningRecord>,
}

#[allow(clippy::too_many_arguments)]
fn fit_partition_stage_one<const A: usize>(
    part: &SurvivalPartition<'_>,
    cohort: &SurvivalCohort,
    policies: &[SurvivalPolicy; A],
    max_h: usize,
    path: &str,
    config: &PipelineConfig,
    options: &FitOptions,
    include_training: bool,
) -> Result<PartitionStageOne> {
    let t_a = cohort.exposure_waves();
    let rows = SIDES.map(|s| part.baseline_rows(s).collect::<Vec<_>>());
    let mut laws: [BTreeMap<String, Vec<Option<IntervalLaw>>>; 2] = std::array::from_fn(|s| {
        if s == 0 && !include_training {
            BTreeMap::new()
        } else {
            rows[s]
                .iter()
                .map(|r| (r.id.to_owned(), vec![None; max_h]))
                .collect()
        }
    });
    let mut learning = Vec::new();

    for t in 0..max_h {
        if !cohort.has_any_at_risk(t) {
            continue;
        }
        let train_has_risk = part.has_at_risk(Side::Training, t);
        let valid_has_risk = part.has_at_risk(Side::Validation, t);
        if !train_has_risk {
            if valid_has_risk {
                return Err(EngineError::Invalid(format!(
                    "{path}: empty training risk set at survival interval {} while held-out rows are at risk",
                    t + 1
                )));
            }
            continue;
        }

        // 1. Exposure law g_t (when t < T_A).
        let skip_g = t >= t_a
            || (config.skip_identity_exposure_laws
                && policies.iter().all(|p| p.is_identity_at(t)));
        let mut g_preds: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
        if !skip_g {
            if cohort.is_continuous() {
                // Find the active non-identity continuous policy wave at occasion t.
                let active_arm = policies
                    .iter()
                    .position(|p| !p.is_identity_at(t))
                    .ok_or_else(|| EngineError::Invalid("missing active continuous policy".into()))?;
                let shifted = policies[active_arm]
                    .continuous_shift_at(t)
                    .ok_or_else(|| EngineError::Invalid("missing shifted exposure values".into()))?;
                // Check if multiple arms have distinct non-identity continuous shifts.
                let mut distinct_shifts: Vec<&[Option<f64>]> = Vec::new();
                for p in policies {
                    if let Some(s) = p.continuous_shift_at(t) {
                        if !distinct_shifts.iter().any(|existing| existing == &s) {
                            distinct_shifts.push(s);
                        }
                    }
                }
                if distinct_shifts.len() > 1 {
                    return Err(EngineError::Invalid(
                        "paired survival with two distinct non-identity continuous shifts at the same interval is unsupported".into(),
                    ));
                }
                let kind = ResponseKind::Binary;
                let spec = ensemble_spec(config, &kind, &config.exposure);
                let task = format!("{path}/g{}", t + 1);
                let (model, rec) = fit_with(part, spec, &task, &task, options.clone(), &mut |p, _, score| {
                    Ok(Views {
                        train: p.paired_exposure_training(Side::Training, t, shifted, true)?,
                        score: score
                            .then(|| p.paired_exposure_scoring(t, shifted))
                            .transpose()?,
                    })
                })?;
                learning.push(rec);
                for (s, side) in SIDES
                    .into_iter()
                    .enumerate()
                    .skip(usize::from(!include_training))
                {
                    let view = part.predict_on(side, Role::Exposure(t))?;
                    let probs = if view.is_empty() {
                        Vec::new()
                    } else {
                        predict(&model, &view, None)?
                    };
                    g_preds[s] = probs.into_iter().map(|p| vec![p]).collect();
                }
            } else {
                let kind = ResponseKind::Categorical(cohort.exposure_domain().to_vec());
                let spec = ensemble_spec(config, &kind, &config.exposure);
                let task = format!("{path}/g{}", t + 1);
                let (model, rec) = fit_with(part, spec, &task, &task, options.clone(), &mut |p, _, score| {
                    Ok(Views {
                        train: p.training_view(Side::Training, Role::Exposure(t), None, false)?,
                        score: score
                            .then(|| p.scoring_view(Role::Exposure(t), None, false))
                            .transpose()?,
                    })
                })?;
                learning.push(rec);
                let k = cohort.exposure_domain().len();
                for (s, side) in SIDES
                    .into_iter()
                    .enumerate()
                    .skip(usize::from(!include_training))
                {
                    let view = part.predict_on(side, Role::Exposure(t))?;
                    let flat = if view.is_empty() {
                        Vec::new()
                    } else {
                        predict(&model, &view, None)?
                    };
                    g_preds[s] = flat.chunks_exact(k).map(|c| c.to_vec()).collect();
                }
            }
        }

        // 2. Observation (censoring) law q_t on E_t = 1 with response F_t (R_{t+1}).
        let train_obs_view = part.training_view(Side::Training, Role::Observation(t), None, false)?;
        let all_observed = train_obs_view.response().iter().all(|&v| v == 1.0);
        let all_censored = train_obs_view.response().iter().all(|&v| v == 0.0);
        if all_censored {
            return Err(EngineError::Invalid(format!(
                "{path}: complete censoring at survival interval {} (empty F_{} training risk set)",
                t + 1,
                t + 1
            )));
        }
        let mut q_preds: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        if all_observed {
            for (s, side) in SIDES
                .into_iter()
                .enumerate()
                .skip(usize::from(!include_training))
            {
                let view = part.predict_on(side, Role::Observation(t))?;
                q_preds[s] = vec![1.0; view.len()];
            }
        } else {
            let kind = ResponseKind::Binary;
            let obs_lib = if t + 1 == max_h {
                config.observation_r3.as_deref().unwrap_or(&config.observation)
            } else {
                &config.observation
            };
            let spec = ensemble_spec(config, &kind, obs_lib);
            let task = format!("{path}/q{}", t + 1);
            let (model, rec) = fit_with(part, spec, &task, &task, options.clone(), &mut |p, _, score| {
                Ok(Views {
                    train: p.training_view(Side::Training, Role::Observation(t), None, false)?,
                    score: score
                        .then(|| p.scoring_view(Role::Observation(t), None, false))
                        .transpose()?,
                })
            })?;
            learning.push(rec);
            for (s, side) in SIDES
                .into_iter()
                .enumerate()
                .skip(usize::from(!include_training))
            {
                let view = part.predict_on(side, Role::Observation(t))?;
                q_preds[s] = if view.is_empty() {
                    Vec::new()
                } else {
                    predict(&model, &view, None)?
                };
            }
        }

        // Populate IntervalLaw for at-risk rows on each side.
        for s in usize::from(!include_training)..2 {
            let mut risk_pos = 0usize;
            for row in &rows[s] {
                if !row.at_risk[t] {
                    continue;
                }
                let q = q_preds[s][risk_pos];
                let g = if skip_g {
                    Vec::new()
                } else {
                    g_preds[s][risk_pos].clone()
                };
                laws[s].get_mut(row.id).expect("row entry")[t] = Some(IntervalLaw { g, q });
                risk_pos += 1;
            }
        }
    }

    Ok(PartitionStageOne { laws, learning })
}

/// Build raw step factors for one arm over `0..horizon` from pre-fitted stage-one laws.
fn build_raw_step_factors<'a>(
    rows: &[SurvivalRow<'_>],
    laws: &BTreeMap<String, Vec<Option<IntervalLaw>>>,
    policy: &SurvivalPolicy,
    arm: &'a str,
    scope: &'a CapScope,
    horizon: usize,
    t_a: usize,
) -> Result<Vec<Vec<RawJointStepFactor<'a>>>> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let row_laws = laws
            .get(row.id)
            .ok_or_else(|| EngineError::Invalid("missing participant stage-one laws".into()))?;
        let mut factors = Vec::with_capacity(horizon);
        for t in 0..horizon {
            if !row.at_risk[t] {
                factors.push(RawJointStepFactor::unreached(arm, scope));
                continue;
            }
            if !row.completed[t] {
                factors.push(RawJointStepFactor::censored(arm, scope));
                continue;
            }
            let law = row_laws[t]
                .as_ref()
                .ok_or_else(|| EngineError::Invalid("missing interval law on completed row".into()))?;
            let ratio = if t >= t_a || policy.is_identity_at(t) {
                RawExposureRatio::identity()
            } else {
                match policy {
                    SurvivalPolicy::None => RawExposureRatio::identity(),
                    SurvivalPolicy::Discrete(ks) => {
                        let a_obs = row.exposure[t]
                            .ok_or_else(|| EngineError::Invalid("missing at-risk exposure".into()))?;
                        ks[t].ratio(a_obs, &law.g)?
                    }
                    SurvivalPolicy::Continuous(c) => {
                        let p = *law
                            .g
                            .first()
                            .ok_or_else(|| EngineError::Invalid("missing continuous classifier prob".into()))?;
                        c.waves()[t].ratio(row.row_index, p)?
                    }
                }
            };
            factors.push(RawJointStepFactor::observed(arm, scope, ratio, law.q)?);
        }
        out.push(factors);
    }
    Ok(out)
}

/// Apply trim cap (if enabled) and return numeric step factors for training/validation recursion.
fn apply_step_caps<'a>(
    raw: &[Vec<RawJointStepFactor<'a>>],
    arm: &str,
    scope: &CapScope,
    trim: Trim,
) -> Result<CapResult> {
    let cap = if trim.is_trimmed() {
        PooledCap::fit_survival_with_trim(arm, scope.clone(), raw, trim)?
    } else {
        None
    };
    let mut numeric = Vec::with_capacity(raw.len());
    for row_factors in raw {
        let mut vals = Vec::with_capacity(row_factors.len());
        for (t, &rf) in row_factors.iter().enumerate() {
            let v = match &cap {
                Some(c) => c.apply_at(t, rf)?.value(),
                None => rf.value(),
            };
            vals.push(v);
        }
        numeric.push(vals);
    }
    Ok((cap, numeric))
}

fn fit_outcome_interval(
    part: &SurvivalPartition<'_>,
    t: usize,
    horizon_terminal: bool,
    targets: Option<&BTreeMap<String, f64>>,
    task: &str,
    config: &PipelineConfig,
    options: &FitOptions,
) -> Result<(OutcomeModel, Option<LearningRecord>)> {
    let train_view = part.training_view(Side::Training, Role::Outcome(t), targets, horizon_terminal)?;
    if horizon_terminal {
        let resp = train_view.response();
        if resp.iter().all(|&y| y == 0.0) {
            return Ok((OutcomeModel::Constant(0.0), None));
        }
        if resp.iter().all(|&y| y == 1.0) {
            return Ok((OutcomeModel::Constant(1.0), None));
        }
    }
    let kind = if horizon_terminal {
        ResponseKind::Binary
    } else {
        ResponseKind::Real
    };
    let lib = if horizon_terminal {
        &config.terminal
    } else if !config.stage_one.is_empty() {
        &config.stage_one
    } else {
        &config.terminal
    };
    let spec = ensemble_spec(config, &kind, lib);
    let (model, rec) = if horizon_terminal {
        fit_with(part, spec, task, task, options.clone(), &mut |p, _, score| {
            Ok(Views {
                train: p.training_view(Side::Training, Role::Outcome(t), None, true)?,
                score: score
                    .then(|| p.scoring_view(Role::Outcome(t), None, true))
                    .transpose()?,
            })
        })?
    } else {
        let tgt = targets.expect("stage-one targets");
        fit_with(part, spec, task, task, options.clone(), &mut |p, _, score| {
            Ok(Views {
                train: p.training_view(Side::Training, Role::Outcome(t), Some(tgt), false)?,
                score: score
                    .then(|| p.scoring_view(Role::Outcome(t), Some(tgt), false))
                    .transpose()?,
            })
        })?
    };
    Ok((OutcomeModel::Fitted(model), Some(rec)))
}

struct HorizonFoldPreds<const A: usize> {
    /// Held-out participant_id -> Vec<[Option<[nat, shift]>; A]> of length `horizon`.
    predictions: BTreeMap<String, Vec<[Option<[f64; 2]>; A]>>,
    learning: Vec<LearningRecord>,
}

/// Construct backward SDR predictions for a single horizon `h` on partition `part`
/// using already-fitted stage-one laws (and nested child folds up to `depth`).
#[allow(clippy::too_many_arguments)]
fn run_horizon_chain<const A: usize>(
    part: &SurvivalPartition<'_>,
    cohort: &SurvivalCohort,
    policies: &[SurvivalPolicy; A],
    arms: [&str; A],
    horizon: usize,
    depth: usize,
    outer: bool,
    path: &str,
    stage_one: &PartitionStageOne,
    config: &PipelineConfig,
    options: &FitOptions,
) -> Result<(HorizonFoldPreds<A>, Vec<ArmTargets<A>>)> {
    let t_a = cohort.exposure_waves();
    let rows = SIDES.map(|s| part.baseline_rows(s).collect::<Vec<_>>());
    let need_train = depth == 0 && (!outer || horizon > 1);

    // Compute per-horizon training caps and numeric step factors (train side [0], valid side [1]).
    let train_scope = CapScope::Training(format!("{path}/h{horizon}"));
    let mut step_nums: [[Vec<Vec<f64>>; A]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    if need_train || !outer {
        for a in 0..A {
            let raw_train = build_raw_step_factors(
                &rows[0],
                &stage_one.laws[0],
                &policies[a],
                arms[a],
                &train_scope,
                horizon,
                t_a,
            )?;
            let (train_cap, train_vals) =
                apply_step_caps(&raw_train, arms[a], &train_scope, config.trim)?;
            step_nums[0][a] = train_vals;
            if !outer {
                let raw_val = build_raw_step_factors(
                    &rows[1],
                    &stage_one.laws[1],
                    &policies[a],
                    arms[a],
                    &train_scope,
                    horizon,
                    t_a,
                )?;
                let mut val_nums = Vec::with_capacity(raw_val.len());
                for rf_row in &raw_val {
                    let mut v_row = Vec::with_capacity(horizon);
                    for (t, &rf) in rf_row.iter().enumerate() {
                        let v = match &train_cap {
                            Some(c) => c.apply_at(t, rf)?.value(),
                            None => rf.value(),
                        };
                        v_row.push(v);
                    }
                    val_nums.push(v_row);
                }
                step_nums[1][a] = val_nums;
            }
        }
    }

    // Nested child target construction when depth > 0 and horizon > 1.
    let mut learning = Vec::new();
    let mut child_valid_targets: Vec<[BTreeMap<String, f64>; A]> =
        (0..horizon).map(|_| std::array::from_fn(|_| BTreeMap::new())).collect();
    if depth > 0 && horizon > 1 {
        let splits = part.nested_folds(config.inner_folds, config.root_seed, &format!("{path}/h{horizon}"))?;
        for f in 0..config.inner_folds {
            let child_part = splits.partition(f)?;
            let child_path = format!("{path}/h{horizon}/inner/{f}");
            let child_s1 = fit_partition_stage_one(
                &child_part,
                cohort,
                policies,
                horizon,
                &child_path,
                config,
                options,
                true,
            )?;
            learning.extend(child_s1.learning.iter().cloned());
            let (child_preds, child_targets) = run_horizon_chain(
                &child_part,
                cohort,
                policies,
                arms,
                horizon,
                depth - 1,
                false,
                &child_path,
                &child_s1,
                config,
                options,
            )?;
            learning.extend(child_preds.learning);
            for t in 1..horizon {
                for a in 0..A {
                    for (id, val) in &child_targets[t][a] {
                        child_valid_targets[t][a].insert(id.clone(), *val);
                    }
                }
            }
        }
    }

    // Backwards recursion from t = horizon - 1 down to 0.
    // `targets[t][s][a]` stores Phi_t on `at_risk[t]` rows of side `s`.
    let mut targets: Vec<[[BTreeMap<String, f64>; A]; 2]> = (0..horizon)
        .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| BTreeMap::new())))
        .collect();
    let mut predictions: BTreeMap<String, Vec<[Option<[f64; 2]>; A]>> = if outer {
        rows[1]
            .iter()
            .map(|r| (r.id.to_owned(), vec![[None; A]; horizon]))
            .collect()
    } else {
        BTreeMap::new()
    };

    for t in (0..horizon).rev() {
        let terminal = t + 1 == horizon;
        if !cohort.has_any_at_risk(t) {
            continue;
        }
        let train_has_comp = part.has_completed(Side::Training, t);
        let valid_has_risk = part.has_at_risk(Side::Validation, t);
        if !train_has_comp {
            if valid_has_risk {
                return Err(EngineError::Invalid(format!(
                    "{path}/h{horizon}: empty completed training risk set at interval {}",
                    t + 1
                )));
            }
            continue;
        }

        let include_train_pred = need_train && (!outer || t > 0);
        let mut arm_models: Vec<OutcomeModel> = Vec::with_capacity(if terminal { 1 } else { A });
        if terminal {
            let task = format!("{path}/h{horizon}/m{}", t + 1);
            let (model, rec) = fit_outcome_interval(part, t, true, None, &task, config, options)?;
            if let Some(r) = rec {
                learning.push(r);
            }
            arm_models.push(model);
        } else {
            for a in 0..A {
                // Build Psi_{t+1} targets for completed training rows at interval t!
                let downstream = if depth > 0 {
                    &child_valid_targets[t + 1][a]
                } else {
                    &targets[t + 1][0][a]
                };
                let mut psi_train = BTreeMap::new();
                for row in &rows[0] {
                    if !row.completed[t] {
                        continue;
                    }
                    let val = if row.event[t] == 1 {
                        1.0
                    } else if row.competing[t] == 1 {
                        0.0
                    } else {
                        *downstream.get(row.id).ok_or_else(|| {
                            EngineError::Invalid(format!(
                                "{path}/h{horizon}: missing downstream survival score at interval {}",
                                t + 2
                            ))
                        })?
                    };
                    psi_train.insert(row.id.to_owned(), val);
                }
                let task = format!("{path}/h{horizon}/m{}/{}", t + 1, arms[a]);
                let (model, rec) =
                    fit_outcome_interval(part, t, false, Some(&psi_train), &task, config, options)?;
                if let Some(r) = rec {
                    learning.push(r);
                }
                arm_models.push(model);
            }
        }

        for (s, side) in SIDES
            .into_iter()
            .enumerate()
            .skip(usize::from(!include_train_pred))
        {
            let view = part.predict_on(side, Role::Outcome(t))?;
            if view.is_empty() {
                continue;
            }
            for a in 0..A {
                let model = if terminal { &arm_models[0] } else { &arm_models[a] };
                let (nat_vec, shift_vec) = model.predict_pair(&view, &policies[a], t, t_a)?;
                let mut pos = 0usize;
                for (i, row) in rows[s].iter().enumerate() {
                    if !row.at_risk[t] {
                        continue;
                    }
                    let nat = nat_vec[pos];
                    let sh = shift_vec[pos];
                    pos += 1;
                    if outer && s == 1 {
                        predictions.get_mut(row.id).expect("held-out row")[t][a] = Some([nat, sh]);
                    } else {
                        let psi_next = if !row.completed[t] {
                            None
                        } else if terminal {
                            Some(f64::from(row.event[t]))
                        } else if row.event[t] == 1 {
                            Some(1.0)
                        } else if row.competing[t] == 1 {
                            Some(0.0)
                        } else {
                            targets[t + 1][s][a].get(row.id).copied()
                        };
                        let val = backward_step(
                            Some(sh),
                            step_nums[s][a][i][t],
                            psi_next,
                            Some(nat),
                        )?;
                        targets[t][s][a].insert(row.id.to_owned(), val);
                    }
                }
            }
        }
    }

    let valid_targets: Vec<[BTreeMap<String, f64>; A]> = targets
        .into_iter()
        .map(|[_, valid]| valid)
        .collect();
    Ok((
        HorizonFoldPreds {
            predictions,
            learning,
        },
        valid_targets,
    ))
}

fn build_support_counts(
    rows: &[SurvivalRow<'_>],
    laws: &BTreeMap<String, Vec<Option<IntervalLaw>>>,
    raw: &[Vec<RawJointStepFactor<'_>>],
    cap: Option<&PooledCap<Vec<FactorCounts>>>,
    trim: Trim,
    max_h: usize,
) -> Vec<SurvivalSupportCounts> {
    let n = rows.len();
    let mut out = Vec::with_capacity(max_h);
    let thresholds = cap.map_or_else(|| vec![None; max_h], |c| c.thresholds_for_waves(max_h));
    // Under pooled_all, track zero share pi_h for effective positive quantile level.
    let total_pool = (n * max_h) as f64;
    let total_zeros = raw
        .iter()
        .flat_map(|r| r.iter())
        .filter(|rf| rf.value() == 0.0)
        .count() as f64;
    let pooled_all_eff = if trim.is_trimmed() && !trim.scope().is_positive_only() && total_pool > 0.0
    {
        let pi = total_zeros / total_pool;
        if pi < 1.0 {
            Some(((trim.value() - pi) / (1.0 - pi)).clamp(0.0, 1.0))
        } else {
            Some(0.0)
        }
    } else {
        None
    };

    for t in 0..max_h {
        let mut c = SurvivalSupportCounts {
            occasion: t + 1,
            at_risk_observed: 0,
            at_risk_censored: 0,
            unreached_censored: 0,
            absorbed_event: 0,
            absorbed_competing: 0,
            policy_zero: 0,
            positive: 0,
            above_cap: 0,
            threshold: thresholds[t],
            effective_positive_quantile_level: pooled_all_eff,
            max_raw_factor: 0.0,
            min_observation_prob: None,
        };
        for (i, row) in rows.iter().enumerate() {
            match row.states[t] {
                SurvivalIntervalState::AtRiskObserved => c.at_risk_observed += 1,
                SurvivalIntervalState::AtRiskCensored => c.at_risk_censored += 1,
                SurvivalIntervalState::UnreachedCensored => c.unreached_censored += 1,
                SurvivalIntervalState::AbsorbedEvent => c.absorbed_event += 1,
                SurvivalIntervalState::AbsorbedCompeting => c.absorbed_competing += 1,
            }
            if row.at_risk[t] {
                if let Some(law) = laws.get(row.id).and_then(|v| v[t].as_ref()) {
                    c.min_observation_prob = Some(
                        c.min_observation_prob
                            .map_or(law.q, |cur| cur.min(law.q)),
                    );
                }
            }
            let rf = raw[i][t];
            let v = rf.value();
            if v > c.max_raw_factor {
                c.max_raw_factor = v;
            }
            if row.completed[t] {
                if v == 0.0 {
                    c.policy_zero += 1;
                } else {
                    c.positive += 1;
                    if let Some(th) = thresholds[t] {
                        if v > th {
                            c.above_cap += 1;
                        }
                    }
                }
            }
        }
        out.push(c);
    }
    out
}

fn resolve_horizons(tau: usize, requested: Option<&[usize]>) -> Result<Vec<usize>> {
    match requested {
        None => Ok((1..=tau).collect()),
        Some(hs) => {
            if hs.is_empty() {
                return Err(EngineError::Invalid("horizons must be nonempty".into()));
            }
            let set: BTreeSet<usize> = hs.iter().copied().collect();
            if set.len() != hs.len() || set.iter().any(|&h| h == 0 || h > tau) {
                return Err(EngineError::Invalid(
                    "horizons must contain unique integers in 1..=tau".into(),
                ));
            }
            Ok(set.into_iter().collect())
        }
    }
}

fn resolve_widths(tau: usize, requested: Option<&[f64]>) -> Result<Vec<f64>> {
    match requested {
        None => Ok(vec![1.0; tau]),
        Some(ws) => {
            if ws.len() != tau || ws.iter().any(|&w| !w.is_finite() || w <= 0.0) {
                return Err(EngineError::Invalid(
                    "interval_widths must have length tau with strictly positive finite values"
                        .into(),
                ));
            }
            Ok(ws.to_vec())
        }
    }
}

fn build_step_factors<'a>(
    raw: &[Vec<RawJointStepFactor<'a>>],
    cap: Option<&PooledCap<Vec<FactorCounts>>>,
    trim: Trim,
) -> Result<Vec<Vec<StepFactor<'a>>>> {
    let mut out = Vec::with_capacity(raw.len());
    for row in raw {
        let mut row_out = Vec::with_capacity(row.len());
        for (t, &rf) in row.iter().enumerate() {
            let sf = if trim.is_trimmed() {
                let c = cap.ok_or_else(|| EngineError::Invalid("missing final cap".into()))?;
                StepFactor::Capped(c.apply_at(t, rf)?)
            } else {
                StepFactor::Uncapped(rf)
            };
            row_out.push(sf);
        }
        out.push(row_out);
    }
    Ok(out)
}

impl SurvivalRunInput {
    pub fn run(self) -> Result<SurvivalRunReport> {
        self.run_with_options(&PipelineOptions::default())
    }

    pub fn run_with_options(self, _options: &PipelineOptions) -> Result<SurvivalRunReport> {
        let total_start = Instant::now();
        if self.schema_version != SURVIVAL_SCHEMA {
            return Err(EngineError::Invalid(
                "unsupported survival run input schema_version (expected 1)".into(),
            ));
        }
        let cohort = SurvivalCohort::new(self.cohort)?;
        let tau = cohort.occasions();
        let t_a = cohort.exposure_waves();
        let horizons = resolve_horizons(tau, self.config.horizons.as_deref())?;
        let max_h = *horizons.last().expect("nonempty horizons");
        let widths = resolve_widths(tau, self.config.interval_widths.as_deref())?;

        // Determine paired vs single-arm mode.
        let paired = match (&self.natural, &self.shift, &self.policy) {
            (Some(_), Some(_), None) => {
                if t_a == 0 {
                    return Err(EngineError::Invalid(
                        "paired survival contrasts require exposure_waves >= 1 (use single-arm mode for censoring-only survival)".into(),
                    ));
                }
                true
            }
            (None, None, _) => false,
            _ => {
                return Err(EngineError::Invalid(
                    "specify either (natural + shift) for paired survival or (policy / omitted for T_A = 0) for single-arm survival".into(),
                ))
            }
        };

        let mut cfg = self.config.fitting.clone();
        cfg.outcome_kind = OutcomeKind::Binary;
        if cfg.outer_folds < 2 || cfg.inner_folds < 2 {
            return Err(EngineError::Invalid(
                "outer_folds and inner_folds must be at least 2".into(),
            ));
        }
        if cfg.max_threads == 0 {
            return Err(EngineError::Invalid("max_threads must be positive".into()));
        }

        let effective_depth = match self.config.nesting_depth_limit {
            Some(d) => d.min(max_h.saturating_sub(1)),
            None => if max_h <= 3 { max_h.saturating_sub(1) } else { 1 },
        };

        let folds = cohort.assign_folds(cfg.outer_folds, cfg.root_seed)?;
        let sampling_unit = if cohort.baseline_rows().next().is_some_and(|r| r.cluster.is_some()) {
            SamplingUnit::Cluster
        } else {
            SamplingUnit::Participant
        };
        let weight_mechanism = cfg
            .weight_mechanism
            .unwrap_or(WeightMechanism::KnownBaselineRule);
        let retain_contributions = cfg.report_detail.is_full();
        let retain_unit_d = cfg.report_detail.keeps_eif();

        if paired {
            let p_nat = SurvivalPolicy::resolve(&cohort, self.natural.as_ref())?;
            let p_sh = SurvivalPolicy::resolve(&cohort, self.shift.as_ref())?;
            run_survival_core::<2>(
                &cohort,
                &folds,
                [p_nat, p_sh],
                ARMS_PAIRED,
                &horizons,
                &widths,
                effective_depth,
                self.config.monotone_projection,
                &cfg,
                sampling_unit,
                weight_mechanism,
                retain_contributions,
                retain_unit_d,
                total_start,
            )
        } else {
            let p_pol = SurvivalPolicy::resolve(&cohort, self.policy.as_ref())?;
            run_survival_core::<1>(
                &cohort,
                &folds,
                [p_pol],
                ARMS_SINGLE,
                &horizons,
                &widths,
                effective_depth,
                self.config.monotone_projection,
                &cfg,
                sampling_unit,
                weight_mechanism,
                retain_contributions,
                retain_unit_d,
                total_start,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_survival_core<const A: usize>(
    cohort: &SurvivalCohort,
    folds: &FoldAssignment<'_, SurvivalCohort>,
    policies: [SurvivalPolicy; A],
    arms: [&'static str; A],
    horizons: &[usize],
    widths: &[f64],
    effective_depth: usize,
    monotone_projection: bool,
    cfg: &PipelineConfig,
    sampling_unit: SamplingUnit,
    weight_mechanism: WeightMechanism,
    retain_contributions: bool,
    retain_unit_d: bool,
    total_start: Instant,
) -> Result<SurvivalRunReport> {
    let tau = cohort.occasions();
    let t_a = cohort.exposure_waves();
    let max_h = *horizons.last().expect("nonempty horizons");
    let fold_count = usize::from(cfg.outer_folds);
    let workers = cfg.max_threads.min(fold_count);
    let budget = Arc::new(ThreadBudget::new(cfg.max_threads));

    // Step 1: Fit stage-one laws ONCE per outer fold across 0..max_h, then run all requested horizons
    // inside each outer fold reusing those laws.
    let s1_start = Instant::now();
    let fold_outputs = map_ordered_budgeted(
        (0..cfg.outer_folds).collect(),
        workers,
        Some(budget.as_ref()),
        |f| {
            let part = folds.partition(f)?;
            let path = format!("outer/{f}");
            let threads = thread_budget(cfg.max_threads, workers, usize::from(f));
            let fit_opts = FitOptions {
                detail: cfg.report_detail,
                threads,
                budget: Some(Arc::clone(&budget)),
                cancel: None,
                recursive_targets: false,
            };
            let include_train = effective_depth == 0 && max_h > 1;
            let stage_one = fit_partition_stage_one(
                &part,
                cohort,
                &policies,
                max_h,
                &path,
                cfg,
                &fit_opts,
                include_train,
            )?;
            let s1_elapsed = s1_start.elapsed().as_secs_f64();
            let mut per_h_preds = Vec::with_capacity(horizons.len());
            let mut all_learning = stage_one.learning.clone();
            for &h in horizons {
                let h_depth = effective_depth.min(h.saturating_sub(1));
                let (hp, _) = run_horizon_chain(
                    &part,
                    cohort,
                    &policies,
                    arms,
                    h,
                    h_depth,
                    true,
                    &path,
                    &stage_one,
                    cfg,
                    &fit_opts,
                )?;
                all_learning.extend(hp.learning);
                per_h_preds.push((h, hp.predictions));
            }
            Ok::<_, EngineError>((stage_one.laws[1].clone(), per_h_preds, all_learning, s1_elapsed))
        },
    )?
    .into_iter()
    .collect::<Result<Vec<_>>>()?;

    let sdr_start = Instant::now();
    // Assemble held-out stage-one laws and held-out outcome predictions across outer folds.
    let mut held_out_laws: BTreeMap<String, Vec<Option<IntervalLaw>>> = BTreeMap::new();
    let mut per_h_held_out: BTreeMap<usize, PredMap<A>> =
        horizons.iter().map(|&h| (h, BTreeMap::new())).collect();
    let mut all_learning = Vec::new();
    let mut max_s1_secs = 0.0_f64;
    for (fold_laws, fold_h_preds, fold_learning, s1_sec) in fold_outputs {
        max_s1_secs = max_s1_secs.max(s1_sec);
        held_out_laws.extend(fold_laws);
        all_learning.extend(fold_learning);
        for (h, preds) in fold_h_preds {
            per_h_held_out.get_mut(&h).expect("horizon slot").extend(preds);
        }
    }

    // Audit degraded laws.
    let deg_exp = degraded_exposure_laws(&all_learning);
    let deg_nuis = degraded_nuisance_laws(&all_learning);
    if cfg.fail_on_degraded_exposure_law && !deg_exp.is_empty() {
        return Err(EngineError::DegradedExposureLaw {
            tasks: deg_exp.iter().map(|r| r.task.clone()).collect(),
            records: deg_exp,
        });
    }
    if cfg.fail_on_degraded_nuisance_law && !deg_nuis.is_empty() {
        return Err(EngineError::DegradedNuisanceLaw {
            tasks: deg_nuis.iter().map(|r| r.task.clone()).collect(),
            records: deg_nuis,
        });
    }

    let baseline_rows: Vec<_> = cohort.baseline_rows().collect();
    let final_scope = CapScope::FinalCohort;

    // Build raw held-out step factors ONCE up to max_h for every arm.
    let mut raw_full_vec: Vec<Vec<Vec<RawJointStepFactor<'_>>>> = Vec::with_capacity(A);
    for a in 0..A {
        raw_full_vec.push(build_raw_step_factors(
            &baseline_rows,
            &held_out_laws,
            &policies[a],
            arms[a],
            &final_scope,
            max_h,
            t_a,
        )?);
    }
    let raw_full: [Vec<Vec<RawJointStepFactor<'_>>>; A] =
        raw_full_vec.try_into().expect("exact arm count");

    // Support summary on the full max_h grid.
    let mut support = BTreeMap::new();
    let mut trim_binding_warning = false;
    for a in 0..A {
        let cap_full = if cfg.trim.is_trimmed() {
            PooledCap::fit_survival_with_trim(arms[a], final_scope.clone(), &raw_full[a], cfg.trim)?
        } else {
            None
        };
        let counts = build_support_counts(
            &baseline_rows,
            &held_out_laws,
            &raw_full[a],
            cap_full.as_ref(),
            cfg.trim,
            max_h,
        );
        if counts.iter().any(|c| c.above_cap > 0) {
            trim_binding_warning = true;
        }
        support.insert(arms[a].to_owned(), counts);
    }

    // Evaluate each requested horizon h using per-horizon final cap (exact for pooled_all /
    // pooled_positive, and identical to per-occasion caps for per_occasion_positive).
    let mut horizon_reports = Vec::with_capacity(horizons.len());
    let mut all_shifted_scores: Vec<Vec<f64>> = Vec::with_capacity(horizons.len());
    let mut all_natural_scores: Vec<Vec<f64>> = Vec::with_capacity(horizons.len());
    let mut raw_arm_curves: [Vec<f64>; A] = std::array::from_fn(|_| Vec::with_capacity(horizons.len()));
    let mut any_interval_unavailable = false;

    for &h in horizons {
        let preds_h = &per_h_held_out[&h];
        // Slice raw factors to 0..h and fit per-horizon final cap.
        let mut step_factors_h: Vec<Vec<Vec<StepFactor<'_>>>> = Vec::with_capacity(A);
        for a in 0..A {
            let raw_h: Vec<Vec<RawJointStepFactor<'_>>> =
                raw_full[a].iter().map(|r| r[..h].to_vec()).collect();
            let cap_h = if cfg.trim.is_trimmed() {
                PooledCap::fit_survival_with_trim(arms[a], final_scope.clone(), &raw_h, cfg.trim)?
            } else {
                None
            };
            if let Some(c) = &cap_h {
                let ths = c.thresholds_for_waves(h);
                if raw_h
                    .iter()
                    .any(|row| row.iter().enumerate().any(|(t, rf)| ths[t].is_some_and(|th| rf.value() > th)))
                {
                    trim_binding_warning = true;
                }
            }
            step_factors_h.push(build_step_factors(&raw_h, cap_h.as_ref(), cfg.trim)?);
        }

        if A == 2 {
            let mut participants = Vec::with_capacity(baseline_rows.len());
            for (i, row) in baseline_rows.iter().enumerate() {
                let row_preds = preds_h
                    .get(row.id)
                    .ok_or_else(|| EngineError::Invalid("missing held-out horizon predictions".into()))?;
                let mut m_nat_0 = Vec::with_capacity(h);
                let mut m_sh_0 = Vec::with_capacity(h);
                let mut m_nat_1 = Vec::with_capacity(h);
                let mut m_sh_1 = Vec::with_capacity(h);
                for slot in row_preds.iter().take(h) {
                    m_nat_0.push(slot[0].map(|p| p[0]));
                    m_sh_0.push(slot[0].map(|p| p[1]));
                    m_nat_1.push(slot[1].map(|p| p[0]));
                    m_sh_1.push(slot[1].map(|p| p[1]));
                }
                participants.push(SurvivalParticipant {
                    id: row.id,
                    cluster: row.cluster,
                    baseline_population_weight: row.weight,
                    at_risk: row.at_risk[..h].to_vec(),
                    completed: row.completed[..h].to_vec(),
                    event: row.event[..h].to_vec(),
                    competing: row.competing[..h].to_vec(),
                    natural: MultiWaveArmPredictions {
                        factors: step_factors_h[0][i].clone(),
                        m_natural: m_nat_0,
                        m_shifted: m_sh_0,
                    },
                    shifted: MultiWaveArmPredictions {
                        factors: step_factors_h[1][i].clone(),
                        m_natural: m_nat_1,
                        m_shifted: m_sh_1,
                    },
                });
            }
            let spec = Specification {
                shifted_arm: arms[1],
                natural_arm: arms[0],
                trim: cfg.trim,
                sampling_unit,
                weight_mechanism,
            };
            let res = evaluate_survival_paired(
                spec,
                &participants,
                cfg.inference,
                retain_contributions,
                retain_unit_d,
            )?;
            let ci = res.cumulative_incidence;
            if !ci.interval_unavailable_reasons.is_empty() {
                any_interval_unavailable = true;
            }
            raw_arm_curves[0].push(ci.natural.point);
            raw_arm_curves[1].push(ci.shifted.point);
            all_natural_scores.push(res.natural_ci_scores);
            all_shifted_scores.push(res.shifted_ci_scores);
            let oor = !(0.0..=1.0).contains(&ci.shifted.point)
                || !(0.0..=1.0).contains(&ci.natural.point);
            let shifted_ef = 1.0 - ci.shifted.point;
            let natural_ef = 1.0 - ci.natural.point;
            horizon_reports.push(SurvivalHorizonReport::Paired(Box::new(
                SurvivalHorizonPairedReport {
                    horizon: h,
                    shifted_ci: Estimate::from_sdr(ci.shifted),
                    natural_ci: Estimate::from_sdr(ci.natural),
                    contrast_ci: Estimate::from_sdr(ci.contrast),
                    shifted_event_free: shifted_ef,
                    natural_event_free: natural_ef,
                    contrast_event_free: shifted_ef - natural_ef,
                    risk_ratio_ci: ci.risk_ratio.expect("binary survival risk ratio"),
                    event_free_ratio: res.event_free_ratio,
                    projected_shifted_ci: None,
                    projected_natural_ci: None,
                    projected_shifted_event_free: None,
                    projected_natural_event_free: None,
                    estimate_out_of_range: oor,
                    interval_unavailable_reasons: ci
                        .interval_unavailable_reasons
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                },
            )));
        } else {
            let mut participants = Vec::with_capacity(baseline_rows.len());
            for (i, row) in baseline_rows.iter().enumerate() {
                let row_preds = preds_h
                    .get(row.id)
                    .ok_or_else(|| EngineError::Invalid("missing held-out horizon predictions".into()))?;
                let mut m_nat = Vec::with_capacity(h);
                let mut m_sh = Vec::with_capacity(h);
                for slot in row_preds.iter().take(h) {
                    m_nat.push(slot[0].map(|p| p[0]));
                    m_sh.push(slot[0].map(|p| p[1]));
                }
                participants.push(SurvivalSingleArmParticipant {
                    id: row.id,
                    cluster: row.cluster,
                    baseline_population_weight: row.weight,
                    at_risk: row.at_risk[..h].to_vec(),
                    completed: row.completed[..h].to_vec(),
                    event: row.event[..h].to_vec(),
                    competing: row.competing[..h].to_vec(),
                    policy: MultiWaveArmPredictions {
                        factors: step_factors_h[0][i].clone(),
                        m_natural: m_nat,
                        m_shifted: m_sh,
                    },
                });
            }
            let spec = SingleArmSpecification {
                arm: arms[0],
                trim: cfg.trim,
                sampling_unit,
                weight_mechanism,
            };
            let res = evaluate_survival_single_arm(
                spec,
                &participants,
                cfg.inference,
                retain_contributions,
                retain_unit_d,
            )?;
            let ci = res.cumulative_incidence;
            if !ci.interval_unavailable_reasons.is_empty() {
                any_interval_unavailable = true;
            }
            raw_arm_curves[0].push(ci.estimate.point);
            all_shifted_scores.push(res.policy_ci_scores);
            let oor = !(0.0..=1.0).contains(&ci.estimate.point);
            let ef = 1.0 - ci.estimate.point;
            horizon_reports.push(SurvivalHorizonReport::SingleArm(Box::new(
                SurvivalHorizonSingleArmReport {
                    horizon: h,
                    policy_ci: Estimate::from_sdr(ci.estimate),
                    policy_event_free: ef,
                    projected_policy_ci: None,
                    projected_policy_event_free: None,
                    estimate_out_of_range: oor,
                    interval_unavailable_reasons: ci
                        .interval_unavailable_reasons
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                },
            )));
        }
    }

    // Optional bounded monotone PAVA projection across requested horizons.
    let mut monotone_projection_applied = BTreeMap::new();
    if monotone_projection {
        let mut proj_curves: Vec<Vec<f64>> = Vec::with_capacity(A);
        for a in 0..A {
            let (proj, changed) = isotonic_pava_unit(&raw_arm_curves[a])?;
            monotone_projection_applied.insert(arms[a].to_owned(), changed);
            proj_curves.push(proj);
        }
        for (idx, hr) in horizon_reports.iter_mut().enumerate() {
            match hr {
                SurvivalHorizonReport::Paired(p) => {
                    let pn = proj_curves[0][idx];
                    let ps = proj_curves[1][idx];
                    p.projected_natural_ci = Some(pn);
                    p.projected_shifted_ci = Some(ps);
                    p.projected_natural_event_free = Some(1.0 - pn);
                    p.projected_shifted_event_free = Some(1.0 - ps);
                }
                SurvivalHorizonReport::SingleArm(s) => {
                    let pp = proj_curves[0][idx];
                    s.projected_policy_ci = Some(pp);
                    s.projected_policy_event_free = Some(1.0 - pp);
                }
            }
        }
    }

    // Contiguous right-endpoint RMTL (and RMST strictly when !has_competing).
    let is_contiguous = horizons.len() == tau && horizons.iter().enumerate().all(|(i, &h)| h == i + 1);
    let mut rmtl = None;
    let mut rmst = None;
    if is_contiguous {
        let units: Vec<SurvivalBaselineUnit<'_>> = baseline_rows
            .iter()
            .map(|r| SurvivalBaselineUnit {
                id: r.id,
                cluster: r.cluster,
                baseline_population_weight: r.weight,
            })
            .collect();
        let n = units.len();
        let total_width: f64 = widths.iter().sum();
        if A == 2 {
            let mut rmtl_sh = vec![0.0; n];
            let mut rmtl_nat = vec![0.0; n];
            for (h_idx, &w_h) in widths.iter().enumerate() {
                for i in 0..n {
                    rmtl_sh[i] += w_h * all_shifted_scores[h_idx][i];
                    rmtl_nat[i] += w_h * all_natural_scores[h_idx][i];
                }
            }
            let spec = Specification {
                shifted_arm: arms[1],
                natural_arm: arms[0],
                trim: cfg.trim,
                sampling_unit,
                weight_mechanism,
            };
            let rmtl_est = evaluate_linear_paired(
                spec,
                &units,
                &rmtl_sh,
                &rmtl_nat,
                cfg.inference,
                retain_contributions,
                retain_unit_d,
            )?;
            rmtl = Some(SurvivalLinearSummary::Paired {
                convention: "discrete_right_endpoint".into(),
                shifted: Box::new(Estimate::from_sdr(rmtl_est.shifted)),
                natural: Box::new(Estimate::from_sdr(rmtl_est.natural)),
                contrast: Box::new(Estimate::from_sdr(rmtl_est.contrast)),
                interval_unavailable_reasons: rmtl_est
                    .interval_unavailable_reasons
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
            });
            if !cohort.has_competing() {
                let rmst_sh: Vec<f64> = rmtl_sh.iter().map(|&v| total_width - v).collect();
                let rmst_nat: Vec<f64> = rmtl_nat.iter().map(|&v| total_width - v).collect();
                let rmst_est = evaluate_linear_paired(
                    spec,
                    &units,
                    &rmst_sh,
                    &rmst_nat,
                    cfg.inference,
                    retain_contributions,
                    retain_unit_d,
                )?;
                rmst = Some(SurvivalLinearSummary::Paired {
                    convention: "discrete_right_endpoint".into(),
                    shifted: Box::new(Estimate::from_sdr(rmst_est.shifted)),
                    natural: Box::new(Estimate::from_sdr(rmst_est.natural)),
                    contrast: Box::new(Estimate::from_sdr(rmst_est.contrast)),
                    interval_unavailable_reasons: rmst_est
                        .interval_unavailable_reasons
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                });
            }
        } else {
            let mut rmtl_pol = vec![0.0; n];
            for (h_idx, &w_h) in widths.iter().enumerate() {
                for i in 0..n {
                    rmtl_pol[i] += w_h * all_shifted_scores[h_idx][i];
                }
            }
            let spec = SingleArmSpecification {
                arm: arms[0],
                trim: cfg.trim,
                sampling_unit,
                weight_mechanism,
            };
            let rmtl_est = evaluate_linear_single_arm(
                spec,
                &units,
                &rmtl_pol,
                cfg.inference,
                retain_contributions,
                retain_unit_d,
            )?;
            rmtl = Some(SurvivalLinearSummary::SingleArm {
                convention: "discrete_right_endpoint".into(),
                policy: Box::new(Estimate::from_sdr(rmtl_est.estimate)),
                interval_unavailable_reasons: rmtl_est
                    .interval_unavailable_reasons
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
            });
            if !cohort.has_competing() {
                let rmst_pol: Vec<f64> = rmtl_pol.iter().map(|&v| total_width - v).collect();
                let rmst_est = evaluate_linear_single_arm(
                    spec,
                    &units,
                    &rmst_pol,
                    cfg.inference,
                    retain_contributions,
                    retain_unit_d,
                )?;
                rmst = Some(SurvivalLinearSummary::SingleArm {
                    convention: "discrete_right_endpoint".into(),
                    policy: Box::new(Estimate::from_sdr(rmst_est.estimate)),
                    interval_unavailable_reasons: rmst_est
                        .interval_unavailable_reasons
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                });
            }
        }
    }

    let regularisation_status = cfg.trim.status();
    let regularisation_note = regularisation_status.note().map(str::to_owned);
    let interval_status = if any_interval_unavailable {
        Some("unavailable".to_owned())
    } else if cfg.trim.is_trimmed() {
        Some("trimmed_approximate_wald".to_owned())
    } else {
        Some("asymptotic_wald".to_owned())
    };
    let outer_membership: BTreeMap<String, u16> = if cfg.report_detail.is_full() {
        folds
            .membership()
            .map(|(k, v)| (k.to_owned(), v))
            .collect()
    } else {
        BTreeMap::new()
    };
    let independent_units = match sampling_unit {
        SamplingUnit::Participant => baseline_rows.len(),
        SamplingUnit::Cluster => baseline_rows
            .iter()
            .filter_map(|r| r.cluster)
            .collect::<BTreeSet<_>>()
            .len(),
    };
    let timings = cfg.record_timings.then(|| SurvivalTimings {
        stage_one_laws_seconds: max_s1_secs,
        backward_sdr_seconds: sdr_start.elapsed().as_secs_f64(),
        total_seconds: total_start.elapsed().as_secs_f64(),
    });

    Ok(SurvivalRunReport {
        schema_version: SURVIVAL_SCHEMA,
        estimation_mode: if A == 2 {
            "survival_paired".into()
        } else {
            "survival_single_arm".into()
        },
        status: "completed".into(),
        engine_version: env!("CARGO_PKG_VERSION").into(),
        occasions: tau,
        exposure_waves: t_a,
        has_competing: cohort.has_competing(),
        horizons: horizons.to_vec(),
        interval_widths: widths.to_vec(),
        regularisation_status,
        regularisation_note,
        cohort_digest: cohort.content_digest(),
        domain: cohort.exposure_domain().to_vec(),
        sampling_unit,
        independent_units,
        fold_digest: ordered_digest(&folds.membership().collect::<BTreeMap<_, _>>()),
        outer_membership,
        effective_nesting_depth: effective_depth,
        monotone_projection_requested: monotone_projection,
        monotone_projection_applied,
        trim_binding_warning,
        interval_status,
        degraded_exposure_laws: deg_exp,
        degraded_nuisance_laws: deg_nuis,
        support,
        horizon_results: horizon_reports,
        rmtl,
        rmst,
        timings,
    })
}
