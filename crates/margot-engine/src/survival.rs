//! Discrete-time survival and competing-risks LMTP SDR engine.
//! Fits raw stage-one exposure and observation laws once per occasion and partition
//! (both outer and nested inner folds), then runs backward SDR across requested horizons
//! with strict outer/nested isolation.
use crate::ensemble::{
    degraded_exposure_laws, degraded_nuisance_laws, fit_with, map_ordered_with_worker_shares,
    DegradedExposureLaw, Ensemble, FitOptions, LearningRecord, Prepare, ThreadBudget, Views,
};
use crate::pipeline::{
    ensemble_spec, predict, predict_continuous_shift, PipelineConfig,
};
use crate::{EngineError, Estimate, MultiWavePolicyImages, Result, RiskRatioEstimate};
use margot_core::{
    encoding::ordered_digest, InferenceRequest, OutcomeKind, RegularisationStatus, SamplingUnit,
    Trim, TrimScope, WeightMechanism,
};
use margot_data::*;
use margot_learners::ResponseKind;
use margot_sdr::{
    backward_step, evaluate_linear_paired_with_scores, evaluate_linear_single_arm_with_scores,
    evaluate_survival_paired_with_scores, evaluate_survival_single_arm_with_scores,
    isotonic_pava_unit, MultiWaveArmPredictions, SingleArmSpecification, Specification, StepFactor,
    SurvivalBaselineUnit, SurvivalParticipant, SurvivalSingleArmParticipant,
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
type HorizonTargets<const A: usize> = Vec<[ArmTargets<A>; 2]>;
type PredMap<const A: usize> = BTreeMap<String, Vec<[Option<[f64; 2]>; A]>>;

#[derive(Clone, Debug)]
pub struct SurvivalRunConfig {
    /// 1-based requested horizons in `1..=tau`. Defaults to `1..=tau` when omitted.
    pub horizons: Option<Vec<usize>>,
    /// Positive interval widths for contiguous right-endpoint RMTL/RMST (default 1.0 per interval).
    pub interval_widths: Option<Vec<f64>>,
    /// Compute bounded monotone PAVA projection alongside raw SDR horizon curves.
    pub monotone_projection: bool,
    pub nesting_depth_limit: Option<usize>,
    pub fitting: PipelineConfig,
}

impl Serialize for SurvivalRunConfig {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::Error;
        let serde_json::Value::Object(mut map) =
            serde_json::to_value(&self.fitting).map_err(S::Error::custom)?
        else {
            return Err(S::Error::custom("expected pipeline config object"));
        };
        // Always emit trim_scope explicitly when trim < 1 so pooled_all round-trips losslessly.
        if self.fitting.trim.is_trimmed() {
            map.insert(
                "trim_scope".into(),
                serde_json::to_value(self.fitting.trim.scope()).map_err(S::Error::custom)?,
            );
        }
        if let Some(h) = &self.horizons {
            map.insert("horizons".into(), serde_json::to_value(h).map_err(S::Error::custom)?);
        }
        if let Some(w) = &self.interval_widths {
            map.insert(
                "interval_widths".into(),
                serde_json::to_value(w).map_err(S::Error::custom)?,
            );
        }
        map.insert("monotone_projection".into(), self.monotone_projection.into());
        if let Some(d) = self.nesting_depth_limit {
            map.insert("nesting_depth_limit".into(), d.into());
        }
        map.serialize(s)
    }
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
        let has_explicit_trim_rule = matches!(config.get("trim_scope"), Some(v) if !v.is_null())
            || matches!(config.get("profile"), Some(v) if !v.is_null());
        let mut fitting =
            PipelineConfig::deserialize(Value::Object(config)).map_err(D::Error::custom)?;
        // Survival default trimming scope is PerOccasionPositive when trim < 1 and neither
        // trim_scope nor legacy profile was supplied.
        if !has_explicit_trim_rule && fitting.trim.is_trimmed() {
            fitting.trim = Trim::with_scope(fitting.trim.value(), TrimScope::PerOccasionPositive)
                .map_err(D::Error::custom)?;
        }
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cap_thresholds: BTreeMap<String, Vec<Option<f64>>>,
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cap_thresholds: BTreeMap<String, Vec<Option<f64>>>,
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
    pub trim: f64,
    pub trim_scope: TrimScope,
    pub outer_folds: u16,
    pub inner_folds: u16,
    pub root_seed: u64,
    pub regularisation_status: RegularisationStatus,
    pub regularisation_note: Option<String>,
    pub cohort_digest: String,
    pub domain: Vec<i32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub policy_descriptions: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_is_natural: Option<bool>,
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
            cont.check_singular()?;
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

    fn is_all_identity(&self, t_a: usize) -> bool {
        (0..t_a).all(|t| self.is_identity_at(t))
    }

    fn describe(&self, t_a: usize) -> String {
        if self.is_all_identity(t_a) {
            return "natural".to_owned();
        }
        match self {
            Self::None => "natural".to_owned(),
            Self::Discrete(ks) => serde_json::to_string(&PolicyInput::resolved(ks))
                .unwrap_or_else(|_| format!("discrete_policy({}_waves)", ks.len())),
            Self::Continuous(c) => serde_json::to_string(&c.to_report())
                .unwrap_or_else(|_| "continuous_shift".to_owned()),
        }
    }
}

#[derive(Clone)]
struct IntervalLaw {
    g: Vec<f64>,
    q: f64,
}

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

struct PartitionStageOne {
    laws: [BTreeMap<String, Vec<Option<IntervalLaw>>>; 2],
    learning: Vec<LearningRecord>,
}

/// Recursive cache of nested child splits and their stage-one laws, shared across all horizons
/// inside one outer fold so stage-one laws are fitted once per (partition, occasion) rather than
/// once per horizon.
struct SharedNestedTree<'a> {
    stage_one: PartitionStageOne,
    children: Option<(FoldAssignment<'a, SurvivalCohort>, Vec<SharedNestedTree<'a>>)>,
}

#[allow(clippy::too_many_arguments)]
fn build_nested_tree<'a, const A: usize>(
    part: &SurvivalPartition<'a>,
    cohort: &'a SurvivalCohort,
    policies: &[SurvivalPolicy; A],
    max_h: usize,
    depth: usize,
    outer: bool,
    min_t: usize,
    path: &str,
    config: &PipelineConfig,
    options: &FitOptions,
) -> Result<SharedNestedTree<'a>> {
    let include_train = !outer || (depth == 0 && max_h > 1);
    let independent_occ_caps = !config.trim.is_trimmed() || config.trim.scope().is_per_occasion();
    let start_t = if !outer && independent_occ_caps { min_t } else { 0 };
    let stage_one = fit_partition_stage_one(
        part,
        cohort,
        policies,
        start_t,
        max_h,
        path,
        config,
        options,
        include_train,
    )?;
    let children = if depth > 0 && max_h > 1 {
        let splits = part.nested_folds(config.inner_folds, config.root_seed, path)?;
        let mut child_trees = Vec::with_capacity(usize::from(config.inner_folds));
        for f in 0..config.inner_folds {
            let child_part = splits.partition(f)?;
            let child_path = format!("{path}/inner/{f}");
            child_trees.push(build_nested_tree(
                &child_part,
                cohort,
                policies,
                max_h,
                depth - 1,
                false,
                min_t + usize::from(outer),
                &child_path,
                config,
                options,
            )?);
        }
        Some((splits, child_trees))
    } else {
        None
    };
    Ok(SharedNestedTree {
        stage_one,
        children,
    })
}

fn collect_tree_learning(tree: &SharedNestedTree<'_>, out: &mut Vec<LearningRecord>) {
    out.extend(tree.stage_one.learning.iter().cloned());
    if let Some((_, children)) = &tree.children {
        for c in children {
            collect_tree_learning(c, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_partition_stage_one<const A: usize>(
    part: &SurvivalPartition<'_>,
    cohort: &SurvivalCohort,
    policies: &[SurvivalPolicy; A],
    start_t: usize,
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

    for t in start_t..max_h {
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

        let skip_g = t >= t_a
            || ((cohort.is_continuous() || config.skip_identity_exposure_laws)
                && policies.iter().all(|p| p.is_identity_at(t)));
        let mut g_preds: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
        if !skip_g {
            if cohort.is_continuous() {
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
                let shifted = distinct_shifts
                    .first()
                    .copied()
                    .ok_or_else(|| EngineError::Invalid("missing shifted exposure values".into()))?;
                let kind = ResponseKind::Binary;
                let spec = ensemble_spec(config, &kind, &config.exposure);
                let task = format!("{path}/g{}", t + 1);
                let (model, rec) =
                    fit_with(part, spec, &task, &task, options.clone(), &mut |p, _, score| {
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
                let (model, rec) =
                    fit_with(part, spec, &task, &task, options.clone(), &mut |p, _, score| {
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
            let spec = ensemble_spec(config, &kind, &config.observation);
            let task = format!("{path}/q{}", t + 1);
            let (model, rec) =
                fit_with(part, spec, &task, &task, options.clone(), &mut |p, _, score| {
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

#[allow(clippy::too_many_arguments)]
fn build_raw_step_factors<'a>(
    rows: &[SurvivalRow<'_>],
    laws: &BTreeMap<String, Vec<Option<IntervalLaw>>>,
    policy: &SurvivalPolicy,
    arm: &'a str,
    scope: &'a CapScope,
    start_t: usize,
    horizon: usize,
    t_a: usize,
) -> Result<Vec<Vec<RawJointStepFactor<'a>>>> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let row_laws = laws
            .get(row.id)
            .ok_or_else(|| EngineError::Invalid("missing participant stage-one laws".into()))?;
        let mut factors = Vec::with_capacity(horizon.saturating_sub(start_t));
        for t in start_t..horizon {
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
                        let p = *law.g.first().ok_or_else(|| {
                            EngineError::Invalid("missing continuous classifier prob".into())
                        })?;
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

fn apply_cap_to_rows<'a>(
    raw: &[Vec<RawJointStepFactor<'a>>],
    cap: Option<&PooledCap<Vec<FactorCounts>>>,
) -> Result<Vec<Vec<f64>>> {
    let mut numeric = Vec::with_capacity(raw.len());
    for row_factors in raw {
        let mut vals = Vec::with_capacity(row_factors.len());
        for (t, &rf) in row_factors.iter().enumerate() {
            vals.push(match cap {
                Some(c) => c.apply_at(t, rf)?.value(),
                None => rf.value(),
            });
        }
        numeric.push(vals);
    }
    Ok(numeric)
}

fn apply_step_caps<'a>(
    raw: &[Vec<RawJointStepFactor<'a>>],
    arm: &str,
    scope: &CapScope,
    trim: Trim,
    allow_initial_unreached: bool,
) -> Result<CapResult> {
    let cap = if trim.is_trimmed() {
        PooledCap::fit_survival_with_trim(arm, scope.clone(), raw, trim, allow_initial_unreached)?
    } else {
        None
    };
    let numeric = apply_cap_to_rows(raw, cap.as_ref())?;
    Ok((cap, numeric))
}

#[allow(clippy::too_many_arguments)]
fn fit_outcome_interval<'a>(
    part: &SurvivalPartition<'a>,
    t: usize,
    targets: Option<&BTreeMap<String, f64>>,
    path: &str,
    task: &str,
    config: &PipelineConfig,
    options: &FitOptions,
    nested: Option<&mut Prepare<'_, 'a, SurvivalCohort>>,
) -> Result<(OutcomeModel, Option<LearningRecord>)> {
    let horizon_terminal = targets.is_none();
    let train_view =
        part.training_view(Side::Training, Role::Outcome(t), targets, horizon_terminal)?;
    let resp = train_view.response();
    if let Some(&first) = resp.first() {
        if resp.iter().all(|&y| y == first) {
            return Ok((OutcomeModel::Constant(first), None));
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
    let (model, rec) = if let Some(prepare) = nested {
        // share the split and random stream across arms, retaining distinct audit labels
        let stream = task.rsplit_once('/').expect("arm-specific outcome task").0;
        let (model, mut rec) = fit_with(part, spec, path, stream, options.clone(), prepare)?;
        rec.task = task.to_owned();
        (model, rec)
    } else {
        fit_with(
            part,
            spec,
            task,
            task,
            options.clone(),
            &mut |p, _, score| {
                Ok(Views {
                    train: p.training_view(Side::Training, Role::Outcome(t), None, true)?,
                    score: score
                        .then(|| p.scoring_view(Role::Outcome(t), None, true))
                        .transpose()?,
                })
            },
        )?
    };
    Ok((OutcomeModel::Fitted(model), Some(rec)))
}

struct HorizonFoldPreds<const A: usize> {
    predictions: PredMap<A>,
    learning: Vec<LearningRecord>,
}

/// Construct backward SDR predictions for a single horizon `h` on `part` using the shared
/// nested stage-one tree. Inner child calls (`!outer`) start at `min_t = 1` (skipping unused
/// `t = 0` regressions because parents only consume downstream `t >= 1` targets).
#[allow(clippy::too_many_arguments)]
fn run_horizon_chain<'a, const A: usize>(
    part: &SurvivalPartition<'a>,
    cohort: &'a SurvivalCohort,
    policies: &[SurvivalPolicy; A],
    arms: [&str; A],
    horizon: usize,
    depth: usize,
    outer: bool,
    min_t: usize,
    path: &str,
    tree: &SharedNestedTree<'_>,
    config: &PipelineConfig,
    options: &FitOptions,
) -> Result<(HorizonFoldPreds<A>, HorizonTargets<A>)> {
    let t_a = cohort.exposure_waves();
    let rows = SIDES.map(|s| part.baseline_rows(s).collect::<Vec<_>>());
    let need_train = depth == 0 && (!outer || horizon > 1);

    let train_scope = CapScope::Training(format!("{path}/h{horizon}"));
    let independent_occ_caps = !config.trim.is_trimmed() || config.trim.scope().is_per_occasion();
    let cap_start_t = if !outer && independent_occ_caps {
        min_t
    } else {
        0
    };
    let mut step_nums: [[Vec<Vec<f64>>; A]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    if (need_train || !outer) && cap_start_t < horizon {
        for a in 0..A {
            let raw_train = build_raw_step_factors(
                &rows[0],
                &tree.stage_one.laws[0],
                &policies[a],
                arms[a],
                &train_scope,
                cap_start_t,
                horizon,
                t_a,
            )?;
            let (train_cap, train_vals) = apply_step_caps(
                &raw_train,
                arms[a],
                &train_scope,
                config.trim,
                cap_start_t > 0,
            )?;
            step_nums[0][a] = train_vals;
            if !outer {
                let raw_val = build_raw_step_factors(
                    &rows[1],
                    &tree.stage_one.laws[1],
                    &policies[a],
                    arms[a],
                    &train_scope,
                    cap_start_t,
                    horizon,
                    t_a,
                )?;
                step_nums[1][a] = apply_cap_to_rows(&raw_val, train_cap.as_ref())?;
            }
        }
    }

    let mut learning = Vec::new();
    // each candidate needs targets from its own split. only the final refit
    // uses the pooled out-of-fold targets from every child.
    let child_start = min_t + usize::from(outer);
    let mut children = BTreeMap::new();
    let mut child_valid_targets: Vec<ArmTargets<A>> = (0..horizon)
        .map(|_| std::array::from_fn(|_| BTreeMap::new()))
        .collect();
    if depth > 0 && horizon > 1 {
        let (splits, child_trees) = tree
            .children
            .as_ref()
            .ok_or_else(|| EngineError::Invalid("missing shared nested child tree".into()))?;
        for (f, child_tree) in child_trees.iter().enumerate() {
            let child_part = splits.partition(f as u16)?;
            let child_path = format!("{path}/inner/{f}");
            let (child_preds, child_targets) = run_horizon_chain(
                &child_part,
                cohort,
                policies,
                arms,
                horizon,
                depth - 1,
                false,
                child_start,
                &child_path,
                child_tree,
                config,
                options,
            )?;
            learning.extend(child_preds.learning);
            for t in child_start..horizon {
                for a in 0..A {
                    for (id, val) in &child_targets[t][1][a] {
                        child_valid_targets[t][a].insert(id.clone(), *val);
                    }
                }
            }
            children.insert(child_path, child_targets);
        }
    }

    let mut targets: HorizonTargets<A> = (0..horizon)
        .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| BTreeMap::new())))
        .collect();
    let mut predictions: PredMap<A> = if outer {
        rows[1]
            .iter()
            .map(|r| (r.id.to_owned(), vec![[None; A]; horizon]))
            .collect()
    } else {
        BTreeMap::new()
    };

    for t in (min_t..horizon).rev() {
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

        let include_train_pred = need_train && (!outer || t > min_t);
        if t < t_a {
            for (arm, policy) in arms.iter().zip(policies) {
                let SurvivalPolicy::Discrete(kernels) = policy else {
                    continue;
                };
                if let Some(level) = crate::multi_wave::unsupported_destination(
                    &rows,
                    &kernels[t],
                    include_train_pred,
                    |row| row.exposure[t],
                    |row| row.completed[t],
                )? {
                    return Err(EngineError::Invalid(format!(
                        "{path}/h{horizon}/{arm}: policy-demanded level unseen in outcome training fold at interval {} (level {level})",
                        t + 1
                    )));
                }
            }
        }
        let mut arm_models: Vec<OutcomeModel> = Vec::with_capacity(if terminal { 1 } else { A });
        if terminal {
            let task = format!("{path}/h{horizon}/m{}", t + 1);
            let (model, rec) =
                fit_outcome_interval(part, t, None, path, &task, config, options, None)?;
            if let Some(r) = rec {
                learning.push(r);
            }
            arm_models.push(model);
        } else {
            for a in 0..A {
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
                let mut prepare = |p: &SurvivalPartition<'a>, key: &str, score: bool| {
                    let (train, valid) = if !score || depth == 0 {
                        (&psi_train, &psi_train)
                    } else {
                        if !children.contains_key(key) {
                            let (owner, _) = key
                                .rsplit_once("/penalty/")
                                .ok_or(DataError("unknown survival target split"))?;
                            let remaining = if owner == path {
                                depth - 1
                            } else if children.contains_key(owner) {
                                depth.saturating_sub(2)
                            } else {
                                return Err(DataError("missing survival candidate split").into());
                            };
                            // a penalty split supplies only downstream targets, even in inner folds
                            let sub_tree = build_nested_tree(
                                p,
                                cohort,
                                policies,
                                horizon,
                                remaining,
                                false,
                                min_t + 1,
                                key,
                                config,
                                options,
                            )?;
                            collect_tree_learning(&sub_tree, &mut learning);
                            let (out, suffix) = run_horizon_chain(
                                p,
                                cohort,
                                policies,
                                arms,
                                horizon,
                                remaining,
                                false,
                                min_t + 1,
                                key,
                                &sub_tree,
                                config,
                                options,
                            )?;
                            learning.extend(out.learning);
                            children.insert(key.to_owned(), suffix);
                        }
                        let pair = &children[key][t + 1];
                        (&pair[0][a], &pair[1][a])
                    };
                    Ok(Views {
                        train: p.training_view(
                            Side::Training,
                            Role::Outcome(t),
                            Some(train),
                            false,
                        )?,
                        score: score
                            .then(|| p.scoring_view(Role::Outcome(t), Some(valid), false))
                            .transpose()?,
                    })
                };
                let (model, rec) = fit_outcome_interval(
                    part,
                    t,
                    Some(&psi_train),
                    path,
                    &task,
                    config,
                    &FitOptions {
                        recursive_targets: depth > 0,
                        ..options.clone()
                    },
                    Some(&mut prepare),
                )?;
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
                let model = if terminal {
                    &arm_models[0]
                } else {
                    &arm_models[a]
                };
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
                            step_nums[s][a][i][t - cap_start_t],
                            psi_next,
                            Some(nat),
                        )?;
                        targets[t][s][a].insert(row.id.to_owned(), val);
                    }
                }
            }
        }
    }

    if !outer {
        for t in min_t..horizon {
            if depth > 0 {
                std::mem::swap(&mut targets[t][0], &mut child_valid_targets[t]);
            }
            // a completed event in the preceding interval fixes its response
            // even though the person is no longer at risk at this interval
            for (side, group) in rows.iter().enumerate() {
                for row in group {
                    if row.event[t - 1] == 1 || row.competing[t - 1] == 1 {
                        for arm in &mut targets[t][side] {
                            arm.insert(row.id.to_owned(), f64::from(row.event[t - 1]));
                        }
                    }
                }
            }
        }
    }
    Ok((
        HorizonFoldPreds {
            predictions,
            learning,
        },
        targets,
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
                    c.min_observation_prob =
                        Some(c.min_observation_prob.map_or(law.q, |cur| cur.min(law.q)));
                }
            }
            let v = raw[i][t].value();
            if v > c.max_raw_factor {
                c.max_raw_factor = v;
            }
            if row.completed[t] {
                if v == 0.0 {
                    c.policy_zero += 1;
                } else {
                    c.positive += 1;
                    if thresholds[t].is_some_and(|th| v > th) {
                        c.above_cap += 1;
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
    horizon: usize,
) -> Result<Vec<Vec<StepFactor<'a>>>> {
    let mut out = Vec::with_capacity(raw.len());
    for row in raw {
        let mut row_out = Vec::with_capacity(horizon);
        for (t, &rf) in row.iter().take(horizon).enumerate() {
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

/// Reflect an RMTL estimate onto RMST via exact affine duality (`total_width - x` for levels,
/// `-x` for differences), preserving variance and SE identically with negated influence scores.
fn reflect_estimate(est: &Estimate, offset: Option<f64>) -> Estimate {
    let (point, ci) = match offset {
        Some(c) => (
            c - est.point,
            est.confidence_interval.map(|[lo, hi]| [c - hi, c - lo]),
        ),
        None => (
            -est.point,
            est.confidence_interval.map(|[lo, hi]| [-hi, -lo]),
        ),
    };
    Estimate {
        point,
        variance: est.variance,
        standard_error: est.standard_error,
        confidence_interval: ci,
        diagnostics: est.diagnostics.clone(),
        augmented_outcome: est
            .augmented_outcome
            .iter()
            .map(|(k, &v)| (k.clone(), offset.map_or(-v, |c| c - v)))
            .collect(),
        participant_d: est
            .participant_d
            .iter()
            .map(|(k, &v)| (k.clone(), -v))
            .collect(),
        unit_u: est.unit_u.iter().map(|(k, &v)| (k.clone(), -v)).collect(),
        unit_d: est.unit_d.iter().map(|(k, &v)| (k.clone(), -v)).collect(),
    }
}

fn reflect_rmtl_to_rmst(rmtl: &SurvivalLinearSummary, total_width: f64) -> SurvivalLinearSummary {
    match rmtl {
        SurvivalLinearSummary::Paired {
            convention,
            shifted,
            natural,
            contrast,
            interval_unavailable_reasons,
        } => SurvivalLinearSummary::Paired {
            convention: convention.clone(),
            shifted: Box::new(reflect_estimate(shifted, Some(total_width))),
            natural: Box::new(reflect_estimate(natural, Some(total_width))),
            contrast: Box::new(reflect_estimate(contrast, None)),
            interval_unavailable_reasons: interval_unavailable_reasons.clone(),
        },
        SurvivalLinearSummary::SingleArm {
            convention,
            policy,
            interval_unavailable_reasons,
        } => SurvivalLinearSummary::SingleArm {
            convention: convention.clone(),
            policy: Box::new(reflect_estimate(policy, Some(total_width))),
            interval_unavailable_reasons: interval_unavailable_reasons.clone(),
        },
    }
}

impl SurvivalRunInput {
    pub fn run(self) -> Result<SurvivalRunReport> {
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
        let library = if cfg.stage_one.is_empty() {
            &cfg.terminal
        } else {
            &cfg.stage_one
        };
        let planned_nodes = if library.iter().any(|c| c.uses_penalty_cv() || c.uses_auto_hal_path()) {
            crate::multi_wave::target_chain_count(cfg.inner_folds, library, effective_depth)
        } else {
            usize::from(cfg.inner_folds)
                .checked_pow(effective_depth as u32)
                .unwrap_or(usize::MAX)
        };
        if planned_nodes > 4096 {
            return Err(EngineError::Invalid(format!(
                "requested survival nesting depth {effective_depth} with inner_folds = {} exceeds maximum nested tree budget (4096 partitions per outer fold); lower nesting_depth_limit",
                cfg.inner_folds
            )));
        }

        let folds = cohort.assign_folds(cfg.outer_folds, cfg.root_seed)?;
        let sampling_unit = if cohort.baseline_rows().next().is_some_and(|r| r.cluster.is_some()) {
            SamplingUnit::Cluster
        } else {
            SamplingUnit::Participant
        };
        if cfg.observation_r3.is_some() {
            return Err(EngineError::Invalid(
                "observation_r3 is unsupported for survival runs; configure observation uniformly across intervals".into(),
            ));
        }
        // Fail closed on omitted weight_mechanism unless weights are identically 1.0 (unweighted).
        let all_unit_weights = cohort
            .baseline_rows()
            .all(|r| (r.weight - 1.0).abs() == 0.0);
        let weight_mechanism = cfg.weight_mechanism.unwrap_or(if all_unit_weights {
            WeightMechanism::KnownBaselineRule
        } else {
            WeightMechanism::Unknown
        });
        if cfg.inference == InferenceRequest::IntervalRequired
            && weight_mechanism != WeightMechanism::KnownBaselineRule
        {
            return Err(EngineError::Invalid(
                "required causal interval unavailable: supply weight_mechanism = \"known_baseline_rule\" for non-unit baseline weights or set inference = \"point_allowed\"".into(),
            ));
        }
        let retain_audit = cfg.report_detail.is_full();
        let retain_scores = cfg.report_detail.keeps_scores();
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
                retain_audit,
                retain_scores,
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
                retain_audit,
                retain_scores,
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
    retain_audit: bool,
    retain_scores: bool,
    retain_unit_d: bool,
    total_start: Instant,
) -> Result<SurvivalRunReport> {
    let tau = cohort.occasions();
    let t_a = cohort.exposure_waves();
    let max_h = *horizons.last().expect("nonempty horizons");
    let fold_count = usize::from(cfg.outer_folds);
    let workers = cfg.max_threads.min(fold_count).max(1);
    let budget = (cfg.max_threads > 1).then(|| Arc::new(ThreadBudget::new(0)));

    // Fit outer + nested inner stage-one laws ONCE per outer fold, then run all requested horizons.
    let run_fold = |f: u16, threads: usize, fold_budget: Option<Arc<ThreadBudget>>| {
        let part = folds.partition(f)?;
        let path = format!("outer/{f}");
        let fit_opts = FitOptions {
            detail: cfg.report_detail,
            threads,
            outer_workers: workers,
            budget: fold_budget,
            cancel: None,
            recursive_targets: false,
        };
        let t_s1 = Instant::now();
        let tree = build_nested_tree(
            &part,
            cohort,
            &policies,
            max_h,
            effective_depth,
            true,
            0,
            &path,
            cfg,
            &fit_opts,
        )?;
        let s1_secs = t_s1.elapsed().as_secs_f64();

        let t_sdr = Instant::now();
        let mut per_h_preds = Vec::with_capacity(horizons.len());
        let mut all_learning = Vec::new();
        collect_tree_learning(&tree, &mut all_learning);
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
                0,
                &path,
                &tree,
                cfg,
                &fit_opts,
            )?;
            all_learning.extend(hp.learning);
            per_h_preds.push((h, hp.predictions));
        }
        let sdr_secs = t_sdr.elapsed().as_secs_f64();
        Ok::<_, EngineError>((
            tree.stage_one.laws[1].clone(),
            per_h_preds,
            all_learning,
            s1_secs,
            sdr_secs,
        ))
    };
    let fold_outputs = if let Some(budget) = budget.as_ref() {
        map_ordered_with_worker_shares(
            (0..cfg.outer_folds).collect(),
            cfg.max_threads,
            budget,
            |f, worker_share| run_fold(f, worker_share, Some(Arc::clone(budget))),
        )?
    } else {
        (0..cfg.outer_folds)
            .map(|f| run_fold(f, 1, None))
            .collect()
    }
    .into_iter()
    .collect::<Result<Vec<_>>>()?;

    let mut held_out_laws: BTreeMap<String, Vec<Option<IntervalLaw>>> = BTreeMap::new();
    let mut per_h_held_out: BTreeMap<usize, PredMap<A>> =
        horizons.iter().map(|&h| (h, BTreeMap::new())).collect();
    let mut all_learning = Vec::new();
    let mut s1_total_secs = 0.0_f64;
    let mut sdr_total_secs = 0.0_f64;
    for (fold_laws, fold_h_preds, fold_learning, s1_s, sdr_s) in fold_outputs {
        s1_total_secs += s1_s;
        sdr_total_secs += sdr_s;
        held_out_laws.extend(fold_laws);
        all_learning.extend(fold_learning);
        for (h, preds) in fold_h_preds {
            per_h_held_out.get_mut(&h).expect("horizon slot").extend(preds);
        }
    }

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

    let mut raw_full_vec: Vec<Vec<Vec<RawJointStepFactor<'_>>>> = Vec::with_capacity(A);
    for a in 0..A {
        raw_full_vec.push(build_raw_step_factors(
            &baseline_rows,
            &held_out_laws,
            &policies[a],
            arms[a],
            &final_scope,
            0,
            max_h,
            t_a,
        )?);
    }
    let raw_full: [Vec<Vec<RawJointStepFactor<'_>>>; A] =
        raw_full_vec.try_into().expect("exact arm count");

    let mut support = BTreeMap::new();
    let mut caps_full: Vec<Option<PooledCap<Vec<FactorCounts>>>> = Vec::with_capacity(A);
    let mut trim_binding_warning = false;
    for a in 0..A {
        // an early event completes that path. any survivors still following
        // the policy need at least one observed path at the next interval.
        let mut required = 0;
        let mut supported = 0;
        for (steps, row) in raw_full[a].iter().zip(&baseline_rows) {
            for (t, step) in steps.iter().enumerate() {
                if !row.at_risk[t] {
                    break;
                }
                required = required.max(t + 1);
                if step.value() <= 0.0 {
                    break;
                }
                supported = supported.max(t + 1);
            }
            if supported == max_h {
                break;
            }
        }
        if supported < required {
            return Err(EngineError::Invalid(format!(
                "{}: empty cumulative positive policy support through survival horizon {required}",
                arms[a]
            )));
        }
        let cap_full = if cfg.trim.is_trimmed() {
            PooledCap::fit_survival_with_trim(
                arms[a],
                final_scope.clone(),
                &raw_full[a],
                cfg.trim,
                false,
            )?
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
        if counts
            .iter()
            .any(|c| c.positive > 0 && (c.above_cap as f64 / c.positive as f64) > 0.01)
        {
            trim_binding_warning = true;
        }
        support.insert(arms[a].to_owned(), counts);
        caps_full.push(cap_full);
    }

    let mut horizon_reports = Vec::with_capacity(horizons.len());
    let mut all_shifted_scores: Vec<Vec<f64>> = Vec::with_capacity(horizons.len());
    let mut all_natural_scores: Vec<Vec<f64>> = Vec::with_capacity(horizons.len());
    let mut raw_arm_curves: [Vec<f64>; A] =
        std::array::from_fn(|_| Vec::with_capacity(horizons.len()));
    let mut any_interval_unavailable = false;
    let per_occ_reuse = cfg.trim.scope().is_per_occasion();

    for &h in horizons {
        let preds_h = &per_h_held_out[&h];
        let mut step_factors_h: Vec<Vec<Vec<StepFactor<'_>>>> = Vec::with_capacity(A);
        let mut cap_thresholds_h: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::new();
        for a in 0..A {
            if !cfg.trim.is_trimmed() {
                step_factors_h.push(build_step_factors(&raw_full[a], None, cfg.trim, h)?);
            } else if per_occ_reuse {
                let cap_ref = caps_full[a].as_ref();
                if let Some(c) = cap_ref {
                    cap_thresholds_h.insert(arms[a].to_owned(), c.thresholds_for_waves(max_h)[..h].to_vec());
                }
                step_factors_h.push(build_step_factors(&raw_full[a], cap_ref, cfg.trim, h)?);
            } else {
                let raw_h: Vec<Vec<RawJointStepFactor<'_>>> =
                    raw_full[a].iter().map(|r| r[..h].to_vec()).collect();
                let cap_h = PooledCap::fit_survival_with_trim(
                    arms[a],
                    final_scope.clone(),
                    &raw_h,
                    cfg.trim,
                    false,
                )?;
                if let Some(c) = &cap_h {
                    if c.counts()
                        .iter()
                        .any(|fc| fc.positive > 0 && (fc.above_cap as f64 / fc.positive as f64) > 0.01)
                    {
                        trim_binding_warning = true;
                    }
                    cap_thresholds_h.insert(arms[a].to_owned(), c.thresholds_for_waves(h));
                }
                step_factors_h.push(build_step_factors(&raw_h, cap_h.as_ref(), cfg.trim, h)?);
            }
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
            let res = evaluate_survival_paired_with_scores(
                spec,
                &participants,
                cfg.inference,
                retain_audit,
                retain_scores,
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
                    shifted_ci: Estimate::from_sdr_detail(ci.shifted, retain_audit),
                    natural_ci: Estimate::from_sdr_detail(ci.natural, retain_audit),
                    contrast_ci: Estimate::from_sdr_detail(ci.contrast, retain_audit),
                    shifted_event_free: shifted_ef,
                    natural_event_free: natural_ef,
                    contrast_event_free: shifted_ef - natural_ef,
                    risk_ratio_ci: ci.risk_ratio.expect("binary survival risk ratio"),
                    event_free_ratio: res.event_free_ratio,
                    projected_shifted_ci: None,
                    projected_natural_ci: None,
                    projected_shifted_event_free: None,
                    projected_natural_event_free: None,
                    cap_thresholds: cap_thresholds_h,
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
            let res = evaluate_survival_single_arm_with_scores(
                spec,
                &participants,
                cfg.inference,
                retain_audit,
                retain_scores,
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
                    policy_ci: Estimate::from_sdr_detail(ci.estimate, retain_audit),
                    policy_event_free: ef,
                    projected_policy_ci: None,
                    projected_policy_event_free: None,
                    cap_thresholds: cap_thresholds_h,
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
                    let (pn, ps) = (proj_curves[0][idx], proj_curves[1][idx]);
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

    // Contiguous prefix `1..=max_h` supports right-endpoint RMTL (and RMST when !has_competing).
    let is_prefix = horizons.iter().enumerate().all(|(i, &h)| h == i + 1);
    let mut rmtl = None;
    let mut rmst = None;
    if is_prefix {
        let units: Vec<SurvivalBaselineUnit<'_>> = baseline_rows
            .iter()
            .map(|r| SurvivalBaselineUnit {
                id: r.id,
                cluster: r.cluster,
                baseline_population_weight: r.weight,
            })
            .collect();
        let n = units.len();
        let active_widths = &widths[..max_h];
        let total_width: f64 = active_widths.iter().sum();
        let rmtl_summary = if A == 2 {
            let mut rmtl_sh = vec![0.0; n];
            let mut rmtl_nat = vec![0.0; n];
            for (h_idx, &w_h) in active_widths.iter().enumerate() {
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
            let est = evaluate_linear_paired_with_scores(
                spec,
                &units,
                &rmtl_sh,
                &rmtl_nat,
                cfg.inference,
                retain_audit,
                retain_scores,
                retain_unit_d,
            )?;
            SurvivalLinearSummary::Paired {
                convention: "discrete_right_endpoint".into(),
                shifted: Box::new(Estimate::from_sdr_detail(est.shifted, retain_audit)),
                natural: Box::new(Estimate::from_sdr_detail(est.natural, retain_audit)),
                contrast: Box::new(Estimate::from_sdr_detail(est.contrast, retain_audit)),
                interval_unavailable_reasons: est
                    .interval_unavailable_reasons
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
            }
        } else {
            let mut rmtl_pol = vec![0.0; n];
            for (h_idx, &w_h) in active_widths.iter().enumerate() {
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
            let est = evaluate_linear_single_arm_with_scores(
                spec,
                &units,
                &rmtl_pol,
                cfg.inference,
                retain_audit,
                retain_scores,
                retain_unit_d,
            )?;
            SurvivalLinearSummary::SingleArm {
                convention: "discrete_right_endpoint".into(),
                policy: Box::new(Estimate::from_sdr_detail(est.estimate, retain_audit)),
                interval_unavailable_reasons: est
                    .interval_unavailable_reasons
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
            }
        };
        if !cohort.has_competing() {
            rmst = Some(reflect_rmtl_to_rmst(&rmtl_summary, total_width));
        }
        rmtl = Some(rmtl_summary);
    }

    let regularisation_status = cfg.trim.status();
    let regularisation_note = regularisation_status.note().map(str::to_owned);
    let interval_status = if any_interval_unavailable {
        Some("unavailable".to_owned())
    } else if trim_binding_warning {
        Some("approximate_binding_trim".to_owned())
    } else {
        Some("nominal".to_owned())
    };
    let policy_descriptions: BTreeMap<String, String> = (0..A)
        .map(|a| (arms[a].to_owned(), policies[a].describe(t_a)))
        .collect();
    let reference_is_natural = (A == 2).then(|| policies[0].is_all_identity(t_a));
    let outer_membership: BTreeMap<String, u16> = if cfg.report_detail.keeps_scores() {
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
        stage_one_laws_seconds: s1_total_secs / (workers as f64),
        backward_sdr_seconds: sdr_total_secs / (workers as f64),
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
        trim: cfg.trim.value(),
        trim_scope: cfg.trim.scope(),
        outer_folds: cfg.outer_folds,
        inner_folds: cfg.inner_folds,
        root_seed: cfg.root_seed,
        regularisation_status,
        regularisation_note,
        cohort_digest: cohort.content_digest(),
        domain: cohort.exposure_domain().to_vec(),
        policy_descriptions,
        reference_is_natural,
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

#[cfg(test)]
mod survival_split_check;
