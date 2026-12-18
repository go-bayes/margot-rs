//! Schema-v2 split-local backward regression and held-out SDR.
use crate::checkpoint::{
    opt_report_label, resolve_single_law_store_dir, LawCohort, LawRecovery, LawRequest, LawStore,
    ReportLabel,
};
use crate::ensemble::{
    degraded_exposure_laws, degraded_nuisance_laws, fallback_reason, fit_fixed_target, fit_with,
    is_shared_observation_task, map_ordered_budgeted, map_ordered_with_worker_shares,
    penalty_losses,
    validation_metric, Candidate, CandidateRecord, Combiner, CompactFoldMap, CompactPredictionMap,
    DegradedExposureLaw, Ensemble, EnsembleCombination, EnsembleSpec, FailedPenalty, FitOptions,
    FitRecord, LearningRecord, PenaltySelection, ThreadBudget, Views,
};
use crate::pipeline::{
    ensemble_spec, predict, predict_continuous_shift, thread_budget, validate_outcome_for_waves,
    FoldSharedCache, LawFit, LawPredictions, TerminalObsCache,
};
use crate::{EngineError, Estimate, PipelineConfig, PipelineOptions, ReportDetail, Result};
use margot_core::{
    encoding::{ordered_digest, ordered_sequence},
    InferenceRequest, OutcomeKind, RegularisationStatus, SamplingUnit, Trim, WeightMechanism,
};
use margot_data::*;
use margot_learners::ResponseKind;
use margot_sdr::{
    backward_step, evaluate_multi_wave_single_arm_with_scores, evaluate_multi_wave_with_scores,
    MultiWaveArmPredictions, MultiWaveParticipant, MultiWaveSingleArmParticipant,
    SingleArmSpecification, Specification, StepFactor,
};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

const ARMS: [&str; 2] = ["natural", "shift"];
const ARMS_SINGLE: [&str; 1] = ["policy"];
const SIDES: [Side; 2] = [Side::Training, Side::Validation];
type Laws = BTreeMap<String, Vec<Option<Law>>>;
type Targets = BTreeMap<String, f64>;
type ArmTargets<const A: usize> = [Targets; A];
// Partition side, arm, canonical baseline row, then occasion.
type StepRows<const A: usize> = [[Vec<Vec<f64>>; A]; 2];
// For each occasion and side, each arm's V_t on reached participants.
type SplitTargets<const A: usize> = Vec<[ArmTargets<A>; 2]>;
type Evaluation = [f64; 2]; // observed and kernel-averaged predictions
type Predictions<const A: usize> = BTreeMap<String, Vec<[Option<Evaluation>; A]>>;

fn empty_targets<const A: usize>() -> ArmTargets<A> {
    std::array::from_fn(|_| Targets::new())
}

fn empty_split_targets<const A: usize>() -> [ArmTargets<A>; 2] {
    std::array::from_fn(|_| empty_targets())
}

fn empty_step_rows<const A: usize>() -> StepRows<A> {
    std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MultiWavePolicyImages {
    Shared(Vec<i32>),
    ByOccasion(Vec<Vec<i32>>),
    CompactContinuous(ContinuousPolicyReport),
    Tagged(#[serde(deserialize_with = "crate::policy_report::tagged_policy")] PolicyInput),
}
impl MultiWavePolicyImages {
    pub(crate) fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        if let Self::Tagged(policy) = self {
            policy.reorder(rows)?;
        }
        Ok(())
    }

    fn resolve(&self, domain: &[i32], waves: usize) -> Result<Vec<TransitionKernel>> {
        match self {
            Self::Shared(map) => Ok(vec![
                TransitionKernel::deterministic_map(
                    domain,
                    map.clone()
                )?;
                waves
            ]),
            Self::ByOccasion(maps) if maps.len() == waves => maps
                .iter()
                .map(|m| Ok(TransitionKernel::deterministic_map(domain, m.clone())?))
                .collect(),
            Self::Tagged(policy) => Ok(policy.resolve(domain, waves)?),
            Self::CompactContinuous(_) => Err(DataError(
                "continuous policy cannot be used with a discrete exposure cohort",
            )
            .into()),
            _ => Err(DataError("expected one policy map per occasion").into()),
        }
    }

    fn resolve_arm(&self, cohort: &MultiWaveCohort) -> Result<ArmPolicy> {
        if cohort.is_continuous() {
            match self {
                Self::CompactContinuous(ContinuousPolicyReport::Natural) => Ok(
                    ArmPolicy::Continuous(cohort.resolve_continuous_policy(&PolicyInput::Natural)?),
                ),
                Self::Tagged(policy) => Ok(ArmPolicy::Continuous(
                    cohort.resolve_continuous_policy(policy)?,
                )),
                Self::CompactContinuous(ContinuousPolicyReport::ShiftedExposure { .. }) => Err(
                    DataError("continuous shifted_exposure input requires evaluated shift values")
                        .into(),
                ),
                Self::Shared(_) | Self::ByOccasion(_) => Err(DataError(
                    "continuous exposure cohort requires a natural or shifted_exposure policy",
                )
                .into()),
            }
        } else {
            Ok(ArmPolicy::Discrete(
                self.resolve(cohort.exposure_domain(), cohort.occasions())?,
            ))
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MultiWaveRunConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nesting_depth_limit: Option<usize>,
    #[serde(flatten)]
    pub fitting: PipelineConfig,
}

impl<'de> Deserialize<'de> for MultiWaveRunConfig {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        use serde_json::Value;

        let Value::Object(mut config) = margot_core::encoding::deserialize_unique_json(de)? else {
            return Err(D::Error::custom(
                "expected a multi-wave configuration object",
            ));
        };
        // Strip the v2 extension before the shared config resolves the flat trim fields.
        let nesting_depth_limit =
            serde_json::from_value(config.remove("nesting_depth_limit").unwrap_or(Value::Null))
                .map_err(D::Error::custom)?;
        let fitting =
            PipelineConfig::deserialize(Value::Object(config)).map_err(D::Error::custom)?;
        Ok(Self {
            nesting_depth_limit,
            fitting,
        })
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagePrediction {
    pub observed: f64,
    pub assigned: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct MultiWaveSingleArmRunConfig {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retain_stage_predictions: bool,
    #[serde(flatten)]
    pub base: MultiWaveRunConfig,
}

impl<'de> Deserialize<'de> for MultiWaveSingleArmRunConfig {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        use serde_json::Value;

        let Value::Object(mut config) = margot_core::encoding::deserialize_unique_json(de)? else {
            return Err(D::Error::custom(
                "expected a single-arm multi-wave configuration object",
            ));
        };
        let retain_stage_predictions = match config.remove("retain_stage_predictions") {
            Some(value) => bool::deserialize(value).map_err(D::Error::custom)?,
            None => false,
        };
        let base =
            MultiWaveRunConfig::deserialize(Value::Object(config)).map_err(D::Error::custom)?;
        Ok(Self {
            retain_stage_predictions,
            base,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveRunInput {
    pub schema_version: u32,
    pub cohort: MultiWaveCohortColumns,
    pub natural: MultiWavePolicyImages,
    pub shift: MultiWavePolicyImages,
    pub config: MultiWaveRunConfig,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveSingleArmRunInput {
    pub schema_version: u32,
    pub cohort: MultiWaveCohortColumns,
    pub policy: MultiWavePolicyImages,
    pub config: MultiWaveSingleArmRunConfig,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct MultiWaveFactorReport {
    pub threshold: Option<f64>,
    pub support: Vec<Support>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub raw_joint: BTreeMap<String, Vec<f64>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub raw_exposure_ratios: BTreeMap<String, Vec<Option<f64>>>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct MultiWaveTrainingFactors {
    pub first_occasion: usize,
    pub context: String,
    #[serde(deserialize_with = "crate::pipeline::arm_label")]
    pub arm: ReportLabel,
    pub threshold: Option<f64>,
    pub raw_digest: String,
    pub support: Vec<Support>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct MultiWaveSingleArmTrainingFactors {
    pub first_occasion: usize,
    pub context: String,
    #[serde(deserialize_with = "crate::pipeline::single_arm_label")]
    pub arm: ReportLabel,
    pub threshold: Option<f64>,
    pub raw_digest: String,
    pub support: Vec<Support>,
}
impl From<MultiWaveTrainingFactors> for MultiWaveSingleArmTrainingFactors {
    fn from(f: MultiWaveTrainingFactors) -> Self {
        Self {
            first_occasion: f.first_occasion,
            context: f.context,
            arm: f.arm,
            threshold: f.threshold,
            raw_digest: f.raw_digest,
            support: f.support,
        }
    }
}
#[derive(Debug, Deserialize)]
#[serde(try_from = "ReportWire")]
pub struct MultiWaveRunReport {
    pub schema_version: u32,
    pub status: ReportLabel,
    pub engine_version: ReportLabel,
    pub occasions: usize,
    pub nesting_mode: ReportLabel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_nesting_depth: Option<usize>,
    pub effective_nesting_depth: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_bound: Option<usize>,
    pub recursion: ReportLabel,
    pub config: MultiWaveRunConfig,
    pub regularisation_status: RegularisationStatus,
    pub regularisation_note: Option<String>,
    pub cohort_digest: String,
    pub domain: Vec<i32>,
    pub policy_images: [MultiWavePolicyImages; 2],
    pub policy_kind: BTreeMap<String, String>,
    pub resolved_policies: BTreeMap<String, crate::policy_report::RunPolicySummary>,
    pub sampling_unit: SamplingUnit,
    pub independent_units: usize,
    pub fold_digest: String,
    pub outer_membership: BTreeMap<String, u16>,
    pub cross_fitted_laws: Laws,
    pub exposure_law_digests: Vec<String>,
    pub exposure_content_digest: Option<String>,
    pub shared_law_digest: String,
    pub natural_factors: MultiWaveFactorReport,
    pub shift_factors: MultiWaveFactorReport,
    pub training_factors: Vec<MultiWaveTrainingFactors>,
    pub learning: Vec<LearningRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_exposure_laws: Vec<DegradedExposureLaw>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_nuisance_laws: Vec<DegradedExposureLaw>,
    #[serde(default)]
    pub nuisance_audit_performed: bool,
    #[serde(default)]
    pub failed_candidate_count: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub combiner_fallback_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_exposure_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_policy_destination_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_observation_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fraction_positive_above_cap: Option<f64>,
    #[serde(default)]
    pub trim_binding_warning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_status: Option<ReportLabel>,
    pub natural: Estimate,
    pub shift: Estimate,
    pub contrast: Estimate,
    pub arm_covariance: Option<f64>,
    pub risk_ratio: Option<margot_sdr::RiskRatioEstimate>,
    pub interval_unavailable_reasons: Vec<&'static str>,
    pub timings: Option<MultiWaveTimings>,
}

// JSON object fields may precede config. Defer detail-dependent decoding until it is known.
#[derive(Deserialize)]
struct ReportWire {
    schema_version: u32,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    status: ReportLabel,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    engine_version: ReportLabel,
    occasions: usize,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    nesting_mode: ReportLabel,
    #[serde(default)]
    requested_nesting_depth: Option<usize>,
    effective_nesting_depth: usize,
    #[serde(default)]
    chain_bound: Option<usize>,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    recursion: ReportLabel,
    config: MultiWaveRunConfig,
    regularisation_status: RegularisationStatus,
    regularisation_note: Option<String>,
    cohort_digest: String,
    domain: Vec<i32>,
    policy_images: [MultiWavePolicyImages; 2],
    #[serde(default)]
    policy_kind: BTreeMap<String, String>,
    #[serde(default)]
    resolved_policies: BTreeMap<String, crate::policy_report::RunPolicySummary>,
    sampling_unit: SamplingUnit,
    independent_units: usize,
    fold_digest: String,
    #[serde(default, deserialize_with = "present_map")]
    outer_membership: Option<BTreeMap<String, u16>>,
    #[serde(default, deserialize_with = "present_map")]
    cross_fitted_laws: Option<Laws>,
    #[serde(default)]
    exposure_law_digests: Vec<String>,
    exposure_content_digest: Option<String>,
    shared_law_digest: String,
    natural_factors: Box<RawValue>,
    shift_factors: Box<RawValue>,
    training_factors: Vec<MultiWaveTrainingFactors>,
    #[serde(default)]
    learning_libraries: Vec<Vec<Candidate>>,
    learning: Vec<Box<RawValue>>,
    #[serde(default)]
    degraded_exposure_laws: Vec<DegradedExposureLaw>,
    #[serde(default)]
    degraded_nuisance_laws: Vec<DegradedExposureLaw>,
    #[serde(default)]
    nuisance_audit_performed: bool,
    #[serde(default)]
    failed_candidate_count: usize,
    #[serde(default)]
    combiner_fallback_count: usize,
    #[serde(default)]
    min_exposure_prob: Option<f64>,
    #[serde(default)]
    min_policy_destination_prob: Option<f64>,
    #[serde(default)]
    min_observation_prob: Option<f64>,
    #[serde(default)]
    max_fraction_positive_above_cap: Option<f64>,
    #[serde(default)]
    trim_binding_warning: bool,
    #[serde(default, deserialize_with = "opt_report_label")]
    interval_status: Option<ReportLabel>,
    natural: Box<RawValue>,
    shift: Box<RawValue>,
    contrast: Box<RawValue>,
    arm_covariance: Option<f64>,
    risk_ratio: Option<margot_sdr::RiskRatioEstimate>,
    #[serde(deserialize_with = "margot_sdr::read_interval_reasons")]
    interval_unavailable_reasons: Vec<&'static str>,
    timings: Option<MultiWaveTimings>,
}

impl TryFrom<ReportWire> for MultiWaveRunReport {
    type Error = serde_json::Error;

    fn try_from(wire: ReportWire) -> serde_json::Result<Self> {
        let detail = wire.config.fitting.report_detail;
        let factors = |raw: Box<RawValue>| {
            if detail.keeps_audit() {
                FullFactors::deserialize(&*raw)
            } else {
                MultiWaveFactorReport::deserialize(&*raw)
            }
        };
        let estimate = |raw: Box<RawValue>| match detail {
            ReportDetail::Full => FullEstimate::deserialize(&*raw).map(|e| (e, false)),
            ReportDetail::Eif | ReportDetail::Scores => EifEstimate::deserialize(&*raw),
            ReportDetail::Compact => Estimate::deserialize(&*raw).map(|e| (e, false)),
        };
        let (natural, nat_has_ao) = estimate(wire.natural)?;
        let (shift, sh_has_ao) = estimate(wire.shift)?;
        let (contrast, con_has_ao) = estimate(wire.contrast)?;
        if matches!(detail, ReportDetail::Eif | ReportDetail::Scores) {
            if !contrast.unit_d.is_empty() || con_has_ao {
                return Err(serde::de::Error::custom(
                    "eif/scores report contrast must not contain unit_d or augmented_outcome",
                ));
            }
            if wire.interval_unavailable_reasons.is_empty() {
                if natural.unit_d.is_empty() || shift.unit_d.is_empty() {
                    return Err(serde::de::Error::custom(
                        "eif/scores report with eligible intervals requires non-empty arm unit_d",
                    ));
                }
            } else if !natural.unit_d.is_empty() || !shift.unit_d.is_empty() {
                return Err(serde::de::Error::custom(
                    "eif/scores report with unavailable intervals must not contain unit_d",
                ));
            }
            if detail == ReportDetail::Eif && (nat_has_ao || sh_has_ao) {
                return Err(serde::de::Error::custom(
                    "eif report must not contain augmented_outcome",
                ));
            }
            if detail == ReportDetail::Scores
                && (natural.augmented_outcome.is_empty() || shift.augmented_outcome.is_empty())
            {
                return Err(serde::de::Error::custom(
                    "scores report requires non-empty arm augmented_outcome",
                ));
            }
        }
        Ok(Self {
            schema_version: wire.schema_version,
            status: wire.status,
            engine_version: wire.engine_version,
            occasions: wire.occasions,
            nesting_mode: wire.nesting_mode,
            requested_nesting_depth: wire.requested_nesting_depth,
            effective_nesting_depth: wire.effective_nesting_depth,
            chain_bound: wire.chain_bound,
            recursion: wire.recursion,
            config: wire.config,
            regularisation_status: wire.regularisation_status,
            regularisation_note: wire.regularisation_note,
            cohort_digest: wire.cohort_digest,
            domain: wire.domain,
            policy_images: wire.policy_images,
            policy_kind: wire.policy_kind,
            resolved_policies: wire.resolved_policies,
            sampling_unit: wire.sampling_unit,
            independent_units: wire.independent_units,
            fold_digest: wire.fold_digest,
            outer_membership: resolve_map(
                wire.outer_membership,
                detail.keeps_scores(),
                "outer_membership",
            )?,
            cross_fitted_laws: resolve_map(
                wire.cross_fitted_laws,
                detail.keeps_audit(),
                "cross_fitted_laws",
            )?,
            exposure_law_digests: wire.exposure_law_digests,
            exposure_content_digest: wire.exposure_content_digest,
            shared_law_digest: wire.shared_law_digest,
            natural_factors: factors(wire.natural_factors)?,
            shift_factors: factors(wire.shift_factors)?,
            training_factors: wire.training_factors,
            learning: wire
                .learning
                .into_iter()
                .map(|raw| read_learning_row(&raw, detail, &wire.learning_libraries))
                .collect::<serde_json::Result<_>>()?,
            degraded_exposure_laws: wire.degraded_exposure_laws,
            degraded_nuisance_laws: wire.degraded_nuisance_laws,
            nuisance_audit_performed: wire.nuisance_audit_performed,
            failed_candidate_count: wire.failed_candidate_count,
            combiner_fallback_count: wire.combiner_fallback_count,
            min_exposure_prob: wire.min_exposure_prob,
            min_policy_destination_prob: wire.min_policy_destination_prob,
            min_observation_prob: wire.min_observation_prob,
            max_fraction_positive_above_cap: wire.max_fraction_positive_above_cap,
            trim_binding_warning: wire.trim_binding_warning,
            interval_status: wire.interval_status,
            natural,
            shift,
            contrast,
            arm_covariance: wire.arm_covariance,
            risk_ratio: wire.risk_ratio,
            interval_unavailable_reasons: wire.interval_unavailable_reasons,
            timings: wire.timings,
        })
    }
}

// Strict schema-v2 views keep shared estimate and factor readers compatible with compact input.
#[derive(Deserialize, Serialize)]
#[serde(remote = "MultiWaveFactorReport")]
struct FullFactors {
    threshold: Option<f64>,
    support: Vec<Support>,
    raw_joint: BTreeMap<String, Vec<f64>>,
    raw_exposure_ratios: BTreeMap<String, Vec<Option<f64>>>,
}

#[derive(Deserialize)]
#[serde(remote = "Estimate")]
struct FullEstimate {
    point: f64,
    variance: Option<f64>,
    standard_error: Option<f64>,
    confidence_interval: Option<[f64; 2]>,
    #[serde(flatten)]
    diagnostics: margot_sdr::EstimateDiagnostics,
    augmented_outcome: BTreeMap<String, f64>,
    participant_d: BTreeMap<String, f64>,
    unit_u: BTreeMap<String, f64>,
    #[serde(default)]
    unit_d: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EifEstimateWire {
    point: f64,
    variance: Option<f64>,
    standard_error: Option<f64>,
    confidence_interval: Option<[f64; 2]>,
    #[serde(flatten)]
    diagnostics: margot_sdr::EstimateDiagnostics,
    #[serde(default, deserialize_with = "present_map")]
    augmented_outcome: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    unit_d: BTreeMap<String, f64>,
}

struct EifEstimate;
impl EifEstimate {
    fn deserialize<'de, D: serde::Deserializer<'de>>(
        de: D,
    ) -> std::result::Result<(Estimate, bool), D::Error> {
        let wire = EifEstimateWire::deserialize(de)?;
        let has_augmented_outcome = wire.augmented_outcome.is_some();
        Ok((
            Estimate {
                point: wire.point,
                variance: wire.variance,
                standard_error: wire.standard_error,
                confidence_interval: wire.confidence_interval,
                diagnostics: wire.diagnostics,
                augmented_outcome: wire.augmented_outcome.unwrap_or_default(),
                participant_d: BTreeMap::new(),
                unit_u: BTreeMap::new(),
                unit_d: wire.unit_d,
            },
            has_augmented_outcome,
        ))
    }
}

#[derive(Serialize)]
struct EifEstimateView<'a> {
    point: f64,
    variance: Option<f64>,
    standard_error: Option<f64>,
    confidence_interval: Option<[f64; 2]>,
    #[serde(flatten)]
    diagnostics: &'a margot_sdr::EstimateDiagnostics,
    #[serde(skip_serializing_if = "Option::is_none")]
    augmented_outcome: Option<&'a BTreeMap<String, f64>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    unit_d: &'a BTreeMap<String, f64>,
}

impl<'a> EifEstimateView<'a> {
    fn from_detail(est: &'a Estimate, include_scores: bool) -> Self {
        Self {
            point: est.point,
            variance: est.variance,
            standard_error: est.standard_error,
            confidence_interval: est.confidence_interval,
            diagnostics: &est.diagnostics,
            augmented_outcome: (include_scores && !est.augmented_outcome.is_empty())
                .then_some(&est.augmented_outcome),
            unit_d: &est.unit_d,
        }
    }
}

// A present map must decode as a map, even when a compact report permits omission.
fn present_map<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    de: D,
) -> std::result::Result<Option<BTreeMap<String, T>>, D::Error> {
    BTreeMap::deserialize(de).map(Some)
}

fn resolve_map<T>(
    map: Option<BTreeMap<String, T>>,
    required: bool,
    name: &'static str,
) -> serde_json::Result<BTreeMap<String, T>> {
    match map {
        Some(map) => Ok(map),
        None if required => Err(serde::de::Error::missing_field(name)),
        None => Ok(BTreeMap::new()),
    }
}

fn write_config<S: serde::Serializer>(
    config: &MultiWaveRunConfig,
    out: S,
) -> std::result::Result<S::Ok, S::Error> {
    if config.fitting.record_timings {
        return config.serialize(out);
    }
    let mut scientific = config.clone();
    scientific.fitting.max_threads = 1;
    scientific.serialize(out)
}

#[derive(Serialize)]
struct CompactEstimate<'a> {
    point: f64,
    variance: Option<f64>,
    standard_error: Option<f64>,
    confidence_interval: Option<[f64; 2]>,
    #[serde(flatten)]
    diagnostics: &'a margot_sdr::EstimateDiagnostics,
}

impl<'a> From<&'a Estimate> for CompactEstimate<'a> {
    fn from(est: &'a Estimate) -> Self {
        Self {
            point: est.point,
            variance: est.variance,
            standard_error: est.standard_error,
            confidence_interval: est.confidence_interval,
            diagnostics: &est.diagnostics,
        }
    }
}

impl MultiWaveRunReport {
    pub(crate) fn serialize_with_omitted_learning<S: serde::Serializer>(
        &self,
        omitted_tasks: Option<&HashSet<String>>,
        out: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        #[derive(Serialize)]
        #[serde(transparent)]
        struct ConfigView<'a>(#[serde(serialize_with = "write_config")] &'a MultiWaveRunConfig);
        #[derive(Serialize)]
        #[serde(transparent)]
        struct FullFactorView<'a>(
            #[serde(serialize_with = "FullFactors::serialize")] &'a MultiWaveFactorReport,
        );

        let detail = self.config.fitting.report_detail;
        let full = detail.keeps_audit();
        let mut row = out.serialize_map(None)?;
        row.serialize_entry("schema_version", &self.schema_version)?;
        row.serialize_entry("status", self.status)?;
        row.serialize_entry("engine_version", self.engine_version)?;
        row.serialize_entry("occasions", &self.occasions)?;
        row.serialize_entry("nesting_mode", self.nesting_mode)?;
        if let Some(requested) = self.requested_nesting_depth {
            row.serialize_entry("requested_nesting_depth", &requested)?;
        }
        row.serialize_entry("effective_nesting_depth", &self.effective_nesting_depth)?;
        if let Some(bound) = self.chain_bound {
            row.serialize_entry("chain_bound", &bound)?;
        }
        row.serialize_entry("recursion", self.recursion)?;
        row.serialize_entry("config", &ConfigView(&self.config))?;
        row.serialize_entry("regularisation_status", &self.regularisation_status)?;
        row.serialize_entry("regularisation_note", &self.regularisation_note)?;
        row.serialize_entry("cohort_digest", &self.cohort_digest)?;
        row.serialize_entry("domain", &self.domain)?;
        row.serialize_entry("policy_images", &self.policy_images)?;
        row.serialize_entry("policy_kind", &self.policy_kind)?;
        row.serialize_entry("resolved_policies", &self.resolved_policies)?;
        row.serialize_entry("sampling_unit", &self.sampling_unit)?;
        row.serialize_entry("independent_units", &self.independent_units)?;
        row.serialize_entry("fold_digest", &self.fold_digest)?;
        if detail.keeps_scores() {
            row.serialize_entry("outer_membership", &self.outer_membership)?;
        }
        if full {
            row.serialize_entry("cross_fitted_laws", &self.cross_fitted_laws)?;
            row.serialize_entry("learning", &self.learning)?;
        } else {
            let filtered: Vec<&LearningRecord> = match omitted_tasks {
                Some(omitted) => self
                    .learning
                    .iter()
                    .filter(|r| !omitted.contains(&r.task))
                    .collect(),
                None => self.learning.iter().collect(),
            };
            let (libraries, ids) = intern_learning_libraries_refs(&filtered);
            row.serialize_entry("learning_libraries", &libraries)?;
            row.serialize_entry(
                "learning",
                &InternedCompactLearningRefs {
                    records: &filtered,
                    library_ids: &ids,
                },
            )?;
        }
        row.serialize_entry("exposure_law_digests", &self.exposure_law_digests)?;
        row.serialize_entry("exposure_content_digest", &self.exposure_content_digest)?;
        row.serialize_entry("shared_law_digest", &self.shared_law_digest)?;
        for (key, factors) in [
            ("natural_factors", &self.natural_factors),
            ("shift_factors", &self.shift_factors),
        ] {
            if full {
                row.serialize_entry(key, &FullFactorView(factors))?;
            } else {
                row.serialize_entry(key, factors)?;
            }
        }
        row.serialize_entry("training_factors", &self.training_factors)?;
        if !self.degraded_exposure_laws.is_empty() {
            row.serialize_entry("degraded_exposure_laws", &self.degraded_exposure_laws)?;
        }
        if !self.degraded_nuisance_laws.is_empty() {
            row.serialize_entry("degraded_nuisance_laws", &self.degraded_nuisance_laws)?;
        }
        if self.nuisance_audit_performed {
            row.serialize_entry("nuisance_audit_performed", &self.nuisance_audit_performed)?;
        }
        if self.failed_candidate_count > 0 {
            row.serialize_entry("failed_candidate_count", &self.failed_candidate_count)?;
        }
        if self.combiner_fallback_count > 0 {
            row.serialize_entry("combiner_fallback_count", &self.combiner_fallback_count)?;
        }
        if let Some(p) = self.min_exposure_prob {
            row.serialize_entry("min_exposure_prob", &p)?;
        }
        if let Some(p) = self.min_policy_destination_prob {
            row.serialize_entry("min_policy_destination_prob", &p)?;
        }
        if let Some(p) = self.min_observation_prob {
            row.serialize_entry("min_observation_prob", &p)?;
        }
        if let Some(f) = self.max_fraction_positive_above_cap {
            row.serialize_entry("max_fraction_positive_above_cap", &f)?;
        }
        if self.trim_binding_warning {
            row.serialize_entry("trim_binding_warning", &self.trim_binding_warning)?;
        }
        if let Some(status) = self.interval_status {
            row.serialize_entry("interval_status", status)?;
        }
        for (key, est) in [
            ("natural", &self.natural),
            ("shift", &self.shift),
            ("contrast", &self.contrast),
        ] {
            match detail {
                ReportDetail::Full => row.serialize_entry(key, est)?,
                ReportDetail::Eif => {
                    row.serialize_entry(key, &EifEstimateView::from_detail(est, false))?
                }
                ReportDetail::Scores => {
                    row.serialize_entry(key, &EifEstimateView::from_detail(est, true))?
                }
                ReportDetail::Compact => row.serialize_entry(key, &CompactEstimate::from(est))?,
            }
        }
        row.serialize_entry("arm_covariance", &self.arm_covariance)?;
        row.serialize_entry("risk_ratio", &self.risk_ratio)?;
        row.serialize_entry(
            "interval_unavailable_reasons",
            &self.interval_unavailable_reasons,
        )?;
        row.serialize_entry("timings", &self.timings)?;
        row.end()
    }
}

impl Serialize for MultiWaveRunReport {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        self.serialize_with_omitted_learning(None, out)
    }
}

fn write_single_arm_config<S: serde::Serializer>(
    config: &MultiWaveSingleArmRunConfig,
    out: S,
) -> std::result::Result<S::Ok, S::Error> {
    if config.base.fitting.record_timings {
        return config.serialize(out);
    }
    let mut scientific = config.clone();
    scientific.base.fitting.max_threads = 1;
    scientific.serialize(out)
}

#[derive(Debug, Deserialize)]
#[serde(try_from = "SingleArmReportWire")]
pub struct MultiWaveSingleArmRunReport {
    pub schema_version: u32,
    pub estimation_mode: ReportLabel,
    pub status: ReportLabel,
    pub engine_version: ReportLabel,
    pub occasions: usize,
    pub nesting_mode: ReportLabel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_nesting_depth: Option<usize>,
    pub effective_nesting_depth: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_bound: Option<usize>,
    pub recursion: ReportLabel,
    pub config: MultiWaveSingleArmRunConfig,
    pub regularisation_status: RegularisationStatus,
    pub regularisation_note: Option<String>,
    pub cohort_digest: String,
    pub domain: Vec<i32>,
    pub policy_image: MultiWavePolicyImages,
    pub policy_kind: BTreeMap<String, String>,
    pub resolved_policies: BTreeMap<String, crate::policy_report::RunPolicySummary>,
    pub sampling_unit: SamplingUnit,
    pub independent_units: usize,
    pub fold_digest: String,
    pub outer_membership: BTreeMap<String, u16>,
    pub cross_fitted_laws: Laws,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stage_predictions: BTreeMap<String, Vec<Option<StagePrediction>>>,
    pub exposure_law_digests: Vec<String>,
    pub exposure_content_digest: Option<String>,
    pub shared_law_digest: String,
    pub policy_factors: MultiWaveFactorReport,
    pub training_factors: Vec<MultiWaveSingleArmTrainingFactors>,
    pub learning: Vec<LearningRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_exposure_laws: Vec<DegradedExposureLaw>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_nuisance_laws: Vec<DegradedExposureLaw>,
    #[serde(default)]
    pub nuisance_audit_performed: bool,
    #[serde(default)]
    pub failed_candidate_count: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub combiner_fallback_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_exposure_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_policy_destination_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_observation_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fraction_positive_above_cap: Option<f64>,
    #[serde(default)]
    pub trim_binding_warning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_status: Option<ReportLabel>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimate_out_of_range: bool,
    pub policy: Estimate,
    pub interval_unavailable_reasons: Vec<&'static str>,
    pub timings: Option<MultiWaveSingleArmTimings>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SingleArmReportWire {
    schema_version: u32,
    #[serde(deserialize_with = "crate::pipeline::single_arm_mode")]
    estimation_mode: ReportLabel,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    status: ReportLabel,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    engine_version: ReportLabel,
    occasions: usize,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    nesting_mode: ReportLabel,
    #[serde(default)]
    requested_nesting_depth: Option<usize>,
    effective_nesting_depth: usize,
    #[serde(default)]
    chain_bound: Option<usize>,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    recursion: ReportLabel,
    config: MultiWaveSingleArmRunConfig,
    regularisation_status: RegularisationStatus,
    regularisation_note: Option<String>,
    cohort_digest: String,
    domain: Vec<i32>,
    policy_image: MultiWavePolicyImages,
    #[serde(default)]
    policy_kind: BTreeMap<String, String>,
    #[serde(default)]
    resolved_policies: BTreeMap<String, crate::policy_report::RunPolicySummary>,
    sampling_unit: SamplingUnit,
    independent_units: usize,
    fold_digest: String,
    #[serde(default, deserialize_with = "present_map")]
    outer_membership: Option<BTreeMap<String, u16>>,
    #[serde(default, deserialize_with = "present_map")]
    cross_fitted_laws: Option<Laws>,
    #[serde(default, deserialize_with = "present_map")]
    stage_predictions: Option<BTreeMap<String, Vec<Option<StagePrediction>>>>,
    #[serde(default)]
    exposure_law_digests: Vec<String>,
    exposure_content_digest: Option<String>,
    shared_law_digest: String,
    policy_factors: Box<RawValue>,
    training_factors: Vec<MultiWaveSingleArmTrainingFactors>,
    #[serde(default)]
    learning_libraries: Vec<Vec<Candidate>>,
    learning: Vec<Box<RawValue>>,
    #[serde(default)]
    degraded_exposure_laws: Vec<DegradedExposureLaw>,
    #[serde(default)]
    degraded_nuisance_laws: Vec<DegradedExposureLaw>,
    #[serde(default)]
    nuisance_audit_performed: bool,
    #[serde(default)]
    failed_candidate_count: usize,
    #[serde(default)]
    combiner_fallback_count: usize,
    #[serde(default)]
    min_exposure_prob: Option<f64>,
    #[serde(default)]
    min_policy_destination_prob: Option<f64>,
    #[serde(default)]
    min_observation_prob: Option<f64>,
    #[serde(default)]
    max_fraction_positive_above_cap: Option<f64>,
    #[serde(default)]
    trim_binding_warning: bool,
    #[serde(default, deserialize_with = "opt_report_label")]
    interval_status: Option<ReportLabel>,
    #[serde(default)]
    estimate_out_of_range: bool,
    policy: Box<RawValue>,
    #[serde(deserialize_with = "margot_sdr::read_interval_reasons")]
    interval_unavailable_reasons: Vec<&'static str>,
    timings: Option<MultiWaveSingleArmTimings>,
}

impl TryFrom<SingleArmReportWire> for MultiWaveSingleArmRunReport {
    type Error = serde_json::Error;

    fn try_from(wire: SingleArmReportWire) -> serde_json::Result<Self> {
        if wire.schema_version != 2 {
            return Err(serde::de::Error::custom(
                "single-arm run report requires schema_version = 2",
            ));
        }
        let detail = wire.config.base.fitting.report_detail;
        if wire.config.retain_stage_predictions && !detail.is_full() {
            return Err(serde::de::Error::custom(
                "retain_stage_predictions requires report_detail = full",
            ));
        }
        let policy_factors = if detail.keeps_audit() {
            FullFactors::deserialize(&*wire.policy_factors)?
        } else {
            MultiWaveFactorReport::deserialize(&*wire.policy_factors)?
        };
        let (policy, pol_has_ao) = match detail {
            ReportDetail::Full => FullEstimate::deserialize(&*wire.policy).map(|e| (e, false))?,
            ReportDetail::Eif | ReportDetail::Scores => EifEstimate::deserialize(&*wire.policy)?,
            ReportDetail::Compact => Estimate::deserialize(&*wire.policy).map(|e| (e, false))?,
        };
        if matches!(detail, ReportDetail::Eif | ReportDetail::Scores) {
            if wire.interval_unavailable_reasons.is_empty() {
                if policy.unit_d.is_empty() {
                    return Err(serde::de::Error::custom(
                        "eif/scores report with eligible intervals requires non-empty policy unit_d",
                    ));
                }
            } else if !policy.unit_d.is_empty() {
                return Err(serde::de::Error::custom(
                    "eif/scores report with unavailable intervals must not contain unit_d",
                ));
            }
            if detail == ReportDetail::Eif && pol_has_ao {
                return Err(serde::de::Error::custom(
                    "eif report must not contain augmented_outcome",
                ));
            }
            if detail == ReportDetail::Scores && policy.augmented_outcome.is_empty() {
                return Err(serde::de::Error::custom(
                    "scores report requires non-empty policy augmented_outcome",
                ));
            }
        }
        let outer_membership = resolve_map(
            wire.outer_membership,
            detail.keeps_scores(),
            "outer_membership",
        )?;
        let cross_fitted_laws = resolve_map(
            wire.cross_fitted_laws,
            detail.keeps_audit(),
            "cross_fitted_laws",
        )?;
        let stage_predictions = if wire.config.retain_stage_predictions {
            let map = wire
                .stage_predictions
                .ok_or_else(|| serde::de::Error::missing_field("stage_predictions"))?;
            if map.len() != outer_membership.len() || !map.keys().eq(outer_membership.keys()) {
                return Err(serde::de::Error::custom(
                    "stage_predictions keys must match outer_membership exactly",
                ));
            }
            for (id, preds) in &map {
                if preds.len() != wire.occasions {
                    return Err(serde::de::Error::custom(
                        "stage_predictions length must match occasions",
                    ));
                }
                let Some(laws) = cross_fitted_laws.get(id) else {
                    return Err(serde::de::Error::custom(
                        "stage_predictions participant missing from cross_fitted_laws",
                    ));
                };
                if laws.len() != wire.occasions {
                    return Err(serde::de::Error::custom(
                        "cross_fitted_laws length must match occasions",
                    ));
                }
                for (pred, law) in preds.iter().zip(laws.iter()) {
                    if pred.is_some() != law.is_some() {
                        return Err(serde::de::Error::custom(
                            "stage_predictions occasion presence must match cross_fitted_laws",
                        ));
                    }
                    if let Some(sp) = pred {
                        if !sp.observed.is_finite() || !sp.assigned.is_finite() {
                            return Err(serde::de::Error::custom(
                                "stage_predictions values must be finite",
                            ));
                        }
                    }
                }
            }
            map
        } else {
            if wire
                .stage_predictions
                .as_ref()
                .is_some_and(|m| !m.is_empty())
            {
                return Err(serde::de::Error::custom(
                    "stage_predictions must be absent or empty when retain_stage_predictions is false",
                ));
            }
            BTreeMap::new()
        };
        Ok(Self {
            schema_version: wire.schema_version,
            estimation_mode: wire.estimation_mode,
            status: wire.status,
            engine_version: wire.engine_version,
            occasions: wire.occasions,
            nesting_mode: wire.nesting_mode,
            requested_nesting_depth: wire.requested_nesting_depth,
            effective_nesting_depth: wire.effective_nesting_depth,
            chain_bound: wire.chain_bound,
            recursion: wire.recursion,
            config: wire.config,
            regularisation_status: wire.regularisation_status,
            regularisation_note: wire.regularisation_note,
            cohort_digest: wire.cohort_digest,
            domain: wire.domain,
            policy_image: wire.policy_image,
            policy_kind: wire.policy_kind,
            resolved_policies: wire.resolved_policies,
            sampling_unit: wire.sampling_unit,
            independent_units: wire.independent_units,
            fold_digest: wire.fold_digest,
            outer_membership,
            cross_fitted_laws,
            stage_predictions,
            exposure_law_digests: wire.exposure_law_digests,
            exposure_content_digest: wire.exposure_content_digest,
            shared_law_digest: wire.shared_law_digest,
            policy_factors,
            training_factors: wire.training_factors,
            learning: wire
                .learning
                .into_iter()
                .map(|raw| read_learning_row(&raw, detail, &wire.learning_libraries))
                .collect::<serde_json::Result<_>>()?,
            degraded_exposure_laws: wire.degraded_exposure_laws,
            degraded_nuisance_laws: wire.degraded_nuisance_laws,
            nuisance_audit_performed: wire.nuisance_audit_performed,
            failed_candidate_count: wire.failed_candidate_count,
            combiner_fallback_count: wire.combiner_fallback_count,
            min_exposure_prob: wire.min_exposure_prob,
            min_policy_destination_prob: wire.min_policy_destination_prob,
            min_observation_prob: wire.min_observation_prob,
            max_fraction_positive_above_cap: wire.max_fraction_positive_above_cap,
            trim_binding_warning: wire.trim_binding_warning,
            interval_status: wire.interval_status,
            estimate_out_of_range: wire.estimate_out_of_range,
            policy,
            interval_unavailable_reasons: wire.interval_unavailable_reasons,
            timings: wire.timings,
        })
    }
}

impl MultiWaveSingleArmRunReport {
    pub(crate) fn serialize_with_omitted_learning<S: serde::Serializer>(
        &self,
        omitted_tasks: Option<&HashSet<String>>,
        out: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        #[derive(Serialize)]
        #[serde(transparent)]
        struct ConfigView<'a>(
            #[serde(serialize_with = "write_single_arm_config")] &'a MultiWaveSingleArmRunConfig,
        );
        #[derive(Serialize)]
        #[serde(transparent)]
        struct FullFactorView<'a>(
            #[serde(serialize_with = "FullFactors::serialize")] &'a MultiWaveFactorReport,
        );

        let detail = self.config.base.fitting.report_detail;
        let full = detail.keeps_audit();
        let mut row = out.serialize_map(None)?;
        row.serialize_entry("schema_version", &self.schema_version)?;
        row.serialize_entry("estimation_mode", self.estimation_mode)?;
        row.serialize_entry("status", self.status)?;
        row.serialize_entry("engine_version", self.engine_version)?;
        row.serialize_entry("occasions", &self.occasions)?;
        row.serialize_entry("nesting_mode", self.nesting_mode)?;
        if let Some(requested) = self.requested_nesting_depth {
            row.serialize_entry("requested_nesting_depth", &requested)?;
        }
        row.serialize_entry("effective_nesting_depth", &self.effective_nesting_depth)?;
        if let Some(bound) = self.chain_bound {
            row.serialize_entry("chain_bound", &bound)?;
        }
        row.serialize_entry("recursion", self.recursion)?;
        row.serialize_entry("config", &ConfigView(&self.config))?;
        row.serialize_entry("regularisation_status", &self.regularisation_status)?;
        row.serialize_entry("regularisation_note", &self.regularisation_note)?;
        row.serialize_entry("cohort_digest", &self.cohort_digest)?;
        row.serialize_entry("domain", &self.domain)?;
        row.serialize_entry("policy_image", &self.policy_image)?;
        row.serialize_entry("policy_kind", &self.policy_kind)?;
        row.serialize_entry("resolved_policies", &self.resolved_policies)?;
        row.serialize_entry("sampling_unit", &self.sampling_unit)?;
        row.serialize_entry("independent_units", &self.independent_units)?;
        row.serialize_entry("fold_digest", &self.fold_digest)?;
        if detail.keeps_scores() {
            row.serialize_entry("outer_membership", &self.outer_membership)?;
        }
        if full {
            row.serialize_entry("cross_fitted_laws", &self.cross_fitted_laws)?;
            if !self.stage_predictions.is_empty() {
                row.serialize_entry("stage_predictions", &self.stage_predictions)?;
            }
            row.serialize_entry("learning", &self.learning)?;
        } else {
            let filtered: Vec<&LearningRecord> = match omitted_tasks {
                Some(omitted) => self
                    .learning
                    .iter()
                    .filter(|r| !omitted.contains(&r.task))
                    .collect(),
                None => self.learning.iter().collect(),
            };
            let (libraries, ids) = intern_learning_libraries_refs(&filtered);
            row.serialize_entry("learning_libraries", &libraries)?;
            row.serialize_entry(
                "learning",
                &InternedCompactLearningRefs {
                    records: &filtered,
                    library_ids: &ids,
                },
            )?;
        }
        row.serialize_entry("exposure_law_digests", &self.exposure_law_digests)?;
        row.serialize_entry("exposure_content_digest", &self.exposure_content_digest)?;
        row.serialize_entry("shared_law_digest", &self.shared_law_digest)?;
        if full {
            row.serialize_entry("policy_factors", &FullFactorView(&self.policy_factors))?;
        } else {
            row.serialize_entry("policy_factors", &self.policy_factors)?;
        }
        row.serialize_entry("training_factors", &self.training_factors)?;
        if !self.degraded_exposure_laws.is_empty() {
            row.serialize_entry("degraded_exposure_laws", &self.degraded_exposure_laws)?;
        }
        if !self.degraded_nuisance_laws.is_empty() {
            row.serialize_entry("degraded_nuisance_laws", &self.degraded_nuisance_laws)?;
        }
        if self.nuisance_audit_performed {
            row.serialize_entry("nuisance_audit_performed", &self.nuisance_audit_performed)?;
        }
        if self.failed_candidate_count > 0 {
            row.serialize_entry("failed_candidate_count", &self.failed_candidate_count)?;
        }
        if self.combiner_fallback_count > 0 {
            row.serialize_entry("combiner_fallback_count", &self.combiner_fallback_count)?;
        }
        if let Some(p) = self.min_exposure_prob {
            row.serialize_entry("min_exposure_prob", &p)?;
        }
        if let Some(p) = self.min_policy_destination_prob {
            row.serialize_entry("min_policy_destination_prob", &p)?;
        }
        if let Some(p) = self.min_observation_prob {
            row.serialize_entry("min_observation_prob", &p)?;
        }
        if let Some(f) = self.max_fraction_positive_above_cap {
            row.serialize_entry("max_fraction_positive_above_cap", &f)?;
        }
        if self.trim_binding_warning {
            row.serialize_entry("trim_binding_warning", &self.trim_binding_warning)?;
        }
        if let Some(status) = self.interval_status {
            row.serialize_entry("interval_status", status)?;
        }
        if self.estimate_out_of_range {
            row.serialize_entry("estimate_out_of_range", &self.estimate_out_of_range)?;
        }
        match detail {
            ReportDetail::Full => row.serialize_entry("policy", &self.policy)?,
            ReportDetail::Eif => {
                row.serialize_entry("policy", &EifEstimateView::from_detail(&self.policy, false))?
            }
            ReportDetail::Scores => {
                row.serialize_entry("policy", &EifEstimateView::from_detail(&self.policy, true))?
            }
            ReportDetail::Compact => {
                row.serialize_entry("policy", &CompactEstimate::from(&self.policy))?
            }
        }
        row.serialize_entry(
            "interval_unavailable_reasons",
            &self.interval_unavailable_reasons,
        )?;
        row.serialize_entry("timings", &self.timings)?;
        row.end()
    }
}

impl Serialize for MultiWaveSingleArmRunReport {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        self.serialize_with_omitted_learning(None, out)
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveSingleArmTimings {
    pub fitting_seconds: f64,
    pub sdr_seconds: f64,
    pub total_seconds: f64,
    #[serde(flatten)]
    pub law_recovery: Option<LawRecovery>,
}

pub(crate) struct CompactLearning<'a>(pub(crate) &'a [LearningRecord]);
pub(crate) struct CompactLearningRecordView<'a>(pub(crate) &'a LearningRecord);

pub(crate) struct InternedCompactLearningRefs<'a> {
    pub(crate) records: &'a [&'a LearningRecord],
    pub(crate) library_ids: &'a [usize],
}

pub(crate) fn intern_learning_libraries_refs<'a>(
    records: &[&'a LearningRecord],
) -> (Vec<&'a [Candidate]>, Vec<usize>) {
    let mut index = std::collections::HashMap::<String, usize>::new();
    let mut palette: Vec<&'a [Candidate]> = Vec::new();
    let mut ids = Vec::with_capacity(records.len());
    for record in records {
        let key = ordered_digest(&record.library);
        let id = *index.entry(key).or_insert_with(|| {
            let next = palette.len();
            palette.push(record.library.as_slice());
            next
        });
        ids.push(id);
    }
    (palette, ids)
}

#[derive(Serialize)]
struct InternedCompactLearningView<'a> {
    task: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    skipped_identity_exposure_law: &'a Option<String>,
    response_kind: &'a ResponseKind,
    library_id: usize,
    combiner: Combiner,
    candidates: CompactCandidates<'a>,
    combination: &'a EnsembleCombination,
    all_zero_fallback_reason: &'a Option<ReportLabel>,
    validation_metric: ReportLabel,
}

impl Serialize for InternedCompactLearningRefs<'_> {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = out.serialize_seq(Some(self.records.len()))?;
        for (record, &library_id) in self.records.iter().zip(self.library_ids) {
            seq.serialize_element(&InternedCompactLearningView {
                task: &record.task,
                skipped_identity_exposure_law: &record.skipped_identity_exposure_law,
                response_kind: &record.response_kind,
                library_id,
                combiner: record.combiner,
                candidates: CompactCandidates(&record.candidates),
                combination: &record.combination,
                all_zero_fallback_reason: &record.all_zero_fallback_reason,
                validation_metric: record.validation_metric,
            })?;
        }
        seq.end()
    }
}

impl Serialize for CompactLearningRecordView<'_> {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        let record = self.0;
        CompactLearningView {
            task: &record.task,
            skipped_identity_exposure_law: &record.skipped_identity_exposure_law,
            response_kind: &record.response_kind,
            library: &record.library,
            combiner: record.combiner,
            candidates: CompactCandidates(&record.candidates),
            combination: &record.combination,
            all_zero_fallback_reason: &record.all_zero_fallback_reason,
            validation_metric: record.validation_metric,
        }
        .serialize(out)
    }
}

struct CompactCandidates<'a>(&'a [CandidateRecord]);
struct CompactTuning<'a>(&'a [PenaltySelection]);

#[derive(Serialize)]
struct CompactLearningView<'a> {
    task: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    skipped_identity_exposure_law: &'a Option<String>,
    response_kind: &'a ResponseKind,
    library: &'a [Candidate],
    combiner: Combiner,
    candidates: CompactCandidates<'a>,
    combination: &'a EnsembleCombination,
    all_zero_fallback_reason: &'a Option<ReportLabel>,
    validation_metric: ReportLabel,
}

#[derive(Serialize)]
struct CompactCandidateView<'a> {
    validation_loss: Option<f64>,
    tuning: CompactTuning<'a>,
    failure: &'a Option<String>,
    weight: f64,
}

#[derive(Serialize)]
struct CompactPenaltyView<'a> {
    context: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    penalties: &'a Option<Vec<f64>>,
    losses: &'a [f64],
    selected: Option<f64>,
    failed_penalties: &'a [FailedPenalty],
}

impl Serialize for CompactTuning<'_> {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = out.serialize_seq(Some(self.0.len()))?;
        for penalty in self.0 {
            seq.serialize_element(&CompactPenaltyView {
                context: &penalty.context,
                penalties: &penalty.penalties,
                losses: &penalty.losses,
                selected: penalty.selected,
                failed_penalties: &penalty.failed_penalties,
            })?;
        }
        seq.end()
    }
}

impl Serialize for CompactCandidates<'_> {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = out.serialize_seq(Some(self.0.len()))?;
        for candidate in self.0 {
            seq.serialize_element(&CompactCandidateView {
                validation_loss: candidate.validation_loss,
                tuning: CompactTuning(&candidate.tuning),
                failure: &candidate.failure,
                weight: candidate.weight,
            })?;
        }
        seq.end()
    }
}

impl Serialize for CompactLearning<'_> {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = out.serialize_seq(Some(self.0.len()))?;
        for record in self.0 {
            seq.serialize_element(&CompactLearningView {
                task: &record.task,
                skipped_identity_exposure_law: &record.skipped_identity_exposure_law,
                response_kind: &record.response_kind,
                library: &record.library,
                combiner: record.combiner,
                candidates: CompactCandidates(&record.candidates),
                combination: &record.combination,
                all_zero_fallback_reason: &record.all_zero_fallback_reason,
                validation_metric: record.validation_metric,
            })?;
        }
        seq.end()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactPenaltyDef {
    context: String,
    #[serde(default)]
    fold_membership: CompactFoldMap,
    #[serde(default)]
    penalties: Option<Vec<f64>>,
    #[serde(deserialize_with = "penalty_losses")]
    losses: Vec<f64>,
    selected: Option<f64>,
    failed_penalties: Vec<FailedPenalty>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactCandidateDef {
    #[serde(default)]
    validation_predictions: CompactPredictionMap,
    validation_loss: Option<f64>,
    #[serde(default)]
    fits: Vec<FitRecord>,
    tuning: Vec<CompactPenaltyDef>,
    failure: Option<String>,
    weight: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactLearningDef {
    task: String,
    #[serde(default)]
    skipped_identity_exposure_law: Option<String>,
    response_kind: ResponseKind,
    #[serde(default)]
    library: Option<Vec<Candidate>>,
    #[serde(default)]
    library_id: Option<usize>,
    combiner: Combiner,
    #[serde(default)]
    inner_membership: CompactFoldMap,
    candidates: Vec<CompactCandidateDef>,
    combination: EnsembleCombination,
    #[serde(deserialize_with = "fallback_reason")]
    all_zero_fallback_reason: Option<ReportLabel>,
    #[serde(deserialize_with = "validation_metric")]
    validation_metric: ReportLabel,
}

pub(crate) fn read_learning_row_with_detail(
    raw: &RawValue,
    detail: ReportDetail,
) -> serde_json::Result<LearningRecord> {
    read_learning_row(raw, detail, &[])
}

fn read_learning_row(
    raw: &RawValue,
    detail: ReportDetail,
    libraries: &[Vec<Candidate>],
) -> serde_json::Result<LearningRecord> {
    if detail.is_full() {
        return serde_json::from_str(raw.get());
    }
    let compact: CompactLearningDef = serde_json::from_str(raw.get())?;
    let library = match (compact.library, compact.library_id) {
        (Some(lib), None) => lib,
        (None, Some(id)) => libraries
            .get(id)
            .cloned()
            .ok_or_else(|| serde::de::Error::custom(format!("library_id {id} out of range")))?,
        _ => {
            return Err(serde::de::Error::custom(
                "expected exactly one of library or library_id",
            ))
        }
    };
    Ok(LearningRecord {
        task: compact.task,
        skipped_identity_exposure_law: compact.skipped_identity_exposure_law,
        response_kind: compact.response_kind,
        library,
        combiner: compact.combiner,
        inner_membership: compact.inner_membership,
        candidates: compact
            .candidates
            .into_iter()
            .map(|c| CandidateRecord {
                validation_predictions: c.validation_predictions,
                validation_loss: c.validation_loss,
                fits: c.fits,
                tuning: c
                    .tuning
                    .into_iter()
                    .map(|p| PenaltySelection {
                        context: p.context,
                        fold_membership: p.fold_membership,
                        penalties: p.penalties,
                        losses: p.losses,
                        selected: p.selected,
                        failed_penalties: p.failed_penalties,
                    })
                    .collect(),
                failure: c.failure,
                weight: c.weight,
            })
            .collect(),
        combination: compact.combination,
        all_zero_fallback_reason: compact.all_zero_fallback_reason,
        validation_metric: compact.validation_metric,
    })
}

struct Runner<'a, const A: usize> {
    shared_cache: &'a FoldSharedCache,
    terminal_obs_cache: Option<&'a TerminalObsCache>,
    final_obs_digest: Option<&'a str>,
    shared_terminal_obs: bool,
    law_store: Option<(&'a LawStore, &'a LawCohort)>,
    law_recovery: LawRecovery,
    max_depth_built: usize,
    config: &'a PipelineConfig,
    is_continuous: bool,
    domain: &'a [i32],
    arms: [&'static str; A],
    policies: &'a [ArmPolicy; A],
    skip: &'a [bool],
    options: FitOptions,
    learning: Vec<LearningRecord>,
    thresholds: Vec<MultiWaveTrainingFactors>,
}

fn ordinary_fit(
    part: &MultiWavePartition<'_>,
    role: MultiWaveRole,
    spec: EnsembleSpec<'_>,
    task: &str,
    options: FitOptions,
) -> Result<(Ensemble, LearningRecord)> {
    fit_with(part, spec, task, task, options, &mut |p, _, score| {
        Ok(Views {
            train: p.training(role, None)?,
            score: score.then(|| p.score_rows(role, None)).transpose()?,
        })
    })
}

fn paired_exposure_fit(
    part: &MultiWavePartition<'_>,
    t: usize,
    shifted: &[Option<f64>],
    spec: EnsembleSpec<'_>,
    task: &str,
    options: FitOptions,
) -> Result<(Ensemble, LearningRecord)> {
    fit_with(part, spec, task, task, options, &mut |p, _, score| {
        Ok(Views {
            train: p.paired_exposure_training(t, shifted)?,
            score: score
                .then(|| p.paired_exposure_scoring(t, shifted))
                .transpose()?,
        })
    })
}

pub(crate) fn outer_path(waves: usize, fold: u16) -> String {
    if waves == 2 {
        format!("outer/{fold}/m1")
    } else {
        format!("outer/{fold}")
    }
}

pub(crate) fn indexed_task(waves: usize, path: &str, role: &str, t: usize) -> String {
    if waves == 2 {
        format!("{path}/{role}{}", t + 1)
    } else {
        format!("{path}/{role}/{}", t + 1)
    }
}

/// Hash ordered participant IDs and their held-out exposure vectors, including
/// null entries for rows outside the risk set or a deliberately skipped law.
pub(crate) fn exposure_law_digests<L>(
    laws: &BTreeMap<String, Vec<L>>,
    waves: usize,
    masses: impl Fn(&L) -> Option<&[f64]>,
) -> Vec<String> {
    (0..waves)
        .map(|t| {
            ordered_digest(&ordered_sequence(
                laws.iter()
                    .map(|(id, row)| (id, masses(&row[t]).filter(|g| !g.is_empty()))),
            ))
        })
        .collect()
}

impl<'a, const A: usize> Runner<'a, A> {
    fn task(&self, path: &str, role: &str, t: usize) -> String {
        indexed_task(self.skip.len(), path, role, t)
    }

    fn active_continuous_wave(&self, t: usize) -> Option<&'a ShiftedWave> {
        if !self.is_continuous {
            return None;
        }
        let active_arm = A - 1;
        let wave = &self.policies[active_arm].as_continuous()?.waves()[t];
        (!wave.is_identity()).then_some(wave)
    }

    fn partition_digest(&self, path: &str, part: &MultiWavePartition<'_>) -> String {
        self.shared_cache.partition_digest(
            path,
            self.config.root_seed,
            self.config.inner_folds,
            part.row_ids(Side::Training).len(),
            part.row_ids(Side::Validation).len(),
            || ordered_digest(&SIDES.map(|s| ordered_sequence(part.row_ids(s)))),
        )
    }

    fn risk_row_digest(
        &self,
        path: &str,
        side: usize,
        occasion: usize,
        view: &PredictionView<'_>,
    ) -> String {
        self.shared_cache.risk_row_digest(
            path,
            self.config.root_seed,
            self.config.inner_folds,
            side,
            occasion,
            view.len(),
            || ordered_digest(&ordered_sequence(view.row_ids())),
        )
    }

    fn arm_wave_is_identity(&self, a: usize, t: usize) -> bool {
        match &self.policies[a] {
            ArmPolicy::Discrete(kernels) => kernels[t].is_identity(),
            ArmPolicy::Continuous(cont) => cont.waves()[t].is_identity(),
        }
    }

    fn arm_stage_one_shift_digest(&self, a: usize, t: usize) -> Option<String> {
        match &self.policies[a] {
            ArmPolicy::Discrete(kernels) => {
                let kernel = &kernels[t];
                (!kernel.is_identity()).then(|| kernel.content_digest())
            }
            ArmPolicy::Continuous(cont) => cont.waves()[t].digest().map(str::to_owned),
        }
    }

    fn predict_earlier_arm(
        &self,
        a: usize,
        t: usize,
        model: &Ensemble,
        view: &PredictionView<'_>,
    ) -> Result<Vec<f64>> {
        let obs = predict(model, view, None)?;
        if obs.len() != view.len() {
            return Err(DataError("stage-one prediction count differs from the risk set").into());
        }
        let assigned = match &self.policies[a] {
            ArmPolicy::Discrete(kernels) => {
                let kernel = &kernels[t];
                (!kernel.is_identity())
                    .then(|| predict(model, view, Some(kernel)))
                    .transpose()?
            }
            ArmPolicy::Continuous(cont) => cont.waves()[t]
                .values()
                .map(|shifted| predict_continuous_shift(model, view, shifted))
                .transpose()?,
        };
        if let Some(sh) = assigned {
            if sh.len() != view.len() {
                return Err(DataError(
                    "stage-one shifted prediction count differs from the risk set",
                )
                .into());
            }
            let mut interleaved = Vec::with_capacity(view.len() * 2);
            for (o, s) in obs.into_iter().zip(sh) {
                interleaved.push(o);
                interleaved.push(s);
            }
            Ok(interleaved)
        } else {
            Ok(obs)
        }
    }

    fn laws(
        &mut self,
        part: &MultiWavePartition<'_>,
        path: &str,
        include_training: bool,
        start: usize,
    ) -> Result<[Laws; 2]> {
        let waves = self.skip.len();
        let domain = self.domain;
        let mut laws: [Laws; 2] = Default::default();
        let sides = SIDES
            .into_iter()
            .enumerate()
            .skip(usize::from(!include_training));
        for (s, side) in sides.clone() {
            laws[s] = part
                .row_ids(side)
                .map(|id| (id.into(), vec![None; waves]))
                .collect();
        }
        let partition_digest = self.partition_digest(path, part);
        for t in start..waves {
            let g_task = self.task(path, "g", t);
            let q_task = self.task(path, "q", t);
            let mut masses = None;
            let active_cont = self.active_continuous_wave(t);
            for role in [Role::Exposure(t), Role::Observation(t)] {
                let (task, kind, library, context_digest) = match role {
                    Role::Exposure(_) if self.skip[t] => continue,
                    Role::Exposure(_) if self.is_continuous => {
                        let wave = active_cont.expect("active continuous wave");
                        (
                            &g_task,
                            ResponseKind::Binary,
                            &self.config.exposure,
                            wave.digest(),
                        )
                    }
                    Role::Exposure(_) => (
                        &g_task,
                        ResponseKind::Categorical(domain.to_vec()),
                        &self.config.exposure,
                        None,
                    ),
                    _ => (
                        &q_task,
                        ResponseKind::Binary,
                        if t + 1 == waves {
                            self.config
                                .observation_r3
                                .as_ref()
                                .unwrap_or(&self.config.observation)
                        } else {
                            &self.config.observation
                        },
                        None,
                    ),
                };
                let spec = ensemble_spec(self.config, &kind, library);
                let shared = role != Role::Observation(waves - 1);
                // Persist both sides of cached exposure and observation laws so the same fit
                // serves positivity (including final_mask), T=1, depth-zero and nested estimation.
                let predict_training = include_training || self.law_store.is_some();
                let train_view = predict_training
                    .then(|| part.predict_on(Side::Training, role))
                    .transpose()?;
                let valid_view = part.predict_on(Side::Validation, role)?;
                let train_row_digest = train_view
                    .as_ref()
                    .map(|v| self.risk_row_digest(path, 0, t, v));
                let valid_row_digest = self.risk_row_digest(path, 1, t, &valid_view);
                let request = LawRequest {
                    role,
                    task,
                    spec,
                    partition_digest: &partition_digest,
                    context_digest,
                    shift_digest: None,
                    row_digests: [train_row_digest.as_deref(), Some(valid_row_digest.as_str())],
                    views: [train_view.as_ref(), Some(&valid_view)],
                };
                let fit = || {
                    let (model, record) = if role == Role::Exposure(t) && self.is_continuous {
                        let shifted = active_cont
                            .and_then(ShiftedWave::values)
                            .expect("continuous shift values");
                        paired_exposure_fit(part, t, shifted, spec, task, self.options.clone())?
                    } else {
                        ordinary_fit(part, role, spec, task, self.options.clone())?
                    };
                    request.predict(record, |view| predict(&model, view, None))
                };
                let spec_digest = if let Some(ctx) = context_digest {
                    ordered_digest(&(&spec, ctx))
                } else {
                    ordered_digest(&spec)
                };
                let wrap_shared = |err: EngineError| match err {
                    EngineError::Checkpoint { .. }
                    | EngineError::IncompatibleCheckpoint { .. }
                    | EngineError::SharedLaw(_)
                    | EngineError::Cancelled => err,
                    other if shared => EngineError::SharedLaw(Box::new(other)),
                    other => other,
                };
                let budget_ref = self.options.budget.as_deref();
                let fit = if shared {
                    let (fit, recovered) = self
                        .shared_cache
                        .get_or_fit(
                            task,
                            predict_training,
                            &partition_digest,
                            spec_digest,
                            self.options.detail,
                            budget_ref,
                            || {
                                if let Some((store, cohort)) = self.law_store {
                                    let mut elapsed = None;
                                    let res = store.get_or_fit(
                                        cohort,
                                        &request,
                                        self.options.detail,
                                        true,
                                        budget_ref,
                                        || {
                                            let started = Instant::now();
                                            let fit_res = fit();
                                            let secs = started.elapsed().as_secs_f64();
                                            if fit_res.is_err() {
                                                self.shared_cache.record_failed_attempt(secs);
                                            } else {
                                                elapsed = Some(secs);
                                            }
                                            fit_res
                                        },
                                    )?;
                                    Ok((res.0, res.1, elapsed))
                                } else {
                                    let started = Instant::now();
                                    let fit_res = fit();
                                    let secs = started.elapsed().as_secs_f64();
                                    match fit_res {
                                        Ok(f) => Ok((f, false, Some(secs))),
                                        Err(e) => {
                                            self.shared_cache.record_failed_attempt(secs);
                                            Err(e)
                                        }
                                    }
                                }
                            },
                        )
                        .map_err(wrap_shared)?;
                    if recovered {
                        self.law_recovery.record(role, waves);
                    }
                    fit
                } else if let (Some(cache), Some(obs_digest)) =
                    (self.terminal_obs_cache, self.final_obs_digest)
                {
                    let is_shared_terminal = self.shared_terminal_obs;
                    let (fit, recovered) = cache.get_or_fit(
                        obs_digest,
                        task,
                        predict_training,
                        &partition_digest,
                        spec_digest,
                        self.options.detail,
                        is_shared_terminal,
                        budget_ref,
                        || {
                            if let Some((store, cohort)) = self.law_store {
                                store.get_or_fit(
                                    cohort,
                                    &request,
                                    self.options.detail,
                                    is_shared_terminal,
                                    budget_ref,
                                    fit,
                                )
                            } else {
                                Ok((fit()?, false))
                            }
                        },
                    )?;
                    if recovered {
                        self.law_recovery.record(role, waves);
                    }
                    fit
                } else if let Some((store, cohort)) = self.law_store {
                    let (fit, recovered) = store.get_or_fit(
                        cohort,
                        &request,
                        self.options.detail,
                        self.shared_terminal_obs,
                        budget_ref,
                        fit,
                    )?;
                    if recovered {
                        self.law_recovery.record(role, waves);
                    }
                    fit
                } else {
                    fit()?
                };
                let mut record = (*fit.record).clone();
                if role == Role::Exposure(t) {
                    masses = Some(fit.predictions);
                } else {
                    record.skipped_identity_exposure_law = self.skip[t].then(|| g_task.clone());
                    for (s, side) in sides.clone() {
                        let view = part.predict_on(side, role)?;
                        let ids = self.risk_row_digest(path, s, t, &view);
                        let q = &fit.predictions[s];
                        let g = masses.as_ref().map(|p| &p[s]);
                        let exp_width = if self.is_continuous { 1 } else { domain.len() };
                        if g.is_some_and(|g| {
                            g.row_digest != ids || g.values.len() != view.len() * exp_width
                        }) {
                            return Err(EngineError::SharedLaw(Box::new(
                                DataError("law predictions differ from the partition risk set")
                                    .into(),
                            )));
                        }
                        if ids != q.row_digest || q.values.len() != view.len() {
                            return Err(wrap_shared(
                                DataError("law predictions differ from the partition risk set")
                                    .into(),
                            ));
                        }
                        for (i, id) in view.row_ids().enumerate() {
                            let (g_vec, p_shift) = if self.is_continuous {
                                (Vec::new(), g.map(|g| g.values[i]))
                            } else {
                                (
                                    g.map(|g| {
                                        g.values[i * domain.len()..(i + 1) * domain.len()].to_vec()
                                    })
                                    .unwrap_or_default(),
                                    None,
                                )
                            };
                            laws[s].get_mut(id).expect("partition row")[t] = Some(Law {
                                g: g_vec,
                                p_shift,
                                q: q.values[i],
                            });
                        }
                    }
                }
                self.learning.push(record);
            }
        }
        Ok(laws)
    }
}

#[derive(Clone, Copy)]
struct TargetPlan {
    start: usize,
    depth: usize,
    level: usize,
    outer: bool,
}

impl TargetPlan {
    fn fixed_tail(self, config: &PipelineConfig) -> bool {
        self.depth == 0
            && matches!(
                config.stage_one.as_slice(),
                [c] if !c.uses_penalty_cv() && !c.uses_auto_hal_path()
            )
    }

    fn child(self, waves: usize) -> Option<Self> {
        let depth = self.depth.checked_sub(1)?;
        let start = self.start + usize::from(self.outer);
        (start < waves).then_some(Self {
            start,
            depth,
            level: self.level + 1,
            outer: false,
        })
    }
}

/// Bound target-chain invocations, including distinct tuning folds during
/// candidate scoring and the final refit. Different penalties share each split.
fn planned_chain_count(config: &PipelineConfig, depth: usize) -> usize {
    target_chain_count(config.inner_folds, &config.stage_one, depth)
}

pub(crate) fn target_chain_count(inner_folds: u16, library: &[Candidate], depth: usize) -> usize {
    let inner = usize::from(inner_folds);
    let mut penalty_folds: std::collections::BTreeSet<usize> = library
        .iter()
        .filter_map(|c| c.penalty_grid.as_ref())
        .map(|g| usize::from(g.folds))
        .collect();
    if library.iter().any(Candidate::uses_auto_hal_path) {
        penalty_folds.insert(inner);
    }
    let penalty: usize = penalty_folds.into_iter().sum();
    let mut previous = 1usize;
    let mut count = 1usize; // the outer partition
    for _ in 0..depth {
        let next = 1usize
            .saturating_add((inner + penalty).saturating_mul(count))
            .saturating_add(inner.saturating_mul(penalty).saturating_mul(previous));
        previous = count;
        count = next;
    }
    count
}

fn check_chain_budget(config: &PipelineConfig, depth: usize) -> Result<()> {
    const LIMIT: usize = 1024;
    let count = planned_chain_count(config, depth);
    if count > LIMIT {
        return Err(EngineError::Invalid(format!(
            "planned target chains exceed {LIMIT} per outer fold at nesting depth {depth}"
        )));
    }
    Ok(())
}

struct Chain<const A: usize> {
    targets: SplitTargets<A>,
    laws: Laws,
    predictions: Predictions<A>,
}

fn task_views<'a, const A: usize>(
    p: &MultiWavePartition<'a>,
    t: usize,
    arm: usize,
    train: &ArmTargets<A>,
    valid: Option<&ArmTargets<A>>,
) -> Result<Views<'a, usize>> {
    let role = Role::Outcome(t);
    Ok(Views {
        train: p.training(role, Some(&train[arm]))?,
        score: valid
            .map(|v| p.score_rows(role, Some(&v[arm])))
            .transpose()?,
    })
}

/// Join disjoint child validation responses using the canonical participant identities.
fn join_targets<const A: usize>(
    children: &BTreeMap<String, SplitTargets<A>>,
    path: &str,
    folds: u16,
    t: usize,
) -> Result<ArmTargets<A>> {
    let mut joined: ArmTargets<A> = empty_targets();
    for f in 0..folds {
        let child = children
            .get(&format!("{path}/inner/{f}"))
            .ok_or(DataError("missing nested target split"))?;
        for (out, held_out) in joined.iter_mut().zip(&child[t][1]) {
            for (id, &v) in held_out {
                if out.insert(id.clone(), v).is_some() {
                    return Err(DataError("duplicate nested target participant").into());
                }
            }
        }
    }
    Ok(joined)
}

// only reached exposures enter the split. a response must exist in training
// for each shifted destination at which the fitted regression is evaluated.
pub(crate) fn unsupported_destination<R>(
    rows: &[Vec<R>; 2],
    kernel: &TransitionKernel,
    include_training: bool,
    exposure: impl Fn(&R) -> Option<i32>,
    completed: impl Fn(&R) -> bool,
) -> Result<Option<i32>> {
    if kernel.is_identity() {
        return Ok(None);
    }
    let mut observed = BTreeSet::new();
    for row in &rows[0] {
        if completed(row) {
            observed.insert(exposure(row).expect("observed response requires exposure"));
            if observed.len() == kernel.domain().len() {
                return Ok(None);
            }
        }
    }
    let sources = rows
        .each_ref()
        .map(|side| side.iter().filter_map(&exposure).collect::<BTreeSet<_>>());
    // a held-out row may already be at a destination to which the
    // policy moves another reached level in the training split.
    let mut shifted = BTreeSet::new();
    for &source in sources[0].union(&sources[1]) {
        for (level, _) in kernel.destinations(source)? {
            if level != source && !observed.contains(&level) {
                shifted.insert(level);
            }
        }
    }
    for &source in sources[usize::from(!include_training)..].iter().flatten() {
        for (level, _) in kernel.destinations(source)? {
            if shifted.contains(&level) {
                return Ok(Some(level));
            }
        }
    }
    Ok(None)
}

impl<const A: usize> Runner<'_, A> {
    fn target_steps(
        &mut self,
        rows: &[Vec<MultiWaveRow<'_>>; 2],
        laws: &[Laws; 2],
        path: &str,
        plan: TargetPlan,
        start: usize,
    ) -> Result<StepRows<A>> {
        let scope = CapScope::Training(path.into());
        let mut steps: StepRows<A> = empty_step_rows();
        for (a, &arm) in self.arms.iter().enumerate() {
            let window = |trim: Trim| {
                if !self.config.trim.is_trimmed() {
                    FactorWindow::UncappedFrom(start)
                } else if self.config.trim.scope().is_per_occasion() {
                    FactorWindow::TrimFrom { start, trim }
                } else {
                    FactorWindow::WholeTrim(trim)
                }
            };
            let train = multi_wave_arm_factor_window(
                &rows[0],
                &laws[0],
                &self.policies[a],
                self.skip,
                arm,
                &scope,
                window(self.config.trim),
            )?;
            let cap = train.cap.as_ref();
            let apply = |raw: &MultiWaveArmFactors<'_>| -> Result<Vec<Vec<f64>>> {
                raw.steps
                    .iter()
                    .map(|row| {
                        row.iter()
                            .enumerate()
                            .map(|(t, &v)| match cap {
                                Some(c) => Ok(c.apply_at(t, v)?.value()),
                                None => Ok(v.value()),
                            })
                            .collect()
                    })
                    .collect()
            };
            if plan.depth == 0 {
                steps[0][a] = apply(&train)?;
            }
            if !plan.outer {
                let valid = multi_wave_arm_factor_window(
                    &rows[1],
                    &laws[1],
                    &self.policies[a],
                    self.skip,
                    arm,
                    &scope,
                    window(Trim::UNTRIMMED),
                )?;
                steps[1][a] = apply(&valid)?;
            }
            self.thresholds.push(MultiWaveTrainingFactors {
                first_occasion: start + 1,
                context: path.into(),
                arm,
                threshold: cap.and_then(PooledCap::shared_threshold),
                raw_digest: ordered_digest(&ordered_sequence(
                    rows[0].iter().zip(&train.steps).map(|(r, steps)| {
                        (r.id, ordered_sequence(steps.iter().map(|s| s.value())))
                    }),
                )),
                support: train.support,
            });
        }
        Ok(steps)
    }

    // Preflight both sides of terminal learner folds throughout the mandatory
    // target tree. Additional penalty partitions are checked when requested.
    fn check_splits(
        &self,
        part: &MultiWavePartition<'_>,
        path: &str,
        plan: TargetPlan,
    ) -> Result<()> {
        let waves = self.skip.len();
        let terminal = self.task(path, "m", waves - 1);
        let splits = part
            .nested_folds(self.config.inner_folds, self.config.root_seed, &terminal)
            .map_err(|e| EngineError::Invalid(format!("{terminal}: {e}")))?;
        for f in 0..self.config.inner_folds {
            let split = splits.partition(f)?;
            for (side, label) in [
                (Side::Training, "training"),
                (Side::Validation, "validation"),
            ] {
                if !split.has_terminal_response(side) {
                    return Err(EngineError::Invalid(format!(
                        "{terminal}/inner/{f}: empty terminal {label} risk set"
                    )));
                }
            }
        }
        if let Some(child) = plan.child(waves) {
            let splits = part.nested_folds(self.config.inner_folds, self.config.root_seed, path)?;
            for f in 0..self.config.inner_folds {
                self.check_splits(&splits.partition(f)?, &format!("{path}/inner/{f}"), child)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_earlier_arm(
        &self,
        part: &MultiWavePartition<'_>,
        path: &str,
        plan: TargetPlan,
        t: usize,
        a: usize,
        name: &str,
        train: &ArmTargets<A>,
        children: &BTreeMap<String, SplitTargets<A>>,
        options: FitOptions,
    ) -> Result<(Ensemble, LearningRecord)> {
        let config = self.config;
        let role = Role::Outcome(t);
        let spec = ensemble_spec(config, &ResponseKind::Real, &config.stage_one);
        if plan.fixed_tail(config) {
            fit_fixed_target(
                &part.training(role, Some(&train[a]))?,
                spec,
                name,
                options.detail,
                options.cancel.as_deref(),
            )
        } else {
            fit_with(part, spec, path, name, options, &mut |p, key, score| {
                if !score {
                    return task_views(p, t, a, train, None);
                }
                if plan.depth == 0 {
                    return task_views(p, t, a, train, Some(train));
                }
                let pair = &children[key][t + 1];
                task_views(p, t, a, &pair[0], Some(&pair[1]))
            })
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn fit_earlier_with_cache(
        &mut self,
        part: &MultiWavePartition<'_>,
        path: &str,
        plan: TargetPlan,
        t: usize,
        include_training: bool,
        train: &ArmTargets<A>,
        children: &mut BTreeMap<String, SplitTargets<A>>,
    ) -> Result<([Option<Arc<[LawPredictions; 2]>>; A], Vec<Ensemble>)> {
        let config = self.config;
        let waves = self.skip.len();
        let role = Role::Outcome(t);
        let spec = ensemble_spec(config, &ResponseKind::Real, &config.stage_one);
        let names: [String; A] = self.arms.map(|arm| {
            if waves == 2 {
                format!("{path}/{arm}")
            } else {
                format!("{}/{arm}", self.task(path, "m", t))
            }
        });
        let options = self.options.clone();
        let untuned = plan.fixed_tail(config)
            || plan.depth == 0
            || config
                .stage_one
                .iter()
                .all(|c| !c.uses_penalty_cv() && !c.uses_auto_hal_path());

        if let Some((store, cohort)) = self.law_store.filter(|_| untuned) {
            let partition_digest = self.partition_digest(path, part);
            let train_view = include_training
                .then(|| part.predict_on(Side::Training, role))
                .transpose()?;
            let valid_view = part.predict_on(Side::Validation, role)?;
            let train_row_digest = train_view
                .as_ref()
                .map(|v| self.risk_row_digest(path, 0, t, v));
            let valid_row_digest = self.risk_row_digest(path, 1, t, &valid_view);
            let row_digests = [train_row_digest.as_deref(), Some(valid_row_digest.as_str())];
            let views = [train_view.as_ref(), Some(&valid_view)];

            let mut context_digests = Vec::with_capacity(A);
            let mut shift_digests = Vec::with_capacity(A);
            for a in 0..A {
                let child_arm: Vec<_> = if plan.depth > 0 {
                    (0..config.inner_folds)
                        .map(|f| {
                            let key = format!("{path}/inner/{f}");
                            let pair = &children[&key][t + 1];
                            (
                                f,
                                ordered_sequence(
                                    pair[0][a].iter().map(|(id, v)| (id.as_str(), v.to_bits())),
                                ),
                                ordered_sequence(
                                    pair[1][a].iter().map(|(id, v)| (id.as_str(), v.to_bits())),
                                ),
                            )
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                context_digests.push(ordered_digest(&(
                    plan.depth,
                    plan.fixed_tail(config),
                    ordered_sequence(train[a].iter().map(|(id, v)| (id.as_str(), v.to_bits()))),
                    child_arm,
                )));
                shift_digests.push(self.arm_stage_one_shift_digest(a, t));
            }

            let mut requests = Vec::with_capacity(A);
            for a in 0..A {
                requests.push(LawRequest {
                    role,
                    task: &names[a],
                    spec,
                    partition_digest: &partition_digest,
                    context_digest: Some(&context_digests[a]),
                    shift_digest: shift_digests[a].as_deref(),
                    row_digests,
                    views,
                });
            }

            let mut saved_arms: [Option<Arc<[LawPredictions; 2]>>; A] =
                std::array::from_fn(|_| None);
            let mut arm_records: Vec<Option<LearningRecord>> = vec![None; A];
            let mut missed = Vec::new();
            for a in 0..A {
                if let Some(saved) = store.try_load(cohort, &requests[a], options.detail)? {
                    self.law_recovery
                        .record_stage_one(role, waves, shift_digests[a].is_some());
                    arm_records[a] = Some((*saved.record).clone());
                    saved_arms[a] = Some(saved.predictions);
                } else {
                    missed.push(a);
                }
            }

            if !missed.is_empty() {
                let fits = if missed.len() == 1 {
                    let a = missed[0];
                    vec![self.fit_earlier_arm(
                        part,
                        path,
                        plan,
                        t,
                        a,
                        &names[a],
                        train,
                        children,
                        options.clone(),
                    )?]
                } else {
                    let slots = options.threads.min(missed.len());
                    let jobs: Vec<(usize, usize)> = missed.iter().copied().enumerate().collect();
                    map_ordered_budgeted(jobs, slots, options.budget.as_deref(), |(idx, a)| {
                        let arm_threads = thread_budget(options.threads, slots, idx);
                        self.fit_earlier_arm(
                            part,
                            path,
                            plan,
                            t,
                            a,
                            &names[a],
                            train,
                            children,
                            FitOptions {
                                threads: arm_threads,
                                ..options.clone()
                            },
                        )
                    })?
                    .into_iter()
                    .collect::<Result<Vec<_>>>()?
                };
                for (a, (model, record)) in missed.into_iter().zip(fits) {
                    let fit = requests[a]
                        .predict(record, |view| self.predict_earlier_arm(a, t, &model, view))?;
                    store.save_fitted(cohort, &requests[a], options.detail, &fit)?;
                    arm_records[a] = Some((*fit.record).clone());
                    saved_arms[a] = Some(fit.predictions);
                }
            }
            for rec in arm_records {
                self.learning.push(rec.expect("stage-one arm record"));
            }
            return Ok((saved_arms, Vec::new()));
        }

        let fits = if untuned && A == 1 {
            vec![self.fit_earlier_arm(part, path, plan, t, 0, &names[0], train, children, options)?]
        } else if untuned {
            map_ordered_budgeted(
                (0..A).collect(),
                options.threads.min(A),
                options.budget.as_deref(),
                |a| {
                    let arm_threads = thread_budget(options.threads, options.threads.min(A), a);
                    self.fit_earlier_arm(
                        part,
                        path,
                        plan,
                        t,
                        a,
                        &names[a],
                        train,
                        children,
                        FitOptions {
                            threads: arm_threads,
                            ..options.clone()
                        },
                    )
                },
            )?
            .into_iter()
            .collect::<Result<Vec<_>>>()?
        } else {
            let mut fits = Vec::new();
            for (a, name) in names.iter().enumerate() {
                fits.push(fit_with(
                    part,
                    spec,
                    path,
                    name,
                    FitOptions {
                        recursive_targets: true,
                        ..options.clone()
                    },
                    &mut |p, key, score| {
                        if !score {
                            return task_views(p, t, a, train, None);
                        }
                        if !children.contains_key(key) {
                            let owner = key
                                .rsplit_once("/penalty/")
                                .ok_or(DataError("unknown target split"))?
                                .0;
                            let mut child =
                                plan.child(waves).ok_or(DataError("missing target plan"))?;
                            if owner != path {
                                // Fit on the penalty training side even when nesting ends here.
                                if !children.contains_key(owner) {
                                    return Err(DataError("missing candidate split").into());
                                }
                                child = child.child(waves).unwrap_or(child);
                            }
                            self.check_splits(p, key, child)?;
                            let next = self.chain(p, key, child)?;
                            children.insert(key.into(), next.targets);
                        }
                        let pair = &children[key][t + 1];
                        task_views(p, t, a, &pair[0], Some(&pair[1]))
                    },
                )?);
            }
            fits
        };
        let mut models = Vec::with_capacity(fits.len());
        for (model, record) in fits {
            models.push(model);
            self.learning.push(record);
        }
        Ok((std::array::from_fn(|_| None), models))
    }

    /// Fit the suffix on one training partition. All scoring responses, including
    /// responses used to choose penalties, are constructed within this split tree.
    fn terminal_predictions(
        &mut self,
        part: &MultiWavePartition<'_>,
        path: &str,
        task: &str,
        spec: EnsembleSpec<'_>,
        include_training: bool,
    ) -> Result<LawFit> {
        let (store, cohort) = self.law_store.expect("terminal prediction store");
        let waves = self.skip.len();
        let role = Role::Outcome(waves - 1);
        let partition_digest = self.partition_digest(path, part);
        let train_view = include_training
            .then(|| part.predict_on(Side::Training, role))
            .transpose()?;
        let valid_view = part.predict_on(Side::Validation, role)?;
        let train_row_digest = train_view
            .as_ref()
            .map(|v| self.risk_row_digest(path, 0, waves - 1, v));
        let valid_row_digest = self.risk_row_digest(path, 1, waves - 1, &valid_view);
        let row_digests = [train_row_digest.as_deref(), Some(valid_row_digest.as_str())];
        if self.is_continuous {
            let active_wave = self.active_continuous_wave(waves - 1);
            let ctx = active_wave
                .and_then(ShiftedWave::digest)
                .unwrap_or("natural");
            let request = LawRequest {
                role,
                task,
                spec,
                partition_digest: &partition_digest,
                context_digest: Some(ctx),
                shift_digest: None,
                row_digests,
                views: [train_view.as_ref(), Some(&valid_view)],
            };
            let (fit, recovered) = store.get_or_fit(
                cohort,
                &request,
                self.options.detail,
                false,
                self.options.budget.as_deref(),
                || {
                    let (model, record) =
                        ordinary_fit(part, role, spec, task, self.options.clone())?;
                    request.predict(record, |view| {
                        let obs = predict(&model, view, None)?;
                        if obs.len() != view.len() {
                            return Err(DataError(
                                "terminal prediction count differs from the risk set",
                            )
                            .into());
                        }
                        if let Some(shifted) = active_wave.and_then(ShiftedWave::values) {
                            let sh = predict_continuous_shift(&model, view, shifted)?;
                            if sh.len() != view.len() {
                                return Err(DataError(
                                    "terminal shifted prediction count differs from the risk set",
                                )
                                .into());
                            }
                            let mut interleaved = Vec::with_capacity(view.len() * 2);
                            for (o, s) in obs.into_iter().zip(sh) {
                                interleaved.push(o);
                                interleaved.push(s);
                            }
                            Ok(interleaved)
                        } else {
                            Ok(obs)
                        }
                    })
                },
            )?;
            if recovered {
                self.law_recovery.record(role, waves);
            }
            return Ok(fit);
        }
        let request = LawRequest {
            role,
            task,
            spec,
            partition_digest: &partition_digest,
            context_digest: None,
            shift_digest: None,
            row_digests,
            views: [train_view.as_ref(), Some(&valid_view)],
        };
        let domain = self.domain;
        if self.policies.iter().any(|arm| {
            arm.as_discrete()
                .is_none_or(|k| k[waves - 1].domain() != domain)
        }) {
            return Err(
                DataError("terminal grid domain differs from the cohort exposure domain").into(),
            );
        }
        let (fit, recovered) = store.get_or_fit(
            cohort,
            &request,
            self.options.detail,
            false,
            self.options.budget.as_deref(),
            || {
                let (model, record) = ordinary_fit(part, role, spec, task, self.options.clone())?;
                request.predict(record, |view| {
                    // Store one scalar per participant and possible destination level.
                    // Earlier targets and policy averaging happen outside the store.
                    let mut values = vec![0.0; view.len() * domain.len()];
                    for (d, &level) in domain.iter().enumerate() {
                        let assign =
                            TransitionKernel::deterministic(domain, vec![level; domain.len()])?;
                        let predicted = predict(&model, view, Some(&assign))?;
                        if predicted.len() != view.len() {
                            return Err(DataError(
                                "terminal prediction count differs from the risk set",
                            )
                            .into());
                        }
                        for (row, value) in values.chunks_exact_mut(domain.len()).zip(predicted) {
                            row[d] = value;
                        }
                    }
                    Ok(values)
                })
            },
        )?;
        if recovered {
            self.law_recovery.record(role, waves);
        }
        Ok(fit)
    }

    // a model can predict at a reached exposure even when nobody at that level
    // has a response for the regression. check each split that evaluates a policy.
    fn check_outcome_support(
        &self,
        rows: &[Vec<MultiWaveRow<'_>>; 2],
        path: &str,
        t: usize,
        include_training: bool,
    ) -> Result<()> {
        if self.is_continuous {
            return Ok(());
        }
        for (arm, policy) in self.arms.iter().zip(self.policies) {
            let kernel = &policy.as_discrete().expect("discrete policy")[t];
            if let Some(level) = unsupported_destination(
                rows,
                kernel,
                include_training,
                |row| row.exposure[t],
                |row| row.observed[t + 1],
            )? {
                return Err(EngineError::Invalid(format!(
                    "{path}/{arm}: policy-demanded level unseen in outcome training fold at occasion {} (level {level})",
                    t + 1
                )));
            }
        }
        Ok(())
    }

    fn chain(
        &mut self,
        part: &MultiWavePartition<'_>,
        path: &str,
        plan: TargetPlan,
    ) -> Result<Chain<A>> {
        let TargetPlan {
            start,
            depth,
            outer,
            level,
        } = plan;
        self.max_depth_built = self.max_depth_built.max(level);
        let waves = self.skip.len();
        let config = self.config;
        let train_predictions = depth == 0 && (!outer || waves > 1);
        let rows = SIDES.map(|s| part.baseline_rows(s).collect::<Vec<_>>());
        if !rows[0].iter().any(|r| r.observed[waves]) {
            return Err(EngineError::Invalid(format!(
                "{path}: empty terminal training risk set"
            )));
        }
        let law_start = if !config.trim.is_trimmed() || config.trim.scope().is_per_occasion() {
            start
        } else {
            0
        };
        let need_steps = train_predictions || !outer;
        let mut laws = self.laws(part, path, need_steps, law_start)?;
        let steps = if need_steps {
            self.target_steps(&rows, &laws, path, plan, law_start)?
        } else {
            empty_step_rows()
        };
        let held_out_laws = if outer {
            std::mem::take(&mut laws[1])
        } else {
            Laws::new()
        };
        drop(laws);
        // One suffix per child supplies targets for all earlier regressions and all arms.
        let child_plan = plan.child(waves);
        let mut children = BTreeMap::new();
        if let Some(child_plan) = child_plan {
            let splits = part.nested_folds(config.inner_folds, config.root_seed, path)?;
            for f in 0..config.inner_folds {
                let key = format!("{path}/inner/{f}");
                let next = self.chain(&splits.partition(f)?, &key, child_plan)?;
                children.insert(key, next.targets);
            }
        }
        let mut targets: SplitTargets<A> = (0..=waves).map(|_| empty_split_targets()).collect();
        let mut predictions: Predictions<A> = if outer {
            rows[1]
                .iter()
                .map(|r| (r.id.into(), vec![[None; A]; waves]))
                .collect()
        } else {
            BTreeMap::new()
        };
        for (s, side_rows) in rows.iter().enumerate() {
            if (s == 0 && train_predictions) || (s == 1 && !outer) {
                for row in side_rows {
                    if let Some(y) = row.outcome {
                        for arm in &mut targets[waves][s] {
                            arm.insert(row.id.into(), y);
                        }
                    }
                }
            }
        }
        for t in (start..waves).rev() {
            let role = Role::Outcome(t);
            let terminal = t + 1 == waves;
            let joined = (!terminal && depth > 0)
                .then(|| join_targets(&children, path, config.inner_folds, t + 1))
                .transpose()?;
            let mut models = Vec::new();
            let mut saved_terminal = None;
            let mut saved_earlier: [Option<Arc<[LawPredictions; 2]>>; A] =
                std::array::from_fn(|_| None);
            let include_training = train_predictions && (!outer || t != start);
            self.check_outcome_support(&rows, path, t, include_training)?;
            if terminal {
                let kind = match config.outcome_kind {
                    OutcomeKind::Continuous => ResponseKind::Real,
                    OutcomeKind::Binary => ResponseKind::Binary,
                };
                let spec = ensemble_spec(config, &kind, &config.terminal);
                let task = self.task(path, "m", t);
                if self.law_store.is_some() {
                    let fit =
                        self.terminal_predictions(part, path, &task, spec, include_training)?;
                    self.learning.push((*fit.record).clone());
                    saved_terminal = Some(fit.predictions);
                } else {
                    let (model, record) =
                        ordinary_fit(part, role, spec, &task, self.options.clone())?;
                    self.learning.push(record);
                    models.push(model);
                }
            } else {
                let train = joined.as_ref().unwrap_or(&targets[t + 1][0]);
                let (arm_preds, fitted_models) = self.fit_earlier_with_cache(
                    part,
                    path,
                    plan,
                    t,
                    include_training,
                    train,
                    &mut children,
                )?;
                saved_earlier = arm_preds;
                models = fitted_models;
            }
            for (s, side) in SIDES
                .into_iter()
                .enumerate()
                .skip(usize::from(!include_training))
            {
                let view = part.predict_on(side, role)?;
                let reached = rows[s].iter().enumerate().filter(|(_, r)| r.observed[t]);
                if reached.clone().map(|(_, row)| row.id).ne(view.row_ids()) {
                    return Err(
                        DataError("prediction rows differ from the occasion risk set").into(),
                    );
                }
                let mut observed = Vec::new();
                for a in 0..A {
                    let assigned = if let Some(saved) = &saved_terminal {
                        match &self.policies[a] {
                            ArmPolicy::Discrete(kernels) => {
                                let kernel = &kernels[t];
                                let width = self.domain.len();
                                let grids = saved[s].values.chunks_exact(width);
                                // The risk-set check above binds the source rows to the view.
                                if grids.len() != view.len() || !grids.remainder().is_empty() {
                                    return Err(DataError(
                                        "terminal prediction grids differ from the risk set",
                                    )
                                    .into());
                                }
                                let source_indices = reached.clone().map(|(_, row)| {
                                    kernel.index(row.exposure[t].expect("reached exposure"))
                                });
                                if a == 0 {
                                    observed = grids
                                        .clone()
                                        .zip(source_indices.clone())
                                        .map(|(grid, source)| Ok(grid[source?]))
                                        .collect::<Result<_>>()?;
                                }
                                if kernel.is_identity() {
                                    None
                                } else {
                                    Some(
                                        grids
                                            .zip(source_indices)
                                            .map(|(grid, source)| {
                                                Ok(pushforward_terminal(grid, source?, kernel))
                                            })
                                            .collect::<Result<_>>()?,
                                    )
                                }
                            }
                            ArmPolicy::Continuous(cont) => {
                                let wave = &cont.waves()[t];
                                let has_active_shift = self.active_continuous_wave(t).is_some();
                                let width = if has_active_shift { 2 } else { 1 };
                                let pairs = saved[s].values.chunks_exact(width);
                                if pairs.len() != view.len() || !pairs.remainder().is_empty() {
                                    return Err(DataError(
                                        "terminal continuous predictions differ from the risk set",
                                    )
                                    .into());
                                }
                                if a == 0 {
                                    observed = pairs.clone().map(|pair| pair[0]).collect();
                                }
                                if wave.is_identity() {
                                    None
                                } else {
                                    Some(pairs.map(|pair| pair[1]).collect())
                                }
                            }
                        }
                    } else if let Some(saved_arm) = &saved_earlier[a] {
                        let saved = &saved_arm[s];
                        if self.arm_wave_is_identity(a, t) {
                            if saved.values.len() != view.len() {
                                return Err(DataError(
                                    "stage-one predictions differ from the risk set",
                                )
                                .into());
                            }
                            observed = saved.values.clone();
                            None
                        } else {
                            let (pairs, remainder) = saved.values.as_chunks::<2>();
                            if pairs.len() != view.len() || !remainder.is_empty() {
                                return Err(DataError(
                                    "stage-one shifted predictions differ from the risk set",
                                )
                                .into());
                            }
                            observed = pairs.iter().map(|pair| pair[0]).collect();
                            Some(pairs.iter().map(|pair| pair[1]).collect())
                        }
                    } else {
                        let model = if terminal { &models[0] } else { &models[a] };
                        if !terminal || a == 0 {
                            observed = predict(model, &view, None)?;
                        }
                        match &self.policies[a] {
                            ArmPolicy::Discrete(kernels) => {
                                let kernel = &kernels[t];
                                if kernel.is_identity() {
                                    None
                                } else {
                                    Some(predict(model, &view, Some(kernel))?)
                                }
                            }
                            ArmPolicy::Continuous(cont) => {
                                let wave = &cont.waves()[t];
                                if let Some(shifted) = wave.values() {
                                    Some(predict_continuous_shift(model, &view, shifted)?)
                                } else {
                                    None
                                }
                            }
                        }
                    };
                    for (j, (i, row)) in reached.clone().enumerate() {
                        let id = row.id;
                        let natural = observed[j];
                        let shift = assigned.as_ref().map_or(natural, |v| v[j]);
                        if outer && s == 1 {
                            predictions.get_mut(id).expect("held-out row")[t][a] =
                                Some([natural, shift]);
                        } else {
                            let next = targets[t + 1][s][a].get(id).copied();
                            let value = backward_step(
                                Some(shift),
                                steps[s][a][i][t - law_start],
                                next,
                                Some(natural),
                            )?;
                            targets[t][s][a].insert(id.into(), value);
                        }
                    }
                }
            }

            // Child V_(t+1) has served the last regression that can use it.
            if let Some(joined) = joined.filter(|_| !outer) {
                targets[t + 1][0] = joined;
            }
            for split in children.values_mut() {
                if let Some(used) = split.get_mut(t + 1) {
                    *used = empty_split_targets();
                }
            }
        }
        if !outer && depth > 0 {
            targets[start][0] = join_targets(&children, path, config.inner_folds, start)?;
        }
        targets.truncate(waves); // the terminal response is local to this regression chain
        Ok(Chain {
            targets,
            predictions,
            laws: held_out_laws,
        })
    }
}

// Keep the same destination order and one-hot arithmetic as direct prediction.
fn pushforward_terminal(grid: &[f64], source: usize, kernel: &TransitionKernel) -> f64 {
    let mut shifted = 0.0;
    for (d, &value) in grid.iter().enumerate() {
        let weight = kernel.probability(source, d);
        if weight == 1.0 {
            shifted = value;
        } else if weight > 0.0 {
            shifted += weight * value;
        }
    }
    shifted
}

impl MultiWaveRunInput {
    pub fn run(self) -> Result<MultiWaveRunReport> {
        self.run_with_options(&PipelineOptions::default())
    }

    pub fn run_with_options(self, options: &PipelineOptions) -> Result<MultiWaveRunReport> {
        if self.schema_version != 2 {
            return Err(DataError("unsupported multi-wave schema").into());
        }
        if options.continue_on_outcome_error {
            return Err(EngineError::Invalid(
                "--continue-on-outcome-error applies only to schema version 2 batches".into(),
            ));
        }
        let started = Instant::now();
        let cohort = MultiWaveCohort::new(self.cohort)?;
        let config = &self.config.fitting;
        let plan = MultiWavePlan::new(&cohort, [&self.natural, &self.shift], &self.config)?;
        plan.check_budget(config)?;
        validate_outcome_for_waves(config, cohort.occasions() >= 2, cohort.observed_outcomes())?;
        let folds = cohort.assign_folds(config.outer_folds, config.root_seed)?;
        let caches: Vec<_> = (0..config.outer_folds).map(|_| None).collect();
        let store = resolve_single_law_store_dir(
            options.checkpoint_dir.as_deref(),
            options.law_store_dir.as_deref(),
        )?
        .map(LawStore::open)
        .transpose()?;
        self.config
            .run_on_folds(
                &cohort,
                &plan,
                &folds,
                &caches,
                None,
                false,
                store.as_ref(),
                None,
                false,
                None,
                started,
            )
            .map(|(report, _, _)| report)
    }
}

impl MultiWaveSingleArmRunInput {
    pub fn run(self) -> Result<MultiWaveSingleArmRunReport> {
        self.run_with_options(&PipelineOptions::default())
    }

    pub fn run_with_options(
        self,
        options: &PipelineOptions,
    ) -> Result<MultiWaveSingleArmRunReport> {
        if self.schema_version != 2 {
            return Err(DataError("unsupported multi-wave schema").into());
        }
        if options.continue_on_outcome_error {
            return Err(EngineError::Invalid(
                "--continue-on-outcome-error applies only to schema version 2 batches".into(),
            ));
        }
        let started = Instant::now();
        let cohort = MultiWaveCohort::new(self.cohort)?;
        let config = &self.config.base.fitting;
        let plan = MultiWavePlan::<1>::new_single(&cohort, &self.policy, &self.config)?;
        plan.check_budget(config)?;
        validate_outcome_for_waves(config, cohort.occasions() >= 2, cohort.observed_outcomes())?;
        let folds = cohort.assign_folds(config.outer_folds, config.root_seed)?;
        let caches: Vec<_> = (0..config.outer_folds).map(|_| None).collect();
        let store = resolve_single_law_store_dir(
            options.checkpoint_dir.as_deref(),
            options.law_store_dir.as_deref(),
        )?
        .map(LawStore::open)
        .transpose()?;
        self.config
            .run_on_folds(
                &cohort,
                &plan,
                &folds,
                &caches,
                None,
                false,
                store.as_ref(),
                None,
                false,
                None,
                started,
            )
            .map(|(report, _, _)| report)
    }
}

pub(crate) struct MultiWavePlan<'a, const A: usize = 2> {
    arms: [&'static str; A],
    images: [&'a MultiWavePolicyImages; A],
    policies: [ArmPolicy; A],
    is_continuous: bool,
    skip: Vec<bool>,
    depth: usize,
}

fn check_continuous_exposure_library(config: &PipelineConfig, skip: &[bool]) -> Result<()> {
    if skip.contains(&false)
        && config
            .exposure
            .iter()
            .any(|c| c.algorithm.is_categorical_only())
    {
        return Err(DataError(
            "continuous exposure density-ratio classification requires binary learners (multinomial and proportional_odds are unsupported)",
        )
        .into());
    }
    Ok(())
}

impl<'a> MultiWavePlan<'a, 2> {
    pub(crate) fn new(
        cohort: &MultiWaveCohort,
        images: [&'a MultiWavePolicyImages; 2],
        settings: &MultiWaveRunConfig,
    ) -> Result<Self> {
        let waves = cohort.occasions();
        if !(1..=MAX_OCCASIONS).contains(&waves) {
            return Err(
                DataError("expected 1 to 64 exposure occasions for paired estimation").into(),
            );
        }
        let config = &settings.fitting;
        let depth = settings.nesting_depth_limit.unwrap_or((waves - 1).min(1));
        if depth >= waves {
            return Err(DataError("nesting depth must be between zero and T minus one").into());
        }
        let is_continuous = cohort.is_continuous();
        let policies = [
            images[0].resolve_arm(cohort)?,
            images[1].resolve_arm(cohort)?,
        ];
        if is_continuous {
            if !policies[0].is_all_identity() {
                return Err(
                    DataError("paired estimation requires an identity natural policy").into(),
                );
            }
            policies[1]
                .as_continuous()
                .expect("continuous policy")
                .check_singular()?;
        } else if cohort.exposure_domain().len() < 2 || !policies[0].is_all_identity() {
            return Err(
                DataError("expected two or more levels and an identity natural policy").into(),
            );
        }
        let skip: Vec<_> = (0..waves)
            .map(|t| {
                let id = policies[1].is_identity_at(t);
                if is_continuous {
                    id
                } else {
                    config.skip_identity_exposure_laws && id
                }
            })
            .collect();
        if is_continuous {
            check_continuous_exposure_library(config, &skip)?;
        }
        if config.max_threads == 0
            || config.inner_folds < 2
            || config.observation.is_empty()
            || config.exposure.is_empty() && skip.contains(&false)
        {
            return Err(DataError(
                "expected positive thread budget, feasible folds and nonempty learner libraries",
            )
            .into());
        }
        Ok(Self {
            arms: ARMS,
            images,
            policies,
            is_continuous,
            skip,
            depth,
        })
    }
}

impl<'a> MultiWavePlan<'a, 1> {
    pub(crate) fn new_single(
        cohort: &MultiWaveCohort,
        policy: &'a MultiWavePolicyImages,
        settings: &MultiWaveSingleArmRunConfig,
    ) -> Result<Self> {
        let waves = cohort.occasions();
        if !(1..=MAX_OCCASIONS).contains(&waves) {
            return Err(
                DataError("expected 1 to 64 exposure occasions for single-arm estimation").into(),
            );
        }
        let config = &settings.base.fitting;
        if config.request_risk_ratio {
            return Err(EngineError::Invalid(
                "request_risk_ratio requires two arms".into(),
            ));
        }
        if settings.retain_stage_predictions && !config.report_detail.is_full() {
            return Err(EngineError::Invalid(
                "retain_stage_predictions requires report_detail = full".into(),
            ));
        }
        let depth = settings
            .base
            .nesting_depth_limit
            .unwrap_or((waves - 1).min(1));
        if depth >= waves {
            return Err(DataError("nesting depth must be between zero and T minus one").into());
        }
        let is_continuous = cohort.is_continuous();
        let resolved = policy.resolve_arm(cohort)?;
        if is_continuous {
            resolved
                .as_continuous()
                .expect("continuous policy")
                .check_singular()?;
        }
        let skip: Vec<_> = (0..waves)
            .map(|t| {
                let id = resolved.is_identity_at(t);
                if is_continuous {
                    id
                } else {
                    config.skip_identity_exposure_laws && id
                }
            })
            .collect();
        if is_continuous {
            check_continuous_exposure_library(config, &skip)?;
        } else if cohort.exposure_domain().len() < 2 && skip.contains(&false) {
            return Err(DataError(
                "expected two or more exposure levels unless all exposure laws are skipped",
            )
            .into());
        }
        if config.max_threads == 0
            || config.inner_folds < 2
            || config.observation.is_empty()
            || config.exposure.is_empty() && skip.contains(&false)
        {
            return Err(DataError(
                "expected positive thread budget, feasible folds and nonempty learner libraries",
            )
            .into());
        }
        Ok(Self {
            arms: ARMS_SINGLE,
            images: [policy],
            policies: [resolved],
            is_continuous,
            skip,
            depth,
        })
    }
}

impl<const A: usize> MultiWavePlan<'_, A> {
    pub(crate) fn depth(&self) -> usize {
        self.depth
    }

    pub(crate) fn continuous_policy_reports(&self) -> Option<[ContinuousPolicyReport; A]> {
        self.is_continuous.then(|| {
            std::array::from_fn(|a| {
                self.policies[a]
                    .as_continuous()
                    .expect("continuous arm policy")
                    .to_report()
            })
        })
    }

    pub(crate) fn check_budget(&self, config: &PipelineConfig) -> Result<()> {
        check_chain_budget(config, self.depth)
    }

    fn report_policy_image(&self, arm: usize) -> MultiWavePolicyImages {
        match &self.policies[arm] {
            ArmPolicy::Discrete(_) => self.images[arm].clone(),
            ArmPolicy::Continuous(cont) => {
                MultiWavePolicyImages::CompactContinuous(cont.to_report())
            }
        }
    }
}

pub(crate) struct OuterFoldOutput<const A: usize = 2> {
    fit: Chain<A>,
    learning: Vec<LearningRecord>,
    thresholds: Vec<MultiWaveTrainingFactors>,
    max_depth_built: usize,
    law_recovery: LawRecovery,
    elapsed: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_outer_fold_arms<const A: usize>(
    config: &PipelineConfig,
    cohort: &MultiWaveCohort,
    plan: &MultiWavePlan<'_, A>,
    folds: &FoldAssignment<'_, MultiWaveCohort>,
    f: u16,
    shared_cache: Option<&FoldSharedCache>,
    terminal_obs_cache: Option<&TerminalObsCache>,
    final_obs_digest: Option<&str>,
    shared_terminal_obs: bool,
    law_store: Option<(&LawStore, &LawCohort)>,
    threads: usize,
    outer_workers: usize,
    budget: Option<Arc<ThreadBudget>>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<OuterFoldOutput<A>> {
    let fold_started = Instant::now();
    let waves = cohort.occasions();
    let domain = cohort.exposure_domain();
    let local = FoldSharedCache::default();
    let mut runner = Runner {
        shared_cache: shared_cache.unwrap_or(&local),
        terminal_obs_cache,
        final_obs_digest,
        shared_terminal_obs,
        law_store,
        law_recovery: LawRecovery::default(),
        max_depth_built: 0,
        config,
        is_continuous: plan.is_continuous,
        domain,
        arms: plan.arms,
        policies: &plan.policies,
        skip: &plan.skip,
        options: FitOptions {
            detail: config.report_detail,
            threads,
            outer_workers,
            budget,
            cancel,
            recursive_targets: false,
        },
        learning: Vec::new(),
        thresholds: Vec::new(),
    };
    let path = outer_path(waves, f);
    let part = folds.partition(f)?;
    let target_plan = TargetPlan {
        start: 0,
        depth: plan.depth,
        level: 0,
        outer: true,
    };
    runner.check_splits(&part, &path, target_plan)?;
    let fit = runner.chain(&part, &path, target_plan)?;
    Ok(OuterFoldOutput {
        fit,
        learning: runner.learning,
        thresholds: runner.thresholds,
        max_depth_built: runner.max_depth_built,
        law_recovery: runner.law_recovery,
        elapsed: fold_started.elapsed().as_secs_f64(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_all_outer_folds<const A: usize>(
    config: &PipelineConfig,
    cohort: &MultiWaveCohort,
    plan: &MultiWavePlan<'_, A>,
    folds: &FoldAssignment<'_, MultiWaveCohort>,
    caches: &[Option<FoldSharedCache>],
    terminal_obs_cache: Option<&TerminalObsCache>,
    shared_terminal_obs: bool,
    store: Option<&LawStore>,
    shared_exposure_digest: Option<&str>,
    isolate_panics: bool,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<(Vec<OuterFoldOutput<A>>, Option<LawCohort>, Instant)> {
    let law_cohort = store.map(|_| match shared_exposure_digest {
        Some(digest) => {
            LawCohort::estimation_with_exposure(cohort, config.outcome_kind, digest.to_owned())
        }
        None => LawCohort::estimation(cohort, config.outcome_kind),
    });
    let final_obs_digest = terminal_obs_cache.map(|_| cohort.final_observation_digest());
    let outer_folds = usize::from(config.outer_folds);
    let workers = config.max_threads.min(outer_folds).max(1);
    let budget = (config.max_threads > 1).then(|| Arc::new(ThreadBudget::new(0)));
    let local_cancel = cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    let is_fatal_fold_err = |err: &EngineError| {
        matches!(
            err,
            EngineError::Checkpoint { .. }
                | EngineError::IncompatibleCheckpoint { .. }
                | EngineError::SharedLaw(_)
        ) || (!isolate_panics && matches!(err, EngineError::Panic { .. }))
    };
    let run_one_fold = |i: usize,
                        cache: &Option<FoldSharedCache>,
                        fold_threads: usize,
                        fold_budget: Option<Arc<ThreadBudget>>|
     -> Result<OuterFoldOutput<A>> {
        let res = match catch_unwind(AssertUnwindSafe(|| {
            run_outer_fold_arms(
                config,
                cohort,
                plan,
                folds,
                i as u16,
                cache.as_ref(),
                terminal_obs_cache,
                final_obs_digest.as_deref(),
                shared_terminal_obs,
                store.zip(law_cohort.as_ref()),
                fold_threads,
                workers,
                fold_budget,
                Some(Arc::clone(&local_cancel)),
            )
        })) {
            Ok(r) => r,
            Err(payload) => {
                let message = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_owned()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic payload".to_owned()
                };
                Err(EngineError::Panic {
                    context: format!("fold {i}"),
                    message,
                })
            }
        };
        if let Err(ref err) = res {
            if is_fatal_fold_err(err) {
                local_cancel.store(true, Ordering::Release);
            }
        }
        res
    };
    let mut results = if let Some(budget) = budget.as_ref() {
        map_ordered_with_worker_shares(
            caches.iter().enumerate().collect(),
            config.max_threads,
            budget,
            |(i, cache), worker_share| {
                run_one_fold(i, cache, worker_share, Some(Arc::clone(budget)))
            },
        )?
    } else {
        caches
            .iter()
            .enumerate()
            .map(|(i, cache)| run_one_fold(i, cache, 1, None))
            .collect()
    };
    if let Some(idx) = results
        .iter()
        .position(|res| res.as_ref().is_err_and(is_fatal_fold_err))
    {
        results.swap_remove(idx)?;
    }
    let fold_outputs = crate::pipeline::collect_outer_fold_results(results)?;
    Ok((fold_outputs, law_cohort, Instant::now()))
}

struct MergedFolds<const A: usize> {
    law_recovery: LawRecovery,
    fold_seconds: f64,
    laws: Laws,
    predictions: Predictions<A>,
    learning: Vec<LearningRecord>,
    training_factors: Vec<MultiWaveTrainingFactors>,
    effective_nesting_depth: usize,
    resolved_policies: BTreeMap<String, crate::policy_report::RunPolicySummary>,
    policy_kind: BTreeMap<String, String>,
    exposure_law_digests: Vec<String>,
    shared_law_digest: String,
    batch_digest: String,
    degraded: Vec<DegradedExposureLaw>,
    degraded_nuisance: Vec<DegradedExposureLaw>,
    failed_candidates: usize,
    combiner_fallback_count: usize,
    min_exposure_prob: Option<f64>,
    min_policy_destination_prob: Option<f64>,
    min_observation_prob: Option<f64>,
}

fn merge_folds<const A: usize>(
    config: &PipelineConfig,
    baseline: &[MultiWaveRow<'_>],
    domain: &[i32],
    plan: &MultiWavePlan<'_, A>,
    folds: &FoldAssignment<'_, MultiWaveCohort>,
    fold_outputs: Vec<OuterFoldOutput<A>>,
    is_batch: bool,
) -> Result<MergedFolds<A>> {
    let waves = plan.skip.len();
    let mut law_recovery = LawRecovery::default();
    let mut fold_seconds = 0.0;
    let mut laws = Laws::new();
    let mut predictions = Predictions::new();
    let mut learning = Vec::new();
    let mut training_factors = Vec::new();
    let mut effective_nesting_depth = 0;
    for mut out in fold_outputs {
        law_recovery.accumulate(&out.law_recovery);
        fold_seconds += out.elapsed;
        effective_nesting_depth = effective_nesting_depth.max(out.max_depth_built);
        laws.append(&mut out.fit.laws);
        predictions.append(&mut out.fit.predictions);
        learning.extend(out.learning);
        training_factors.extend(out.thresholds);
    }
    let resolved_policies = if plan.is_continuous {
        crate::policy_report::continuous_run_policy_summaries_for_arms(
            plan.arms,
            plan.policies
                .each_ref()
                .map(|p| p.as_continuous().expect("continuous policy")),
            baseline,
            |id, t| laws[id][t].as_ref(),
        )?
    } else {
        crate::policy_report::run_policy_summaries_for_arms(
            plan.arms,
            plan.policies
                .each_ref()
                .map(|p| p.as_discrete().expect("discrete policy")),
            baseline
                .iter()
                .map(|r| (r.id, r.weight, r.exposure.as_slice())),
            |id, t| laws[id][t].as_ref(),
            folds.membership(),
        )?
    };
    let policy_kind = crate::policy_report::policy_kinds(&resolved_policies);
    let exposure_law_digests = if plan.is_continuous {
        (0..waves)
            .map(|t| {
                ordered_digest(&ordered_sequence(
                    laws.iter()
                        .map(|(id, row)| (id, row[t].as_ref().and_then(|l| l.p_shift))),
                ))
            })
            .collect()
    } else {
        exposure_law_digests(&laws, waves, |law| law.as_ref().map(|law| law.g.as_slice()))
    };
    let shared_law_digest = ordered_digest(&laws);
    let batch_digest = if is_batch {
        if plan.is_continuous {
            ordered_digest(&ordered_sequence(laws.iter().map(|(id, row)| {
                (
                    id,
                    &row[..waves - 1],
                    row[waves - 1].as_ref().and_then(|law| law.p_shift),
                )
            })))
        } else {
            ordered_digest(&ordered_sequence(laws.iter().map(|(id, row)| {
                (
                    id,
                    &row[..waves - 1],
                    row[waves - 1].as_ref().map(|law| &law.g),
                )
            })))
        }
    } else {
        String::new()
    };
    let degraded = degraded_exposure_laws(&learning);
    let degraded_nuisance = degraded_nuisance_laws(&learning);
    let failed_candidates = crate::ensemble::failed_candidate_count(&learning);
    if config.fail_on_degraded_exposure_law && !degraded.is_empty() {
        let tasks: Vec<_> = degraded.iter().map(|d| d.task.clone()).collect();
        return Err(EngineError::SharedLaw(Box::new(
            EngineError::DegradedExposureLaw {
                tasks,
                records: degraded,
            },
        )));
    }
    if config.fail_on_degraded_nuisance_law && !degraded_nuisance.is_empty() {
        let has_shared_obs = is_batch
            && degraded_nuisance
                .iter()
                .any(|d| is_shared_observation_task(&d.task, waves));
        let tasks: Vec<_> = degraded_nuisance.iter().map(|d| d.task.clone()).collect();
        let err = EngineError::DegradedNuisanceLaw {
            tasks,
            records: degraded_nuisance,
        };
        if has_shared_obs {
            return Err(EngineError::SharedLaw(Box::new(err)));
        }
        return Err(err);
    }
    let combiner_fallback_count: usize = learning
        .iter()
        .filter(|r| r.combination.combiner_fallback())
        .count();
    let mut min_exposure_prob: Option<f64> = None;
    let mut min_policy_destination_prob: Option<f64> = None;
    let mut min_observation_prob: Option<f64> = None;
    let dest_arm = A - 1;
    for row in baseline {
        if let Some(row_laws) = laws.get(row.id) {
            for (t, opt_law) in row_laws.iter().enumerate() {
                let Some(law) = opt_law else { continue };
                min_observation_prob = Some(match min_observation_prob {
                    Some(cur) => cur.min(law.q),
                    None => law.q,
                });
                if !plan.is_continuous && !law.g.is_empty() {
                    if let Some(obs_a) = row.exposure[t] {
                        let nat_kernels = plan.policies[0].as_discrete().expect("discrete policy");
                        if let Ok(idx) = nat_kernels[t].index(obs_a) {
                            let p = law.g[idx];
                            min_exposure_prob = Some(match min_exposure_prob {
                                Some(cur) => cur.min(p),
                                None => p,
                            });
                            let kernel = &plan.policies[dest_arm]
                                .as_discrete()
                                .expect("discrete policy")[t];
                            for (d, &pd) in law.g.iter().enumerate().take(domain.len()) {
                                if kernel.probability(idx, d) > 0.0 {
                                    min_policy_destination_prob =
                                        Some(match min_policy_destination_prob {
                                            Some(cur) => cur.min(pd),
                                            None => pd,
                                        });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(MergedFolds {
        law_recovery,
        fold_seconds,
        laws,
        predictions,
        learning,
        training_factors,
        effective_nesting_depth,
        resolved_policies,
        policy_kind,
        exposure_law_digests,
        shared_law_digest,
        batch_digest,
        degraded,
        degraded_nuisance,
        failed_candidates,
        combiner_fallback_count,
        min_exposure_prob,
        min_policy_destination_prob,
        min_observation_prob,
    })
}

// an exposure can be observed even when everyone on its policy path lacks the endpoint
fn require_terminal_support(raw: &MultiWaveArmFactors<'_>, arm: &str) -> Result<()> {
    if raw
        .support
        .last()
        .and_then(|s| s.effective_sample_size)
        .is_none()
    {
        return Err(EngineError::Invalid(format!(
            "{arm}: empty cumulative positive policy support through terminal observation"
        )));
    }
    Ok(())
}

fn factor_report(
    raw: MultiWaveArmFactors<'_>,
    baseline: &[MultiWaveRow<'_>],
    detail: ReportDetail,
) -> MultiWaveFactorReport {
    let ids = baseline.iter().map(|r| r.id.to_owned());
    MultiWaveFactorReport {
        threshold: raw.cap.as_ref().and_then(PooledCap::shared_threshold),
        raw_joint: if detail.is_full() {
            ids.clone().zip(raw.raw_joint_steps()).collect()
        } else {
            BTreeMap::new()
        },
        raw_exposure_ratios: if detail.is_full() {
            ids.zip(raw.raw_exposure_ratios).collect()
        } else {
            BTreeMap::new()
        },
        support: raw.support,
    }
}

fn nesting_mode_label(effective_nesting_depth: usize, waves: usize) -> ReportLabel {
    if effective_nesting_depth == waves - 1 {
        "full"
    } else if effective_nesting_depth == 0 {
        "none"
    } else {
        "partial"
    }
}

impl MultiWaveRunConfig {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_outer_fold(
        &self,
        cohort: &MultiWaveCohort,
        plan: &MultiWavePlan<'_, 2>,
        folds: &FoldAssignment<'_, MultiWaveCohort>,
        f: u16,
        shared_cache: Option<&FoldSharedCache>,
        terminal_obs_cache: Option<&TerminalObsCache>,
        final_obs_digest: Option<&str>,
        shared_terminal_obs: bool,
        law_store: Option<(&LawStore, &LawCohort)>,
        threads: usize,
        outer_workers: usize,
        budget: Option<Arc<ThreadBudget>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<OuterFoldOutput<2>> {
        run_outer_fold_arms(
            &self.fitting,
            cohort,
            plan,
            folds,
            f,
            shared_cache,
            terminal_obs_cache,
            final_obs_digest,
            shared_terminal_obs,
            law_store,
            threads,
            outer_workers,
            budget,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finalize_folds(
        &self,
        cohort: &MultiWaveCohort,
        plan: &MultiWavePlan<'_, 2>,
        folds: &FoldAssignment<'_, MultiWaveCohort>,
        fold_outputs: Vec<OuterFoldOutput<2>>,
        is_batch: bool,
        law_cohort: Option<LawCohort>,
        has_store: bool,
        started: Instant,
        fitted: Instant,
    ) -> Result<(MultiWaveRunReport, String, f64)> {
        let waves = cohort.occasions();
        let domain = cohort.exposure_domain();
        let config = &self.fitting;
        let baseline: Vec<_> = cohort.baseline_rows().collect();
        let merged = merge_folds(
            config,
            &baseline,
            domain,
            plan,
            folds,
            fold_outputs,
            is_batch,
        )?;
        let scope = CapScope::FinalCohort;
        let factors = |a: usize| {
            multi_wave_arm_factor_window(
                &baseline,
                &merged.laws,
                &plan.policies[a],
                &plan.skip,
                ARMS[a],
                &scope,
                FactorWindow::WholeTrim(config.trim),
            )
        };
        let raw = [factors(0)?, factors(1)?];
        for (factors, arm) in raw.iter().zip(ARMS) {
            require_terminal_support(factors, arm)?;
        }
        let sampling_unit = if baseline[0].cluster.is_some() {
            SamplingUnit::Cluster
        } else {
            SamplingUnit::Participant
        };
        let detail = config.report_detail;
        let mut participants = Vec::with_capacity(baseline.len());
        for (i, row) in baseline.iter().enumerate() {
            let evaluations = merged
                .predictions
                .get(row.id)
                .ok_or(DataError("missing held-out predictions"))?;
            let arm = |a: usize| -> Result<_> {
                let factors = raw[a].steps[i]
                    .iter()
                    .enumerate()
                    .map(|(t, &step)| match &raw[a].cap {
                        Some(c) => Ok(StepFactor::Capped(c.apply_at(t, step)?)),
                        None => Ok(StepFactor::Uncapped(step)),
                    })
                    .collect::<Result<_>>()?;
                Ok(MultiWaveArmPredictions {
                    factors,
                    m_natural: evaluations.iter().map(|p| p[a].map(|v| v[0])).collect(),
                    m_shifted: evaluations.iter().map(|p| p[a].map(|v| v[1])).collect(),
                })
            };
            participants.push(MultiWaveParticipant {
                id: row.id,
                cluster: row.cluster,
                baseline_population_weight: row.weight,
                observed: row.observed.clone(),
                outcome: row.outcome,
                natural: arm(0)?,
                shifted: arm(1)?,
            });
        }
        let sdr_inference = if config.inference == InferenceRequest::PointOnly {
            InferenceRequest::PointOnly
        } else {
            InferenceRequest::PointAllowed
        };
        let result = evaluate_multi_wave_with_scores(
            Specification {
                natural_arm: ARMS[0],
                shifted_arm: ARMS[1],
                trim: config.trim,
                sampling_unit,
                weight_mechanism: config.weight_mechanism.unwrap_or(WeightMechanism::Unknown),
            },
            &participants,
            sdr_inference,
            config.outcome_kind,
            config.request_risk_ratio,
            detail.keeps_audit(),
            detail.keeps_scores(),
            detail.keeps_eif(),
        )?;
        if config.inference == InferenceRequest::IntervalRequired
            && !result.interval_unavailable_reasons.is_empty()
        {
            return Err(EngineError::IntervalUnavailable(
                result
                    .interval_unavailable_reasons
                    .into_iter()
                    .map(String::from)
                    .collect(),
            ));
        }
        drop(participants);
        drop(merged.predictions);
        let [natural_factors, shift_factors] = raw.map(|f| factor_report(f, &baseline, detail));
        let timings = config.record_timings.then(|| MultiWaveTimings {
            fitting_seconds: fitted.duration_since(started).as_secs_f64(),
            paired_sdr_seconds: fitted.elapsed().as_secs_f64(),
            total_seconds: started.elapsed().as_secs_f64(),
            law_recovery: has_store.then_some(merged.law_recovery),
        });
        let max_fraction_positive_above_cap = natural_factors
            .support
            .iter()
            .chain(shift_factors.support.iter())
            .filter_map(|s| s.fraction_positive_above_cap)
            .reduce(f64::max);
        let trim_binding_warning = max_fraction_positive_above_cap.is_some_and(|f| f > 0.01);
        let interval_status: Option<ReportLabel> =
            Some(if result.contrast.standard_error.is_none() {
                "unavailable"
            } else if trim_binding_warning {
                "approximate_binding_trim"
            } else {
                "nominal"
            });
        let requested_nesting_depth = self.nesting_depth_limit.or(Some(plan.depth));
        let chain_bound = Some(planned_chain_count(config, plan.depth));
        let mut resolved_config = self.clone();
        resolved_config.nesting_depth_limit = Some(merged.effective_nesting_depth);
        let measured_seconds =
            merged.fold_seconds + timings.as_ref().map_or(0.0, |t| t.paired_sdr_seconds);
        Ok((
            MultiWaveRunReport {
                schema_version: 2,
                status: if result.contrast.standard_error.is_some() {
                    "completed_with_interval"
                } else {
                    "completed_point_only"
                },
                engine_version: env!("CARGO_PKG_VERSION"),
                occasions: waves,
                requested_nesting_depth,
                effective_nesting_depth: merged.effective_nesting_depth,
                chain_bound,
                nesting_mode: nesting_mode_label(merged.effective_nesting_depth, waves),
                recursion: "indexed_backward_sdr_v2",
                config: resolved_config,
                regularisation_status: config.trim.status(),
                regularisation_note: config.trim.status().note().map(String::from),
                cohort_digest: cohort.content_digest(),
                domain: domain.to_vec(),
                policy_images: [plan.report_policy_image(0), plan.report_policy_image(1)],
                policy_kind: merged.policy_kind,
                resolved_policies: merged.resolved_policies,
                sampling_unit,
                independent_units: result.independent_units,
                fold_digest: folds.row_digest().into(),
                outer_membership: if detail.keeps_scores() {
                    folds.membership().map(|(id, f)| (id.into(), f)).collect()
                } else {
                    BTreeMap::new()
                },
                cross_fitted_laws: if detail.is_full() {
                    merged.laws
                } else {
                    BTreeMap::new()
                },
                exposure_law_digests: merged.exposure_law_digests,
                exposure_content_digest: Some(law_cohort.map_or_else(
                    || cohort.exposure_content_digest(),
                    LawCohort::into_exposure_digest,
                )),
                shared_law_digest: merged.shared_law_digest,
                natural_factors,
                shift_factors,
                training_factors: merged.training_factors,
                learning: merged.learning,
                degraded_exposure_laws: merged.degraded,
                degraded_nuisance_laws: merged.degraded_nuisance,
                nuisance_audit_performed: true,
                failed_candidate_count: merged.failed_candidates,
                combiner_fallback_count: merged.combiner_fallback_count,
                min_exposure_prob: merged.min_exposure_prob,
                min_policy_destination_prob: merged.min_policy_destination_prob,
                min_observation_prob: merged.min_observation_prob,
                max_fraction_positive_above_cap,
                trim_binding_warning,
                interval_status,
                natural: Estimate::from_sdr_detail(result.natural, detail.keeps_audit()),
                shift: Estimate::from_sdr_detail(result.shifted, detail.keeps_audit()),
                contrast: Estimate::from_sdr_detail(result.contrast, detail.keeps_audit()),
                arm_covariance: result.arm_covariance,
                risk_ratio: result.risk_ratio,
                interval_unavailable_reasons: result.interval_unavailable_reasons,
                timings,
            },
            merged.batch_digest,
            measured_seconds,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_on_folds(
        &self,
        cohort: &MultiWaveCohort,
        plan: &MultiWavePlan<'_, 2>,
        folds: &FoldAssignment<'_, MultiWaveCohort>,
        caches: &[Option<FoldSharedCache>],
        terminal_obs_cache: Option<&TerminalObsCache>,
        shared_terminal_obs: bool,
        store: Option<&LawStore>,
        shared_exposure_digest: Option<&str>,
        isolate_panics: bool,
        cancel: Option<Arc<AtomicBool>>,
        started: Instant,
    ) -> Result<(MultiWaveRunReport, String, f64)> {
        let (fold_outputs, law_cohort, fitted) = run_all_outer_folds(
            &self.fitting,
            cohort,
            plan,
            folds,
            caches,
            terminal_obs_cache,
            shared_terminal_obs,
            store,
            shared_exposure_digest,
            isolate_panics,
            cancel,
        )?;
        let (mut report, digest, seconds) = self.finalize_folds(
            cohort,
            plan,
            folds,
            fold_outputs,
            caches.first().is_some_and(Option::is_some),
            law_cohort,
            store.is_some(),
            started,
            fitted,
        )?;
        if let (Some(store), Some(timings)) = (store, report.timings.as_mut()) {
            if let Some(recovery) = timings.law_recovery.as_mut() {
                recovery.skipped_oversized_saves = store.skipped_oversized_saves();
            }
        }
        Ok((report, digest, seconds))
    }
}

impl MultiWaveSingleArmRunConfig {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_outer_fold(
        &self,
        cohort: &MultiWaveCohort,
        plan: &MultiWavePlan<'_, 1>,
        folds: &FoldAssignment<'_, MultiWaveCohort>,
        f: u16,
        shared_cache: Option<&FoldSharedCache>,
        terminal_obs_cache: Option<&TerminalObsCache>,
        final_obs_digest: Option<&str>,
        shared_terminal_obs: bool,
        law_store: Option<(&LawStore, &LawCohort)>,
        threads: usize,
        outer_workers: usize,
        budget: Option<Arc<ThreadBudget>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<OuterFoldOutput<1>> {
        run_outer_fold_arms(
            &self.base.fitting,
            cohort,
            plan,
            folds,
            f,
            shared_cache,
            terminal_obs_cache,
            final_obs_digest,
            shared_terminal_obs,
            law_store,
            threads,
            outer_workers,
            budget,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finalize_folds(
        &self,
        cohort: &MultiWaveCohort,
        plan: &MultiWavePlan<'_, 1>,
        folds: &FoldAssignment<'_, MultiWaveCohort>,
        fold_outputs: Vec<OuterFoldOutput<1>>,
        is_batch: bool,
        law_cohort: Option<LawCohort>,
        has_store: bool,
        started: Instant,
        fitted: Instant,
    ) -> Result<(MultiWaveSingleArmRunReport, String, f64)> {
        let waves = cohort.occasions();
        let domain = cohort.exposure_domain();
        let config = &self.base.fitting;
        let baseline: Vec<_> = cohort.baseline_rows().collect();
        let merged = merge_folds(
            config,
            &baseline,
            domain,
            plan,
            folds,
            fold_outputs,
            is_batch,
        )?;
        let scope = CapScope::FinalCohort;
        let raw = multi_wave_arm_factor_window(
            &baseline,
            &merged.laws,
            &plan.policies[0],
            &plan.skip,
            ARMS_SINGLE[0],
            &scope,
            FactorWindow::WholeTrim(config.trim),
        )?;
        require_terminal_support(&raw, ARMS_SINGLE[0])?;
        let sampling_unit = if baseline[0].cluster.is_some() {
            SamplingUnit::Cluster
        } else {
            SamplingUnit::Participant
        };
        let detail = config.report_detail;
        let mut participants = Vec::with_capacity(baseline.len());
        for (i, row) in baseline.iter().enumerate() {
            let evaluations = merged
                .predictions
                .get(row.id)
                .ok_or(DataError("missing held-out predictions"))?;
            let factors = raw.steps[i]
                .iter()
                .enumerate()
                .map(|(t, &step)| match &raw.cap {
                    Some(c) => Ok(StepFactor::Capped(c.apply_at(t, step)?)),
                    None => Ok(StepFactor::Uncapped(step)),
                })
                .collect::<Result<_>>()?;
            participants.push(MultiWaveSingleArmParticipant {
                id: row.id,
                cluster: row.cluster,
                baseline_population_weight: row.weight,
                observed: row.observed.clone(),
                outcome: row.outcome,
                policy: MultiWaveArmPredictions {
                    factors,
                    m_natural: evaluations.iter().map(|p| p[0].map(|v| v[0])).collect(),
                    m_shifted: evaluations.iter().map(|p| p[0].map(|v| v[1])).collect(),
                },
            });
        }
        let sdr_inference = if config.inference == InferenceRequest::PointOnly {
            InferenceRequest::PointOnly
        } else {
            InferenceRequest::PointAllowed
        };
        let result = evaluate_multi_wave_single_arm_with_scores(
            SingleArmSpecification {
                arm: ARMS_SINGLE[0],
                trim: config.trim,
                sampling_unit,
                weight_mechanism: config.weight_mechanism.unwrap_or(WeightMechanism::Unknown),
            },
            &participants,
            sdr_inference,
            config.outcome_kind,
            detail.keeps_audit(),
            detail.keeps_scores(),
            detail.keeps_eif(),
        )?;
        if config.inference == InferenceRequest::IntervalRequired
            && !result.interval_unavailable_reasons.is_empty()
        {
            return Err(EngineError::IntervalUnavailable(
                result
                    .interval_unavailable_reasons
                    .into_iter()
                    .map(String::from)
                    .collect(),
            ));
        }
        drop(participants);
        let stage_predictions = if self.retain_stage_predictions && detail.is_full() {
            merged
                .predictions
                .into_iter()
                .map(|(id, row)| {
                    (
                        id,
                        row.into_iter()
                            .map(|cell| {
                                cell[0].map(|[observed, assigned]| StagePrediction {
                                    observed,
                                    assigned,
                                })
                            })
                            .collect(),
                    )
                })
                .collect()
        } else {
            BTreeMap::new()
        };
        let policy_factors = factor_report(raw, &baseline, detail);
        let timings = config.record_timings.then(|| MultiWaveSingleArmTimings {
            fitting_seconds: fitted.duration_since(started).as_secs_f64(),
            sdr_seconds: fitted.elapsed().as_secs_f64(),
            total_seconds: started.elapsed().as_secs_f64(),
            law_recovery: has_store.then_some(merged.law_recovery),
        });
        let max_fraction_positive_above_cap = policy_factors
            .support
            .iter()
            .filter_map(|s| s.fraction_positive_above_cap)
            .reduce(f64::max);
        let trim_binding_warning = max_fraction_positive_above_cap.is_some_and(|f| f > 0.01);
        let interval_status: Option<ReportLabel> =
            Some(if result.estimate.standard_error.is_none() {
                "unavailable"
            } else if trim_binding_warning {
                "approximate_binding_trim"
            } else {
                "nominal"
            });
        let estimate_out_of_range = config.outcome_kind == OutcomeKind::Binary
            && !(0.0..=1.0).contains(&result.estimate.point);
        let requested_nesting_depth = self.base.nesting_depth_limit.or(Some(plan.depth));
        let chain_bound = Some(planned_chain_count(config, plan.depth));
        let mut resolved_config = self.clone();
        resolved_config.base.nesting_depth_limit = Some(merged.effective_nesting_depth);
        let measured_seconds =
            merged.fold_seconds + timings.as_ref().map_or(0.0, |t| t.sdr_seconds);
        let training_factors = merged
            .training_factors
            .into_iter()
            .map(MultiWaveSingleArmTrainingFactors::from)
            .collect();
        Ok((
            MultiWaveSingleArmRunReport {
                schema_version: 2,
                estimation_mode: "single_arm",
                status: if result.estimate.standard_error.is_some() {
                    "completed_with_interval"
                } else {
                    "completed_point_only"
                },
                engine_version: env!("CARGO_PKG_VERSION"),
                occasions: waves,
                requested_nesting_depth,
                effective_nesting_depth: merged.effective_nesting_depth,
                chain_bound,
                nesting_mode: nesting_mode_label(merged.effective_nesting_depth, waves),
                recursion: "indexed_backward_sdr_v2",
                config: resolved_config,
                regularisation_status: config.trim.status(),
                regularisation_note: config.trim.status().note().map(String::from),
                cohort_digest: cohort.content_digest(),
                domain: domain.to_vec(),
                policy_image: plan.report_policy_image(0),
                policy_kind: merged.policy_kind,
                resolved_policies: merged.resolved_policies,
                sampling_unit,
                independent_units: result.independent_units,
                fold_digest: folds.row_digest().into(),
                outer_membership: if detail.keeps_scores() {
                    folds.membership().map(|(id, f)| (id.into(), f)).collect()
                } else {
                    BTreeMap::new()
                },
                cross_fitted_laws: if detail.is_full() {
                    merged.laws
                } else {
                    BTreeMap::new()
                },
                stage_predictions,
                exposure_law_digests: merged.exposure_law_digests,
                exposure_content_digest: Some(law_cohort.map_or_else(
                    || cohort.exposure_content_digest(),
                    LawCohort::into_exposure_digest,
                )),
                shared_law_digest: merged.shared_law_digest,
                policy_factors,
                training_factors,
                learning: merged.learning,
                degraded_exposure_laws: merged.degraded,
                degraded_nuisance_laws: merged.degraded_nuisance,
                nuisance_audit_performed: true,
                failed_candidate_count: merged.failed_candidates,
                combiner_fallback_count: merged.combiner_fallback_count,
                min_exposure_prob: merged.min_exposure_prob,
                min_policy_destination_prob: merged.min_policy_destination_prob,
                min_observation_prob: merged.min_observation_prob,
                max_fraction_positive_above_cap,
                trim_binding_warning,
                interval_status,
                estimate_out_of_range,
                policy: Estimate::from_sdr_detail(result.estimate, detail.keeps_audit()),
                interval_unavailable_reasons: result.interval_unavailable_reasons,
                timings,
            },
            merged.batch_digest,
            measured_seconds,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_on_folds(
        &self,
        cohort: &MultiWaveCohort,
        plan: &MultiWavePlan<'_, 1>,
        folds: &FoldAssignment<'_, MultiWaveCohort>,
        caches: &[Option<FoldSharedCache>],
        terminal_obs_cache: Option<&TerminalObsCache>,
        shared_terminal_obs: bool,
        store: Option<&LawStore>,
        shared_exposure_digest: Option<&str>,
        isolate_panics: bool,
        cancel: Option<Arc<AtomicBool>>,
        started: Instant,
    ) -> Result<(MultiWaveSingleArmRunReport, String, f64)> {
        let (fold_outputs, law_cohort, fitted) = run_all_outer_folds(
            &self.base.fitting,
            cohort,
            plan,
            folds,
            caches,
            terminal_obs_cache,
            shared_terminal_obs,
            store,
            shared_exposure_digest,
            isolate_panics,
            cancel,
        )?;
        let (mut report, digest, seconds) = self.finalize_folds(
            cohort,
            plan,
            folds,
            fold_outputs,
            caches.first().is_some_and(Option::is_some),
            law_cohort,
            store.is_some(),
            started,
            fitted,
        )?;
        if let (Some(store), Some(timings)) = (store, report.timings.as_mut()) {
            if let Some(recovery) = timings.law_recovery.as_mut() {
                recovery.skipped_oversized_saves = store.skipped_oversized_saves();
            }
        }
        Ok((report, digest, seconds))
    }
}
#[derive(Debug, Serialize, Deserialize)]
pub struct MultiWaveTimings {
    pub fitting_seconds: f64,
    pub paired_sdr_seconds: f64,
    pub total_seconds: f64,
    #[serde(flatten)]
    pub law_recovery: Option<LawRecovery>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    #[test]
    fn audit_maps_may_be_omitted_only_from_compact_reports() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../fixtures/lmtp-two-wave-synthetic.json"
        ))
        .unwrap();
        let factors = json!({"support": [], "raw_joint": {}, "raw_exposure_ratios": {}});
        let estimate =
            json!({"point": 1.0, "augmented_outcome": {}, "participant_d": {}, "unit_u": {}});
        let learning = json!([{
            "task": "terminal", "response_kind": "real", "library": [], "combiner": "simplex",
            "inner_membership": {}, "combination": {"method": "single_candidate_direct", "weights": [1.0]},
            "all_zero_fallback_reason": null, "validation_metric": "weighted_squared_error",
            "candidates": [{"validation_predictions": {}, "fits": [], "weight": 1.0, "tuning": [{
                "context": "inner", "fold_membership": {}, "losses": [], "failed_penalties": []
            }]}]
        }]);
        let full = json!({
            "schema_version": 2, "status": "completed_point_only", "engine_version": env!("CARGO_PKG_VERSION"),
            "occasions": 2, "nesting_mode": "full", "effective_nesting_depth": 1, "recursion": "indexed_backward_sdr_v2",
            "config": fixture["config"], "cohort_digest": "", "domain": [0, 1], "policy_images": [[0, 1], [1, 1]],
            "regularisation_status": "untrimmed", "regularisation_note": null,
            "sampling_unit": "participant", "independent_units": 1, "fold_digest": "", "shared_law_digest": "",
            "outer_membership": {}, "cross_fitted_laws": {}, "natural_factors": factors, "shift_factors": factors,
            "training_factors": [], "natural": estimate, "shift": estimate, "contrast": estimate,
            "interval_unavailable_reasons": [], "learning": learning
        });
        let decode = |value| serde_json::from_value::<MultiWaveRunReport>(value);
        let encoded = serde_json::to_value(decode(full.clone()).unwrap()).unwrap();
        for path in [
            "/outer_membership",
            "/cross_fitted_laws",
            "/natural_factors/raw_joint",
            "/natural_factors/raw_exposure_ratios",
            "/shift_factors/raw_joint",
            "/shift_factors/raw_exposure_ratios",
            "/natural/augmented_outcome",
            "/natural/participant_d",
            "/natural/unit_u",
            "/shift/augmented_outcome",
            "/shift/participant_d",
            "/shift/unit_u",
            "/contrast/augmented_outcome",
            "/contrast/participant_d",
            "/contrast/unit_u",
            "/learning/0/inner_membership",
            "/learning/0/candidates/0/validation_predictions",
            "/learning/0/candidates/0/fits",
            "/learning/0/candidates/0/tuning/0/fold_membership",
        ] {
            let expected_empty = if path.ends_with("/fits") {
                json!([])
            } else {
                json!({})
            };
            assert_eq!(encoded.pointer(path), Some(&expected_empty), "{path}");
            let mut partial = full.clone();
            let (parent, field) = path.rsplit_once('/').unwrap();
            partial
                .pointer_mut(parent)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(field)
                .unwrap();
            let error = decode(partial.clone()).unwrap_err();
            assert!(error.to_string().contains(field), "{path}: {error}");
            partial["config"]["report_detail"] = json!("compact");
            let mut restored = decode(partial).unwrap();
            restored.config.fitting.report_detail = ReportDetail::Full;
            assert_eq!(serde_json::to_value(restored).unwrap(), encoded, "{path}");
        }
    }

    #[test]
    fn eif_and_scores_report_wire_contracts() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../fixtures/lmtp-two-wave-synthetic.json"
        ))
        .unwrap();
        let factors = json!({"support": []});
        let arm_eif = json!({"point": 1.0, "unit_d": {"u1": 0.1}});
        let arm_scores = json!({"point": 1.0, "augmented_outcome": {"p1": 1.0}, "unit_d": {"u1": 0.1}});
        let arm_scores_pt = json!({"point": 1.0, "augmented_outcome": {"p1": 1.0}});
        let contrast_ok = json!({"point": 0.0});

        let mut paired_eif = json!({
            "schema_version": 2, "status": "completed_with_interval", "engine_version": env!("CARGO_PKG_VERSION"),
            "occasions": 2, "nesting_mode": "full", "effective_nesting_depth": 1, "recursion": "indexed_backward_sdr_v2",
            "config": fixture["config"], "cohort_digest": "", "domain": [0, 1], "policy_images": [[0, 1], [1, 1]],
            "regularisation_status": "untrimmed", "regularisation_note": null,
            "sampling_unit": "participant", "independent_units": 1, "fold_digest": "", "shared_law_digest": "",
            "natural_factors": factors, "shift_factors": factors, "training_factors": [],
            "natural": arm_eif, "shift": arm_eif, "contrast": contrast_ok,
            "interval_unavailable_reasons": [], "learning": []
        });
        paired_eif["config"]["report_detail"] = json!("eif");
        assert!(serde_json::from_value::<MultiWaveRunReport>(paired_eif.clone()).is_ok());

        // Paired Eif rejects explicit empty augmented_outcome on arms and contrast, plus unknown fields.
        for arm in ["natural", "shift", "contrast"] {
            let mut bad = paired_eif.clone();
            bad[arm]["augmented_outcome"] = json!({});
            let err = serde_json::from_value::<MultiWaveRunReport>(bad).unwrap_err();
            assert!(err.to_string().contains("augmented_outcome"), "{arm}: {err}");
        }
        let mut bad_unknown = paired_eif.clone();
        bad_unknown["natural"]["unexpected_field"] = json!(1);
        assert!(serde_json::from_value::<MultiWaveRunReport>(bad_unknown).is_err());

        // Paired Scores round-trips cleanly (with intervals and with point_only), rejects missing/empty arm scores & contrast scores.
        let mut paired_scores = paired_eif.clone();
        paired_scores["config"]["report_detail"] = json!("scores");
        paired_scores["outer_membership"] = json!({"p1": 0});
        paired_scores["natural"] = arm_scores.clone();
        paired_scores["shift"] = arm_scores.clone();
        let decoded = serde_json::from_value::<MultiWaveRunReport>(paired_scores.clone()).unwrap();
        let roundtrip = serde_json::to_value(&decoded).unwrap();
        assert!(serde_json::from_value::<MultiWaveRunReport>(roundtrip).is_ok());

        for arm in ["natural", "shift"] {
            let mut missing = paired_scores.clone();
            missing[arm].as_object_mut().unwrap().remove("augmented_outcome");
            assert!(serde_json::from_value::<MultiWaveRunReport>(missing).is_err(), "{arm} missing");
            let mut empty = paired_scores.clone();
            empty[arm]["augmented_outcome"] = json!({});
            assert!(serde_json::from_value::<MultiWaveRunReport>(empty).is_err(), "{arm} empty");
        }
        let mut bad_con = paired_scores.clone();
        bad_con["contrast"]["augmented_outcome"] = json!({});
        assert!(serde_json::from_value::<MultiWaveRunReport>(bad_con).is_err());

        let mut paired_scores_pt = paired_scores.clone();
        paired_scores_pt["status"] = json!("completed_point_only");
        paired_scores_pt["interval_unavailable_reasons"] = json!(["point_only_requested"]);
        paired_scores_pt["natural"] = arm_scores_pt.clone();
        paired_scores_pt["shift"] = arm_scores_pt.clone();
        let decoded_pt = serde_json::from_value::<MultiWaveRunReport>(paired_scores_pt).unwrap();
        let roundtrip_pt = serde_json::to_value(&decoded_pt).unwrap();
        assert!(roundtrip_pt["natural"].get("unit_d").is_none());
        assert!(serde_json::from_value::<MultiWaveRunReport>(roundtrip_pt).is_ok());

        // Single-arm Eif and Scores contracts (including point_only round-trip).
        let mut single_eif = json!({
            "schema_version": 2, "estimation_mode": "single_arm", "status": "completed_with_interval",
            "engine_version": env!("CARGO_PKG_VERSION"), "occasions": 2, "nesting_mode": "full",
            "effective_nesting_depth": 1, "recursion": "indexed_backward_sdr_v2",
            "config": fixture["config"], "cohort_digest": "", "domain": [0, 1], "policy_image": [1, 1],
            "regularisation_status": "untrimmed", "regularisation_note": null,
            "sampling_unit": "participant", "independent_units": 1, "fold_digest": "", "shared_law_digest": "",
            "policy_factors": factors, "training_factors": [], "learning": [],
            "policy": arm_eif, "interval_unavailable_reasons": [], "timings": null
        });
        single_eif["config"]["report_detail"] = json!("eif");
        assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(single_eif.clone()).is_ok());

        let mut single_eif_ao = single_eif.clone();
        single_eif_ao["policy"]["augmented_outcome"] = json!({});
        let err = serde_json::from_value::<MultiWaveSingleArmRunReport>(single_eif_ao).unwrap_err();
        assert!(err.to_string().contains("augmented_outcome"), "{err}");

        let mut single_eif_unknown = single_eif.clone();
        single_eif_unknown["policy"]["unexpected_field"] = json!(true);
        assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(single_eif_unknown).is_err());

        let mut single_scores = single_eif.clone();
        single_scores["config"]["report_detail"] = json!("scores");
        single_scores["outer_membership"] = json!({"p1": 0});
        single_scores["policy"] = arm_scores;
        let dec_s = serde_json::from_value::<MultiWaveSingleArmRunReport>(single_scores.clone()).unwrap();
        let rt_s = serde_json::to_value(&dec_s).unwrap();
        assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(rt_s).is_ok());

        let mut single_scores_empty = single_scores.clone();
        single_scores_empty["policy"]["augmented_outcome"] = json!({});
        assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(single_scores_empty).is_err());

        let mut single_scores_pt = single_scores;
        single_scores_pt["status"] = json!("completed_point_only");
        single_scores_pt["interval_unavailable_reasons"] = json!(["point_only_requested"]);
        single_scores_pt["policy"] = arm_scores_pt;
        let dec_spt = serde_json::from_value::<MultiWaveSingleArmRunReport>(single_scores_pt).unwrap();
        let rt_spt = serde_json::to_value(&dec_spt).unwrap();
        assert!(rt_spt["policy"].get("unit_d").is_none());
        assert!(serde_json::from_value::<MultiWaveSingleArmRunReport>(rt_spt).is_ok());
    }
}
