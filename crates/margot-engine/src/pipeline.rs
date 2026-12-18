//! M7 partition-local recursion. Both arms consume the same fitted observed laws.
use crate::checkpoint::{label, Checkpoints, ReportLabel};
use crate::ensemble::{
    degraded_exposure_laws, degraded_nuisance_laws, fit_ensemble_budgeted, fit_with, map_ordered,
    prediction_batches, AllZeroPolicy, Candidate, Combiner, DegradedExposureLaw, Ensemble,
    EnsembleSpec, FitOptions, LearningRecord, Prepare, Views,
};
use crate::{EngineError, Result};
use margot_core::{
    encoding::{ordered_digest, ordered_sequence},
    OutcomeKind, RegularisationStatus, SamplingUnit,
};
pub use margot_core::{InferenceRequest, Trim, TrimScope, WeightMechanism};
use margot_data::*;
use margot_learners::{DesignMatrix, ResponseKind};
pub use margot_sdr::RiskRatioEstimate;
use margot_sdr::{
    estimate_paired_with_contributions, ArmPredictions, Participant, Specification, StepFactor,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    panic::{catch_unwind, AssertUnwindSafe},
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
    time::Instant,
};

pub(crate) const RUN_SCHEMA: u32 = 1;

#[derive(Clone, Debug, Default)]
pub struct PipelineOptions {
    pub checkpoint_dir: Option<PathBuf>,
    pub law_store_dir: Option<PathBuf>,
    pub continue_on_outcome_error: bool,
    pub preflight_failures: BTreeMap<String, crate::BatchOutcomeFailure>,
}

pub(crate) const INFERENCE_CONVENTION: &str = "D = w*(phi-point)/mean(w). U sums w*(phi-point) within independent units. Paired covariance uses the finite-unit correction. Eligible intervals use the two-sided 95% normal critical value. Weight-estimation uncertainty is omitted.";
pub(crate) const LEGACY_RECURSION: &str = concat!("Outer stage-one refits use the union of out-of-fold validation targets from {context}/inner/{f}. ",
            "Inner and penalty training sub-targets retain the nested approximation, with downstream predictions on the same training rows. Inner validation targets use held-out predictions and, under regularisation, a threshold fitted on the complementary training rows. ",
            "The final type-7 cap pools held-out joint factors after all fits are frozen.");
pub(crate) const POSITIVE_POOLED_RECURSION: &str = concat!("Outer stage-one refits use the union of out-of-fold validation targets from {context}/inner/{f}. ",
            "Inner and penalty training sub-targets retain the nested approximation, with downstream predictions on the same training rows. Inner validation targets use held-out predictions and, under regularisation, a positive-only threshold fitted on the complementary training rows. ",
            "The final type-7 cap pools strictly positive held-out joint factors after all fits are frozen.");
pub(crate) const PER_OCCASION_POSITIVE_RECURSION: &str = concat!("Outer stage-one refits use the union of out-of-fold validation targets from {context}/inner/{f}. ",
            "Inner and penalty training sub-targets retain the nested approximation, with downstream predictions on the same training rows. Inner validation targets use held-out predictions and, under regularisation, per-occasion positive-only thresholds fitted on the complementary training rows. ",
            "The final type-7 caps are fitted per occasion over strictly positive held-out joint factors after all fits are frozen.");

const ARMS: [&str; 2] = ["natural", "shift"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportDetail {
    #[default]
    Full,
    Compact,
    Eif,
    Scores,
}

impl ReportDetail {
    pub(crate) fn is_full(&self) -> bool {
        *self == Self::Full
    }

    pub(crate) fn keeps_audit(self) -> bool {
        self == Self::Full
    }

    pub(crate) fn keeps_eif(self) -> bool {
        matches!(self, Self::Full | Self::Eif | Self::Scores)
    }

    pub fn keeps_scores(self) -> bool {
        matches!(self, Self::Full | Self::Scores)
    }

    /// Law-store files store full or compact nuisance records; Eif and Scores share Compact law files.
    pub(crate) fn law_detail(self) -> Self {
        if self.keeps_audit() {
            Self::Full
        } else {
            Self::Compact
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineConfig {
    pub outer_folds: u16,
    #[serde(default, skip_serializing_if = "ReportDetail::is_full")]
    pub report_detail: ReportDetail,
    #[serde(default = "one_thread", skip_serializing_if = "is_one_thread")]
    pub max_threads: usize,
    #[serde(default)]
    pub all_zero_policy: AllZeroPolicy,
    #[serde(default)]
    pub request_risk_ratio: bool,
    #[serde(default)]
    pub skip_identity_exposure_laws: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fail_on_degraded_exposure_law: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fail_on_degraded_nuisance_law: bool,
    pub inner_folds: u16,
    pub root_seed: u64,
    pub exposure: Vec<Candidate>,
    pub observation: Vec<Candidate>,
    /// Optional terminal observation library. Earlier transitions always use `observation`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_r3: Option<Vec<Candidate>>,
    pub terminal: Vec<Candidate>,
    #[serde(default)]
    pub stage_one: Vec<Candidate>,
    pub outcome_kind: OutcomeKind,
    pub combiner: Combiner,
    #[serde(flatten)]
    pub trim: Trim,
    pub inference: InferenceRequest,
    pub weight_mechanism: Option<WeightMechanism>,
    #[serde(default = "timings_default")]
    pub record_timings: bool,
}
/// Configuration accepted in a schema-v1 run input.
pub type RunConfig = PipelineConfig;
fn one_thread() -> usize {
    1
}
fn is_one_thread(n: &usize) -> bool {
    *n == 1
}

// The untimed report contains scientific settings only. Run inputs retain the worker limit.
fn report_config<S: serde::Serializer>(
    config: &PipelineConfig,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    if config.record_timings {
        config.serialize(serializer)
    } else {
        PipelineConfig {
            max_threads: 1,
            ..config.clone()
        }
        .serialize(serializer)
    }
}
fn timings_default() -> bool {
    true
}

/// Images in exposure-domain order, shared across occasions or given in time order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    untagged,
    expecting = "expected policy images as one array of integers shared across occasions, or exactly two arrays of integers in occasion order, or a tagged policy object"
)]
pub enum PolicyImages {
    Shared(Vec<i32>),
    ByOccasion([Vec<i32>; 2]),
    Tagged(#[serde(deserialize_with = "crate::policy_report::tagged_policy")] PolicyInput),
}

type OccasionPolicies<'a> = [&'a TransitionKernel; 2];

impl PolicyImages {
    pub(crate) fn resolve(self, domain: &[i32]) -> Result<[TransitionKernel; 2]> {
        let [first, second] = match self {
            Self::Shared(map) => {
                let policy = TransitionKernel::deterministic(domain, map)?;
                return Ok([policy.clone(), policy]);
            }
            Self::ByOccasion(maps) => maps,
            Self::Tagged(policy) => {
                return policy
                    .resolve(domain, 2)?
                    .try_into()
                    .map_err(|_| DataError("expected two kernels").into())
            }
        };
        Ok([
            TransitionKernel::deterministic(domain, first)?,
            TransitionKernel::deterministic(domain, second)?,
        ])
    }

    fn from_policies(kernels: OccasionPolicies<'_>) -> Self {
        let [first, second] = kernels;
        if first.is_tagged() || second.is_tagged() {
            return Self::Tagged(PolicyInput::resolved(&kernels));
        }
        let first = first.images().expect("deterministic map");
        let second = second.images().expect("deterministic map");
        if first == second {
            Self::Shared(first.to_vec())
        } else {
            Self::ByOccasion([first.to_vec(), second.to_vec()])
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunInput {
    pub schema_version: u32,
    pub cohort: CohortColumns,
    pub natural: PolicyImages,
    pub shift: PolicyImages,
    pub config: RunConfig,
}
impl RunInput {
    pub fn run(self) -> Result<LmtpRunReport> {
        self.run_with_options(&PipelineOptions::default())
    }
    pub fn run_with_options(self, options: &PipelineOptions) -> Result<LmtpRunReport> {
        if self.schema_version != RUN_SCHEMA {
            return Err(EngineError::Invalid("unsupported run input schema".into()));
        }
        if matches!(
            self.config.report_detail,
            ReportDetail::Eif | ReportDetail::Scores
        ) {
            return Err(EngineError::Invalid(
                "report_detail = \"eif\" or \"scores\" requires schema version 2".into(),
            ));
        }
        if options.law_store_dir.is_some() {
            return Err(EngineError::Invalid(
                "--law-store-dir requires schema version 2".into(),
            ));
        }
        if options.continue_on_outcome_error {
            return Err(EngineError::Invalid(
                "--continue-on-outcome-error applies only to schema version 2 batches".into(),
            ));
        }
        let domain = &self.cohort.exposure_domain;
        let natural = self.natural.resolve(domain)?;
        let shift = self.shift.resolve(domain)?;
        run_with_policies(
            &PreparedCohort::new(self.cohort)?,
            [natural.each_ref(), shift.each_ref()],
            &self.config,
            options,
        )
    }
}
pub use margot_data::{Law, Support};
type Laws = BTreeMap<String, [Option<Law>; 2]>;
type LawRows = Vec<[Option<Law>; 2]>;
type Targets = BTreeMap<String, f64>;
type OutcomePair = [Option<f64>; 2];

#[derive(Debug, Serialize, Deserialize)]
pub struct ArmFactors {
    pub shared_law_digest: String,
    pub exposure_digest: String,
    pub observation_digest: String,
    pub threshold: Option<f64>,
    pub raw_joint: BTreeMap<String, [f64; 2]>,
    pub raw_exposure_ratios: BTreeMap<String, [Option<f64>; 2]>,
    pub support: [Support; 2],
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingFactors {
    pub context: String,
    #[serde(deserialize_with = "arm_label")]
    pub arm: ReportLabel,
    pub threshold: Option<f64>,
    pub raw_digest: String,
    pub support: [Support; 2],
}
pub(crate) fn arm_label<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<ReportLabel, D::Error> {
    label(&String::deserialize(de)?, &ARMS)
}
pub(crate) fn single_arm_label<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<ReportLabel, D::Error> {
    label(&String::deserialize(de)?, &["policy"])
}
pub(crate) fn single_arm_mode<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<ReportLabel, D::Error> {
    label(&String::deserialize(de)?, &["single_arm"])
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Estimate {
    pub point: f64,
    pub variance: Option<f64>,
    pub standard_error: Option<f64>,
    pub confidence_interval: Option<[f64; 2]>,
    #[serde(flatten)]
    pub diagnostics: margot_sdr::EstimateDiagnostics,
    #[serde(default)]
    pub augmented_outcome: BTreeMap<String, f64>,
    #[serde(default)]
    pub participant_d: BTreeMap<String, f64>,
    #[serde(default)]
    pub unit_u: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unit_d: BTreeMap<String, f64>,
}
impl Estimate {
    pub(crate) fn from_sdr(est: margot_sdr::Estimate<'_>) -> Self {
        Self::from_sdr_detail(est, true)
    }

    pub(crate) fn from_sdr_detail(est: margot_sdr::Estimate<'_>, keep_audit: bool) -> Self {
        let se = est.standard_error;
        Self {
            point: est.point,
            variance: se.map(|s| s * s),
            standard_error: se,
            confidence_interval: est.confidence_interval,
            diagnostics: est.diagnostics,
            augmented_outcome: est
                .contributions
                .iter()
                .map(|c| (c.participant_id.into(), c.phi))
                .collect(),
            participant_d: if keep_audit {
                est.contributions
                    .iter()
                    .map(|c| (c.participant_id.into(), c.d))
                    .collect()
            } else {
                BTreeMap::new()
            },
            unit_u: if keep_audit {
                est.unit_totals
                    .into_iter()
                    .map(|(id, u)| (id.into(), u))
                    .collect()
            } else {
                BTreeMap::new()
            },
            unit_d: est
                .unit_d
                .into_iter()
                .map(|(id, d)| (id.into(), d))
                .collect(),
        }
    }
}

#[derive(Default, Debug, Serialize, Deserialize)]
pub struct Timings {
    #[serde(default)]
    pub resumed_components: Vec<String>,
    pub shared_laws_seconds: f64,
    pub terminal_regression_seconds: f64,
    pub training_targets_seconds: f64,
    pub stage_one_seconds: f64,
    pub paired_sdr_seconds: f64,
    pub total_seconds: f64,
}
fn is_zero_usize(value: &usize) -> bool {
    *value == 0
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LmtpRunReport {
    pub schema_version: u32,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    pub status: ReportLabel,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    pub engine_version: ReportLabel,
    #[serde(serialize_with = "report_config")]
    pub config: PipelineConfig,
    pub regularisation_status: RegularisationStatus,
    pub regularisation_note: Option<String>,
    pub cohort_digest: String,
    pub domain: Vec<i32>,
    pub policy_images: [PolicyImages; 2],
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub policy_kind: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub resolved_policies: BTreeMap<String, crate::policy_report::RunPolicySummary>,
    pub sampling_unit: SamplingUnit,
    pub independent_units: usize,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    pub inference_convention: ReportLabel,
    #[serde(deserialize_with = "crate::checkpoint::report_label")]
    pub recursion: ReportLabel,
    pub fold_digest: String,
    pub outer_membership: BTreeMap<String, u16>,
    pub cross_fitted_laws: Laws,
    pub shared_law_digest: String,
    pub natural_factors: ArmFactors,
    pub shift_factors: ArmFactors,
    pub training_factors: Vec<TrainingFactors>,
    pub learning: Vec<LearningRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_exposure_laws: Vec<DegradedExposureLaw>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub degraded_nuisance_laws: Vec<DegradedExposureLaw>,
    #[serde(default)]
    pub nuisance_audit_performed: bool,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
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
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub trim_binding_warning: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::checkpoint::opt_report_label"
    )]
    pub interval_status: Option<ReportLabel>,
    pub natural: Estimate,
    pub shift: Estimate,
    pub contrast: Estimate,
    pub arm_covariance: Option<f64>,
    pub risk_ratio: Option<RiskRatioEstimate>,
    pub interval_unavailable_reasons: Vec<String>,
    pub timings: Option<Timings>,
}

pub(crate) fn predict(
    model: &Ensemble,
    view: &PredictionView<'_>,
    policy: Option<&TransitionKernel>,
) -> Result<Vec<f64>> {
    if let Some(kernel) = policy.filter(|k| k.images().is_none()) {
        return predict_kernel(model, view, kernel);
    }
    let mut values = Vec::with_capacity(view.len() * model.prediction_width());
    for batch in prediction_batches(view, policy) {
        values.extend(model.predict_dense(&batch?)?);
    }
    Ok(values)
}

pub(crate) fn predict_continuous_shift(
    model: &Ensemble,
    view: &PredictionView<'_>,
    shifted: &[Option<f64>],
) -> Result<Vec<f64>> {
    if model.prediction_width() != 1 {
        return Err(DataError("continuous shift requires scalar outcome predictions").into());
    }
    let mut values = Vec::with_capacity(view.len());
    for start in (0..view.len()).step_by(1024) {
        let end = (start + 1024).min(view.len());
        let rows = end - start;
        let mut data = Vec::with_capacity(rows * view.names().len());
        for i in start..end {
            view.push_shifted_continuous_into(i, shifted, &mut data)?;
        }
        let batch = DesignMatrix::new_scoring(view.names().to_vec(), rows, data)?;
        values.extend(model.predict_dense(&batch)?);
    }
    Ok(values)
}
// Predict at discrete destinations in domain order and average the fitted predictions.
fn predict_kernel(
    model: &Ensemble,
    view: &PredictionView<'_>,
    kernel: &TransitionKernel,
) -> Result<Vec<f64>> {
    if model.prediction_width() != 1 {
        return Err(DataError("policy pushforward requires scalar outcome predictions").into());
    }
    let p = view.names().len();
    let mut result = vec![0.0; view.len()];
    if view.is_empty() {
        return Ok(result);
    }
    // Validate outcome/domain contract once before streaming rows without per-row Vecs.
    let _ = view.kernel_features(0, kernel)?;
    let mut chunk_data = Vec::new();
    let mut sources = Vec::new();
    for start in (0..view.len()).step_by(1024) {
        let end = (start + 1024).min(view.len());
        let count = end - start;
        chunk_data.clear();
        chunk_data.reserve(count * p);
        sources.clear();
        sources.reserve(count);
        for i in start..end {
            view.push_features_into(i, &mut chunk_data)
                .ok_or(DataError("unknown prediction row"))?;
            let current = *chunk_data
                .last()
                .expect("outcome history includes current exposure");
            sources.push(kernel.index(current as i32)?);
        }
        for (d, &level) in kernel.domain().iter().enumerate() {
            let mut rows_and_weights = Vec::new();
            let mut data = Vec::new();
            for (j, &source) in sources.iter().enumerate() {
                let weight = kernel.probability(source, d);
                if weight > 0.0 {
                    rows_and_weights.push((start + j, weight));
                    let row = &chunk_data[j * p..(j + 1) * p];
                    data.extend_from_slice(&row[..p - 1]);
                    data.push(f64::from(level));
                }
            }
            if !rows_and_weights.is_empty() {
                let batch =
                    DesignMatrix::new_scoring(view.names().to_vec(), rows_and_weights.len(), data)?;
                for ((i, weight), value) in rows_and_weights
                    .into_iter()
                    .zip(model.predict_dense(&batch)?)
                {
                    if weight == 1.0 {
                        result[i] = value;
                    } else {
                        result[i] += weight * value;
                    }
                }
            }
        }
    }
    Ok(result)
}

pub(crate) fn ensemble_spec<'a>(
    config: &PipelineConfig,
    kind: &'a ResponseKind,
    library: &'a [Candidate],
) -> EnsembleSpec<'a> {
    EnsembleSpec {
        kind,
        library,
        combiner: config.combiner,
        all_zero_policy: config.all_zero_policy,
        inner_folds: config.inner_folds,
        root_seed: config.root_seed,
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitTargets {
    row_id_digest: String,
    training: [Vec<f64>; 2],
    validation: [Targets; 2],
}
struct Downstream<'a> {
    // Each partition has one fitted observed law and terminal regression for both arms.
    laws: [LawRows; 2],
    m2: [TerminalPredictions<'a>; 2],
}
struct TerminalPredictions<'a> {
    view: PredictionView<'a>,
    by_arm: [Vec<f64>; 2],
}
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LawPredictions {
    pub(crate) row_digest: String,
    pub(crate) values: Vec<f64>,
}

#[derive(Clone)]
pub(crate) struct LawFit {
    pub(crate) predictions: Arc<[LawPredictions; 2]>,
    pub(crate) record: Arc<LearningRecord>,
}

impl LawFit {
    pub(crate) fn project_compact(&mut self) {
        let record = Arc::make_mut(&mut self.record);
        record.inner_membership.clear();
        for candidate in &mut record.candidates {
            candidate.validation_predictions.clear();
            candidate.fits.clear();
            for penalty in &mut candidate.tuning {
                penalty.fold_membership.clear();
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SharedLawKey {
    task: String,
    include_training: bool,
    partition_digest: String,
    spec_digest: String,
}

// Each cache belongs to one batch and one outer fold.
#[derive(Default)]
pub(crate) struct SharedLawCache {
    fits: BTreeMap<SharedLawKey, CachedLawFit>,
    partition_digests: HashMap<(String, u64, u16, usize, usize), String>,
    risk_row_digests: HashMap<(String, u64, u16, usize, usize, usize), String>,
    pub(crate) fit_attempts: usize,
    pub(crate) fit_seconds: f64,
}

type InflightMap<K> = Mutex<HashMap<K, (Arc<Mutex<()>>, usize)>>;

#[derive(Default)]
pub(crate) struct FoldSharedCache {
    cache: RwLock<SharedLawCache>,
    inflight: InflightMap<SharedLawKey>,
}

impl FoldSharedCache {
    pub(crate) fn partition_digest(
        &self,
        path: &str,
        root_seed: u64,
        inner_folds: u16,
        n_train: usize,
        n_valid: usize,
        compute: impl FnOnce() -> String,
    ) -> String {
        if path.contains("/penalty/") {
            return compute();
        }
        let key = (path.to_owned(), root_seed, inner_folds, n_train, n_valid);
        if let Some(hit) = self
            .cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .partition_digests
            .get(&key)
            .cloned()
        {
            return hit;
        }
        let digest = compute();
        let mut guard = self
            .cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.partition_digests.entry(key).or_insert(digest).clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn risk_row_digest(
        &self,
        path: &str,
        root_seed: u64,
        inner_folds: u16,
        side: usize,
        occasion: usize,
        view_len: usize,
        compute: impl FnOnce() -> String,
    ) -> String {
        if path.contains("/penalty/") {
            return compute();
        }
        let key = (
            path.to_owned(),
            root_seed,
            inner_folds,
            side,
            occasion,
            view_len,
        );
        if let Some(hit) = self
            .cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .risk_row_digests
            .get(&key)
            .cloned()
        {
            return hit;
        }
        let digest = compute();
        let mut guard = self
            .cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.risk_row_digests.entry(key).or_insert(digest).clone()
    }

    pub(crate) fn lookup(
        &self,
        task: &str,
        include_training: bool,
        partition_digest: &str,
        spec_digest: &str,
        report_detail: ReportDetail,
    ) -> Result<Option<LawFit>> {
        let guard = self
            .cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.lookup(
            task,
            include_training,
            partition_digest,
            spec_digest,
            report_detail,
        )
    }

    /// Look up or fit a shared law with per-key single-flight deduplication across concurrent outcomes.
    /// `fit` returns `(LawFit, recovered_from_disk, fit_seconds_when_fitted)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_fit(
        &self,
        task: &str,
        include_training: bool,
        partition_digest: &str,
        spec_digest: String,
        report_detail: ReportDetail,
        budget: Option<&crate::ensemble::ThreadBudget>,
        fit: impl FnOnce() -> Result<(LawFit, bool, Option<f64>)>,
    ) -> Result<(LawFit, bool)> {
        if let Some(hit) = self.lookup(
            task,
            include_training,
            partition_digest,
            &spec_digest,
            report_detail,
        )? {
            return Ok((hit, false));
        }
        let key = SharedLawKey {
            task: task.to_owned(),
            include_training,
            partition_digest: partition_digest.to_owned(),
            spec_digest: spec_digest.clone(),
        };
        let key_lock = {
            let mut map = self
                .inflight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = map
                .entry(key.clone())
                .or_insert_with(|| (Arc::new(Mutex::new(())), 0));
            entry.1 += 1;
            entry.0.clone()
        };
        struct InflightCleanup<'a, K: Eq + std::hash::Hash> {
            map: &'a InflightMap<K>,
            key: K,
        }
        impl<K: Eq + std::hash::Hash> Drop for InflightCleanup<'_, K> {
            fn drop(&mut self) {
                let mut map = self
                    .map
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = map.get_mut(&self.key) {
                    entry.1 = entry.1.saturating_sub(1);
                    if entry.1 == 0 {
                        map.remove(&self.key);
                    }
                }
            }
        }
        let _cleanup = InflightCleanup {
            map: &self.inflight,
            key,
        };
        let _single_flight = match key_lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let _lent = budget.map(crate::ensemble::ThreadBudget::lend_one);
                key_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            }
        };
        if let Some(hit) = self.lookup(
            task,
            include_training,
            partition_digest,
            &spec_digest,
            report_detail,
        )? {
            return Ok((hit, false));
        }
        let result = match catch_unwind(AssertUnwindSafe(fit)) {
            Ok(res) => res,
            Err(payload) => {
                let message = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_owned()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "non-string panic payload".to_owned()
                };
                return Err(EngineError::SharedLaw(Box::new(EngineError::Panic {
                    context: task.to_owned(),
                    message,
                })));
            }
        };
        match result {
            Ok((fitted, recovered, elapsed)) => {
                let mut guard = self
                    .cache
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(seconds) = elapsed {
                    guard.fit_attempts += 1;
                    guard.fit_seconds += seconds;
                }
                guard.insert(
                    task,
                    include_training,
                    partition_digest,
                    spec_digest,
                    report_detail,
                    fitted.clone(),
                );
                Ok((fitted, recovered))
            }
            Err(err) => Err(err),
        }
    }

    pub(crate) fn record_failed_attempt(&self, seconds: f64) {
        let mut guard = self
            .cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.fit_attempts += 1;
        guard.fit_seconds += seconds;
    }

    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub(crate) fn drain_timings(&self) -> (usize, f64) {
        let mut guard = self
            .cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seconds = std::mem::take(&mut guard.fit_seconds);
        (guard.fit_attempts, seconds)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct TerminalObsKey {
    final_observation_digest: String,
    task: String,
    include_training: bool,
    partition_digest: String,
    spec_digest: String,
}

/// Bounded in-RAM cache for terminal observation (`q_T`) laws shared by outcomes with the
/// same final observation mask within a batch.
#[derive(Default)]
pub(crate) struct TerminalObsCache {
    entries: RwLock<HashMap<TerminalObsKey, CachedLawFit>>,
    inflight: InflightMap<TerminalObsKey>,
}

impl TerminalObsCache {
    const MAX_ENTRIES: usize = 256;

    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn lookup(&self, key: &TerminalObsKey, report_detail: ReportDetail) -> Option<LawFit> {
        let guard = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = guard.get(key)?;
        let target_detail = report_detail.law_detail();
        if saved.report_detail.keeps_audit() || !target_detail.keeps_audit() {
            let mut fit = saved.fit.clone();
            if saved.report_detail.keeps_audit() && !target_detail.keeps_audit() {
                fit.project_compact();
            }
            return Some(fit);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_fit(
        &self,
        final_observation_digest: &str,
        task: &str,
        include_training: bool,
        partition_digest: &str,
        spec_digest: String,
        report_detail: ReportDetail,
        is_shared_law: bool,
        budget: Option<&crate::ensemble::ThreadBudget>,
        fit: impl FnOnce() -> Result<(LawFit, bool)>,
    ) -> Result<(LawFit, bool)> {
        let key = TerminalObsKey {
            final_observation_digest: final_observation_digest.to_owned(),
            task: task.to_owned(),
            include_training,
            partition_digest: partition_digest.to_owned(),
            spec_digest,
        };
        if let Some(hit) = self.lookup(&key, report_detail) {
            return Ok((hit, false));
        }
        let key_lock = {
            let mut map = self
                .inflight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = map
                .entry(key.clone())
                .or_insert_with(|| (Arc::new(Mutex::new(())), 0));
            entry.1 += 1;
            entry.0.clone()
        };
        struct ObsInflightCleanup<'a> {
            map: &'a InflightMap<TerminalObsKey>,
            key: TerminalObsKey,
        }
        impl Drop for ObsInflightCleanup<'_> {
            fn drop(&mut self) {
                let mut map = self
                    .map
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = map.get_mut(&self.key) {
                    entry.1 = entry.1.saturating_sub(1);
                    if entry.1 == 0 {
                        map.remove(&self.key);
                    }
                }
            }
        }
        let _cleanup = ObsInflightCleanup {
            map: &self.inflight,
            key: key.clone(),
        };
        let _single_flight = match key_lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let _lent = budget.map(crate::ensemble::ThreadBudget::lend_one);
                key_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            }
        };
        if let Some(hit) = self.lookup(&key, report_detail) {
            return Ok((hit, false));
        }
        let (fitted, recovered) = match catch_unwind(AssertUnwindSafe(fit)) {
            Ok(res) => res?,
            Err(payload) => {
                let message = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_owned()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "non-string panic payload".to_owned()
                };
                let panic_err = EngineError::Panic {
                    context: task.to_owned(),
                    message,
                };
                return Err(if is_shared_law {
                    EngineError::SharedLaw(Box::new(panic_err))
                } else {
                    panic_err
                });
            }
        };
        let mut guard = self
            .entries
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() < Self::MAX_ENTRIES || guard.contains_key(&key) {
            guard.insert(
                key,
                CachedLawFit {
                    include_training,
                    partition_digest: partition_digest.to_owned(),
                    report_detail: report_detail.law_detail(),
                    fit: fitted.clone(),
                },
            );
        }
        Ok((fitted, recovered))
    }
}

struct CachedLawFit {
    include_training: bool,
    partition_digest: String,
    report_detail: ReportDetail,
    fit: LawFit,
}

impl SharedLawCache {
    pub(crate) fn fit_count(&self) -> usize {
        self.fit_attempts
    }

    pub(crate) fn lookup(
        &self,
        task: &str,
        include_training: bool,
        partition_digest: &str,
        spec_digest: &str,
        report_detail: ReportDetail,
    ) -> Result<Option<LawFit>> {
        let key = SharedLawKey {
            task: task.to_owned(),
            include_training,
            partition_digest: partition_digest.to_owned(),
            spec_digest: spec_digest.to_owned(),
        };
        let Some(saved) = self.fits.get(&key) else {
            return Ok(None);
        };
        if saved.include_training != include_training || saved.partition_digest != partition_digest
        {
            return Err(EngineError::SharedLaw(Box::new(EngineError::Invalid(
                format!(
                    "shared law cache mismatch for {task}: expected ({include_training}, {partition_digest}), found ({}, {})",
                    saved.include_training, saved.partition_digest
                ),
            ))));
        }
        let target_detail = report_detail.law_detail();
        if saved.report_detail.keeps_audit() || !target_detail.keeps_audit() {
            let mut fit = saved.fit.clone();
            if saved.report_detail.keeps_audit() && !target_detail.keeps_audit() {
                fit.project_compact();
            }
            return Ok(Some(fit));
        }
        Ok(None)
    }

    pub(crate) fn insert(
        &mut self,
        task: &str,
        include_training: bool,
        partition_digest: &str,
        spec_digest: String,
        report_detail: ReportDetail,
        fit: LawFit,
    ) {
        let key = SharedLawKey {
            task: task.to_owned(),
            include_training,
            partition_digest: partition_digest.to_owned(),
            spec_digest,
        };
        self.fits.insert(
            key,
            CachedLawFit {
                include_training,
                partition_digest: partition_digest.to_owned(),
                report_detail: report_detail.law_detail(),
                fit,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_fit(
        &mut self,
        task: &str,
        include_training: bool,
        partition_digest: &str,
        spec_digest: String,
        report_detail: ReportDetail,
        fit: impl FnOnce() -> Result<LawFit>,
    ) -> Result<LawFit> {
        if let Some(hit) = self.lookup(
            task,
            include_training,
            partition_digest,
            &spec_digest,
            report_detail,
        )? {
            return Ok(hit);
        }
        let started = Instant::now();
        let result = fit();
        self.fit_attempts += 1;
        self.fit_seconds += started.elapsed().as_secs_f64();
        let fit = result?;
        self.insert(
            task,
            include_training,
            partition_digest,
            spec_digest,
            report_detail,
            fit.clone(),
        );
        Ok(fit)
    }
}

struct Runner<'a> {
    threads: usize,
    shared_cache: Option<&'a mut SharedLawCache>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    config: &'a PipelineConfig,
    domain: &'a [i32],
    policies: [OccasionPolicies<'a>; 2],
    skip_exposure: [bool; 2],
    learning: Vec<LearningRecord>,
    training_factors: Vec<TrainingFactors>,
    times: Timings,
}
impl Runner<'_> {
    fn fit_options(&self) -> FitOptions {
        FitOptions {
            detail: self.config.report_detail,
            threads: self.threads,
            outer_workers: 1,
            budget: None,
            cancel: self.cancel.clone(),
            recursive_targets: false,
        }
    }

    fn fit_law(
        &mut self,
        part: &Partition<'_>,
        role: Role,
        task: &str,
        include_training: bool,
        partition_digest: Option<&str>,
    ) -> Result<LawFit> {
        let (kind, library) = match role {
            Role::Exposure(_) => (
                ResponseKind::Categorical(self.domain.to_vec()),
                &self.config.exposure,
            ),
            Role::Observation(Stage::First) => (ResponseKind::Binary, &self.config.observation),
            Role::Observation(Stage::Second) => (
                ResponseKind::Binary,
                self.config
                    .observation_r3
                    .as_ref()
                    .unwrap_or(&self.config.observation),
            ),
            Role::Outcome(_) => {
                return Err(DataError("expected an exposure or observation law").into())
            }
        };
        // Only these three responses depend exclusively on the shared cohort.
        let options = self.fit_options();
        let spec = ensemble_spec(self.config, &kind, library);
        let cache = self
            .shared_cache
            .as_deref_mut()
            .filter(|_| matches!(role, Role::Exposure(_) | Role::Observation(Stage::First)));
        let fit = || {
            let (model, record) = fit_ensemble_budgeted(part, role, spec, task, options.clone())?;
            let mut predictions: [LawPredictions; 2] = Default::default();
            for (s, side) in [Side::Training, Side::Validation]
                .into_iter()
                .enumerate()
                .skip(usize::from(!include_training))
            {
                let view = part.predict_on(side, role)?;
                predictions[s] = LawPredictions {
                    row_digest: ordered_digest(&ordered_sequence(view.row_ids())),
                    values: predict(&model, &view, None)?,
                };
            }
            Ok(LawFit {
                predictions: Arc::new(predictions),
                record: Arc::new(record),
            })
        };
        if let Some(cache) = cache {
            let digest =
                partition_digest.ok_or(DataError("missing shared law partition digest"))?;
            let spec_digest = ordered_digest(&spec);
            cache.get_or_fit(
                task,
                include_training,
                digest,
                spec_digest,
                options.detail,
                fit,
            )
        } else {
            fit()
        }
    }

    fn shared_laws(
        &mut self,
        part: &Partition<'_>,
        context: &str,
        include_training: bool,
    ) -> Result<[LawRows; 2]> {
        let start = Instant::now();
        let sides = [Side::Training, Side::Validation]
            .into_iter()
            .enumerate()
            .skip(usize::from(!include_training));
        let partition_digest = self.shared_cache.as_ref().map(|_| {
            ordered_digest(
                &[Side::Training, Side::Validation]
                    .map(|side| ordered_sequence(part.row_ids(side))),
            )
        });
        let mut laws: [LawRows; 2] = Default::default();
        for (s, side) in sides.clone() {
            laws[s].resize_with(part.row_ids(side).len(), || [None, None]);
        }
        for (t, stage) in [Stage::First, Stage::Second].into_iter().enumerate() {
            let exposure_task = format!("{context}/g{}", t + 1);
            let masses = if self.skip_exposure[t] {
                None
            } else {
                let fit = self.fit_law(
                    part,
                    Role::Exposure(stage),
                    &exposure_task,
                    include_training,
                    partition_digest.as_deref(),
                )?;
                self.learning.push((*fit.record).clone());
                Some(fit.predictions)
            };
            let q = self.fit_law(
                part,
                Role::Observation(stage),
                &format!("{context}/q{}", t + 1),
                include_training,
                partition_digest.as_deref(),
            )?;
            let mut q_record = (*q.record).clone();
            q_record.skipped_identity_exposure_law = self.skip_exposure[t].then_some(exposure_task);
            self.learning.push(q_record);
            for (s, side) in sides.clone() {
                let baseline = part.baseline_rows(side);
                if baseline.len() != laws[s].len() {
                    return Err(DataError("law rows differ from the partition side").into());
                }
                let reached = baseline.clone().filter(|r| r.observed[t]);
                let ids = ordered_digest(&ordered_sequence(reached.map(|r| r.id)));
                let probs = &q.predictions[s];
                let exposure = masses.as_ref().map(|both| &both[s]);
                if probs.row_digest != ids || exposure.is_some_and(|m| m.row_digest != ids) {
                    return Err(
                        DataError("law prediction outside its partition side or risk set").into(),
                    );
                }
                let width = self.domain.len();
                let mut rows = exposure.map(|m| m.values.chunks_exact(width));
                if rows
                    .as_ref()
                    .is_some_and(|v| !v.remainder().is_empty() || v.len() != probs.values.len())
                {
                    return Err(DataError("law prediction counts differ from the risk set").into());
                }
                let mut probabilities = probs.values.iter();
                for (_, slots) in baseline.zip(&mut laws[s]).filter(|(r, _)| r.observed[t]) {
                    let &prob = probabilities
                        .next()
                        .ok_or(DataError("missing observation prediction"))?;
                    let g = match &mut rows {
                        Some(values) => values
                            .next()
                            .ok_or(DataError("missing reached exposure prediction"))?
                            .to_vec(),
                        None => Vec::new(),
                    };
                    slots[t] = Some(Law {
                        g,
                        p_shift: None,
                        q: prob,
                    });
                }
                if probabilities.len() != 0 {
                    return Err(DataError("extra law predictions outside the risk set").into());
                }
            }
        }
        self.times.shared_laws_seconds += start.elapsed().as_secs_f64();
        Ok(laws)
    }

    fn check_outcome_support(
        &self,
        part: &Partition<'_>,
        context: &str,
        nested: bool,
    ) -> Result<()> {
        // outer fits evaluate both regressions on validation rows. nested
        // fits evaluate only the terminal regression, on both sides.
        let start = usize::from(nested);
        if self.policies[1][start..].iter().all(|k| k.is_identity()) {
            return Ok(());
        }
        let rows = [Side::Training, Side::Validation].map(|side| {
            part.baseline_rows(side)
                .map(|r| (r.exposure, r.observed))
                .collect::<Vec<_>>()
        });
        for (t, &kernel) in self.policies[1].iter().enumerate().skip(start) {
            if let Some(level) = crate::multi_wave::unsupported_destination(
                &rows,
                kernel,
                nested,
                |(exposure, _)| exposure[t],
                |(_, observed)| observed[t + 1],
            )? {
                let reason = if rows[0].iter().any(|(a, _)| a[t] == Some(level)) {
                    "policy-demanded level unseen in outcome training fold"
                } else {
                    "policy-demanded exposure absent from training (zero fitted mass in active-class models)"
                };
                return Err(EngineError::Invalid(format!(
                    "{context}/shift: {reason} at occasion {} (level {level})",
                    t + 1
                )));
            }
        }
        Ok(())
    }

    fn terminal_model(
        &self,
        part: &Partition<'_>,
        context: &str,
    ) -> Result<(Ensemble, LearningRecord)> {
        let kind = match self.config.outcome_kind {
            OutcomeKind::Binary => ResponseKind::Binary,
            OutcomeKind::Continuous => ResponseKind::Real,
        };
        let role = Role::Outcome(Stage::Second);
        fit_ensemble_budgeted(
            part,
            role,
            ensemble_spec(self.config, &kind, &self.config.terminal),
            &format!("{context}/m2"),
            self.fit_options(),
        )
    }

    fn downstream<'a>(&mut self, part: &Partition<'a>, context: &str) -> Result<Downstream<'a>> {
        self.check_outcome_support(part, context, true)?;
        let start = Instant::now();
        let (terminal, record) = self.terminal_model(part, context)?;
        let role = Role::Outcome(Stage::Second);
        let predictions = |side| -> Result<_> {
            let view = part.predict_on(side, role)?;
            let by_arm = [
                predict(&terminal, &view, None)?,
                predict(&terminal, &view, Some(self.policies[1][1]))?,
            ];
            if by_arm.iter().any(|values| values.len() != view.len()) {
                return Err(DataError("terminal predictions differ from the risk set").into());
            }
            Ok(TerminalPredictions { view, by_arm })
        };
        let m2 = [predictions(Side::Training)?, predictions(Side::Validation)?];
        // Only the terminal predictions need to coexist with the two occasions' law rows.
        drop(terminal);
        self.times.terminal_regression_seconds += start.elapsed().as_secs_f64();
        let laws = self.shared_laws(part, context, true)?;
        self.learning.push(record);
        Ok(Downstream { laws, m2 })
    }
    fn fit_stage_one<'a>(
        &mut self,
        part: &Partition<'a>,
        context: &str,
        arm: usize,
        cache: &mut TargetCache,
    ) -> Result<BTreeMap<String, [f64; 2]>> {
        let spec = ensemble_spec(self.config, &ResponseKind::Real, &self.config.stage_one);
        let policy = self.policies[arm][0];
        let options = self.fit_options();
        let started = Instant::now();
        let downstream_seconds = |r: &Runner<'_>| {
            r.times.shared_laws_seconds
                + r.times.terminal_regression_seconds
                + r.times.training_targets_seconds
        };
        let before = downstream_seconds(self);
        // Identical split names across arms make each child downstream fit reusable.
        // The cache lives only in this outer fold and keys include the entire child split path.
        let mut prepare = |child: &Partition<'a>, key: &str, score: bool| {
            use std::collections::btree_map::Entry;
            if key != context || score {
                if let Entry::Vacant(entry) = cache.entry(key.to_owned()).or_default().entry(score)
                {
                    let down = self.downstream(child, key)?;
                    entry.insert(self.targets(child, key, score, &down)?);
                }
            }
            stage_views(child, cache, spec.inner_folds, context, key, score, arm)
        };
        let (predictions, record) = stage_model(
            part,
            spec,
            context,
            arm,
            policy,
            FitOptions {
                recursive_targets: true,
                ..options
            },
            &mut prepare,
        )?;
        self.learning.push(record);
        self.times.stage_one_seconds +=
            (started.elapsed().as_secs_f64() - (downstream_seconds(self) - before)).max(0.0);
        Ok(predictions)
    }

    fn parallel_stage_one(
        &mut self,
        part: &Partition<'_>,
        context: &str,
        cache: &mut TargetCache,
    ) -> Result<Vec<Result<StageFit>>> {
        // Without penalty grids the inner splits are known before either arm fits.
        // Compute both sets of targets with the full fold budget, then share them read-only.
        let spec = ensemble_spec(self.config, &ResponseKind::Real, &self.config.stage_one);
        let splits = assign_nested_folds(part, spec.inner_folds, spec.root_seed, context)?;
        let mut failed_prepare = None;
        for fold in 0..spec.inner_folds {
            let child = splits.partition(fold)?;
            let key = format!("{context}/inner/{fold}");
            let targets = self
                .downstream(&child, &key)
                .and_then(|down| self.targets(&child, &key, true, &down));
            match targets {
                Ok(targets) => {
                    cache.entry(key).or_default().insert(true, targets);
                }
                Err(error) => {
                    // Deliver the failure at its original inner fold so earlier
                    // candidate records are retained in the natural-arm error report.
                    failed_prepare = Some((key, error));
                    break;
                }
            }
        }
        let started = Instant::now();
        let arms = match failed_prepare {
            Some(error) => vec![(0, Some(error))],
            None => vec![(0, None), (1, None)],
        };
        let arm_count = arms.len();
        let fits = map_ordered(arms, arm_count, |(arm, mut failure)| {
            let threads = thread_budget(self.threads, arm_count, arm);
            stage_model(
                part,
                spec,
                context,
                arm,
                self.policies[arm][0],
                FitOptions {
                    threads,
                    ..self.fit_options()
                },
                &mut |child, key, score| {
                    if failure.as_ref().is_some_and(|(failed, _)| failed == key) {
                        return Err(failure.take().unwrap().1);
                    }
                    stage_views(child, cache, spec.inner_folds, context, key, score, arm)
                },
            )
        })?;
        self.times.stage_one_seconds += started.elapsed().as_secs_f64();
        Ok(fits)
    }

    fn targets(
        &mut self,
        part: &Partition<'_>,
        context: &str,
        score: bool,
        down: &Downstream<'_>,
    ) -> Result<SplitTargets> {
        let start = Instant::now();
        let scope = CapScope::Training(context.into());
        let training: Vec<_> = part.baseline_rows(Side::Training).collect();
        let mut targets = SplitTargets {
            row_id_digest: ordered_digest(&ordered_sequence(
                training.iter().filter(|r| r.observed[1]).map(|r| r.id),
            )),
            ..Default::default()
        };
        for (arm, &arm_name) in ARMS.iter().enumerate() {
            let raw = factors(
                &training,
                down.laws[0].iter().map(Some),
                self.policies[arm],
                self.skip_exposure,
                arm_name,
                &scope,
            )?;
            let cap = cap(self.config.trim, arm_name, &scope, &raw.steps)?;
            let stats = support(&training, &raw, cap.as_ref());
            self.training_factors.push(TrainingFactors {
                context: context.into(),
                arm: arm_name,
                threshold: cap.as_ref().and_then(PooledCap::shared_threshold),
                raw_digest: ordered_digest(&ordered_sequence(
                    training
                        .iter()
                        .zip(&raw.steps)
                        .map(|(r, steps)| (r.id, steps.map(|s| s.value()))),
                )),
                support: stats,
            });
            let augment = |rows: &[BaselineRow<'_>],
                           f: &Factors<'_>,
                           s: usize,
                           save: &mut dyn FnMut(&str, f64)|
             -> Result<()> {
                if rows.len() != f.steps.len() {
                    return Err(DataError("joint factors differ from the baseline rows").into());
                }
                let terminal = &down.m2[s];
                let mut predictions = terminal
                    .view
                    .row_ids()
                    .zip(terminal.by_arm[0].iter().zip(&terminal.by_arm[arm]));
                for (row, joint) in rows.iter().zip(&f.steps).filter(|(r, _)| r.observed[1]) {
                    let (id, (&natural, &assigned)) = predictions
                        .next()
                        .ok_or(DataError("missing terminal prediction"))?;
                    if id != row.id {
                        return Err(DataError(
                            "terminal prediction IDs differ from the reached rows",
                        )
                        .into());
                    }
                    let h = match &cap {
                        Some(c) => c.apply_at(1, joint[1])?.value(),
                        None => joint[1].value(),
                    };
                    let target = if h == 0.0 {
                        assigned
                    } else {
                        assigned
                            + h * (row.outcome.ok_or(DataError("missing observed outcome"))?
                                - natural)
                    };
                    if !target.is_finite() {
                        return Err(DataError("nonfinite recursive training target").into());
                    }
                    save(row.id, target);
                }
                if predictions.len() != 0 {
                    return Err(DataError("extra terminal predictions outside the risk set").into());
                }
                Ok(())
            };
            if !targets.training[arm].is_empty() {
                return Err(DataError("training targets already populated for this arm").into());
            }
            augment(&training, &raw, 0, &mut |_, target| {
                targets.training[arm].push(target)
            })?;
            drop(raw);
            if score {
                let valid: Vec<_> = part.baseline_rows(Side::Validation).collect();
                let raw = factors(
                    &valid,
                    down.laws[1].iter().map(Some),
                    self.policies[arm],
                    self.skip_exposure,
                    arm_name,
                    &scope,
                )?;
                augment(&valid, &raw, 1, &mut |id, target| {
                    targets.validation[arm].insert(id.to_owned(), target);
                })?;
            }
        }
        self.times.training_targets_seconds += start.elapsed().as_secs_f64();
        Ok(targets)
    }
}
type StagePredictions = BTreeMap<String, [f64; 2]>;
type StageFit = (StagePredictions, LearningRecord);

fn stage_views<'a>(
    child: &Partition<'a>,
    cache: &TargetCache,
    inner_folds: u16,
    context: &str,
    key: &str,
    score: bool,
    arm: usize,
) -> Result<Views<'a>> {
    let role = Role::Outcome(Stage::First);
    if key == context && !score {
        // Both arms can refit concurrently. Borrow their held-out IDs from the fold cache.
        let mut targets = Vec::new();
        for f in 0..inner_folds {
            let key = format!("{context}/inner/{f}");
            let split = cache
                .get(&key)
                .and_then(|entries| entries.get(&true))
                .ok_or(DataError("missing inner validation targets"))?;
            targets.extend(&split.validation[arm]);
        }
        // Partitions and risk-set filters preserve the cohort's byte order by participant ID.
        targets.sort_unstable_by_key(|&(id, _)| id);
        if targets.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(DataError("duplicate inner validation target in outer refit").into());
        }
        let digest = ordered_digest(&ordered_sequence(targets.iter().map(|&(id, _)| id)));
        let values: Vec<_> = targets.into_iter().map(|(_, &target)| target).collect();
        return Ok(Views {
            train: child.stage_one_training(&values, &digest)?,
            score: None,
        });
    }
    let pair = cache
        .get(key)
        .and_then(|entries| entries.get(&score))
        .ok_or(DataError("missing split targets"))?;
    Ok(Views {
        train: child.stage_one_training(&pair.training[arm], &pair.row_id_digest)?,
        score: score
            .then(|| child.score_rows(role, Some(&pair.validation[arm])))
            .transpose()?,
    })
}

fn stage_model<'a>(
    part: &Partition<'a>,
    spec: EnsembleSpec<'_>,
    context: &str,
    arm: usize,
    policy: &TransitionKernel,
    options: FitOptions,
    prepare: &mut Prepare<'_, 'a>,
) -> Result<StageFit> {
    // Augmented stage-one responses are real, including for a binary terminal outcome.
    let (model, record) = fit_with(
        part,
        spec,
        context,
        &format!("{context}/{}", ARMS[arm]),
        options,
        prepare,
    )?;
    let view = part.predict_on(Side::Validation, Role::Outcome(Stage::First))?;
    let observed = predict(&model, &view, None)?;
    let assigned = predict(&model, &view, Some(policy))?;
    let predictions = observed
        .into_iter()
        .zip(assigned)
        .enumerate()
        .map(|(i, (a, b))| (view.row_id(i).unwrap().to_owned(), [a, b]))
        .collect();
    Ok((predictions, record))
}

struct Factors<'a> {
    skip_exposure: [bool; 2],
    steps: Vec<[RawJointStepFactor<'a>; 2]>,
    ratios: Vec<[Option<RawExposureRatio>; 2]>,
}
fn factors<'a, 'law>(
    rows: &[BaselineRow<'_>],
    laws: impl ExactSizeIterator<Item = Option<&'law [Option<Law>; 2]>>,
    policies: OccasionPolicies<'_>,
    skip_exposure: [bool; 2],
    arm: &'a str,
    scope: &'a CapScope,
) -> Result<Factors<'a>> {
    if rows.len() != laws.len() {
        return Err(DataError("law count differs from the baseline row count").into());
    }
    let mut steps = Vec::with_capacity(rows.len());
    let mut ratios = Vec::with_capacity(rows.len());
    for (row, laws) in rows.iter().zip(laws) {
        let laws = laws.ok_or(DataError("missing participant law"))?;
        let mut joint = [RawJointStepFactor::unreached(arm, scope); 2];
        let mut exposure = [None; 2];
        for t in 0..2 {
            if !row.observed[t] {
                continue;
            }
            let law = laws[t].as_ref().ok_or(DataError("missing reached law"))?;
            let observed = row.exposure[t].ok_or(DataError("missing reached exposure"))?;
            let ratio = if skip_exposure[t] {
                policies[t].identity_ratio(observed)?
            } else {
                policies[t].ratio(observed, &law.g)?
            };
            exposure[t] = Some(ratio);
            joint[t] = if row.observed[t + 1] {
                RawJointStepFactor::observed(arm, scope, ratio, law.q)?
            } else {
                RawJointStepFactor::censored(arm, scope)
            };
        }
        steps.push(joint);
        ratios.push(exposure);
    }
    Ok(Factors {
        skip_exposure,
        steps,
        ratios,
    })
}
fn laws_in_row_order<'a>(
    rows: &'a [BaselineRow<'a>],
    laws: &'a Laws,
) -> Result<impl ExactSizeIterator<Item = Option<&'a [Option<Law>; 2]>> + 'a> {
    if laws.len() != rows.len() {
        return Err(DataError("participant law count differs from the cohort size").into());
    }
    Ok(rows.iter().map(|row| laws.get(row.id)))
}
fn cap(
    trim: Trim,
    arm: &str,
    scope: &CapScope,
    steps: &[[RawJointStepFactor; 2]],
) -> Result<Option<PooledCap>> {
    Ok(PooledCap::fit_with_trim(arm, scope.clone(), steps, trim)?)
}
fn support(rows: &[BaselineRow<'_>], raw: &Factors<'_>, cap: Option<&PooledCap>) -> [Support; 2] {
    let caps = cap.map_or_else(|| vec![None; 2], |c| c.thresholds_for_waves(2));
    occasion_support_with_caps(
        rows.iter().map(|r| r.weight),
        &raw.steps,
        &raw.ratios,
        &raw.skip_exposure,
        &caps,
    )
    .expect("validated two-occasion factor rows")
    .try_into()
    .expect("two occasions")
}
fn factor_report(
    rows: &[BaselineRow<'_>],
    raw: &Factors<'_>,
    cap: Option<&PooledCap>,
    digests: &LawDigests,
    detail: ReportDetail,
) -> ArmFactors {
    let mut report = ArmFactors {
        raw_joint: BTreeMap::new(),
        raw_exposure_ratios: BTreeMap::new(),
        threshold: cap.and_then(PooledCap::shared_threshold),
        shared_law_digest: digests.shared.clone(),
        exposure_digest: digests.exposure.clone(),
        observation_digest: digests.observation.clone(),
        support: support(rows, raw, cap),
    };
    if detail.is_full() {
        report.raw_joint = rows
            .iter()
            .zip(&raw.steps)
            .map(|(r, step)| (r.id.into(), step.map(|s| s.value())))
            .collect();
        report.raw_exposure_ratios = rows
            .iter()
            .zip(&raw.ratios)
            .map(|(r, ratio)| {
                let values = ratio.map(|value| value.map(|ratio| ratio.value()));
                (r.id.into(), values)
            })
            .collect();
    }
    report
}

struct LawDigests {
    shared: String,
    exposure: String,
    observation: String,
}
impl LawDigests {
    fn new(laws: &Laws) -> Self {
        let exposure = ordered_digest(
            &laws
                .iter()
                .map(|(id, steps)| (id, steps.each_ref().map(|v| v.as_ref().map(|l| &l.g))))
                .collect::<Vec<_>>(),
        );
        let observation = ordered_digest(
            &laws
                .iter()
                .map(|(id, steps)| (id, steps.each_ref().map(|v| v.as_ref().map(|l| l.q))))
                .collect::<Vec<_>>(),
        );
        Self {
            shared: ordered_digest(laws),
            exposure,
            observation,
        }
    }
}

struct HeldOut {
    m1: [[f64; 2]; 2], // arm, then evaluation at observed and assigned exposure
    m2: OutcomePair,
}

#[derive(Default)]
struct OuterFits {
    laws: Laws,
    held_out: BTreeMap<String, HeldOut>,
    training_factors: Vec<TrainingFactors>,
    learning: Vec<LearningRecord>,
    times: Timings,
}
impl OuterFits {
    fn append(&mut self, mut fold: Self) {
        self.laws.append(&mut fold.laws);
        self.held_out.append(&mut fold.held_out);
        self.training_factors.append(&mut fold.training_factors);
        self.learning.append(&mut fold.learning);
        self.times.shared_laws_seconds += fold.times.shared_laws_seconds;
        self.times.terminal_regression_seconds += fold.times.terminal_regression_seconds;
        self.times.training_targets_seconds += fold.times.training_targets_seconds;
        self.times.stage_one_seconds += fold.times.stage_one_seconds;
        self.times
            .resumed_components
            .append(&mut fold.times.resumed_components);
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SharedPhase {
    laws: Laws,
    records: Vec<LearningRecord>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TerminalPhase<R = LearningRecord> {
    predictions: Targets,
    record: R,
}

type TargetCache = BTreeMap<String, BTreeMap<bool, SplitTargets>>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StageOnePhase {
    predictions: BTreeMap<String, [f64; 2]>,
    learning: Vec<LearningRecord>,
    training_factors: Vec<TrainingFactors>,
    // The second arm reuses the first arm's nested training and validation targets.
    targets: TargetCache,
}

fn load_phase<T: serde::de::DeserializeOwned>(
    store: Option<&Checkpoints>,
    name: &str,
    times: &mut Timings,
) -> Result<Option<T>> {
    let phase = store.map(|store| store.load(name)).transpose()?.flatten();
    if phase.is_some() {
        times.resumed_components.push(name.to_owned());
    }
    Ok(phase)
}

fn check_validation_ids<T>(
    name: &str,
    predictions: &BTreeMap<String, T>,
    part: &Partition<'_>,
    occasion: usize,
) -> Result<()> {
    // Both iterators are in canonical participant order. Terminal predictions only cover rows reaching occasion two.
    let expected = part
        .baseline_rows(Side::Validation)
        .filter(|r| r.observed[occasion])
        .map(|r| r.id);
    if predictions.keys().map(String::as_str).ne(expected) {
        return Err(EngineError::Checkpoint {
            component: name.into(),
            cause: "row IDs differ from the fold validation risk set".into(),
        });
    }
    Ok(())
}

pub(crate) fn thread_budget(total: usize, workers: usize, index: usize) -> usize {
    total / workers + usize::from(index < total % workers)
}

fn fit_outer_fold(
    fold: u16,
    part: Partition<'_>,
    mut runner: Runner<'_>,
    store: Option<&Checkpoints>,
) -> Result<OuterFits> {
    let context = format!("outer/{fold}/m1");
    runner.check_outcome_support(&part, &context, false)?;
    let name = format!("shared_fold_{fold}.json");
    let shared = match load_phase::<SharedPhase>(store, &name, &mut runner.times)? {
        Some(shared) => {
            check_validation_ids(&name, &shared.laws, &part, 0)?;
            for (row, laws) in part
                .baseline_rows(Side::Validation)
                .filter(|row| row.observed[0])
                .zip(shared.laws.values())
            {
                if laws.each_ref().map(Option::is_some) != [row.observed[0], row.observed[1]] {
                    return Err(EngineError::Checkpoint {
                        component: name,
                        cause: "law rows differ from the occasion validation risk set".into(),
                    });
                }
                for (t, law) in laws.iter().enumerate() {
                    let expected = if runner.skip_exposure[t] {
                        0
                    } else {
                        runner.domain.len()
                    };
                    if law.as_ref().is_some_and(|law| law.g.len() != expected) {
                        return Err(EngineError::Checkpoint {
                            component: name,
                            cause: "exposure predictions differ from the configured law".into(),
                        });
                    }
                }
            }
            shared
        }
        None => {
            let [_, values] = runner.shared_laws(&part, &context, false)?;
            let laws = part
                .baseline_rows(Side::Validation)
                .map(|r| r.id.to_owned())
                .zip(values)
                .collect();
            let shared = SharedPhase {
                laws,
                records: std::mem::take(&mut runner.learning),
            };
            if let Some(store) = store {
                store.save(&name, &shared)?;
            }
            shared
        }
    };
    let mut learning = shared.records;
    let mut training_factors = Vec::new();
    let mut held_out: BTreeMap<_, _> = part
        .baseline_rows(Side::Validation)
        .map(|row| {
            (
                row.id.to_owned(),
                HeldOut {
                    m1: [[f64::NAN; 2]; 2],
                    m2: [None, None],
                },
            )
        })
        .collect();
    let mut terminal = None;
    let start = Instant::now();
    for (arm, arm_name) in ARMS.iter().enumerate() {
        let name = format!("terminal_{arm_name}_fold_{fold}.json");
        let predictions = if let Some(phase) =
            load_phase::<TerminalPhase>(store, &name, &mut runner.times)?
        {
            check_validation_ids(&name, &phase.predictions, &part, 1)?;
            if arm == 0 {
                learning.push(phase.record);
            }
            phase.predictions
        } else {
            if terminal.is_none() {
                terminal = Some(runner.terminal_model(&part, &context)?);
            }
            let (model, record) = terminal.as_ref().unwrap();
            let view = part.predict_on(Side::Validation, Role::Outcome(Stage::Second))?;
            let predictions = predict(model, &view, (arm != 0).then_some(runner.policies[arm][1]))?
                .into_iter()
                .enumerate()
                .map(|(i, v)| (view.row_id(i).unwrap().to_owned(), v))
                .collect();
            let phase = TerminalPhase {
                predictions,
                record,
            };
            if let Some(store) = store {
                store.save(&name, &phase)?;
            }
            phase.predictions
        };
        for (id, value) in predictions {
            held_out.get_mut(&id).unwrap().m2[arm] = Some(value);
        }
    }
    if let Some((_, record)) = terminal {
        // A missing projection requires the common model only once. Its task has one record.
        if learning.last().is_none_or(|r| r.task != record.task) {
            learning.push(record);
        }
    }
    runner.times.terminal_regression_seconds += start.elapsed().as_secs_f64();
    let mut cache = TargetCache::new();
    let saved = ARMS.map(|arm| {
        let name = format!("stage_one_{arm}_fold_{fold}.json");
        let phase = load_phase::<StageOnePhase>(store, &name, &mut runner.times);
        (name, phase)
    });
    let parallel = runner.threads > 1
        && runner
            .config
            .stage_one
            .iter()
            .all(|c| !c.uses_penalty_cv() && !c.uses_auto_hal_path())
        && saved.iter().all(|(_, phase)| matches!(phase, Ok(None)));
    let mut fits = if parallel {
        runner.parallel_stage_one(&part, &context, &mut cache)?
    } else {
        Vec::new()
    }
    .into_iter();
    for (arm, (name, saved_phase)) in saved.into_iter().enumerate() {
        let phase = if let Some(phase) = saved_phase? {
            check_validation_ids(&name, &phase.predictions, &part, 0)?;
            phase
        } else {
            let predictions = if let Some(fit) = fits.next() {
                let (predictions, record) = fit?;
                runner.learning.push(record);
                predictions
            } else {
                runner.fit_stage_one(&part, &context, arm, &mut cache)?
            };
            if arm == 0 {
                for targets in cache.values_mut().flat_map(|entries| entries.values_mut()) {
                    targets.training[0] = Vec::new();
                    targets.validation[0].clear();
                }
            }
            let phase = StageOnePhase {
                predictions,
                learning: std::mem::take(&mut runner.learning),
                training_factors: std::mem::take(&mut runner.training_factors),
                targets: if arm == 0 {
                    std::mem::take(&mut cache)
                } else {
                    Default::default()
                },
            };
            if let Some(store) = store {
                store.save(&name, &phase)?;
            }
            phase
        };
        cache = phase.targets;
        for (id, values) in phase.predictions {
            held_out.get_mut(&id).unwrap().m1[arm] = values;
        }
        learning.extend(phase.learning);
        training_factors.extend(phase.training_factors);
    }
    Ok(OuterFits {
        laws: shared.laws,
        held_out,
        training_factors,
        learning,
        times: runner.times,
    })
}

pub fn run_pipeline(
    cohort: &PreparedCohort,
    natural: &PolicySpec,
    shift: &PolicySpec,
    config: &PipelineConfig,
) -> Result<LmtpRunReport> {
    run_pipeline_with_options(cohort, natural, shift, config, &PipelineOptions::default())
}

pub fn run_pipeline_with_options(
    cohort: &PreparedCohort,
    natural: &PolicySpec,
    shift: &PolicySpec,
    config: &PipelineConfig,
    options: &PipelineOptions,
) -> Result<LmtpRunReport> {
    run_with_policies(cohort, [[natural; 2], [shift; 2]], config, options)
}

fn worker_panic(fold: u16, payload: &(dyn std::any::Any + Send)) -> EngineError {
    let cause = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload");
    EngineError::Invalid(format!("outer fold {fold} worker panicked: {cause}"))
}

fn run_with_policies(
    cohort: &PreparedCohort,
    policies: [OccasionPolicies<'_>; 2],
    config: &PipelineConfig,
    options: &PipelineOptions,
) -> Result<LmtpRunReport> {
    let started = Instant::now();
    let folds = outer_assignment(cohort, policies, config)?;
    validate_outcome(config, cohort.baseline_rows().filter_map(|row| row.outcome))?;
    let mut caches: Vec<_> = (0..config.outer_folds).map(|_| None).collect();
    run_on_folds(
        cohort,
        policies,
        config,
        options,
        &folds,
        &mut caches,
        started,
    )
    .map(|(report, _)| report)
}

pub(crate) fn validate_outcome(
    config: &PipelineConfig,
    observed: impl Iterator<Item = f64>,
) -> Result<()> {
    validate_outcome_for_waves(config, true, observed)
}

pub(crate) fn validate_outcome_for_waves(
    config: &PipelineConfig,
    require_stage_one: bool,
    observed: impl Iterator<Item = f64>,
) -> Result<()> {
    if config.inference == InferenceRequest::IntervalRequired {
        let mut reasons = Vec::new();
        if config.weight_mechanism != Some(WeightMechanism::KnownBaselineRule) {
            reasons.push("causal_interval_unavailable_weight_mechanism".into());
        }
        if !reasons.is_empty() {
            return Err(EngineError::IntervalUnavailable(reasons));
        }
    }
    if config.terminal.is_empty()
        || (require_stage_one && config.stage_one.is_empty())
        || config.observation_r3.as_ref().is_some_and(Vec::is_empty)
    {
        return Err(DataError("empty outcome learner library").into());
    }
    let mut observed = observed.peekable();
    if observed.peek().is_none() {
        return Err(DataError("no observed terminal outcomes").into());
    }
    if config.outcome_kind == OutcomeKind::Binary && observed.any(|y| y != 0.0 && y != 1.0) {
        return Err(
            DataError("binary terminal outcome must be zero or one on observed rows").into(),
        );
    }
    Ok(())
}

pub(crate) fn outer_assignment<'a>(
    cohort: &'a PreparedCohort,
    policies: [OccasionPolicies<'_>; 2],
    config: &PipelineConfig,
) -> Result<FoldAssignment<'a>> {
    let domain = cohort.exposure_domain();
    if domain.len() < 2 || policies.iter().flatten().any(|p| p.domain() != domain) {
        return Err(DataError(
            "both policies must match the ordered cohort domain with at least two levels",
        )
        .into());
    }
    if policies[0].iter().any(|p| !p.is_identity()) {
        return Err(DataError("natural arm must be the identity policy").into());
    }
    if config.max_threads == 0 {
        return Err(DataError("max_threads must be positive").into());
    }
    if config.observation.is_empty() {
        return Err(DataError("empty observation learner library").into());
    }
    if config.exposure.is_empty()
        && !(config.skip_identity_exposure_laws
            && policies.iter().flatten().all(|p| p.is_identity()))
    {
        return Err(DataError("empty exposure learner library").into());
    }
    Ok(assign_folds(cohort, config.outer_folds, config.root_seed)?)
}

pub(crate) fn run_on_folds(
    cohort: &PreparedCohort,
    policies: [OccasionPolicies<'_>; 2],
    config: &PipelineConfig,
    options: &PipelineOptions,
    folds: &FoldAssignment<'_>,
    caches: &mut [Option<SharedLawCache>],
    started: Instant,
) -> Result<(LmtpRunReport, String)> {
    let domain = cohort.exposure_domain();
    let weight_mechanism = config.weight_mechanism.unwrap_or(WeightMechanism::Unknown);
    let workers = config.max_threads.min(usize::from(config.outer_folds));
    let skip_exposure = std::array::from_fn(|t| {
        config.skip_identity_exposure_laws && policies.iter().all(|arm| arm[t].is_identity())
    });
    let policy_images = policies.map(PolicyImages::from_policies);
    let checkpoints = options
        .checkpoint_dir
        .as_deref()
        .map(|dir| {
            Checkpoints::open(
                dir,
                cohort,
                &policy_images,
                folds.row_digest(),
                config,
                skip_exposure,
            )
        })
        .transpose()?;
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fit = |f, cache: &mut Option<SharedLawCache>| {
        fit_outer_fold(
            f,
            folds.partition(f)?,
            Runner {
                threads: thread_budget(config.max_threads, workers, usize::from(f)),
                shared_cache: cache.as_mut(),
                cancel: Some(Arc::clone(&cancel)),
                config,
                domain,
                policies,
                skip_exposure,
                learning: vec![],
                training_factors: vec![],
                times: Timings::default(),
            },
            checkpoints.as_ref(),
        )
    };
    let mut outer = OuterFits::default();
    for (group, chunk) in caches.chunks_mut(workers).enumerate() {
        let first = (group * workers) as u16;
        if workers == 1 {
            outer.append(fit(first, &mut chunk[0])?);
        } else {
            let jobs = chunk.iter_mut().enumerate().collect();
            let cancel_ref = &cancel;
            let results = map_ordered(jobs, workers, |(offset, cache)| {
                let fold = first + offset as u16;
                let res =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fit(fold, cache)))
                        .map_err(|payload| worker_panic(fold, payload.as_ref()))
                        .and_then(|r| r);
                if res.is_err() {
                    cancel_ref.store(true, std::sync::atomic::Ordering::Release);
                }
                res
            })?;
            for fit_out in collect_outer_fold_results(results)? {
                outer.append(fit_out);
            }
        }
    }
    let OuterFits {
        laws,
        held_out,
        training_factors,
        learning,
        mut times,
    } = outer;

    let start = Instant::now();
    let baseline: Vec<_> = cohort.baseline_rows().collect();
    let sampling_unit = if baseline[0].cluster.is_some() {
        SamplingUnit::Cluster
    } else {
        SamplingUnit::Participant
    };
    let scope = CapScope::FinalCohort;
    // The batch identity includes both exposure laws and only the shared observation law.
    let batch_digest =
        ordered_digest(&ordered_sequence(laws.iter().map(|(id, steps)| {
            (id, &steps[0], steps[1].as_ref().map(|law| &law.g))
        })));
    let digests = LawDigests::new(&laws);
    let resolved_policies = crate::policy_report::run_policy_summaries(
        policies,
        baseline
            .iter()
            .map(|r| (r.id, r.weight, r.exposure.as_slice())),
        |id, t| laws[id][t].as_ref(),
        folds.membership(),
    )?;
    let policy_kind = crate::policy_report::policy_kinds(&resolved_policies);
    let raw = [
        factors(
            &baseline,
            laws_in_row_order(&baseline, &laws)?,
            policies[0],
            skip_exposure,
            ARMS[0],
            &scope,
        )?,
        factors(
            &baseline,
            laws_in_row_order(&baseline, &laws)?,
            policies[1],
            skip_exposure,
            ARMS[1],
            &scope,
        )?,
    ];
    let mut min_exposure_prob: Option<f64> = None;
    let mut min_policy_destination_prob: Option<f64> = None;
    let mut min_observation_prob: Option<f64> = None;
    for row in &baseline {
        if let Some(row_laws) = laws.get(row.id) {
            for (t, opt_law) in row_laws.iter().enumerate() {
                let Some(law) = opt_law else { continue };
                min_observation_prob = Some(match min_observation_prob {
                    Some(cur) => cur.min(law.q),
                    None => law.q,
                });
                if !law.g.is_empty() {
                    if let Some(obs_a) = row.exposure[t] {
                        if let Ok(idx) = policies[0][t].index(obs_a) {
                            let p = law.g[idx];
                            min_exposure_prob = Some(match min_exposure_prob {
                                Some(cur) => cur.min(p),
                                None => p,
                            });
                            let kernel = policies[1][t];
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
    let detail = config.report_detail;
    let laws = if detail.is_full() {
        laws
    } else {
        drop(laws);
        BTreeMap::new()
    };
    let caps = [
        cap(config.trim, ARMS[0], &scope, &raw[0].steps)?,
        cap(config.trim, ARMS[1], &scope, &raw[1].steps)?,
    ];
    let natural_factors = factor_report(&baseline, &raw[0], caps[0].as_ref(), &digests, detail);
    let shift_factors = factor_report(&baseline, &raw[1], caps[1].as_ref(), &digests, detail);
    for (arm, factors) in ARMS.into_iter().zip([&natural_factors, &shift_factors]) {
        if factors.support[1].effective_sample_size.is_none() {
            return Err(EngineError::Invalid(format!(
                "{arm}: empty cumulative positive policy support through terminal observation"
            )));
        }
    }
    let mut participants = Vec::with_capacity(baseline.len());
    for (i, row) in baseline.iter().enumerate() {
        let pred = &held_out[row.id];
        let arm = |a: usize| -> Result<ArmPredictions<'_>> {
            let steps = raw[a].steps[i];
            let factors = if let Some(c) = &caps[a] {
                [
                    StepFactor::Capped(c.apply_at(0, steps[0])?),
                    StepFactor::Capped(c.apply_at(1, steps[1])?),
                ]
            } else {
                steps.map(StepFactor::Uncapped)
            };
            Ok(ArmPredictions {
                factors,
                m2_nat: pred.m2[0],
                m2_shift: pred.m2[a],
                m1_nat: Some(pred.m1[a][0]),
                m1_shift: pred.m1[a][1],
            })
        };
        participants.push(Participant {
            id: row.id,
            cluster: row.cluster,
            baseline_population_weight: row.weight,
            observed: row.observed,
            outcome: row.outcome,
            natural: arm(0)?,
            shifted: arm(1)?,
        });
    }
    drop(raw);
    drop(held_out);
    drop(baseline);
    let result = estimate_paired_with_contributions(
        Specification {
            natural_arm: ARMS[0],
            shifted_arm: ARMS[1],
            trim: config.trim,
            sampling_unit,
            weight_mechanism,
        },
        &participants,
        if config.inference == InferenceRequest::IntervalRequired {
            InferenceRequest::PointAllowed
        } else {
            config.inference
        },
        config.outcome_kind,
        config.request_risk_ratio,
        detail.is_full(),
    )?;
    drop(participants);
    if config.inference == InferenceRequest::IntervalRequired {
        let reasons = &result.interval_unavailable_reasons;
        if !reasons.is_empty() {
            return Err(EngineError::IntervalUnavailable(
                reasons.iter().map(|&r| r.into()).collect(),
            ));
        }
    }
    let degraded = degraded_exposure_laws(&learning);
    let degraded_nuisance = degraded_nuisance_laws(&learning);
    let failed_candidates = crate::ensemble::failed_candidate_count(&learning);
    if config.fail_on_degraded_exposure_law && !degraded.is_empty() {
        let tasks: Vec<_> = degraded.iter().map(|d| d.task.clone()).collect();
        return Err(EngineError::DegradedExposureLaw {
            tasks,
            records: degraded,
        });
    }
    if config.fail_on_degraded_nuisance_law && !degraded_nuisance.is_empty() {
        let tasks: Vec<_> = degraded_nuisance.iter().map(|d| d.task.clone()).collect();
        return Err(EngineError::DegradedNuisanceLaw {
            tasks,
            records: degraded_nuisance,
        });
    }
    let combiner_fallback_count: usize = learning
        .iter()
        .filter(|r| r.combination.combiner_fallback())
        .count();
    let max_fraction_positive_above_cap = natural_factors
        .support
        .iter()
        .chain(shift_factors.support.iter())
        .filter_map(|s| s.fraction_positive_above_cap)
        .reduce(f64::max);
    let trim_binding_warning = max_fraction_positive_above_cap.is_some_and(|f| f > 0.01);
    let interval_status: Option<ReportLabel> = Some(if result.contrast.standard_error.is_none() {
        "unavailable"
    } else if trim_binding_warning {
        "approximate_binding_trim"
    } else {
        "nominal"
    });
    times.paired_sdr_seconds = start.elapsed().as_secs_f64();
    let mut report = LmtpRunReport {
        schema_version: RUN_SCHEMA,
        status: if result.contrast.standard_error.is_some() {
            "completed_with_interval"
        } else {
            "completed_point_only"
        },
        engine_version: env!("CARGO_PKG_VERSION"),
        config: config.clone(),
        regularisation_status: config.trim.status(),
        regularisation_note: config.trim.status().note().map(String::from),
        cohort_digest: cohort.content_digest(),
        domain: domain.into(),
        policy_images,
        policy_kind,
        resolved_policies,
        sampling_unit,
        independent_units: result.independent_units,
        inference_convention: INFERENCE_CONVENTION,
        recursion: match config.trim.scope() {
            TrimScope::PooledAll => LEGACY_RECURSION,
            TrimScope::PooledPositive => POSITIVE_POOLED_RECURSION,
            TrimScope::PerOccasionPositive => PER_OCCASION_POSITIVE_RECURSION,
        },
        fold_digest: folds.row_digest().into(),
        outer_membership: if detail.is_full() {
            folds.membership().map(|(id, f)| (id.into(), f)).collect()
        } else {
            BTreeMap::new()
        },
        cross_fitted_laws: laws,
        shared_law_digest: digests.shared,
        natural_factors,
        shift_factors,
        training_factors,
        learning,
        degraded_exposure_laws: degraded,
        degraded_nuisance_laws: degraded_nuisance,
        nuisance_audit_performed: true,
        failed_candidate_count: failed_candidates,
        combiner_fallback_count,
        min_exposure_prob,
        min_policy_destination_prob,
        min_observation_prob,
        max_fraction_positive_above_cap,
        trim_binding_warning,
        interval_status,
        natural: Estimate::from_sdr(result.natural),
        shift: Estimate::from_sdr(result.shifted),
        contrast: Estimate::from_sdr(result.contrast),
        arm_covariance: result.arm_covariance,
        risk_ratio: result.risk_ratio,
        interval_unavailable_reasons: result
            .interval_unavailable_reasons
            .into_iter()
            .map(String::from)
            .collect(),
        timings: None,
    };
    times.total_seconds = started.elapsed().as_secs_f64();
    times.resumed_components.sort_unstable();
    report.timings = config.record_timings.then_some(times);
    Ok((report, batch_digest))
}

pub(crate) fn collect_outer_fold_results<T>(results: Vec<Result<T>>) -> Result<Vec<T>> {
    let mut outputs = Vec::with_capacity(results.len());
    let mut first_cancelled: Option<EngineError> = None;
    for result in results {
        match result {
            Ok(out) => {
                if first_cancelled.is_none() {
                    outputs.push(out);
                }
            }
            Err(EngineError::Cancelled) => {
                if first_cancelled.is_none() {
                    first_cancelled = Some(EngineError::Cancelled);
                }
            }
            Err(err) => return Err(err),
        }
    }
    if let Some(err) = first_cancelled {
        return Err(err);
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_laws_follow_the_supplied_baseline_order() {
        let rows = ["p2", "p10", "100", "20"].map(|id| BaselineRow {
            id,
            cluster: None,
            weight: 1.0,
            observed: [true; 3],
            exposure: [Some(1); 2],
            outcome: Some(1.0),
        });
        let mut laws = Laws::new();
        for (row, q) in rows.iter().zip([0.5, 0.25, 0.125, 1.0]) {
            laws.insert(
                row.id.to_owned(),
                [
                    Some(Law {
                        g: vec![1.0 - q, q],
                        p_shift: None,
                        q,
                    }),
                    None,
                ],
            );
        }
        let observed: Vec<_> = laws_in_row_order(&rows, &laws)
            .unwrap()
            .map(|v| v.unwrap()[0].as_ref().unwrap().q)
            .collect();
        assert_eq!(observed, [0.5, 0.25, 0.125, 1.0]);
        let removed = laws.remove("p2").unwrap();
        assert!(laws_in_row_order(&rows, &laws).is_err());
        laws.insert("unrelated".into(), removed);
        assert!(laws_in_row_order(&rows, &laws)
            .unwrap()
            .next()
            .unwrap()
            .is_none());
    }

    #[test]
    fn shared_law_hits_require_the_same_rows_prediction_sides_and_fit_spec() {
        let mut input: RunInput = serde_json::from_str(include_str!(
            "../../../fixtures/lmtp-two-wave-synthetic.json"
        ))
        .unwrap();
        input.config.report_detail = ReportDetail::Compact;
        let cohort = PreparedCohort::new(input.cohort).unwrap();
        let domain = cohort.exposure_domain();
        let folds = assign_folds(&cohort, 2, input.config.root_seed).unwrap();
        let natural = input.natural.resolve(domain).unwrap();
        let shift = input.shift.resolve(domain).unwrap();
        let policies = [natural.each_ref(), shift.each_ref()];
        let mut cache = SharedLawCache::default();
        let laws = |config: &PipelineConfig,
                    cache: Option<&mut SharedLawCache>,
                    part: &Partition<'_>,
                    include_training| {
            Runner {
                threads: 1,
                shared_cache: cache,
                cancel: None,
                config,
                domain,
                policies,
                skip_exposure: [false; 2],
                learning: Vec::new(),
                training_factors: Vec::new(),
                times: Timings::default(),
            }
            .shared_laws(part, "same-path", include_training)
        };
        for fold in 0..2 {
            let part = folds.partition(fold).unwrap();
            for include_training in [false, true] {
                let fresh = laws(&input.config, None, &part, include_training).unwrap();
                let reused =
                    laws(&input.config, Some(&mut cache), &part, include_training).unwrap();
                assert_eq!(
                    serde_json::to_vec(&fresh).unwrap(),
                    serde_json::to_vec(&reused).unwrap()
                );
            }
        }
        assert_eq!(cache.fit_count(), 2 * 2 * 3);
        for entry in cache.fits.values() {
            let fit = &entry.fit;
            assert!(fit
                .record
                .candidates
                .iter()
                .all(|c| c.validation_predictions.is_empty()));
        }

        let part = folds.partition(0).unwrap();
        let (training, validation): (Vec<_>, Vec<_>) =
            folds.membership().partition(|(_, f)| *f != 0);
        let ids = |rows: Vec<(&str, u16)>| {
            rows.into_iter()
                .map(|(id, _)| id.to_owned())
                .collect::<Vec<_>>()
        };
        let digest = ordered_digest(&(ids(training), ids(validation)));
        let key_for = |task: &str| {
            cache
                .fits
                .keys()
                .find(|key| {
                    key.task == task && key.include_training && key.partition_digest == digest
                })
                .unwrap()
                .clone()
        };
        let exposure_key = key_for("same-path/g1");
        let observation_key = key_for("same-path/q1");

        let mut changed_library = input.config.clone();
        changed_library.exposure = serde_json::from_str(r#"[{"algorithm":"mean"}]"#).unwrap();
        let mut full = input.config.clone();
        full.report_detail = ReportDetail::Full;
        let mut skip_identity = input.config.clone();
        skip_identity.skip_identity_exposure_laws = true;
        for (config, additional_fits) in [(changed_library, 2), (full, 3), (skip_identity, 0)] {
            let count = cache.fit_count();
            let fresh = laws(&config, None, &part, true).unwrap();
            let reused = laws(&config, Some(&mut cache), &part, true).unwrap();
            assert_eq!(
                serde_json::to_vec(&fresh).unwrap(),
                serde_json::to_vec(&reused).unwrap()
            );
            assert_eq!(cache.fit_count(), count + additional_fits);
        }

        cache.fits.get_mut(&exposure_key).unwrap().include_training = false;
        assert!(
            matches!(laws(&input.config, Some(&mut cache), &part, true), Err(EngineError::SharedLaw(inner)) if inner.to_string().contains("cache mismatch"))
        );
        let saved = cache.fits.get_mut(&exposure_key).unwrap();
        saved.include_training = true;
        saved.partition_digest.clear();
        assert!(
            matches!(laws(&input.config, Some(&mut cache), &part, true), Err(EngineError::SharedLaw(inner)) if inner.to_string().contains("cache mismatch"))
        );
        cache.fits.get_mut(&exposure_key).unwrap().partition_digest = digest;
        for key in [exposure_key, observation_key] {
            let saved = cache.fits.get_mut(&key).unwrap();
            Arc::get_mut(&mut saved.fit.predictions).unwrap()[0].row_digest =
                ordered_digest(&["foreign"]);
        }
        assert!(
            matches!(laws(&input.config, Some(&mut cache), &part, true), Err(EngineError::Invalid(s)) if s.contains("outside its partition side"))
        );
    }

    #[test]
    fn worker_panic_identifies_fold_and_recovers_both_string_payload_types() {
        let check = |payload: &(dyn std::any::Any + Send), expected: &str| {
            assert!(
                matches!(worker_panic(3, payload), EngineError::Invalid(message)
                if message == format!("outer fold 3 worker panicked: {expected}"))
            );
        };
        check(&"borrowed reason", "borrowed reason");
        check(&String::from("owned reason"), "owned reason");
        check(&42_u32, "non-string panic payload");
    }

    #[test]
    fn schema_v1_fold_cancellation_preserves_non_cancelled_root_cause() {
        let selected = collect_outer_fold_results(vec![
            Ok(0usize),
            Err(EngineError::Cancelled),
            Err(EngineError::Invalid("root cause in fold 2".into())),
        ]);
        assert!(
            matches!(selected, Err(EngineError::Invalid(ref msg)) if msg == "root cause in fold 2"),
            "root-cause error must beat earlier Cancelled, got {selected:?}"
        );
        let only_cancelled: Result<Vec<usize>> =
            collect_outer_fold_results(vec![Ok(0usize), Err(EngineError::Cancelled)]);
        assert!(matches!(only_cancelled, Err(EngineError::Cancelled)));
    }
}
