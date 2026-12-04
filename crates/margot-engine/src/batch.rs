//! Outcome-wide runs on one baseline population and one realised outer partition.
use crate::checkpoint::{
    check_batch_dir_relation, BatchCheckpoints, LawCohort, LawRecovery, LawStore, OutcomeBinding,
};
use crate::ensemble::{Candidate, LearningRecord, ThreadBudget};
use crate::multi_wave::{
    intern_learning_libraries_refs, InternedCompactLearningRefs, MultiWavePlan, OuterFoldOutput,
};
use crate::pipeline::{
    outer_assignment, run_on_folds, validate_outcome, FoldSharedCache, SharedLawCache,
    TerminalObsCache, RUN_SCHEMA,
};
use crate::{
    EngineError, PipelineOptions, PolicyImages, ReportDetail, Result, RunConfig, RunReport,
};
use crate::{MultiWavePolicyImages, MultiWaveRunConfig, MultiWaveRunReport};
use margot_core::encoding::ordered_digest;
use margot_core::{OutcomeKind, RegularisationStatus};
pub use margot_data::Missingness as MissingnessStatus;
use margot_data::{
    canonical_participant_rows, reorder_column, validate_terminal_observations, CohortColumns,
    Covariate, ObservationReason, PreparedCohort,
};
use margot_data::{MultiWaveCohort, MultiWaveCohortColumns, MultiWaveCovariate};
use serde::{Deserialize, Serialize};
use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet, HashSet, VecDeque},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex,
    },
    thread,
    time::Instant,
};

fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_owned()
    }
}

fn run_maybe_isolated<T>(
    isolate_panics: bool,
    context: &str,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if !isolate_panics {
        return f();
    }
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => Err(EngineError::Panic {
            context: context.to_owned(),
            message: panic_payload_message(payload),
        }),
    }
}

fn outcome_failure_stage(cause: &EngineError) -> String {
    match cause {
        EngineError::Panic { .. } => "panic".into(),
        _ => "fit".into(),
    }
}

#[cfg(test)]
#[derive(Clone, Debug)]
enum TestFault {
    WorkerFoldPanic { outcome: String, fold: u16 },
    SharedLawPanic,
    CoordinatorPanicOnReady,
    OutOfOrderFatal { outcome: String, fold: u16 },
}

#[cfg(test)]
static TEST_FAULTS: Mutex<Vec<TestFault>> = Mutex::new(Vec::new());

#[cfg(test)]
fn take_test_fault(pred: impl Fn(&TestFault) -> bool) -> Option<TestFault> {
    let mut guard = TEST_FAULTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let pos = guard.iter().position(pred)?;
    Some(guard.remove(pos))
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchOutcomeSpec {
    pub name: String,
    pub outcome_kind: OutcomeKind,
    /// Inherit the batch configuration when omitted.
    #[serde(default)]
    pub request_risk_ratio: Option<bool>,
    pub r3_mask: Vec<bool>,
    pub r3_observation_reason: Vec<ObservationReason>,
    pub outcome: Vec<Option<f64>>,
    pub outcome_original_missingness: Vec<MissingnessStatus>,
    pub terminal: Option<Vec<Candidate>>,
    pub stage_one: Option<Vec<Candidate>>,
    pub observation_r3: Option<Vec<Candidate>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchSharedCohort {
    pub participant_id: Vec<String>,
    pub cluster_id: Option<Vec<String>>,
    pub baseline_population_weight: Vec<f64>,
    pub exposure_domain: Vec<i32>,
    pub exposure: [Vec<Option<i32>>; 2],
    pub covariates: BTreeMap<String, Covariate>,
    pub history_map: [Vec<String>; 2],
    pub weight_dependencies: Vec<String>,
    pub r1_mask: Vec<bool>,
    pub r2_mask: Vec<bool>,
    /// Baseline is observed for every participant in schema v1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r1_observation_reason: Option<Vec<ObservationReason>>,
    pub r2_observation_reason: Vec<ObservationReason>,
    /// Source missingness for exposures and covariates. Each outcome supplies its own Y.
    pub original_missingness: BTreeMap<String, Vec<MissingnessStatus>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchRunInput {
    pub schema_version: u32,
    pub shared: BatchSharedCohort,
    pub natural: PolicyImages,
    pub shift: PolicyImages,
    /// Each outcome supplies its own kind and may override the ratio request and R3 library.
    /// R3 uses the outcome override, then `config.observation_r3`, then `config.observation`.
    pub config: RunConfig,
    pub outcomes: Vec<BatchOutcomeSpec>,
}

#[derive(Default, Debug, Serialize, Deserialize)]
pub struct BatchTimings {
    /// Sum of elapsed fit and prediction time in the fold workers for the shared exposure and observation laws.
    pub shared_laws_seconds: f64,
    /// Number of distinct shared ensemble fits across outer and nested partitions.
    pub shared_fit_count: usize,
    /// Sum of outcome-specific fitting and SDR phase times, excluding shared fits.
    pub per_outcome_seconds: BTreeMap<String, f64>,
    #[serde(default)]
    pub resumed_outcomes: Vec<String>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub law_recovery: Option<LawRecovery>,
}

#[derive(Debug, Serialize)]
pub struct BatchRunReport {
    pub schema_version: u32,
    pub engine_version: String,
    pub trim: f64,
    pub regularisation_status: RegularisationStatus,
    pub regularisation_note: Option<&'static str>,
    /// Digest of the held-out g1, q1 and g2 predictions in participant order.
    pub shared_laws_digest: String,
    pub policy_kind: BTreeMap<String, String>,
    pub outcomes: BTreeMap<String, RunReport>,
    pub batch_timings: Option<BatchTimings>,
}

impl BatchSharedCohort {
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        reorder_column(&mut self.participant_id, rows)?;
        if let Some(clusters) = &mut self.cluster_id {
            reorder_column(clusters, rows)?;
        }
        reorder_column(&mut self.baseline_population_weight, rows)?;
        for values in &mut self.exposure {
            reorder_column(values, rows)?;
        }
        for col in self.covariates.values_mut() {
            reorder_column(&mut col.values, rows)?;
        }
        reorder_column(&mut self.r1_mask, rows)?;
        reorder_column(&mut self.r2_mask, rows)?;
        if let Some(reasons) = &mut self.r1_observation_reason {
            reorder_column(reasons, rows)?;
        }
        reorder_column(&mut self.r2_observation_reason, rows)?;
        for values in self.original_missingness.values_mut() {
            reorder_column(values, rows)?;
        }
        Ok(())
    }

    fn prepare(self, spec: &BatchOutcomeSpec) -> Result<PreparedCohort> {
        let mut missingness = self.original_missingness;
        missingness.insert("Y".into(), spec.outcome_original_missingness.clone());
        Ok(PreparedCohort::new(CohortColumns {
            participant_id: self.participant_id,
            cluster_id: self.cluster_id,
            baseline_population_weight: self.baseline_population_weight,
            exposure_domain: self.exposure_domain,
            exposure: self.exposure,
            covariates: self.covariates,
            history_map: self.history_map,
            weight_dependencies: self.weight_dependencies,
            observation_masks: [self.r1_mask, self.r2_mask, spec.r3_mask.clone()],
            original_missingness: missingness,
            observation_reason: [
                self.r2_observation_reason,
                spec.r3_observation_reason.clone(),
            ],
            outcome: spec.outcome.clone(),
        })?)
    }
}

fn validate_name<'a>(name: &'a str, names: &mut BTreeSet<&'a str>) -> Result<()> {
    if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
        return Err(EngineError::Invalid(
            "batch outcome names must be nonempty, trimmed and free of control characters".into(),
        ));
    }
    if name == "__batch__" {
        return Err(EngineError::Invalid(
            "reserved batch outcome name __batch__".into(),
        ));
    }
    if !names.insert(name) {
        return Err(EngineError::Invalid(
            "batch outcome names must be unique".into(),
        ));
    }
    Ok(())
}

fn outcome_config(
    base: &RunConfig,
    kind: OutcomeKind,
    ratio: Option<bool>,
    terminal: &Option<Vec<Candidate>>,
    stage_one: &Option<Vec<Candidate>>,
    observation_final: &Option<Vec<Candidate>>,
) -> RunConfig {
    let mut config = base.clone();
    config.outcome_kind = kind;
    config.request_risk_ratio = ratio.unwrap_or(base.request_risk_ratio);
    if let Some(library) = terminal {
        config.terminal.clone_from(library);
    }
    if let Some(library) = stage_one {
        config.stage_one.clone_from(library);
    }
    if observation_final.is_some() {
        config.observation_r3.clone_from(observation_final);
    }
    config
}

impl BatchRunInput {
    fn validate(&self) -> Result<Vec<RunConfig>> {
        let invalid = |why: &str| EngineError::Invalid(why.into());
        if self.schema_version != RUN_SCHEMA {
            return Err(invalid("unsupported batch input schema"));
        }
        if self.outcomes.is_empty() {
            return Err(invalid("batch requires at least one outcome"));
        }
        if self.shared.original_missingness.contains_key("Y") {
            return Err(invalid("shared original_missingness must exclude Y"));
        }
        if self
            .config
            .observation_r3
            .as_ref()
            .is_some_and(Vec::is_empty)
        {
            return Err(invalid("empty batch observation_r3 learner library"));
        }
        if self
            .shared
            .r1_observation_reason
            .as_ref()
            .is_some_and(|reasons| {
                reasons.len() != self.shared.participant_id.len()
                    || reasons.iter().any(|r| *r != ObservationReason::Observed)
            })
        {
            return Err(invalid("baseline observation reasons must all be observed"));
        }
        let mut names = BTreeSet::new();
        let mut configs = Vec::with_capacity(self.outcomes.len());
        for spec in &self.outcomes {
            validate_name(&spec.name, &mut names)?;
            let error = |cause| EngineError::BatchOutcome {
                name: spec.name.clone(),
                cause: Box::new(cause),
            };
            validate_terminal_observations(
                &self.shared.r2_mask,
                &spec.r3_mask,
                &spec.r3_observation_reason,
                &spec.outcome,
                &spec.outcome_original_missingness,
            )
            .map_err(|e| error(e.into()))?;
            let config = outcome_config(
                &self.config,
                spec.outcome_kind,
                spec.request_risk_ratio,
                &spec.terminal,
                &spec.stage_one,
                &spec.observation_r3,
            );
            validate_outcome(&config, spec.outcome.iter().flatten().copied()).map_err(error)?;
            configs.push(config);
        }
        Ok(configs)
    }

    pub fn run(self) -> Result<BatchRunReport> {
        self.run_with_options(&PipelineOptions::default())
    }

    pub fn run_with_options(mut self, options: &PipelineOptions) -> Result<BatchRunReport> {
        if self.config.report_detail == ReportDetail::Eif {
            return Err(EngineError::Invalid(
                "report_detail = \"eif\" requires schema version 2".into(),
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
        let configs = self.validate()?;
        let rows = canonical_participant_rows(&self.shared.participant_id);
        if !rows.iter().copied().eq(0..rows.len()) {
            self.shared.reorder(&rows)?;
            for spec in &mut self.outcomes {
                reorder_column(&mut spec.r3_mask, &rows)?;
                reorder_column(&mut spec.r3_observation_reason, &rows)?;
                reorder_column(&mut spec.outcome, &rows)?;
                reorder_column(&mut spec.outcome_original_missingness, &rows)?;
            }
        }
        // Input columns are already in canonical order for the outcome bindings.
        let checkpoint = options
            .checkpoint_dir
            .as_deref()
            .map(|dir| (dir, ordered_digest(&self.shared)));
        let natural = self.natural.clone().resolve(&self.shared.exposure_domain)?;
        let shift = self.shift.clone().resolve(&self.shared.exposure_domain)?;
        let first = self.shared.prepare(&self.outcomes[0])?;
        let policies = [natural.each_ref(), shift.each_ref()];
        let folds = outer_assignment(&first, policies, &self.config)?;
        let mut caches: Vec<_> = (0..self.config.outer_folds)
            .map(|_| Some(SharedLawCache::default()))
            .collect();
        let checkpoints = checkpoint
            .map(|(dir, digest)| {
                BatchCheckpoints::open(
                    dir,
                    RUN_SCHEMA,
                    digest,
                    [&self.natural, &self.shift],
                    folds.row_digest(),
                    self.config.batch_checkpoint_config(),
                    self.outcomes.iter().zip(&configs).map(|(spec, config)| {
                        OutcomeBinding::new(&spec.name, spec, config.batch_checkpoint_config())
                    }),
                )
            })
            .transpose()?;
        let mut progress = BatchProgress::<RunReport>::restore(
            checkpoints,
            self.config.record_timings,
            |report| report.config.batch_checkpoint_config(),
        )?;
        // Keep the first cohort bound to the fold plan; reuse one working copy of the shared columns.
        let mut working = None::<PreparedCohort>;
        for (index, (spec, config)) in self.outcomes.into_iter().zip(configs).enumerate() {
            if let Some(saved) = progress.outcomes.get_mut(&spec.name) {
                if !config.record_timings {
                    saved.config.max_threads = config.max_threads;
                }
                continue;
            }
            let started = Instant::now();
            let rebound;
            let (cohort, assignment) = if index == 0 {
                (&first, &folds)
            } else {
                let cohort = working
                    .take()
                    .unwrap_or_else(|| first.clone())
                    .with_terminal(
                        spec.r3_mask,
                        spec.r3_observation_reason,
                        spec.outcome,
                        spec.outcome_original_missingness,
                    )?;
                let cohort: &PreparedCohort = working.insert(cohort);
                rebound = folds.for_cohort(cohort)?;
                (cohort, &rebound)
            };
            let (report, digest) = run_on_folds(
                cohort,
                policies,
                &config,
                &PipelineOptions::default(),
                assignment,
                &mut caches,
                started,
            )
            .map_err(|cause| EngineError::BatchOutcome {
                name: spec.name.clone(),
                cause: Box::new(cause),
            })?;
            let seconds = report.timings.as_ref().map_or(0.0, |t| {
                t.shared_laws_seconds
                    + t.terminal_regression_seconds
                    + t.stage_one_seconds
                    + t.training_targets_seconds
                    + t.paired_sdr_seconds
            });
            progress.complete(spec.name, report, digest, seconds, &mut caches)?;
        }
        Ok(BatchRunReport {
            schema_version: RUN_SCHEMA,
            engine_version: env!("CARGO_PKG_VERSION").into(),
            trim: self.config.trim.value(),
            regularisation_status: self.config.trim.status(),
            regularisation_note: self.config.trim.status().note(),
            shared_laws_digest: progress.digest,
            policy_kind: progress
                .outcomes
                .values()
                .next()
                .map(|r| r.policy_kind.clone())
                .unwrap_or_default(),
            outcomes: progress.outcomes,
            batch_timings: progress.timings,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SavedOutcome<R> {
    binding: OutcomeBinding,
    shared_laws_digest: String,
    report: R,
}

struct BatchProgress<R> {
    checkpoints: Option<BatchCheckpoints>,
    digest: String,
    outcomes: BTreeMap<String, R>,
    timings: Option<BatchTimings>,
}

impl<R: serde::de::DeserializeOwned + Serialize> BatchProgress<R> {
    fn restore(
        checkpoints: Option<BatchCheckpoints>,
        timed: bool,
        report_config: impl Fn(&R) -> serde_json::Value,
    ) -> Result<Self> {
        let mut digest = String::new();
        let mut outcomes = BTreeMap::new();
        let mut timings = timed.then(BatchTimings::default);
        // Verify all completed files before fitting or publishing any missing outcome.
        if let Some(store) = &checkpoints {
            for file in &store.existing_files {
                let saved = store.load::<SavedOutcome<R>>(file)?.ok_or_else(|| {
                    EngineError::Checkpoint {
                        component: file.clone(),
                        cause: "outcome checkpoint disappeared".into(),
                    }
                })?;
                let name = &saved.binding.name;
                let current = store.requested.get(file);
                if OutcomeBinding::filename(name) != *file
                    || current.is_some_and(|b| b.name != *name)
                {
                    return Err(EngineError::Checkpoint {
                        component: file.clone(),
                        cause: "outcome name mismatch".into(),
                    });
                }
                if ordered_digest(&report_config(&saved.report))
                    != saved.binding.effective_config_digest
                {
                    return Err(EngineError::Checkpoint {
                        component: file.clone(),
                        cause: "saved report config differs from its outcome checkpoint binding"
                            .into(),
                    });
                }
                Self::check_digest(&mut digest, name, &saved.shared_laws_digest)?;
                if current == Some(&saved.binding) {
                    outcomes.insert(name.clone(), saved.report);
                }
            }
            if let Some(t) = &mut timings {
                t.resumed_outcomes.extend(outcomes.keys().cloned());
                t.per_outcome_seconds
                    .extend(outcomes.keys().map(|name| (name.clone(), 0.0)));
            }
        }
        Ok(Self {
            checkpoints,
            digest,
            outcomes,
            timings,
        })
    }

    fn check_digest(expected: &mut String, name: &str, digest: &str) -> Result<()> {
        if expected.is_empty() {
            *expected = digest.to_owned();
        }
        if expected != digest {
            return Err(EngineError::SharedLaw(Box::new(EngineError::Invalid(
                format!("outcome {name:?} has shared_laws_digest {digest}, expected {expected}"),
            ))));
        }
        Ok(())
    }

    fn drain_shared_timings(&mut self, caches: &mut [Option<SharedLawCache>]) -> f64 {
        let shared: f64 = caches
            .iter_mut()
            .flatten()
            .map(|c| std::mem::take(&mut c.fit_seconds))
            .sum();
        if let Some(t) = &mut self.timings {
            t.shared_laws_seconds += shared;
            t.shared_fit_count = caches.iter().flatten().map(SharedLawCache::fit_count).sum();
        }
        shared
    }

    fn drain_fold_shared_timings(&mut self, caches: &[Option<FoldSharedCache>]) -> f64 {
        let mut shared = 0.0;
        let mut count = 0usize;
        for cache in caches.iter().flatten() {
            let (attempts, secs) = cache.drain_timings();
            count += attempts;
            shared += secs;
        }
        if let Some(t) = &mut self.timings {
            t.shared_laws_seconds += shared;
            t.shared_fit_count = count;
        }
        shared
    }

    fn save_outcome_checkpoint(&mut self, name: &str, report: &R, digest: &str) -> Result<()> {
        Self::check_digest(&mut self.digest, name, digest)?;
        if let Some(store) = &self.checkpoints {
            let file = OutcomeBinding::filename(name);
            store.save(
                &file,
                &SavedOutcome {
                    binding: store.requested[&file].clone(),
                    shared_laws_digest: digest.to_owned(),
                    report,
                },
            )?;
        }
        Ok(())
    }

    fn commit_fold_caches(
        &mut self,
        name: String,
        report: R,
        seconds: f64,
        caches: &[Option<FoldSharedCache>],
    ) {
        let shared = self.drain_fold_shared_timings(caches);
        if let Some(t) = &mut self.timings {
            t.per_outcome_seconds
                .insert(name.clone(), (seconds - shared).max(0.0));
        }
        self.outcomes.insert(name, report);
    }

    fn complete_fold_caches(
        &mut self,
        name: String,
        report: R,
        digest: String,
        seconds: f64,
        caches: &[Option<FoldSharedCache>],
    ) -> Result<()> {
        self.save_outcome_checkpoint(&name, &report, &digest)?;
        self.commit_fold_caches(name, report, seconds, caches);
        Ok(())
    }

    fn complete(
        &mut self,
        name: String,
        report: R,
        digest: String,
        seconds: f64,
        caches: &mut [Option<SharedLawCache>],
    ) -> Result<()> {
        Self::check_digest(&mut self.digest, &name, &digest)?;
        if let Some(store) = &self.checkpoints {
            let file = OutcomeBinding::filename(&name);
            store.save(
                &file,
                &SavedOutcome {
                    binding: store.requested[&file].clone(),
                    shared_laws_digest: digest,
                    report: &report,
                },
            )?;
        }
        let shared = self.drain_shared_timings(caches);
        if let Some(t) = &mut self.timings {
            t.per_outcome_seconds
                .insert(name.clone(), (seconds - shared).max(0.0));
        }
        self.outcomes.insert(name, report);
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveBatchSharedCohort {
    pub participant_id: Vec<String>,
    pub cluster_id: Option<Vec<String>>,
    pub baseline_population_weight: Vec<f64>,
    pub exposure_domain: Vec<i32>,
    pub exposure: Vec<Vec<Option<i32>>>,
    pub covariates: BTreeMap<String, MultiWaveCovariate>,
    pub history_map: Vec<Vec<String>>,
    pub weight_dependencies: Vec<String>,
    pub observation_masks: Vec<Vec<bool>>,
    pub observation_reason: Vec<Vec<ObservationReason>>,
    pub original_missingness: BTreeMap<String, Vec<MissingnessStatus>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveBatchOutcomeSpec {
    pub name: String,
    pub outcome_kind: OutcomeKind,
    #[serde(default)]
    pub request_risk_ratio: Option<bool>,
    pub final_mask: Vec<bool>,
    pub final_observation_reason: Vec<ObservationReason>,
    pub outcome: Vec<Option<f64>>,
    pub outcome_original_missingness: Vec<MissingnessStatus>,
    pub terminal: Option<Vec<Candidate>>,
    pub stage_one: Option<Vec<Candidate>>,
    pub observation_final: Option<Vec<Candidate>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiWaveBatchRunInput {
    pub schema_version: u32,
    pub shared: MultiWaveBatchSharedCohort,
    pub natural: MultiWavePolicyImages,
    pub shift: MultiWavePolicyImages,
    pub config: MultiWaveRunConfig,
    pub outcomes: Vec<MultiWaveBatchOutcomeSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchOutcomeFailure {
    pub stage: String,
    pub error: String,
}

#[derive(Debug)]
pub struct MultiWaveBatchRunReport {
    pub schema_version: u32,
    pub status: &'static str,
    pub engine_version: String,
    pub trim: f64,
    pub regularisation_status: RegularisationStatus,
    pub regularisation_note: Option<&'static str>,
    pub waves: usize,
    pub shared_laws_digest: String,
    pub exposure_law_digests: Vec<String>,
    pub policy_kind: BTreeMap<String, String>,
    pub outcomes: BTreeMap<String, MultiWaveRunReport>,
    pub failed_outcomes: BTreeMap<String, BatchOutcomeFailure>,
    pub batch_timings: Option<BatchTimings>,
}

fn is_batch_shared_task(task: &str, waves: usize) -> bool {
    let terminal_q = if waves == 2 {
        format!("q{waves}")
    } else {
        format!("q/{waves}")
    };
    if task.ends_with(&terminal_q) {
        return false;
    }
    let parts: Vec<&str> = task.split('/').collect();
    if waves == 2 {
        let last = *parts.last().unwrap_or(&"");
        (last.starts_with('g') || last.starts_with('q'))
            && last.len() > 1
            && last[1..].bytes().all(|b| b.is_ascii_digit())
    } else if parts.len() >= 2 {
        let role = parts[parts.len() - 2];
        let idx = parts[parts.len() - 1];
        (role == "g" || role == "q") && !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit())
    } else {
        false
    }
}

impl Serialize for MultiWaveBatchRunReport {
    fn serialize<S: serde::Serializer>(&self, out: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        let deduplicate = self.outcomes.len() >= 2
            && self
                .outcomes
                .values()
                .all(|r| !r.config.fitting.report_detail.keeps_audit());

        let (shared_records, omitted_tasks): (Vec<&LearningRecord>, HashSet<String>) =
            if deduplicate {
                let first = self.outcomes.values().next().unwrap();
                let mut candidates: Vec<(&LearningRecord, String)> = Vec::new();
                let mut seen = HashSet::new();
                for rec in &first.learning {
                    if is_batch_shared_task(&rec.task, self.waves) && seen.insert(rec.task.clone())
                    {
                        candidates.push((rec, ordered_digest(rec)));
                    }
                }
                let mut unanimous = Vec::new();
                let mut omitted = HashSet::new();
                for (rec, dig) in candidates {
                    let all_match = self.outcomes.values().skip(1).all(|report| {
                        report
                            .learning
                            .iter()
                            .find(|other| other.task == rec.task)
                            .is_some_and(|other| ordered_digest(other) == dig)
                    });
                    if all_match {
                        omitted.insert(rec.task.clone());
                        unanimous.push(rec);
                    }
                }
                (unanimous, omitted)
            } else {
                (Vec::new(), HashSet::new())
            };

        struct OutcomeRef<'a> {
            report: &'a MultiWaveRunReport,
            omitted: Option<&'a HashSet<String>>,
        }
        impl Serialize for OutcomeRef<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                out: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                self.report
                    .serialize_with_omitted_learning(self.omitted, out)
            }
        }
        struct OutcomesMap<'a> {
            outcomes: &'a BTreeMap<String, MultiWaveRunReport>,
            omitted: Option<&'a HashSet<String>>,
        }
        impl Serialize for OutcomesMap<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                out: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let mut map = out.serialize_map(Some(self.outcomes.len()))?;
                for (name, report) in self.outcomes {
                    map.serialize_entry(
                        name,
                        &OutcomeRef {
                            report,
                            omitted: self.omitted,
                        },
                    )?;
                }
                map.end()
            }
        }

        let mut map = out.serialize_map(None)?;
        map.serialize_entry("schema_version", &self.schema_version)?;
        if !shared_records.is_empty() {
            map.serialize_entry("report_format_version", &2u32)?;
        }
        map.serialize_entry("status", self.status)?;
        map.serialize_entry("engine_version", &self.engine_version)?;
        map.serialize_entry("trim", &self.trim)?;
        map.serialize_entry("regularisation_status", &self.regularisation_status)?;
        map.serialize_entry("regularisation_note", &self.regularisation_note)?;
        map.serialize_entry("waves", &self.waves)?;
        map.serialize_entry("shared_laws_digest", &self.shared_laws_digest)?;
        map.serialize_entry("exposure_law_digests", &self.exposure_law_digests)?;
        map.serialize_entry("policy_kind", &self.policy_kind)?;
        if !shared_records.is_empty() {
            let (libraries, ids) = intern_learning_libraries_refs(&shared_records);
            map.serialize_entry("shared_learning_libraries", &libraries)?;
            map.serialize_entry(
                "shared_learning",
                &InternedCompactLearningRefs {
                    records: &shared_records,
                    library_ids: &ids,
                },
            )?;
        }
        let omitted_ref = (!omitted_tasks.is_empty()).then_some(&omitted_tasks);
        map.serialize_entry(
            "outcomes",
            &OutcomesMap {
                outcomes: &self.outcomes,
                omitted: omitted_ref,
            },
        )?;
        if !self.failed_outcomes.is_empty() {
            map.serialize_entry("failed_outcomes", &self.failed_outcomes)?;
        }
        map.serialize_entry("batch_timings", &self.batch_timings)?;
        map.end()
    }
}

impl MultiWaveBatchSharedCohort {
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        reorder_column(&mut self.participant_id, rows)?;
        if let Some(clusters) = &mut self.cluster_id {
            reorder_column(clusters, rows)?;
        }
        reorder_column(&mut self.baseline_population_weight, rows)?;
        for values in &mut self.exposure {
            reorder_column(values, rows)?;
        }
        for col in self.covariates.values_mut() {
            reorder_column(&mut col.values, rows)?;
        }
        for values in &mut self.observation_masks {
            reorder_column(values, rows)?;
        }
        for values in &mut self.observation_reason {
            reorder_column(values, rows)?;
        }
        for values in self.original_missingness.values_mut() {
            reorder_column(values, rows)?;
        }
        Ok(())
    }

    fn prepare(mut self, first: &MultiWaveBatchOutcomeSpec) -> Result<MultiWaveCohort> {
        self.original_missingness
            .insert("Y".into(), first.outcome_original_missingness.clone());
        self.observation_masks.push(first.final_mask.clone());
        self.observation_reason
            .push(first.final_observation_reason.clone());
        Ok(MultiWaveCohort::new(MultiWaveCohortColumns {
            participant_id: self.participant_id,
            cluster_id: self.cluster_id,
            baseline_population_weight: self.baseline_population_weight,
            exposure_domain: self.exposure_domain,
            exposure: self.exposure,
            covariates: self.covariates,
            history_map: self.history_map,
            weight_dependencies: self.weight_dependencies,
            observation_masks: self.observation_masks,
            observation_reason: self.observation_reason,
            original_missingness: self.original_missingness,
            outcome: first.outcome.clone(),
        })?)
    }
}

impl MultiWaveBatchRunInput {
    pub fn run(self) -> Result<MultiWaveBatchRunReport> {
        self.run_with_options(&PipelineOptions::default())
    }

    pub fn run_with_options(
        mut self,
        options: &PipelineOptions,
    ) -> Result<MultiWaveBatchRunReport> {
        if self.schema_version != 2 {
            return Err(EngineError::Invalid(
                "unsupported multi-wave batch schema".into(),
            ));
        }
        if self.outcomes.is_empty() {
            return Err(EngineError::Invalid(
                "batch requires at least one outcome".into(),
            ));
        }
        if self.shared.original_missingness.contains_key("Y") {
            return Err(EngineError::Invalid(
                "shared original_missingness must exclude Y".into(),
            ));
        }
        if self.shared.observation_masks.len() != self.shared.exposure.len()
            || self
                .shared
                .observation_masks
                .iter()
                .any(|mask| mask.len() != self.shared.participant_id.len())
        {
            return Err(EngineError::Invalid("shared observation_masks must contain one mask per exposure occasion and one entry per participant".into()));
        }
        let reached = self
            .shared
            .observation_masks
            .last()
            .ok_or_else(|| EngineError::Invalid("missing shared observation masks".into()))?;
        let mut failed_outcomes = BTreeMap::<String, BatchOutcomeFailure>::new();
        let mut valid_outcomes = Vec::new();
        let mut configs = Vec::new();
        let mut names = BTreeSet::new();
        for spec in &self.outcomes {
            validate_name(&spec.name, &mut names)?;
        }
        for (name, failure) in &options.preflight_failures {
            if !options.continue_on_outcome_error {
                return Err(EngineError::Invalid(
                    "--preflight-failures-json requires --continue-on-outcome-error".into(),
                ));
            }
            if name.is_empty() || !names.insert(name.as_str()) {
                return Err(EngineError::Invalid(format!(
                    "preflight failure outcome {name:?} is empty or collides with a batch outcome"
                )));
            }
            failed_outcomes.insert(name.clone(), failure.clone());
        }
        drop(names);
        for spec in self.outcomes {
            let config = outcome_config(
                &self.config.fitting,
                spec.outcome_kind,
                spec.request_risk_ratio,
                &spec.terminal,
                &spec.stage_one,
                &spec.observation_final,
            );
            let error = |cause| EngineError::BatchOutcome {
                name: spec.name.clone(),
                cause: Box::new(cause),
            };
            let validation = MultiWaveCohort::validate_terminal(
                reached,
                &spec.final_mask,
                &spec.final_observation_reason,
                &spec.outcome,
                &spec.outcome_original_missingness,
            )
            .map_err(EngineError::from)
            .and_then(|()| validate_outcome(&config, spec.outcome.iter().flatten().copied()));
            match validation {
                Ok(()) => {
                    valid_outcomes.push(spec);
                    configs.push(MultiWaveRunConfig {
                        fitting: config,
                        nesting_depth_limit: self.config.nesting_depth_limit,
                    });
                }
                Err(cause) if options.continue_on_outcome_error => {
                    failed_outcomes.insert(
                        spec.name,
                        BatchOutcomeFailure {
                            stage: "validation".into(),
                            error: cause.to_string(),
                        },
                    );
                }
                Err(cause) => return Err(error(cause)),
            }
        }
        if valid_outcomes.is_empty() {
            let summary: Vec<_> = failed_outcomes
                .iter()
                .map(|(k, v)| format!("{k}: {}", v.error))
                .collect();
            return Err(EngineError::Invalid(format!(
                "all batch outcomes failed validation: {}",
                summary.join("; ")
            )));
        }
        let rows = canonical_participant_rows(&self.shared.participant_id);
        if !rows.iter().copied().eq(0..rows.len()) {
            self.shared.reorder(&rows)?;
            for spec in &mut valid_outcomes {
                reorder_column(&mut spec.final_mask, &rows)?;
                reorder_column(&mut spec.final_observation_reason, &rows)?;
                reorder_column(&mut spec.outcome, &rows)?;
                reorder_column(&mut spec.outcome_original_missingness, &rows)?;
            }
        }
        // Input columns are already in canonical order for the outcome bindings.
        let checkpoint = options
            .checkpoint_dir
            .as_deref()
            .map(|dir| (dir, ordered_digest(&self.shared)));
        let anchor_name = valid_outcomes[0].name.clone();
        let first = self.shared.prepare(&valid_outcomes[0])?;
        let base = &self.config.fitting;
        let images = [&self.natural, &self.shift];
        let plan = MultiWavePlan::new(&first, images, &self.config)?;
        let resolved_base = MultiWaveRunConfig {
            fitting: self.config.fitting.clone(),
            nesting_depth_limit: Some(plan.depth()),
        };
        let mut runnable_outcomes = Vec::new();
        let mut runnable_configs = Vec::new();
        for (spec, mut config) in valid_outcomes.into_iter().zip(configs) {
            config.nesting_depth_limit = Some(plan.depth());
            match plan.check_budget(&config.fitting) {
                Ok(()) => {
                    runnable_outcomes.push(spec);
                    runnable_configs.push(config);
                }
                Err(cause) if options.continue_on_outcome_error => {
                    failed_outcomes.insert(
                        spec.name,
                        BatchOutcomeFailure {
                            stage: "budget".into(),
                            error: cause.to_string(),
                        },
                    );
                }
                Err(cause) => {
                    return Err(EngineError::BatchOutcome {
                        name: spec.name,
                        cause: Box::new(cause),
                    });
                }
            }
        }
        if runnable_outcomes.is_empty() {
            let summary: Vec<_> = failed_outcomes
                .iter()
                .map(|(k, v)| format!("{k}: {}", v.error))
                .collect();
            return Err(EngineError::Invalid(format!(
                "all batch outcomes failed preflight: {}",
                summary.join("; ")
            )));
        }
        let folds = first.assign_folds(base.outer_folds, base.root_seed)?;
        let mut same_law_store = match (
            options.checkpoint_dir.as_deref(),
            options.law_store_dir.as_deref(),
        ) {
            (Some(cp), Some(ls)) => check_batch_dir_relation(cp, ls)?,
            _ => false,
        };
        let checkpoints = checkpoint
            .map(|(dir, digest)| {
                BatchCheckpoints::open(
                    dir,
                    2,
                    digest,
                    images,
                    folds.row_digest(),
                    resolved_base.batch_checkpoint_config(),
                    runnable_outcomes
                        .iter()
                        .zip(&runnable_configs)
                        .map(|(spec, config)| {
                            OutcomeBinding::new(&spec.name, spec, config.batch_checkpoint_config())
                        }),
                )
            })
            .transpose()?;
        if let (Some(cp), Some(ls)) = (
            options.checkpoint_dir.as_deref(),
            options.law_store_dir.as_deref(),
        ) {
            // Re-check after checkpoint creation to resolve case-insensitive filesystem aliases.
            same_law_store = check_batch_dir_relation(cp, ls)?;
        }
        let law_store = match (options.law_store_dir.as_deref(), checkpoints.as_ref()) {
            (Some(_), Some(cp)) if same_law_store => Some(cp.law_store()?),
            (Some(ls), _) => Some(LawStore::open(ls)?),
            (None, Some(cp)) => Some(cp.law_store()?),
            (None, None) => None,
        };
        let mut progress = BatchProgress::<MultiWaveRunReport>::restore(
            checkpoints,
            base.record_timings,
            |report| report.config.batch_checkpoint_config(),
        )?;
        let caches: Vec<_> = (0..base.outer_folds)
            .map(|_| Some(FoldSharedCache::default()))
            .collect();
        let terminal_obs_cache = TerminalObsCache::default();
        let mut pending = VecDeque::new();
        for (spec, config) in runnable_outcomes.into_iter().zip(runnable_configs) {
            if let Some(saved) = progress.outcomes.get_mut(&spec.name) {
                if !config.fitting.record_timings {
                    saved.config.fitting.max_threads = config.fitting.max_threads;
                }
                continue;
            }
            pending.push_back((spec, config));
        }

        let is_fatal = |cause: &EngineError| {
            matches!(
                cause,
                EngineError::Checkpoint { .. }
                    | EngineError::IncompatibleCheckpoint { .. }
                    | EngineError::SharedLaw(_)
            )
        };
        let is_non_isolated_panic = |cause: &EngineError| {
            !options.continue_on_outcome_error && matches!(cause, EngineError::Panic { .. })
        };

        let shared_exposure_digest = first.exposure_content_digest();
        // Run either the single remaining outcome (or all outcomes when single-threaded), or
        // warm the shared-law and terminal-observation caches on the first remaining outcome
        // before streaming the rest through a bounded (outcome, outer_fold) work-stealing pool.
        let run_serial_count = if pending.len() <= 1 || base.max_threads <= 1 {
            pending.len()
        } else {
            1
        };
        let mut working = None::<MultiWaveCohort>;
        for _ in 0..run_serial_count {
            let Some((spec, config)) = pending.pop_front() else {
                break;
            };
            let started = Instant::now();
            let rebound;
            let is_anchor = spec.name == anchor_name;
            let outcome_result = if is_anchor {
                Ok((&first, &folds))
            } else {
                match working
                    .take()
                    .unwrap_or_else(|| first.clone())
                    .with_terminal(
                        spec.final_mask,
                        spec.final_observation_reason,
                        spec.outcome,
                        spec.outcome_original_missingness,
                    ) {
                    Ok(cohort) => {
                        let cohort: &MultiWaveCohort = working.insert(cohort);
                        match folds.for_cohort(cohort) {
                            Ok(assignment) => {
                                rebound = assignment;
                                Ok((cohort, &rebound))
                            }
                            Err(e) => Err(EngineError::from(e)),
                        }
                    }
                    Err(e) => Err(EngineError::from(e)),
                }
            };
            let run_result = outcome_result.and_then(|(cohort, assignment)| {
                config.run_on_folds(
                    cohort,
                    &plan,
                    assignment,
                    &caches,
                    Some(&terminal_obs_cache),
                    law_store.as_ref(),
                    Some(&shared_exposure_digest),
                    options.continue_on_outcome_error,
                    None,
                    started,
                )
            });
            let (report, digest, seconds) = match run_result {
                Ok(done) => done,
                Err(cause) => {
                    progress.drain_fold_shared_timings(&caches);
                    if is_fatal(&cause) || is_non_isolated_panic(&cause) {
                        return Err(cause);
                    }
                    if options.continue_on_outcome_error {
                        failed_outcomes.insert(
                            spec.name,
                            BatchOutcomeFailure {
                                stage: outcome_failure_stage(&cause),
                                error: cause.to_string(),
                            },
                        );
                        continue;
                    }
                    return Err(EngineError::BatchOutcome {
                        name: spec.name,
                        cause: Box::new(cause),
                    });
                }
            };
            progress.complete_fold_caches(spec.name, report, digest, seconds, &caches)?;
        }
        drop(working);

        if !pending.is_empty() {
            struct ActiveOutcome {
                name: String,
                cohort: MultiWaveCohort,
                config: MultiWaveRunConfig,
                law_cohort: Option<LawCohort>,
                final_obs_digest: String,
                started: Instant,
            }
            struct SchedState {
                slots: Vec<Option<Arc<ActiveOutcome>>>,
                job_queue: VecDeque<(usize, u16)>,
                fold_results: Vec<Vec<Option<Result<OuterFoldOutput>>>>,
                folds_left: Vec<usize>,
                ready_outcomes: VecDeque<usize>,
                active_workers: usize,
                all_admitted: bool,
                aborted: bool,
                worker_panicked: bool,
            }
            struct WorkerGuard<'a> {
                sync: &'a (Mutex<SchedState>, Condvar),
                cancel: &'a AtomicBool,
                armed: bool,
            }
            impl Drop for WorkerGuard<'_> {
                fn drop(&mut self) {
                    if self.armed {
                        self.cancel.store(true, Ordering::Release);
                        let mut st = self
                            .sync
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.aborted = true;
                        st.worker_panicked = true;
                        self.sync.1.notify_all();
                    }
                }
            }
            struct CoordinatorGuard<'a> {
                sync: &'a (Mutex<SchedState>, Condvar),
                cancel: &'a AtomicBool,
            }
            impl Drop for CoordinatorGuard<'_> {
                fn drop(&mut self) {
                    self.cancel.store(true, Ordering::Release);
                    let mut st = self
                        .sync
                        .0
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.aborted = true;
                    self.sync.1.notify_all();
                }
            }
            enum OutcomeDone {
                Completed {
                    name: String,
                    report: Box<MultiWaveRunReport>,
                    seconds: f64,
                },
                Failed {
                    name: String,
                    cause: EngineError,
                },
            }

            let outer_folds = usize::from(base.outer_folds);
            let max_threads = base.max_threads;
            let isolate_panics = options.continue_on_outcome_error;
            let mut remaining: Vec<Option<(MultiWaveBatchOutcomeSpec, MultiWaveRunConfig)>> =
                pending.into_iter().map(Some).collect();
            let total_rem = remaining.len();
            let window = (max_threads.div_ceil(outer_folds) + 1)
                .clamp(2, 8)
                .min(total_rem);
            // Compact/EIF reports are already checkpointed and small, so allow a larger
            // uncommitted buffer so one slow outcome never idles the rest of the pool.
            let uncommitted_cap = if base.report_detail.keeps_audit() {
                window
            } else {
                window.max(16)
            };
            let worker_count = max_threads.min(window.saturating_mul(outer_folds)).max(1);
            let tail_budget = Arc::new(ThreadBudget::new(max_threads.saturating_sub(worker_count)));
            let cancel = Arc::new(AtomicBool::new(false));
            let sync = (
                Mutex::new(SchedState {
                    slots: vec![None; total_rem],
                    job_queue: VecDeque::new(),
                    fold_results: (0..total_rem).map(|_| Vec::new()).collect(),
                    folds_left: vec![0; total_rem],
                    ready_outcomes: VecDeque::new(),
                    active_workers: 0,
                    all_admitted: false,
                    aborted: false,
                    worker_panicked: false,
                }),
                Condvar::new(),
            );
            let mut finished: Vec<Option<OutcomeDone>> = (0..total_rem).map(|_| None).collect();

            let mut abort_err: Option<EngineError> = None;
            thread::scope(|scope| {
                let _coord_guard = CoordinatorGuard {
                    sync: &sync,
                    cancel: &cancel,
                };
                let mut handles = Vec::with_capacity(worker_count);
                for _ in 0..worker_count {
                    handles.push(
                        thread::Builder::new()
                            .spawn_scoped(scope, || {
                                let mut guard = WorkerGuard {
                                    sync: &sync,
                                    cancel: &cancel,
                                    armed: true,
                                };
                                loop {
                                    let (idx, f, active) = {
                                        let mut st = sync
                                            .0
                                            .lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        while !st.aborted
                                            && st.job_queue.is_empty()
                                            && !st.all_admitted
                                        {
                                            st = sync
                                                .1
                                                .wait(st)
                                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        }
                                        if st.aborted || st.job_queue.is_empty() {
                                            break;
                                        }
                                        let (idx, f) = st.job_queue.pop_front().unwrap();
                                        let active = st.slots[idx]
                                            .as_ref()
                                            .expect("active outcome slot")
                                            .clone();
                                        st.active_workers += 1;
                                        (idx, f, active)
                                    };
                                    let context = format!("{} fold {f}", active.name);
                                    let res = run_maybe_isolated(isolate_panics, &context, || {
                                        #[cfg(test)]
                                        {
                                            if let Some(TestFault::WorkerFoldPanic { .. }) =
                                                take_test_fault(|fault| {
                                                    matches!(
                                                        fault,
                                                        TestFault::WorkerFoldPanic {
                                                            outcome,
                                                            fold
                                                        } if outcome == &active.name && *fold == f
                                                    )
                                                })
                                            {
                                                panic!("injected worker fold panic");
                                            }
                                            if let Some(TestFault::SharedLawPanic) =
                                                take_test_fault(|fault| {
                                                    matches!(fault, TestFault::SharedLawPanic)
                                                })
                                            {
                                                return Err(EngineError::SharedLaw(Box::new(
                                                    EngineError::Panic {
                                                        context: format!("outer/{f}/g/1"),
                                                        message: "injected shared law panic"
                                                            .to_owned(),
                                                    },
                                                )));
                                            }
                                            if let Some(TestFault::OutOfOrderFatal { .. }) =
                                                take_test_fault(|fault| {
                                                    matches!(
                                                        fault,
                                                        TestFault::OutOfOrderFatal {
                                                            outcome,
                                                            fold
                                                        } if outcome == &active.name && *fold == f
                                                    )
                                                })
                                            {
                                                return Err(EngineError::Checkpoint {
                                                    component: format!("{} fold {f}", active.name),
                                                    cause: "injected fatal checkpoint error"
                                                        .to_owned(),
                                                });
                                            }
                                        }
                                        folds
                                            .for_cohort(&active.cohort)
                                            .map_err(EngineError::from)
                                            .and_then(|rebound| {
                                                active.config.run_outer_fold(
                                                    &active.cohort,
                                                    &plan,
                                                    &rebound,
                                                    f,
                                                    caches[usize::from(f)].as_ref(),
                                                    Some(&terminal_obs_cache),
                                                    Some(&active.final_obs_digest),
                                                    law_store
                                                        .as_ref()
                                                        .zip(active.law_cohort.as_ref()),
                                                    1,
                                                    Some(Arc::clone(&tail_budget)),
                                                    Some(Arc::clone(&cancel)),
                                                )
                                            })
                                    });
                                    let mut st = sync
                                        .0
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    st.active_workers -= 1;
                                    if let Err(ref err) = res {
                                        if is_fatal(err) {
                                            cancel.store(true, Ordering::Release);
                                            st.aborted = true;
                                        }
                                    }
                                    st.fold_results[idx][usize::from(f)] = Some(res);
                                    st.folds_left[idx] -= 1;
                                    if st.folds_left[idx] == 0 {
                                        st.ready_outcomes.push_back(idx);
                                    }
                                    sync.1.notify_all();
                                }
                                tail_budget.release(1);
                                guard.armed = false;
                            })
                            .map_err(|e| {
                                EngineError::Invalid(format!("could not start batch worker: {e}"))
                            }),
                    );
                }

                // If spawning a worker failed, stop all started workers before returning.
                let mut spawn_err = None;
                let mut live_handles = Vec::with_capacity(handles.len());
                for handle in handles {
                    match handle {
                        Ok(h) => live_handles.push(h),
                        Err(e) => {
                            if spawn_err.is_none() {
                                spawn_err = Some(e);
                            }
                        }
                    }
                }
                if let Some(err) = spawn_err {
                    let mut st = sync
                        .0
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.aborted = true;
                    sync.1.notify_all();
                    drop(st);
                    for handle in live_handles {
                        let _ = handle.join();
                    }
                    abort_err = Some(err);
                    return;
                }

                let admit = |idx: usize,
                             remaining: &mut [Option<(
                    MultiWaveBatchOutcomeSpec,
                    MultiWaveRunConfig,
                )>],
                             finished: &mut [Option<OutcomeDone>]| {
                    let (spec, config) = remaining[idx].take().expect("unadmitted outcome");
                    let started = Instant::now();
                    match first.clone().with_terminal(
                        spec.final_mask,
                        spec.final_observation_reason,
                        spec.outcome,
                        spec.outcome_original_missingness,
                    ) {
                        Ok(cohort) => {
                            let law_cohort = law_store.as_ref().map(|_| {
                                LawCohort::estimation_with_exposure(
                                    &cohort,
                                    config.fitting.outcome_kind,
                                    shared_exposure_digest.clone(),
                                )
                            });
                            let final_obs_digest = cohort.final_observation_digest();
                            let active = Arc::new(ActiveOutcome {
                                name: spec.name,
                                cohort,
                                config,
                                law_cohort,
                                final_obs_digest,
                                started,
                            });
                            let mut st = sync
                                .0
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            st.slots[idx] = Some(active);
                            st.fold_results[idx] = (0..outer_folds).map(|_| None).collect();
                            st.folds_left[idx] = outer_folds;
                            for f in 0..base.outer_folds {
                                st.job_queue.push_back((idx, f));
                            }
                            sync.1.notify_all();
                        }
                        Err(e) => {
                            finished[idx] = Some(OutcomeDone::Failed {
                                name: spec.name,
                                cause: EngineError::from(e),
                            });
                        }
                    }
                };

                let refill_window =
                    |next_to_admit: &mut usize,
                     next_to_commit: usize,
                     remaining: &mut [Option<(
                        MultiWaveBatchOutcomeSpec,
                        MultiWaveRunConfig,
                    )>],
                     finished: &mut [Option<OutcomeDone>]| {
                        while *next_to_admit < total_rem {
                            let uncommitted = finished[next_to_commit..]
                                .iter()
                                .filter(|slot| slot.is_some())
                                .count();
                            let (aborted, active_count) = {
                                let st = sync
                                    .0
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                (st.aborted, st.slots.iter().filter(|s| s.is_some()).count())
                            };
                            if aborted || active_count >= window || uncommitted >= uncommitted_cap {
                                break;
                            }
                            let idx = *next_to_admit;
                            *next_to_admit += 1;
                            admit(idx, remaining, finished);
                        }
                        if *next_to_admit >= total_rem {
                            let mut st = sync
                                .0
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if !st.all_admitted {
                                st.all_admitted = true;
                                sync.1.notify_all();
                            }
                        }
                    };

                let mut next_to_admit = 0usize;
                let mut next_to_commit = 0usize;
                refill_window(
                    &mut next_to_admit,
                    next_to_commit,
                    &mut remaining,
                    &mut finished,
                );

                'schedule: while next_to_commit < total_rem {
                    // Commit any contiguous prefix ready in deterministic original outcome order.
                    while next_to_commit < total_rem && finished[next_to_commit].is_some() {
                        match finished[next_to_commit].take().unwrap() {
                            OutcomeDone::Completed {
                                name,
                                report,
                                seconds,
                            } => {
                                progress.commit_fold_caches(name, *report, seconds, &caches);
                            }
                            OutcomeDone::Failed { name, cause } => {
                                progress.drain_fold_shared_timings(&caches);
                                if is_fatal(&cause) {
                                    abort_err = Some(cause);
                                    break 'schedule;
                                }
                                if options.continue_on_outcome_error {
                                    failed_outcomes.insert(
                                        name,
                                        BatchOutcomeFailure {
                                            stage: outcome_failure_stage(&cause),
                                            error: cause.to_string(),
                                        },
                                    );
                                } else {
                                    abort_err = Some(EngineError::BatchOutcome {
                                        name,
                                        cause: Box::new(cause),
                                    });
                                    break 'schedule;
                                }
                            }
                        }
                        next_to_commit += 1;
                        refill_window(
                            &mut next_to_admit,
                            next_to_commit,
                            &mut remaining,
                            &mut finished,
                        );
                    }
                    if next_to_commit >= total_rem {
                        break;
                    }

                    let popped = {
                        let mut st = sync
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        while st.ready_outcomes.is_empty()
                            && !st.worker_panicked
                            && !(st.aborted && st.active_workers == 0)
                        {
                            st = sync
                                .1
                                .wait(st)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                        if st.worker_panicked {
                            break 'schedule;
                        }
                        if let Some(idx) = st.ready_outcomes.pop_front() {
                            let active = st.slots[idx].take().expect("ready slot");
                            let raw_folds = std::mem::take(&mut st.fold_results[idx]);
                            Some((idx, active, raw_folds))
                        } else {
                            // Aborted by a fatal error before all folds of that outcome completed.
                            None
                        }
                    };

                    let Some((idx, active, raw_folds)) = popped else {
                        // Locate the fatal error recorded in any in-flight or buffered outcome.
                        let mut st = sync
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        for slot_folds in &mut st.fold_results {
                            for res in slot_folds.iter_mut().flatten() {
                                if let Err(err) = res {
                                    if is_fatal(err) {
                                        let taken = std::mem::replace(
                                            res,
                                            Err(EngineError::Invalid(String::new())),
                                        );
                                        abort_err = taken.err();
                                        break;
                                    }
                                }
                            }
                            if abort_err.is_some() {
                                break;
                            }
                        }
                        drop(st);
                        if abort_err.is_none() {
                            for slot in &mut finished[next_to_commit..] {
                                if matches!(
                                    slot,
                                    Some(OutcomeDone::Failed { cause, .. }) if is_fatal(cause)
                                ) {
                                    if let Some(OutcomeDone::Failed { cause, .. }) = slot.take() {
                                        abort_err = Some(cause);
                                        break;
                                    }
                                }
                            }
                        }
                        if abort_err.is_none() {
                            abort_err = Some(EngineError::Invalid(
                                "batch scheduler aborted without a recorded cause".into(),
                            ));
                        }
                        break 'schedule;
                    };

                    #[cfg(test)]
                    if take_test_fault(|f| matches!(f, TestFault::CoordinatorPanicOnReady))
                        .is_some()
                    {
                        panic!("injected coordinator panic");
                    }
                    let fitted_at = Instant::now();
                    let mut results: Vec<Result<OuterFoldOutput>> = raw_folds
                        .into_iter()
                        .map(|opt| opt.expect("completed fold"))
                        .collect();
                    let outcome_done = if let Some(pos) = results
                        .iter()
                        .position(|r| r.as_ref().is_err_and(&is_fatal))
                    {
                        let fatal = results.swap_remove(pos).err().unwrap();
                        abort_err = Some(fatal);
                        cancel.store(true, Ordering::Release);
                        let mut st = sync
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.aborted = true;
                        sync.1.notify_all();
                        break 'schedule;
                    } else {
                        match results.into_iter().collect::<Result<Vec<_>>>() {
                            Ok(fold_outputs) => {
                                let finalized =
                                    run_maybe_isolated(isolate_panics, &active.name, || {
                                        folds
                                            .for_cohort(&active.cohort)
                                            .map_err(EngineError::from)
                                            .and_then(|rebound| {
                                                active.config.finalize_folds(
                                                    &active.cohort,
                                                    &plan,
                                                    &rebound,
                                                    fold_outputs,
                                                    true,
                                                    active.law_cohort.clone(),
                                                    law_store.is_some(),
                                                    active.started,
                                                    fitted_at,
                                                )
                                            })
                                    });
                                match finalized {
                                    Ok((report, digest, seconds)) => {
                                        match progress.save_outcome_checkpoint(
                                            &active.name,
                                            &report,
                                            &digest,
                                        ) {
                                            Ok(()) => OutcomeDone::Completed {
                                                name: active.name.clone(),
                                                report: Box::new(report),
                                                seconds,
                                            },
                                            Err(cause) => {
                                                if is_fatal(&cause) {
                                                    abort_err = Some(cause);
                                                    let mut st = sync.0.lock().unwrap_or_else(
                                                        std::sync::PoisonError::into_inner,
                                                    );
                                                    st.aborted = true;
                                                    sync.1.notify_all();
                                                    break 'schedule;
                                                }
                                                OutcomeDone::Failed {
                                                    name: active.name.clone(),
                                                    cause,
                                                }
                                            }
                                        }
                                    }
                                    Err(cause) => {
                                        if is_fatal(&cause) {
                                            abort_err = Some(cause);
                                            let mut st = sync
                                                .0
                                                .lock()
                                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                                            st.aborted = true;
                                            sync.1.notify_all();
                                            break 'schedule;
                                        }
                                        OutcomeDone::Failed {
                                            name: active.name.clone(),
                                            cause,
                                        }
                                    }
                                }
                            }
                            Err(cause) => OutcomeDone::Failed {
                                name: active.name.clone(),
                                cause,
                            },
                        }
                    };
                    drop(active);
                    finished[idx] = Some(outcome_done);
                    refill_window(
                        &mut next_to_admit,
                        next_to_commit,
                        &mut remaining,
                        &mut finished,
                    );
                }

                {
                    let mut st = sync
                        .0
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.aborted = true;
                    sync.1.notify_all();
                }
                for handle in live_handles {
                    if let Err(payload) = handle.join() {
                        std::panic::resume_unwind(payload);
                    }
                }
            });
            if let Some(err) = abort_err {
                progress.drain_fold_shared_timings(&caches);
                return Err(err);
            }
        }
        if progress.outcomes.is_empty() {
            let summary: Vec<_> = failed_outcomes
                .iter()
                .map(|(k, v)| format!("{k}: {}", v.error))
                .collect();
            return Err(EngineError::Invalid(format!(
                "all batch outcomes failed: {}",
                summary.join("; ")
            )));
        }
        if let Some(timing) = &mut progress.timings {
            timing.law_recovery = law_store.as_ref().map(LawStore::recovery_snapshot);
        }
        let status = if failed_outcomes.is_empty() {
            "completed"
        } else {
            "partial"
        };
        Ok(MultiWaveBatchRunReport {
            schema_version: 2,
            status,
            engine_version: env!("CARGO_PKG_VERSION").into(),
            trim: base.trim.value(),
            regularisation_status: base.trim.status(),
            regularisation_note: base.trim.status().note(),
            waves: first.occasions(),
            shared_laws_digest: progress.digest,
            exposure_law_digests: progress
                .outcomes
                .values()
                .next()
                .map(|r| r.exposure_law_digests.clone())
                .unwrap_or_default(),
            policy_kind: progress
                .outcomes
                .values()
                .next()
                .map(|r| r.policy_kind.clone())
                .unwrap_or_default(),
            outcomes: progress.outcomes,
            failed_outcomes,
            batch_timings: progress.timings,
        })
    }
}

#[cfg(test)]
mod fault_tests {
    use super::*;

    fn synthetic_multi_outcome_batch(n_outcomes: usize, threads: usize) -> MultiWaveBatchRunInput {
        let base: crate::RunInput = serde_json::from_str(include_str!(
            "../../../fixtures/lmtp-two-wave-synthetic.json"
        ))
        .unwrap();
        let mut config = base.config.clone();
        config.max_threads = threads;
        config.outer_folds = 2;
        config.inner_folds = 2;
        config.record_timings = false;
        config.report_detail = ReportDetail::Eif;
        let y_miss = base.cohort.original_missingness["Y"].clone();
        let shared = MultiWaveBatchSharedCohort {
            participant_id: base.cohort.participant_id,
            cluster_id: base.cohort.cluster_id,
            baseline_population_weight: base.cohort.baseline_population_weight,
            exposure_domain: base.cohort.exposure_domain,
            exposure: base.cohort.exposure.into_iter().collect(),
            covariates: base
                .cohort
                .covariates
                .into_iter()
                .map(|(k, v)| {
                    (
                        k,
                        MultiWaveCovariate {
                            available_occasion: match v.available {
                                margot_data::Stage::First => 1,
                                margot_data::Stage::Second => 2,
                            },
                            values: v.values,
                        },
                    )
                })
                .collect(),
            history_map: base.cohort.history_map.into_iter().collect(),
            weight_dependencies: base.cohort.weight_dependencies,
            observation_masks: vec![
                base.cohort.observation_masks[0].clone(),
                base.cohort.observation_masks[1].clone(),
            ],
            observation_reason: vec![base.cohort.observation_reason[0].clone()],
            original_missingness: base
                .cohort
                .original_missingness
                .into_iter()
                .filter(|(k, _)| k != "Y")
                .collect(),
        };
        let outcomes = (0..n_outcomes)
            .map(|idx| MultiWaveBatchOutcomeSpec {
                name: format!("y_{idx}"),
                outcome_kind: OutcomeKind::Continuous,
                request_risk_ratio: Some(false),
                final_mask: base.cohort.observation_masks[2].clone(),
                final_observation_reason: base.cohort.observation_reason[1].clone(),
                outcome: base
                    .cohort
                    .outcome
                    .iter()
                    .map(|v| v.map(|x| x + idx as f64 * 0.1))
                    .collect(),
                outcome_original_missingness: y_miss.clone(),
                terminal: None,
                stage_one: None,
                observation_final: None,
            })
            .collect();
        MultiWaveBatchRunInput {
            schema_version: 2,
            shared,
            natural: MultiWavePolicyImages::Shared(vec![0, 1]),
            shift: MultiWavePolicyImages::Shared(vec![1, 1]),
            config: MultiWaveRunConfig {
                nesting_depth_limit: Some(1),
                fitting: config,
            },
            outcomes,
        }
    }

    fn set_faults(faults: Vec<TestFault>) {
        let mut guard = TEST_FAULTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = faults;
    }

    #[test]
    fn scheduler_fault_injection_matrix() {
        let isolated = PipelineOptions {
            continue_on_outcome_error: true,
            ..Default::default()
        };

        // 1. Worker fold panic under continue_on_outcome_error = true isolates y_1 with stage = "panic".
        for threads in [4usize, 8usize] {
            set_faults(vec![TestFault::WorkerFoldPanic {
                outcome: "y_1".into(),
                fold: 0,
            }]);
            let report = synthetic_multi_outcome_batch(4, threads)
                .run_with_options(&isolated)
                .unwrap();
            assert_eq!(report.status, "partial");
            assert_eq!(report.failed_outcomes["y_1"].stage, "panic");
            assert!(report.outcomes.contains_key("y_0"));
            assert!(report.outcomes.contains_key("y_2"));
            assert!(report.outcomes.contains_key("y_3"));
        }

        // 2. Shared-law panic is ALWAYS fatal (SharedLaw), even with continue_on_outcome_error = true.
        for threads in [4usize, 8usize] {
            set_faults(vec![TestFault::SharedLawPanic]);
            let err = synthetic_multi_outcome_batch(4, threads)
                .run_with_options(&isolated)
                .unwrap_err();
            assert!(
                matches!(err, EngineError::SharedLaw(_)),
                "expected SharedLaw at {threads} threads, got {err:?}"
            );
        }

        // 3. Coordinator unwind triggers CoordinatorGuard so workers exit cleanly with zero deadlock.
        set_faults(vec![TestFault::CoordinatorPanicOnReady]);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = synthetic_multi_outcome_batch(4, 4).run_with_options(&isolated);
        }));
        assert!(panicked.is_err());

        // 4. Out-of-order fatal Checkpoint error on outcome > next_to_commit stops the batch
        //    instead of reporting a silently truncated partial batch.
        for threads in [4usize, 8usize] {
            set_faults(vec![TestFault::OutOfOrderFatal {
                outcome: "y_2".into(),
                fold: 1,
            }]);
            let err = synthetic_multi_outcome_batch(4, threads)
                .run_with_options(&isolated)
                .unwrap_err();
            assert!(
                matches!(err, EngineError::Checkpoint { .. }),
                "expected fatal Checkpoint at {threads} threads, got {err:?}"
            );
        }

        // 5. Mixed endpoint fold panic + fatal Checkpoint error: fatal Checkpoint ALWAYS wins.
        for threads in [4usize, 8usize] {
            set_faults(vec![
                TestFault::WorkerFoldPanic {
                    outcome: "y_1".into(),
                    fold: 0,
                },
                TestFault::OutOfOrderFatal {
                    outcome: "y_1".into(),
                    fold: 1,
                },
            ]);
            let err = synthetic_multi_outcome_batch(4, threads)
                .run_with_options(&isolated)
                .unwrap_err();
            assert!(
                matches!(err, EngineError::Checkpoint { .. }),
                "fatal Checkpoint must beat endpoint panic at {threads} threads, got {err:?}"
            );
        }
        set_faults(Vec::new());
    }
}
