//! Outcome-wide runs on one baseline population and one realised outer partition.
use crate::checkpoint::{
    canonical_dir_path, BatchCheckpoints, LawRecovery, LawStore, OutcomeBinding,
};
use crate::ensemble::Candidate;
use crate::multi_wave::MultiWavePlan;
use crate::pipeline::{
    outer_assignment, run_on_folds, validate_outcome, SharedLawCache, RUN_SCHEMA,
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
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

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

#[derive(Debug, Serialize)]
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failed_outcomes: BTreeMap<String, BatchOutcomeFailure>,
    pub batch_timings: Option<BatchTimings>,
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
        let same_law_store = match (
            options.checkpoint_dir.as_deref(),
            options.law_store_dir.as_deref(),
        ) {
            (Some(cp), Some(ls)) => {
                let cp_canon = canonical_dir_path(cp)?;
                let ls_canon = canonical_dir_path(ls)?;
                if cp_canon == ls_canon {
                    true
                } else if cp_canon.starts_with(&ls_canon) || ls_canon.starts_with(&cp_canon) {
                    return Err(EngineError::Invalid(
                        "--law-store-dir and --checkpoint-dir must not nest inside each other"
                            .into(),
                    ));
                } else {
                    false
                }
            }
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
        let law_store = match (options.law_store_dir.as_deref(), checkpoints.as_ref()) {
            (Some(_), Some(cp)) if same_law_store => Some(cp.law_store()?),
            (Some(ls), _) => Some(LawStore::open(ls)?),
            (None, Some(cp)) => Some(cp.law_store()?),
            (None, None) => None,
        };
        let mut law_recovery = LawRecovery::default();
        let mut progress = BatchProgress::<MultiWaveRunReport>::restore(
            checkpoints,
            base.record_timings,
            |report| report.config.batch_checkpoint_config(),
        )?;
        let mut caches: Vec<_> = (0..base.outer_folds)
            .map(|_| Some(SharedLawCache::default()))
            .collect();
        let mut working = None::<MultiWaveCohort>;
        for (spec, config) in runnable_outcomes.into_iter().zip(runnable_configs) {
            if let Some(saved) = progress.outcomes.get_mut(&spec.name) {
                if !config.fitting.record_timings {
                    saved.config.fitting.max_threads = config.fitting.max_threads;
                }
                continue;
            }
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
                    &mut caches,
                    law_store.as_ref(),
                    started,
                )
            });
            let (report, digest, seconds) = match run_result {
                Ok(done) => done,
                Err(cause) => {
                    progress.drain_shared_timings(&mut caches);
                    let fatal = matches!(
                        cause,
                        EngineError::Checkpoint { .. }
                            | EngineError::IncompatibleCheckpoint { .. }
                            | EngineError::SharedLaw(_)
                    );
                    if fatal {
                        return Err(cause);
                    }
                    if options.continue_on_outcome_error {
                        failed_outcomes.insert(
                            spec.name,
                            BatchOutcomeFailure {
                                stage: "fit".into(),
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
            if let Some(recovered) = report
                .timings
                .as_ref()
                .and_then(|t| t.law_recovery.as_ref())
            {
                law_recovery.accumulate(recovered);
            }
            progress.complete(spec.name, report, digest, seconds, &mut caches)?;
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
            timing.law_recovery = law_store.as_ref().map(|_| law_recovery);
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
