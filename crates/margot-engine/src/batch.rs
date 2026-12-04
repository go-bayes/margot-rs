//! Outcome-wide runs on one baseline population and one realised outer partition.
use crate::checkpoint::{
    check_batch_dir_relation, BatchCheckpoints, LawCohort, LawRecovery, LawStore, OutcomeBinding,
    SavedOutcomeSlice,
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
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    thread,
    time::Instant,
};

static SPILL_COUNTER: AtomicU64 = AtomicU64::new(0);

enum SpillEntry {
    WholeFile(PathBuf),
    CheckpointSlice {
        file: File,
        start: u64,
        len: u64,
        /// Replacement serialized `config` JSON object when `max_threads` changed on untimed resume.
        patched_config_json: Option<Vec<u8>>,
    },
}

struct FullOutcomeSpill {
    dir: PathBuf,
    _lock: File,
    /// Keeps `.margot-checkpoint.lock` held until final batch JSON flush completes.
    checkpoint_lock: Option<Arc<File>>,
    files: BTreeMap<String, SpillEntry>,
    first_outcome_name: Option<String>,
    first_exposure_law_digests: Vec<String>,
    first_policy_kind: BTreeMap<String, String>,
    seq: usize,
}

/// Copy exactly `expected` bytes from `src` to `dst`, failing if EOF arrives early.
fn copy_exact_buffered(src: &mut impl Read, dst: &mut impl Write, expected: u64) -> io::Result<()> {
    let mut buf = vec![0u8; 256 * 1024];
    let mut rem = expected;
    while rem > 0 {
        let to_read = (rem as usize).min(buf.len());
        let n = src.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("checkpoint slice truncated: {rem} bytes missing"),
            ));
        }
        dst.write_all(&buf[..n])?;
        rem -= n as u64;
    }
    Ok(())
}

/// Replace the top-level `"config":{...}` JSON object within a small report prefix buffer
/// with an exact `serde_json`-serialized replacement config, preserving every other byte.
fn replace_config_object_in_prefix(prefix: &[u8], replacement_config: &[u8]) -> Option<Vec<u8>> {
    let cfg_needle = b"\"config\":";
    let key_pos = prefix
        .windows(cfg_needle.len())
        .position(|w| w == cfg_needle)?;
    let mut i = key_pos + cfg_needle.len();
    while i < prefix.len() && prefix[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= prefix.len() || prefix[i] != b'{' {
        return None;
    }
    let val_start = i;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    while i < prefix.len() {
        let b = prefix[i];
        i += 1;
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        let val_end = i;
                        let mut out = Vec::with_capacity(
                            prefix.len() - (val_end - val_start) + replacement_config.len(),
                        );
                        out.extend_from_slice(&prefix[..val_start]);
                        out.extend_from_slice(replacement_config);
                        out.extend_from_slice(&prefix[val_end..]);
                        return Some(out);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

impl FullOutcomeSpill {
    fn sweep_abandoned(parent: &Path) {
        let Ok(entries) = fs::read_dir(parent) else {
            return;
        };
        let now = std::time::SystemTime::now();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with(".margot-full-spill-")
                || name.starts_with(".margot-full-spill-init-")
            {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            if meta
                .modified()
                .ok()
                .and_then(|m| now.duration_since(m).ok())
                .is_none_or(|age| age < std::time::Duration::from_secs(5))
            {
                continue;
            }
            let lock_path = path.join(".spill.lock");
            if let Ok(lock) = OpenOptions::new().read(true).write(true).open(&lock_path) {
                if lock.try_lock().is_ok() {
                    drop(lock);
                    let _ = fs::remove_dir_all(&path);
                }
            }
        }
    }

    fn new(spill_parent: Option<&Path>) -> Result<Self> {
        let parent = spill_parent
            .map(Path::to_path_buf)
            .unwrap_or_else(std::env::temp_dir);
        fs::create_dir_all(&parent).map_err(|e| EngineError::Checkpoint {
            component: "full_report_spill".into(),
            cause: e.to_string(),
        })?;
        Self::sweep_abandoned(&parent);
        let id = SPILL_COUNTER.fetch_add(1, Ordering::Relaxed);
        let stamp = format!(
            "{}-{id}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        );
        let init_dir = parent.join(format!(".margot-full-spill-init-{stamp}"));
        let dir = parent.join(format!(".margot-full-spill-{stamp}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&init_dir)
            .map_err(|e| EngineError::Checkpoint {
                component: "full_report_spill".into(),
                cause: e.to_string(),
            })?;
        let mut lock_opts = OpenOptions::new();
        lock_opts
            .create(true)
            .truncate(false)
            .read(true)
            .write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            lock_opts.mode(0o600);
        }
        let lock = match lock_opts
            .open(init_dir.join(".spill.lock"))
            .and_then(|l| l.try_lock().map(|()| l).map_err(io::Error::other))
        {
            Ok(l) => l,
            Err(e) => {
                let _ = fs::remove_dir_all(&init_dir);
                return Err(EngineError::Checkpoint {
                    component: "full_report_spill".into(),
                    cause: e.to_string(),
                });
            }
        };
        if let Err(e) = fs::rename(&init_dir, &dir) {
            drop(lock);
            let _ = fs::remove_dir_all(&init_dir);
            return Err(EngineError::Checkpoint {
                component: "full_report_spill".into(),
                cause: e.to_string(),
            });
        }
        Ok(Self {
            dir,
            _lock: lock,
            checkpoint_lock: None,
            files: BTreeMap::new(),
            first_outcome_name: None,
            first_exposure_law_digests: Vec::new(),
            first_policy_kind: BTreeMap::new(),
            seq: 0,
        })
    }

    fn hold_checkpoint_lock(&mut self, lock: Arc<File>) {
        self.checkpoint_lock = Some(lock);
    }

    fn record_header_if_first(
        &mut self,
        name: &str,
        exposure_law_digests: &[String],
        policy_kind: &BTreeMap<String, String>,
    ) {
        if self
            .first_outcome_name
            .as_deref()
            .is_none_or(|cur| name < cur)
        {
            self.first_outcome_name = Some(name.to_owned());
            self.first_exposure_law_digests = exposure_law_digests.to_vec();
            self.first_policy_kind = policy_kind.clone();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn register_checkpoint_slice(
        &mut self,
        name: String,
        file: File,
        start: u64,
        len: u64,
        patched_config_json: Option<Vec<u8>>,
        exposure_law_digests: &[String],
        policy_kind: &BTreeMap<String, String>,
    ) {
        self.record_header_if_first(&name, exposure_law_digests, policy_kind);
        self.files.insert(
            name,
            SpillEntry::CheckpointSlice {
                file,
                start,
                len,
                patched_config_json,
            },
        );
    }

    fn spill(&mut self, name: String, report: &MultiWaveRunReport) -> Result<()> {
        self.record_header_if_first(&name, &report.exposure_law_digests, &report.policy_kind);
        let path = self.dir.join(format!("outcome_{}.json", self.seq));
        self.seq += 1;
        let file = File::create(&path).map_err(|e| EngineError::Checkpoint {
            component: name.clone(),
            cause: e.to_string(),
        })?;
        let mut out = BufWriter::with_capacity(256 * 1024, file);
        serde_json::to_writer(&mut out, report).map_err(|e| EngineError::Checkpoint {
            component: name.clone(),
            cause: e.to_string(),
        })?;
        out.flush().map_err(|e| EngineError::Checkpoint {
            component: name.clone(),
            cause: e.to_string(),
        })?;
        self.files.insert(name, SpillEntry::WholeFile(path));
        Ok(())
    }

    fn write_batch_json(
        &self,
        meta: &MultiWaveBatchRunReport,
        writer: &mut impl Write,
    ) -> Result<()> {
        let io_err = |e: io::Error| EngineError::Invalid(e.to_string());
        let json_err = |e: serde_json::Error| EngineError::Invalid(e.to_string());
        write!(writer, "{{\"schema_version\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.schema_version).map_err(json_err)?;
        write!(writer, ",\"report_format_version\":2,\"status\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, meta.status).map_err(json_err)?;
        write!(writer, ",\"engine_version\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.engine_version).map_err(json_err)?;
        write!(writer, ",\"trim\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.trim).map_err(json_err)?;
        write!(writer, ",\"regularisation_status\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.regularisation_status).map_err(json_err)?;
        write!(writer, ",\"regularisation_note\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.regularisation_note).map_err(json_err)?;
        write!(writer, ",\"waves\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.waves).map_err(json_err)?;
        write!(writer, ",\"shared_laws_digest\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.shared_laws_digest).map_err(json_err)?;
        write!(writer, ",\"exposure_law_digests\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.exposure_law_digests).map_err(json_err)?;
        write!(writer, ",\"policy_kind\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.policy_kind).map_err(json_err)?;
        write!(writer, ",\"outcomes\":{{").map_err(io_err)?;
        for (i, (name, entry)) in self.files.iter().enumerate() {
            if i > 0 {
                write!(writer, ",").map_err(io_err)?;
            }
            serde_json::to_writer(&mut *writer, name).map_err(json_err)?;
            write!(writer, ":").map_err(io_err)?;
            match entry {
                SpillEntry::WholeFile(path) => {
                    let mut src = File::open(path).map_err(io_err)?;
                    let expected = src.metadata().map_err(io_err)?.len();
                    copy_exact_buffered(&mut src, writer, expected).map_err(io_err)?;
                }
                SpillEntry::CheckpointSlice {
                    file,
                    start,
                    len,
                    patched_config_json,
                } => {
                    let mut src = file.try_clone().map_err(io_err)?;
                    src.seek(SeekFrom::Start(*start)).map_err(io_err)?;
                    if let Some(new_cfg) = patched_config_json {
                        let head_len = (*len).min(128 * 1024) as usize;
                        let mut head = vec![0u8; head_len];
                        src.read_exact(&mut head).map_err(io_err)?;
                        let patched =
                            replace_config_object_in_prefix(&head, new_cfg).ok_or_else(|| {
                                EngineError::Checkpoint {
                                component: name.clone(),
                                cause:
                                    "could not replace config object in streamed checkpoint header"
                                        .into(),
                            }
                            })?;
                        writer.write_all(&patched).map_err(io_err)?;
                        copy_exact_buffered(&mut src, writer, *len - head_len as u64)
                            .map_err(io_err)?;
                    } else {
                        copy_exact_buffered(&mut src, writer, *len).map_err(io_err)?;
                    }
                }
            }
        }
        write!(writer, "}}").map_err(io_err)?;
        if !meta.failed_outcomes.is_empty() {
            write!(writer, ",\"failed_outcomes\":").map_err(io_err)?;
            serde_json::to_writer(&mut *writer, &meta.failed_outcomes).map_err(json_err)?;
        }
        write!(writer, ",\"batch_timings\":").map_err(io_err)?;
        serde_json::to_writer(&mut *writer, &meta.batch_timings).map_err(json_err)?;
        write!(writer, "}}").map_err(io_err)?;
        writer.flush().map_err(io_err)?;
        Ok(())
    }
}

impl Drop for FullOutcomeSpill {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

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
    _isolate_panics: bool,
    context: &str,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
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
    WorkerFoldPanic {
        outcome: String,
        fold: u16,
    },
    CoordinatorPanicOnReady,
    OutOfOrderFatal {
        outcome: String,
        fold: u16,
    },
    HoldUntilCancelled {
        outcome: String,
        fold: u16,
        entered: Arc<AtomicBool>,
    },
    WaitEnteredThenFatal {
        outcome: String,
        fold: u16,
        entered: Arc<AtomicBool>,
    },
}

#[cfg(test)]
type TestFaults = Arc<Mutex<Vec<TestFault>>>;

#[cfg(test)]
fn take_test_fault(
    faults: Option<&TestFaults>,
    pred: impl Fn(&TestFault) -> bool,
) -> Option<TestFault> {
    let faults = faults?;
    let mut guard = faults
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

    fn save_outcome_checkpoint_streaming(
        &mut self,
        name: &str,
        report: &R,
        digest: &str,
    ) -> Result<Option<SavedOutcomeSlice>> {
        Self::check_digest(&mut self.digest, name, digest)?;
        if let Some(store) = &self.checkpoints {
            let file = OutcomeBinding::filename(name);
            let slice =
                store.save_outcome_streaming(&file, &store.requested[&file], digest, report)?;
            Ok(Some(slice))
        } else {
            Ok(None)
        }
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
        map.serialize_entry("report_format_version", &2u32)?;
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

    pub fn run_with_options(self, options: &PipelineOptions) -> Result<MultiWaveBatchRunReport> {
        #[cfg(test)]
        {
            self.run_with_options_internal(options, None, None)
        }
        #[cfg(not(test))]
        {
            self.run_with_options_internal(options, None)
        }
    }

    /// Execute a multi-wave batch while spilling each completed Full-detail outcome report
    /// to disk immediately on commit, keeping peak memory O(1) in outcome count while
    /// writing byte-for-byte identical JSON to `writer`. Returns `true` if status is partial.
    pub fn run_streaming_to_writer(
        self,
        options: &PipelineOptions,
        writer: &mut impl Write,
    ) -> Result<bool> {
        self.run_streaming_to_writer_in(options, None, writer)
    }

    pub fn run_streaming_to_writer_in(
        self,
        options: &PipelineOptions,
        spill_parent: Option<&Path>,
        writer: &mut impl Write,
    ) -> Result<bool> {
        if !self.config.fitting.report_detail.is_full() {
            let report = self.run_with_options(options)?;
            let partial = report.status == "partial";
            serde_json::to_writer(&mut *writer, &report)
                .map_err(|e| EngineError::Invalid(e.to_string()))?;
            writer
                .flush()
                .map_err(|e| EngineError::Invalid(e.to_string()))?;
            return Ok(partial);
        }
        let parent = spill_parent.or(options.checkpoint_dir.as_deref());
        let mut spill = FullOutcomeSpill::new(parent)?;
        #[cfg(test)]
        let meta = self.run_with_options_internal(options, Some(&mut spill), None)?;
        #[cfg(not(test))]
        let meta = self.run_with_options_internal(options, Some(&mut spill))?;
        spill.write_batch_json(&meta, writer)?;
        Ok(meta.status == "partial")
    }

    fn run_with_options_internal(
        mut self,
        options: &PipelineOptions,
        mut spill: Option<&mut FullOutcomeSpill>,
        #[cfg(test)] test_faults: Option<TestFaults>,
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
        let mut progress = if let Some(sp) = spill.as_deref_mut() {
            let mut digest = String::new();
            let mut timings = base.record_timings.then(BatchTimings::default);
            let mut resumed_names = BTreeSet::new();
            let requested_threads: HashMap<&str, (usize, bool)> = runnable_outcomes
                .iter()
                .zip(&runnable_configs)
                .map(|(spec, cfg)| {
                    (
                        spec.name.as_str(),
                        (cfg.fitting.max_threads, cfg.fitting.record_timings),
                    )
                })
                .collect();
            if let Some(store) = &checkpoints {
                sp.hold_checkpoint_lock(store.lock_handle());
                for file in &store.existing_files {
                    if let Some(meta) = store.verify_outcome_checkpoint_streaming(file)? {
                        let name = &meta.binding.name;
                        let current = store.requested.get(file);
                        if OutcomeBinding::filename(name) != *file
                            || current.is_some_and(|b| b.name != *name)
                        {
                            return Err(EngineError::Checkpoint {
                                component: file.clone(),
                                cause: "outcome name mismatch".into(),
                            });
                        }
                        if ordered_digest(&meta.config.batch_checkpoint_config())
                            != meta.binding.effective_config_digest
                        {
                            return Err(EngineError::Checkpoint {
                                component: file.clone(),
                                cause:
                                    "saved report config differs from its outcome checkpoint binding"
                                        .into(),
                            });
                        }
                        BatchProgress::<MultiWaveRunReport>::check_digest(
                            &mut digest,
                            name,
                            &meta.shared_laws_digest,
                        )?;
                        if current == Some(&meta.binding) {
                            // Untimed reports always serialise `config.max_threads` canonically as 1
                            // (omitted) via `serialize_config_without_untimed_threads`, so the stored
                            // report slice is already byte-identical across any `--threads` change.
                            let patched_cfg = if let Some(&(req_t, rec_t)) =
                                requested_threads.get(name.as_str())
                            {
                                if rec_t && meta.config.fitting.max_threads != req_t {
                                    let mut cfg = meta.config.clone();
                                    cfg.fitting.max_threads = req_t;
                                    Some(serde_json::to_vec(&cfg).map_err(|e| {
                                        EngineError::Checkpoint {
                                            component: file.clone(),
                                            cause: e.to_string(),
                                        }
                                    })?)
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            sp.register_checkpoint_slice(
                                name.clone(),
                                meta.file,
                                meta.report_start,
                                meta.report_len,
                                patched_cfg,
                                &meta.exposure_law_digests,
                                &meta.policy_kind,
                            );
                            resumed_names.insert(name.clone());
                        }
                    } else {
                        let mut saved = store
                            .load::<SavedOutcome<MultiWaveRunReport>>(file)?
                            .ok_or_else(|| EngineError::Checkpoint {
                                component: file.clone(),
                                cause: "outcome checkpoint disappeared".into(),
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
                        if ordered_digest(&saved.report.config.batch_checkpoint_config())
                            != saved.binding.effective_config_digest
                        {
                            return Err(EngineError::Checkpoint {
                                component: file.clone(),
                                cause:
                                    "saved report config differs from its outcome checkpoint binding"
                                        .into(),
                            });
                        }
                        BatchProgress::<MultiWaveRunReport>::check_digest(
                            &mut digest,
                            name,
                            &saved.shared_laws_digest,
                        )?;
                        if current == Some(&saved.binding) {
                            if let Some(&(req_t, rec_t)) = requested_threads.get(name.as_str()) {
                                if !rec_t {
                                    saved.report.config.fitting.max_threads = req_t;
                                }
                            }
                            sp.spill(name.clone(), &saved.report)?;
                            resumed_names.insert(name.clone());
                        }
                    }
                }
                if let Some(t) = &mut timings {
                    t.resumed_outcomes.extend(resumed_names.iter().cloned());
                    t.per_outcome_seconds
                        .extend(resumed_names.iter().map(|name| (name.clone(), 0.0)));
                }
            }
            BatchProgress {
                checkpoints,
                digest,
                outcomes: BTreeMap::new(),
                timings,
            }
        } else {
            BatchProgress::<MultiWaveRunReport>::restore(
                checkpoints,
                base.record_timings,
                |report| report.config.batch_checkpoint_config(),
            )?
        };
        let caches: Vec<_> = (0..base.outer_folds)
            .map(|_| Some(FoldSharedCache::default()))
            .collect();
        let terminal_obs_cache = TerminalObsCache::default();
        let terminal_obs_key = |spec: &MultiWaveBatchOutcomeSpec, config: &MultiWaveRunConfig| {
            let eff_obs = config
                .fitting
                .observation_r3
                .as_deref()
                .unwrap_or(&config.fitting.observation);
            ordered_digest(&(
                &spec.final_mask,
                eff_obs,
                config.fitting.combiner,
                config.fitting.inner_folds,
                config.fitting.root_seed,
            ))
        };
        let mut terminal_obs_counts: HashMap<String, usize> = HashMap::new();
        for (spec, config) in runnable_outcomes.iter().zip(&runnable_configs) {
            *terminal_obs_counts
                .entry(terminal_obs_key(spec, config))
                .or_insert(0) += 1;
        }
        let mut pending = VecDeque::new();
        for (spec, config) in runnable_outcomes.into_iter().zip(runnable_configs) {
            if let Some(sp) = spill.as_deref() {
                if sp.files.contains_key(&spec.name) {
                    continue;
                }
            } else if let Some(mut saved) = progress.outcomes.remove(&spec.name) {
                if !config.fitting.record_timings {
                    saved.config.fitting.max_threads = config.fitting.max_threads;
                }
                progress.outcomes.insert(spec.name, saved);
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
            ) || (!options.continue_on_outcome_error && matches!(cause, EngineError::Panic { .. }))
        };

        let shared_exposure_digest = first.exposure_content_digest();
        // Run Outcome 0 first (using all threads across outer folds + flattened inner folds)
        // to warm FoldSharedCache without single-flight mutex contention; then stream all
        // remaining outcomes through the bounded (outcome, outer_fold) work-stealing pool.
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
            #[cfg(test)]
            if take_test_fault(test_faults.as_ref(), |fault| {
                matches!(fault, TestFault::WorkerFoldPanic { outcome, .. } if outcome == &spec.name)
            })
            .is_some()
            {
                let res = run_maybe_isolated(
                    options.continue_on_outcome_error,
                    &format!("{} serial", spec.name),
                    || -> Result<()> { panic!("injected serial worker fold panic") },
                );
                let cause = res.unwrap_err();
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
                return Err(cause);
            }
            let obs_key = terminal_obs_key(&spec, &config);
            let shared_terminal_obs = terminal_obs_counts.get(&obs_key).copied().unwrap_or(0) > 1;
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
                    shared_terminal_obs,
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
                    if is_fatal(&cause) {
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
            if let Some(sp) = spill.as_deref_mut() {
                let saved_slice =
                    progress.save_outcome_checkpoint_streaming(&spec.name, &report, &digest)?;
                let shared = progress.drain_fold_shared_timings(&caches);
                if let Some(t) = &mut progress.timings {
                    t.per_outcome_seconds
                        .insert(spec.name.clone(), (seconds - shared).max(0.0));
                }
                if let Some(slice) = saved_slice {
                    sp.register_checkpoint_slice(
                        spec.name.clone(),
                        slice.file,
                        slice.report_start,
                        slice.report_len,
                        None,
                        &report.exposure_law_digests,
                        &report.policy_kind,
                    );
                } else {
                    sp.spill(spec.name, &report)?;
                }
            } else {
                progress.complete_fold_caches(spec.name, report, digest, seconds, &caches)?;
            }
        }
        drop(working);

        if !pending.is_empty() {
            struct ActiveOutcome {
                name: String,
                cohort: MultiWaveCohort,
                config: MultiWaveRunConfig,
                law_cohort: Option<LawCohort>,
                final_obs_digest: String,
                shared_terminal_obs: bool,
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
                    saved_slice: Option<SavedOutcomeSlice>,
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
            let window = if spill.is_some() && base.report_detail.keeps_audit() {
                1
            } else {
                (max_threads.div_ceil(outer_folds) + 1)
                    .clamp(2, 8)
                    .min(total_rem)
            };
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
                                                take_test_fault(test_faults.as_ref(), |fault| {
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
                                            if let Some(TestFault::HoldUntilCancelled {
                                                entered,
                                                ..
                                            }) = take_test_fault(test_faults.as_ref(), |fault| {
                                                matches!(
                                                    fault,
                                                    TestFault::HoldUntilCancelled {
                                                        outcome,
                                                        fold,
                                                        ..
                                                    } if outcome == &active.name && *fold == f
                                                )
                                            }) {
                                                entered.store(true, Ordering::Release);
                                                let deadline = Instant::now()
                                                    + std::time::Duration::from_secs(10);
                                                while !cancel.load(Ordering::Acquire)
                                                    && Instant::now() < deadline
                                                {
                                                    std::thread::sleep(
                                                        std::time::Duration::from_millis(2),
                                                    );
                                                }
                                                return Err(EngineError::Cancelled);
                                            }
                                            if let Some(TestFault::WaitEnteredThenFatal {
                                                entered,
                                                ..
                                            }) = take_test_fault(test_faults.as_ref(), |fault| {
                                                matches!(
                                                    fault,
                                                    TestFault::WaitEnteredThenFatal {
                                                        outcome,
                                                        fold,
                                                        ..
                                                    } if outcome == &active.name && *fold == f
                                                )
                                            }) {
                                                let deadline = Instant::now()
                                                    + std::time::Duration::from_secs(5);
                                                while !entered.load(Ordering::Acquire)
                                                    && Instant::now() < deadline
                                                {
                                                    std::thread::sleep(
                                                        std::time::Duration::from_millis(2),
                                                    );
                                                }
                                                return Err(EngineError::Checkpoint {
                                                    component: format!("{} fold {f}", active.name),
                                                    cause: "injected fatal checkpoint error"
                                                        .to_owned(),
                                                });
                                            }
                                            if let Some(TestFault::OutOfOrderFatal { .. }) =
                                                take_test_fault(test_faults.as_ref(), |fault| {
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
                                                    active.shared_terminal_obs,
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
                    cancel.store(true, Ordering::Release);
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
                    let obs_key = terminal_obs_key(&spec, &config);
                    let shared_terminal_obs =
                        terminal_obs_counts.get(&obs_key).copied().unwrap_or(0) > 1;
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
                                shared_terminal_obs,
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
                                saved_slice,
                                seconds,
                            } => {
                                if let Some(sp) = spill.as_deref_mut() {
                                    let shared = progress.drain_fold_shared_timings(&caches);
                                    if let Some(t) = &mut progress.timings {
                                        t.per_outcome_seconds
                                            .insert(name.clone(), (seconds - shared).max(0.0));
                                    }
                                    if let Some(slice) = saved_slice {
                                        sp.register_checkpoint_slice(
                                            name.clone(),
                                            slice.file,
                                            slice.report_start,
                                            slice.report_len,
                                            None,
                                            &report.exposure_law_digests,
                                            &report.policy_kind,
                                        );
                                    } else if let Err(cause) = sp.spill(name, &report) {
                                        cancel.store(true, Ordering::Release);
                                        abort_err = Some(cause);
                                        break 'schedule;
                                    }
                                } else {
                                    progress.commit_fold_caches(name, *report, seconds, &caches);
                                }
                            }
                            OutcomeDone::Failed { name, cause } => {
                                progress.drain_fold_shared_timings(&caches);
                                if is_fatal(&cause) {
                                    cancel.store(true, Ordering::Release);
                                    abort_err = Some(cause);
                                    break 'schedule;
                                }
                                let should_scan_fatal = (matches!(cause, EngineError::Cancelled)
                                    || !options.continue_on_outcome_error)
                                    && cancel.load(Ordering::Acquire);
                                if should_scan_fatal {
                                    let mut st = sync
                                        .0
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    st.aborted = true;
                                    sync.1.notify_all();
                                    while st.active_workers > 0 {
                                        st = sync
                                            .1
                                            .wait(st)
                                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    }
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
                                                if let Some(OutcomeDone::Failed { cause, .. }) =
                                                    slot.take()
                                                {
                                                    abort_err = Some(cause);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if abort_err.is_some() {
                                        break 'schedule;
                                    }
                                    if matches!(cause, EngineError::Cancelled) {
                                        abort_err = Some(cause);
                                        break 'schedule;
                                    }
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
                                    cancel.store(true, Ordering::Release);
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
                    if take_test_fault(test_faults.as_ref(), |f| {
                        matches!(f, TestFault::CoordinatorPanicOnReady)
                    })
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
                                        let save_res = if spill.is_some() {
                                            progress.save_outcome_checkpoint_streaming(
                                                &active.name,
                                                &report,
                                                &digest,
                                            )
                                        } else {
                                            progress
                                                .save_outcome_checkpoint(
                                                    &active.name,
                                                    &report,
                                                    &digest,
                                                )
                                                .map(|()| None)
                                        };
                                        match save_res {
                                            Ok(saved_slice) => OutcomeDone::Completed {
                                                name: active.name.clone(),
                                                report: Box::new(report),
                                                saved_slice,
                                                seconds,
                                            },
                                            Err(cause) => {
                                                if is_fatal(&cause) {
                                                    cancel.store(true, Ordering::Release);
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
                                            cancel.store(true, Ordering::Release);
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
                            Err(cause) => {
                                if matches!(cause, EngineError::Cancelled)
                                    && cancel.load(Ordering::Acquire)
                                {
                                    // Secondary cancellation triggered by a fatal error on
                                    // another outcome; do not record Cancelled as a root failure.
                                    drop(active);
                                    continue 'schedule;
                                }
                                OutcomeDone::Failed {
                                    name: active.name.clone(),
                                    cause,
                                }
                            }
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

                cancel.store(true, Ordering::Release);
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
        let completed_count = spill
            .as_deref()
            .map_or_else(|| progress.outcomes.len(), |sp| sp.files.len());
        if completed_count == 0 {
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
        let (exposure_law_digests, policy_kind) = if let Some(sp) = spill.as_deref() {
            (
                sp.first_exposure_law_digests.clone(),
                sp.first_policy_kind.clone(),
            )
        } else {
            (
                progress
                    .outcomes
                    .values()
                    .next()
                    .map(|r| r.exposure_law_digests.clone())
                    .unwrap_or_default(),
                progress
                    .outcomes
                    .values()
                    .next()
                    .map(|r| r.policy_kind.clone())
                    .unwrap_or_default(),
            )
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
            exposure_law_digests,
            policy_kind,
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

    fn make_faults(faults: Vec<TestFault>) -> Option<TestFaults> {
        Some(Arc::new(Mutex::new(faults)))
    }

    #[test]
    fn task_role_classifiers_cover_two_wave_and_multi_wave_names() {
        assert!(crate::ensemble::is_exposure_task("outer/0/g1"));
        assert!(crate::ensemble::is_exposure_task("outer/3/g2"));
        assert!(crate::ensemble::is_exposure_task("outer/0/g/1"));
        assert!(crate::ensemble::is_exposure_task("outer/0/m1/inner/2/g/3"));
        assert!(!crate::ensemble::is_exposure_task("outer/0/q1"));
        assert!(!crate::ensemble::is_exposure_task("outer/0/q/2"));
        assert!(!crate::ensemble::is_exposure_task("outer/0/m2"));
        assert!(!crate::ensemble::is_exposure_task("outer/0/m1/shift"));
        assert!(!crate::ensemble::is_exposure_task("outer/0/g"));

        assert!(is_batch_shared_task("outer/0/g1", 2));
        assert!(is_batch_shared_task("outer/0/g/2", 3));
        assert!(is_batch_shared_task("outer/0/q1", 2));
        assert!(is_batch_shared_task("outer/0/q/1", 3));
        assert!(!is_batch_shared_task("outer/0/q/3", 3));
        assert!(!is_batch_shared_task("outer/0/m2", 2));
        assert!(!is_batch_shared_task("outer/0/m1/natural", 2));
    }

    #[test]
    fn shared_caches_and_law_store_convert_real_unwinds_to_shared_law_panic() {
        use crate::pipeline::{FoldSharedCache, TerminalObsCache};

        let fold_cache = FoldSharedCache::default();
        let err = fold_cache
            .get_or_fit(
                "outer/0/g/1",
                false,
                "part_digest_1",
                "spec_digest_1".into(),
                ReportDetail::Eif,
                None,
                || panic!("real fold cache unwind"),
            )
            .err()
            .expect("expected error from FoldSharedCache unwind");
        assert!(
            matches!(err, EngineError::SharedLaw(ref inner) if matches!(**inner, EngineError::Panic { .. })),
            "expected SharedLaw(Panic) from FoldSharedCache, got {err:?}"
        );
        assert_eq!(fold_cache.inflight_len(), 0);

        let term_cache = TerminalObsCache::default();
        let err = term_cache
            .get_or_fit(
                "mask_digest_1",
                "outer/0/q/3",
                false,
                "part_digest_1",
                "spec_digest_1".into(),
                ReportDetail::Eif,
                true,
                None,
                || panic!("real terminal obs cache unwind"),
            )
            .err()
            .expect("expected error from shared TerminalObsCache unwind");
        assert!(
            matches!(err, EngineError::SharedLaw(ref inner) if matches!(**inner, EngineError::Panic { .. })),
            "expected SharedLaw(Panic) from shared TerminalObsCache, got {err:?}"
        );
        let err_local = term_cache
            .get_or_fit(
                "mask_digest_unique",
                "outer/0/q/3",
                false,
                "part_digest_1",
                "spec_digest_1".into(),
                ReportDetail::Eif,
                false,
                None,
                || panic!("local terminal obs cache unwind"),
            )
            .err()
            .expect("expected error from local TerminalObsCache unwind");
        assert!(
            matches!(err_local, EngineError::Panic { .. }),
            "expected local Panic from unshared TerminalObsCache, got {err_local:?}"
        );
        assert_eq!(term_cache.inflight_len(), 0);
    }

    #[test]
    fn scheduler_fault_injection_matrix() {
        let isolated = PipelineOptions {
            continue_on_outcome_error: true,
            ..Default::default()
        };
        let fail_fast = PipelineOptions {
            continue_on_outcome_error: false,
            ..Default::default()
        };

        // 1. Worker fold panic across {continue, fail-fast} x {1, 4, 16} threads.
        for threads in [1usize, 4usize, 16usize] {
            let report = synthetic_multi_outcome_batch(4, threads)
                .run_with_options_internal(
                    &isolated,
                    None,
                    make_faults(vec![TestFault::WorkerFoldPanic {
                        outcome: "y_1".into(),
                        fold: 0,
                    }]),
                )
                .unwrap();
            assert_eq!(report.status, "partial");
            assert_eq!(report.failed_outcomes["y_1"].stage, "panic");
            assert!(report.outcomes.contains_key("y_0"));
            assert!(report.outcomes.contains_key("y_2"));
            assert!(report.outcomes.contains_key("y_3"));

            let err = synthetic_multi_outcome_batch(4, threads)
                .run_with_options_internal(
                    &fail_fast,
                    None,
                    make_faults(vec![TestFault::WorkerFoldPanic {
                        outcome: "y_1".into(),
                        fold: 0,
                    }]),
                )
                .unwrap_err();
            assert!(
                matches!(err, EngineError::Panic { .. }),
                "fail-fast worker panic must return structured EngineError::Panic at {threads} threads, got {err:?}"
            );
        }

        // 2. Fail-fast cancellation precedence: earlier streaming outcome y_1 is held open until
        //    later outcome y_2 triggers a fatal Checkpoint error and sets cancel.
        //    y_1 returns Cancelled FIRST, yet the batch MUST surface Checkpoint, never Cancelled.
        for (label, opts) in [("fail_fast", &fail_fast), ("continue", &isolated)] {
            for threads in [4usize, 16usize] {
                let entered = Arc::new(AtomicBool::new(false));
                let err = synthetic_multi_outcome_batch(4, threads)
                    .run_with_options_internal(
                        opts,
                        None,
                        make_faults(vec![
                            TestFault::HoldUntilCancelled {
                                outcome: "y_1".into(),
                                fold: 0,
                                entered: Arc::clone(&entered),
                            },
                            TestFault::WaitEnteredThenFatal {
                                outcome: "y_2".into(),
                                fold: 0,
                                entered: Arc::clone(&entered),
                            },
                        ]),
                    )
                    .unwrap_err();
                assert!(
                    matches!(err, EngineError::Checkpoint { .. }),
                    "{label} at {threads} threads must surface Checkpoint over Cancelled, got {err:?}"
                );
            }
        }

        // 3. Coordinator unwind triggers CoordinatorGuard so workers exit cleanly with zero deadlock.
        for threads in [4usize, 16usize] {
            let panicked = catch_unwind(AssertUnwindSafe(|| {
                let _ = synthetic_multi_outcome_batch(4, threads).run_with_options_internal(
                    &isolated,
                    None,
                    make_faults(vec![TestFault::CoordinatorPanicOnReady]),
                );
            }));
            assert!(panicked.is_err());
        }

        // 4. Out-of-order fatal Checkpoint error stops the batch in both modes.
        for opts in [&isolated, &fail_fast] {
            for threads in [4usize, 16usize] {
                let err = synthetic_multi_outcome_batch(4, threads)
                    .run_with_options_internal(
                        opts,
                        None,
                        make_faults(vec![TestFault::OutOfOrderFatal {
                            outcome: "y_2".into(),
                            fold: 1,
                        }]),
                    )
                    .unwrap_err();
                assert!(
                    matches!(err, EngineError::Checkpoint { .. }),
                    "expected fatal Checkpoint at {threads} threads, got {err:?}"
                );
            }
        }

        // 5. Mixed endpoint fold panic + fatal Checkpoint error: fatal Checkpoint ALWAYS wins.
        for threads in [4usize, 16usize] {
            let err = synthetic_multi_outcome_batch(4, threads)
                .run_with_options_internal(
                    &isolated,
                    None,
                    make_faults(vec![
                        TestFault::WorkerFoldPanic {
                            outcome: "y_1".into(),
                            fold: 0,
                        },
                        TestFault::OutOfOrderFatal {
                            outcome: "y_1".into(),
                            fold: 1,
                        },
                    ]),
                )
                .unwrap_err();
            assert!(
                matches!(err, EngineError::Checkpoint { .. }),
                "fatal Checkpoint must beat endpoint panic at {threads} threads, got {err:?}"
            );
        }
    }

    #[test]
    fn full_detail_streaming_writer_matches_in_memory_serialization_byte_for_byte() {
        let mut batch_mem = synthetic_multi_outcome_batch(3, 4);
        batch_mem.config.fitting.report_detail = ReportDetail::Full;
        let mut batch_stream = synthetic_multi_outcome_batch(3, 4);
        batch_stream.config.fitting.report_detail = ReportDetail::Full;

        let report = batch_mem
            .run_with_options(&PipelineOptions::default())
            .unwrap();
        let mem_bytes = serde_json::to_vec(&report).unwrap();

        let mut stream_bytes = Vec::new();
        let partial = batch_stream
            .run_streaming_to_writer(&PipelineOptions::default(), &mut stream_bytes)
            .unwrap();
        assert!(!partial);
        assert_eq!(mem_bytes, stream_bytes);

        // Verify streaming Full checkpoint resume (including 100% completed resume and
        // partial-completion resume) reproduces the exact same JSON bytes with O(1) memory.
        let cp_dir = std::env::temp_dir().join(format!(
            "margot_full_resume_parity_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let opts = PipelineOptions {
            checkpoint_dir: Some(cp_dir.clone()),
            ..Default::default()
        };
        let mut batch_cold = synthetic_multi_outcome_batch(3, 4);
        batch_cold.config.fitting.report_detail = ReportDetail::Full;
        let mut cold_bytes = Vec::new();
        assert!(!batch_cold
            .run_streaming_to_writer_in(&opts, Some(&cp_dir), &mut cold_bytes)
            .unwrap());
        assert_eq!(mem_bytes, cold_bytes);

        // 100% completed checkpoint resume must match byte-for-byte — including when
        // resuming with a different `--threads` count (4 -> 1 and 4 -> 2) with O(1) RAM!
        for resume_threads in [4usize, 1, 2] {
            let mut batch_res_all = synthetic_multi_outcome_batch(3, resume_threads);
            batch_res_all.config.fitting.report_detail = ReportDetail::Full;
            let mut res_all_bytes = Vec::new();
            assert!(!batch_res_all
                .run_streaming_to_writer_in(&opts, Some(&cp_dir), &mut res_all_bytes)
                .unwrap());
            assert_eq!(mem_bytes, res_all_bytes);
        }

        // Delete one outcome checkpoint and resume partially -> still byte-identical.
        let victim = cp_dir.join(OutcomeBinding::filename("y_1"));
        assert!(victim.exists());
        fs::remove_file(&victim).unwrap();
        let mut batch_res_part = synthetic_multi_outcome_batch(3, 4);
        batch_res_part.config.fitting.report_detail = ReportDetail::Full;
        let mut res_part_bytes = Vec::new();
        assert!(!batch_res_part
            .run_streaming_to_writer_in(&opts, Some(&cp_dir), &mut res_part_bytes)
            .unwrap());
        assert_eq!(mem_bytes, res_part_bytes);

        // Verify EIF fallback via run_streaming_to_writer matches in-memory deduplicated bytes.
        let batch_eif_mem = synthetic_multi_outcome_batch(3, 4);
        let batch_eif_stream = synthetic_multi_outcome_batch(3, 4);
        let eif_mem_bytes = serde_json::to_vec(
            &batch_eif_mem
                .run_with_options(&PipelineOptions::default())
                .unwrap(),
        )
        .unwrap();
        let mut eif_stream_bytes = Vec::new();
        assert!(!batch_eif_stream
            .run_streaming_to_writer(&PipelineOptions::default(), &mut eif_stream_bytes)
            .unwrap());
        assert_eq!(eif_mem_bytes, eif_stream_bytes);

        let _ = fs::remove_dir_all(&cp_dir);
    }

    #[test]
    fn equal_final_mask_with_distinct_terminal_obs_library_isolates_panic() {
        let mut batch = synthetic_multi_outcome_batch(2, 4);
        // Both outcomes already share identical `final_mask`; give outcome 0 a distinct
        // `observation_final` library so their effective terminal-observation keys differ.
        batch.outcomes[0].observation_final = Some(vec![
            Candidate {
                algorithm: crate::ensemble::Algorithm::Mean,
                controls: margot_learners::Controls::default(),
                penalty_grid: None,
            },
            Candidate {
                algorithm: crate::ensemble::Algorithm::Logistic,
                controls: margot_learners::Controls::default(),
                penalty_grid: None,
            },
        ]);
        let isolated = PipelineOptions {
            continue_on_outcome_error: true,
            ..Default::default()
        };
        let report = batch
            .run_with_options_internal(
                &isolated,
                None,
                make_faults(vec![TestFault::WorkerFoldPanic {
                    outcome: "y_0".into(),
                    fold: 0,
                }]),
            )
            .expect("distinct terminal-obs library panic must isolate to y_0");
        assert_eq!(report.status, "partial");
        assert!(report.failed_outcomes.contains_key("y_0"));
        assert!(
            report.outcomes.contains_key("y_1"),
            "y_1 must still complete when y_0 has a distinct terminal-observation library"
        );
    }
}
