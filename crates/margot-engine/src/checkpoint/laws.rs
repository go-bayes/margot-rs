//! Content-addressed predictions for the indexed pipeline and the exposure audit.
use super::{
    exclude_manifest, failure, lock_directory, BatchEnvelope, BATCH_MANIFEST,
    BATCH_MANIFEST_BINDING, BUILD_STAMP,
};
use crate::ensemble::{EnsembleSpec, LearningRecord};
use crate::pipeline::{LawFit, LawPredictions};
use crate::report_export::{save_private_json, sync_directory};
use crate::{ReportDetail, Result};
use margot_core::{
    encoding::{ordered_digest, ordered_sequence},
    OutcomeKind,
};
use margot_data::{
    check_probabilities, ExposureCohort, MultiWaveCohort, MultiWaveRole, PredictionView, Role,
};
use margot_learners::ResponseKind;
use serde::{Deserialize, Serialize};
use serde_json::{value::RawValue, Value};
use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::{ErrorKind, Read},
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

const LAW_STORE_SCHEMA: u32 = 2;
const LAW_DIRECTORY: &str = "laws";

#[derive(Default)]
struct LawRecoveryCounters {
    shared: AtomicUsize,
    terminal_observation: AtomicUsize,
    terminal_outcome: AtomicUsize,
}

impl LawRecoveryCounters {
    fn record(&self, role: MultiWaveRole, waves: usize) {
        match role {
            Role::Outcome(_) => {
                self.terminal_outcome.fetch_add(1, Ordering::Relaxed);
            }
            Role::Observation(t) if t + 1 == waves => {
                self.terminal_observation.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.shared.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn snapshot(&self) -> LawRecovery {
        LawRecovery {
            recovered_shared_laws: self.shared.load(Ordering::Relaxed),
            recovered_terminal_observation_laws: self.terminal_observation.load(Ordering::Relaxed),
            recovered_terminal_outcome_laws: self.terminal_outcome.load(Ordering::Relaxed),
        }
    }
}

pub(crate) struct LawStore {
    dir: PathBuf,
    _lock: Arc<fs::File>,
    disk_recoveries: LawRecoveryCounters,
    inflight: Mutex<HashMap<String, Arc<Mutex<()>>>>,
}

pub(crate) struct LawCohort {
    exposure: String,
    waves: usize,
    domain_width: usize,
    terminal: Option<TerminalBindings>,
}

struct TerminalBindings {
    observation: String,
    response: String,
    outcome_kind: OutcomeKind,
}

impl LawCohort {
    pub(crate) fn estimation(cohort: &MultiWaveCohort, outcome_kind: OutcomeKind) -> Self {
        Self {
            exposure: cohort.exposure_content_digest(),
            waves: cohort.occasions(),
            domain_width: cohort.exposure_domain().len(),
            terminal: Some(TerminalBindings {
                observation: cohort.final_observation_digest(),
                response: cohort.terminal_response_digest(),
                outcome_kind,
            }),
        }
    }

    pub(crate) fn into_exposure_digest(self) -> String {
        self.exposure
    }

    pub(crate) fn positivity(cohort: &ExposureCohort) -> Self {
        Self {
            exposure: cohort.content_digest(),
            waves: cohort.occasions(),
            domain_width: cohort.exposure_domain().len(),
            terminal: None,
        }
    }
}

pub(crate) struct LawRequest<'a, 'data> {
    pub(crate) role: MultiWaveRole,
    pub(crate) task: &'a str,
    pub(crate) spec: EnsembleSpec<'a>,
    pub(crate) partition_digest: &'a str,
    pub(crate) views: [Option<PredictionView<'data>>; 2],
}

#[derive(Serialize)]
enum Binding<'a> {
    Exposure,
    Observation,
    TerminalObservation(&'a str),
    TerminalOutcome(&'a str, OutcomeKind),
}

impl LawRequest<'_, '_> {
    fn identity(&self, cohort: &LawCohort) -> Result<(String, usize)> {
        let (occasion, binding, width) = match self.role {
            Role::Exposure(t) if t < cohort.waves => (t, Binding::Exposure, cohort.domain_width),
            Role::Observation(t) if t < cohort.waves - 1 => (t, Binding::Observation, 1),
            Role::Observation(t) if t == cohort.waves - 1 => {
                let terminal = cohort.terminal.as_ref().ok_or_else(|| {
                    failure(
                        self.task,
                        "terminal observation requires an outcome mask binding",
                    )
                })?;
                (t, Binding::TerminalObservation(&terminal.observation), 1)
            }
            Role::Outcome(t) if t == cohort.waves - 1 => {
                let terminal = cohort.terminal.as_ref().ok_or_else(|| {
                    failure(
                        self.task,
                        "terminal regression requires an outcome response binding",
                    )
                })?;
                (
                    t,
                    Binding::TerminalOutcome(&terminal.response, terminal.outcome_kind),
                    cohort.domain_width,
                )
            }
            _ => {
                return Err(failure(
                    self.task,
                    "unsupported checkpoint law role or occasion",
                ))
            }
        };
        let digest = ordered_digest(&(
            LAW_STORE_SCHEMA,
            BUILD_STAMP,
            env!("CARGO_PKG_VERSION"),
            &cohort.exposure,
            binding,
            occasion,
            self.task,
            self.views[0].is_some(),
            self.partition_digest,
            ordered_digest(&self.spec),
        ));
        Ok((digest, width))
    }

    fn verify(&self, name: &str, width: usize, fit: &LawFit) -> Result<()> {
        if fit.record.task != self.task || fit.record.skipped_identity_exposure_law.is_some() {
            return Err(failure(name, "learning record differs from the law task"));
        }
        for (view, predictions) in self.views.iter().zip(fit.predictions.iter()) {
            let Some(view) = view else {
                if !predictions.values.is_empty() || !predictions.row_digest.is_empty() {
                    return Err(failure(name, "unexpected prediction side"));
                }
                continue;
            };
            if predictions.row_digest != ordered_digest(&ordered_sequence(view.row_ids()))
                || view.len().checked_mul(width) != Some(predictions.values.len())
            {
                return Err(failure(name, "prediction count or row coverage mismatch"));
            }
            let values = &predictions.values;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(failure(name, "non-finite law prediction"));
            }
            match self.spec.kind {
                ResponseKind::Categorical(_) => {
                    for row in values.chunks_exact(width) {
                        check_probabilities(row).map_err(|e| failure(name, e))?;
                    }
                }
                ResponseKind::Binary if values.iter().any(|v| !(0.0..=1.0).contains(v)) => {
                    return Err(failure(name, "binary prediction outside [0, 1]"));
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn predict(
        &self,
        record: LearningRecord,
        mut predict: impl FnMut(&PredictionView<'_>) -> Result<Vec<f64>>,
    ) -> Result<LawFit> {
        let mut predictions: [LawPredictions; 2] = Default::default();
        for (view, predictions) in self.views.iter().zip(&mut predictions) {
            if let Some(view) = view {
                predictions.row_digest = ordered_digest(&ordered_sequence(view.row_ids()));
                predictions.values = predict(view)?;
            }
        }
        Ok(LawFit {
            record: Arc::new(record),
            predictions: Arc::new(predictions),
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LawEnvelope<T> {
    key_digest: String,
    report_detail: ReportDetail,
    checksum: String,
    payload: T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LawPayload {
    record: LearningRecord,
    predictions: [LawPredictions; 2],
}

fn read_file(path: &Path, name: &str) -> Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(failure(name, e)),
        Ok(m) if !m.is_file() => return Err(failure(name, "expected a regular checkpoint file")),
        Ok(_) => {}
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(super::nofollow_flag()?);
    }
    let mut file = options.open(path).map_err(|e| failure(name, e))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|e| failure(name, e))?;
    Ok(Some(bytes))
}

/// Canonicalise a path by resolving `.` and `..` components and canonicalising every existing prefix.
pub(crate) fn canonical_dir_path(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| failure("law_store", e))?
            .join(path)
    };
    let mut resolved = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            Component::RootDir => resolved.push(comp.as_os_str()),
            Component::CurDir => continue,
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(part) => resolved.push(part),
        }
        if !resolved.as_os_str().is_empty() {
            match fs::symlink_metadata(&resolved) {
                Ok(_) => {
                    resolved = fs::canonicalize(&resolved).map_err(|e| failure("law_store", e))?;
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(failure("law_store", e)),
            }
        }
    }
    Ok(resolved)
}

/// Check whether a checkpoint directory and a law-store directory are identical (`Ok(true)`),
/// distinct (`Ok(false)`), or illegally nested (`Err`).
pub(crate) fn check_batch_dir_relation(cp: &Path, ls: &Path) -> Result<bool> {
    let cp_canon = canonical_dir_path(cp)?;
    let ls_canon = canonical_dir_path(ls)?;
    if cp_canon == ls_canon {
        Ok(true)
    } else if cp_canon.starts_with(&ls_canon) || ls_canon.starts_with(&cp_canon) {
        Err(crate::EngineError::Invalid(
            "--law-store-dir and --checkpoint-dir must not nest inside each other".into(),
        ))
    } else {
        Ok(false)
    }
}

/// Resolve a single-run or positivity law store directory from optional checkpoint and law-store flags.
pub(crate) fn resolve_single_law_store_dir<'a>(
    checkpoint_dir: Option<&'a Path>,
    law_store_dir: Option<&'a Path>,
) -> Result<Option<&'a Path>> {
    match (checkpoint_dir, law_store_dir) {
        (None, None) => Ok(None),
        (Some(dir), None) | (None, Some(dir)) => Ok(Some(dir)),
        (Some(cp), Some(ls)) => {
            if canonical_dir_path(cp)? == canonical_dir_path(ls)? {
                Ok(Some(cp))
            } else {
                Err(crate::EngineError::Invalid(
                    "supply either --checkpoint-dir or --law-store-dir (or the same path), not two distinct directories"
                        .into(),
                ))
            }
        }
    }
}

impl LawStore {
    pub(crate) fn open(root: &Path) -> Result<Self> {
        let lock = Arc::new(lock_directory(root)?);
        exclude_manifest(
            root,
            "manifest.json",
            "legacy checkpoints require a separate directory",
        )?;
        let name = BATCH_MANIFEST;
        if let Some(bytes) = read_file(&root.join(name), name)? {
            let envelope: BatchEnvelope<&RawValue> =
                serde_json::from_slice(&bytes).map_err(|e| failure(name, e))?;
            if ordered_digest(&(BATCH_MANIFEST_BINDING, name, envelope.payload))
                != envelope.checksum
            {
                return Err(failure(name, "batch manifest checksum mismatch"));
            }
            let manifest: Value =
                serde_json::from_str(envelope.payload.get()).map_err(|e| failure(name, e))?;
            if manifest["schema_version"].as_u64() != Some(2) {
                return Err(failure(
                    name,
                    "legacy batch checkpoints require a separate directory",
                ));
            }
        }
        Self::under_lock(root, lock)
    }

    pub(super) fn under_lock(root: &Path, lock: Arc<fs::File>) -> Result<Self> {
        let dir = root.join(LAW_DIRECTORY);
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&dir) {
            Ok(()) => sync_directory(root).map_err(|e| failure(LAW_DIRECTORY, e))?,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                if !fs::symlink_metadata(&dir)
                    .map_err(|e| failure(LAW_DIRECTORY, e))?
                    .is_dir()
                {
                    return Err(failure(LAW_DIRECTORY, "expected a checkpoint subdirectory"));
                }
            }
            Err(e) => return Err(failure(LAW_DIRECTORY, e)),
        }
        Ok(Self {
            dir,
            _lock: lock,
            disk_recoveries: LawRecoveryCounters::default(),
            inflight: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn recovery_snapshot(&self) -> LawRecovery {
        self.disk_recoveries.snapshot()
    }

    pub(crate) fn get_or_fit(
        &self,
        cohort: &LawCohort,
        request: &LawRequest<'_, '_>,
        detail: ReportDetail,
        fit: impl FnOnce() -> Result<LawFit>,
    ) -> Result<(LawFit, bool)> {
        let target_detail = detail.law_detail();
        let (key, width) = request.identity(cohort)?;
        let key_lock = {
            let mut guard = self
                .inflight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.entry(key.clone()).or_default().clone()
        };
        let _single_flight = key_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let name = format!("law_{key}.json");
        let path = self.dir.join(&name);
        if let Some(bytes) = read_file(&path, &name)? {
            let stored: LawEnvelope<&RawValue> =
                serde_json::from_slice(&bytes).map_err(|e| failure(&name, e))?;
            if stored.key_digest != key
                || stored.checksum != ordered_digest(&(&key, stored.report_detail, stored.payload))
            {
                return Err(failure(&name, "law key or checksum mismatch"));
            }
            let saved: LawPayload =
                serde_json::from_str(stored.payload.get()).map_err(|e| failure(&name, e))?;
            let mut saved = LawFit {
                record: Arc::new(saved.record),
                predictions: Arc::new(saved.predictions),
            };
            request.verify(&name, width, &saved)?;
            if stored.report_detail.keeps_audit() || !target_detail.keeps_audit() {
                if stored.report_detail.keeps_audit() && !target_detail.keeps_audit() {
                    saved.project_compact();
                }
                self.disk_recoveries.record(request.role, cohort.waves);
                return Ok((saved, true));
            }
        }
        let fit = fit()?;
        request.verify(&name, width, &fit).map_err(|err| {
            crate::EngineError::Invalid(format!("freshly fitted law failed validation: {err}"))
        })?;
        #[derive(Serialize)]
        struct Payload<'a> {
            record: &'a LearningRecord,
            predictions: &'a [LawPredictions; 2],
        }
        let payload = Payload {
            record: &fit.record,
            predictions: &fit.predictions,
        };
        let checksum = ordered_digest(&(&key, target_detail, &payload));
        save_private_json(
            &path,
            true,
            &LawEnvelope {
                key_digest: key,
                report_detail: target_detail,
                checksum,
                payload,
            },
        )
        .map_err(|e| failure(&name, e))?;
        Ok((fit, false))
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct LawRecovery {
    pub recovered_shared_laws: usize,
    pub recovered_terminal_observation_laws: usize,
    pub recovered_terminal_outcome_laws: usize,
}

impl LawRecovery {
    pub(crate) fn record(&mut self, role: MultiWaveRole, waves: usize) {
        match role {
            Role::Outcome(_) => self.recovered_terminal_outcome_laws += 1,
            Role::Observation(t) if t + 1 == waves => self.recovered_terminal_observation_laws += 1,
            _ => self.recovered_shared_laws += 1,
        }
    }

    pub(crate) fn accumulate(&mut self, other: &Self) {
        self.recovered_shared_laws += other.recovered_shared_laws;
        self.recovered_terminal_observation_laws += other.recovered_terminal_observation_laws;
        self.recovered_terminal_outcome_laws += other.recovered_terminal_outcome_laws;
    }
}
