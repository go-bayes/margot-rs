//! Content-addressed predictions for the indexed pipeline and the exposure audit.
use super::{
    exclude_manifest, failure, lock_directory, BatchEnvelope, BATCH_MANIFEST,
    BATCH_MANIFEST_BINDING, BUILD_STAMP,
};
use crate::ensemble::{EnsembleSpec, LearningRecord};
use crate::multi_wave::{read_learning_row_with_detail, CompactLearningRecordView};
use crate::pipeline::{LawFit, LawPredictions};
use crate::report_export::{save_private_bytes, sync_directory};
use crate::{ReportDetail, Result};
use margot_core::{
    encoding::{ordered_digest, ordered_sequence, sha256_bytes},
    OutcomeKind,
};
use margot_data::{
    check_probabilities, ExposureCohort, MultiWaveCohort, MultiWaveRole, PredictionView, Role,
};
use margot_learners::ResponseKind;
use serde::{Deserialize, Serialize};
use serde_json::{value::RawValue, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::{ErrorKind, Read},
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Component, Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

const LAW_STORE_SCHEMA: u32 = 3;
const LAW_ROOT_DIRECTORY: &str = "laws";
const LAW_VERSION_DIRECTORY: &str = "v3";
const LAW_BINARY_MAGIC: [u8; 4] = *b"MGLW";
const LAW_BINARY_VERSION: u32 = 1;
const LAW_BINARY_HEADER_LEN: usize = 44;
const MAX_LAW_META_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
struct LawRecoveryCounters {
    shared: AtomicUsize,
    terminal_observation: AtomicUsize,
    terminal_outcome: AtomicUsize,
    natural_stage_one: AtomicUsize,
}

impl LawRecoveryCounters {
    fn record(&self, role: MultiWaveRole, waves: usize) {
        match role {
            Role::Outcome(t) if t + 1 == waves => {
                self.terminal_outcome.fetch_add(1, Ordering::Relaxed);
            }
            Role::Outcome(_) => {
                self.natural_stage_one.fetch_add(1, Ordering::Relaxed);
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
            recovered_natural_stage_one_laws: self.natural_stage_one.load(Ordering::Relaxed),
        }
    }
}

pub(crate) struct LawStore {
    dir: PathBuf,
    _lock: Arc<fs::File>,
    disk_recoveries: LawRecoveryCounters,
    inflight: Mutex<HashMap<String, Arc<Mutex<()>>>>,
}

#[derive(Clone)]
pub(crate) struct LawCohort {
    exposure: String,
    waves: usize,
    domain_width: usize,
    terminal: Option<TerminalBindings>,
}

#[derive(Clone)]
struct TerminalBindings {
    observation: String,
    response: String,
    outcome_kind: OutcomeKind,
}

impl LawCohort {
    pub(crate) fn estimation(cohort: &MultiWaveCohort, outcome_kind: OutcomeKind) -> Self {
        Self::estimation_with_exposure(cohort, outcome_kind, cohort.exposure_content_digest())
    }

    pub(crate) fn estimation_with_exposure(
        cohort: &MultiWaveCohort,
        outcome_kind: OutcomeKind,
        exposure: String,
    ) -> Self {
        Self {
            exposure,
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
    pub(crate) context_digest: Option<&'a str>,
    pub(crate) views: [Option<PredictionView<'data>>; 2],
}

#[derive(Serialize)]
enum Binding<'a> {
    Exposure,
    Observation,
    TerminalObservation(&'a str),
    TerminalOutcome(&'a str, OutcomeKind),
    NaturalStageOne(&'a str, OutcomeKind, &'a str),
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
            Role::Outcome(t) if t + 1 < cohort.waves => {
                let terminal = cohort.terminal.as_ref().ok_or_else(|| {
                    failure(
                        self.task,
                        "stage-one regression requires an outcome response binding",
                    )
                })?;
                let ctx = self.context_digest.ok_or_else(|| {
                    failure(
                        self.task,
                        "natural stage-one law requires a target context digest",
                    )
                })?;
                (
                    t,
                    Binding::NaturalStageOne(&terminal.response, terminal.outcome_kind, ctx),
                    1,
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

#[derive(Serialize)]
struct BinaryLawMetaWrite<'a, R: Serialize> {
    key_digest: &'a str,
    report_detail: ReportDetail,
    row_digests: [&'a str; 2],
    record: R,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BinaryLawMetaRead {
    key_digest: String,
    report_detail: ReportDetail,
    row_digests: [String; 2],
    record: Box<RawValue>,
}

fn encode_binary_law(key: &str, detail: ReportDetail, fit: &LawFit, name: &str) -> Result<Vec<u8>> {
    let row_digests = [
        fit.predictions[0].row_digest.as_str(),
        fit.predictions[1].row_digest.as_str(),
    ];
    let meta_bytes = if detail.keeps_audit() {
        serde_json::to_vec(&BinaryLawMetaWrite {
            key_digest: key,
            report_detail: detail,
            row_digests,
            record: &*fit.record,
        })
    } else {
        serde_json::to_vec(&BinaryLawMetaWrite {
            key_digest: key,
            report_detail: detail,
            row_digests,
            record: CompactLearningRecordView(&fit.record),
        })
    }
    .map_err(|e| failure(name, e))?;
    let meta_len = u32::try_from(meta_bytes.len())
        .map_err(|_| failure(name, "law metadata exceeds binary frame limit"))?;
    let v0 = &fit.predictions[0].values;
    let v1 = &fit.predictions[1].values;
    let payload_bytes = (v0.len() + v1.len())
        .checked_mul(8)
        .and_then(|b| b.checked_add(16))
        .and_then(|b| b.checked_add(meta_bytes.len()))
        .and_then(|b| b.checked_add(LAW_BINARY_HEADER_LEN))
        .ok_or_else(|| failure(name, "law binary frame size overflow"))?;
    let mut buf = Vec::with_capacity(payload_bytes);
    buf.extend_from_slice(&LAW_BINARY_MAGIC);
    buf.extend_from_slice(&LAW_BINARY_VERSION.to_le_bytes());
    buf.extend_from_slice(&[0u8; 32]); // SHA-256 placeholder
    buf.extend_from_slice(&meta_len.to_le_bytes());
    buf.extend_from_slice(&meta_bytes);
    buf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
    for &v in v0 {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(v1.len() as u64).to_le_bytes());
    for &v in v1 {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let checksum = sha256_bytes(&buf[40..]);
    buf[8..40].copy_from_slice(&checksum);
    Ok(buf)
}

fn read_binary_law_stream(
    path: &Path,
    expected_key: &str,
    max_value_count: usize,
    name: &str,
) -> Result<Option<(ReportDetail, LawFit)>> {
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
    let file_len = file.metadata().map_err(|e| failure(name, e))?.len();
    if file_len < LAW_BINARY_HEADER_LEN as u64 {
        return Err(failure(name, "truncated binary law header"));
    }
    let max_file_bytes = (LAW_BINARY_HEADER_LEN as u64)
        .saturating_add(MAX_LAW_META_BYTES as u64)
        .saturating_add(16)
        .saturating_add((max_value_count as u64).saturating_mul(8));
    if file_len > max_file_bytes {
        return Err(failure(name, "binary law file exceeds expected size bound"));
    }
    let mut header = [0u8; LAW_BINARY_HEADER_LEN];
    file.read_exact(&mut header).map_err(|e| {
        if e.kind() == ErrorKind::UnexpectedEof {
            failure(name, "truncated binary law header")
        } else {
            failure(name, e)
        }
    })?;
    if header[0..4] != LAW_BINARY_MAGIC {
        return Err(failure(name, "invalid binary law magic"));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != LAW_BINARY_VERSION {
        return Err(failure(name, "unsupported binary law format version"));
    }
    let expected_hash = &header[8..40];
    let meta_len = u32::from_le_bytes(header[40..44].try_into().unwrap()) as usize;
    if meta_len > MAX_LAW_META_BYTES {
        return Err(failure(name, "corrupt law metadata length"));
    }
    let min_end = (LAW_BINARY_HEADER_LEN as u64)
        .checked_add(meta_len as u64)
        .and_then(|v| v.checked_add(16))
        .ok_or_else(|| failure(name, "corrupt law metadata length"))?;
    if min_end > file_len {
        return Err(failure(name, "truncated binary law metadata"));
    }

    let mut hasher = Sha256::new();
    hasher.update(&header[40..44]);

    let mut meta_bytes = vec![0u8; meta_len];
    file.read_exact(&mut meta_bytes).map_err(|e| {
        if e.kind() == ErrorKind::UnexpectedEof {
            failure(name, "truncated binary law metadata")
        } else {
            failure(name, e)
        }
    })?;
    hasher.update(&meta_bytes);

    let mut remaining = file_len - (LAW_BINARY_HEADER_LEN as u64) - (meta_len as u64);
    let read_vec =
        |file: &mut fs::File, hasher: &mut Sha256, remaining: &mut u64| -> Result<Vec<f64>> {
            if *remaining < 8 {
                return Err(failure(name, "truncated binary law prediction count"));
            }
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)
                .map_err(|e| failure(name, e))?;
            hasher.update(len_buf);
            *remaining -= 8;
            let count_u64 = u64::from_le_bytes(len_buf);
            let byte_len = count_u64
                .checked_mul(8)
                .ok_or_else(|| failure(name, "binary law prediction byte length overflow"))?;
            if byte_len > *remaining {
                return Err(failure(name, "truncated binary law predictions"));
            }
            let count = usize::try_from(count_u64)
                .map_err(|_| failure(name, "binary law prediction count overflow"))?;
            let mut values = Vec::with_capacity(count);
            let mut chunk = [0u8; 8192];
            let mut left_bytes = byte_len as usize;
            while left_bytes > 0 {
                let take = left_bytes.min(chunk.len());
                file.read_exact(&mut chunk[..take])
                    .map_err(|e| failure(name, e))?;
                hasher.update(&chunk[..take]);
                for word in chunk[..take].chunks_exact(8) {
                    values.push(f64::from_le_bytes(word.try_into().unwrap()));
                }
                left_bytes -= take;
            }
            *remaining -= byte_len;
            Ok(values)
        };
    let values0 = read_vec(&mut file, &mut hasher, &mut remaining)?;
    let values1 = read_vec(&mut file, &mut hasher, &mut remaining)?;
    if remaining != 0 {
        return Err(failure(name, "trailing bytes in binary law frame"));
    }
    let mut probe = [0u8; 1];
    if file.read(&mut probe).map_err(|e| failure(name, e))? != 0 {
        return Err(failure(name, "trailing bytes in binary law frame"));
    }
    let actual_hash: [u8; 32] = hasher.finalize().into();
    if actual_hash != expected_hash {
        return Err(failure(name, "law key or checksum mismatch"));
    }
    let meta: BinaryLawMetaRead =
        serde_json::from_slice(&meta_bytes).map_err(|e| failure(name, e))?;
    if meta.key_digest != expected_key {
        return Err(failure(name, "law key or checksum mismatch"));
    }
    let record = read_learning_row_with_detail(&meta.record, meta.report_detail)
        .map_err(|e| failure(name, e))?;
    let [rd0, rd1] = meta.row_digests;
    let predictions = [
        LawPredictions {
            row_digest: rd0,
            values: values0,
        },
        LawPredictions {
            row_digest: rd1,
            values: values1,
        },
    ];
    Ok(Some((
        meta.report_detail,
        LawFit {
            record: Arc::new(record),
            predictions: Arc::new(predictions),
        },
    )))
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
        let ensure_dir = |parent: &Path, child: &str| -> Result<PathBuf> {
            let dir = parent.join(child);
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => sync_directory(parent).map_err(|e| failure(child, e))?,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    if !fs::symlink_metadata(&dir)
                        .map_err(|e| failure(child, e))?
                        .is_dir()
                    {
                        return Err(failure(child, "expected a checkpoint subdirectory"));
                    }
                }
                Err(e) => return Err(failure(child, e)),
            }
            Ok(dir)
        };
        let laws_root = ensure_dir(root, LAW_ROOT_DIRECTORY)?;
        let dir = ensure_dir(&laws_root, LAW_VERSION_DIRECTORY)?;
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

    pub(crate) fn try_load(
        &self,
        cohort: &LawCohort,
        request: &LawRequest<'_, '_>,
        detail: ReportDetail,
    ) -> Result<Option<LawFit>> {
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
        let name = format!("law_{key}.bin");
        let path = self.dir.join(&name);
        let max_values = request
            .views
            .iter()
            .filter_map(|v| v.as_ref())
            .map(|v| v.len().saturating_mul(width))
            .sum::<usize>();
        if let Some((stored_detail, mut saved)) =
            read_binary_law_stream(&path, &key, max_values, &name)?
        {
            request.verify(&name, width, &saved)?;
            if stored_detail.keeps_audit() || !target_detail.keeps_audit() {
                if stored_detail.keeps_audit() && !target_detail.keeps_audit() {
                    saved.project_compact();
                }
                self.disk_recoveries.record(request.role, cohort.waves);
                return Ok(Some(saved));
            }
        }
        Ok(None)
    }

    pub(crate) fn save_fitted(
        &self,
        cohort: &LawCohort,
        request: &LawRequest<'_, '_>,
        detail: ReportDetail,
        fit: &LawFit,
    ) -> Result<()> {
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
        let name = format!("law_{key}.bin");
        let path = self.dir.join(&name);
        request.verify(&name, width, fit).map_err(|err| {
            crate::EngineError::Invalid(format!("freshly fitted law failed validation: {err}"))
        })?;
        let encoded = encode_binary_law(&key, target_detail, fit, &name)?;
        save_private_bytes(&path, true, &encoded).map_err(|e| failure(&name, e))?;
        Ok(())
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
        let name = format!("law_{key}.bin");
        let path = self.dir.join(&name);
        let max_values = request
            .views
            .iter()
            .filter_map(|v| v.as_ref())
            .map(|v| v.len().saturating_mul(width))
            .sum::<usize>();
        if let Some((stored_detail, mut saved)) =
            read_binary_law_stream(&path, &key, max_values, &name)?
        {
            request.verify(&name, width, &saved)?;
            if stored_detail.keeps_audit() || !target_detail.keeps_audit() {
                if stored_detail.keeps_audit() && !target_detail.keeps_audit() {
                    saved.project_compact();
                }
                self.disk_recoveries.record(request.role, cohort.waves);
                return Ok((saved, true));
            }
        }
        let is_shared_role = matches!(request.role, Role::Exposure(_))
            || matches!(request.role, Role::Observation(t) if t + 1 < cohort.waves);
        let fit = match catch_unwind(AssertUnwindSafe(fit)) {
            Ok(result) => result?,
            Err(payload) => {
                let message = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_owned()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "non-string panic payload".to_owned()
                };
                let panic_err = crate::EngineError::Panic {
                    context: request.task.to_owned(),
                    message,
                };
                return Err(if is_shared_role {
                    crate::EngineError::SharedLaw(Box::new(panic_err))
                } else {
                    panic_err
                });
            }
        };
        request.verify(&name, width, &fit).map_err(|err| {
            crate::EngineError::Invalid(format!("freshly fitted law failed validation: {err}"))
        })?;
        let encoded = encode_binary_law(&key, target_detail, &fit, &name)?;
        save_private_bytes(&path, true, &encoded).map_err(|e| failure(&name, e))?;
        Ok((fit, false))
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct PruneReport {
    pub dry_run: bool,
    pub legacy_files_found: usize,
    pub legacy_bytes_found: u64,
    pub files_removed: usize,
    pub bytes_removed: u64,
}

/// Remove legacy pre-v3 law files (`laws/law_*.json` and root `laws/law_*.bin`) left behind
/// after upgrading to `laws/v3/`. When `dry_run` is true, reports counts without deleting files.
pub fn prune_law_store(root: &Path, dry_run: bool) -> Result<PruneReport> {
    let _lock = lock_directory(root)?;
    let laws_root = root.join(LAW_ROOT_DIRECTORY);
    let mut report = PruneReport {
        dry_run,
        ..Default::default()
    };
    let entries = match fs::read_dir(&laws_root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(report),
        Err(e) => return Err(failure(LAW_ROOT_DIRECTORY, e)),
    };
    for entry in entries {
        let entry = entry.map_err(|e| failure(LAW_ROOT_DIRECTORY, e))?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| failure(LAW_ROOT_DIRECTORY, e))?;
        if !meta.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if file_name.starts_with("law_")
            && (file_name.ends_with(".json") || file_name.ends_with(".bin"))
        {
            report.legacy_files_found += 1;
            report.legacy_bytes_found = report.legacy_bytes_found.saturating_add(meta.len());
            if !dry_run {
                fs::remove_file(&path).map_err(|e| failure(file_name, e))?;
                report.files_removed += 1;
                report.bytes_removed = report.bytes_removed.saturating_add(meta.len());
            }
        }
    }
    if !dry_run && report.files_removed > 0 {
        sync_directory(&laws_root).map_err(|e| failure(LAW_ROOT_DIRECTORY, e))?;
    }
    Ok(report)
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct LawRecovery {
    pub recovered_shared_laws: usize,
    pub recovered_terminal_observation_laws: usize,
    pub recovered_terminal_outcome_laws: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub recovered_natural_stage_one_laws: usize,
}

impl LawRecovery {
    pub(crate) fn record(&mut self, role: MultiWaveRole, waves: usize) {
        match role {
            Role::Outcome(t) if t + 1 == waves => self.recovered_terminal_outcome_laws += 1,
            Role::Outcome(_) => self.recovered_natural_stage_one_laws += 1,
            Role::Observation(t) if t + 1 == waves => self.recovered_terminal_observation_laws += 1,
            _ => self.recovered_shared_laws += 1,
        }
    }

    pub(crate) fn accumulate(&mut self, other: &Self) {
        self.recovered_shared_laws += other.recovered_shared_laws;
        self.recovered_terminal_observation_laws += other.recovered_terminal_observation_laws;
        self.recovered_terminal_outcome_laws += other.recovered_terminal_outcome_laws;
        self.recovered_natural_stage_one_laws += other.recovered_natural_stage_one_laws;
    }
}
