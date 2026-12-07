//! Content-addressed predictions for the indexed pipeline and the exposure audit.
use super::{
    exclude_manifest, failure, lock_directory, BatchEnvelope, BATCH_MANIFEST,
    BATCH_MANIFEST_BINDING, BUILD_STAMP,
};
use crate::ensemble::{EnsembleSpec, LearningRecord, ThreadBudget};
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
    shift_stage_one: AtomicUsize,
}

impl LawRecoveryCounters {
    fn record(&self, role: MultiWaveRole, waves: usize, shift_stage_one: bool) {
        match role {
            Role::Outcome(t) if t + 1 == waves => {
                self.terminal_outcome.fetch_add(1, Ordering::Relaxed);
            }
            Role::Outcome(_) if shift_stage_one => {
                self.shift_stage_one.fetch_add(1, Ordering::Relaxed);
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

    fn snapshot(&self, skipped_oversized_saves: usize) -> LawRecovery {
        LawRecovery {
            recovered_shared_laws: self.shared.load(Ordering::Relaxed),
            recovered_terminal_observation_laws: self.terminal_observation.load(Ordering::Relaxed),
            recovered_terminal_outcome_laws: self.terminal_outcome.load(Ordering::Relaxed),
            recovered_natural_stage_one_laws: self.natural_stage_one.load(Ordering::Relaxed),
            recovered_shift_stage_one_laws: self.shift_stage_one.load(Ordering::Relaxed),
            skipped_oversized_saves,
        }
    }
}

type LawInflightMap = Mutex<HashMap<String, (Arc<Mutex<()>>, usize)>>;

pub(crate) struct LawStore {
    dir: PathBuf,
    _lock: Arc<fs::File>,
    disk_recoveries: LawRecoveryCounters,
    skipped_oversized_saves: AtomicUsize,
    inflight: LawInflightMap,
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
    pub(crate) shift_digest: Option<&'a str>,
    pub(crate) row_digests: [Option<&'a str>; 2],
    pub(crate) views: [Option<PredictionView<'data>>; 2],
}

#[derive(Serialize)]
enum Binding<'a> {
    Exposure,
    ContinuousExposure(&'a str),
    Observation,
    TerminalObservation(&'a str),
    TerminalOutcome(&'a str, OutcomeKind),
    ContinuousTerminalOutcome(&'a str, OutcomeKind, &'a str),
    NaturalStageOne(&'a str, OutcomeKind, &'a str),
    StageOneShift(&'a str, OutcomeKind, &'a str, &'a str),
}

impl LawRequest<'_, '_> {
    fn identity(&self, cohort: &LawCohort) -> Result<(String, usize)> {
        let (occasion, binding, width) = match self.role {
            Role::Exposure(t) if t < cohort.waves && cohort.domain_width == 0 => {
                let ctx = self.context_digest.ok_or_else(|| {
                    failure(
                        self.task,
                        "continuous exposure law requires a wave shift digest",
                    )
                })?;
                (t, Binding::ContinuousExposure(ctx), 1)
            }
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
            Role::Outcome(t) if t == cohort.waves - 1 && cohort.domain_width == 0 => {
                let terminal = cohort.terminal.as_ref().ok_or_else(|| {
                    failure(
                        self.task,
                        "terminal regression requires an outcome response binding",
                    )
                })?;
                let ctx = self.context_digest.ok_or_else(|| {
                    failure(
                        self.task,
                        "continuous terminal regression requires a policy shift context digest",
                    )
                })?;
                let width = if ctx == "natural" { 1 } else { 2 };
                (
                    t,
                    Binding::ContinuousTerminalOutcome(
                        &terminal.response,
                        terminal.outcome_kind,
                        ctx,
                    ),
                    width,
                )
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
                        "stage-one law requires a target context digest",
                    )
                })?;
                if let Some(shift) = self.shift_digest {
                    (
                        t,
                        Binding::StageOneShift(
                            &terminal.response,
                            terminal.outcome_kind,
                            ctx,
                            shift,
                        ),
                        2,
                    )
                } else {
                    (
                        t,
                        Binding::NaturalStageOne(&terminal.response, terminal.outcome_kind, ctx),
                        1,
                    )
                }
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
        for (idx, (view, predictions)) in self.views.iter().zip(fit.predictions.iter()).enumerate() {
            let Some(view) = view else {
                if !predictions.values.is_empty() || !predictions.row_digest.is_empty() {
                    return Err(failure(name, "unexpected prediction side"));
                }
                continue;
            };
            let matches_rows = match self.row_digests[idx] {
                Some(expected) => predictions.row_digest == expected,
                None => predictions.row_digest == ordered_digest(&ordered_sequence(view.row_ids())),
            };
            if !matches_rows || view.len().checked_mul(width) != Some(predictions.values.len()) {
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
        for (idx, (view, predictions)) in self.views.iter().zip(&mut predictions).enumerate() {
            if let Some(view) = view {
                predictions.row_digest = match self.row_digests[idx] {
                    Some(digest) => digest.to_owned(),
                    None => ordered_digest(&ordered_sequence(view.row_ids())),
                };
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
    #[serde(skip_serializing_if = "Option::is_none")]
    build_stamp: Option<&'a str>,
    report_detail: ReportDetail,
    row_digests: [&'a str; 2],
    record: R,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BinaryLawMetaRead {
    key_digest: String,
    #[serde(default)]
    #[allow(dead_code)]
    build_stamp: Option<String>,
    report_detail: ReportDetail,
    row_digests: [String; 2],
    record: Box<RawValue>,
}

enum EncodedLaw {
    Frame(Vec<u8>),
    OversizedMetadata,
}

fn encode_binary_law(
    key: &str,
    detail: ReportDetail,
    fit: &LawFit,
    name: &str,
) -> Result<EncodedLaw> {
    let row_digests = [
        fit.predictions[0].row_digest.as_str(),
        fit.predictions[1].row_digest.as_str(),
    ];
    let current_stamp = ordered_digest(&BUILD_STAMP);
    let meta_bytes = if detail.keeps_audit() {
        serde_json::to_vec(&BinaryLawMetaWrite {
            key_digest: key,
            build_stamp: Some(current_stamp.as_str()),
            report_detail: detail,
            row_digests,
            record: &*fit.record,
        })
    } else {
        serde_json::to_vec(&BinaryLawMetaWrite {
            key_digest: key,
            build_stamp: Some(current_stamp.as_str()),
            report_detail: detail,
            row_digests,
            record: CompactLearningRecordView(&fit.record),
        })
    }
    .map_err(|e| failure(name, e))?;
    if meta_bytes.len() > MAX_LAW_META_BYTES {
        return Ok(EncodedLaw::OversizedMetadata);
    }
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
    Ok(EncodedLaw::Frame(buf))
}

fn read_binary_law_stream(
    path: &Path,
    expected_key: &str,
    expected_side_counts: [usize; 2],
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
    let max_value_count = expected_side_counts[0].saturating_add(expected_side_counts[1]);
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
    let read_vec = |file: &mut fs::File,
                    hasher: &mut Sha256,
                    remaining: &mut u64,
                    expected_count: usize|
     -> Result<Vec<f64>> {
        if *remaining < 8 {
            return Err(failure(name, "truncated binary law prediction count"));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| failure(name, e))?;
        hasher.update(len_buf);
        *remaining -= 8;
        let count_u64 = u64::from_le_bytes(len_buf);
        let count = usize::try_from(count_u64)
            .map_err(|_| failure(name, "binary law prediction count overflow"))?;
        if count != expected_count {
            return Err(failure(name, "binary law prediction row coverage mismatch"));
        }
        let byte_len = count_u64
            .checked_mul(8)
            .ok_or_else(|| failure(name, "binary law prediction byte length overflow"))?;
        if byte_len > *remaining {
            return Err(failure(name, "truncated binary law predictions"));
        }
        let mut values = Vec::with_capacity(count);
        let mut chunk = [0u8; 8192];
        let mut left_bytes = byte_len as usize;
        while left_bytes > 0 {
            let take = left_bytes.min(chunk.len());
            file.read_exact(&mut chunk[..take])
                .map_err(|e| failure(name, e))?;
            hasher.update(&chunk[..take]);
            for &word in chunk[..take].as_chunks::<8>().0 {
                values.push(f64::from_le_bytes(word));
            }
            left_bytes -= take;
        }
        *remaining -= byte_len;
        Ok(values)
    };
    let values0 = read_vec(
        &mut file,
        &mut hasher,
        &mut remaining,
        expected_side_counts[0],
    )?;
    let values1 = read_vec(
        &mut file,
        &mut hasher,
        &mut remaining,
        expected_side_counts[1],
    )?;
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
            skipped_oversized_saves: AtomicUsize::new(0),
            inflight: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn recovery_snapshot(&self) -> LawRecovery {
        self.disk_recoveries
            .snapshot(self.skipped_oversized_saves.load(Ordering::Relaxed))
    }

    pub(crate) fn skipped_oversized_saves(&self) -> usize {
        self.skipped_oversized_saves.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    #[cfg(test)]
    pub(crate) fn law_file_exists(&self, key: &str) -> bool {
        self.dir.join(format!("law_{key}.bin")).exists()
    }

    fn acquire_key_lock(&self, key: &str) -> (Arc<Mutex<()>>, LawInflightCleanup<'_>) {
        let key_lock = {
            let mut guard = self
                .inflight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard
                .entry(key.to_owned())
                .or_insert_with(|| (Arc::new(Mutex::new(())), 0));
            entry.1 += 1;
            entry.0.clone()
        };
        let cleanup = LawInflightCleanup {
            map: &self.inflight,
            key: key.to_owned(),
        };
        (key_lock, cleanup)
    }

    fn expected_side_counts(request: &LawRequest<'_, '_>, width: usize) -> [usize; 2] {
        [
            request.views[0]
                .as_ref()
                .map_or(0, |v| v.len().saturating_mul(width)),
            request.views[1]
                .as_ref()
                .map_or(0, |v| v.len().saturating_mul(width)),
        ]
    }

    pub(crate) fn try_load(
        &self,
        cohort: &LawCohort,
        request: &LawRequest<'_, '_>,
        detail: ReportDetail,
    ) -> Result<Option<LawFit>> {
        let target_detail = detail.law_detail();
        let (key, width) = request.identity(cohort)?;
        let (key_lock, _cleanup) = self.acquire_key_lock(&key);
        let _single_flight = key_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let name = format!("law_{key}.bin");
        let path = self.dir.join(&name);
        let expected_sides = Self::expected_side_counts(request, width);
        if let Some((stored_detail, mut saved)) =
            read_binary_law_stream(&path, &key, expected_sides, &name)?
        {
            request.verify(&name, width, &saved)?;
            if stored_detail.keeps_audit() || !target_detail.keeps_audit() {
                if stored_detail.keeps_audit() && !target_detail.keeps_audit() {
                    saved.project_compact();
                }
                self.disk_recoveries.record(
                    request.role,
                    cohort.waves,
                    request.shift_digest.is_some(),
                );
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
        let (key_lock, _cleanup) = self.acquire_key_lock(&key);
        let _single_flight = key_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let name = format!("law_{key}.bin");
        let path = self.dir.join(&name);
        request.verify(&name, width, fit).map_err(|err| {
            crate::EngineError::Invalid(format!("freshly fitted law failed validation: {err}"))
        })?;
        match encode_binary_law(&key, target_detail, fit, &name)? {
            EncodedLaw::Frame(encoded) => {
                save_private_bytes(&path, true, &encoded).map_err(|e| failure(&name, e))?;
            }
            EncodedLaw::OversizedMetadata => {
                self.skipped_oversized_saves.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_fit(
        &self,
        cohort: &LawCohort,
        request: &LawRequest<'_, '_>,
        detail: ReportDetail,
        is_shared_law: bool,
        budget: Option<&ThreadBudget>,
        fit: impl FnOnce() -> Result<LawFit>,
    ) -> Result<(LawFit, bool)> {
        let target_detail = detail.law_detail();
        let (key, width) = request.identity(cohort)?;
        let (key_lock, _cleanup) = self.acquire_key_lock(&key);
        let _single_flight = match key_lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let _lent = budget.map(ThreadBudget::lend_one);
                key_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            }
        };
        let name = format!("law_{key}.bin");
        let path = self.dir.join(&name);
        let expected_sides = Self::expected_side_counts(request, width);
        if let Some((stored_detail, mut saved)) =
            read_binary_law_stream(&path, &key, expected_sides, &name)?
        {
            request.verify(&name, width, &saved)?;
            if stored_detail.keeps_audit() || !target_detail.keeps_audit() {
                if stored_detail.keeps_audit() && !target_detail.keeps_audit() {
                    saved.project_compact();
                }
                self.disk_recoveries.record(
                    request.role,
                    cohort.waves,
                    request.shift_digest.is_some(),
                );
                return Ok((saved, true));
            }
        }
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
                return Err(if is_shared_law {
                    crate::EngineError::SharedLaw(Box::new(panic_err))
                } else {
                    panic_err
                });
            }
        };
        request.verify(&name, width, &fit).map_err(|err| {
            crate::EngineError::Invalid(format!("freshly fitted law failed validation: {err}"))
        })?;
        match encode_binary_law(&key, target_detail, &fit, &name)? {
            EncodedLaw::Frame(encoded) => {
                save_private_bytes(&path, true, &encoded).map_err(|e| failure(&name, e))?;
            }
            EncodedLaw::OversizedMetadata => {
                self.skipped_oversized_saves.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok((fit, false))
    }
}

struct LawInflightCleanup<'a> {
    map: &'a LawInflightMap,
    key: String,
}

impl Drop for LawInflightCleanup<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = guard.get_mut(&self.key) {
            entry.1 = entry.1.saturating_sub(1);
            if entry.1 == 0 {
                guard.remove(&self.key);
            }
        }
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct PruneReport {
    pub dry_run: bool,
    pub legacy_files_found: usize,
    pub legacy_bytes_found: u64,
    #[serde(default)]
    pub stale_v3_files_found: usize,
    #[serde(default)]
    pub stale_v3_bytes_found: u64,
    #[serde(default)]
    pub unreadable_v3_files: usize,
    pub files_removed: usize,
    pub bytes_removed: u64,
}

enum LawStampStatus {
    Current,
    Stale,
    Unreadable,
}

fn classify_binary_law_build_stamp(path: &Path, current_stamp: &str) -> LawStampStatus {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let Ok(flag) = super::nofollow_flag() else {
            return LawStampStatus::Unreadable;
        };
        options.custom_flags(flag);
    }
    let Ok(mut file) = options.open(path) else {
        return LawStampStatus::Unreadable;
    };
    let Ok(file_meta) = file.metadata() else {
        return LawStampStatus::Unreadable;
    };
    if !file_meta.is_file() {
        return LawStampStatus::Unreadable;
    }
    let file_len = file_meta.len();
    if file_len < (LAW_BINARY_HEADER_LEN as u64) + 16 {
        return LawStampStatus::Unreadable;
    }
    let mut header = [0u8; LAW_BINARY_HEADER_LEN];
    if file.read_exact(&mut header).is_err() || header[0..4] != LAW_BINARY_MAGIC {
        return LawStampStatus::Unreadable;
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != LAW_BINARY_VERSION {
        return LawStampStatus::Unreadable;
    }
    let expected_hash = &header[8..40];
    let Ok(len_bytes) = header[40..44].try_into() else {
        return LawStampStatus::Unreadable;
    };
    let meta_len = u32::from_le_bytes(len_bytes) as usize;
    if meta_len > MAX_LAW_META_BYTES {
        return LawStampStatus::Unreadable;
    }
    let Some(min_end) = (LAW_BINARY_HEADER_LEN as u64)
        .checked_add(meta_len as u64)
        .and_then(|v| v.checked_add(16))
    else {
        return LawStampStatus::Unreadable;
    };
    if min_end > file_len {
        return LawStampStatus::Unreadable;
    }

    let mut hasher = Sha256::new();
    hasher.update(&header[40..44]);

    let mut meta_bytes = vec![0u8; meta_len];
    if file.read_exact(&mut meta_bytes).is_err() {
        return LawStampStatus::Unreadable;
    }
    hasher.update(&meta_bytes);

    let mut remaining = file_len - (LAW_BINARY_HEADER_LEN as u64) - (meta_len as u64);
    let mut scratch = vec![0u8; 64 * 1024];
    for _ in 0..2 {
        if remaining < 8 {
            return LawStampStatus::Unreadable;
        }
        let mut count_buf = [0u8; 8];
        if file.read_exact(&mut count_buf).is_err() {
            return LawStampStatus::Unreadable;
        }
        hasher.update(count_buf);
        remaining -= 8;
        let count = u64::from_le_bytes(count_buf);
        let Some(mut byte_len) = count.checked_mul(8) else {
            return LawStampStatus::Unreadable;
        };
        if byte_len > remaining {
            return LawStampStatus::Unreadable;
        }
        remaining -= byte_len;
        while byte_len > 0 {
            let take = (byte_len as usize).min(scratch.len());
            if file.read_exact(&mut scratch[..take]).is_err() {
                return LawStampStatus::Unreadable;
            }
            hasher.update(&scratch[..take]);
            byte_len -= take as u64;
        }
    }
    if remaining != 0 {
        return LawStampStatus::Unreadable;
    }
    let mut extra = [0u8; 1];
    match file.read(&mut extra) {
        Ok(0) => {}
        _ => return LawStampStatus::Unreadable,
    }
    if hasher.finalize().as_slice() != expected_hash {
        return LawStampStatus::Unreadable;
    }

    #[derive(Deserialize)]
    struct StampOnly {
        #[serde(default)]
        build_stamp: Option<String>,
    }
    match serde_json::from_slice::<StampOnly>(&meta_bytes) {
        Ok(StampOnly {
            build_stamp: Some(ref s),
        }) if s == current_stamp => LawStampStatus::Current,
        Ok(StampOnly { .. }) => LawStampStatus::Stale,
        Err(_) => LawStampStatus::Unreadable,
    }
}

fn verify_real_directory(path: &Path, name: &str) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(failure(name, e)),
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(failure(
                    name,
                    "expected a real checkpoint directory, not a symlink",
                ));
            }
            Ok(true)
        }
    }
}

/// Remove legacy pre-v3 law files (`laws/law_*.json` and root `laws/law_*.bin`) and, when
/// `prune_stale_builds` is true, `laws/v3/law_*.bin` files verified to belong to earlier builds.
pub fn prune_law_store(root: &Path, dry_run: bool) -> Result<PruneReport> {
    prune_law_store_with_options(root, dry_run, false)
}

pub fn prune_law_store_with_options(
    root: &Path,
    dry_run: bool,
    prune_stale_builds: bool,
) -> Result<PruneReport> {
    let _lock = lock_directory(root)?;
    let laws_root = root.join(LAW_ROOT_DIRECTORY);
    let mut report = PruneReport {
        dry_run,
        ..Default::default()
    };
    if !verify_real_directory(&laws_root, LAW_ROOT_DIRECTORY)? {
        return Ok(report);
    }
    let v3_dir = laws_root.join(LAW_VERSION_DIRECTORY);
    let has_v3_dir = if prune_stale_builds {
        verify_real_directory(&v3_dir, LAW_VERSION_DIRECTORY)?
    } else {
        false
    };
    let entries = fs::read_dir(&laws_root).map_err(|e| failure(LAW_ROOT_DIRECTORY, e))?;
    let mut removed_legacy = 0usize;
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
                removed_legacy += 1;
                report.files_removed += 1;
                report.bytes_removed = report.bytes_removed.saturating_add(meta.len());
            }
        }
    }
    if !dry_run && removed_legacy > 0 {
        sync_directory(&laws_root).map_err(|e| failure(LAW_ROOT_DIRECTORY, e))?;
    }
    if prune_stale_builds && has_v3_dir {
        let current_stamp = ordered_digest(&BUILD_STAMP);
        let mut removed_v3 = 0usize;
        for entry in fs::read_dir(&v3_dir).map_err(|e| failure(LAW_VERSION_DIRECTORY, e))? {
            let entry = entry.map_err(|e| failure(LAW_VERSION_DIRECTORY, e))?;
            let path = entry.path();
            let meta =
                fs::symlink_metadata(&path).map_err(|e| failure(LAW_VERSION_DIRECTORY, e))?;
            if !meta.is_file() {
                continue;
            }
            let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if file_name.starts_with("law_") && file_name.ends_with(".bin") {
                match classify_binary_law_build_stamp(&path, &current_stamp) {
                    LawStampStatus::Current => {}
                    LawStampStatus::Unreadable => {
                        report.unreadable_v3_files += 1;
                    }
                    LawStampStatus::Stale => {
                        report.stale_v3_files_found += 1;
                        report.stale_v3_bytes_found =
                            report.stale_v3_bytes_found.saturating_add(meta.len());
                        if !dry_run {
                            fs::remove_file(&path).map_err(|e| failure(file_name, e))?;
                            removed_v3 += 1;
                            report.files_removed += 1;
                            report.bytes_removed = report.bytes_removed.saturating_add(meta.len());
                        }
                    }
                }
            }
        }
        if !dry_run && removed_v3 > 0 {
            sync_directory(&v3_dir).map_err(|e| failure(LAW_VERSION_DIRECTORY, e))?;
        }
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
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub recovered_shift_stage_one_laws: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub skipped_oversized_saves: usize,
}

impl LawRecovery {
    pub(crate) fn record(&mut self, role: MultiWaveRole, waves: usize) {
        self.record_stage_one(role, waves, false);
    }

    pub(crate) fn record_stage_one(
        &mut self,
        role: MultiWaveRole,
        waves: usize,
        shift_stage_one: bool,
    ) {
        match role {
            Role::Outcome(t) if t + 1 == waves => self.recovered_terminal_outcome_laws += 1,
            Role::Outcome(_) if shift_stage_one => self.recovered_shift_stage_one_laws += 1,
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
        self.recovered_shift_stage_one_laws += other.recovered_shift_stage_one_laws;
        self.skipped_oversized_saves += other.skipped_oversized_saves;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ensemble::{Algorithm, Candidate, Combiner};
    use crate::EngineError;
    use margot_learners::Controls;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "margot_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn law_store_real_unwind_returns_shared_law_panic_and_cleans_inflight() {
        let dir = temp_dir("law_store_unwind");
        let store = LawStore::open(&dir).unwrap();
        let cohort = LawCohort {
            exposure: "exp_digest".into(),
            waves: 2,
            domain_width: 2,
            terminal: None,
        };
        let library = vec![Candidate {
            algorithm: Algorithm::Mean,
            controls: Controls::default(),
            penalty_grid: None,
        }];
        let kind = ResponseKind::Categorical(vec![0, 1]);
        let spec = EnsembleSpec {
            kind: &kind,
            library: &library,
            inner_folds: 2,
            combiner: Combiner::Simplex,
            all_zero_policy: crate::ensemble::AllZeroPolicy::default(),
            root_seed: 42,
        };
        let req = LawRequest {
            task: "outer/0/g/1",
            role: Role::Exposure(0),
            partition_digest: "part_digest",
            spec,
            views: [None, None],
            context_digest: None,
            shift_digest: None,
            row_digests: [None, None],
        };
        let (key, _) = req.identity(&cohort).unwrap();
        let err = store
            .get_or_fit(&cohort, &req, ReportDetail::Eif, true, None, || {
                panic!("real law store closure unwind")
            })
            .err()
            .expect("expected SharedLaw(Panic)");
        assert!(
            matches!(err, EngineError::SharedLaw(ref inner) if matches!(**inner, EngineError::Panic { .. })),
            "expected SharedLaw(Panic), got {err:?}"
        );
        assert!(!store.law_file_exists(&key));
        assert_eq!(store.inflight_len(), 0);

        // Concurrent multi-thread contention on the exact same key must fit/unwind cleanly
        // and leave zero stale entries in `inflight`.
        let store_arc = Arc::new(store);
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let s = Arc::clone(&store_arc);
            let c = cohort.clone();
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let lib = [Candidate {
                    algorithm: Algorithm::Mean,
                    controls: Controls::default(),
                    penalty_grid: None,
                }];
                let spec = EnsembleSpec {
                    kind: &ResponseKind::Binary,
                    library: &lib,
                    combiner: Combiner::Simplex,
                    inner_folds: 2,
                    all_zero_policy: crate::ensemble::AllZeroPolicy::default(),
                    root_seed: 42,
                };
                let req = LawRequest {
                    task: "outer/0/g/1",
                    role: Role::Exposure(0),
                    partition_digest: "part_digest",
                    spec,
                    views: [None, None],
                    context_digest: None,
                    shift_digest: None,
                    row_digests: [None, None],
                };
                b.wait();
                let _ = s.get_or_fit(&c, &req, ReportDetail::Eif, true, None, || {
                    panic!("concurrent law store unwind")
                });
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(store_arc.inflight_len(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_rejects_symlinked_laws_dir_and_removes_stale_v3_builds() {
        let dir = temp_dir("prune_stale");
        let store = LawStore::open(&dir).unwrap();
        let v3 = store.dir.clone();
        drop(store);

        // Create valid stale-build, current-build, absent-stamp (valid legacy v3),
        // plus corrupted/truncated/bad-checksum/wrong-version/trailing-garbage v3 files.
        let stale_path = v3.join("law_stale.bin");
        let absent_stamp_path = v3.join("law_absent_stamp.bin");
        let current_path = v3.join("law_current.bin");
        let corrupt_path = v3.join("law_unreadable.bin");
        let bad_checksum_path = v3.join("law_bad_checksum.bin");
        let truncated_path = v3.join("law_truncated.bin");
        let trailing_path = v3.join("law_trailing.bin");
        let wrong_version_path = v3.join("law_wrong_version.bin");
        let make_frame = |stamp: Option<&str>, values: &[f64]| -> Vec<u8> {
            let mut meta = serde_json::json!({
                "key_digest": "k",
                "report_detail": "eif",
                "row_digests": ["", ""],
                "record": {}
            });
            if let Some(s) = stamp {
                meta["build_stamp"] = serde_json::json!(s);
            }
            let meta_bytes = serde_json::to_vec(&meta).unwrap();
            let mut buf = Vec::new();
            buf.extend_from_slice(&LAW_BINARY_MAGIC);
            buf.extend_from_slice(&LAW_BINARY_VERSION.to_le_bytes());
            buf.extend_from_slice(&[0u8; 32]);
            buf.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(&meta_bytes);
            buf.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for &v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(&0u64.to_le_bytes());
            let checksum = sha256_bytes(&buf[40..]);
            buf[8..40].copy_from_slice(&checksum);
            buf
        };
        fs::write(
            &stale_path,
            make_frame(Some("old-build-stamp"), &[0.25, 0.75]),
        )
        .unwrap();
        fs::write(&absent_stamp_path, make_frame(None, &[0.5])).unwrap();
        fs::write(
            &current_path,
            make_frame(Some(&ordered_digest(&BUILD_STAMP)), &[0.1]),
        )
        .unwrap();
        fs::write(&corrupt_path, b"not-a-valid-law-frame").unwrap();
        let mut bad_cs = make_frame(Some("old-build-stamp"), &[0.25]);
        bad_cs[10] ^= 0xFF;
        fs::write(&bad_checksum_path, &bad_cs).unwrap();
        let mut trunc = make_frame(Some("old-build-stamp"), &[0.25, 0.75]);
        trunc.truncate(trunc.len() - 4);
        fs::write(&truncated_path, &trunc).unwrap();
        let mut trail = make_frame(Some("old-build-stamp"), &[0.25]);
        trail.push(0x00);
        fs::write(&trailing_path, &trail).unwrap();
        let mut wrong_ver = make_frame(Some("old-build-stamp"), &[0.25]);
        wrong_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&wrong_version_path, &wrong_ver).unwrap();

        let dry = prune_law_store_with_options(&dir, true, true).unwrap();
        assert_eq!(dry.stale_v3_files_found, 2);
        assert_eq!(dry.unreadable_v3_files, 5);
        assert_eq!(dry.files_removed, 0);
        assert!(stale_path.exists());
        assert!(absent_stamp_path.exists());
        assert!(corrupt_path.exists());

        let live = prune_law_store_with_options(&dir, false, true).unwrap();
        assert_eq!(live.stale_v3_files_found, 2);
        assert_eq!(live.unreadable_v3_files, 5);
        assert_eq!(live.files_removed, 2);
        assert!(!stale_path.exists());
        assert!(!absent_stamp_path.exists());
        assert!(current_path.exists());
        for preserved in [
            &corrupt_path,
            &bad_checksum_path,
            &truncated_path,
            &trailing_path,
            &wrong_version_path,
        ] {
            assert!(
                preserved.exists(),
                "unreadable/corrupt file {} must be preserved and reported, not silently deleted as stale",
                preserved.display()
            );
        }

        // Symlinked `laws/` directory must be refused before reading entries.
        #[cfg(unix)]
        {
            let sym_root = temp_dir("prune_symlink_root");
            let outside = temp_dir("prune_outside");
            let victim = outside.join("law_victim.bin");
            fs::write(&victim, b"keep").unwrap();
            std::os::unix::fs::symlink(&outside, sym_root.join(LAW_ROOT_DIRECTORY)).unwrap();
            let err = prune_law_store_with_options(&sym_root, false, true).unwrap_err();
            assert!(matches!(err, EngineError::Checkpoint { .. }), "{err:?}");
            assert!(
                victim.exists(),
                "victim outside symlink must not be deleted"
            );
            let _ = fs::remove_dir_all(&sym_root);
            let _ = fs::remove_dir_all(&outside);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
