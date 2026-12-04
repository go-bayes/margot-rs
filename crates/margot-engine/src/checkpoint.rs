//! A run stamp binds each component and its exact JSON payload to one scientific configuration.
//! The build script hashes every workspace source file, including the stage-one target cache
//! in pipeline.rs. A change to its on-disk layout changes the manifest compatibility digest.
//! Opening an older directory returns IncompatibleCheckpoint before any component is decoded.
//! The stamp identifies the compilation target and rustc version. It omits the OS math
//! library (libm) version, so a system update can change the last bits of recomputed results.
use crate::report_export::save_private_json;
use crate::{EngineError, MultiWaveRunConfig, PipelineConfig, PolicyImages, ReportDetail, Result};
use margot_core::encoding::ordered_digest;
use margot_data::PreparedCohort;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, value::RawValue, Value};
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, BufReader, ErrorKind, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
};

mod laws;
pub(crate) use laws::{
    check_batch_dir_relation, resolve_single_law_store_dir, LawCohort, LawRequest, LawStore,
};
pub use laws::{prune_law_store, prune_law_store_with_options, LawRecovery, PruneReport};

// Public report labels are static strings. Recover only labels emitted by the engine.
pub(crate) type ReportLabel = &'static str;
pub(crate) fn label<E: serde::de::Error>(
    input: &str,
    allowed: &'static [&'static str],
) -> std::result::Result<ReportLabel, E> {
    allowed
        .iter()
        .copied()
        .find(|&label| label == input)
        .ok_or_else(|| E::unknown_variant(input, allowed))
}

pub(crate) fn report_label<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<ReportLabel, D::Error> {
    label(
        &String::deserialize(de)?,
        &[
            "completed_with_interval",
            "completed_point_only",
            env!("CARGO_PKG_VERSION"),
            crate::pipeline::INFERENCE_CONVENTION,
            crate::pipeline::LEGACY_RECURSION,
            "full",
            "partial",
            "none",
            "capped_in_sample",
            "indexed_backward_sdr_v2",
            "nominal",
            "approximate_binding_trim",
            "unavailable",
        ],
    )
}

pub(crate) fn opt_report_label<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Option<ReportLabel>, D::Error> {
    match Option::<String>::deserialize(de)? {
        None => Ok(None),
        Some(s) => label(&s, &["nominal", "approximate_binding_trim", "unavailable"]).map(Some),
    }
}

const CHECKPOINT_SCHEMA: u32 = 3;
const BUILD_STAMP: [&str; 3] = [
    env!("MARGOT_SOURCE_DIGEST"),
    env!("MARGOT_TARGET"),
    env!("MARGOT_RUSTC_VERSION"),
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    checkpoint_schema: u32,
    compatibility_digest: String,
    #[serde(default)]
    trim: Option<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Component<T> {
    checksum: String,
    #[serde(default, skip_serializing_if = "ReportDetail::is_full")]
    report_detail: ReportDetail,
    payload: T,
}

// Serde field readers do not receive a caller context. Scope this projection to the
// synchronous payload read on each fold worker, including restoration on unwind.
thread_local! {
    static READ_DETAIL: Cell<ReportDetail> = const { Cell::new(ReportDetail::Full) };
}
struct RestoreDetail(ReportDetail);
impl Drop for RestoreDetail {
    fn drop(&mut self) {
        READ_DETAIL.set(self.0);
    }
}
pub(crate) fn compact_prediction_map<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<crate::ensemble::CompactPredictionMap, D::Error> {
    if READ_DETAIL.get().is_full() {
        crate::ensemble::CompactPredictionMap::deserialize(de)
    } else {
        serde::de::IgnoredAny::deserialize(de)?;
        Ok(crate::ensemble::CompactPredictionMap::default())
    }
}
pub(crate) fn compact_fold_map<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<crate::ensemble::CompactFoldMap, D::Error> {
    if READ_DETAIL.get().is_full() {
        crate::ensemble::CompactFoldMap::deserialize(de)
    } else {
        serde::de::IgnoredAny::deserialize(de)?;
        Ok(crate::ensemble::CompactFoldMap::default())
    }
}
pub(crate) fn fit_records<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Vec<T>, D::Error> {
    if READ_DETAIL.get().is_full() {
        Vec::deserialize(de)
    } else {
        serde::de::IgnoredAny::deserialize(de)?;
        Ok(Vec::new())
    }
}

pub(crate) struct Checkpoints {
    dir: PathBuf,
    digest: String,
    report_detail: ReportDetail,
    // The OS releases the lock on process exit, including after an interruption.
    _lock: File,
}

fn failure(name: &str, cause: impl ToString) -> EngineError {
    EngineError::Checkpoint {
        component: name.into(),
        cause: cause.to_string(),
    }
}

const LOCK_NAME: &str = ".margot-checkpoint.lock";
const BATCH_MANIFEST: &str = "batch_manifest.json";
const BATCH_MANIFEST_BINDING: &str = "batch-checkpoint-v1";

#[cfg(unix)]
fn nofollow_flag() -> Result<i32> {
    use std::env::consts::{ARCH, OS};

    // O_NOFOLLOW comes from the target's fcntl.h. Some Linux ABIs override asm-generic.
    let flag = match OS {
        "macos" | "ios" | "tvos" | "watchos" | "visionos" | "freebsd" | "openbsd" | "netbsd"
        | "dragonfly" => 0x0100,
        "linux" | "android" | "l4re" => match ARCH {
            "arm" | "aarch64" | "powerpc" | "powerpc64" | "m68k" => 0x8000,
            _ => 0x20000,
        },
        "solaris" | "illumos" | "emscripten" | "nuttx" => 0x20000,
        "aix" => 0x0100_0000,
        "hurd" | "cygwin" | "vita" | "rtems" => 0x10_0000,
        "haiku" => 0x8_0000,
        "nto" => 0o10000,
        "redox" => i32::MIN,
        "fuchsia" => 0x80,
        _ => return Err(failure(LOCK_NAME, "unknown O_NOFOLLOW for this target")),
    };
    Ok(flag)
}

fn lock_directory(dir: &Path) -> Result<File> {
    fs::create_dir_all(dir).map_err(|e| failure("checkpoint directory", e))?;
    let path = dir.join(LOCK_NAME);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if !metadata.is_file() => {
            return Err(failure(LOCK_NAME, "expected a regular lock file"));
        }
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(failure(LOCK_NAME, e)),
        _ => {}
    }
    let mut options = OpenOptions::new();
    options.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(nofollow_flag()?);
    }
    let lock = options.open(&path).map_err(|e| failure(LOCK_NAME, e))?;
    if !lock
        .metadata()
        .map_err(|e| failure(LOCK_NAME, e))?
        .is_file()
    {
        return Err(failure(LOCK_NAME, "expected a regular lock file"));
    }
    lock.try_lock().map_err(|e| failure(LOCK_NAME, e))?;
    Ok(lock)
}

const SEPARATE_SINGLE_AND_BATCH: &str =
    "single-run and batch checkpoints require separate directories";

fn exclude_manifest(dir: &Path, other: &str, cause: &str) -> Result<()> {
    match fs::symlink_metadata(dir.join(other)) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(failure(other, e)),
        Ok(_) => Err(failure(other, cause)),
    }
}

fn exclude_law_store(dir: &Path) -> Result<()> {
    match fs::symlink_metadata(dir.join("laws")) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(failure("laws", e)),
        Ok(_) => Err(failure(
            "laws",
            "legacy checkpoints require a separate directory",
        )),
    }
}

impl Checkpoints {
    pub(crate) fn open(
        dir: &Path,
        cohort: &PreparedCohort,
        policies: &[PolicyImages; 2],
        folds: &str,
        config: &PipelineConfig,
        skip_exposure: [bool; 2],
    ) -> Result<Self> {
        let mut settings = serde_json::to_value(config).map_err(|e| failure("manifest.json", e))?;
        let settings = settings
            .as_object_mut()
            .expect("pipeline settings are an object");
        // Bind the fits actually omitted at each occasion.
        for field in [
            "max_threads",
            "record_timings",
            "report_detail",
            "inference",
            "weight_mechanism",
            "request_risk_ratio",
            "skip_identity_exposure_laws",
            "fail_on_degraded_exposure_law",
        ] {
            settings.remove(field);
        }
        let digest = ordered_digest(&(
            CHECKPOINT_SCHEMA,
            crate::pipeline::RUN_SCHEMA,
            env!("CARGO_PKG_VERSION"),
            BUILD_STAMP[0],
            BUILD_STAMP[1],
            BUILD_STAMP[2],
            cohort.canonical_content_digest(),
            policies,
            folds,
            skip_exposure,
            settings,
        ));
        let lock = lock_directory(dir)?;
        exclude_manifest(dir, BATCH_MANIFEST, SEPARATE_SINGLE_AND_BATCH)?;
        exclude_law_store(dir)?;
        let store = Self {
            dir: dir.into(),
            digest,
            report_detail: config.report_detail,
            _lock: lock,
        };
        let name = "manifest.json";
        match File::open(dir.join(name)) {
            Ok(file) => {
                let manifest: Manifest =
                    serde_json::from_reader(file).map_err(|e| failure(name, e))?;
                if manifest.compatibility_digest != store.digest {
                    return Err(EngineError::IncompatibleCheckpoint {
                        expected: store.digest,
                        found: manifest.compatibility_digest,
                    });
                }
                if manifest.checkpoint_schema != CHECKPOINT_SCHEMA {
                    return Err(failure(name, "unsupported checkpoint schema"));
                }
                if manifest.trim != Some(config.trim.value()) {
                    return Err(failure(
                        name,
                        "checkpoint trim differs from the resolved configuration",
                    ));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                for entry in fs::read_dir(dir).map_err(|e| failure(name, e))? {
                    let path = entry.map_err(|e| failure(name, e))?.path();
                    if path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| {
                            name.ends_with(".json")
                                && ["shared_fold_", "terminal_", "stage_one_"]
                                    .iter()
                                    .any(|prefix| name.starts_with(prefix))
                        })
                    {
                        return Err(failure(
                            name,
                            "checkpoint directory contains JSON without a manifest",
                        ));
                    }
                }
                store.atomic_write(
                    name,
                    &Manifest {
                        checkpoint_schema: CHECKPOINT_SCHEMA,
                        compatibility_digest: store.digest.clone(),
                        trim: Some(config.trim.value()),
                    },
                )?;
            }
            Err(e) => return Err(failure(name, e)),
        }
        Ok(store)
    }

    fn atomic_write(&self, name: &str, value: &impl Serialize) -> Result<()> {
        save_private_json(&self.dir.join(name), true, value).map_err(|e| failure(name, e))
    }

    fn checksum(&self, name: &str, detail: ReportDetail, payload: &impl Serialize) -> String {
        if detail.is_full() {
            ordered_digest(&(&self.digest, name, payload))
        } else {
            ordered_digest(&(&self.digest, name, detail, payload))
        }
    }

    pub(crate) fn save(&self, name: &str, payload: &impl Serialize) -> Result<()> {
        let report_detail = self.report_detail;
        let checksum = self.checksum(name, report_detail, payload);
        self.atomic_write(
            name,
            &Component {
                checksum,
                report_detail,
                payload,
            },
        )
    }

    pub(crate) fn load<T: DeserializeOwned>(&self, name: &str) -> Result<Option<T>> {
        let bytes = match fs::read(self.dir.join(name)) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(failure(name, e)),
        };
        let component: Component<&RawValue> =
            serde_json::from_slice(&bytes).map_err(|e| failure(name, e))?;
        if self.checksum(name, component.report_detail, &component.payload) != component.checksum {
            return Err(failure(name, "component checksum mismatch"));
        }
        // Compact checkpoints omit the validation audit. Rebuild just the components
        // missing that detail when a later run requests a full report.
        if self.report_detail.is_full() && !component.report_detail.is_full() {
            return Ok(None);
        }
        let _restore = RestoreDetail(READ_DETAIL.replace(self.report_detail));
        serde_json::from_str(component.payload.get())
            .map(Some)
            .map_err(|e| failure(name, e))
    }
}

impl PipelineConfig {
    pub(crate) fn batch_checkpoint_config(&self) -> Value {
        let mut config = margot_core::encoding::canonical(self);
        config
            .as_object_mut()
            .expect("pipeline config object")
            .remove("max_threads");
        config["report_detail"] = json!(self.report_detail);
        config
    }
}

impl MultiWaveRunConfig {
    pub(crate) fn batch_checkpoint_config(&self) -> Value {
        let mut config = self.fitting.batch_checkpoint_config();
        config["nesting_depth_limit"] = json!(self.nesting_depth_limit);
        config
    }
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct OutcomeBinding {
    pub(crate) name: String,
    spec_digest: String,
    pub(crate) effective_config_digest: String,
}

impl OutcomeBinding {
    pub(crate) fn new(name: &str, spec: &impl Serialize, config: Value) -> Self {
        Self {
            name: name.into(),
            spec_digest: ordered_digest(spec),
            effective_config_digest: ordered_digest(&config),
        }
    }

    pub(crate) fn filename(name: &str) -> String {
        let digest = format!("{:x}", Sha256::digest(name.as_bytes()));
        format!("outcome_{}.json", &digest[..16])
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchEnvelope<T> {
    checksum: String,
    payload: T,
}

pub(crate) struct BatchCheckpoints {
    dir: PathBuf,
    binding: String,
    pub(crate) requested: BTreeMap<String, OutcomeBinding>,
    pub(crate) existing_files: BTreeSet<String>,
    lock: Arc<File>,
}

impl BatchCheckpoints {
    pub(crate) fn open(
        dir: &Path,
        schema_version: u32,
        shared_cohort_digest: String,
        policies: impl Serialize,
        fold_digest: &str,
        mut config: Value,
        outcomes: impl Iterator<Item = OutcomeBinding>,
    ) -> Result<Self> {
        const NAME: &str = BATCH_MANIFEST;
        // These defaults can be overridden per outcome. Bind their effective values in each report.
        let shared = config.as_object_mut().expect("batch config object");
        for field in [
            "outcome_kind",
            "request_risk_ratio",
            "terminal",
            "stage_one",
            "observation_r3",
        ] {
            shared.remove(field);
        }
        let manifest = json!({
            "build_stamp": BUILD_STAMP,
            "schema_version": schema_version,
            "shared_cohort_digest": shared_cohort_digest,
            "policies": policies,
            "fold_digest": fold_digest,
            "config": config,
        });
        let mut requested = BTreeMap::new();
        for outcome in outcomes {
            if requested
                .insert(OutcomeBinding::filename(&outcome.name), outcome)
                .is_some()
            {
                return Err(failure(NAME, "outcome checkpoint filename collision"));
            }
        }
        let lock = Arc::new(lock_directory(dir)?);
        exclude_manifest(dir, "manifest.json", SEPARATE_SINGLE_AND_BATCH)?;
        if schema_version == 1 {
            exclude_law_store(dir)?;
        }
        let mut store = Self {
            dir: dir.into(),
            binding: BATCH_MANIFEST_BINDING.into(),
            requested,
            existing_files: BTreeSet::new(),
            lock,
        };
        let manifest_digest = ordered_digest(&manifest);
        let existing = store.load::<Value>(NAME)?;
        if let Some(saved) = &existing {
            let found = ordered_digest(saved);
            if found != manifest_digest {
                let expected_detail = &manifest["config"]["report_detail"];
                let saved_detail = &saved["config"]["report_detail"];
                if expected_detail != saved_detail {
                    return Err(EngineError::IncompatibleCheckpoint {
                        expected: format!("report_detail={expected_detail}"),
                        found: format!("report_detail={saved_detail}"),
                    });
                }
                return Err(EngineError::IncompatibleCheckpoint {
                    expected: manifest_digest,
                    found,
                });
            }
        }
        for entry in fs::read_dir(dir).map_err(|e| failure(NAME, e))? {
            let name = entry.map_err(|e| failure(NAME, e))?.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("outcome_") && name.ends_with(".json") {
                if existing.is_none() {
                    return Err(failure(
                        NAME,
                        format!("outcome checkpoint without manifest: {name}"),
                    ));
                }
                store.existing_files.insert(name.into_owned());
            }
        }
        if existing.is_none() {
            store.save(NAME, &manifest)?;
        }
        store.binding = manifest_digest;
        Ok(store)
    }

    pub(crate) fn law_store(&self) -> Result<LawStore> {
        LawStore::under_lock(&self.dir, Arc::clone(&self.lock))
    }

    pub(crate) fn load<T: DeserializeOwned>(&self, file: &str) -> Result<Option<T>> {
        let path = self.dir.join(file);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(failure(file, e)),
            Ok(m) if !m.is_file() => {
                return Err(failure(file, "expected a regular checkpoint file"))
            }
            _ => {}
        }
        let bytes = fs::read(path).map_err(|e| failure(file, e))?;
        let envelope: BatchEnvelope<&RawValue> =
            serde_json::from_slice(&bytes).map_err(|e| failure(file, e))?;
        if ordered_digest(&(&self.binding, file, envelope.payload)) != envelope.checksum {
            return Err(failure(file, "batch checkpoint checksum mismatch"));
        }
        serde_json::from_str(envelope.payload.get())
            .map(Some)
            .map_err(|e| failure(file, e))
    }

    pub(crate) fn save(&self, file: &str, payload: &impl Serialize) -> Result<()> {
        let checksum = ordered_digest(&(&self.binding, file, payload));
        save_private_json(
            &self.dir.join(file),
            self.existing_files.contains(file),
            &BatchEnvelope { checksum, payload },
        )
        .map_err(|e| failure(file, e))
    }

    /// Stream-verify a canonical `Full`-detail schema-v2 outcome checkpoint directly on disk
    /// with O(1) RAM, returning its verified metadata and the exact byte slice of its embedded
    /// `"report"` JSON object. Returns `Ok(None)` if the file does not exist or uses a
    /// non-canonical envelope layout (allowing the caller to fall back to standard `load`).
    pub(crate) fn verify_outcome_checkpoint_streaming(
        &self,
        file: &str,
    ) -> Result<Option<StreamedOutcomeCheckpoint>> {
        let path = self.dir.join(file);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(failure(file, e)),
            Ok(m) if !m.is_file() => {
                return Err(failure(file, "expected a regular checkpoint file"))
            }
            _ => {}
        }
        let mut f = File::open(&path).map_err(|e| failure(file, e))?;
        let file_len = f.metadata().map_err(|e| failure(file, e))?.len();
        const PREFIX_PREFIX: &[u8] = b"{\"checksum\":\"";
        const PREFIX_MID: &[u8] = b"\",\"payload\":";
        let payload_start = (PREFIX_PREFIX.len() + 64 + PREFIX_MID.len()) as u64;
        if file_len <= payload_start + 4 {
            return Ok(None);
        }
        let mut head = [0u8; 89];
        f.read_exact(&mut head).map_err(|e| failure(file, e))?;
        if &head[..PREFIX_PREFIX.len()] != PREFIX_PREFIX
            || &head[PREFIX_PREFIX.len() + 64..] != PREFIX_MID
        {
            return Ok(None);
        }
        let Ok(expected_checksum) =
            std::str::from_utf8(&head[PREFIX_PREFIX.len()..PREFIX_PREFIX.len() + 64])
        else {
            return Ok(None);
        };
        let tail_len = file_len.min(32) as usize;
        f.seek(SeekFrom::End(-(tail_len as i64)))
            .map_err(|e| failure(file, e))?;
        let mut tail = vec![0u8; tail_len];
        f.read_exact(&mut tail).map_err(|e| failure(file, e))?;
        let mut end_rel = tail_len;
        while end_rel > 0 && tail[end_rel - 1].is_ascii_whitespace() {
            end_rel -= 1;
        }
        if end_rel < 2 || tail[end_rel - 1] != b'}' || tail[end_rel - 2] != b'}' {
            return Ok(None);
        }
        let payload_end = file_len - (tail_len - (end_rel - 1)) as u64;
        if payload_end <= payload_start + 2 {
            return Ok(None);
        }
        // Stream SHA-256 over `["<binding>","<file>",<payload>]` matching `ordered_digest`.
        let mut hasher = Sha256::new();
        hasher.update(b"[");
        hasher.update(serde_json::to_vec(&self.binding).map_err(|e| failure(file, e))?);
        hasher.update(b",");
        hasher.update(serde_json::to_vec(file).map_err(|e| failure(file, e))?);
        hasher.update(b",");
        f.seek(SeekFrom::Start(payload_start))
            .map_err(|e| failure(file, e))?;
        let mut remaining = payload_end - payload_start;
        let mut buf = vec![0u8; 256 * 1024];
        let mut header_probe = Vec::with_capacity(64 * 1024);
        while remaining > 0 {
            let to_read = (remaining as usize).min(buf.len());
            let n = f.read(&mut buf[..to_read]).map_err(|e| failure(file, e))?;
            if n == 0 {
                return Err(failure(
                    file,
                    "unexpected EOF while hashing batch checkpoint",
                ));
            }
            hasher.update(&buf[..n]);
            if header_probe.len() < 64 * 1024 {
                let take = n.min(64 * 1024 - header_probe.len());
                header_probe.extend_from_slice(&buf[..take]);
            }
            remaining -= n as u64;
        }
        hasher.update(b"]");
        let actual_checksum = format!("{:x}", hasher.finalize());
        if actual_checksum != expected_checksum {
            return Err(failure(file, "batch checkpoint checksum mismatch"));
        }
        // Locate `"report":` at top level of `SavedOutcome` in `header_probe`.
        let Some(report_rel) = find_top_level_key_value_start(&header_probe, "report") else {
            return Ok(None);
        };
        let report_start = payload_start + report_rel as u64;
        let report_end = payload_end - 1;
        if report_end <= report_start || header_probe[report_rel] != b'{' {
            return Ok(None);
        }
        let mut prefix_json = Vec::with_capacity(report_rel + 5);
        prefix_json.extend_from_slice(&header_probe[..report_rel]);
        prefix_json.extend_from_slice(b"null}");
        #[derive(Deserialize)]
        struct SavedHeaderOnly {
            binding: OutcomeBinding,
            shared_laws_digest: String,
            #[allow(dead_code)]
            report: serde::de::IgnoredAny,
        }
        let saved_hdr: SavedHeaderOnly =
            serde_json::from_slice(&prefix_json).map_err(|e| failure(file, e))?;
        #[derive(Deserialize)]
        struct ReportMetaOnly {
            config: MultiWaveRunConfig,
            #[serde(default)]
            exposure_law_digests: Vec<String>,
            #[serde(default)]
            policy_kind: BTreeMap<String, String>,
        }
        f.seek(SeekFrom::Start(report_start))
            .map_err(|e| failure(file, e))?;
        let report_len = report_end - report_start;
        let limited = io::Read::take(f, report_len);
        let reader = BufReader::with_capacity(256 * 1024, limited);
        let meta: ReportMetaOnly = serde_json::from_reader(reader).map_err(|e| failure(file, e))?;
        Ok(Some(StreamedOutcomeCheckpoint {
            path,
            report_start,
            report_len,
            binding: saved_hdr.binding,
            shared_laws_digest: saved_hdr.shared_laws_digest,
            config: meta.config,
            exposure_law_digests: meta.exposure_law_digests,
            policy_kind: meta.policy_kind,
        }))
    }
}

pub(crate) struct StreamedOutcomeCheckpoint {
    pub(crate) path: PathBuf,
    pub(crate) report_start: u64,
    pub(crate) report_len: u64,
    pub(crate) binding: OutcomeBinding,
    pub(crate) shared_laws_digest: String,
    pub(crate) config: MultiWaveRunConfig,
    pub(crate) exposure_law_digests: Vec<String>,
    pub(crate) policy_kind: BTreeMap<String, String>,
}

fn find_top_level_key_value_start(bytes: &[u8], target_key: &str) -> Option<usize> {
    let mut i = 0usize;
    let len = bytes.len();
    let skip_ws = |idx: &mut usize| {
        while *idx < len && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    let read_str = |idx: &mut usize| -> Option<String> {
        if *idx >= len || bytes[*idx] != b'"' {
            return None;
        }
        *idx += 1;
        let start = *idx;
        let mut esc = false;
        while *idx < len {
            let b = bytes[*idx];
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                let s = std::str::from_utf8(&bytes[start..*idx]).ok()?.to_owned();
                *idx += 1;
                return Some(s);
            }
            *idx += 1;
        }
        None
    };
    let skip_val = |idx: &mut usize| -> Option<()> {
        skip_ws(idx);
        if *idx >= len {
            return None;
        }
        match bytes[*idx] {
            b'"' => {
                let _ = read_str(idx)?;
                Some(())
            }
            b'{' | b'[' => {
                let mut depth = 0usize;
                let mut in_str = false;
                let mut esc = false;
                while *idx < len {
                    let b = bytes[*idx];
                    *idx += 1;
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
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => {
                                depth -= 1;
                                if depth == 0 {
                                    return Some(());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                None
            }
            _ => {
                while *idx < len
                    && !matches!(
                        bytes[*idx],
                        b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t'
                    )
                {
                    *idx += 1;
                }
                Some(())
            }
        }
    };
    skip_ws(&mut i);
    if i >= len || bytes[i] != b'{' {
        return None;
    }
    i += 1;
    loop {
        skip_ws(&mut i);
        if i >= len || bytes[i] == b'}' {
            return None;
        }
        let key = read_str(&mut i)?;
        skip_ws(&mut i);
        if i >= len || bytes[i] != b':' {
            return None;
        }
        i += 1;
        skip_ws(&mut i);
        if key == target_key {
            return Some(i);
        }
        skip_val(&mut i)?;
        skip_ws(&mut i);
        if i < len && bytes[i] == b',' {
            i += 1;
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};

    #[test]
    fn checkpoint_manifests_payloads_and_locks_are_owner_only() {
        let dir =
            std::env::temp_dir().join(format!("margot-checkpoint-mode-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let single_dir = dir.join("single");
        let input: crate::RunInput = serde_json::from_str(include_str!(
            "../../../fixtures/lmtp-two-wave-synthetic.json"
        ))
        .unwrap();
        let single = Checkpoints::open(
            &single_dir,
            &PreparedCohort::new(input.cohort).unwrap(),
            &[input.natural, input.shift],
            "folds",
            &input.config,
            [false; 2],
        )
        .unwrap();
        let component = "shared_fold_0.json";
        single.save(component, &1).unwrap();

        let batch_dir = dir.join("batch");
        let config = input.config.batch_checkpoint_config();
        let outcome = OutcomeBinding::new("score", &1, config.clone());
        let file = OutcomeBinding::filename(&outcome.name);
        let batch = BatchCheckpoints::open(
            &batch_dir,
            crate::pipeline::RUN_SCHEMA,
            "cohort".into(),
            (),
            "folds",
            config,
            std::iter::once(outcome),
        )
        .unwrap();
        batch.save(&file, &1).unwrap();

        for path in [
            single_dir.join("manifest.json"),
            single_dir.join(component),
            single_dir.join(LOCK_NAME),
            batch_dir.join("batch_manifest.json"),
            batch_dir.join(file),
            batch_dir.join(LOCK_NAME),
        ] {
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "{}", path.display());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dangling_lock_symlink_is_rejected_without_creating_its_target() {
        let dir = std::env::temp_dir().join(format!("margot-lock-symlink-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join(LOCK_NAME);
        let target = dir.join("missing");
        symlink(&target, &path).unwrap();

        assert!(
            matches!(lock_directory(&dir), Err(EngineError::Checkpoint { component, .. }) if component == LOCK_NAME)
        );
        assert_eq!(
            fs::symlink_metadata(&target).unwrap_err().kind(),
            ErrorKind::NotFound
        );
        assert_eq!(fs::read_link(&path).unwrap(), target);

        fs::remove_file(&path).unwrap();
        fs::write(&path, b"existing lock").unwrap();
        drop(lock_directory(&dir).unwrap());
        assert_eq!(fs::read(&path).unwrap(), b"existing lock");
        fs::remove_dir_all(dir).unwrap();
    }
}
