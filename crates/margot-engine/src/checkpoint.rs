//! A run stamp binds each component and its exact JSON payload to one scientific configuration.
//! The build script hashes every workspace source file, including the stage-one target cache
//! in pipeline.rs. A change to its on-disk layout changes the manifest compatibility digest.
//! Opening an older directory returns IncompatibleCheckpoint before any component is decoded.
//! The stamp identifies the compilation target, its enabled features and the rustc version.
//! It omits the OS math library (libm) version, so a system update can change the last bits
//! of recomputed results.
use crate::report_export::{save_private_json, sync_directory};
use crate::{EngineError, MultiWaveRunConfig, PipelineConfig, PolicyImages, ReportDetail, Result};
use margot_core::{encoding::ordered_digest, TrimScope};
use margot_data::PreparedCohort;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, value::RawValue, Value};
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write},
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
            crate::pipeline::POSITIVE_POOLED_RECURSION,
            crate::pipeline::PER_OCCASION_POSITIVE_RECURSION,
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
    #[serde(default, skip_serializing_if = "TrimScope::is_pooled_all")]
    trim_scope: TrimScope,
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

#[cfg(unix)]
fn nonblock_flag() -> Result<i32> {
    use std::env::consts::{ARCH, OS};

    // O_NONBLOCK prevents open(O_RDONLY) from blocking on a FIFO before metadata validation.
    let flag = match OS {
        "macos" | "ios" | "tvos" | "watchos" | "visionos" | "freebsd" | "openbsd" | "netbsd"
        | "dragonfly" | "aix" => 0x0004,
        "linux" | "android" | "l4re" => match ARCH {
            "mips" | "mips64" | "mips32r6" | "mips64r6" => 0x0080,
            "sparc" | "sparc64" => 0x4000,
            "hppa" => 0x0020_0004,
            "alpha" => 0x0004,
            _ => 0x0800,
        },
        "solaris" | "illumos" | "haiku" | "nto" => 0x0080,
        "emscripten" | "nuttx" => 0x0800,
        "hurd" => 0x0008,
        "cygwin" | "vita" | "rtems" => 0x4000,
        "redox" => 0x0001_0000,
        "fuchsia" => 0x0004_0000,
        _ => return Err(failure(LOCK_NAME, "unknown O_NONBLOCK for this target")),
    };
    Ok(flag)
}

pub(crate) fn open_regular_readonly(path: &Path, component: &str) -> Result<Option<File>> {
    #[cfg(not(unix))]
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(failure(component, e)),
        Ok(m) if !m.is_file() => {
            return Err(failure(component, "expected a regular checkpoint file"));
        }
        _ => {}
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(nofollow_flag()? | nonblock_flag()?);
    }
    let file = match options.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(failure(component, e)),
    };
    if !file
        .metadata()
        .map_err(|e| failure(component, e))?
        .is_file()
    {
        return Err(failure(component, "expected a regular checkpoint file"));
    }
    Ok(Some(file))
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
            "fail_on_degraded_nuisance_law",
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
                if manifest.trim != Some(config.trim.value())
                    || manifest.trim_scope != config.trim.scope()
                {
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
                        trim_scope: config.trim.scope(),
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
        if (self.report_detail.is_full() && !component.report_detail.is_full())
            || (self.report_detail.keeps_scores() && !component.report_detail.keeps_scores())
        {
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
        let obj = config.as_object_mut().expect("pipeline config object");
        for field in [
            "max_threads",
            "fail_on_degraded_exposure_law",
            "fail_on_degraded_nuisance_law",
        ] {
            obj.remove(field);
        }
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

impl crate::MultiWaveSingleArmRunConfig {
    pub(crate) fn batch_checkpoint_config(&self) -> Value {
        let mut config = self.base.batch_checkpoint_config();
        config["retain_stage_predictions"] = json!(self.retain_stage_predictions);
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

    pub(crate) fn lock_handle(&self) -> Arc<File> {
        Arc::clone(&self.lock)
    }

    pub(crate) fn load<T: DeserializeOwned>(&self, file: &str) -> Result<Option<T>> {
        let path = self.dir.join(file);
        let Some(mut f) = open_regular_readonly(&path, file)? else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes).map_err(|e| failure(file, e))?;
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

    /// Stream-write a canonical outcome checkpoint in a single pass, computing its SHA-256
    /// checksum and exact `"report"` byte span on the fly with zero post-save re-read or
    /// second serialization, returning the verified open file handle for direct copy.
    pub(crate) fn save_outcome_streaming<B: Serialize, R: Serialize>(
        &self,
        file: &str,
        binding: &B,
        shared_laws_digest: &str,
        report: &R,
    ) -> Result<SavedOutcomeSlice> {
        struct HashCountWriter<'a, W: Write> {
            inner: W,
            hasher: &'a mut Sha256,
            written: u64,
        }
        impl<W: Write> Write for HashCountWriter<'_, W> {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let n = self.inner.write(buf)?;
                self.hasher.update(&buf[..n]);
                self.written += n as u64;
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> {
                self.inner.flush()
            }
        }

        let dest = self.dir.join(file);
        let overwrite = self.existing_files.contains(file);
        static TEMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let tmp_path = loop {
            let seq = TEMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let candidate = self
                .dir
                .join(format!(".{file}.tmp-{}-{seq}", std::process::id()));
            if fs::symlink_metadata(&candidate).is_err() {
                break candidate;
            }
        };
        let mut opts = OpenOptions::new();
        opts.create_new(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp_path).map_err(|e| failure(file, e))?;
        let write_result = (|| -> io::Result<(u64, u64)> {
            const PREFIX_PREFIX: &[u8] = b"{\"checksum\":\"";
            const PLACEHOLDER: &[u8; 64] = &[b'0'; 64];
            const PREFIX_MID: &[u8] = b"\",\"payload\":";
            let payload_start = (PREFIX_PREFIX.len() + 64 + PREFIX_MID.len()) as u64;

            let mut hasher = Sha256::new();
            hasher.update(b"[");
            hasher.update(serde_json::to_vec(&self.binding).map_err(io::Error::other)?);
            hasher.update(b",");
            hasher.update(serde_json::to_vec(file).map_err(io::Error::other)?);
            hasher.update(b",");

            let (report_start, report_end) = {
                let mut buf = BufWriter::with_capacity(256 * 1024, &mut f);
                buf.write_all(PREFIX_PREFIX)?;
                buf.write_all(PLACEHOLDER)?;
                buf.write_all(PREFIX_MID)?;
                let mut hw = HashCountWriter {
                    inner: buf,
                    hasher: &mut hasher,
                    written: payload_start,
                };
                hw.write_all(b"{\"binding\":")?;
                serde_json::to_writer(&mut hw, binding).map_err(io::Error::other)?;
                hw.write_all(b",\"shared_laws_digest\":")?;
                serde_json::to_writer(&mut hw, shared_laws_digest).map_err(io::Error::other)?;
                hw.write_all(b",\"report\":")?;
                let report_start = hw.written;
                serde_json::to_writer(&mut hw, report).map_err(io::Error::other)?;
                let report_end = hw.written;
                hw.write_all(b"}")?;
                let mut buf = hw.inner;
                buf.write_all(b"}\n")?;
                buf.flush()?;
                (report_start, report_end)
            };

            hasher.update(b"]");
            let checksum = format!("{:x}", hasher.finalize());
            debug_assert_eq!(checksum.len(), 64);
            f.seek(SeekFrom::Start(PREFIX_PREFIX.len() as u64))?;
            f.write_all(checksum.as_bytes())?;
            f.sync_data()?;
            Ok((report_start, report_end - report_start))
        })();
        let (report_start, report_len) = match write_result {
            Ok(span) => span,
            Err(e) => {
                drop(f);
                let _ = fs::remove_file(&tmp_path);
                return Err(failure(file, e));
            }
        };
        let pub_res = if overwrite {
            fs::rename(&tmp_path, &dest)
        } else {
            fs::hard_link(&tmp_path, &dest).and_then(|()| fs::remove_file(&tmp_path))
        };
        if let Err(e) = pub_res {
            drop(f);
            let _ = fs::remove_file(&tmp_path);
            return Err(failure(file, e));
        }
        if let Some(parent) = dest.parent() {
            sync_directory(parent).map_err(|e| failure(file, e))?;
        }
        Ok(SavedOutcomeSlice {
            path: dest,
            file: f,
            report_start,
            report_len,
        })
    }

    /// Stream-verify a canonical `Full`-detail schema-v2 outcome checkpoint directly on disk
    /// in a single 256 KiB pass (O(1) RAM), extracting its verified metadata and keeping the
    /// verified open file handle for zero-copy streaming output. Returns `Ok(None)` if the file
    /// does not exist or uses a non-canonical envelope layout.
    pub(crate) fn verify_outcome_checkpoint_streaming<C: serde::de::DeserializeOwned>(
        &self,
        file: &str,
    ) -> Result<Option<StreamedOutcomeCheckpoint<C>>> {
        let path = self.dir.join(file);
        let Some(mut f) = open_regular_readonly(&path, file)? else {
            return Ok(None);
        };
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
        // Single-pass SHA-256 verification + top-level report metadata sniffing.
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
        let mut report_rel_opt: Option<usize> = None;
        let mut sniffer = ReportMetaSniffer::new();
        let mut payload_offset = 0u64;
        while remaining > 0 {
            let to_read = (remaining as usize).min(buf.len());
            let n = f.read(&mut buf[..to_read]).map_err(|e| failure(file, e))?;
            if n == 0 {
                return Err(failure(
                    file,
                    "unexpected EOF while hashing batch checkpoint",
                ));
            }
            let chunk = &buf[..n];
            hasher.update(chunk);
            if header_probe.len() < 64 * 1024 {
                let take = n.min(64 * 1024 - header_probe.len());
                header_probe.extend_from_slice(&chunk[..take]);
            }
            if let Some(rel_usize) = report_rel_opt {
                if !sniffer.is_complete() {
                    let rel = rel_usize as u64;
                    if payload_offset + n as u64 > rel {
                        let start_in_chunk = rel.saturating_sub(payload_offset) as usize;
                        sniffer.feed(&chunk[start_in_chunk..]);
                    }
                }
            } else if let Some(rel) = find_top_level_key_value_start(&header_probe, "report") {
                report_rel_opt = Some(rel);
                // Feed any already-buffered bytes of `"report"` into the sniffer.
                let already_in_chunk = (payload_offset + n as u64) as usize;
                if rel < header_probe.len() {
                    sniffer.feed(&header_probe[rel..]);
                    if already_in_chunk > header_probe.len() {
                        let extra_start =
                            header_probe.len().saturating_sub(payload_offset as usize);
                        if extra_start < n {
                            sniffer.feed(&chunk[extra_start..]);
                        }
                    }
                }
            }
            payload_offset += n as u64;
            remaining -= n as u64;
        }
        hasher.update(b"]");
        let actual_checksum = format!("{:x}", hasher.finalize());
        if actual_checksum != expected_checksum {
            return Err(failure(file, "batch checkpoint checksum mismatch"));
        }
        let Some(report_rel) = report_rel_opt else {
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
        if sniffer.overflowed {
            return Ok(None);
        }
        let Some(config_bytes) = sniffer.config else {
            return Ok(None);
        };
        let config: C = serde_json::from_slice(&config_bytes).map_err(|e| failure(file, e))?;
        let exposure_law_digests: Vec<String> = match sniffer.exposure_law_digests {
            Some(bytes) => serde_json::from_slice(&bytes).map_err(|e| failure(file, e))?,
            None => Vec::new(),
        };
        let policy_kind: BTreeMap<String, String> = match sniffer.policy_kind {
            Some(bytes) => serde_json::from_slice(&bytes).map_err(|e| failure(file, e))?,
            None => BTreeMap::new(),
        };
        let degraded_exposure_laws: Vec<crate::ensemble::DegradedExposureLaw> =
            match sniffer.degraded_exposure_laws {
                Some(bytes) => serde_json::from_slice(&bytes).map_err(|e| failure(file, e))?,
                None => Vec::new(),
            };
        let degraded_nuisance_laws: Vec<crate::ensemble::DegradedExposureLaw> =
            match sniffer.degraded_nuisance_laws {
                Some(bytes) => serde_json::from_slice(&bytes).map_err(|e| failure(file, e))?,
                None => Vec::new(),
            };
        Ok(Some(StreamedOutcomeCheckpoint {
            path,
            file: f,
            report_start,
            report_len: report_end - report_start,
            binding: saved_hdr.binding,
            shared_laws_digest: saved_hdr.shared_laws_digest,
            config,
            exposure_law_digests,
            policy_kind,
            degraded_exposure_laws,
            degraded_nuisance_laws,
        }))
    }
}

pub(crate) struct SavedOutcomeSlice {
    pub(crate) path: PathBuf,
    pub(crate) file: File,
    pub(crate) report_start: u64,
    pub(crate) report_len: u64,
}

pub(crate) struct StreamedOutcomeCheckpoint<C = MultiWaveRunConfig> {
    pub(crate) path: PathBuf,
    pub(crate) file: File,
    pub(crate) report_start: u64,
    pub(crate) report_len: u64,
    pub(crate) binding: OutcomeBinding,
    pub(crate) shared_laws_digest: String,
    pub(crate) config: C,
    pub(crate) exposure_law_digests: Vec<String>,
    pub(crate) policy_kind: BTreeMap<String, String>,
    pub(crate) degraded_exposure_laws: Vec<crate::ensemble::DegradedExposureLaw>,
    pub(crate) degraded_nuisance_laws: Vec<crate::ensemble::DegradedExposureLaw>,
}

/// Incremental single-pass JSON top-level field sniffer for `MultiWaveRunReport`, capturing
/// only `config`, `policy_kind`, `exposure_law_digests`, and optional degraded-law records
/// during SHA-256 verification while skipping the multi-GB `learning` payload with zero allocation.
struct ReportMetaSniffer {
    started: bool,
    done: bool,
    overflowed: bool,
    depth: usize,
    in_str: bool,
    esc: bool,
    expect_key: bool,
    reading_key: bool,
    after_key: bool,
    key_buf: Vec<u8>,
    capturing: Option<&'static str>,
    capture_buf: Vec<u8>,
    config: Option<Vec<u8>>,
    policy_kind: Option<Vec<u8>>,
    exposure_law_digests: Option<Vec<u8>>,
    degraded_exposure_laws: Option<Vec<u8>>,
    degraded_nuisance_laws: Option<Vec<u8>>,
}

impl ReportMetaSniffer {
    fn new() -> Self {
        Self {
            started: false,
            done: false,
            overflowed: false,
            depth: 0,
            in_str: false,
            esc: false,
            expect_key: false,
            reading_key: false,
            after_key: false,
            key_buf: Vec::with_capacity(32),
            capturing: None,
            capture_buf: Vec::new(),
            config: None,
            policy_kind: None,
            exposure_law_digests: None,
            degraded_exposure_laws: None,
            degraded_nuisance_laws: None,
        }
    }

    fn is_complete(&self) -> bool {
        self.done
    }

    fn finish_capture(&mut self) {
        if let Some(target) = self.capturing.take() {
            let bytes = std::mem::take(&mut self.capture_buf);
            match target {
                "config" => self.config = Some(bytes),
                "policy_kind" => self.policy_kind = Some(bytes),
                "exposure_law_digests" => self.exposure_law_digests = Some(bytes),
                "degraded_exposure_laws" => self.degraded_exposure_laws = Some(bytes),
                "degraded_nuisance_laws" => self.degraded_nuisance_laws = Some(bytes),
                _ => {}
            }
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        const MAX_CAPTURE: usize = 512 * 1024;
        for &b in bytes {
            if self.is_complete() {
                return;
            }
            if !self.started {
                if b.is_ascii_whitespace() {
                    continue;
                }
                if b == b'{' {
                    self.started = true;
                    self.depth = 1;
                    self.expect_key = true;
                } else {
                    self.done = true;
                }
                continue;
            }
            if self.capturing.is_some() {
                if self.in_str {
                    if self.capture_buf.len() >= MAX_CAPTURE {
                        self.overflowed = true;
                        self.done = true;
                        return;
                    }
                    self.capture_buf.push(b);
                    if self.esc {
                        self.esc = false;
                    } else if b == b'\\' {
                        self.esc = true;
                    } else if b == b'"' {
                        self.in_str = false;
                        if self.depth == 1 {
                            self.finish_capture();
                        }
                    }
                    continue;
                }
                if self.depth == 1 && self.capture_buf.is_empty() && b.is_ascii_whitespace() {
                    continue;
                }
                if self.depth == 1 && matches!(b, b',' | b'}') {
                    self.finish_capture();
                    if b == b',' {
                        self.expect_key = true;
                    } else {
                        self.depth = 0;
                        self.done = true;
                    }
                    continue;
                }
                if self.capture_buf.len() >= MAX_CAPTURE {
                    self.overflowed = true;
                    self.done = true;
                    return;
                }
                self.capture_buf.push(b);
                match b {
                    b'"' => self.in_str = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => {
                        self.depth -= 1;
                        if self.depth == 1 {
                            self.finish_capture();
                        }
                    }
                    _ => {}
                }
                continue;
            }

            if self.in_str {
                if self.esc {
                    self.esc = false;
                } else if b == b'\\' {
                    self.esc = true;
                } else if b == b'"' {
                    self.in_str = false;
                    if self.reading_key {
                        self.reading_key = false;
                        self.after_key = true;
                    }
                } else if self.reading_key && self.key_buf.len() < 64 {
                    self.key_buf.push(b);
                }
                continue;
            }

            if self.depth == 1 {
                if self.expect_key {
                    match b {
                        b'"' => {
                            self.in_str = true;
                            self.expect_key = false;
                            self.reading_key = true;
                            self.key_buf.clear();
                        }
                        b'}' => {
                            self.depth = 0;
                            self.done = true;
                        }
                        _ => {}
                    }
                } else if self.after_key {
                    if b == b':' {
                        self.after_key = false;
                        self.capturing = match self.key_buf.as_slice() {
                            b"config" if self.config.is_none() => Some("config"),
                            b"policy_kind" if self.policy_kind.is_none() => Some("policy_kind"),
                            b"exposure_law_digests" if self.exposure_law_digests.is_none() => {
                                Some("exposure_law_digests")
                            }
                            b"degraded_exposure_laws" if self.degraded_exposure_laws.is_none() => {
                                Some("degraded_exposure_laws")
                            }
                            b"degraded_nuisance_laws" if self.degraded_nuisance_laws.is_none() => {
                                Some("degraded_nuisance_laws")
                            }
                            _ => None,
                        };
                        self.capture_buf.clear();
                    }
                } else {
                    match b {
                        b'"' => self.in_str = true,
                        b'{' | b'[' => self.depth += 1,
                        b',' => self.expect_key = true,
                        b'}' => {
                            self.depth = 0;
                            self.done = true;
                        }
                        _ => {}
                    }
                }
            } else {
                match b {
                    b'"' => self.in_str = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => self.depth -= 1,
                    _ => {}
                }
            }
        }
    }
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

    #[test]
    fn report_meta_sniffer_marks_overflow_for_large_config() {
        let mut sniffer = ReportMetaSniffer::new();
        let huge = "x".repeat(600 * 1024);
        let doc = format!("{{\"config\":{{\"pad\":\"{huge}\"}},\"policy_kind\":{{}}}}");
        sniffer.feed(doc.as_bytes());
        assert!(sniffer.overflowed);
        assert!(sniffer.is_complete());
    }

    #[test]
    fn batch_checkpoint_readers_reject_symlinks() {
        let dir =
            std::env::temp_dir().join(format!("margot-batch-cp-symlink-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let real = dir.join("real.json");
        fs::write(&real, b"{}").unwrap();
        let link = dir.join("link.json");
        symlink(&real, &link).unwrap();
        assert!(open_regular_readonly(&link, "link.json").is_err());
        assert!(open_regular_readonly(&real, "real.json").unwrap().is_some());
        assert!(
            open_regular_readonly(&dir.join("missing.json"), "missing.json")
                .unwrap()
                .is_none()
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
