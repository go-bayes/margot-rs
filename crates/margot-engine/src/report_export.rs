//! Projections of planning, individual and batch reports. Participant records and fitted models are skipped
//! during deserialisation. Inspection and export use only quantities saved by the engine.
use crate::{
    pipeline::RUN_SCHEMA, BatchTimings, MultiWavePolicyImages, MultiWaveSingleArmTimings,
    MultiWaveTimings, Support, Timings,
};
use margot_core::{
    resources::ResourcePlan, Axis, Diagnostic, InferenceStatus, OutcomeKind, OverallStatus,
    RegularisationStatus, TaskCountLedger, Trim, TrimScope,
};
use margot_sdr::EstimateDiagnostics;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

fn present<'de, D: serde::Deserializer<'de>>(de: D) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(de)?;
    Ok(true)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ModeField {
    #[default]
    Absent,
    SingleArm,
    SurvivalPaired,
    SurvivalSingleArm,
    Invalid,
}

fn estimation_mode_field<'de, D: serde::Deserializer<'de>>(de: D) -> Result<ModeField, D::Error> {
    match Value::deserialize(de)? {
        Value::String(s) if s == "single_arm" => Ok(ModeField::SingleArm),
        Value::String(s) if s == "survival_paired" => Ok(ModeField::SurvivalPaired),
        Value::String(s) if s == "survival_single_arm" => Ok(ModeField::SurvivalSingleArm),
        _ => Ok(ModeField::Invalid),
    }
}

#[derive(Deserialize)]
struct Header {
    schema_version: u32,
    #[serde(default, deserialize_with = "estimation_mode_field")]
    estimation_mode: ModeField,
    report_type: Option<String>,
    planner_version: Option<String>,
    outcomes: Option<serde::de::IgnoredAny>,
    engine_version: Option<String>,
}

#[derive(Deserialize)]
struct PlanView {
    #[serde(default, deserialize_with = "estimation_mode_field")]
    estimation_mode: ModeField,
    status: OverallStatus,
    request_digest: Option<String>,
    trim: Option<f64>,
    #[serde(default)]
    trim_scope: Option<TrimScope>,
    regularisation_status: Option<RegularisationStatus>,
    regularisation_note: Option<String>,
    #[serde(default)]
    canonical_request: Value,
    axes: BTreeMap<String, Axis>,
    inference: InferenceStatus,
    graph: Option<PlanGraph>,
    resources: Option<ResourcePlan>,
    diagnostics: Vec<Diagnostic>,
}

#[derive(Deserialize)]
struct PlanGraph {
    ledger: TaskCountLedger,
}

#[derive(Deserialize)]
struct RunView<T> {
    schema_version: u32,
    #[serde(default, deserialize_with = "estimation_mode_field")]
    estimation_mode: ModeField,
    occasions: Option<usize>,
    nesting_mode: Option<String>,
    #[serde(default)]
    requested_nesting_depth: Option<usize>,
    effective_nesting_depth: Option<usize>,
    #[serde(default)]
    chain_bound: Option<usize>,
    status: String,
    config: OutcomeConfig,
    regularisation_status: Option<RegularisationStatus>,
    regularisation_note: Option<String>,
    policy_images: [MultiWavePolicyImages; 2],
    #[serde(default)]
    policy_kind: Value,
    #[serde(default)]
    resolved_policies: Value,
    #[serde(default)]
    exposure_law_digests: Vec<String>,
    #[serde(default)]
    cohort_digest: Option<String>,
    #[serde(default)]
    fold_digest: Option<String>,
    domain: Vec<i32>,
    natural: Point,
    shift: Point,
    contrast: Point,
    risk_ratio: Option<Ratio>,
    interval_unavailable_reasons: Vec<String>,
    natural_factors: Factors,
    shift_factors: Factors,
    #[serde(default)]
    learning_libraries: Vec<Vec<crate::ensemble::Candidate>>,
    learning: Vec<Learning>,
    #[serde(default)]
    degraded_exposure_laws: Vec<crate::ensemble::DegradedExposureLaw>,
    #[serde(default)]
    degraded_nuisance_laws: Vec<crate::ensemble::DegradedExposureLaw>,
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
    #[serde(default)]
    interval_status: Option<String>,
    #[serde(default)]
    sampling_unit: Option<margot_core::SamplingUnit>,
    #[serde(default)]
    independent_units: Option<usize>,
    timings: Option<T>,
    // Cross-mode presence sentinels (must be absent on paired reports).
    #[serde(default, deserialize_with = "present")]
    policy: bool,
    #[serde(default, deserialize_with = "present")]
    policy_image: bool,
    #[serde(default, deserialize_with = "present")]
    policy_factors: bool,
    #[serde(default, deserialize_with = "present")]
    stage_predictions: bool,
}

#[derive(Deserialize)]
struct SingleArmRunView<T> {
    schema_version: u32,
    #[serde(default, deserialize_with = "estimation_mode_field")]
    estimation_mode: ModeField,
    occasions: Option<usize>,
    nesting_mode: Option<String>,
    #[serde(default)]
    requested_nesting_depth: Option<usize>,
    effective_nesting_depth: Option<usize>,
    #[serde(default)]
    chain_bound: Option<usize>,
    status: String,
    config: OutcomeConfig,
    regularisation_status: Option<RegularisationStatus>,
    regularisation_note: Option<String>,
    policy_image: MultiWavePolicyImages,
    #[serde(default)]
    policy_kind: Value,
    #[serde(default)]
    resolved_policies: Value,
    #[serde(default)]
    exposure_law_digests: Vec<String>,
    #[serde(default)]
    cohort_digest: Option<String>,
    #[serde(default)]
    fold_digest: Option<String>,
    domain: Vec<i32>,
    policy: Point,
    interval_unavailable_reasons: Vec<String>,
    policy_factors: Factors,
    #[serde(default)]
    learning_libraries: Vec<Vec<crate::ensemble::Candidate>>,
    learning: Vec<Learning>,
    #[serde(default)]
    degraded_exposure_laws: Vec<crate::ensemble::DegradedExposureLaw>,
    #[serde(default)]
    degraded_nuisance_laws: Vec<crate::ensemble::DegradedExposureLaw>,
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
    #[serde(default)]
    interval_status: Option<String>,
    #[serde(default)]
    sampling_unit: Option<margot_core::SamplingUnit>,
    #[serde(default)]
    independent_units: Option<usize>,
    timings: Option<T>,
    // Cross-mode presence sentinels (must be absent on single-arm reports).
    #[serde(default, deserialize_with = "present")]
    natural: bool,
    #[serde(default, deserialize_with = "present")]
    shift: bool,
    #[serde(default, deserialize_with = "present")]
    contrast: bool,
    #[serde(default, deserialize_with = "present")]
    arm_covariance: bool,
    #[serde(default, deserialize_with = "present")]
    risk_ratio: bool,
    #[serde(default, deserialize_with = "present")]
    policy_images: bool,
    #[serde(default, deserialize_with = "present")]
    natural_factors: bool,
    #[serde(default, deserialize_with = "present")]
    shift_factors: bool,
}

#[derive(Deserialize)]
struct OutcomeConfig {
    outcome_kind: OutcomeKind,
    #[serde(default)]
    request_risk_ratio: bool,
    #[serde(default, deserialize_with = "present")]
    retain_stage_predictions: bool,
    #[serde(flatten)]
    trim: Trim,
}

#[derive(Deserialize)]
struct Point {
    point: f64,
    standard_error: Option<f64>,
    confidence_interval: Option<[f64; 2]>,
    #[serde(flatten)]
    diagnostics: EstimateDiagnostics,
}

#[derive(Deserialize, Serialize)]
struct Ratio {
    ratio: Option<f64>,
    log_ratio: Option<f64>,
    log_variance: Option<f64>,
    log_standard_error: Option<f64>,
    confidence_interval: Option<[f64; 2]>,
    interval_unavailable_reasons: Vec<String>,
}

#[derive(Deserialize)]
struct Factors {
    threshold: Option<f64>,
    support: Vec<Support>,
}

#[derive(Deserialize)]
struct Learning {
    task: String,
    #[serde(default, deserialize_with = "skipped_task")]
    skipped_identity_exposure_law: bool,
    #[serde(default)]
    library: Option<Vec<crate::ensemble::Candidate>>,
    #[serde(default)]
    library_id: Option<usize>,
    candidates: Vec<CandidateScore>,
}

// The engine records the companion task name. The tabular projection uses a flag.
fn skipped_task<'de, D: serde::Deserializer<'de>>(de: D) -> Result<bool, D::Error> {
    match Value::deserialize(de)? {
        Value::String(_) => Ok(true),
        Value::Bool(skipped) => Ok(skipped),
        Value::Null => Ok(false),
        _ => Err(serde::de::Error::custom(
            "expected a skipped task name or flag",
        )),
    }
}

#[derive(Deserialize)]
struct CandidateScore {
    weight: f64,
    validation_loss: Option<f64>,
    failure: Option<String>,
}

const ESTIMATES: &[&str] = &[
    "estimand",
    "point",
    "standard_error",
    "ci_low",
    "ci_high",
    "scale",
    "interval_available",
    "unavailable_reasons",
    "trim",
    "regularisation_status",
    "regularisation_note",
    "max_cumulative_weight_unweighted",
    "max_cumulative_weight_weighted",
    "top_1pct_contrast_variance_share",
    "untrimmed_correction_shift",
    "untrimmed_correction_shift_se",
    "interval_status",
    "max_unit_contrast_variance_share",
    "contrast_n_var",
];
const SUPPORT: &[&str] = &[
    "arm",
    "occasion",
    "reached",
    "unreached",
    "reached_censored",
    "policy_zero",
    "positive",
    "exposure_outside_fraction",
    "raw_joint_outside_fraction",
    "effective_sample_size",
    "cap_threshold",
    "fraction_positive_above_cap",
    "observed",
    "zero_observed_mass",
    "positive_above_cap",
    "skipped_identity_exposure_law",
    "retained_factor_mass_fraction",
];
const LEARNING: &[&str] = &[
    "fold",
    "role",
    "arm",
    "candidate",
    "weight",
    "validation_loss",
    "skipped_identity_exposure_law",
    "failed",
    "failure_reason",
];
const TIMINGS: &[&str] = &["phase", "seconds", "resumed_component"];

fn estimate(
    name: &str,
    point: Option<f64>,
    se: Option<f64>,
    ci: Option<[f64; 2]>,
    scale: &str,
    reasons: &[String],
) -> Value {
    json!({
        "estimand": name,
        "point": point,
        "standard_error": se,
        "ci_low": ci.map(|interval| interval[0]),
        "ci_high": ci.map(|interval| interval[1]),
        "scale": scale,
        "interval_available": ci.is_some(),
        "unavailable_reasons": reasons,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LearningMode {
    Paired,
    SingleArm,
    SharedOnly,
}

fn learning_rows(
    records: &[Learning],
    libraries: &[Vec<crate::ensemble::Candidate>],
    mode: LearningMode,
) -> io::Result<Vec<Value>> {
    let mut rows = Vec::new();
    for record in records {
        let path = record
            .task
            .strip_prefix("outer/")
            .and_then(|s| s.split_once('/'));
        let (fold, role) = path
            .and_then(|(f, r)| Some((f.parse::<u16>().ok()?, r)))
            .ok_or_else(|| io::Error::other(format!("invalid learning task {}", record.task)))?;
        let (role, arm) = match role.rsplit_once('/') {
            Some((role, arm @ ("natural" | "shift"))) => {
                if mode != LearningMode::Paired {
                    return Err(io::Error::other(format!(
                        "paired arm suffix {arm:?} in non-paired learning task {}",
                        record.task
                    )));
                }
                (role, arm)
            }
            Some((role, arm @ "policy")) => {
                if mode != LearningMode::SingleArm {
                    return Err(io::Error::other(format!(
                        "single-arm suffix {arm:?} in non-single-arm learning task {}",
                        record.task
                    )));
                }
                (role, arm)
            }
            _ => (role.strip_prefix("m1/").unwrap_or(role), "shared"),
        };
        let library = match (&record.library, record.library_id) {
            (Some(lib), None) => lib.as_slice(),
            (None, Some(id)) => libraries.get(id).map(Vec::as_slice).ok_or_else(|| {
                io::Error::other(format!("library_id {id} out of range for {}", record.task))
            })?,
            _ => {
                return Err(io::Error::other(format!(
                    "expected exactly one of library or library_id for {}",
                    record.task
                )));
            }
        };
        if library.len() != record.candidates.len() {
            return Err(io::Error::other(format!(
                "candidate count differs from library for {}",
                record.task
            )));
        }
        for (index, (spec, score)) in library.iter().zip(&record.candidates).enumerate() {
            let algorithm = serde_json::to_value(spec.algorithm)?;
            let name = algorithm
                .as_str()
                .or_else(|| algorithm.as_object()?.keys().next().map(String::as_str))
                .ok_or_else(|| io::Error::other("missing learner name"))?;
            rows.push(json!({
                "fold": fold,
                "role": role,
                "arm": arm,
                "candidate": format!("{index}/{name}"),
                "weight": score.weight,
                "validation_loss": score.validation_loss,
                "skipped_identity_exposure_law": record.skipped_identity_exposure_law,
                "failed": score.failure.is_some(),
                "failure_reason": score.failure,
            }));
        }
    }
    Ok(rows)
}

impl<T: Serialize> RunView<T> {
    fn summary(&self) -> io::Result<Value> {
        self.summary_with_shared(&[])
    }

    fn summary_with_shared(&self, shared_learning_rows: &[Value]) -> io::Result<Value> {
        if self.estimation_mode != ModeField::Absent {
            return Err(io::Error::other(
                "paired report must not declare estimation_mode",
            ));
        }
        if self.policy
            || self.policy_image
            || self.policy_factors
            || self.stage_predictions
            || self.config.retain_stage_predictions
        {
            return Err(io::Error::other("paired report contains single-arm fields"));
        }
        let trim = self.config.trim;
        let status = self.regularisation_status.unwrap_or_else(|| trim.status());
        let note = self.regularisation_note.as_deref().or_else(|| {
            self.regularisation_status
                .and_then(RegularisationStatus::note)
        });
        let mut estimates = Vec::new();
        for (name, point) in [
            ("natural", &self.natural),
            ("shift", &self.shift),
            ("contrast", &self.contrast),
        ] {
            let scale = match (self.config.outcome_kind, name) {
                (OutcomeKind::Binary, "contrast") => "risk_difference",
                (OutcomeKind::Binary, _) => "risk",
                (OutcomeKind::Continuous, "contrast") => "difference",
                _ => "outcome",
            };
            estimates.push(estimate(
                name,
                Some(point.point),
                point.standard_error,
                point.confidence_interval,
                scale,
                &self.interval_unavailable_reasons,
            ));
        }
        if let Some(rr) = &self.risk_ratio {
            let (ratio, log_ratio) = match self.config.outcome_kind {
                OutcomeKind::Binary => ("risk_ratio", "log_risk_ratio"),
                OutcomeKind::Continuous => ("mean_ratio", "log_mean_ratio"),
            };
            estimates.push(estimate(
                ratio,
                rr.ratio,
                None,
                rr.confidence_interval,
                "ratio",
                &rr.interval_unavailable_reasons,
            ));
            let log_interval = rr
                .confidence_interval
                .filter(|ci| ci.iter().all(|&v| v.is_finite() && v > 0.0))
                .map(|ci| ci.map(f64::ln));
            estimates.push(estimate(
                log_ratio,
                rr.log_ratio,
                rr.log_standard_error,
                log_interval,
                "log_ratio",
                &rr.interval_unavailable_reasons,
            ));
        }
        let empty = EstimateDiagnostics::default();
        let diagnostics = [
            &self.natural.diagnostics,
            &self.shift.diagnostics,
            &self.contrast.diagnostics,
        ];
        let interval_status = self.interval_status.as_deref().unwrap_or_else(|| {
            if self.contrast.standard_error.is_none() {
                "unavailable"
            } else if self.trim_binding_warning {
                "approximate_binding_trim"
            } else {
                "nominal"
            }
        });
        for (i, row) in estimates.iter_mut().enumerate() {
            row["trim"] = json!(trim.value());
            row["regularisation_status"] = json!(status);
            row["regularisation_note"] = json!(note);
            let row_interval_status = if row["interval_available"].as_bool() != Some(true) {
                "unavailable"
            } else if interval_status == "approximate_binding_trim" || self.trim_binding_warning {
                "approximate_binding_trim"
            } else {
                "nominal"
            };
            row["interval_status"] = json!(row_interval_status);
            let Value::Object(fields) =
                serde_json::to_value(diagnostics.get(i).copied().unwrap_or(&empty))?
            else {
                unreachable!("estimate diagnostics serialise as an object");
            };
            row.as_object_mut()
                .expect("estimate row object")
                .extend(fields);
        }
        let mut support = Vec::new();
        for (arm, factors) in [
            ("natural", &self.natural_factors),
            ("shift", &self.shift_factors),
        ] {
            for (i, s) in factors.support.iter().enumerate() {
                let mut row = json!({
                    "arm": arm,
                    "occasion": i + 1,
                    "reached": s.reached,
                    "observed": s.observed,
                    "zero_observed_mass": s.zero_observed_mass,
                    "positive_above_cap": s.positive_above_cap,
                    "unreached": s.unreached,
                    "reached_censored": s.reached_censored,
                    "policy_zero": s.policy_zero_on_observed,
                    "positive": s.positive,
                    "exposure_outside_fraction": s.exposure_ratio_outside_fraction,
                    "raw_joint_outside_fraction": s.raw_joint_outside_fraction,
                    "effective_sample_size": s.effective_sample_size,
                    "cap_threshold": s.cap_threshold.or(factors.threshold),
                    "fraction_positive_above_cap": s.fraction_positive_above_cap,
                    "retained_factor_mass_fraction": s.retained_factor_mass_fraction.or(
                        (!trim.is_trimmed() && s.positive > 0).then_some(1.0)
                    ),
                    "skipped_identity_exposure_law": s.skipped_identity_exposure_law,
                });
                if s.estimated_zero_on_observed > 0 || s.weighted_mean_exposure_ratio.is_some() {
                    let obj = row.as_object_mut().expect("support row object");
                    obj.insert("estimated_zero".into(), json!(s.estimated_zero_on_observed));
                    if let Some(mean) = s.weighted_mean_exposure_ratio {
                        obj.insert("weighted_mean_exposure_ratio".into(), json!(mean));
                    }
                }
                support.push(row);
            }
        }
        let ratio_absence = self.risk_ratio.is_none().then_some(
            if self.config.outcome_kind == OutcomeKind::Binary || self.config.request_risk_ratio {
                "ratio_missing_from_report"
            } else {
                "ratio_not_requested"
            },
        );
        let waves = match self.schema_version {
            1 => 2,
            2 => self
                .occasions
                .filter(|t| (1..=margot_data::MAX_OCCASIONS).contains(t))
                .ok_or_else(|| io::Error::other("invalid report occasion count"))?,
            _ => return Err(io::Error::other("unsupported run report version")),
        };
        if [
            self.natural_factors.support.len(),
            self.shift_factors.support.len(),
        ] != [waves; 2]
            || self
                .policy_images
                .iter()
                .any(|p| matches!(p,MultiWavePolicyImages::ByOccasion(v) if v.len()!=waves))
        {
            return Err(io::Error::other(
                "occasion count differs from report dimensions",
            ));
        }
        let mut learning = shared_learning_rows.to_vec();
        learning.extend(learning_rows(
            &self.learning,
            &self.learning_libraries,
            LearningMode::Paired,
        )?);
        let mut summary = json!({
            "report_type": "run",
            "schema_version": self.schema_version,
            "status": self.status,
            "trim": trim.value(),
            "regularisation_status": status,
            "regularisation_note": note,
            "domain": self.domain,
            "policy_images": self.policy_images,
            "policy_kind": self.policy_kind,
            "resolved_policies": self.resolved_policies,
            "exposure_law_digests": self.exposure_law_digests,
            "estimates": estimates,
            "risk_ratio": self.risk_ratio,
            "risk_ratio_absence_reason": ratio_absence,
            "support": support,
            "learning": learning,
            "degraded_exposure_laws": self.degraded_exposure_laws,
            "degraded_nuisance_laws": self.degraded_nuisance_laws,
            "nuisance_audit_performed": self.nuisance_audit_performed,
            "failed_candidate_count": self.failed_candidate_count,
            "combiner_fallback_count": self.combiner_fallback_count,
            "min_exposure_prob": self.min_exposure_prob,
            "min_policy_destination_prob": self.min_policy_destination_prob,
            "min_observation_prob": self.min_observation_prob,
            "max_fraction_positive_above_cap": self.max_fraction_positive_above_cap,
            "trim_binding_warning": self.trim_binding_warning,
            "interval_status": interval_status,
            "timings": self.timings,
        });
        if let Some(unit) = self.sampling_unit {
            summary["sampling_unit"] = json!(unit);
        }
        if let Some(d) = self.cohort_digest.as_deref() {
            summary["cohort_digest"] = json!(d);
        }
        if let Some(d) = self.fold_digest.as_deref() {
            summary["fold_digest"] = json!(d);
        }
        if let Some(units) = self.independent_units {
            summary["independent_units"] = json!(units);
        }
        if let Some(first) = self.natural_factors.support.first() {
            summary["n_participants"] = json!(first.reached);
        }
        if !trim.scope().is_pooled_all() {
            summary["trim_scope"] = json!(trim.scope());
        }
        if self.schema_version == 2 {
            summary["occasions"] = json!(waves);
            summary["nesting_mode"] = json!(self.nesting_mode);
            if let Some(req) = self.requested_nesting_depth {
                summary["requested_nesting_depth"] = json!(req);
            }
            let depth = self.effective_nesting_depth.ok_or_else(|| {
                io::Error::other("schema-v2 run report requires effective_nesting_depth")
            })?;
            summary["effective_nesting_depth"] = json!(depth);
            if let Some(bound) = self.chain_bound {
                summary["chain_bound"] = json!(bound);
            }
        }
        Ok(summary)
    }
}

impl<T: Serialize> SingleArmRunView<T> {
    fn summary(&self) -> io::Result<Value> {
        self.summary_with_shared(&[])
    }

    fn summary_with_shared(&self, shared_learning_rows: &[Value]) -> io::Result<Value> {
        if self.estimation_mode != ModeField::SingleArm {
            return Err(io::Error::other(
                "single-arm report requires estimation_mode = single_arm",
            ));
        }
        if self.schema_version != 2 {
            return Err(io::Error::other(
                "single-arm report requires schema_version = 2",
            ));
        }
        if self.natural
            || self.shift
            || self.contrast
            || self.arm_covariance
            || self.risk_ratio
            || self.policy_images
            || self.natural_factors
            || self.shift_factors
        {
            return Err(io::Error::other("single-arm report contains paired fields"));
        }
        if self.config.request_risk_ratio {
            return Err(io::Error::other(
                "single-arm report cannot set request_risk_ratio = true",
            ));
        }
        let waves = self
            .occasions
            .filter(|t| (1..=margot_data::MAX_OCCASIONS).contains(t))
            .ok_or_else(|| io::Error::other("invalid single-arm report occasion count"))?;
        if self.policy_factors.support.len() != waves
            || matches!(&self.policy_image, MultiWavePolicyImages::ByOccasion(v) if v.len() != waves)
        {
            return Err(io::Error::other(
                "occasion count differs from single-arm report dimensions",
            ));
        }
        let trim = self.config.trim;
        let status = self.regularisation_status.unwrap_or_else(|| trim.status());
        let note = self.regularisation_note.as_deref().or_else(|| {
            self.regularisation_status
                .and_then(RegularisationStatus::note)
        });
        let scale = match self.config.outcome_kind {
            OutcomeKind::Binary => "risk",
            OutcomeKind::Continuous => "outcome",
        };
        let mut row = estimate(
            "policy",
            Some(self.policy.point),
            self.policy.standard_error,
            self.policy.confidence_interval,
            scale,
            &self.interval_unavailable_reasons,
        );
        let interval_status = self.interval_status.as_deref().unwrap_or_else(|| {
            if self.policy.standard_error.is_none() {
                "unavailable"
            } else if self.trim_binding_warning {
                "approximate_binding_trim"
            } else {
                "nominal"
            }
        });
        row["trim"] = json!(trim.value());
        row["regularisation_status"] = json!(status);
        row["regularisation_note"] = json!(note);
        let row_interval_status = if row["interval_available"].as_bool() != Some(true) {
            "unavailable"
        } else if interval_status == "approximate_binding_trim" || self.trim_binding_warning {
            "approximate_binding_trim"
        } else {
            "nominal"
        };
        row["interval_status"] = json!(row_interval_status);
        let Value::Object(fields) = serde_json::to_value(&self.policy.diagnostics)? else {
            unreachable!("estimate diagnostics serialise as an object");
        };
        row.as_object_mut()
            .expect("estimate row object")
            .extend(fields);
        let estimates = vec![row];
        let mut support = Vec::with_capacity(waves);
        for (i, s) in self.policy_factors.support.iter().enumerate() {
            let mut row = json!({
                "arm": "policy",
                "occasion": i + 1,
                "reached": s.reached,
                "observed": s.observed,
                "zero_observed_mass": s.zero_observed_mass,
                "positive_above_cap": s.positive_above_cap,
                "unreached": s.unreached,
                "reached_censored": s.reached_censored,
                "policy_zero": s.policy_zero_on_observed,
                "positive": s.positive,
                "exposure_outside_fraction": s.exposure_ratio_outside_fraction,
                "raw_joint_outside_fraction": s.raw_joint_outside_fraction,
                "effective_sample_size": s.effective_sample_size,
                "cap_threshold": s.cap_threshold.or(self.policy_factors.threshold),
                "fraction_positive_above_cap": s.fraction_positive_above_cap,
                "retained_factor_mass_fraction": s.retained_factor_mass_fraction.or(
                    (!trim.is_trimmed() && s.positive > 0).then_some(1.0)
                ),
                "skipped_identity_exposure_law": s.skipped_identity_exposure_law,
            });
            if s.estimated_zero_on_observed > 0 || s.weighted_mean_exposure_ratio.is_some() {
                let obj = row.as_object_mut().expect("support row object");
                obj.insert("estimated_zero".into(), json!(s.estimated_zero_on_observed));
                if let Some(mean) = s.weighted_mean_exposure_ratio {
                    obj.insert("weighted_mean_exposure_ratio".into(), json!(mean));
                }
            }
            support.push(row);
        }
        let mut learning = shared_learning_rows.to_vec();
        learning.extend(learning_rows(
            &self.learning,
            &self.learning_libraries,
            LearningMode::SingleArm,
        )?);
        let estimate_out_of_range = self.config.outcome_kind == OutcomeKind::Binary
            && !(0.0..=1.0).contains(&self.policy.point);
        let depth = self.effective_nesting_depth.ok_or_else(|| {
            io::Error::other("schema-v2 single-arm run report requires effective_nesting_depth")
        })?;
        let mut summary = json!({
            "report_type": "run",
            "schema_version": self.schema_version,
            "estimation_mode": "single_arm",
            "status": self.status,
            "trim": trim.value(),
            "regularisation_status": status,
            "regularisation_note": note,
            "domain": self.domain,
            "policy_image": self.policy_image,
            "policy_kind": self.policy_kind,
            "resolved_policies": self.resolved_policies,
            "exposure_law_digests": self.exposure_law_digests,
            "estimate_out_of_range": estimate_out_of_range,
            "estimates": estimates,
            "risk_ratio": Value::Null,
            "risk_ratio_absence_reason": "single_arm_no_comparator",
            "support": support,
            "learning": learning,
            "degraded_exposure_laws": self.degraded_exposure_laws,
            "degraded_nuisance_laws": self.degraded_nuisance_laws,
            "nuisance_audit_performed": self.nuisance_audit_performed,
            "failed_candidate_count": self.failed_candidate_count,
            "combiner_fallback_count": self.combiner_fallback_count,
            "min_exposure_prob": self.min_exposure_prob,
            "min_policy_destination_prob": self.min_policy_destination_prob,
            "min_observation_prob": self.min_observation_prob,
            "max_fraction_positive_above_cap": self.max_fraction_positive_above_cap,
            "trim_binding_warning": self.trim_binding_warning,
            "interval_status": interval_status,
            "timings": self.timings,
            "occasions": waves,
            "nesting_mode": self.nesting_mode,
            "effective_nesting_depth": depth,
        });
        if let Some(unit) = self.sampling_unit {
            summary["sampling_unit"] = json!(unit);
        }
        if let Some(d) = self.cohort_digest.as_deref() {
            summary["cohort_digest"] = json!(d);
        }
        if let Some(d) = self.fold_digest.as_deref() {
            summary["fold_digest"] = json!(d);
        }
        if let Some(units) = self.independent_units {
            summary["independent_units"] = json!(units);
        }
        if let Some(first) = self.policy_factors.support.first() {
            summary["n_participants"] = json!(first.reached);
        }
        if let Some(req) = self.requested_nesting_depth {
            summary["requested_nesting_depth"] = json!(req);
        }
        if let Some(bound) = self.chain_bound {
            summary["chain_bound"] = json!(bound);
        }
        if !trim.scope().is_pooled_all() {
            summary["trim_scope"] = json!(trim.scope());
        }
        Ok(summary)
    }
}

#[derive(Deserialize)]
struct BatchView<T> {
    #[serde(default, deserialize_with = "estimation_mode_field")]
    estimation_mode: ModeField,
    shared_laws_digest: String,
    #[serde(default)]
    exposure_law_digests: Vec<String>,
    #[serde(default)]
    policy_kind: Value,
    waves: Option<usize>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    shared_learning_libraries: Vec<Vec<crate::ensemble::Candidate>>,
    #[serde(default)]
    shared_learning: Vec<Learning>,
    outcomes: BTreeMap<String, RunView<T>>,
    #[serde(default)]
    failed_outcomes: BTreeMap<String, crate::BatchOutcomeFailure>,
    batch_timings: Option<BatchTimings>,
    trim: Option<f64>,
    #[serde(default)]
    trim_scope: Option<TrimScope>,
    regularisation_status: Option<RegularisationStatus>,
    regularisation_note: Option<String>,
}

impl<T: Serialize> BatchView<T> {
    fn summary(self, version: u32) -> io::Result<Value> {
        if self.estimation_mode != ModeField::Absent {
            return Err(io::Error::other(
                "paired batch report must not declare estimation_mode",
            ));
        }
        let waves = if version == 1 {
            2
        } else {
            self.waves
                .ok_or_else(|| io::Error::other("missing batch wave count"))?
        };
        let first = self
            .outcomes
            .first_key_value()
            .ok_or_else(|| io::Error::other("batch has no outcomes"))?
            .1;
        let trim = self.trim.unwrap_or_else(|| first.config.trim.value());
        let trim_scope = self.trim_scope.unwrap_or_else(|| first.config.trim.scope());
        let status = self
            .regularisation_status
            .unwrap_or_else(|| first.config.trim.status());
        let note = self.regularisation_note.as_deref().or_else(|| {
            self.regularisation_status
                .and_then(RegularisationStatus::note)
        });
        let shared_rows = learning_rows(
            &self.shared_learning,
            &self.shared_learning_libraries,
            LearningMode::Paired,
        )?;
        let mut outcomes = BTreeMap::new();
        for (name, run) in self.outcomes {
            if run.schema_version != version || (version == 2 && run.occasions != Some(waves)) {
                return Err(io::Error::other(format!(
                    "inconsistent report dimensions for {name:?}"
                )));
            }
            outcomes.insert(name, run.summary_with_shared(&shared_rows)?);
        }
        let batch_status = match self.status.as_deref() {
            Some("partial") => "partial",
            Some("completed") | None if self.failed_outcomes.is_empty() => "completed",
            Some("completed") | None => "partial",
            Some(other) => {
                return Err(io::Error::other(format!(
                    "unknown batch report status {other:?}"
                )))
            }
        };
        let mut summary = json!({
            "report_type": "batch", "status": batch_status, "schema_version": version, "waves": waves,
            "trim": trim, "regularisation_status": status, "regularisation_note": note,
            "shared_laws_digest": self.shared_laws_digest, "outcomes": outcomes,
            "failed_outcomes": self.failed_outcomes, "batch_timings": self.batch_timings,
            "exposure_law_digests": self.exposure_law_digests, "policy_kind": self.policy_kind,
        });
        if !trim_scope.is_pooled_all() {
            summary["trim_scope"] = json!(trim_scope);
        }
        Ok(summary)
    }
}

#[derive(Deserialize)]
struct SingleArmBatchView<T> {
    #[serde(default, deserialize_with = "estimation_mode_field")]
    estimation_mode: ModeField,
    shared_laws_digest: String,
    #[serde(default)]
    exposure_law_digests: Vec<String>,
    #[serde(default)]
    policy_kind: Value,
    waves: Option<usize>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    shared_learning_libraries: Vec<Vec<crate::ensemble::Candidate>>,
    #[serde(default)]
    shared_learning: Vec<Learning>,
    outcomes: BTreeMap<String, SingleArmRunView<T>>,
    #[serde(default)]
    failed_outcomes: BTreeMap<String, crate::BatchOutcomeFailure>,
    batch_timings: Option<BatchTimings>,
    trim: Option<f64>,
    #[serde(default)]
    trim_scope: Option<TrimScope>,
    regularisation_status: Option<RegularisationStatus>,
    regularisation_note: Option<String>,
}

impl<T: Serialize> SingleArmBatchView<T> {
    fn summary(self, version: u32) -> io::Result<Value> {
        if self.estimation_mode != ModeField::SingleArm || version != 2 {
            return Err(io::Error::other(
                "single-arm batch report requires schema_version = 2 and estimation_mode = single_arm",
            ));
        }
        let waves = self
            .waves
            .filter(|w| (1..=margot_data::MAX_OCCASIONS).contains(w))
            .ok_or_else(|| io::Error::other("invalid single-arm batch wave count"))?;
        let first = self
            .outcomes
            .first_key_value()
            .ok_or_else(|| io::Error::other("batch has no outcomes"))?
            .1;
        let trim = self.trim.unwrap_or_else(|| first.config.trim.value());
        let trim_scope = self.trim_scope.unwrap_or_else(|| first.config.trim.scope());
        let status = self
            .regularisation_status
            .unwrap_or_else(|| first.config.trim.status());
        let note = self.regularisation_note.as_deref().or_else(|| {
            self.regularisation_status
                .and_then(RegularisationStatus::note)
        });
        let shared_rows = learning_rows(
            &self.shared_learning,
            &self.shared_learning_libraries,
            LearningMode::SingleArm,
        )?;
        let mut outcomes = BTreeMap::new();
        for (name, run) in self.outcomes {
            if run.schema_version != version
                || run.estimation_mode != ModeField::SingleArm
                || run.occasions != Some(waves)
            {
                return Err(io::Error::other(format!(
                    "inconsistent single-arm report dimensions for {name:?}"
                )));
            }
            outcomes.insert(name, run.summary_with_shared(&shared_rows)?);
        }
        let batch_status = match self.status.as_deref() {
            Some("partial") => "partial",
            Some("completed") | None if self.failed_outcomes.is_empty() => "completed",
            Some("completed") | None => "partial",
            Some(other) => {
                return Err(io::Error::other(format!(
                    "unknown batch report status {other:?}"
                )))
            }
        };
        let mut summary = json!({
            "report_type": "batch", "estimation_mode": "single_arm", "status": batch_status,
            "schema_version": version, "waves": waves,
            "trim": trim, "regularisation_status": status, "regularisation_note": note,
            "shared_laws_digest": self.shared_laws_digest, "outcomes": outcomes,
            "failed_outcomes": self.failed_outcomes, "batch_timings": self.batch_timings,
            "exposure_law_digests": self.exposure_law_digests, "policy_kind": self.policy_kind,
        });
        if !trim_scope.is_pooled_all() {
            summary["trim_scope"] = json!(trim_scope);
        }
        Ok(summary)
    }
}

#[derive(Serialize)]
#[serde(transparent)]
pub struct Summary(Value);

/// Read only the reporting fields. Reject unknown versions before interpreting them.
#[derive(Deserialize)]
struct PositivityView {
    status: String,
    report_detail: crate::ReportDetail,
    #[serde(default)]
    exposure_type: Option<String>,
    cohort_digest: String,
    fold_digest: String,
    domain: Vec<i32>,
    baseline: Value,
    exposure_law_digests: Vec<String>,
    exposure_laws: Vec<Value>,
    observation_laws: Option<Vec<Value>>,
    policies: BTreeMap<String, PositivityPolicyView>,
    #[serde(default)]
    degraded_exposure_laws: Vec<crate::ensemble::DegradedExposureLaw>,
    #[serde(default)]
    degraded_nuisance_laws: Vec<crate::ensemble::DegradedExposureLaw>,
    learning: Vec<Learning>,
    timings: Option<Value>,
}

#[derive(Deserialize, Serialize)]
struct PositivityPolicyView {
    policy: margot_data::ResolvedPolicy,
    policy_kind: String,
    blocking_reasons: Vec<String>,
    occasions: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    paired_contrast: Option<Value>,
    preview_cap: Option<Value>,
}

impl PositivityView {
    fn summary(self) -> io::Result<Value> {
        let mut out = json!({
            "report_type": "positivity", "schema_version": 1, "status": self.status,
            "report_detail": self.report_detail, "cohort_digest": self.cohort_digest,
            "fold_digest": self.fold_digest, "domain": self.domain, "baseline": self.baseline,
            "exposure_law_digests": self.exposure_law_digests,
            "exposure_laws": self.exposure_laws, "observation_laws": self.observation_laws,
            "policies": self.policies,
            "degraded_exposure_laws": self.degraded_exposure_laws,
            "degraded_nuisance_laws": self.degraded_nuisance_laws,
            "learning": learning_rows(&self.learning, &[], LearningMode::SharedOnly)?, "timings": self.timings,
        });
        if let Some(et) = self.exposure_type {
            out["exposure_type"] = Value::String(et);
        }
        Ok(out)
    }
}

pub fn summary(bytes: &[u8]) -> io::Result<Summary> {
    summary_from_reader(io::Cursor::new(bytes))
}

#[derive(Clone, Copy)]
enum SniffedKind {
    Positivity(u32),
    Plan(u32),
    Batch(u32),
    Run(u32),
}

#[derive(Clone, Copy)]
struct SniffedHeader {
    kind: SniffedKind,
    estimation_mode: ModeField,
}

/// Sniff top-level header keys from the first 16 KiB of a JSON report so multi-GB Full-detail
/// batch reports are parsed in a single streaming pass without a full-file Header pre-scan.
fn sniff_report_header(prefix: &[u8]) -> Option<SniffedHeader> {
    let mut i = 0usize;
    let len = prefix.len();
    let skip_ws = |idx: &mut usize| {
        while *idx < len && prefix[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    let read_string = |idx: &mut usize| -> Option<String> {
        if *idx >= len || prefix[*idx] != b'"' {
            return None;
        }
        *idx += 1;
        let start = *idx;
        let mut escaped = false;
        while *idx < len {
            let b = prefix[*idx];
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                let s = std::str::from_utf8(&prefix[start..*idx]).ok()?.to_owned();
                *idx += 1;
                return Some(s);
            }
            *idx += 1;
        }
        None
    };
    let skip_value = |idx: &mut usize| -> Option<()> {
        skip_ws(idx);
        if *idx >= len {
            return None;
        }
        match prefix[*idx] {
            b'"' => {
                let _ = read_string(idx)?;
                Some(())
            }
            b'{' | b'[' => {
                let mut depth = 0usize;
                let mut in_str = false;
                let mut escaped = false;
                while *idx < len {
                    let b = prefix[*idx];
                    *idx += 1;
                    if in_str {
                        if escaped {
                            escaped = false;
                        } else if b == b'\\' {
                            escaped = true;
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
                        prefix[*idx],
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
    if i >= len || prefix[i] != b'{' {
        return None;
    }
    i += 1;
    let mut schema_version: Option<u32> = None;
    let mut report_type: Option<String> = None;
    let mut estimation_mode = ModeField::Absent;
    let mut has_planner = false;
    let mut has_engine = false;
    let mut has_outcomes = false;
    let mut has_single_marker = false;

    loop {
        skip_ws(&mut i);
        if i >= len || prefix[i] == b'}' {
            break;
        }
        let Some(key) = read_string(&mut i) else {
            break;
        };
        if key.contains('\\') {
            return None;
        }
        skip_ws(&mut i);
        if i >= len || prefix[i] != b':' {
            break;
        }
        i += 1;
        skip_ws(&mut i);
        match key.as_str() {
            "schema_version" => {
                let start = i;
                while i < len && prefix[i].is_ascii_digit() {
                    i += 1;
                }
                if i == start {
                    break;
                }
                schema_version = std::str::from_utf8(&prefix[start..i]).ok()?.parse().ok();
            }
            "report_type" => {
                report_type = read_string(&mut i);
            }
            "estimation_mode" => {
                let s = read_string(&mut i)?;
                if s.contains('\\') {
                    return None;
                }
                estimation_mode = match s.as_str() {
                    "single_arm" => ModeField::SingleArm,
                    "survival_paired" => ModeField::SurvivalPaired,
                    "survival_single_arm" => ModeField::SurvivalSingleArm,
                    _ => ModeField::Invalid,
                };
            }
            "planner_version" => {
                has_planner = true;
                if skip_value(&mut i).is_none() {
                    break;
                }
            }
            "engine_version" => {
                has_engine = true;
                if skip_value(&mut i).is_none() {
                    break;
                }
            }
            "outcomes" => {
                has_outcomes = true;
                // No need to skip the giant outcomes map once we know it is a batch report!
                break;
            }
            "occasions" | "cohort_digest" | "inference_convention" => {
                has_single_marker = true;
                if skip_value(&mut i).is_none() {
                    break;
                }
            }
            _ => {
                if skip_value(&mut i).is_none() {
                    break;
                }
            }
        }
        skip_ws(&mut i);
        if i < len && prefix[i] == b',' {
            i += 1;
        }
    }

    let version = schema_version?;
    if report_type.as_deref() == Some("positivity") {
        return Some(SniffedHeader {
            kind: SniffedKind::Positivity(version),
            estimation_mode,
        });
    }
    if has_planner && !has_engine {
        return Some(SniffedHeader {
            kind: SniffedKind::Plan(version),
            estimation_mode,
        });
    }
    if has_engine && !has_planner {
        if has_outcomes {
            return Some(SniffedHeader {
                kind: SniffedKind::Batch(version),
                estimation_mode,
            });
        }
        if has_single_marker {
            return Some(SniffedHeader {
                kind: SniffedKind::Run(version),
                estimation_mode,
            });
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProjectionOptions<'a> {
    pub include_eif: bool,
    pub include_stage_predictions: bool,
    pub include_scores: bool,
    pub only_outcome: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FilterOptions<'a> {
    include_eif: bool,
    include_stage_predictions: bool,
    include_scores: bool,
    header_only: bool,
    validate_root_mode: bool,
    allow_single_arm: bool,
    require_single_arm: bool,
    allow_survival: bool,
    only_outcome: Option<&'a str>,
}

impl FilterOptions<'static> {
    const COMPACT: Self = Self {
        include_eif: false,
        include_stage_predictions: false,
        include_scores: false,
        header_only: false,
        validate_root_mode: false,
        allow_single_arm: true,
        require_single_arm: false,
        allow_survival: true,
        only_outcome: None,
    };

    const HEADER_ONLY: Self = Self {
        include_eif: false,
        include_stage_predictions: false,
        include_scores: false,
        header_only: true,
        validate_root_mode: false,
        allow_single_arm: true,
        require_single_arm: false,
        allow_survival: true,
        only_outcome: None,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilterContainer {
    Root,
    OutcomesMap,
    RunObj,
    FactorsObj,
    LearningObj,
    CandidateObj,
    EstimateObj,
    SurvivalHorizonObj,
    SurvivalLinearObj,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilterAction {
    Skip,
    ReplaceTrue,
    Copy,
    DescendObject(FilterContainer),
    DescendArray(FilterContainer),
}

fn filter_field_action(container: FilterContainer, key: &str, opts: FilterOptions) -> FilterAction {
    let keep_stage = opts.include_stage_predictions;
    let keep_outer = opts.include_stage_predictions || opts.include_scores;
    let is_projection = opts.include_eif || opts.include_stage_predictions || opts.include_scores;
    match container {
        FilterContainer::Root if opts.header_only => match key {
            "schema_version" | "report_type" | "planner_version" | "engine_version"
            | "estimation_mode" => FilterAction::Copy,
            "outcomes" => FilterAction::ReplaceTrue,
            _ => FilterAction::Skip,
        },
        FilterContainer::Root => match key {
            "cross_fitted_laws" | "training_factors" => FilterAction::Skip,
            "outer_membership" => {
                if keep_outer {
                    FilterAction::Copy
                } else {
                    FilterAction::Skip
                }
            }
            "stage_predictions" => {
                if keep_stage {
                    FilterAction::Copy
                } else if is_projection {
                    FilterAction::Skip
                } else {
                    FilterAction::ReplaceTrue
                }
            }
            "outcomes" => FilterAction::DescendObject(FilterContainer::OutcomesMap),
            "natural_factors" | "shift_factors" | "policy_factors" => {
                FilterAction::DescendObject(FilterContainer::FactorsObj)
            }
            "learning" | "shared_learning" => {
                FilterAction::DescendArray(FilterContainer::LearningObj)
            }
            "natural" | "shift" | "contrast" | "policy" => {
                FilterAction::DescendObject(FilterContainer::EstimateObj)
            }
            "horizon_results" => FilterAction::DescendArray(FilterContainer::SurvivalHorizonObj),
            "rmtl" | "rmst" => FilterAction::DescendObject(FilterContainer::SurvivalLinearObj),
            _ => FilterAction::Copy,
        },
        // Keys in `outcomes` are arbitrary user outcome labels: never skip them unless filtered by --outcome.
        FilterContainer::OutcomesMap => {
            if opts.only_outcome.is_some_and(|want| key != want) {
                FilterAction::Skip
            } else {
                FilterAction::DescendObject(FilterContainer::RunObj)
            }
        }
        FilterContainer::RunObj => match key {
            "cross_fitted_laws" | "training_factors" => FilterAction::Skip,
            "outer_membership" => {
                if keep_outer {
                    FilterAction::Copy
                } else {
                    FilterAction::Skip
                }
            }
            "stage_predictions" => {
                if keep_stage {
                    FilterAction::Copy
                } else if is_projection {
                    FilterAction::Skip
                } else {
                    FilterAction::ReplaceTrue
                }
            }
            "natural_factors" | "shift_factors" | "policy_factors" => {
                FilterAction::DescendObject(FilterContainer::FactorsObj)
            }
            "learning" => FilterAction::DescendArray(FilterContainer::LearningObj),
            "natural" | "shift" | "contrast" | "policy" => {
                FilterAction::DescendObject(FilterContainer::EstimateObj)
            }
            "horizon_results" => FilterAction::DescendArray(FilterContainer::SurvivalHorizonObj),
            "rmtl" | "rmst" => FilterAction::DescendObject(FilterContainer::SurvivalLinearObj),
            _ => FilterAction::Copy,
        },
        FilterContainer::FactorsObj => match key {
            "raw_joint" | "raw_exposure_ratios" => FilterAction::Skip,
            _ => FilterAction::Copy,
        },
        FilterContainer::LearningObj => match key {
            "inner_membership" | "fold_membership" | "validation_predictions" => FilterAction::Skip,
            "candidates" => FilterAction::DescendArray(FilterContainer::CandidateObj),
            _ => FilterAction::Copy,
        },
        FilterContainer::CandidateObj => match key {
            "fits" | "validation_predictions" => FilterAction::Skip,
            _ => FilterAction::Copy,
        },
        FilterContainer::EstimateObj => match key {
            "augmented_outcome" if !opts.include_scores => FilterAction::Skip,
            "participant_d" | "unit_d" | "unit_u" if !opts.include_eif => FilterAction::Skip,
            _ => FilterAction::Copy,
        },
        FilterContainer::SurvivalHorizonObj => match key {
            "shifted_ci" | "natural_ci" | "contrast_ci" | "policy_ci" => {
                FilterAction::DescendObject(FilterContainer::EstimateObj)
            }
            _ => FilterAction::Copy,
        },
        FilterContainer::SurvivalLinearObj => match key {
            "shifted" | "natural" | "contrast" | "policy" => {
                FilterAction::DescendObject(FilterContainer::EstimateObj)
            }
            _ => FilterAction::Copy,
        },
    }
}

fn json_eof(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, msg)
}

fn json_invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn skip_ws<R: BufRead>(r: &mut R) -> io::Result<()> {
    loop {
        let buf = r.fill_buf()?;
        let len = buf.len();
        if len == 0 {
            return Ok(());
        }
        let mut i = 0;
        while i < len && buf[i].is_ascii_whitespace() {
            i += 1;
        }
        if i > 0 {
            r.consume(i);
        }
        if i < len {
            return Ok(());
        }
    }
}

fn peek_byte<R: BufRead>(r: &mut R) -> io::Result<Option<u8>> {
    Ok(r.fill_buf()?.first().copied())
}

fn expect_byte<R: BufRead>(r: &mut R, expected: u8) -> io::Result<()> {
    skip_ws(r)?;
    match peek_byte(r)? {
        Some(b) if b == expected => {
            r.consume(1);
            Ok(())
        }
        Some(_) => Err(json_invalid("unexpected JSON token")),
        None => Err(json_eof("unexpected EOF while reading JSON")),
    }
}

fn read_json_string_raw<R: BufRead>(r: &mut R, out: &mut Vec<u8>) -> io::Result<bool> {
    skip_ws(r)?;
    if peek_byte(r)? != Some(b'"') {
        return Err(json_invalid("expected JSON string key"));
    }
    r.consume(1);
    out.push(b'"');
    let mut esc = false;
    let mut has_escape = false;
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Err(json_eof("unexpected EOF inside JSON string"));
        }
        let mut i = 0;
        let len = buf.len();
        while i < len {
            let b = buf[i];
            i += 1;
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
                has_escape = true;
            } else if b == b'"' {
                out.extend_from_slice(&buf[..i]);
                r.consume(i);
                return Ok(has_escape);
            }
        }
        out.extend_from_slice(buf);
        r.consume(len);
    }
}

fn skip_value<R: BufRead>(r: &mut R) -> io::Result<()> {
    copy_value(r, &mut io::sink())
}

fn copy_string<R: BufRead, W: Write>(r: &mut R, w: &mut W) -> io::Result<()> {
    r.consume(1);
    w.write_all(b"\"")?;
    let mut esc = false;
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Err(json_eof("unexpected EOF inside JSON string"));
        }
        let mut i = 0;
        let len = buf.len();
        while i < len {
            let b = buf[i];
            i += 1;
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                w.write_all(&buf[..i])?;
                r.consume(i);
                return Ok(());
            }
        }
        w.write_all(buf)?;
        r.consume(len);
    }
}

fn copy_compound<R: BufRead, W: Write>(r: &mut R, w: &mut W, open: u8) -> io::Result<()> {
    r.consume(1);
    w.write_all(&[open])?;
    let mut stack: Vec<u8> = Vec::with_capacity(16);
    stack.push(if open == b'{' { b'}' } else { b']' });
    let mut in_str = false;
    let mut esc = false;
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Err(json_eof("unexpected EOF inside JSON compound value"));
        }
        let mut i = 0;
        let len = buf.len();
        while i < len {
            if in_str {
                while i < len {
                    let b = buf[i];
                    i += 1;
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                        break;
                    }
                }
            } else {
                while i < len {
                    let b = buf[i];
                    i += 1;
                    if b == b'"' {
                        in_str = true;
                        break;
                    } else if b == b'{' {
                        stack.push(b'}');
                    } else if b == b'[' {
                        stack.push(b']');
                    } else if b == b'}' || b == b']' {
                        if stack.pop() != Some(b) {
                            return Err(json_invalid("mismatched JSON delimiter"));
                        }
                        if stack.is_empty() {
                            w.write_all(&buf[..i])?;
                            r.consume(i);
                            return Ok(());
                        }
                    }
                }
            }
        }
        w.write_all(buf)?;
        r.consume(len);
    }
}

fn copy_primitive<R: BufRead, W: Write>(r: &mut R, w: &mut W) -> io::Result<()> {
    let mut copied_any = false;
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return if copied_any {
                Ok(())
            } else {
                Err(json_eof("unexpected EOF inside JSON primitive"))
            };
        }
        let mut i = 0;
        let len = buf.len();
        while i < len && !matches!(buf[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
            i += 1;
        }
        if i > 0 {
            copied_any = true;
            w.write_all(&buf[..i])?;
            r.consume(i);
        }
        if i < len {
            return if copied_any {
                Ok(())
            } else {
                Err(json_invalid("empty JSON value"))
            };
        }
    }
}

fn copy_value<R: BufRead, W: Write>(r: &mut R, w: &mut W) -> io::Result<()> {
    skip_ws(r)?;
    match peek_byte(r)? {
        Some(b'"') => copy_string(r, w),
        Some(open @ (b'{' | b'[')) => copy_compound(r, w, open),
        Some(b't' | b'f' | b'n' | b'-' | b'0'..=b'9') => copy_primitive(r, w),
        Some(_) => Err(json_invalid("invalid start of JSON value")),
        None => Err(json_eof("unexpected EOF before JSON value")),
    }
}

fn filter_array<R: BufRead, W: Write>(
    r: &mut R,
    w: &mut W,
    elem_kind: FilterContainer,
    opts: FilterOptions<'_>,
    matched_outcome: &mut bool,
) -> io::Result<()> {
    expect_byte(r, b'[')?;
    w.write_all(b"[")?;
    skip_ws(r)?;
    if peek_byte(r)? == Some(b']') {
        r.consume(1);
        w.write_all(b"]")?;
        return Ok(());
    }
    let mut first = true;
    loop {
        if !first {
            w.write_all(b",")?;
        }
        first = false;
        skip_ws(r)?;
        if peek_byte(r)? == Some(b'{') {
            filter_object(r, w, elem_kind, opts, matched_outcome)?;
        } else {
            copy_value(r, w)?;
        }
        skip_ws(r)?;
        match peek_byte(r)? {
            Some(b',') => {
                r.consume(1);
                skip_ws(r)?;
                if peek_byte(r)? == Some(b']') {
                    return Err(json_invalid("trailing comma in JSON array"));
                }
            }
            Some(b']') => {
                r.consume(1);
                w.write_all(b"]")?;
                return Ok(());
            }
            Some(_) => return Err(json_invalid("expected ',' or ']' in JSON array")),
            None => return Err(json_eof("unexpected EOF in JSON array")),
        }
    }
}

fn filter_object<R: BufRead, W: Write>(
    r: &mut R,
    w: &mut W,
    container: FilterContainer,
    opts: FilterOptions<'_>,
    matched_outcome: &mut bool,
) -> io::Result<()> {
    expect_byte(r, b'{')?;
    w.write_all(b"{")?;
    skip_ws(r)?;
    if peek_byte(r)? == Some(b'}') {
        r.consume(1);
        if opts.validate_root_mode
            && container == FilterContainer::RunObj
            && opts.require_single_arm
        {
            return Err(io::Error::other(
                "single-arm batch outcome must declare estimation_mode = single_arm",
            ));
        }
        w.write_all(b"}")?;
        return Ok(());
    }
    let validate_mode = opts.validate_root_mode
        && matches!(container, FilterContainer::Root | FilterContainer::RunObj);
    let mut seen_schema: Option<u32> = None;
    let mut seen_mode = ModeField::Absent;
    let mut emitted_any = false;
    let mut key_buf = Vec::with_capacity(64);
    loop {
        key_buf.clear();
        let has_escape = read_json_string_raw(r, &mut key_buf)?;
        let key: Cow<'_, str> = if !has_escape {
            Cow::Borrowed(
                std::str::from_utf8(&key_buf[1..key_buf.len() - 1])
                    .map_err(|_| json_invalid("invalid UTF-8 in JSON key"))?,
            )
        } else {
            Cow::Owned(
                serde_json::from_slice::<String>(&key_buf)
                    .map_err(|_| json_invalid("invalid escape in JSON key"))?,
            )
        };
        expect_byte(r, b':')?;
        skip_ws(r)?;
        if validate_mode && key.as_ref() == "schema_version" {
            let mut val_buf = Vec::with_capacity(16);
            copy_value(r, &mut val_buf)?;
            seen_schema = serde_json::from_slice::<u32>(&val_buf).ok();
            if emitted_any {
                w.write_all(b",")?;
            }
            emitted_any = true;
            w.write_all(&key_buf)?;
            w.write_all(b":")?;
            w.write_all(&val_buf)?;
        } else if validate_mode && key.as_ref() == "estimation_mode" {
            let mut val_buf = Vec::with_capacity(32);
            copy_value(r, &mut val_buf)?;
            let parsed: Result<String, _> = serde_json::from_slice(&val_buf);
            let parsed_mode = match parsed.as_deref() {
                Ok("single_arm") => ModeField::SingleArm,
                Ok("survival_paired") => ModeField::SurvivalPaired,
                Ok("survival_single_arm") => ModeField::SurvivalSingleArm,
                _ => return Err(io::Error::other("unsupported estimation_mode in report")),
            };
            if parsed_mode == ModeField::SingleArm && !opts.allow_single_arm {
                return Err(io::Error::other(
                    "single-arm report requires schema_version 2",
                ));
            }
            if matches!(
                parsed_mode,
                ModeField::SurvivalPaired | ModeField::SurvivalSingleArm
            ) && (container != FilterContainer::Root || !opts.allow_survival)
            {
                return Err(io::Error::other(
                    "unsupported survival report schema version",
                ));
            }
            seen_mode = parsed_mode;
            if emitted_any {
                w.write_all(b",")?;
            }
            emitted_any = true;
            w.write_all(&key_buf)?;
            w.write_all(b":")?;
            w.write_all(&val_buf)?;
        } else {
            match filter_field_action(container, key.as_ref(), opts) {
                FilterAction::Skip => {
                    skip_value(r)?;
                }
                FilterAction::ReplaceTrue => {
                    if emitted_any {
                        w.write_all(b",")?;
                    }
                    emitted_any = true;
                    w.write_all(&key_buf)?;
                    w.write_all(b":true")?;
                    skip_value(r)?;
                }
                FilterAction::Copy => {
                    if emitted_any {
                        w.write_all(b",")?;
                    }
                    emitted_any = true;
                    w.write_all(&key_buf)?;
                    w.write_all(b":")?;
                    copy_value(r, w)?;
                }
                FilterAction::DescendObject(child) => {
                    if container == FilterContainer::OutcomesMap
                        && opts.only_outcome.is_some_and(|want| key.as_ref() == want)
                    {
                        *matched_outcome = true;
                    }
                    if emitted_any {
                        w.write_all(b",")?;
                    }
                    emitted_any = true;
                    w.write_all(&key_buf)?;
                    w.write_all(b":")?;
                    if peek_byte(r)? == Some(b'{') {
                        filter_object(r, w, child, opts, matched_outcome)?;
                    } else if opts.validate_root_mode && child == FilterContainer::RunObj {
                        return Err(json_invalid("expected outcome report object"));
                    } else {
                        copy_value(r, w)?;
                    }
                }
                FilterAction::DescendArray(elem) => {
                    if emitted_any {
                        w.write_all(b",")?;
                    }
                    emitted_any = true;
                    w.write_all(&key_buf)?;
                    w.write_all(b":")?;
                    if peek_byte(r)? == Some(b'[') {
                        filter_array(r, w, elem, opts, matched_outcome)?;
                    } else {
                        copy_value(r, w)?;
                    }
                }
            }
        }
        skip_ws(r)?;
        match peek_byte(r)? {
            Some(b',') => {
                r.consume(1);
                skip_ws(r)?;
                if peek_byte(r)? == Some(b'}') {
                    return Err(json_invalid("trailing comma in JSON object"));
                }
            }
            Some(b'}') => {
                r.consume(1);
                if validate_mode {
                    if seen_mode == ModeField::SingleArm && seen_schema != Some(2) {
                        return Err(io::Error::other(
                            "single-arm report requires schema_version 2",
                        ));
                    }
                    if matches!(
                        seen_mode,
                        ModeField::SurvivalPaired | ModeField::SurvivalSingleArm
                    ) && seen_schema != Some(crate::SURVIVAL_SCHEMA)
                    {
                        return Err(io::Error::other(
                            "unsupported survival report schema version",
                        ));
                    }
                    if container == FilterContainer::RunObj
                        && (seen_mode == ModeField::SingleArm) != opts.require_single_arm
                    {
                        return Err(io::Error::other(
                            "batch outcome estimation_mode does not match batch header",
                        ));
                    }
                }
                w.write_all(b"}")?;
                return Ok(());
            }
            Some(_) => return Err(json_invalid("expected ',' or '}' in JSON object")),
            None => return Err(json_eof("unexpected EOF in JSON object")),
        }
    }
}

fn filter_report_json<R: BufRead, W: Write>(
    r: &mut R,
    w: &mut W,
    opts: FilterOptions<'_>,
) -> io::Result<()> {
    skip_ws(r)?;
    let mut matched_outcome = false;
    filter_object(r, w, FilterContainer::Root, opts, &mut matched_outcome)?;
    skip_ws(r)?;
    if peek_byte(r)?.is_some() {
        return Err(json_invalid("trailing content after JSON report"));
    }
    if opts.only_outcome.is_some() && !matched_outcome {
        return Err(json_invalid("requested --outcome not found in report"));
    }
    Ok(())
}

fn read_prefix_and_sniff<R: io::Read + io::Seek>(
    reader: &mut R,
) -> io::Result<Option<SniffedHeader>> {
    let mut prefix = [0u8; 16 * 1024];
    let mut filled = 0usize;
    while filled < prefix.len() {
        let n = reader.read(&mut prefix[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    reader.rewind()?;
    Ok(sniff_report_header(&prefix[..filled]))
}

fn validate_projection_header(
    kind: SniffedKind,
    mode: ModeField,
) -> io::Result<(bool, bool, bool)> {
    if mode == ModeField::Invalid {
        return Err(io::Error::other("unsupported estimation_mode in report"));
    }
    match (kind, mode) {
        (SniffedKind::Positivity(1), ModeField::Absent)
        | (SniffedKind::Plan(margot_core::SCHEMA_VERSION | 2), ModeField::Absent)
        | (SniffedKind::Batch(RUN_SCHEMA), ModeField::Absent)
        | (SniffedKind::Run(RUN_SCHEMA), ModeField::Absent) => Ok((false, false, false)),
        (SniffedKind::Batch(2) | SniffedKind::Run(2), ModeField::Absent) => {
            Ok((true, false, false))
        }
        (SniffedKind::Batch(2) | SniffedKind::Run(2), ModeField::SingleArm) => {
            Ok((true, true, false))
        }
        (
            SniffedKind::Run(crate::SURVIVAL_SCHEMA),
            ModeField::SurvivalPaired | ModeField::SurvivalSingleArm,
        ) => Ok((false, false, true)),
        (SniffedKind::Positivity(_), ModeField::SingleArm) => Err(io::Error::other(
            "positivity report must not declare estimation_mode",
        )),
        (SniffedKind::Plan(_), ModeField::SingleArm) => Err(io::Error::other(
            "plan report must not declare estimation_mode",
        )),
        (SniffedKind::Batch(_) | SniffedKind::Run(_), ModeField::SingleArm) => Err(
            io::Error::other("single-arm report requires schema_version 2"),
        ),
        _ => Err(io::Error::other(
            "expected a version-1 or version-2 plan, positivity, or run report",
        )),
    }
}

impl PlanView {
    fn into_summary(self, version: u32) -> io::Result<Value> {
        if self.estimation_mode != ModeField::Absent {
            return Err(io::Error::other(
                "plan report must not declare estimation_mode",
            ));
        }
        let legacy = serde_json::from_value::<Trim>(self.canonical_request["study"].clone()).ok();
        let trim = self.trim.or_else(|| legacy.map(Trim::value));
        let trim_scope = self
            .trim_scope
            .or_else(|| legacy.map(Trim::scope))
            .filter(|s| !s.is_pooled_all());
        let status = self
            .regularisation_status
            .or_else(|| legacy.map(Trim::status));
        let mut summary = json!({
            "report_type": "plan",
            "schema_version": version,
            "status": self.status,
            "request_digest": self.request_digest,
            "trim": trim,
            "regularisation_status": status,
            "regularisation_note": self.regularisation_note.as_deref().or_else(|| self.regularisation_status.and_then(RegularisationStatus::note)),
            "axes": self.axes,
            "inference": self.inference,
            "task_counts": self.graph.map(|g| g.ledger),
            "memory_envelope": self.resources,
            "diagnostics": self.diagnostics,
        });
        if let Some(scope) = trim_scope {
            summary["trim_scope"] = json!(scope);
        }
        Ok(summary)
    }
}

/// Stream a bounded EIF-compatible projection of a report JSON directly to `out` in O(1) memory,
/// stripping multi-GB Full-detail audit payloads while preserving named `natural`/`shift`/`contrast`
/// estimates, unit influence curves (`unit_d`/`unit_u`), `config`, digests, and diagnostics.
pub fn write_eif_projection_from_reader<R: io::Read + io::Seek, W: io::Write>(
    reader: R,
    out: &mut W,
) -> io::Result<()> {
    write_projection_from_reader(reader, out, true, false)
}

/// Stream a bounded projection of a report JSON directly to `out` in O(1) memory, optionally
/// retaining unit influence functions (`include_eif`) and/or retained single-arm
/// `stage_predictions` + `outer_membership` (`include_stage_predictions`), while stripping
/// multi-GB Full-detail nuisance-law audit payloads.
pub fn write_projection_from_reader<R: io::Read + io::Seek, W: io::Write>(
    reader: R,
    out: &mut W,
    include_eif: bool,
    include_stage_predictions: bool,
) -> io::Result<()> {
    write_projection_from_reader_for_outcome(
        reader,
        out,
        include_eif,
        include_stage_predictions,
        None,
    )
}

/// Same as [`write_projection_from_reader`], optionally restricting a batch report's `outcomes`
/// map to a single outcome name in O(1) memory.
pub fn write_projection_from_reader_for_outcome<R: io::Read + io::Seek, W: io::Write>(
    reader: R,
    out: &mut W,
    include_eif: bool,
    include_stage_predictions: bool,
    only_outcome: Option<&str>,
) -> io::Result<()> {
    write_projection_with_options(
        reader,
        out,
        ProjectionOptions {
            include_eif,
            include_stage_predictions,
            include_scores: false,
            only_outcome,
        },
    )
}

/// Stream a bounded projection of a report JSON directly to `out` in bounded memory according to
/// `options`, retaining unit EIFs, stage predictions, and/or participant-level `augmented_outcome`
/// scores plus `outer_membership`, while stripping heavy Full-detail nuisance-law audit payloads.
pub fn write_projection_with_options<R: io::Read + io::Seek, W: io::Write>(
    mut reader: R,
    out: &mut W,
    options: ProjectionOptions<'_>,
) -> io::Result<()> {
    let sniffed = read_prefix_and_sniff(&mut reader)?;
    let (allow_single_arm, require_single_arm, allow_survival) = if let Some(hdr) = sniffed {
        let (allow, req, surv) = validate_projection_header(hdr.kind, hdr.estimation_mode)?;
        // If a schema-v2 batch header did not declare estimation_mode before `outcomes`,
        // forbid a late root `estimation_mode` after `outcomes` unless fallback resolves it;
        // fallback is O(1) memory via HEADER_ONLY when keys are non-canonical.
        if matches!(hdr.kind, SniffedKind::Batch(2)) && !req {
            (false, false, false)
        } else {
            (allow, req, surv)
        }
    } else {
        // Unknown key order or escaped keys: scan top-level header fields in O(1) memory,
        // skipping all outcome payloads.
        let mut header_bytes = Vec::with_capacity(4 * 1024);
        {
            let mut br = BufReader::with_capacity(512 * 1024, &mut reader);
            filter_report_json(&mut br, &mut header_bytes, FilterOptions::HEADER_ONLY)?;
        }
        let header: Header = serde_json::from_slice(&header_bytes)?;
        let kind = if header.report_type.as_deref() == Some("positivity") {
            SniffedKind::Positivity(header.schema_version)
        } else {
            match (header.planner_version, header.engine_version) {
                (Some(_), None) => SniffedKind::Plan(header.schema_version),
                (None, Some(_)) if header.outcomes.is_some() => {
                    SniffedKind::Batch(header.schema_version)
                }
                (None, Some(_)) => SniffedKind::Run(header.schema_version),
                _ => {
                    return Err(io::Error::other(
                        "expected a version-1 or version-2 plan, positivity, or run report",
                    ));
                }
            }
        };
        let flags = validate_projection_header(kind, header.estimation_mode)?;
        reader.rewind()?;
        flags
    };
    let mut br = BufReader::with_capacity(512 * 1024, &mut reader);
    filter_report_json(
        &mut br,
        out,
        FilterOptions {
            include_eif: options.include_eif,
            include_stage_predictions: options.include_stage_predictions,
            include_scores: options.include_scores,
            header_only: false,
            validate_root_mode: true,
            allow_single_arm,
            require_single_arm,
            allow_survival,
            only_outcome: options.only_outcome,
        },
    )?;
    out.write_all(b"\n")?;
    out.flush()
}

pub fn summary_from_reader<R: io::Read + io::Seek>(mut reader: R) -> io::Result<Summary> {
    let sniffed = read_prefix_and_sniff(&mut reader)?;
    if let Some(SniffedHeader {
        kind: SniffedKind::Plan(version),
        ..
    }) = sniffed
    {
        if !matches!(version, margot_core::SCHEMA_VERSION | 2) {
            return Err(io::Error::other(
                "expected a version-1 or version-2 plan or run report",
            ));
        }
        let p: PlanView = serde_json::from_reader(&mut reader)?;
        return Ok(Summary(p.into_summary(version)?));
    }
    let mut filtered = Vec::with_capacity(256 * 1024);
    {
        let mut br = BufReader::with_capacity(512 * 1024, &mut reader);
        filter_report_json(&mut br, &mut filtered, FilterOptions::COMPACT)?;
    }
    let header: Header = serde_json::from_slice(&filtered)?;
    if header.estimation_mode == ModeField::Invalid {
        return Err(io::Error::other("unsupported estimation_mode in report"));
    }
    if matches!(
        header.estimation_mode,
        ModeField::SurvivalPaired | ModeField::SurvivalSingleArm
    ) {
        if header.schema_version != crate::SURVIVAL_SCHEMA {
            return Err(io::Error::other(format!(
                "unsupported survival report schema version {}",
                header.schema_version
            )));
        }
        // FilterOptions::COMPACT already stripped augmented_outcome, participant_d, unit_d,
        // unit_u, and outer_membership while streaming. Validate schema then return compact JSON.
        let _: crate::SurvivalRunReport = serde_json::from_slice(&filtered)?;
        let mut obj: Value = serde_json::from_slice(&filtered)?;
        if let Some(map) = obj.as_object_mut() {
            map.insert("report_type".into(), Value::String("survival".into()));
        }
        return Ok(Summary(obj));
    }
    let kind = if let Some(s) = sniffed {
        s.kind
    } else if header.report_type.as_deref() == Some("positivity") {
        SniffedKind::Positivity(header.schema_version)
    } else {
        match (header.planner_version, header.engine_version) {
            (Some(_), None) => SniffedKind::Plan(header.schema_version),
            (None, Some(_)) if header.outcomes.is_some() => {
                SniffedKind::Batch(header.schema_version)
            }
            (None, Some(_)) => SniffedKind::Run(header.schema_version),
            _ => {
                return Err(io::Error::other(
                    "expected a version-1 or version-2 plan or run report",
                ))
            }
        }
    };
    let single_arm = header.estimation_mode == ModeField::SingleArm;
    match (kind, single_arm) {
        (SniffedKind::Positivity(version), false) => {
            if version != 1 {
                return Err(io::Error::other(format!(
                    "unsupported positivity report schema version {version}"
                )));
            }
            serde_json::from_slice::<PositivityView>(&filtered)?.summary()
        }
        (SniffedKind::Positivity(_), true) => Err(io::Error::other(
            "positivity report must not declare estimation_mode",
        )),
        (SniffedKind::Plan(version), _) if matches!(version, margot_core::SCHEMA_VERSION | 2) => {
            let p: PlanView = serde_json::from_slice(&filtered)?;
            p.into_summary(version)
        }
        (SniffedKind::Batch(RUN_SCHEMA), false) => {
            serde_json::from_slice::<BatchView<Timings>>(&filtered)?.summary(RUN_SCHEMA)
        }
        (SniffedKind::Batch(2), false) => {
            serde_json::from_slice::<BatchView<MultiWaveTimings>>(&filtered)?.summary(2)
        }
        (SniffedKind::Batch(2), true) => {
            serde_json::from_slice::<SingleArmBatchView<MultiWaveSingleArmTimings>>(&filtered)?
                .summary(2)
        }
        (SniffedKind::Run(RUN_SCHEMA), false) => {
            serde_json::from_slice::<RunView<Timings>>(&filtered)?.summary()
        }
        (SniffedKind::Run(2), false) => {
            serde_json::from_slice::<RunView<MultiWaveTimings>>(&filtered)?.summary()
        }
        (SniffedKind::Run(2), true) => {
            serde_json::from_slice::<SingleArmRunView<MultiWaveSingleArmTimings>>(&filtered)?
                .summary()
        }
        (_, true) => Err(io::Error::other(
            "single-arm estimation reports require schema version 2",
        )),
        _ => Err(io::Error::other(
            "expected a version-1 or version-2 plan or run report",
        )),
    }
    .map(Summary)
}

fn field(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(a) if a.iter().all(Value::is_string) => {
            a.iter().map(field).collect::<Vec<_>>().join(" | ")
        }
        v => v.to_string(),
    }
}

fn show(row: &Value, key: &str) -> String {
    if row[key].is_null() {
        "unavailable".into()
    } else {
        field(&row[key])
    }
}

fn table_text(out: &mut impl Write, rows: &Value, columns: &[&str]) -> io::Result<()> {
    writeln!(out, "{}", columns.join("  "))?;
    for row in rows.as_array().expect("internal table") {
        let fields: Vec<_> = columns
            .iter()
            .map(|c| {
                if row[c].is_null() {
                    "—".into()
                } else {
                    field(&row[c])
                }
            })
            .collect();
        writeln!(out, "{}", fields.join("  "))?;
    }
    Ok(())
}

fn format_failed_candidates(item: &Value) -> String {
    let reasons: Vec<_> = item["failure_reasons"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    item["failed_candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .enumerate()
        .map(|(i, cand)| {
            if let Some(reason) = reasons.get(i) {
                format!("{cand} ({reason})")
            } else {
                cand.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn write_degraded_laws(
    out: &mut impl Write,
    degraded: &[Value],
    kind_label: &str,
    outcome_label: Option<&str>,
) -> io::Result<()> {
    if degraded.is_empty() {
        return Ok(());
    }
    match outcome_label {
        Some(label) => writeln!(
            out,
            "Warning ({label}): {} {kind_label} law(s) degraded to mean-only after candidate failure:",
            degraded.len()
        )?,
        None => writeln!(
            out,
            "Warning: {} {kind_label} law(s) degraded to mean-only after candidate failure:",
            degraded.len()
        )?,
    }
    for item in degraded {
        let failed = format_failed_candidates(item);
        let surviving: Vec<_> = item["surviving_candidates"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        writeln!(
            out,
            "  {} (failed: {}; surviving: {})",
            field(&item["task"]),
            failed,
            surviving.join(", ")
        )?;
    }
    Ok(())
}

pub fn write_text(out: &mut impl Write, Summary(s): &Summary) -> io::Result<()> {
    writeln!(
        out,
        "{} · {}",
        field(&s["report_type"]),
        field(&s["status"])
    )?;
    if s["report_type"] == "positivity" {
        return write_positivity_text(out, s);
    }
    if s["report_type"] == "survival" {
        writeln!(
            out,
            "Mode: {}  Intervals: {}  Exposures: {}  Competing: {}",
            field(&s["estimation_mode"]),
            s["occasions"],
            s["exposure_waves"],
            s["has_competing"]
        )?;
        writeln!(
            out,
            "Trim: {} ({})  Interval status: {}",
            s["trim"],
            field(&s["trim_scope"]),
            field(&s["interval_status"])
        )?;
        if let Some(hrs) = s["horizon_results"].as_array() {
            for hr in hrs {
                let h = &hr["horizon"];
                if hr["mode"] == "paired" {
                    writeln!(
                        out,
                        "  h={h}: CI shift={:.4} ref={:.4} diff={:.4}  RR={}",
                        hr["shifted_ci"]["point"].as_f64().unwrap_or(f64::NAN),
                        hr["natural_ci"]["point"].as_f64().unwrap_or(f64::NAN),
                        hr["contrast_ci"]["point"].as_f64().unwrap_or(f64::NAN),
                        hr["risk_ratio_ci"]["ratio"]
                            .as_f64()
                            .map_or_else(|| "NA".into(), |v| format!("{v:.4}")),
                    )?;
                } else {
                    writeln!(
                        out,
                        "  h={h}: CI={:.4} event_free={:.4}",
                        hr["policy_ci"]["point"].as_f64().unwrap_or(f64::NAN),
                        hr["policy_event_free"].as_f64().unwrap_or(f64::NAN),
                    )?;
                }
            }
        }
        return Ok(());
    }
    if !s["trim"].is_null() {
        writeln!(
            out,
            "Trim {} ({})",
            s["trim"],
            field(&s["regularisation_status"])
        )?;
        if let Some(note) = s["regularisation_note"].as_str() {
            writeln!(out, "{note}")?;
        }
    }
    if s["report_type"] == "batch" {
        writeln!(
            out,
            "Outcome  Estimand  Point  SE (log SE for ratios)  95% CI"
        )?;
        for (name, run) in s["outcomes"].as_object().expect("batch outcomes") {
            let label = if name.chars().any(char::is_control) {
                format!("{name:?}")
            } else {
                name.clone()
            };
            for row in run["estimates"].as_array().expect("estimates") {
                let se = match row["estimand"].as_str() {
                    Some("contrast" | "policy") => show(row, "standard_error"),
                    Some("risk_ratio" | "mean_ratio") => {
                        show(&run["risk_ratio"], "log_standard_error")
                    }
                    _ => continue,
                };
                let ci = if row["interval_available"] == true {
                    let badge =
                        if row["interval_status"].as_str() == Some("approximate_binding_trim") {
                            " [approximate_binding_trim]"
                        } else {
                            ""
                        };
                    format!(
                        "[{}, {}]{badge}",
                        field(&row["ci_low"]),
                        field(&row["ci_high"])
                    )
                } else {
                    show(row, "unavailable_reasons")
                };
                let oor = if row["estimand"].as_str() == Some("policy")
                    && run["estimate_out_of_range"].as_bool() == Some(true)
                {
                    " [binary point outside [0, 1]]"
                } else {
                    ""
                };
                writeln!(
                    out,
                    "{label}  {}  {}  {se}  {ci}{oor}",
                    field(&row["estimand"]),
                    show(row, "point")
                )?;
            }
            if let Some(degraded) = run["degraded_exposure_laws"].as_array() {
                write_degraded_laws(out, degraded, "exposure", Some(&label))?;
            }
            if let Some(degraded) = run["degraded_nuisance_laws"].as_array() {
                write_degraded_laws(out, degraded, "observation/nuisance", Some(&label))?;
            }
        }
        if let Some(failed) = s["failed_outcomes"]
            .as_object()
            .filter(|map| !map.is_empty())
        {
            writeln!(out, "Failed outcomes ({}):", failed.len())?;
            for (name, entry) in failed {
                let label = if name.chars().any(char::is_control) {
                    format!("{name:?}")
                } else {
                    name.clone()
                };
                writeln!(
                    out,
                    "  {label} [{}]: {}",
                    field(&entry["stage"]),
                    field(&entry["error"])
                )?;
            }
        }
        let timings = &s["batch_timings"];
        if timings.is_null() {
            writeln!(out, "Timings were not recorded.")?;
        } else {
            writeln!(
                out,
                "Shared fits: {}. Shared fitting time: {} seconds. Resumed outcomes: {}.",
                timings["shared_fit_count"],
                timings["shared_laws_seconds"],
                timings["resumed_outcomes"]
                    .as_array()
                    .expect("resumed outcomes")
                    .len()
            )?;
            for (field, label) in [
                ("recovered_shared_laws", "Recovered shared laws"),
                (
                    "recovered_terminal_observation_laws",
                    "Recovered terminal observation laws",
                ),
                (
                    "recovered_terminal_outcome_laws",
                    "Recovered terminal outcome laws",
                ),
            ] {
                if let Some(recovered) = timings[field].as_u64() {
                    writeln!(out, "{label}: {recovered}.")?;
                }
            }
            for (field, label) in [
                (
                    "recovered_natural_stage_one_laws",
                    "Recovered natural stage-one laws",
                ),
                (
                    "recovered_shift_stage_one_laws",
                    "Recovered shift stage-one laws",
                ),
            ] {
                if let Some(recovered) = timings[field].as_u64().filter(|&n| n > 0) {
                    writeln!(out, "{label}: {recovered}.")?;
                }
            }
            if let Some(skipped) = timings["skipped_oversized_saves"]
                .as_u64()
                .filter(|&n| n > 0)
            {
                writeln!(out, "Skipped oversized law saves: {skipped}.")?;
            }
        }
    } else if s["report_type"] == "plan" {
        writeln!(out, "Request digest: {}", show(s, "request_digest"))?;
        for (name, axis) in s["axes"].as_object().expect("plan axes") {
            writeln!(
                out,
                "  {name}: {} ({})",
                field(&axis["status"]),
                field(&axis["scope"])
            )?;
        }
        writeln!(
            out,
            "Causal interval: {}  {}",
            show(&s["inference"], "causal_interval"),
            field(&s["inference"]["reasons"])
        )?;
        let counts = &s["task_counts"];
        writeln!(
            out,
            "Fits: {} logical, {} unique",
            show(counts, "logical_fits"),
            show(counts, "unique_fits")
        )?;
        let m = &s["memory_envelope"];
        writeln!(out, "Memory envelope (bytes): {}. Shared {}, per worker {}, final phase {}, reserve {}. Workers admitted: {} of {}.",
            show(m, "status"), show(m, "shared_bytes"), show(m, "worker_bytes"), show(m, "final_phase_bytes"),
            show(m, "reserve_bytes"), show(m, "admitted_workers"), show(m, "requested_workers"))?;
        for d in s["diagnostics"].as_array().expect("plan diagnostics") {
            writeln!(
                out,
                "  {} {} ({}): {}. {}",
                field(&d["severity"]),
                field(&d["code"]),
                field(&d["path"]),
                field(&d["observed"]),
                field(&d["remedy"])
            )?;
        }
    } else {
        let single_arm = s["estimation_mode"].as_str() == Some("single_arm");
        if single_arm {
            writeln!(
                out,
                "Estimation mode: single_arm\nExposure domain: {}\nPolicy image: {}",
                s["domain"], s["policy_image"]
            )?;
        } else {
            writeln!(
                out,
                "Exposure domain: {}\nPolicy images (natural, shift): {}",
                s["domain"], s["policy_images"]
            )?;
        }
        if s["schema_version"] == 2 {
            writeln!(
                out,
                "Exposure occasions: {}. Nesting: {} (depth {}).",
                s["occasions"],
                field(&s["nesting_mode"]),
                s["effective_nesting_depth"]
            )?;
        }
        writeln!(out, "Estimates and 95% confidence intervals")?;
        for row in s["estimates"].as_array().expect("estimate rows") {
            write!(
                out,
                "  {}: {} (SE {}, {})",
                field(&row["estimand"]),
                show(row, "point"),
                show(row, "standard_error"),
                field(&row["scale"])
            )?;
            if row["interval_available"].as_bool() == Some(true) {
                let badge = if row["interval_status"].as_str() == Some("approximate_binding_trim") {
                    " [approximate_binding_trim]"
                } else {
                    ""
                };
                writeln!(
                    out,
                    "  95% CI [{}, {}]{badge}",
                    show(row, "ci_low"),
                    show(row, "ci_high")
                )?;
            } else {
                writeln!(
                    out,
                    "  95% CI unavailable: {}",
                    field(&row["unavailable_reasons"])
                )?;
            }
            if single_arm && s["estimate_out_of_range"].as_bool() == Some(true) {
                writeln!(
                    out,
                    "    Note: binary point estimate lies outside [0, 1] (retained unprojected)"
                )?;
            }
            if !row["max_cumulative_weight_unweighted"].is_null()
                || !row["max_cumulative_weight_weighted"].is_null()
            {
                writeln!(
                    out,
                    "    Maximum cumulative factor {}, baseline-weighted maximum {}",
                    show(row, "max_cumulative_weight_unweighted"),
                    show(row, "max_cumulative_weight_weighted")
                )?;
            }
            if !row["top_1pct_contrast_variance_share"].is_null() {
                writeln!(
                    out,
                    "    Top 1% of units' contrast variance share {}, max single-unit share {}, N_var {}",
                    show(row, "top_1pct_contrast_variance_share"),
                    show(row, "max_unit_contrast_variance_share"),
                    show(row, "contrast_n_var")
                )?;
            }
            if !row["untrimmed_correction_shift"].is_null() {
                writeln!(
                    out,
                    "    Zero-refit untrimmed correction shift {} (SE {})",
                    show(row, "untrimmed_correction_shift"),
                    show(row, "untrimmed_correction_shift_se")
                )?;
            }
        }
        if !single_arm && s["risk_ratio"].is_null() {
            writeln!(out, "Ratio: {}", field(&s["risk_ratio_absence_reason"]))?;
        }
        if let Some(degraded) = s["degraded_exposure_laws"].as_array() {
            write_degraded_laws(out, degraded, "exposure", None)?;
        }
        if let Some(degraded) = s["degraded_nuisance_laws"].as_array() {
            write_degraded_laws(out, degraded, "observation/nuisance", None)?;
        }
        writeln!(out, "Support by arm and occasion (outside [0.1, 10])")?;
        for row in s["support"].as_array().expect("support rows") {
            writeln!(out, "  {} {}: reached {}, unreached {}, reached censored {}, policy zero {}, positive {}",
                field(&row["arm"]), row["occasion"], row["reached"], row["unreached"],
                row["reached_censored"], row["policy_zero"], row["positive"])?;
            writeln!(out, "    observed {}, zero observed mass {}, positive above cap {}, skipped identity exposure law {}",
                row["observed"], row["zero_observed_mass"], row["positive_above_cap"], row["skipped_identity_exposure_law"])?;
            writeln!(out, "    outside fractions: exposure {}, raw joint {}; ESS {}; cap threshold {}; fraction above cap {}; retained factor mass fraction {}",
                show(row, "exposure_outside_fraction"), show(row, "raw_joint_outside_fraction"),
                show(row, "effective_sample_size"), show(row, "cap_threshold"), show(row, "fraction_positive_above_cap"),
                show(row, "retained_factor_mass_fraction"))?;
        }
        writeln!(out, "Learners by outer fold")?;
        table_text(out, &s["learning"], LEARNING)?;
        if let Some(t) = s["timings"].as_object() {
            writeln!(out, "Timings (seconds)")?;
            let (recovery, phases): (Vec<_>, Vec<_>) = t.iter().partition(|(name, _)| {
                name.starts_with("recovered_") || name.as_str() == "skipped_oversized_saves"
            });
            for (name, value) in phases {
                writeln!(out, "  {name}: {value}")?;
            }
            if !recovery.is_empty() {
                writeln!(out, "Checkpoint recovery (fits)")?;
                for (name, value) in recovery {
                    writeln!(out, "  {name}: {value}")?;
                }
            }
        } else {
            writeln!(out, "Timings were not recorded.")?;
        }
    }
    Ok(())
}

// create_new reserves a same-directory staging name even across concurrent processes.
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
enum FileAccess {
    Report,
    Private,
}

impl FileAccess {
    fn create_new(self, path: &Path) -> io::Result<File> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        if let Self::Private = self {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options.open(path)
    }
}

struct Staged(PathBuf);
impl Drop for Staged {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}
impl Staged {
    fn persist(mut self) -> PathBuf {
        std::mem::take(&mut self.0)
    }

    fn temporary_path(destination: &Path) -> io::Result<PathBuf> {
        let parent = output_parent(destination)?;
        loop {
            let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".margot-{}-{id}.tmp", std::process::id()));
            if path.file_name() != destination.file_name() {
                return Ok(path);
            }
        }
    }

    fn backup(destination: &Path) -> io::Result<Self> {
        loop {
            let path = Self::temporary_path(destination)?;
            match fs::hard_link(destination, &path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) if link_unavailable(&e) => {
                    let (backup, file) = Self::create(destination, FileAccess::Report)?;
                    fs::copy(destination, &backup.0)?;
                    file.sync_all()?;
                    return Ok(backup);
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn create(destination: &Path, access: FileAccess) -> io::Result<(Self, File)> {
        loop {
            let path = Self::temporary_path(destination)?;
            let file = match access.create_new(&path) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                result => result?,
            };
            return Ok((Self(path), file));
        }
    }

    fn new(
        destination: &Path,
        access: FileAccess,
        write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
    ) -> io::Result<Self> {
        let (staged, file) = Self::create(destination, access)?;
        let mut writer = BufWriter::new(file);
        write(&mut writer)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(staged)
    }

    fn publish(&self, destination: &Path, overwrite: bool, access: FileAccess) -> io::Result<()> {
        if overwrite {
            return fs::rename(&self.0, destination);
        }
        match fs::hard_link(&self.0, destination) {
            Err(e) if link_unavailable(&e) => {
                access.create_new(destination)?;
                if let Err(e) = fs::rename(&self.0, destination) {
                    fs::remove_file(destination).map_err(|cleanup| {
                        io::Error::other(format!(
                            "{e}; could not remove reservation {}: {cleanup}",
                            destination.display()
                        ))
                    })?;
                    return Err(e);
                }
                Ok(())
            }
            result => result,
        }
    }
}

fn link_unavailable(e: &io::Error) -> bool {
    // Darwin distinguishes EOPNOTSUPP (102) from ENOTSUP.
    matches!(
        e.kind(),
        io::ErrorKind::Unsupported
            | io::ErrorKind::PermissionDenied
            | io::ErrorKind::CrossesDevices
    ) || (cfg!(target_vendor = "apple") && e.raw_os_error() == Some(102))
        || (cfg!(windows) && e.raw_os_error() == Some(1)) // ERROR_INVALID_FUNCTION
}

fn output_parent(path: &Path) -> io::Result<&Path> {
    match path.parent() {
        Some(p) if p.as_os_str().is_empty() => Ok(Path::new(".")),
        Some(p) => Ok(p),
        None => Err(io::Error::other("expected an output filename")),
    }
}

pub(crate) fn sync_directory(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

fn check_file(path: &Path, overwrite: bool) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(m) if overwrite && m.is_file() => Ok(()),
        Ok(_) if overwrite => Err(io::Error::other(format!(
            "output is a symlink or non-regular file: {}",
            path.display()
        ))),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("output exists: {}", path.display()),
        )),
    }
}

fn report_parent(path: &Path) -> io::Result<&Path> {
    if path == Path::new("-") {
        return Err(io::Error::other("--out cannot be '-'"));
    }
    output_parent(path)
}

pub fn check_destination(path: &Path, overwrite: bool) -> io::Result<()> {
    let parent = report_parent(path)?;
    check_file(path, overwrite)?;
    Staged::create(path, FileAccess::Report)
        .and_then(|(staged, file)| {
            drop(file);
            fs::remove_file(staged.persist())
        })
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("cannot stage output in {}: {e}", parent.display()),
            )
        })
}

pub fn save_json(path: &Path, overwrite: bool, value: &impl Serialize) -> io::Result<()> {
    save_json_with_access(path, overwrite, value, FileAccess::Report)
}

pub fn save_streaming<T>(
    path: &Path,
    overwrite: bool,
    write: impl FnOnce(&mut BufWriter<File>) -> crate::Result<T>,
) -> crate::Result<T> {
    let parent = report_parent(path).map_err(|e| crate::EngineError::Invalid(e.to_string()))?;
    let mut result = None;
    let mut write_err = None;
    let staged = Staged::new(path, FileAccess::Report, |out| match write(out) {
        Ok(val) => {
            result = Some(val);
            writeln!(out)
        }
        Err(err) => {
            write_err = Some(err);
            Err(io::Error::other("streaming report write aborted"))
        }
    });
    if let Some(err) = write_err {
        return Err(err);
    }
    let staged = staged.map_err(|e| crate::EngineError::Invalid(e.to_string()))?;
    if overwrite {
        check_file(path, true).map_err(|e| crate::EngineError::Invalid(e.to_string()))?;
    }
    if let Err(e) = staged.publish(path, overwrite, FileAccess::Report) {
        if e.kind() == io::ErrorKind::AlreadyExists {
            let saved = staged.persist();
            let mut message = format!(
                "output exists: {}; completed JSON retained at {}",
                path.display(),
                saved.display()
            );
            if let Err(sync) = sync_directory(parent) {
                message.push_str(&format!(" (directory sync failed: {sync})"));
            }
            return Err(crate::EngineError::Invalid(message));
        }
        return Err(crate::EngineError::Invalid(e.to_string()));
    }
    drop(staged);
    sync_directory(parent).map_err(|e| crate::EngineError::Invalid(e.to_string()))?;
    Ok(result.expect("streaming write result"))
}

pub(crate) fn save_private_json(
    path: &Path,
    overwrite: bool,
    value: &impl Serialize,
) -> io::Result<()> {
    save_json_with_access(path, overwrite, value, FileAccess::Private)
}

pub(crate) fn save_private_bytes(path: &Path, overwrite: bool, bytes: &[u8]) -> io::Result<()> {
    let parent = report_parent(path)?;
    let staged = Staged::new(path, FileAccess::Private, |out| out.write_all(bytes))?;
    if overwrite {
        check_file(path, true)?;
    }
    staged.publish(path, overwrite, FileAccess::Private)?;
    drop(staged);
    sync_directory(parent)
}

fn save_json_with_access(
    path: &Path,
    overwrite: bool,
    value: &impl Serialize,
    access: FileAccess,
) -> io::Result<()> {
    let parent = report_parent(path)?;
    let staged = Staged::new(path, access, |out| {
        serde_json::to_writer(&mut *out, value)?;
        writeln!(out)
    })?;
    if overwrite {
        check_file(path, true)?;
    }
    if let Err(e) = staged.publish(path, overwrite, access) {
        if e.kind() == io::ErrorKind::AlreadyExists {
            let saved = staged.persist();
            let mut message = format!(
                "output exists: {}; completed JSON retained at {}",
                path.display(),
                saved.display()
            );
            if let Err(sync) = sync_directory(parent) {
                message.push_str(&format!(" (directory sync failed: {sync})"));
            }
            return Err(io::Error::new(e.kind(), message));
        }
        return Err(e);
    }
    drop(staged);
    sync_directory(parent)
}

fn csv_row(out: &mut impl Write, cells: impl IntoIterator<Item = String>) -> io::Result<()> {
    for (i, cell) in cells.into_iter().enumerate() {
        if i != 0 {
            write!(out, ",")?;
        }
        if cell.contains([',', '"', '\r', '\n']) {
            write!(out, "\"{}\"", cell.replace('"', "\"\""))?;
        } else {
            write!(out, "{cell}")?;
        }
    }
    write!(out, "\r\n")
}

fn timing_rows(timings: &Value) -> Vec<Value> {
    let mut rows = Vec::new();
    if let Some(t) = timings.as_object() {
        for (phase, seconds) in t {
            // The existing run and positivity CSVs have no count column.
            if phase.starts_with("recovered_") || phase == "skipped_oversized_saves" {
                continue;
            }
            if let Some(components) = seconds.as_array() {
                for component in components {
                    rows.push(json!({"phase":phase,"resumed_component":component}));
                }
            } else {
                rows.push(json!({"phase":phase.trim_end_matches("_seconds"),"seconds":seconds}));
            }
        }
    }
    rows
}

#[cfg(not(unix))]
fn lock_export_destination(dir: &Path) -> io::Result<File> {
    let name = dir.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "export directory needs a final name for its sibling lock file",
        )
    })?;
    let parent = output_parent(dir)?;
    fs::create_dir_all(parent)?;
    let mut lock_name = std::ffi::OsString::from(".");
    lock_name.push(name);
    lock_name.push(".margot-export.lock");
    let path = parent.join(lock_name);
    check_file(&path, true)?;

    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Open the link itself if it appears between the metadata check and open.
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let lock = options.open(path)?;
    if !lock.metadata()?.is_file() {
        return Err(io::Error::other("expected a regular export lock file"));
    }
    lock.try_lock()?;
    Ok(lock)
}

fn write_positivity_text(out: &mut impl Write, s: &Value) -> io::Result<()> {
    let baseline = &s["baseline"];
    writeln!(
        out,
        "Participants {}, independent units {} ({}), baseline weight {}, ESS {}, masks {}",
        field(&baseline["n_participants"]),
        field(&baseline["independent_units"]),
        field(&baseline["sampling_unit"]),
        field(&baseline["baseline_weight_sum"]),
        field(&baseline["baseline_ess"]),
        field(&baseline["censoring_mode"])
    )?;
    if let Some(degraded) = s["degraded_exposure_laws"].as_array() {
        write_degraded_laws(out, degraded, "exposure", None)?;
    }
    if let Some(degraded) = s["degraded_nuisance_laws"].as_array() {
        write_degraded_laws(out, degraded, "observation/nuisance", None)?;
    }
    table_text(
        out,
        &s["exposure_laws"],
        &[
            "occasion",
            "reached",
            "unreached",
            "exposure_law_digest",
            "zero_observed_mass",
            "weighted_brier_score",
        ],
    )?;
    if !s["observation_laws"].is_null() {
        table_text(
            out,
            &s["observation_laws"],
            &[
                "occasion",
                "observed_next",
                "censored_next",
                "weighted_retention_rate",
                "zero_q_on_observed",
            ],
        )?;
    }
    for (name, policy) in s["policies"].as_object().into_iter().flatten() {
        writeln!(out, "Policy {name} ({})", field(&policy["policy_kind"]))?;
        let reasons = field(&policy["blocking_reasons"]);
        writeln!(
            out,
            "  Blocking reasons {}",
            if reasons.is_empty() { "none" } else { &reasons }
        )?;
        for wave in policy["occasions"].as_array().into_iter().flatten() {
            writeln!(out, "  Occasion {}  structural zeros {}  mechanical branches {}  estimated positive {}  upper tail {}  lower tail {}  exposure ESS {}  retention-adjusted ESS {}",
                field(&wave["occasion"]), field(&wave["policy_zero_count"]), field(&wave["mechanical_branch_count"]),
                field(&wave["estimated_positive_count"]), show(wave, "upper_tail_gt_10_fraction"),
                show(wave, "lower_tail_lt_0_1_fraction"), show(&wave["exposure_only"], "ess"),
                show(&wave["pre_outcome_retention_adjusted"], "ess"))?;
            for level in wave["prevalence"].as_array().into_iter().flatten() {
                writeln!(
                    out,
                    "    Level {}  observed prevalence {}  implied prevalence {}",
                    field(&level["level"]),
                    show(level, "observed_weighted_prevalence"),
                    show(level, "implied_shifted_prevalence")
                )?;
            }
        }
        if let Some(pc) = policy.get("paired_contrast").filter(|v| v.is_object()) {
            writeln!(
                out,
                "  Paired contrast leverage ({})  sqrt(sum d^2) {}  top-1% share {}  max-unit share {}  N_var {}",
                pc["basis"].as_str().unwrap_or("NA"),
                show(pc, "sqrt_d2_sum"),
                show(pc, "top_1pct_d2_share"),
                show(pc, "max_unit_d2_share"),
                show(pc, "n_var")
            )?;
        }
        if let Some(basis) = policy["preview_cap"]["preview_basis"].as_str() {
            let cap = &policy["preview_cap"];
            let scope_tag = cap["trim_scope"]
                .as_str()
                .map(|s| format!(" [{s}]"))
                .unwrap_or_default();
            let cap_text = if let Some(by_occ) = cap["thresholds_by_occasion"].as_array() {
                let parts: Vec<String> = by_occ
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        if v.is_null() {
                            format!("occ {}: empty", i + 1)
                        } else {
                            format!("occ {}: {}", i + 1, field(v))
                        }
                    })
                    .collect();
                parts.join(", ")
            } else if cap["threshold"].is_null() {
                "empty".to_owned()
            } else {
                field(&cap["threshold"])
            };
            writeln!(
                out,
                "  Preview cap {cap_text}{scope_tag} ({basis}), capped ESS {}",
                show(cap, "capped_ess")
            )?;
            if let Some(cpc) = cap.get("capped_paired_contrast").filter(|v| v.is_object()) {
                writeln!(
                    out,
                    "  Capped paired contrast leverage ({})  sqrt(sum d^2) {}  top-1% share {}  max-unit share {}  N_var {}",
                    cpc["basis"].as_str().unwrap_or("NA"),
                    show(cpc, "sqrt_d2_sum"),
                    show(cpc, "top_1pct_d2_share"),
                    show(cpc, "max_unit_d2_share"),
                    show(cpc, "n_var")
                )?;
            }
        }
    }
    if let Some(recovered) = s["timings"]["recovered_shared_laws"].as_u64() {
        writeln!(out, "Recovered shared laws: {recovered}.")?;
    }
    Ok(())
}

const POSITIVITY_POLICIES: &[&str] = &[
    "policy_name",
    "policy_kind",
    "policy",
    "blocking_reasons",
    "preview_basis",
    "trim",
    "threshold",
    "fraction_positive_above_cap",
    "retained_factor_mass_fraction",
    "capped_ess",
];
const POSITIVITY_POLICIES_SCOPED: &[&str] = &[
    "policy_name",
    "policy_kind",
    "policy",
    "blocking_reasons",
    "preview_basis",
    "trim",
    "threshold",
    "fraction_positive_above_cap",
    "retained_factor_mass_fraction",
    "capped_ess",
    "trim_scope",
    "thresholds_by_occasion",
];
const POSITIVITY_SUPPORT: &[&str] = &[
    "diagnostic",
    "policy_name",
    "occasion",
    "reached",
    "unreached",
    "reached_weight_sum",
    "exposure_law_digest",
    "zero_observed_mass",
    "missing_predictions",
    "min_positive_observed_mass",
    "observed_mass_quantiles",
    "weighted_brier_score",
    "weighted_log_loss",
    "observed_next",
    "censored_next",
    "weighted_retention_rate",
    "zero_q_on_observed",
    "min_positive_q_on_observed",
    "observed_q_quantiles",
    "policy_zero_count",
    "policy_zero_fraction",
    "mechanical_branch_count",
    "mechanical_branch_fraction",
    "mechanical_constants",
    "estimated_positive_count",
    "estimated_zero_count",
    "invalid_ratio_count",
    "upper_tail_gt_10_fraction",
    "lower_tail_lt_0_1_fraction",
    "ratio_quantiles",
    "weighted_mean_ratio",
    "zero_fitted_destination_mass_count",
    "weighted_unsupported_policy_mass",
    "unseen_demanded_level_in_training_fold_count",
    "exposure_ess",
    "exposure_cluster_ess",
    "exposure_ess_ratio",
    "exposure_cluster_ess_ratio",
    "retention_ess",
    "retention_cluster_ess",
    "retention_ess_ratio",
    "retention_cluster_ess_ratio",
];
const POSITIVITY_SUPPORT_SCOPED: &[&str] = &[
    "diagnostic",
    "policy_name",
    "occasion",
    "reached",
    "unreached",
    "reached_weight_sum",
    "exposure_law_digest",
    "zero_observed_mass",
    "missing_predictions",
    "min_positive_observed_mass",
    "observed_mass_quantiles",
    "weighted_brier_score",
    "weighted_log_loss",
    "observed_next",
    "censored_next",
    "weighted_retention_rate",
    "zero_q_on_observed",
    "min_positive_q_on_observed",
    "observed_q_quantiles",
    "policy_zero_count",
    "policy_zero_fraction",
    "mechanical_branch_count",
    "mechanical_branch_fraction",
    "mechanical_constants",
    "estimated_positive_count",
    "estimated_zero_count",
    "invalid_ratio_count",
    "upper_tail_gt_10_fraction",
    "lower_tail_lt_0_1_fraction",
    "ratio_quantiles",
    "weighted_mean_ratio",
    "zero_fitted_destination_mass_count",
    "weighted_unsupported_policy_mass",
    "unseen_demanded_level_in_training_fold_count",
    "exposure_ess",
    "exposure_cluster_ess",
    "exposure_ess_ratio",
    "exposure_cluster_ess_ratio",
    "retention_ess",
    "retention_cluster_ess",
    "retention_ess_ratio",
    "retention_cluster_ess_ratio",
    "cap_threshold",
];
const POSITIVITY_LEVELS: &[&str] = &[
    "diagnostic",
    "policy_name",
    "occasion",
    "level",
    "observed_count",
    "min_outer_train_count",
    "zero_count_train_folds",
    "observed_weighted_prevalence",
    "implied_shifted_prevalence",
    "mean_predicted_prob",
    "predicted_prob_quantiles",
    "zero_predicted_mass_count",
    "calibration",
    "zero_fitted_destination_mass_count",
    "weighted_unsupported_policy_mass",
    "unseen_demanded_level_in_training_fold_count",
];

fn positivity_tables(s: &Value) -> io::Result<BTreeMap<&'static str, Vec<Value>>> {
    let mut policies = Vec::new();
    let mut support = Vec::new();
    let mut levels = Vec::new();
    let mut add_wave =
        |diagnostic: &str, name: Option<&str>, wave: &Value, key: &str, cap: Option<Value>| {
            let mut row = wave.as_object().cloned().ok_or_else(|| {
                io::Error::other(format!("expected a JSON object for {diagnostic} occasion"))
            })?;
            row.insert("diagnostic".into(), json!(diagnostic));
            row.insert("policy_name".into(), json!(name));
            if let Some(cap_val) = cap {
                row.insert("cap_threshold".into(), cap_val);
            }
            for (prefix, ess) in [
                ("exposure", "exposure_only"),
                ("retention", "pre_outcome_retention_adjusted"),
            ] {
                if !wave[ess].is_null() {
                    for metric in ["ess", "ess_ratio", "cluster_ess", "cluster_ess_ratio"] {
                        row.insert(format!("{prefix}_{metric}"), wave[ess][metric].clone());
                    }
                }
            }
            support.push(Value::Object(row));
            for level in wave[key].as_array().into_iter().flatten() {
                let mut row = level.as_object().cloned().ok_or_else(|| {
                    io::Error::other(format!(
                        "expected a JSON object for {diagnostic} {key} entry"
                    ))
                })?;
                row.insert("diagnostic".into(), json!(diagnostic));
                row.insert("policy_name".into(), json!(name));
                row.insert("occasion".into(), wave["occasion"].clone());
                levels.push(Value::Object(row));
            }
            Ok::<_, io::Error>(())
        };
    for wave in s["exposure_laws"].as_array().into_iter().flatten() {
        add_wave("exposure_law", None, wave, "levels", None)?;
    }
    for wave in s["observation_laws"].as_array().into_iter().flatten() {
        add_wave("observation_law", None, wave, "levels", None)?;
    }
    for (name, policy) in s["policies"].as_object().into_iter().flatten() {
        let mut row = json!({"policy_name": name, "policy_kind": policy["policy_kind"],
            "policy": policy["policy"], "blocking_reasons": policy["blocking_reasons"]});
        let preview_cap = policy["preview_cap"].as_object();
        if let Some(cap) = preview_cap {
            row.as_object_mut().expect("table row").extend(cap.clone());
        }
        policies.push(row);
        let occasions = policy["occasions"].as_array();
        let n_waves = occasions.map_or(0, Vec::len);
        for (idx, wave) in occasions.into_iter().flatten().enumerate() {
            let cap_val = preview_cap.and_then(|cap| {
                if let Some(by_occ) = cap.get("thresholds_by_occasion").and_then(Value::as_array) {
                    by_occ.get(idx).cloned()
                } else {
                    let preview_len = if cap.get("preview_basis").and_then(Value::as_str)
                        == Some("pre_outcome_joint_through_q_T_minus_1")
                    {
                        n_waves.saturating_sub(1)
                    } else {
                        n_waves
                    };
                    (idx < preview_len)
                        .then(|| cap.get("threshold").cloned())
                        .flatten()
                }
            });
            add_wave("policy", Some(name), wave, "prevalence", cap_val)?;
        }
    }
    Ok(BTreeMap::from([
        ("policies", policies),
        ("support", support),
        ("exposure_levels", levels),
    ]))
}

pub fn export(dir: &Path, overwrite: bool, Summary(s): &Summary) -> io::Result<()> {
    if !matches!(
        s["report_type"].as_str(),
        Some("run" | "batch" | "positivity")
    ) {
        return Err(io::Error::other(
            "export requires a run, batch or positivity report",
        ));
    }
    // Both paths use the same persistent sibling lock, including during rollback.
    #[cfg(not(unix))]
    let _lock = lock_export_destination(dir)?;
    if dir.try_exists()? {
        return export_into(dir, overwrite, s).map(drop);
    }
    export_fresh(dir, s, sync_directory)
}

fn export_fresh(
    dir: &Path,
    s: &Value,
    sync_parent: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    // Publish a fresh directory in one rename, so even an interrupted export is invisible.
    let parent = output_parent(dir)?;
    fs::create_dir_all(parent)?;
    let staged = loop {
        let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".margot-tables-{}-{id}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => break path,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    // On Unix the directory lock follows the rename and covers sync and rollback.
    let _lock = export_into(&staged, false, s)
        .and_then(|lock| {
            fs::rename(&staged, dir)?;
            Ok(lock)
        })
        .inspect_err(|_| {
            let _ = fs::remove_dir_all(&staged);
        })?;
    if let Err(sync) = sync_parent(parent) {
        if let Err(cleanup) = fs::remove_dir_all(dir) {
            return Err(io::Error::new(
                sync.kind(),
                format!("{sync}; could not remove {}: {cleanup}", dir.display()),
            ));
        }
        return Err(sync);
    }
    Ok(())
}

fn write_table_row(
    out: &mut impl Write,
    columns: &[&str],
    outcome: Option<&str>,
    row: &Value,
) -> io::Result<()> {
    csv_row(
        out,
        columns.iter().map(|&column| match (column, outcome) {
            ("outcome", Some(name)) => name.to_owned(),
            _ => field(&row[column]),
        }),
    )
}

fn write_run_rows(
    out: &mut impl Write,
    table: &str,
    columns: &[&str],
    run: &Value,
    outcome: Option<&str>,
) -> io::Result<()> {
    let timings;
    let rows = if table == "timings" {
        timings = timing_rows(&run["timings"]);
        &timings
    } else {
        run[table].as_array().expect("internal table")
    };
    for row in rows {
        write_table_row(out, columns, outcome, row)?;
    }
    Ok(())
}

fn export_into(dir: &Path, overwrite: bool, s: &Value) -> io::Result<Option<File>> {
    #[cfg(unix)]
    let lock = {
        let directory = File::open(dir)?;
        directory.try_lock()?;
        Some(directory)
    };
    #[cfg(not(unix))]
    let lock = None;
    let batch = s["outcomes"].as_object();
    let positivity = (s["report_type"] == "positivity")
        .then(|| positivity_tables(s))
        .transpose()?;
    let has_scoped_preview = s["policies"].as_object().is_some_and(|map| {
        map.values().any(|p| {
            let cap = &p["preview_cap"];
            cap.get("trim_scope").is_some_and(|v| !v.is_null())
                || cap
                    .get("thresholds_by_occasion")
                    .is_some_and(|v| !v.is_null())
        })
    });
    let tables: &[(&str, &[&str])] = if positivity.is_some() {
        if has_scoped_preview {
            &[
                ("policies", POSITIVITY_POLICIES_SCOPED),
                ("support", POSITIVITY_SUPPORT_SCOPED),
                ("exposure_levels", POSITIVITY_LEVELS),
                ("learning", LEARNING),
                ("timings", TIMINGS),
            ]
        } else {
            &[
                ("policies", POSITIVITY_POLICIES),
                ("support", POSITIVITY_SUPPORT),
                ("exposure_levels", POSITIVITY_LEVELS),
                ("learning", LEARNING),
                ("timings", TIMINGS),
            ]
        }
    } else {
        &[
            ("estimates", ESTIMATES),
            ("support", SUPPORT),
            ("learning", LEARNING),
            ("timings", TIMINGS),
        ]
    };
    let mut files = Vec::new();
    for &(name, columns) in tables {
        let path = dir.join(format!("{name}.csv"));
        check_file(&path, overwrite)?;
        let staged = Staged::new(&path, FileAccess::Report, |out| {
            let mut header = columns.to_vec();
            if batch.is_some() {
                header.insert(0, "outcome");
                if name == "timings" {
                    header.push("count");
                }
            }
            csv_row(out, header.iter().map(|c| c.to_string()))?;
            if let Some(rows) = positivity.as_ref().and_then(|tables| tables.get(name)) {
                for row in rows {
                    write_table_row(out, &header, None, row)?;
                }
            } else if let Some(outcomes) = batch {
                let timings = &s["batch_timings"];
                for (outcome, run) in outcomes {
                    write_run_rows(out, name, &header, run, Some(outcome))?;
                    if name == "timings" {
                        if let Some(seconds) = timings["per_outcome_seconds"].get(outcome) {
                            write_table_row(
                                out,
                                &header,
                                Some(outcome),
                                &json!({"phase":"outcome_specific","seconds":seconds}),
                            )?;
                        }
                    }
                }
                if name == "timings" && !timings.is_null() {
                    let resumed = timings["resumed_outcomes"].as_array();
                    for row in [
                        json!({"phase":"shared_laws","seconds":timings["shared_laws_seconds"]}),
                        json!({"phase":"shared_fit_count","count":timings["shared_fit_count"]}),
                        json!({"phase":"resumed_outcomes","count":resumed.map(Vec::len)}),
                    ] {
                        write_table_row(out, &header, Some("__batch__"), &row)?;
                    }
                    for outcome in resumed.into_iter().flatten() {
                        write_table_row(
                            out,
                            &header,
                            Some("__batch__"),
                            &json!({"phase":"resumed_outcomes","resumed_component":outcome}),
                        )?;
                    }
                }
            } else {
                write_run_rows(out, name, &header, s, None)?;
            }
            Ok(())
        })?;
        files.push((path, staged));
    }
    // Keep each original until all publications are durable.
    let mut backups = Vec::new();
    for (path, _) in &files {
        let backup = if overwrite && path.try_exists()? {
            Some(Staged::backup(path)?)
        } else {
            None
        };
        backups.push(backup);
    }
    let mut published = 0;
    let result = files
        .iter()
        .try_for_each(|(path, staged)| {
            staged.publish(path, overwrite, FileAccess::Report)?;
            published += 1;
            Ok(())
        })
        .and_then(|()| sync_directory(dir));
    if let Err(e) = result {
        let mut failures = Vec::new();
        for ((dest, _), backup) in files[..published].iter().zip(backups) {
            if let Some(old) = backup {
                if let Err(restore) = fs::rename(&old.0, dest) {
                    failures.push(format!(
                        "{}: {restore} (backup at {})",
                        dest.display(),
                        old.persist().display()
                    ));
                }
            } else if let Err(remove) = fs::remove_file(dest) {
                failures.push(format!("{}: {remove}", dest.display()));
            }
        }
        if let Err(sync) = sync_directory(dir) {
            failures.push(format!("directory sync: {sync}"));
        }
        if failures.is_empty() {
            return Err(e);
        }
        return Err(io::Error::new(
            e.kind(),
            format!("{e}; rollback failed: {}", failures.join("; ")),
        ));
    }
    Ok(lock)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_export_rolls_back_after_parent_sync_fails() -> io::Result<()> {
        let parent =
            std::env::temp_dir().join(format!("margot-export-sync-{}", std::process::id()));
        fs::create_dir(&parent)?;
        let dir = parent.join("tables");
        let summary = json!({"report_type": "run", "estimates": [], "support": [], "learning": []});

        #[cfg(not(unix))]
        let lock = {
            let lock = lock_export_destination(&dir)?;
            let contention = export(&dir, false, &Summary(summary.clone()))
                .expect_err("competing fresh export succeeded");
            assert_eq!(contention.kind(), io::ErrorKind::WouldBlock);
            lock
        };
        let error = export_fresh(&dir, &summary, |path| {
            assert_eq!(path, parent.as_path());
            assert!(dir.join("estimates.csv").is_file());
            let contention = export(&dir, true, &Summary(summary.clone()))
                .expect_err("competing overwrite succeeded during parent sync");
            assert_eq!(contention.kind(), io::ErrorKind::WouldBlock);
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "injected parent sync failure",
            ))
        })
        .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(error.to_string(), "injected parent sync failure");
        assert!(!dir.try_exists()?);
        #[cfg(not(unix))]
        {
            drop(lock);
            fs::remove_file(parent.join(".tables.margot-export.lock"))?;
        }
        assert!(
            fs::read_dir(&parent)?.next().is_none(),
            "staging directory left behind"
        );
        fs::remove_dir(parent)
    }

    #[test]
    fn filter_report_json_preserves_outcomes_named_like_skipped_fields_and_eif_projection() {
        let make_outcome = |trim_binding: bool| {
            json!({
                "schema_version": 2,
                "status": "completed_with_interval",
                "engine_version": "0.2.2-alpha.1",
                "occasions": 2,
                "nesting_mode": "capped",
                "effective_nesting_depth": 1,
                "config": {
                    "outcome_kind": "continuous",
                    "request_risk_ratio": false,
                    "trim": 0.95
                },
                "cohort_digest": "coh_abc",
                "fold_digest": "fld_xyz",
                "sampling_unit": "participant",
                "independent_units": 2,
                "domain": [0, 1],
                "policy_images": [
                    [[0, 1], [0, 1]],
                    [[1, 1], [1, 1]]
                ],
                "policy_kind": {"natural": "identity", "shift": "deterministic_map"},
                "resolved_policies": {},
                "exposure_law_digests": ["d1", "d2"],
                "outer_membership": {"p1": 0, "p2": 1},
                "cross_fitted_laws": {"p1": [{"q": 1.0, "g": [0.5, 0.5]}]},
                "training_factors": [{"fold": 0, "threshold": 2.0}],
                "natural_factors": {
                    "threshold": 2.0,
                    "raw_joint": {"p1": [1.0, 1.0]},
                    "raw_exposure_ratios": {"p1": [1.0, 1.0]},
                    "support": [
                        {"reached": 2, "unreached": 0, "reached_censored": 0, "policy_zero_on_observed": 0, "positive": 2, "observed": 2, "zero_observed_mass": 0, "positive_above_cap": 0, "skipped_identity_exposure_law": false, "exposure_ratio_outside_fraction": 0.0, "raw_joint_outside_fraction": 0.0, "effective_sample_size": 2.0},
                        {"reached": 2, "unreached": 0, "reached_censored": 0, "policy_zero_on_observed": 0, "positive": 2, "observed": 2, "zero_observed_mass": 0, "positive_above_cap": 0, "skipped_identity_exposure_law": false, "exposure_ratio_outside_fraction": 0.0, "raw_joint_outside_fraction": 0.0, "effective_sample_size": 2.0}
                    ]
                },
                "shift_factors": {
                    "threshold": 2.0,
                    "raw_joint": {"p1": [1.5, 1.5]},
                    "raw_exposure_ratios": {"p1": [1.5, 1.5]},
                    "support": [
                        {"reached": 2, "unreached": 0, "reached_censored": 0, "policy_zero_on_observed": 0, "positive": 2, "observed": 2, "zero_observed_mass": 0, "positive_above_cap": 0, "skipped_identity_exposure_law": false, "exposure_ratio_outside_fraction": 0.0, "raw_joint_outside_fraction": 0.0, "effective_sample_size": 2.0},
                        {"reached": 2, "unreached": 0, "reached_censored": 0, "policy_zero_on_observed": 0, "positive": 2, "observed": 2, "zero_observed_mass": 0, "positive_above_cap": 0, "skipped_identity_exposure_law": false, "exposure_ratio_outside_fraction": 0.0, "raw_joint_outside_fraction": 0.0, "effective_sample_size": 2.0}
                    ]
                },
                "learning_libraries": [[{"algorithm": "mean"}]],
                "learning": [{
                    "task": "outer/0/m/2",
                    "library_id": 0,
                    "inner_membership": {"p1": 0, "p2": 1},
                    "candidates": [{
                        "weight": 1.0,
                        "validation_loss": 0.1,
                        "failure": null,
                        "fits": [{"diagnostics": {"huge": [1, 2, 3]}, "training_digest": "t", "coefficient_digest": "c", "feature_schema": []}],
                        "validation_predictions": {"p1": [0.5], "p2": [0.6]}
                    }],
                    "combination": {"status": "optimised", "weights": [1.0], "combiner_fallback": false}
                }],
                "trim_binding_warning": trim_binding,
                "interval_status": if trim_binding { "approximate_binding_trim" } else { "nominal" },
                "natural": {
                    "point": 1.0,
                    "variance": 0.01,
                    "standard_error": 0.1,
                    "confidence_interval": [0.8, 1.2],
                    "augmented_outcome": {"p1": 1.0},
                    "participant_d": {"p1": 0.1},
                    "unit_d": {"p1": 0.1, "p2": -0.1},
                    "unit_u": {"p1": 1.1, "p2": 0.9}
                },
                "shift": {
                    "point": 1.5,
                    "variance": 0.01,
                    "standard_error": 0.1,
                    "confidence_interval": [1.3, 1.7],
                    "augmented_outcome": {"p1": 1.5},
                    "participant_d": {"p1": 0.2},
                    "unit_d": {"p1": 0.2, "p2": -0.2},
                    "unit_u": {"p1": 1.7, "p2": 1.3}
                },
                "contrast": {
                    "point": 0.5,
                    "variance": 0.01,
                    "standard_error": 0.1,
                    "confidence_interval": [0.3, 0.7],
                    "augmented_outcome": {"p1": 0.5},
                    "participant_d": {"p1": 0.1},
                    "unit_d": {"p1": 0.1, "p2": -0.1},
                    "unit_u": {"p1": 0.6, "p2": 0.4}
                },
                "interval_unavailable_reasons": []
            })
        };
        let batch = json!({
            "schema_version": 2,
            "engine_version": "0.2.2-alpha.1",
            "status": "completed",
            "waves": 2,
            "trim": 0.95,
            "shared_laws_digest": "sh_1",
            "outcomes": {
                "fits": make_outcome(true),
                "unit_d": make_outcome(false),
                "cross_fitted_laws": make_outcome(false),
                "raw_joint": make_outcome(false)
            },
            "failed_outcomes": {},
            "batch_timings": {
                "shared_laws_seconds": 0.5,
                "shared_fit_count": 4,
                "per_outcome_seconds": {"fits": 0.1, "unit_d": 0.1, "cross_fitted_laws": 0.1, "raw_joint": 0.1},
                "resumed_outcomes": [],
                "recovered_shared_laws": 0,
                "recovered_terminal_observation_laws": 0,
                "recovered_terminal_outcome_laws": 0,
                "skipped_oversized_saves": 2
            }
        });
        let raw = serde_json::to_vec(&batch).unwrap();

        // 1. Summary projection preserves ALL 4 unusually-named outcomes, surfaces interval_status
        //    in estimates and text output, and reports skipped_oversized_saves.
        let sum = summary_from_reader(io::Cursor::new(&raw)).unwrap();
        let outcomes = sum.0["outcomes"].as_object().unwrap();
        for name in ["fits", "unit_d", "cross_fitted_laws", "raw_joint"] {
            assert!(outcomes.contains_key(name), "missing outcome {name}");
        }
        assert_eq!(
            outcomes["fits"]["estimates"][2]["interval_status"],
            "approximate_binding_trim"
        );
        assert_eq!(
            outcomes["unit_d"]["estimates"][2]["interval_status"],
            "nominal"
        );
        let mut text = Vec::new();
        write_text(&mut text, &sum).unwrap();
        let text_str = String::from_utf8(text).unwrap();
        assert!(
            text_str.contains("[approximate_binding_trim]"),
            "{text_str}"
        );
        assert!(
            text_str.contains("Skipped oversized law saves: 2."),
            "{text_str}"
        );

        // 2. EIF projection keeps named natural/shift/contrast + unit_d/unit_u + config + digests,
        //    while stripping all 11 heavy Full-detail fields and preserving all 4 outcomes.
        let mut eif_bytes = Vec::new();
        write_eif_projection_from_reader(io::Cursor::new(&raw), &mut eif_bytes).unwrap();
        let eif: Value = serde_json::from_slice(&eif_bytes).unwrap();
        for name in ["fits", "unit_d", "cross_fitted_laws", "raw_joint"] {
            let o = &eif["outcomes"][name];
            assert_eq!(o["cohort_digest"], "coh_abc");
            assert_eq!(o["fold_digest"], "fld_xyz");
            assert_eq!(o["config"]["trim"], 0.95);
            assert_eq!(o["contrast"]["unit_d"]["p1"], 0.1);
            assert_eq!(o["contrast"]["unit_u"]["p1"], 0.6);
            assert_eq!(o["contrast"]["participant_d"]["p1"], 0.1);
            assert!(o["contrast"].get("augmented_outcome").is_none());
            assert!(o.get("cross_fitted_laws").is_none());
            assert!(o.get("outer_membership").is_none());
            assert!(o.get("training_factors").is_none());
            assert!(o["natural_factors"].get("raw_joint").is_none());
            assert!(o["natural_factors"].get("raw_exposure_ratios").is_none());
            assert!(o["learning"][0].get("inner_membership").is_none());
            assert!(o["learning"][0]["candidates"][0].get("fits").is_none());
            assert!(o["learning"][0]["candidates"][0]
                .get("validation_predictions")
                .is_none());
        }

        // 3. Score projection keeps augmented_outcome + outer_membership while stripping EIF maps
        //    and all Full-detail audit payloads, supports --outcome filtering, and round-trips cleanly.
        let mut score_bytes = Vec::new();
        write_projection_with_options(
            io::Cursor::new(&raw),
            &mut score_bytes,
            ProjectionOptions {
                include_eif: false,
                include_stage_predictions: false,
                include_scores: true,
                only_outcome: Some("fits"),
            },
        )
        .unwrap();
        let score_proj: Value = serde_json::from_slice(&score_bytes).unwrap();
        let score_outcomes = score_proj["outcomes"].as_object().unwrap();
        assert_eq!(score_outcomes.len(), 1);
        let so = &score_outcomes["fits"];
        assert_eq!(so["natural"]["augmented_outcome"]["p1"], 1.0);
        assert_eq!(so["shift"]["augmented_outcome"]["p1"], 1.5);
        assert_eq!(so["contrast"]["augmented_outcome"]["p1"], 0.5);
        assert_eq!(so["outer_membership"]["p1"], 0);
        assert!(so["contrast"].get("unit_d").is_none());
        assert!(so["contrast"].get("participant_d").is_none());
        assert!(so.get("cross_fitted_laws").is_none());
        assert!(so["natural_factors"].get("raw_joint").is_none());
        assert!(so["learning"][0]["candidates"][0].get("fits").is_none());
        // Round-trip: a projected scores JSON is itself accepted by summary and projection readers.
        let rt_sum = summary_from_reader(io::Cursor::new(&score_bytes)).unwrap();
        assert_eq!(rt_sum.0["outcomes"].as_object().unwrap().len(), 1);
        let mut rt_again = Vec::new();
        write_projection_with_options(
            io::Cursor::new(&score_bytes),
            &mut rt_again,
            ProjectionOptions {
                include_scores: true,
                only_outcome: Some("fits"),
                ..ProjectionOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&rt_again).unwrap(),
            score_proj
        );
        // Requesting an unknown --outcome must fail loudly rather than returning an empty map.
        let mut missing_sink = Vec::new();
        assert!(write_projection_with_options(
            io::Cursor::new(&raw),
            &mut missing_sink,
            ProjectionOptions {
                include_scores: true,
                only_outcome: Some("does_not_exist"),
                ..ProjectionOptions::default()
            },
        )
        .is_err());

        // 4. Truncated or syntactically corrupt JSON must fail loudly.
        let truncated = &raw[..raw.len() / 2];
        assert!(summary_from_reader(io::Cursor::new(truncated)).is_err());
        let mut sink = Vec::new();
        assert!(write_eif_projection_from_reader(io::Cursor::new(truncated), &mut sink).is_err());
        let bad_delim = br#"{"schema_version":2,"engine_version":"0.2.2","cross_fitted_laws":{]"#;
        assert!(summary_from_reader(io::Cursor::new(bad_delim)).is_err());
    }
}
