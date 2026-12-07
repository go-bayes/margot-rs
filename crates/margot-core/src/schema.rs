use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA_VERSION: u32 = 1;
pub const MAX_INPUT_BYTES: usize = 1_048_576;
pub const MAX_UNITS: u64 = 100_000;
pub const MAX_TASKS: usize = 50_000;

fn required_option<'de, D, T>(de: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(de)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    pub schema_version: u32,
    pub study: StudySpec,
    pub execution: ExecutionSpec,
    pub data: DataManifest,
    pub capabilities: CapabilityManifest,
    pub evidence: EvidenceManifest,
    pub inventory: ComponentInventory,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Profile {
    PooledQuantile99,
    UncappedReference,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimScope {
    #[default]
    PooledAll,
    PooledPositive,
    PerOccasionPositive,
}

impl TrimScope {
    pub fn is_pooled_all(&self) -> bool {
        *self == Self::PooledAll
    }

    pub fn is_positive_only(self) -> bool {
        !self.is_pooled_all()
    }

    pub fn is_per_occasion(self) -> bool {
        self == Self::PerOccasionPositive
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PooledAll => "pooled_all",
            Self::PooledPositive => "pooled_positive",
            Self::PerOccasionPositive => "per_occasion_positive",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TrimInput")]
pub struct Trim {
    trim: f64,
    #[serde(default, skip_serializing_if = "TrimScope::is_pooled_all")]
    trim_scope: TrimScope,
}

#[derive(Deserialize)]
struct TrimInput {
    #[serde(default, deserialize_with = "present")]
    trim: Option<f64>,
    #[serde(default, deserialize_with = "present")]
    profile: Option<Profile>,
    #[serde(default)]
    trim_scope: TrimScope,
}

fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    de: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(de).map(Some)
}

impl TryFrom<TrimInput> for Trim {
    type Error = &'static str;

    fn try_from(input: TrimInput) -> Result<Self, Self::Error> {
        if matches!(input.profile, Some(Profile::PooledQuantile99))
            && input.trim_scope.is_positive_only()
        {
            return Err("legacy pooled_quantile99 profile cannot be combined with a positive-only trim_scope");
        }
        let legacy = input.profile.map(|profile| match profile {
            Profile::PooledQuantile99 => 0.99,
            Profile::UncappedReference => 1.0,
        });
        let value = match (input.trim, legacy) {
            (Some(trim), Some(alias)) if trim != alias => return Err("profile and trim disagree"),
            (trim, alias) => trim.or(alias).ok_or("expected trim or profile")?,
        };
        Self::with_scope(value, input.trim_scope)
    }
}

impl TryFrom<f64> for Trim {
    type Error = &'static str;

    fn try_from(trim: f64) -> Result<Self, Self::Error> {
        Self::with_scope(trim, TrimScope::PooledAll)
    }
}

impl Trim {
    pub const UNTRIMMED: Self = Self {
        trim: 1.0,
        trim_scope: TrimScope::PooledAll,
    };

    pub fn with_scope(trim: f64, trim_scope: TrimScope) -> Result<Self, &'static str> {
        if trim > 0.0 && trim <= 1.0 {
            if trim == 1.0 {
                Ok(Self::UNTRIMMED)
            } else {
                Ok(Self { trim, trim_scope })
            }
        } else {
            Err("trim must be a finite number in (0, 1]")
        }
    }

    pub fn value(self) -> f64 {
        self.trim
    }

    pub fn scope(self) -> TrimScope {
        self.trim_scope
    }

    pub fn is_trimmed(self) -> bool {
        self.trim < 1.0
    }

    pub fn status(self) -> RegularisationStatus {
        if self.is_trimmed() {
            RegularisationStatus::Trimmed
        } else {
            RegularisationStatus::Untrimmed
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RegularisationStatus {
    Untrimmed,
    Trimmed,
}

impl RegularisationStatus {
    pub fn note(self) -> Option<&'static str> {
        match self {
            Self::Untrimmed => None,
            Self::Trimmed => Some(
                "approximate plug-in Wald interval holding fitted nuisance functions and empirical thresholds fixed; regularisation bias is not quantified",
            ),
        }
    }
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeKind {
    Continuous,
    Binary,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SamplingUnit {
    Participant,
    Cluster,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WeightMechanism {
    KnownBaselineRule,
    Estimated,
    Unknown,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InferenceRequest {
    PointOnly,
    PointAllowed,
    IntervalRequired,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Ascertainment {
    DeclaredAbsent,
    Unknown,
    DeathOrCompetingEvent,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StudySpec {
    pub occasions: u8,
    pub exposure_domain: Vec<u8>,
    pub policies: Vec<Policy>,
    pub target_id: String,
    pub outcome: String,
    pub outcome_kind: OutcomeKind,
    pub outcome_scale: String,
    pub exposures: [String; 2],
    pub observations: [String; 2],
    pub histories: [Vec<String>; 2],
    pub weight: String,
    pub weight_dependencies: Vec<String>,
    pub weight_mechanism: WeightMechanism,
    pub baseline_eligibility: String,
    pub sampling_unit: SamplingUnit,
    #[serde(flatten)]
    pub trim: Trim,
    pub inference: InferenceRequest,
    pub ascertainment: Ascertainment,
    pub observation_order: Vec<String>,
    pub allow_reentry: bool,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub id: String,
    pub maps: [[u8; 3]; 2],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionSpec {
    pub mode: String,
    pub seed: u64,
    pub outer_folds: u16,
    pub tuning: Tuning,
    pub libraries: BTreeMap<String, Vec<String>>,
    pub losses: BTreeMap<String, String>,
    pub combiner: String,
    pub root_child_reuse: bool,
    pub terminal_q_sharing: bool,
    pub requested_workers: u16,
    pub thread_tokens: u16,
    pub io_concurrency: u16,
    pub memory_budget_bytes: u64,
    pub storage_budget_bytes: u64,
    pub existing_storage_bytes: u64,
    pub retention: String,
    pub max_attempts: u8,
    pub numeric: NumericControls,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Tuning {
    Tuned { inner_folds: u16 },
    Fixed { combination_weights: Vec<f64> },
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NumericControls {
    pub precision: String,
    pub probability_sum_tolerance: f64,
    pub quantile: String,
    pub reduction: String,
}

/// These are summaries of invented independent units, never participant records.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DataManifest {
    pub provenance: String,
    pub input_identity: String,
    #[serde(deserialize_with = "required_option")]
    pub encoded_columns: Option<u64>,
    /// Latest temporal block when a predictor is available: baseline=0, later=1.
    pub columns: BTreeMap<String, u8>,
    pub unit_templates: Vec<UnitTemplate>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UnitTemplate {
    pub id_prefix: String,
    pub copies: u32,
    pub rows: u64,
    pub observed_block: u64,
    pub observed_outcome: u64,
    pub weight_totals: [f64; 3],
    pub exposure_counts: [[u64; 3]; 2],
    pub outcome_exposure_counts: [[u64; 3]; 2],
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityManifest {
    pub provenance: String,
    pub candidates: Vec<Candidate>,
    #[serde(deserialize_with = "required_option")]
    pub envelope: Option<AdapterEnvelope>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub id: String,
    pub algorithm_version: String,
    pub responses: Vec<String>,
    pub categorical_domain: Vec<u8>,
    pub normalised_baseline_weights: bool,
    pub deterministic_seed: bool,
    pub handles_missing_classes: bool,
    pub handles_one_class_binary: bool,
    pub controls: BTreeMap<String, serde_json::Value>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterEnvelope {
    pub dense_matrices: u64,
    pub model_bytes_per_candidate: u64,
    pub serialised_model_bytes: u64,
    pub worker_io_bytes: u64,
    pub worker_overhead_bytes: u64,
    pub runner_bytes: u64,
    pub reserve_percent: u8,
    pub threads_per_fit: u16,
    pub cancellation: bool,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceManifest {
    #[serde(deserialize_with = "required_option")]
    pub causal_justification: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub data_validation: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub inference_theorem: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub numerical_validation: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub execution_authority: Option<String>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentInventory {
    pub mode: String,
    pub entries: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Diagnostic {
    pub code: String,
    pub severity: String,
    pub path: String,
    pub context: Option<String>,
    pub evidence_source: String,
    pub observed: String,
    pub required: String,
    pub remedy: String,
}
pub type Failure = Box<Diagnostic>;

impl Diagnostic {
    pub fn error(code: &str, path: &str, observed: impl ToString, required: &str) -> Failure {
        Box::new(Self {
            code: code.into(),
            severity: "error".into(),
            path: path.into(),
            context: Some(path.strip_prefix("partitions.").unwrap_or("request").into()),
            evidence_source: "invented_metadata".into(),
            observed: observed.to_string(),
            required: required.into(),
            remedy: match code {
                "future_or_unknown_predictor" => "remove the predictor from the named history or correct its declared measurement time".into(),
                "post_assignment_weight" | "weight_dependency_invalid" => "specify a baseline weight with dependencies retained in each history".into(),
                "candidate_missing" => "declare the requested candidate and its capabilities".into(),
                "causal_interval_basis_unknown" | "causal_interval_unavailable_weight_mechanism" => "request point estimation or document a separately justified interval method".into(),
                _ => format!("provide {required} at {path}"),
            },
        })
    }
    pub fn unknown(code: &str, path: &str, required: &str) -> Failure {
        let mut d = Self::error(code, path, "not verified by invented metadata", required);
        d.severity = "prerequisite".into();
        d
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisStatus {
    Satisfied,
    Failed,
    Unknown,
    NotApplicable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalBasis {
    Available,
    Unavailable,
    Unknown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Axis {
    pub status: AxisStatus,
    pub scope: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InferenceStatus {
    pub causal_interval: IntervalBasis,
    pub reasons: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverallStatus {
    Invalid,
    ConditionalPlan,
    ExecutionCandidate,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanReport {
    pub schema_version: u32,
    pub planner_version: String,
    pub canonical_encoding: String,
    pub request_digest: Option<String>,
    pub trim: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trim_scope: Option<TrimScope>,
    pub regularisation_status: Option<RegularisationStatus>,
    pub regularisation_note: Option<&'static str>,
    pub canonical_request: serde_json::Value,
    pub status: OverallStatus,
    pub axes: BTreeMap<String, Axis>,
    pub diagnostics: Vec<Failure>,
    pub inference: InferenceStatus,
    pub graph: Option<crate::graph::Graph>,
    pub resources: Option<crate::resources::ResourcePlan>,
    pub execution_available: bool,
}
