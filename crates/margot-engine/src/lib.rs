#![forbid(unsafe_code)]
//! Cluster-disjoint learning and paired, two-occasion SDR on an immutable cohort.
pub mod batch;
mod checkpoint;
pub use checkpoint::{prune_law_store, prune_law_store_with_options, LawRecovery, PruneReport};
pub mod ensemble;
pub mod multi_wave;
pub use multi_wave::*;
pub mod pipeline;
mod policy_report;
pub mod positivity;
pub use positivity::{PositivityConfig, PositivityInput, PositivityReport};
pub mod report_export;
pub mod survival;
pub use survival::*;
pub use batch::*;
pub use pipeline::*;
pub use pipeline::{LmtpRunReport as RunReport, PipelineConfig as RunConfig};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub enum EngineError {
    Invalid(String),
    BatchOutcome {
        name: String,
        cause: Box<EngineError>,
    },
    AllBatchOutcomesFailed {
        failed_outcomes: std::collections::BTreeMap<String, BatchOutcomeFailure>,
    },
    SharedLaw(Box<EngineError>),
    IncompatibleCheckpoint {
        expected: String,
        found: String,
    },
    Checkpoint {
        component: String,
        cause: String,
    },
    Panic {
        context: String,
        message: String,
    },
    DegradedExposureLaw {
        tasks: Vec<String>,
        records: Vec<ensemble::DegradedExposureLaw>,
    },
    DegradedNuisanceLaw {
        tasks: Vec<String>,
        records: Vec<ensemble::DegradedExposureLaw>,
    },
    Cancelled,
    AllCandidatesFailed {
        task: String,
        candidates: Vec<ensemble::CandidateRecord>,
    },
    CombinationFailed {
        task: String,
        cause: String,
        candidates: Vec<ensemble::CandidateRecord>,
    },
    IntervalUnavailable(Vec<String>),
}
impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BatchOutcome { name, cause } => write!(f, "outcome {name:?}: {cause}"),
            Self::AllBatchOutcomesFailed { failed_outcomes } => {
                let summary: Vec<_> = failed_outcomes
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", v.error))
                    .collect();
                write!(f, "all batch outcomes failed: {}", summary.join("; "))
            }
            Self::SharedLaw(cause) => write!(f, "shared law: {cause}"),
            Self::IncompatibleCheckpoint { expected, found } => write!(
                f,
                "incompatible checkpoint: expected {expected}, found {found}"
            ),
            Self::Checkpoint { component, cause } => write!(f, "checkpoint {component}: {cause}"),
            Self::Panic { context, message } => write!(f, "panic during {context}: {message}"),
            Self::DegradedExposureLaw { tasks, records } => {
                let detail = if records.is_empty() {
                    tasks.join(", ")
                } else {
                    ensemble::format_degraded_records(records)
                };
                write!(
                    f,
                    "exposure law degraded to mean-only after candidate failure: {detail}"
                )
            }
            Self::DegradedNuisanceLaw { tasks, records } => {
                let detail = if records.is_empty() {
                    tasks.join(", ")
                } else {
                    ensemble::format_degraded_records(records)
                };
                write!(
                    f,
                    "degraded nuisance law(s) collapsed to mean-only fallback: {detail}"
                )
            }
            Self::Cancelled => write!(f, "Cancelled"),
            Self::Invalid(cause) => write!(f, "Invalid: {cause}"),
            Self::AllCandidatesFailed { task, candidates } => {
                let cause = candidates
                    .iter()
                    .find_map(|c| c.failure.as_deref())
                    .unwrap_or("empty library");
                write!(
                    f,
                    "AllCandidatesFailed: {task} (candidates: {}): {cause}",
                    candidates.len()
                )
            }
            Self::CombinationFailed {
                task,
                cause,
                candidates,
            } => {
                write!(
                    f,
                    "CombinationFailed: {task} (candidates: {}): {cause}",
                    candidates.len()
                )
            }
            Self::IntervalUnavailable(reasons) => {
                write!(f, "IntervalUnavailable: {}", reasons.join(", "))
            }
        }
    }
}
impl EngineError {
    pub fn degraded_records(&self) -> Vec<ensemble::DegradedExposureLaw> {
        match self {
            Self::DegradedExposureLaw { records, .. }
            | Self::DegradedNuisanceLaw { records, .. } => records.clone(),
            Self::SharedLaw(cause) | Self::BatchOutcome { cause, .. } => cause.degraded_records(),
            Self::AllBatchOutcomesFailed { failed_outcomes } => failed_outcomes
                .values()
                .flat_map(|f| f.degraded_laws.iter().cloned())
                .collect(),
            _ => Vec::new(),
        }
    }
}
impl std::error::Error for EngineError {}
impl From<margot_data::DataError> for EngineError {
    fn from(e: margot_data::DataError) -> Self {
        Self::Invalid(e.to_string())
    }
}
impl From<margot_learners::Failure> for EngineError {
    fn from(e: margot_learners::Failure) -> Self {
        if e == margot_learners::Failure::Cancelled {
            Self::Cancelled
        } else {
            Self::Invalid(e.to_string())
        }
    }
}
pub type Result<T> = std::result::Result<T, EngineError>;
