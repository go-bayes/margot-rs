#![forbid(unsafe_code)]
//! Explain the two-occasion plan from invented metadata. This crate never dispatches work.
pub mod encoding;
pub mod graph;
pub mod partitions;
pub mod resources;
pub mod schema;
mod validate;

pub use graph::{Graph as TaskGraph, Ledger as TaskCountLedger};
pub use schema::*;
use std::collections::BTreeMap;

const ENCODING: &str =
    "sorted-json-keys-preserved-arrays-serde_json-shortest-roundtrip-floats-sha256-v1";
fn empty_report() -> PlanReport {
    let axes = [
        "schema",
        "capability",
        "data_evidence",
        "partition_evidence",
        "resources",
        "causal_justification",
        "inference_basis",
        "numerical_validation",
        "authorisation",
    ]
    .into_iter()
    .map(|name| {
        (
            name.into(),
            Axis {
                status: AxisStatus::Unknown,
                scope: "unverified for this request".into(),
            },
        )
    })
    .collect::<BTreeMap<_, _>>();
    PlanReport {
        schema_version: SCHEMA_VERSION,
        planner_version: env!("CARGO_PKG_VERSION").into(),
        canonical_encoding: ENCODING.into(),
        request_digest: None,
        trim: None,
        trim_scope: None,
        regularisation_status: None,
        regularisation_note: None,
        canonical_request: serde_json::Value::Null,
        status: OverallStatus::Invalid,
        axes,
        diagnostics: vec![],
        inference: InferenceStatus {
            causal_interval: IntervalBasis::Unknown,
            reasons: vec![],
        },
        graph: None,
        resources: None,
        execution_available: false,
    }
}
impl PlanReport {
    fn axis(&mut self, name: &str, status: AxisStatus, scope: &str) {
        self.axes.insert(
            name.to_owned(),
            Axis {
                status,
                scope: scope.into(),
            },
        );
    }
    fn check(
        &mut self,
        req: &PlanRequest,
        axis: &str,
        pass: fn(&PlanRequest, &mut Vec<Failure>),
    ) -> bool {
        let before = self.diagnostics.len();
        pass(req, &mut self.diagnostics);
        let success = self.diagnostics.len() == before;
        if !success {
            self.axis(
                axis,
                AxisStatus::Failed,
                "declared metadata contradict the requirement in the diagnostic",
            );
        }
        success
    }
    pub fn parse_failure(observed: String) -> Self {
        let mut report = empty_report();
        report.axis(
            "schema",
            AxisStatus::Failed,
            "request could not be read as strict planning JSON",
        );
        report.diagnostics.push(Diagnostic::error(
            "request_parse_or_io_error",
            "request",
            observed,
            "readable finite planning JSON with unique fields",
        ));
        report
    }
}
/// Validate strict planning metadata and retain parse failures in the report.
pub fn validate_request_str(input: &str) -> PlanReport {
    plan_json(input.as_bytes()).unwrap_or_else(PlanReport::parse_failure)
}

pub fn plan_json(input: &[u8]) -> Result<PlanReport, String> {
    encoding::parse(input).map(|request| plan(&request))
}

pub fn plan(req: &PlanRequest) -> PlanReport {
    let mut report = empty_report();
    if matches!(req.schema_version, SCHEMA_VERSION | 2) {
        report.schema_version = req.schema_version;
    }
    let regularisation = req.study.trim.status();
    report.trim = Some(req.study.trim.value());
    report.trim_scope = (!req.study.trim.scope().is_pooled_all()).then_some(req.study.trim.scope());
    report.regularisation_status = Some(regularisation);
    report.regularisation_note = regularisation.note();
    report.canonical_request = encoding::canonical(req);
    report.request_digest = Some(encoding::digest(req));

    // V3.1–3.4. Each independent input check contributes its own diagnostics.
    report.axis(
        "schema",
        AxisStatus::Satisfied,
        "two-occasion planning contract",
    );
    report.check(req, "schema", validate::schema);
    report.check(req, "schema", validate::study);
    report.check(req, "capability", validate::capabilities);
    report.check(req, "data_evidence", validate::partition_inputs);

    // V3.4–3.5. Each nested split is intersected with its risk set before a fit is admitted.
    if report.diagnostics.is_empty() {
        match graph::Builder::build(req) {
            Ok(g) => {
                report.graph = Some(g);
                report.axis("partition_evidence",AxisStatus::Unknown,"invented membership and static graph checks passed; runtime isolation unverified");
            }
            Err(d) => {
                report.axis(
                    "partition_evidence",
                    AxisStatus::Failed,
                    "partition or dependency graph violates the planning contract",
                );
                report.diagnostics.push(d);
            }
        }
    }
    // V3.6. A supplied component can never turn into a fit on a cache miss.
    if !report.check(req, "capability", validate::inventory) {
        report.graph = None;
    }

    // V3.7. Evaluate independent resource and inference prerequisites even on a rejected request.
    if report.check(req, "resources", validate::resource_settings) {
        if let Some(g) = &report.graph {
            match resources::plan(req, g) {
                Err(d) => {
                    report.axis(
                        "resources",
                        AxisStatus::Failed,
                        "resource arithmetic failed",
                    );
                    report.diagnostics.push(d);
                }
                Ok(Some(r)) => {
                    if r.status == "infeasible" {
                        report.axis(
                            "resources",
                            AxisStatus::Failed,
                            "insufficient budget for the requested schedule",
                        );
                        report.diagnostics.push(Diagnostic::error("resource_budget_infeasible","execution",
                            format!("{} workers admitted; peak storage {} bytes",r.admitted_workers,r.peak_storage_bytes),
                            "enough memory for one worker and the final phase, and enough storage for the planned outputs"));
                    }
                    report.resources = Some(r);
                }
                Ok(None) => report.diagnostics.push(Diagnostic::unknown(
                    "allocation_bound_unknown",
                    "capabilities.envelope",
                    "encoded width and complete adapter envelopes before resource admission",
                )),
            }
        }
    }
    let inference = validate::inference(req);
    if inference.causal_interval == IntervalBasis::Unavailable {
        report.axis(
            "inference_basis",
            AxisStatus::Failed,
            "see additive causal interval reasons",
        );
    }
    if req.study.inference == InferenceRequest::IntervalRequired
        && inference.causal_interval != IntervalBasis::Available
    {
        let code = if inference.causal_interval == IntervalBasis::Unknown {
            "causal_interval_basis_unknown"
        } else {
            inference
                .reasons
                .first()
                .map(String::as_str)
                .unwrap_or("causal_interval_unavailable")
        };
        report.diagnostics.push(Diagnostic::error(
            code,
            "study.inference",
            inference.reasons.join(", "),
            "point_allowed or a verified basis for the required interval",
        ));
    }
    report.inference = inference;
    if report.diagnostics.iter().all(|d| d.severity != "error") {
        report.status = OverallStatus::ConditionalPlan;
    }
    for (code, path, required) in [
        (
            "invented_data_not_verified",
            "data.provenance",
            "separately verified data",
        ),
        (
            "learner_backend_unverified",
            "capabilities",
            "verified learner capabilities for the requested configuration",
        ),
        (
            "inference_not_verified",
            "evidence.inference_theorem",
            "an algorithm-specific theorem and numerical validation for a causal interval",
        ),
        (
            "execution_not_available",
            "execution.mode",
            "a separate runner and execution authority",
        ),
    ] {
        report
            .diagnostics
            .push(Diagnostic::unknown(code, path, required));
    }
    report
}
