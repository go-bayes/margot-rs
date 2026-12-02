use crate::{graph::ROLES, schema::*};
use std::collections::BTreeSet;

macro_rules! check {
    ($ds:ident,$ok:expr,$code:expr,$path:expr,$observed:expr,$required:expr) => {
        if !$ok {
            $ds.push(Diagnostic::error($code, $path, $observed, $required));
        }
    };
}

pub fn schema(req: &PlanRequest, ds: &mut Vec<Failure>) {
    let e = &req.execution;
    let data = &req.data;
    check!(
        ds,
        req.schema_version == SCHEMA_VERSION,
        "schema_version_unsupported",
        "schema_version",
        req.schema_version,
        "version 1"
    );
    check!(
        ds,
        e.mode == "explain_only",
        "mode_unsupported",
        "execution.mode",
        &e.mode,
        "explain_only; this binary cannot authorise or execute tasks"
    );
    check!(
        ds,
        data.provenance == "invented" && req.capabilities.provenance == "invented",
        "provenance_unsupported",
        "data.provenance",
        &data.provenance,
        "invented metadata and capabilities only"
    );
}

pub fn profile(req: &PlanRequest, ds: &mut Vec<Failure>) {
    let s = &req.study;
    let data = &req.data;
    check!(
        ds,
        s.occasions == 2,
        "occasion_count_unsupported",
        "study.occasions",
        s.occasions,
        "two occasions"
    );
    check!(
        ds,
        s.exposure_domain == [0, 1, 2],
        "domain_unsupported",
        "study.exposure_domain",
        format!("{:?}", s.exposure_domain),
        "ordered [0,1,2]"
    );
    check!(
        ds,
        s.outcome_kind == OutcomeKind::Continuous,
        "outcome_not_implemented",
        "study.outcome_kind",
        format!("{:?}", s.outcome_kind),
        "continuous terminal outcome in this first metadata increment"
    );
    check!(
        ds,
        !s.allow_reentry,
        "reentry_unsupported",
        "study.allow_reentry",
        s.allow_reentry,
        "monotone observation"
    );
    check!(
        ds,
        s.ascertainment != Ascertainment::DeathOrCompetingEvent,
        "truncation_unsupported",
        "study.ascertainment",
        format!("{:?}", s.ascertainment),
        "no death or competing events under this profile"
    );
    check!(
        ds,
        s.baseline_eligibility == "observed_a1_positive_baseline_weight",
        "eligibility_unsupported",
        "study.baseline_eligibility",
        &s.baseline_eligibility,
        "observed_a1_positive_baseline_weight"
    );
    check!(
        ds,
        !s.target_id.is_empty() && !s.outcome_scale.is_empty() && !data.input_identity.is_empty(),
        "identity_missing",
        "study",
        "empty identity or scale",
        "named target, outcome scale and input identity"
    );
    let idmap = [[0, 1, 2]; 2];
    let lowmap = [[0, 0, 1]; 2];
    let maps: BTreeSet<_> = s.policies.iter().map(|p| p.maps).collect();
    let pids: BTreeSet<_> = s.policies.iter().map(|p| &p.id).collect();
    check!(
        ds,
        s.policies.len() == 2
            && maps == BTreeSet::from([idmap, lowmap])
            && pids.len() == 2
            && pids.iter().all(|x| !x.is_empty()),
        "policy_unsupported",
        "study.policies",
        "policy maps or IDs",
        "one natural and one lower-by-one policy at both occasions, with distinct IDs"
    );
    let expected_order = vec![
        "baseline".to_string(),
        s.exposures[0].clone(),
        s.observations[0].clone(),
        "later_history".into(),
        s.exposures[1].clone(),
        s.observations[1].clone(),
        s.outcome.clone(),
    ];
    check!(
        ds,
        s.observation_order == expected_order,
        "observation_order_invalid",
        "study.observation_order",
        format!("{:?}", s.observation_order),
        "baseline, A1, R2, later_history, A2, R3, Y"
    );
    let role_names = [
        &s.exposures[0],
        &s.exposures[1],
        &s.observations[0],
        &s.observations[1],
        &s.outcome,
        &s.weight,
    ];
    check!(
        ds,
        role_names.iter().collect::<BTreeSet<_>>().len() == 6,
        "column_role_collision",
        "study",
        "repeated role column",
        "distinct exposure, observation, outcome and weight columns"
    );
    for name in role_names {
        check!(
            ds,
            data.columns.contains_key(name),
            "column_missing",
            "data.columns",
            name,
            "every declared column in the schema"
        );
    }
    for (stage, history) in s.histories.iter().enumerate() {
        check!(
            ds,
            history.iter().collect::<BTreeSet<_>>().len() == history.len(),
            "duplicate_feature",
            &format!("study.histories[{stage}]"),
            "duplicate feature",
            "unique ordered features"
        );
        for feature in history {
            let valid = data
                .columns
                .get(feature)
                .is_some_and(|&t| usize::from(t) <= stage)
                && feature != &s.exposures[stage]
                && feature != &s.outcome
                && !s.observations.contains(feature)
                && !(stage == 0 && feature == &s.exposures[1]);
            check!(
                ds,
                valid,
                "future_or_unknown_predictor",
                &format!("study.histories[{stage}]"),
                feature,
                "known covariates available before this assignment"
            );
        }
    }
    check!(
        ds,
        s.histories[0].iter().all(|x| s.histories[1].contains(x))
            && s.histories[1].contains(&s.exposures[0]),
        "history_incomplete",
        "study.histories[1]",
        "missing baseline or prior exposure",
        "retain baseline history and A1 in the second history"
    );
    check!(
        ds,
        data.columns.get(&s.weight) == Some(&0),
        "post_assignment_weight",
        "study.weight",
        &s.weight,
        "baseline weight"
    );
    for name in &s.weight_dependencies {
        check!(
            ds,
            data.columns.get(name) == Some(&0)
                && s.histories.iter().all(|h| h.contains(name))
                && !s.exposures.contains(name),
            "weight_dependency_invalid",
            "study.weight_dependencies",
            name,
            "baseline information present in both histories"
        );
    }
}

pub fn capabilities(req: &PlanRequest, ds: &mut Vec<Failure>) {
    let s = &req.study;
    let e = &req.execution;
    let c = e.libraries.get("g1").map_or(0, Vec::len);
    check!(
        ds,
        (1..=8).contains(&c),
        "candidate_count_invalid",
        "execution.libraries",
        c,
        "one through eight fully specified candidates per role"
    );
    check!(
        ds,
        e.libraries
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            == BTreeSet::from(ROLES),
        "role_library_mismatch",
        "execution.libraries",
        "role keys",
        "exactly g1,q1,g2,q2,Q1,Q2"
    );
    check!(
        ds,
        e.losses.keys().map(String::as_str).collect::<BTreeSet<_>>() == BTreeSet::from(ROLES),
        "role_loss_mismatch",
        "execution.losses",
        "role keys",
        "a loss for each supported role"
    );
    match &e.tuning {
        Tuning::Tuned { inner_folds } => check!(
            ds,
            (2..=8).contains(inner_folds),
            "inner_fold_count_invalid",
            "execution.tuning.inner_folds",
            inner_folds,
            "2 through 8 nested folds"
        ),
        Tuning::Fixed {
            combination_weights: w,
        } => check!(
            ds,
            w.len() == c
                && w.iter().all(|x| x.is_finite() && *x >= 0.0)
                && (w.iter().sum::<f64>() - 1.0).abs() <= 1e-12,
            "fixed_weights_invalid",
            "execution.tuning.combination_weights",
            "invalid convex weights",
            "one finite non-negative weight per candidate, summing to one"
        ),
    }
    check!(
        ds,
        e.combiner == "proposed_convex_weighted_loss_v1",
        "combiner_unsupported",
        "execution.combiner",
        &e.combiner,
        "proposed_convex_weighted_loss_v1 (planning identity only; solver not implemented)"
    );
    let candidate_ids: BTreeSet<_> = req.capabilities.candidates.iter().map(|x| &x.id).collect();
    for candidate in &req.capabilities.candidates {
        for (key, value) in &candidate.controls {
            let valid = match key.as_str() {
                "penalty" => value.as_f64().is_some_and(|v| v.is_finite() && v >= 0.0),
                "tolerance" => value.as_f64().is_some_and(|v| v.is_finite() && v > 0.0),
                "max_iterations" => value.as_u64().is_some_and(|v| v > 0),
                _ => false,
            };
            check!(
                ds,
                valid,
                "candidate_control_unsupported",
                &format!("capabilities.{}.controls.{key}", candidate.id),
                value,
                "a supported numeric penalty, tolerance or iteration limit"
            );
        }
    }
    check!(
        ds,
        candidate_ids.len() == req.capabilities.candidates.len(),
        "duplicate_candidate",
        "capabilities.candidates",
        "repeated ID",
        "unique candidate IDs"
    );
    for role in ROLES {
        if let Some(ids) = e.libraries.get(role) {
            check!(
                ds,
                ids.len() == c && ids.iter().collect::<BTreeSet<_>>().len() == ids.len(),
                "library_shape_unsupported",
                &format!("execution.libraries.{role}"),
                ids.len(),
                "equal candidate counts and no repeated candidate in a library"
            );
            let response = if role.starts_with('g') {
                "categorical"
            } else if role.starts_with('q') {
                "binary"
            } else {
                "real"
            };
            let loss = if role.starts_with('Q') {
                "weighted_squared_error"
            } else {
                "weighted_log_loss"
            };
            check!(
                ds,
                e.losses.get(role).is_some_and(|x| x == loss),
                "loss_unsupported",
                &format!("execution.losses.{role}"),
                "incompatible loss",
                loss
            );
            for id in ids {
                match req.capabilities.candidates.iter().find(|x| &x.id == id) {
                    None => ds.push(Diagnostic::error(
                        "candidate_missing",
                        &format!("execution.libraries.{role}"),
                        id,
                        "declared candidate capability",
                    )),
                    Some(x) => {
                        check!(
                            ds,
                            !x.id.is_empty() && !x.algorithm_version.is_empty(),
                            "candidate_identity_missing",
                            "capabilities.candidates",
                            id,
                            "nonempty ID and version"
                        );
                        check!(
                            ds,
                            x.responses.iter().any(|r| r == response),
                            "response_capability_missing",
                            &format!("capabilities.{id}.responses"),
                            role,
                            response
                        );
                        check!(
                            ds,
                            !role.starts_with('g') || x.categorical_domain == s.exposure_domain,
                            "categorical_domain_mismatch",
                            &format!("capabilities.{id}.categorical_domain"),
                            id,
                            "exact declared category order"
                        );
                        check!(
                            ds,
                            x.normalised_baseline_weights && x.deterministic_seed,
                            "learner_contract_missing",
                            &format!("capabilities.{id}"),
                            id,
                            "normalised baseline weights and deterministic seeded fitting"
                        );
                    }
                }
            }
        }
    }
    check!(
        ds,
        e.numeric.precision == "float64"
            && e.numeric.quantile == "type7_exact"
            && e.numeric.reduction == "canonical_unit_order_v1"
            && e.numeric.probability_sum_tolerance == 1e-12,
        "numeric_contract_unsupported",
        "execution.numeric",
        "unsupported controls",
        "Float64, exact type-7, canonical reductions and 1e-12 probability-sum tolerance"
    );
}

pub fn partition_inputs(req: &PlanRequest, ds: &mut Vec<Failure>) {
    let s = &req.study;
    let e = &req.execution;
    let data = &req.data;
    check!(
        ds,
        (2..=16).contains(&e.outer_folds),
        "fold_count_invalid",
        "execution.outer_folds",
        e.outer_folds,
        "2 through 16; no automatic reduction"
    );
    let prefixes: BTreeSet<_> = data.unit_templates.iter().map(|x| &x.id_prefix).collect();
    check!(
        ds,
        prefixes.len() == data.unit_templates.len() && prefixes.iter().all(|s| !s.is_empty()),
        "unit_identity_invalid",
        "data.unit_templates",
        "duplicate or empty prefix",
        "unique nonempty independent-unit prefixes"
    );
    let mut total_units = 0u64;
    let mut total_rows = 0u64;
    let mut total_weight = 0.0;
    for (i, t) in data.unit_templates.iter().enumerate() {
        let path = format!("data.unit_templates[{i}]");
        check!(
            ds,
            t.copies > 0 && t.rows > 0,
            "unit_empty",
            &path,
            t.copies,
            "positive copies and rows"
        );
        check!(
            ds,
            s.sampling_unit != SamplingUnit::Participant || t.rows == 1,
            "participant_unit_invalid",
            &path,
            t.rows,
            "one row per independent participant"
        );
        check!(
            ds,
            t.observed_outcome <= t.observed_block && t.observed_block <= t.rows,
            "non_monotone_observation",
            &path,
            "R3/R2 counts",
            "0 <= R3 <= R2 <= baseline rows"
        );
        let counts = [t.rows, t.observed_block, t.observed_outcome];
        for (k, &n) in counts.iter().enumerate() {
            let w = t.weight_totals[k];
            check!(
                ds,
                w.is_finite() && ((n == 0 && w == 0.0) || (n > 0 && w > 0.0)),
                "weight_total_invalid",
                &format!("{path}.weight_totals[{k}]"),
                w,
                "positive finite total for a nonempty risk set and zero for an empty one"
            );
        }
        check!(
            ds,
            t.weight_totals[2] <= t.weight_totals[1] && t.weight_totals[1] <= t.weight_totals[0],
            "weight_totals_not_nested",
            &path,
            "risk-set totals",
            "nested totals for the same positive baseline weights"
        );
        for k in 0..2 {
            // Identical risk sets use the same canonical sum of baseline weights.
            check!(ds,
                counts[k] != counts[k + 1] || t.weight_totals[k] == t.weight_totals[k + 1],
                "unchanged_risk_weight_mismatch",
                &path,
                "different weight totals for identical nested risk sets",
                "identical totals when row counts are unchanged; a strict subset may round to the same Float64 total"
            );
            check!(
                ds,
                t.exposure_counts[k]
                    .iter()
                    .try_fold(0u64, |a, &b| a.checked_add(b))
                    == Some(counts[k]),
                "class_count_mismatch",
                &path,
                "exposure counts",
                "at-risk counts sum to their risk set"
            );
            check!(
                ds,
                t.outcome_exposure_counts[k]
                    .iter()
                    .try_fold(0u64, |a, &b| a.checked_add(b))
                    == Some(counts[k + 1]),
                "outcome_class_count_mismatch",
                &path,
                "outcome exposure counts",
                "outcome-training category counts sum to the observed transition"
            );
            check!(
                ds,
                (0..3).all(|j| t.outcome_exposure_counts[k][j] <= t.exposure_counts[k][j]),
                "outcome_class_not_subset",
                &path,
                "category counts",
                "outcome-training categories contained in at-risk categories"
            );
        }
        total_units = total_units.saturating_add(u64::from(t.copies));
        total_rows = total_rows.saturating_add(t.rows.saturating_mul(u64::from(t.copies)));
        total_weight += t.weight_totals[0] * f64::from(t.copies);
    }
    check!(
        ds,
        (2..=MAX_UNITS).contains(&total_units),
        "unit_limit",
        "data.unit_templates",
        total_units,
        "2 through 100,000 independent invented units"
    );
    check!(
        ds,
        total_rows <= 1_000_000_000_000 && total_rows > 0 && total_weight.is_finite(),
        "metadata_total_overflow",
        "data.unit_templates",
        total_rows,
        "bounded row total and finite aggregate weight"
    );
}

pub fn inventory(req: &PlanRequest, ds: &mut Vec<Failure>) {
    check!(
        ds,
        req.inventory.mode == "plan_fits" && req.inventory.entries.is_empty(),
        "component_inventory_not_implemented",
        "inventory",
        &req.inventory.mode,
        "empty plan_fits inventory; fixed/supplied components never trigger implicit fitting"
    );
}

pub fn resource_settings(req: &PlanRequest, ds: &mut Vec<Failure>) {
    let e = &req.execution;
    let data = &req.data;
    check!(
        ds,
        e.requested_workers > 0
            && e.thread_tokens > 0
            && e.memory_budget_bytes > 0
            && e.storage_budget_bytes > 0,
        "budget_invalid",
        "execution",
        "zero budget",
        "positive budgets, worker and thread counts"
    );
    check!(
        ds,
        e.retention == "all_unique_models_and_logical_arrays_v1",
        "retention_unsupported",
        "execution.retention",
        &e.retention,
        "all_unique_models_and_logical_arrays_v1"
    );
    check!(
        ds,
        e.max_attempts == 1,
        "retry_policy_unsupported",
        "execution.max_attempts",
        e.max_attempts,
        "one planned attempt; no execution or retry implementation"
    );
    check!(
        ds,
        e.io_concurrency == 1,
        "io_concurrency_unsupported",
        "execution.io_concurrency",
        e.io_concurrency,
        "one global writer for the current storage staging bound"
    );
    if let Some(env) = &req.capabilities.envelope {
        check!(
            ds,
            env.dense_matrices > 0
                && env.model_bytes_per_candidate > 0
                && env.serialised_model_bytes > 0
                && env.worker_io_bytes > 0,
            "envelope_invalid",
            "capabilities.envelope",
            "zero allocation bound",
            "positive hypothetical allocations"
        );
        check!(
            ds,
            env.reserve_percent < 100 && env.threads_per_fit == 1 && env.cancellation,
            "adapter_contract_unsupported",
            "capabilities.envelope",
            "unsupported controls",
            "reserve below 100 percent, one thread per fit and declared cancellation"
        );
    }
    check!(
        ds,
        data.encoded_columns.is_none_or(|p| p > 0),
        "encoded_width_invalid",
        "data.encoded_columns",
        "zero width",
        "positive maximum encoded width or explicit null"
    );
    check!(
        ds,
        data.encoded_columns
            .is_none_or(|p| p >= data.columns.len() as u64),
        "encoded_width_too_small",
        "data.encoded_columns",
        "less than declared source columns",
        "an envelope covering all retained numeric columns"
    );
}

pub fn inference(req: &PlanRequest) -> InferenceStatus {
    let mut reasons = Vec::new();
    if req.study.profile == Profile::PooledQuantile99 {
        reasons.push("causal_interval_unavailable_regularisation".into());
    }
    match req.study.weight_mechanism {
        WeightMechanism::Estimated => {
            reasons.push("causal_interval_unavailable_weight_mechanism".into())
        }
        WeightMechanism::Unknown => reasons.push("weight_mechanism_unknown".into()),
        WeightMechanism::KnownBaselineRule => {}
    }
    if req.study.ascertainment == Ascertainment::Unknown {
        reasons.push("outcome_ascertainment_unknown".into());
    }
    let units = req
        .data
        .unit_templates
        .iter()
        .fold(0u32, |n, u| n.saturating_add(u.copies));
    if units < 2 {
        reasons.push("causal_interval_unavailable_too_few_units".into());
    }
    reasons.extend([
        "causal_justification_unverified".into(),
        "algorithm_specific_theorem_unverified".into(),
        "numerical_validation_unverified".into(),
    ]);
    InferenceStatus {
        causal_interval: if req.study.profile == Profile::PooledQuantile99
            || req.study.weight_mechanism == WeightMechanism::Estimated
            || units < 2
        {
            IntervalBasis::Unavailable
        } else {
            IntervalBasis::Unknown
        },
        reasons,
    }
}
