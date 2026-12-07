#![forbid(unsafe_code)]
use margot_core::{encoding, graph, plan, plan_json, schema::*};

#[test]
fn canonical_sha256_matches_an_independent_byte_digest() {
    let value = serde_json::json!({"b":0,"a":[2,1]});
    assert_eq!(
        encoding::digest(&value),
        "a6f0277d50420e85d8231c2efdee2471cbd9a114d0adafdf9ea87c44a8edfdbf"
    );
    let raw = include_str!("../../../fixtures/invented-tuned.json").replacen(
        "\"penalty\": 0",
        "\"penalty\": 18446744073709551616",
        1,
    );
    assert!(encoding::parse(raw.as_bytes())
        .unwrap_err()
        .contains("integer literal"));
    let mut request = request();
    request.capabilities.candidates[0]
        .controls
        .insert("penatly".into(), 1.into());
    error(&request, "candidate_control_unsupported");
}
use std::collections::{BTreeMap, BTreeSet};

fn request() -> PlanRequest {
    encoding::parse(include_bytes!("../../../fixtures/invented-tuned.json")).unwrap()
}
fn memory_request() -> PlanRequest {
    encoding::parse(include_bytes!(
        "../../../fixtures/invented-memory-envelope.json"
    ))
    .unwrap()
}
fn error(req: &PlanRequest, code: &str) {
    let p = plan(req);
    assert_eq!(p.status, OverallStatus::Invalid, "{:?}", p.diagnostics);
    assert!(
        p.diagnostics.iter().any(|d| d.code == code),
        "missing {code}: {:?}",
        p.diagnostics
    );
    assert!(!p.execution_available);
}
fn valid(req: &PlanRequest) -> PlanReport {
    let p = plan(req);
    assert_eq!(
        p.status,
        OverallStatus::ConditionalPlan,
        "{:?}",
        p.diagnostics
    );
    p
}

#[test]
fn p01_strict_json_and_canonical_map_order() {
    let original = include_bytes!("../../../fixtures/invented-tuned.json");
    let value: serde_json::Value = serde_json::from_slice(original).unwrap();
    let reversed = format!(
        "{{{}}}",
        value
            .as_object()
            .unwrap()
            .iter()
            .rev()
            .map(|(k, v)| format!("{}:{}", serde_json::to_string(k).unwrap(), v))
            .collect::<Vec<_>>()
            .join(",")
    );
    let first = plan_json(original).unwrap();
    let second = plan_json(reversed.as_bytes()).unwrap();
    assert_eq!(first.request_digest, second.request_digest);
    assert_eq!(
        first.graph.unwrap().graph_digest,
        second.graph.unwrap().graph_digest
    );
    let mut v = value.clone();
    v["execution"]["unexpected"] = true.into();
    assert!(plan_json(&serde_json::to_vec(&v).unwrap()).is_err());
    let duplicate = String::from_utf8(original.to_vec()).unwrap().replacen(
        "\"schema_version\": 1",
        "\"schema_version\": 1, \"schema_version\": 1",
        1,
    );
    assert!(plan_json(duplicate.as_bytes())
        .unwrap_err()
        .contains("duplicate key"));
    let nested = String::from_utf8(original.to_vec()).unwrap().replacen(
        "\"penalty\": 0",
        "\"penalty\": 0, \"penalty\": 1",
        1,
    );
    assert!(plan_json(nested.as_bytes())
        .unwrap_err()
        .contains("duplicate key"));
    assert!(plan_json(b"{\"schema_version\":1e999}").is_err());
    assert!(plan_json(&vec![b' '; MAX_INPUT_BYTES + 1]).is_err());
    let mut absent = value.clone();
    absent["data"]
        .as_object_mut()
        .unwrap()
        .remove("encoded_columns");
    assert!(plan_json(&serde_json::to_vec(&absent).unwrap()).is_err());
    absent["data"]["encoded_columns"] = serde_json::Value::Null;
    assert!(plan_json(&serde_json::to_vec(&absent).unwrap()).is_ok());
    let mut r = request();
    r.study.histories[1].swap(0, 1);
    assert_ne!(encoding::digest(&request()), encoding::digest(&r));
}

#[test]
fn p02_claimed_evidence_never_promotes_invented_metadata() {
    let mut r = request();
    r.evidence.causal_justification = Some("asserted".into());
    r.evidence.data_validation = Some("claimed pass".into());
    r.evidence.execution_authority = Some("claimed approval".into());
    r.evidence.numerical_validation = Some("claimed tests".into());
    r.evidence.inference_theorem = Some("claimed theorem".into());
    let p = valid(&r);
    assert!(!p.execution_available);
    for key in [
        "data_evidence",
        "capability",
        "authorisation",
        "numerical_validation",
        "causal_justification",
    ] {
        assert_eq!(p.axes[key].status, AxisStatus::Unknown);
    }
    assert_eq!(p.graph.unwrap().ledger.actual_attempts, 0);
}

#[test]
fn p03_p04_reject_temporal_weight_mask_and_event_violations() {
    let mut r = request();
    r.study.histories[0].push("Y".into());
    error(&r, "future_or_unknown_predictor");
    let mut r = request();
    r.data.columns.insert("weight".into(), 1);
    error(&r, "post_assignment_weight");
    let mut r = request();
    r.study.weight_dependencies.push("A2".into());
    error(&r, "weight_dependency_invalid");
    let mut r = request();
    r.study.allow_reentry = true;
    error(&r, "reentry_unsupported");
    let mut r = request();
    r.data.unit_templates[0].observed_outcome = 2;
    error(&r, "non_monotone_observation");
    let mut r = request();
    r.study.ascertainment = Ascertainment::DeathOrCompetingEvent;
    error(&r, "truncation_unsupported");
    let mut r = request();
    r.study.ascertainment = Ascertainment::Unknown;
    assert!(valid(&r)
        .inference
        .reasons
        .contains(&"outcome_ascertainment_unknown".into()));
}

#[test]
fn p05_partitions_are_nested_and_keep_whole_unequal_clusters() {
    let mut r = request();
    r.study.sampling_unit = SamplingUnit::Cluster;
    for (i, t) in r.data.unit_templates.iter_mut().enumerate() {
        let size = (i % 3 + 1) as u64;
        t.rows *= size;
        t.observed_block *= size;
        t.observed_outcome *= size;
        for w in &mut t.weight_totals {
            *w *= size as f64;
        }
        for counts in t
            .exposure_counts
            .iter_mut()
            .chain(t.outcome_exposure_counts.iter_mut())
        {
            for n in counts {
                *n *= size;
            }
        }
    }
    let p = valid(&r);
    let g = p.graph.unwrap();
    for s in &g.splits {
        let parent = &g.sets[&s.parent];
        let mut seen = BTreeSet::new();
        for (train, val) in s.training.iter().zip(&s.validation) {
            let t: BTreeSet<_> = g.sets[train].units.iter().copied().collect();
            let v: BTreeSet<_> = g.sets[val].units.iter().copied().collect();
            assert!(t.is_disjoint(&v));
            assert_eq!(t.union(&v).copied().collect::<Vec<_>>(), parent.units);
            for unit in v {
                assert!(seen.insert(unit));
            }
        }
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), parent.units);
    }
    let rows: Vec<_> = g.splits[0]
        .validation
        .iter()
        .map(|s| g.sets[s].summary.rows)
        .collect();
    assert!(rows.iter().any(|n| *n != rows[0]));
}

#[test]
fn p05_p07_empty_risk_sets_fail_without_fold_reduction() {
    let mut r = request();
    for t in &mut r.data.unit_templates {
        t.observed_outcome = 0;
        t.weight_totals[2] = 0.0;
        t.outcome_exposure_counts[1] = [0; 3];
    }
    error(&r, "empty_risk_set");
    assert_eq!(r.execution.outer_folds, 5);
    let g = valid(&request()).graph.unwrap();
    assert_eq!(g.sets["all"].summary.rows, 300);
    assert_eq!(g.sets["all"].summary.r3, 270);
    for cap in g
        .tasks
        .iter()
        .filter(|t| t.kind == "training_cap" || t.kind == "final_cap")
    {
        assert_eq!(cap.rows, g.sets[&cap.read_set].summary.rows);
    }
}

#[test]
fn p06_response_capabilities_and_domain_are_checked() {
    let mut r = request();
    r.capabilities.candidates[0].responses = vec!["binary".into()];
    error(&r, "response_capability_missing");
    let rejected = plan(&r);
    assert_eq!(rejected.axes["capability"].status, AxisStatus::Failed);
    assert_eq!(rejected.axes["schema"].status, AxisStatus::Satisfied);
    let mut r = request();
    r.capabilities.candidates[0].categorical_domain = vec![2, 1, 0];
    error(&r, "categorical_domain_mismatch");
    let mut r = request();
    r.capabilities.candidates[0].normalised_baseline_weights = false;
    error(&r, "learner_contract_missing");
    let mut r = request();
    r.execution.tuning = Tuning::Tuned { inner_folds: 10 };
    let p10 = plan(&r);
    assert_ne!(p10.axes["capability"].status, AxisStatus::Failed);
    assert!(p10
        .diagnostics
        .iter()
        .all(|d| d.code != "inner_fold_count_invalid"));
    r.execution.tuning = Tuning::Tuned { inner_folds: 17 };
    error(&r, "inner_fold_count_invalid");
}

#[test]
fn p09_p29_inference_gates_are_additive_and_never_execute() {
    let mut r = request();
    r.study.inference = InferenceRequest::IntervalRequired;
    error(&r, "causal_interval_basis_unknown");
    r.study.trim = Trim::UNTRIMMED;
    error(&r, "causal_interval_basis_unknown");
    let p = plan(&r);
    assert_eq!(p.inference.causal_interval, IntervalBasis::Unknown);
    r.study.inference = InferenceRequest::PointAllowed;
    r.study.trim = Trim::try_from(0.99).unwrap();
    r.study.weight_mechanism = WeightMechanism::Estimated;
    let p = valid(&r);
    assert!(p
        .inference
        .reasons
        .contains(&"causal_interval_unavailable_weight_mechanism".into()));
    assert_eq!(p.regularisation_status, Some(RegularisationStatus::Trimmed));
    assert_eq!(
        p.regularisation_note,
        Some("approximate plug-in Wald interval holding fitted nuisance functions and empirical thresholds fixed; regularisation bias is not quantified"),
    );
    assert!(p.inference.reasons.len() > 2);
    r.study.trim = Trim::UNTRIMMED;
    assert_eq!(
        valid(&r).inference.causal_interval,
        IntervalBasis::Unavailable
    );
    r.study.inference = InferenceRequest::IntervalRequired;
    error(&r, "causal_interval_unavailable_weight_mechanism");
    r.study.weight_mechanism = WeightMechanism::Unknown;
    error(&r, "causal_interval_basis_unknown");
    let p = plan(&r);
    assert_eq!(p.inference.causal_interval, IntervalBasis::Unknown);
    assert!(p
        .inference
        .reasons
        .contains(&"weight_mechanism_unknown".into()));
    assert!(!p
        .inference
        .reasons
        .contains(&"causal_interval_unavailable_weight_mechanism".into()));
}

#[test]
fn p10_supplied_components_never_fall_back_to_fitting() {
    let mut r = request();
    r.inventory.mode = "fixed_components".into();
    let p = plan(&r);
    assert!(p.graph.is_none());
    error(&r, "component_inventory_not_implemented");
    let mut r = request();
    r.inventory.entries.push("unverified-checkpoint".into());
    error(&r, "component_inventory_not_implemented");
}

#[test]
fn p11_p12_p14_reference_graph_counts_and_reuse() {
    for (reuse, terminal, unique) in [
        (false, false, 3420),
        (true, false, 2970),
        (false, true, 2880),
        (true, true, 2505),
    ] {
        let mut r = request();
        r.execution.root_child_reuse = reuse;
        r.execution.terminal_q_sharing = terminal;
        let g = valid(&r).graph.unwrap();
        let l = &g.ledger;
        assert_eq!(
            (
                l.training_contexts,
                l.bundles,
                l.mechanism_bundles,
                l.outcome_bundles
            ),
            (30, 190, 120, 70)
        );
        assert_eq!(
            (l.inner_fits, l.refits, l.logical_fits, l.unique_fits),
            (2850, 570, 3420, unique)
        );
        assert_eq!(
            (
                l.selected_prediction_requests,
                l.selected_prediction_constituent_upper_bound,
                l.training_targets,
                l.final_stages
            ),
            (450, 1350, 110, 20)
        );
        assert_eq!(
            (l.training_caps, l.final_caps, l.factor_occasion_tasks),
            (60, 2, 190)
        );
        for ids in g.fit_reuse_groups.values() {
            let first = &g.tasks[ids[0]];
            for &id in ids {
                assert_eq!(first.seed, g.tasks[id].seed);
                assert_eq!(
                    g.sets[&first.read_set].membership_digest,
                    g.sets[&g.tasks[id].read_set].membership_digest
                );
            }
        }
    }
}

#[test]
fn p13_fixed_mode_has_no_selection_or_child_contexts() {
    let mut r = request();
    for library in r.execution.libraries.values_mut() {
        library.truncate(1);
    }
    r.execution.tuning = Tuning::Fixed {
        combination_weights: vec![1.0],
    };
    let g = valid(&r).graph.unwrap();
    assert_eq!(g.ledger.logical_fits, 40);
    assert_eq!(g.ledger.ensemble_solves, 0);
    assert_eq!(g.ledger.training_contexts, 5);
    assert_eq!(g.splits.len(), 1);
    let mut r = request();
    r.execution.tuning = Tuning::Fixed {
        combination_weights: vec![0.2, 0.3, 0.5],
    };
    assert_eq!(valid(&r).graph.unwrap().ledger.logical_fits, 120);
}

#[test]
fn p15_p16_graph_rejects_training_leakage_and_backward_edges() {
    let mut g = valid(&request()).graph.unwrap();
    let first_stage = g
        .tasks
        .iter()
        .position(|t| t.kind == "inner_fit" && t.role.as_deref() == Some("Q1"))
        .unwrap();
    let root_mechanism = g
        .tasks
        .iter()
        .position(|t| t.kind == "refit" && t.role.as_deref() == Some("g1"))
        .unwrap();
    g.tasks[first_stage].dependencies.push(root_mechanism);
    assert_eq!(
        graph::validate_graph(&g).unwrap_err().code,
        "training_information_leak"
    );
    let mut g = valid(&request()).graph.unwrap();
    let barrier = g
        .tasks
        .iter()
        .position(|t| t.kind == "freeze_barrier")
        .unwrap();
    let fit = g.tasks.iter().position(|t| t.kind == "inner_fit").unwrap();
    g.tasks[fit].dependencies.push(barrier);
    assert_eq!(
        graph::validate_graph(&g).unwrap_err().code,
        "graph_structure_invalid"
    );
}

#[test]
fn p17_no_all_data_refit_and_no_dispatched_work() {
    let g = valid(&request()).graph.unwrap();
    assert!(g
        .tasks
        .iter()
        .filter(|t| t.kind == "refit")
        .all(|t| t.read_set != "all"));
    assert_eq!(g.ledger.actual_attempts, 0);
    assert_eq!(g.ledger.planned_attempts, g.ledger.unique_fits);
    let barrier = g
        .tasks
        .iter()
        .position(|t| t.kind == "freeze_barrier")
        .unwrap();
    assert!(g
        .tasks
        .iter()
        .filter(|t| t.kind == "inner_fit" || t.kind == "refit")
        .all(|t| t.id < barrier));
}

fn individual_request() -> PlanRequest {
    let mut r = request();
    let templates = r.data.unit_templates.clone();
    r.data.unit_templates.clear();
    for t in templates {
        for j in 0..t.copies {
            let mut u = t.clone();
            u.id_prefix = format!("{}-{j:04}", t.id_prefix);
            u.copies = 1;
            r.data.unit_templates.push(u);
        }
    }
    r.data
        .unit_templates
        .sort_by(|a, b| a.id_prefix.cmp(&b.id_prefix));
    r
}
fn fit_keys(g: &graph::Graph, set: &str) -> BTreeMap<usize, String> {
    g.tasks
        .iter()
        .filter(|t| (t.kind == "inner_fit" || t.kind == "refit") && t.read_set == set)
        .map(|t| (t.id, t.computation_key.clone()))
        .collect()
}
#[test]
fn p18_metadata_perturbations_protect_outer_and_inner_training_keys() {
    let original = individual_request();
    let g = valid(&original).graph.unwrap();
    for (validation, training) in [
        (
            g.splits[0].validation[0].clone(),
            g.splits[0].training[0].clone(),
        ),
        (
            g.splits[1].validation[0].clone(),
            g.splits[1].training[0].clone(),
        ),
    ] {
        let mut changed = original.clone();
        for &i in &g.sets[&validation].units {
            for w in &mut changed.data.unit_templates[i].weight_totals {
                *w *= 2.0;
            }
        }
        changed.data.input_identity = "changed-whole-cohort-provenance".into();
        let next = valid(&changed).graph.unwrap();
        assert_eq!(
            g.splits[0].assignment_digest,
            next.splits[0].assignment_digest
        );
        let before = fit_keys(&g, &training);
        assert!(!before.is_empty());
        assert_eq!(before, fit_keys(&next, &training));
    }
    let mut changed = original;
    changed.execution.seed += 1;
    assert_ne!(
        g.splits[0].assignment_digest,
        valid(&changed).graph.unwrap().splits[0].assignment_digest
    );
}

#[test]
fn p19_p20_p22_p23_memory_envelopes_admit_three_one_zero_workers() {
    for (budget, workers) in [
        (2 * 1024u64.pow(3), 3),
        (1024u64.pow(3), 1),
        (512 * 1024u64.pow(2), 0),
    ] {
        let mut r = memory_request();
        r.execution.memory_budget_bytes = budget;
        let p = plan(&r);
        let m = p.resources.unwrap();
        assert_eq!(m.shared_bytes, 76_388_608);
        assert_eq!(m.worker_bytes, 452_846_592);
        assert_eq!(m.context_bytes_per_row, 544);
        assert_eq!(m.context_live_rows, 180_000);
        assert_eq!(m.adapter_bytes, 153_600_000);
        assert_eq!(m.admitted_workers, workers);
        assert_eq!(m.final_phase_bytes, 16_800_000 + 64 * 1024u64.pow(2));
        assert_eq!(
            p.status,
            if workers == 0 {
                OverallStatus::Invalid
            } else {
                OverallStatus::ConditionalPlan
            }
        );
    }
    let mut r = memory_request();
    r.capabilities.envelope.as_mut().unwrap().dense_matrices = 4;
    assert_eq!(valid(&r).resources.unwrap().admitted_workers, 2);
}

#[test]
fn p21_unknown_and_overflowing_bounds_do_not_certify_resources() {
    let mut r = request();
    r.data.encoded_columns = None;
    let p = valid(&r);
    assert!(p.resources.is_none());
    assert_eq!(p.axes["resources"].status, AxisStatus::Unknown);
    let mut r = request();
    r.data.encoded_columns = Some(u64::MAX);
    error(&r, "resource_arithmetic_overflow");
    let mut r = request();
    r.execution.storage_budget_bytes = 1;
    error(&r, "resource_budget_infeasible");
}

#[test]
fn p24_storage_includes_retained_outputs_old_files_and_staging() {
    let mut r = request();
    r.execution.existing_storage_bytes = 12345;
    let m = valid(&r).resources.unwrap();
    assert_eq!(
        m.peak_storage_bytes,
        m.retained_storage_bytes + m.write_staging_bytes + 12345
    );
    assert!(m.retained_storage_bytes > 2970 * 8 * 1024u64.pow(2));
    assert!(m.write_staging_bytes >= 8 * 1024u64.pow(2) + 4096);
}

#[test]
fn p30_uncapped_graph_and_buffers_are_distinct() {
    for (reuse, terminal, unique) in [
        (false, false, 2520),
        (true, false, 2220),
        (false, true, 1980),
        (true, true, 1755),
    ] {
        let mut r = memory_request();
        r.study.trim = Trim::UNTRIMMED;
        r.execution.root_child_reuse = reuse;
        r.execution.terminal_q_sharing = terminal;
        let p = valid(&r);
        let g = p.graph.unwrap();
        let l = g.ledger;
        assert_eq!(
            (l.bundles, l.mechanism_bundles, l.outcome_bundles),
            (140, 70, 70)
        );
        assert_eq!((l.logical_fits, l.unique_fits), (2520, unique));
        assert_eq!(
            (
                l.selected_prediction_requests,
                l.factor_occasion_tasks,
                l.training_targets
            ),
            (390, 130, 110)
        );
        assert_eq!((l.training_caps, l.final_caps), (0, 0));
        let m = p.resources.unwrap();
        assert_eq!(m.context_bytes_per_row, 528);
        assert_eq!(m.worker_bytes, 449_966_592);
        assert!(g
            .tasks
            .iter()
            .filter(|t| t.kind == "selected_prediction"
                && t.context.starts_with("root/")
                && (t.role.as_deref() == Some("g1") || t.role.as_deref() == Some("q1")))
            .all(|t| t.read_set.contains("outer/valid")));
    }
}

#[test]
fn overflow_and_planner_limits_fail_before_unbounded_expansion() {
    let mut r = request();
    r.data.unit_templates[0].copies = u32::MAX;
    error(&r, "unit_limit");
    let mut r = request();
    r.data.unit_templates[0].rows = u64::MAX;
    error(&r, "metadata_total_overflow");
    assert!(plan_json(b"{\"schema_version\":18446744073709551616}").is_err());
}

#[test]
fn consumed_policy_weights_and_response_change_relevant_keys() {
    let mut r = request();
    r.execution.tuning = Tuning::Fixed {
        combination_weights: vec![0.2, 0.3, 0.5],
    };
    let base = valid(&r).graph.unwrap();
    let role_keys = |g: &graph::Graph, role: &str| {
        g.tasks
            .iter()
            .filter(|t| t.kind == "refit" && t.role.as_deref() == Some(role))
            .map(|t| t.computation_key.clone())
            .collect::<Vec<_>>()
    };
    let mut changed = r.clone();
    changed.execution.tuning = Tuning::Fixed {
        combination_weights: vec![0.3, 0.3, 0.4],
    };
    let next = valid(&changed).graph.unwrap();
    assert_eq!(role_keys(&base, "Q2"), role_keys(&next, "Q2"));
    assert_ne!(role_keys(&base, "Q1"), role_keys(&next, "Q1"));
    let mut changed = r.clone();
    let a = changed.study.policies[0].maps;
    changed.study.policies[0].maps = changed.study.policies[1].maps;
    changed.study.policies[1].maps = a;
    let next = valid(&changed).graph.unwrap();
    assert_eq!(role_keys(&base, "g2"), role_keys(&next, "g2"));
    assert_ne!(role_keys(&base, "Q1"), role_keys(&next, "Q1"));
    let mut changed = r;
    changed.study.outcome_scale = "different declared outcome units".into();
    let next = valid(&changed).graph.unwrap();
    assert_eq!(role_keys(&base, "g2"), role_keys(&next, "g2"));
    assert_ne!(role_keys(&base, "Q2"), role_keys(&next, "Q2"));
}

#[test]
fn unchanged_risk_sets_require_identical_baseline_weight_totals() {
    let mut r = request();
    r.data.unit_templates[0].weight_totals = [1.0, 0.5, 0.25];
    error(&r, "unchanged_risk_weight_mismatch");
    // A removed positive contribution can be below Float64 resolution.
    let mut r = request();
    r.study.sampling_unit = SamplingUnit::Cluster;
    r.data.unit_templates[0].rows = 2;
    r.data.unit_templates[0].exposure_counts[0] = [2, 0, 0];
    let p = valid(&r);
    assert_eq!(p.axes["data_evidence"].status, AxisStatus::Unknown);
}

#[test]
fn convex_selection_declares_aligned_predictions_response_and_weights() {
    let g = valid(&request()).graph.unwrap();
    for solve in g.tasks.iter().filter(|t| t.kind == "ensemble_solve") {
        for required in [
            "aligned_out_of_fold_predictions",
            "validation_response_or_recursive_target",
            "normalised_baseline_weights",
        ] {
            assert!(solve.read_roles.contains(&required.to_string()));
        }
        let inputs: Vec<_> = solve.dependencies.iter().map(|&i| &g.tasks[i]).collect();
        assert_eq!(
            inputs
                .iter()
                .filter(|t| t.kind == "candidate_validation_prediction")
                .count(),
            15
        );
        assert_eq!(
            inputs
                .iter()
                .filter(|t| t.kind == "validation_loss")
                .count(),
            15
        );
        if solve.role.as_deref() == Some("Q1") {
            assert_eq!(
                inputs
                    .iter()
                    .filter(|t| t.kind == "training_target")
                    .count(),
                5
            );
        }
    }
}

#[test]
fn canonical_float_fields_match_golden_bytes_and_digest() {
    let value = serde_json::json!({"weight_totals": [7.0, 1.0000000000000002, 0.1],
        "controls": {"tolerance": 1e-12, "penalty": 0.125}});
    assert_eq!(
        encoding::canonical(&value).to_string(),
        r#"{"controls":{"penalty":0.125,"tolerance":1e-12},"weight_totals":[7.0,1.0000000000000002,0.1]}"#
    );
    assert_eq!(
        encoding::digest(&value),
        "860c5e137268eb0733d48bddcd1400b749c240e109511b3ef33c82552e45836b"
    );
}

#[test]
fn planning_resolves_trim_in_both_schema_versions_and_binds_it_to_the_request() {
    use serde_json::{json, Value};

    for version in [1, 2] {
        let mut input = serde_json::to_value(request()).unwrap();
        input["schema_version"] = json!(version);
        let encode = |input: &Value| serde_json::to_vec(input).unwrap();
        let explicit = encoding::parse(&encode(&input)).unwrap();
        let study = input["study"].as_object_mut().unwrap();
        study.remove("trim");
        study.insert("profile".into(), json!("pooled_quantile99"));
        let alias = encoding::parse(&encode(&input)).unwrap();
        assert_eq!(encoding::digest(&explicit), encoding::digest(&alias));
        let report = plan(&alias);
        assert_eq!(report.status, OverallStatus::ConditionalPlan);
        assert_eq!(report.schema_version, version);
        assert_eq!(report.trim, Some(0.99));
        assert_eq!(
            report.regularisation_status,
            Some(RegularisationStatus::Trimmed)
        );

        input["study"]["trim"] = json!(0.999);
        assert!(encoding::parse(&encode(&input))
            .unwrap_err()
            .contains("profile and trim disagree"));
        input["study"].as_object_mut().unwrap().remove("profile");
        let changed = encoding::parse(&encode(&input)).unwrap();
        assert_ne!(encoding::digest(&explicit), encoding::digest(&changed));
        for invalid in [
            json!(0.0),
            json!(-1),
            json!(1.01),
            json!("0.999"),
            Value::Null,
        ] {
            input["study"]["trim"] = invalid;
            assert!(encoding::parse(&encode(&input)).is_err());
        }
        input["study"].as_object_mut().unwrap().remove("trim");
        assert!(encoding::parse(&encode(&input))
            .unwrap_err()
            .contains("expected trim or profile"));
        input["study"]["profile"] = json!("uncapped_reference");
        assert_eq!(
            encoding::parse(&encode(&input)).unwrap().study.trim,
            Trim::UNTRIMMED
        );
    }
}

#[test]
fn trim_scope_parses_canonicalises_and_binds_cap_keys_only() {
    use serde_json::json;

    let mut base = serde_json::to_value(request()).unwrap();
    let encode = |v: &serde_json::Value| serde_json::to_vec(v).unwrap();
    let omitted = encoding::parse(&encode(&base)).unwrap();

    // Explicit pooled_all matches omitted byte-for-byte on digest and graph keys.
    base["study"]["trim_scope"] = json!("pooled_all");
    let explicit_all = encoding::parse(&encode(&base)).unwrap();
    assert_eq!(encoding::digest(&omitted), encoding::digest(&explicit_all));
    let rep_omitted = plan(&omitted);
    let rep_all = plan(&explicit_all);
    assert_eq!(rep_omitted.trim_scope, None);
    assert_eq!(rep_all.trim_scope, None);
    assert_eq!(
        rep_omitted.graph.as_ref().unwrap().graph_digest,
        rep_all.graph.as_ref().unwrap().graph_digest
    );

    // Nondefault scope changes cap task keys while keeping nuisance-fit keys/seeds identical.
    base["study"]["trim_scope"] = json!("per_occasion_positive");
    let per_occ = encoding::parse(&encode(&base)).unwrap();
    assert_eq!(per_occ.study.trim.scope(), TrimScope::PerOccasionPositive);
    let rep_per_occ = plan(&per_occ);
    assert_eq!(rep_per_occ.trim_scope, Some(TrimScope::PerOccasionPositive));
    let g_all = rep_all.graph.as_ref().unwrap();
    let g_occ = rep_per_occ.graph.as_ref().unwrap();
    assert_ne!(g_all.graph_digest, g_occ.graph_digest);
    let mut cap_changed = 0usize;
    for (ta, tb) in g_all.tasks.iter().zip(&g_occ.tasks) {
        assert_eq!(ta.kind, tb.kind);
        if matches!(ta.kind.as_str(), "training_cap" | "final_cap") {
            assert_ne!(ta.computation_key, tb.computation_key);
            cap_changed += 1;
        }
        if matches!(ta.kind.as_str(), "inner_fit" | "refit")
            && matches!(ta.role.as_deref(), Some("g1" | "g2" | "q1" | "q2" | "Q2"))
        {
            assert_eq!(ta.computation_key, tb.computation_key);
            assert_eq!(ta.seed, tb.seed);
        }
    }
    assert!(cap_changed > 0);

    // trim = 1.0 canonicalises to Trim::UNTRIMMED for every valid scope.
    for scope in ["pooled_all", "pooled_positive", "per_occasion_positive"] {
        base["study"]["trim"] = json!(1.0);
        base["study"]["trim_scope"] = json!(scope);
        let untrimmed = encoding::parse(&encode(&base)).unwrap();
        assert_eq!(untrimmed.study.trim, Trim::UNTRIMMED);
    }

    // Legacy pooled_quantile99 combined with positive-only scope is rejected.
    base["study"].as_object_mut().unwrap().remove("trim");
    base["study"]["profile"] = json!("pooled_quantile99");
    base["study"]["trim_scope"] = json!("per_occasion_positive");
    assert!(encoding::parse(&encode(&base))
        .unwrap_err()
        .contains("pooled_quantile99"));

    // Unknown scope string is rejected.
    base["study"].as_object_mut().unwrap().remove("profile");
    base["study"]["trim"] = json!(0.99);
    base["study"]["trim_scope"] = json!("not_a_scope");
    assert!(encoding::parse(&encode(&base)).is_err());
}
