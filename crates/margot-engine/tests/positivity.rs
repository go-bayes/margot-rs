#![forbid(unsafe_code)]
pub mod common;

use common::multi_wave::input;
use margot_engine::{MultiWaveRunInput, PositivityInput, RunInput};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    process::{Command, Output, Stdio},
};

fn cli(command: &str, args: &[&str], stdin: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_margot-rs"))
        .args([command, "-"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(stdin).unwrap();
    child.wait_with_output().unwrap()
}

fn command_json(command: &str, args: &[&str], input: &Value) -> Value {
    let result = cli(command, args, &serde_json::to_vec(input).unwrap());
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

fn risk(delta: Value) -> Value {
    json!({"kind": "risk_ratio_ipsi", "treated_level": 1, "delta": delta})
}

fn audit(run: &Value, complete: bool, fit_q: bool) -> Value {
    let mut c = run["cohort"].clone();
    let waves = c["exposure"].as_array().unwrap().len();
    c.as_object_mut().unwrap().remove("outcome");
    c["original_missingness"]
        .as_object_mut()
        .unwrap()
        .remove("Y");
    let masks = c["observation_masks"].as_array().unwrap()[..waves].to_vec();
    c["observation_masks"] = if complete {
        json!({"kind": "complete"})
    } else {
        json!({"kind": "explicit", "masks": masks})
    };
    c["observation_reason"]
        .as_array_mut()
        .unwrap()
        .truncate(if complete { 0 } else { waves - 1 });
    let mut config = run["config"].as_object().unwrap().clone();
    config.retain(|name, _| {
        [
            "outer_folds",
            "inner_folds",
            "root_seed",
            "combiner",
            "all_zero_policy",
            "exposure",
            "observation",
        ]
        .contains(&name.as_str())
    });
    if !fit_q {
        config.remove("observation");
    }
    json!({"schema_version": 1, "cohort": c, "config": config,
        "policies": {"natural": risk(json!(1.0)), "up": risk(json!(2.0)), "down": risk(json!(0.5)),
            "static": {"kind":"deterministic_map","images":[1,1]}}})
}

fn one_outcome_batch(run: &Value) -> Value {
    let mut shared = run["cohort"].clone();
    let y = shared.as_object_mut().unwrap().remove("outcome").unwrap();
    let final_mask = shared["observation_masks"]
        .as_array_mut()
        .unwrap()
        .pop()
        .unwrap();
    let reason = shared["observation_reason"]
        .as_array_mut()
        .unwrap()
        .pop()
        .unwrap();
    let missing = shared["original_missingness"]
        .as_object_mut()
        .unwrap()
        .remove("Y")
        .unwrap();
    json!({"schema_version":2,"shared":shared,"natural":run["natural"],"shift":run["shift"],
        "config":run["config"],"outcomes":[{"name":"y","outcome_kind":"continuous","outcome":y,
            "final_mask":final_mask,"final_observation_reason":reason,"outcome_original_missingness":missing}]})
}

fn close(value: &Value, expected: f64) {
    let v = value.as_f64().unwrap();
    assert!((v - expected).abs() < 1e-10, "{v} != {expected}");
}

#[test]
fn one_occasion_complete_audit_splits_ratios_and_previews_caps() {
    let run = serde_json::to_value(input(1, false, 8)).unwrap();
    let mut request = audit(&run, true, false);
    request["config"]["trim"] = json!(0.05);
    request["policies"]["up"] = risk(json!(20.0));
    let result = command_json("positivity", &[], &request);
    assert_eq!(result["baseline"]["censoring_mode"], "complete");
    assert_eq!(result["baseline"]["independent_units"], 8);
    assert_eq!(result["baseline"]["sampling_unit"], "cluster");
    assert_eq!(result["exposure_laws"][0]["weighted_brier_score"], 0.5);
    assert_eq!(
        result["exposure_laws"][0]["levels"][0]["min_outer_train_count"],
        8
    );
    assert_eq!(result["learning"].as_array().unwrap().len(), 2);
    assert_eq!(
        result["policies"]["up"]["occasions"][0]["mechanical_branch_count"],
        16
    );
    assert_eq!(
        result["policies"]["up"]["occasions"][0]["mechanical_constants"],
        json!([0.05])
    );
    assert_eq!(
        result["policies"]["up"]["occasions"][0]["estimated_positive_count"],
        16
    );
    assert_eq!(
        result["policies"]["up"]["occasions"][0]["lower_tail_lt_0_1_fraction"],
        0.0
    );
    close(
        &result["policies"]["up"]["occasions"][0]["prevalence"][1]["implied_shifted_prevalence"],
        0.975,
    );
    close(
        &result["policies"]["down"]["occasions"][0]["prevalence"][1]["implied_shifted_prevalence"],
        0.25,
    );
    close(
        &result["policies"]["up"]["occasions"][0]["weighted_mean_ratio"],
        1.0,
    );
    assert_eq!(
        result["policies"]["static"]["occasions"][0]["policy_zero_count"],
        16
    );
    assert_eq!(
        result["policies"]["static"]["preview_cap"]["preview_basis"],
        "exposure_only"
    );
    assert_eq!(
        result["policies"]["static"]["preview_cap"]["threshold"],
        0.0
    );
    assert_eq!(
        result["policies"]["static"]["blocking_reasons"],
        json!(["empty_positive_support"])
    );
    assert_eq!(result["report_detail"], "compact");
    assert!(result.get("cross_fitted_laws").is_none());
    assert!(result["learning"][0].get("inner_membership").is_none());
    assert!(result["policies"]["up"]
        .get("raw_exposure_ratios")
        .is_none());
    request["policies"] = json!({});
    assert_eq!(
        command_json("positivity", &[], &request)["learning"],
        result["learning"]
    );
}

#[test]
fn clustered_dropout_matches_schema_two_exposure_laws_and_threads() {
    for waves in [2, 3] {
        let mut run = serde_json::to_value(input(waves, false, 16)).unwrap();
        run["config"]["exposure"] = json!([
            {"algorithm":"mean"},
            {"algorithm":{"forest":{"n_trees":3,"max_depth":2,"min_node_size":2}}}
        ]);
        let mut request = audit(&run, false, true);
        request["config"]["trim"] = json!(0.99);
        let serial = cli(
            "positivity",
            &["--threads", "1", "--report-detail", "full"],
            &serde_json::to_vec(&request).unwrap(),
        );
        let parallel = cli(
            "positivity",
            &["--threads", "3", "--report-detail", "full"],
            &serde_json::to_vec(&request).unwrap(),
        );
        assert!(
            serial.status.success(),
            "{}",
            String::from_utf8_lossy(&serial.stdout)
        );
        assert_eq!(serial.stdout, parallel.stdout);
        let report: Value = serde_json::from_slice(&serial.stdout).unwrap();
        let fitted = command_json("run", &[], &run);
        assert_eq!(
            report["exposure_law_digests"],
            fitted["exposure_law_digests"]
        );
        assert_eq!(report["cohort_digest"], fitted["exposure_content_digest"]);
        assert_eq!(report["fold_digest"], fitted["fold_digest"]);
        assert_eq!(report["outer_membership"], fitted["outer_membership"]);
        assert_eq!(
            report["observation_laws"].as_array().unwrap().len(),
            waves - 1
        );
        assert_eq!(
            report["policies"]["up"]["preview_cap"]["preview_basis"],
            "pre_outcome_joint_through_q_T_minus_1"
        );
        assert!(
            report["policies"]["up"]["occasions"][waves - 1]["pre_outcome_retention_adjusted"]
                ["cluster_ess"]
                .is_number()
        );
        let mut batch = one_outcome_batch(&run);
        batch["shift"] = risk(json!(2.0));
        let batch_report = command_json("run-batch", &["--report-detail", "compact"], &batch);
        assert_eq!(
            batch_report["exposure_law_digests"],
            report["exposure_law_digests"]
        );
        assert_eq!(
            batch_report["outcomes"]["y"]["exposure_law_digests"],
            report["exposure_law_digests"]
        );
        assert_eq!(batch_report["policy_kind"]["shift"], "risk_ratio_ipsi");
    }
}

#[test]
fn missing_exposure_class_blocks_the_audit_without_aborting_it() {
    let mut run = serde_json::to_value(input(2, false, 8)).unwrap();
    run["cohort"]["exposure_domain"] = json!([0, 1, 2]);
    // Collapse all non-null exposures to level 0 (fewer than two observed classes)
    // so multinomial fails closed with MissingClasses and blocks the audit.
    for occ in run["cohort"]["exposure"].as_array_mut().unwrap() {
        for val in occ.as_array_mut().unwrap() {
            if !val.is_null() {
                *val = json!(0);
            }
        }
    }
    run["config"]["exposure"] = json!([{"algorithm":"multinomial"}]);
    run["natural"] = json!([0, 1, 2]);
    run["shift"] = json!([1, 1, 2]);
    let mut request = audit(&run, false, true);
    request["policies"] = json!({
        "natural": {"kind":"deterministic_map", "images":run["natural"]},
        "shift": {"kind":"deterministic_map", "images":run["shift"]}
    });
    let report = command_json("positivity", &["--report-detail", "full"], &request);
    assert_eq!(report["status"], "completed");
    let learning = report["learning"].as_array().unwrap();
    assert_eq!(learning.len(), 6);
    for fold in 0..2 {
        for occasion in 1..=2 {
            let task = format!("outer/{fold}/m1/g{occasion}");
            let record = learning.iter().find(|r| r["task"] == task).unwrap();
            assert_eq!(record["combination"]["method"], "all_candidates_failed");
            assert!(record["candidates"][0]["failure"]
                .as_str()
                .unwrap()
                .contains("missing: [1, 2]"));
        }
    }
    for occasion in report["exposure_laws"].as_array().unwrap() {
        assert_eq!(occasion["missing_predictions"], occasion["reached"]);
    }
    assert_eq!(report["observation_laws"][0]["missing_predictions"], 0);
    for laws in report["cross_fitted_laws"].as_object().unwrap().values() {
        assert!(laws[0]["g"].is_null());
        assert!(laws[0]["q"].is_number());
        assert!(laws[1].is_null());
    }
    for policy in report["policies"].as_object().unwrap().values() {
        assert!(policy["blocking_reasons"]
            .as_array()
            .unwrap()
            .contains(&json!("exposure_law_fit_failed")));
        assert_eq!(policy["occasions"].as_array().unwrap().len(), 2);
    }
    let batch = one_outcome_batch(&run);
    for (command, request) in [("run", run), ("run-batch", batch)] {
        let output = cli(command, &[], &serde_json::to_vec(&request).unwrap());
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stdout).contains("AllCandidatesFailed"));
    }
}

#[test]
fn zero_mass_is_diagnostic_even_when_the_observed_ratio_is_mechanical() {
    let run = serde_json::to_value(common::multi_wave::input_atoms(1, false, 8, &[0])).unwrap();
    let request = audit(&run, true, false);
    let report = command_json("positivity", &["--report-detail", "full"], &request);
    let up = &report["policies"]["up"];
    assert_eq!(
        up["blocking_reasons"],
        json!([
            "unseen_demanded_level_in_training_fold",
            "zero_fitted_destination_mass"
        ])
    );
    assert_eq!(
        up["occasions"][0]["zero_fitted_destination_mass_count"],
        report["baseline"]["n_participants"]
    );
    assert_eq!(
        up["occasions"][0]["mechanical_branch_count"],
        report["baseline"]["n_participants"]
    );
    assert_eq!(up["occasions"][0]["estimated_positive_count"], 0);
    assert_eq!(report["policies"]["down"]["blocking_reasons"], json!([]));
    assert_eq!(
        report["exposure_laws"][0]["levels"][1]["zero_count_train_folds"],
        2
    );

    let mut sparse = audit(
        &serde_json::to_value(input(1, false, 8)).unwrap(),
        true,
        false,
    );
    sparse["cohort"]["exposure_domain"] = json!([0, 1, 2]);
    sparse["policies"] = json!({
        "natural": {"kind":"deterministic_map", "images":[0,1,2]},
        "undefined": {"kind":"deterministic_map", "images":[0,1,0]},
        "unsupported": {"kind":"deterministic_map", "images":[1,0,2]}
    });
    let membership = command_json("positivity", &["--report-detail", "full"], &sparse)
        ["outer_membership"]
        .clone();
    let ids = sparse["cohort"]["participant_id"]
        .as_array()
        .unwrap()
        .clone();
    for (i, id) in ids.iter().enumerate() {
        sparse["cohort"]["exposure"][0][i] = membership[id.as_str().unwrap()].clone();
    }
    let sparse = command_json("positivity", &[], &sparse);
    assert_eq!(
        sparse["exposure_laws"][0]["zero_observed_mass"],
        sparse["baseline"]["n_participants"]
    );
    assert!(sparse["exposure_laws"][0]["weighted_log_loss"].is_null());
    assert_eq!(sparse["policies"]["natural"]["blocking_reasons"], json!([]));
    let undefined = &sparse["policies"]["undefined"];
    assert_eq!(
        undefined["blocking_reasons"],
        json!(["undefined_observed_ratio"])
    );
    assert_eq!(
        undefined["occasions"][0]["zero_fitted_destination_mass_count"],
        0
    );
    assert!(
        undefined["occasions"][0]["invalid_ratio_count"]
            .as_u64()
            .unwrap()
            > 0
    );
    let unsupported = &sparse["policies"]["unsupported"];
    assert!(unsupported["blocking_reasons"]
        .as_array()
        .unwrap()
        .contains(&json!("zero_fitted_destination_mass")));
    assert!(!unsupported["blocking_reasons"]
        .as_array()
        .unwrap()
        .contains(&json!("undefined_observed_ratio")));
}

#[test]
fn masks_and_outcome_fields_are_rejected() {
    let run = serde_json::to_value(input(2, false, 8)).unwrap();
    let valid = audit(&run, false, false);
    for (section, name, value) in [
        ("cohort", "outcome", json!([])),
        ("cohort", "outcome_kind", json!("continuous")),
        ("cohort", "R3", json!([])),
        ("config", "terminal", json!([])),
        ("config", "stage_one", json!([])),
        ("policies", "legacy", json!([0, 1])),
    ] {
        let mut bad = valid.clone();
        bad[section][name] = value;
        assert!(
            serde_json::from_value::<PositivityInput>(bad).is_err(),
            "{section}/{name}"
        );
    }
    // observation_final requires final_mask and a nonempty learner library
    let mut bad_obs_final = valid.clone();
    bad_obs_final["config"]["observation_final"] = json!([]);
    assert!(serde_json::from_value::<PositivityInput>(bad_obs_final)
        .unwrap()
        .run()
        .is_err());
    let mut bad_obs_no_mask = valid.clone();
    bad_obs_no_mask["config"]["observation_final"] = json!([{"algorithm": "mean"}]);
    assert!(serde_json::from_value::<PositivityInput>(bad_obs_no_mask)
        .unwrap()
        .run()
        .is_err());
    for (section, path, value) in [
        ("observation_masks", "kind", json!("complete")),
        ("original_missingness", "Y", json!([])),
        (
            "covariates",
            "R3",
            json!({"available_occasion":2,"values":[]}),
        ),
        (
            "covariates",
            "late",
            json!({"available_occasion":3,"values":[]}),
        ),
    ] {
        let mut bad = valid.clone();
        bad["cohort"][section][path] = value;
        assert!(
            cli("positivity", &[], &serde_json::to_vec(&bad).unwrap())
                .status
                .code()
                == Some(2)
        );
    }
    let complete = audit(&run, true, false);
    assert!(serde_json::from_value::<PositivityInput>(complete)
        .unwrap()
        .run()
        .is_err());
    let one = serde_json::to_value(input(1, false, 8)).unwrap();
    for complete in [false, true] {
        assert!(
            serde_json::from_value::<PositivityInput>(audit(&one, complete, true))
                .unwrap()
                .run()
                .is_err()
        );
    }
    let mut duplicate = valid.to_string();
    duplicate = duplicate.replacen(
        r#""policies":{"down":"#,
        r#""policies":{"down":{"kind":"deterministic_map","images":[0,1]},"down":"#,
        1,
    );
    assert!(serde_json::from_str::<PositivityInput>(&duplicate).is_err());
}

#[test]
fn inspect_and_export_project_aggregate_positivity_tables() {
    let req = audit(
        &serde_json::to_value(input(2, false, 8)).unwrap(),
        false,
        true,
    );
    let report = command_json("positivity", &["--report-detail", "full"], &req);
    let inspected = command_json("inspect", &["--format", "json"], &report);
    assert_eq!(
        inspected["exposure_law_digests"],
        report["exposure_law_digests"]
    );
    assert!(inspected.get("cross_fitted_laws").is_none());
    assert!(inspected["policies"]["up"]
        .get("raw_exposure_ratios")
        .is_none());
    let text = cli("inspect", &[], &serde_json::to_vec(&report).unwrap());
    assert!(text.status.success());
    let text = String::from_utf8(text.stdout).unwrap();
    for label in [
        "Participants",
        "Blocking reasons",
        "implied prevalence",
        "exposure ESS",
    ] {
        assert!(text.contains(label));
    }
    let root = common::Directory::create();
    let dir = root.0.join("tables");
    let path = dir.to_str().unwrap();
    let bytes = serde_json::to_vec(&report).unwrap();
    assert!(cli("export", &["--out-dir", path], &bytes).status.success());
    assert!(!cli("export", &["--out-dir", path], &bytes).status.success());
    assert!(cli("export", &["--out-dir", path, "--overwrite"], &bytes)
        .status
        .success());
    for table in [
        "policies",
        "support",
        "exposure_levels",
        "learning",
        "timings",
    ] {
        let text = fs::read_to_string(dir.join(format!("{table}.csv"))).unwrap();
        assert!(!text.is_empty() && !text.contains("p0-0-0"));
    }
}

#[test]
fn inspect_rejects_non_v1_positivity_before_run_routing() {
    let input = serde_json::to_value(input(2, false, 8)).unwrap();
    let mut report = command_json("run", &[], &input);
    report["report_type"] = json!("positivity");
    let output = cli("inspect", &[], &serde_json::to_vec(&report).unwrap());
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stdout)
        .contains("unsupported positivity report schema version 2"));
}

#[test]
fn export_rejects_malformed_positivity_occasions_without_panicking() {
    let input = serde_json::to_value(input(1, false, 8)).unwrap();
    let mut report = command_json("positivity", &[], &audit(&input, true, false));
    let root = common::Directory::create();
    let dir = root.0.join("tables");
    for bad in [json!(false), Value::Null, json!([])] {
        report["policies"]["up"]["occasions"][0] = bad;
        let output = cli(
            "export",
            &["--out-dir", dir.to_str().unwrap()],
            &serde_json::to_vec(&report).unwrap(),
        );
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stdout)
            .contains("expected a JSON object for policy occasion"));
        assert!(!dir.exists());
    }
}

#[test]
fn tagged_maps_and_identity_ipsi_preserve_deterministic_estimates() {
    let mut source = serde_json::to_value(input(2, false, 8)).unwrap();
    for version in [2, 1] {
        let mut request = source.clone();
        let fit = |v: Value| {
            if version == 2 {
                serde_json::to_value(
                    serde_json::from_value::<MultiWaveRunInput>(v)
                        .unwrap()
                        .run()
                        .unwrap(),
                )
                .unwrap()
            } else {
                serde_json::to_value(
                    serde_json::from_value::<RunInput>(v)
                        .unwrap()
                        .run()
                        .unwrap(),
                )
                .unwrap()
            }
        };
        let legacy = fit(request.clone());
        request["shift"] = json!({"kind":"deterministic_map","images":[1,1]});
        let tag = fit(request.clone());
        for key in [
            "natural",
            "shift",
            "contrast",
            "natural_factors",
            "shift_factors",
            "cross_fitted_laws",
            "learning",
        ] {
            assert_eq!(tag[key], legacy[key], "{key}");
        }
        request["shift"] = risk(json!([1.0, 1.0]));
        request["config"]["skip_identity_exposure_laws"] = json!(true);
        let identity = fit(request);
        assert_eq!(identity["natural"], identity["shift"]);
        assert!(identity["shift_factors"]["raw_exposure_ratios"]
            .as_object()
            .unwrap()
            .values()
            .flat_map(|v| v.as_array().unwrap())
            .all(|r| r.is_null() || r.as_f64() == Some(1.0)));
        source["schema_version"] = json!(1);
        let col = source["cohort"]["covariates"]["W"].as_object_mut().unwrap();
        col.remove("available_occasion");
        col.insert("available".into(), json!("first"));
    }
}

#[test]
fn nested_sdr_averages_nonlinear_predictions_at_each_discrete_destination() {
    for (version, waves) in [(1, 2), (2, 2), (2, 3)] {
        let mut run = input(waves, false, 32);
        // All learners see every treatment combination. The outcome surface is a step
        // function at each split and has an interaction across every exposure.
        run.cohort.covariates.clear();
        run.cohort.weight_dependencies.clear();
        run.cohort
            .original_missingness
            .retain(|name, _| name != "W" && name != "L3");
        for history in &mut run.cohort.history_map {
            history.retain(|name| name != "W" && name != "L3");
        }
        run.cohort.baseline_population_weight.fill(1.0);
        for (i, y) in run.cohort.outcome.iter_mut().enumerate() {
            if y.is_some() {
                *y = Some(if run.cohort.exposure.iter().all(|col| col[i] == Some(1)) {
                    8.0
                } else {
                    0.0
                });
            }
        }
        let mut request = serde_json::to_value(run).unwrap();
        request["schema_version"] = json!(version);
        // A single unpenalised histogram tree returns exact cell means here.
        let tree = json!([{"algorithm":{"hist_gbm":{
            "n_rounds":1,"max_depth":4,"learning_rate":1.0,"l2_leaf":0.0,"min_child_weight":0.0
        }}}]);
        request["config"]["terminal"] = tree.clone();
        request["config"]["stage_one"] = tree;
        request["config"]["trim"] = json!(1);
        for (delta, prevalence, switch_from_zero) in
            [(2.0_f64, 0.75_f64, 0.5), (0.5, 0.25_f64, 0.0)]
        {
            request["shift"] = risk(json!(delta));
            let report = command_json("run", &["--report-detail", "full"], &request);
            close(
                &report["shift"]["point"],
                8.0 * prevalence.powi(waves as i32),
            );
            // A participant lost before the second exposure contributes exactly
            // the first pushforward on that participant's natural exposure.
            close(
                &report["shift"]["augmented_outcome"]["p0-0-0"],
                8.0 * switch_from_zero * prevalence.powi((waves - 1) as i32),
            );
            close(
                &report["shift"]["augmented_outcome"]["p0-1-0"],
                8.0 * delta.min(1.0) * prevalence.powi((waves - 1) as i32),
            );
        }
    }
}

#[test]
fn zero_held_out_observation_probability_and_empty_risk_sets_are_reported() {
    let run = serde_json::to_value(input(2, false, 8)).unwrap();
    let mut request = audit(&run, false, true);
    let pilot = command_json("positivity", &["--report-detail", "full"], &request);
    let ids = request["cohort"]["participant_id"]
        .as_array()
        .unwrap()
        .clone();
    for (i, id) in ids.iter().enumerate() {
        let observed = pilot["outer_membership"][id.as_str().unwrap()] == 0;
        request["cohort"]["observation_masks"]["masks"][1][i] = json!(observed);
        request["cohort"]["original_missingness"]["A2"][i] = json!(if observed {
            "recorded"
        } else {
            "after_dropout"
        });
        request["cohort"]["observation_reason"][0][i] =
            json!(if observed { "observed" } else { "lost" });
        request["cohort"]["exposure"][1][i] = if observed {
            run["cohort"]["exposure"][0][i].clone()
        } else {
            Value::Null
        };
    }
    let report = command_json("positivity", &[], &request);
    let q = &report["observation_laws"][0];
    assert_eq!(q["zero_q_on_observed"], q["observed_next"]);
    assert!(q["weighted_log_loss"].is_null());
    assert_eq!(
        report["exposure_laws"][1]["missing_predictions"],
        q["observed_next"]
    );
    assert!(report["policies"]["up"]["blocking_reasons"]
        .as_array()
        .unwrap()
        .contains(&json!("zero_observation_denominator")));
    assert!(report["policies"]["up"]["blocking_reasons"]
        .as_array()
        .unwrap()
        .contains(&json!("empty_positive_support")));
}

#[test]
fn generic_occasion_kernels_match_ipsi_and_skip_identity_occasions() {
    let mut run = serde_json::to_value(input(2, false, 8)).unwrap();
    run["config"]["skip_identity_exposure_laws"] = json!(true);
    run["shift"] = risk(json!([1.0, 2.0]));
    let ipsi = command_json("run", &[], &run);
    assert_eq!(
        ipsi["shift_factors"]["support"][0]["skipped_identity_exposure_law"],
        json!(true)
    );
    assert!(ipsi["shift_factors"]["support"][1]
        .get("skipped_identity_exposure_law")
        .is_none());
    run["shift"] = json!({"kind":"kernel","by_occasion":[[[1,0],[0,1]],[[0.5,0.5],[0,1]]]});
    let matrix = command_json("run", &[], &run);
    assert_eq!(matrix["policy_kind"]["shift"], "kernel");
    for key in [
        "natural",
        "shift",
        "contrast",
        "shift_factors",
        "exposure_law_digests",
    ] {
        assert_eq!(ipsi[key], matrix[key], "{key}");
    }

    // Tagged deterministic_map by_occasion skips identity occasions and matches non-skipped under trimming.
    let mut tagged = serde_json::to_value(input(2, false, 8)).unwrap();
    tagged["config"]["trim"] = json!(0.99);
    tagged["config"].as_object_mut().unwrap().remove("profile");
    tagged["natural"] = json!({"kind": "deterministic_map", "images": [0, 1]});
    tagged["shift"] = json!({"kind": "deterministic_map", "by_occasion": [[0, 1], [1, 1]]});
    tagged["config"]["skip_identity_exposure_laws"] = json!(true);
    let skipped = command_json("run", &[], &tagged);
    assert_eq!(
        skipped["shift_factors"]["support"][0]["skipped_identity_exposure_law"],
        json!(true)
    );
    assert!(skipped["shift_factors"]["support"][1]
        .get("skipped_identity_exposure_law")
        .is_none());
    assert!(skipped["learning"]
        .as_array()
        .unwrap()
        .iter()
        .all(|r| !r["task"].as_str().unwrap().ends_with("/g1")));
    tagged["config"]["skip_identity_exposure_laws"] = json!(false);
    let unskipped = command_json("run", &[], &tagged);
    assert_eq!(skipped["natural"], unskipped["natural"]);
    assert_eq!(skipped["shift"], unskipped["shift"]);
    assert_eq!(skipped["contrast"], unskipped["contrast"]);
}

#[test]
fn positivity_reports_and_gates_degraded_exposure_and_observation_laws() {
    let run = serde_json::to_value(input(2, false, 8)).unwrap();
    let mut request = audit(&run, false, true);
    request["config"]["exposure"] = json!([
        {"algorithm": "mean"},
        {"algorithm": "proportional_odds", "controls": {"penalty": 1e-12, "tolerance": 1e-300, "max_iterations": 1}}
    ]);
    request["config"]["observation"] = json!([
        {"algorithm": "mean"},
        {"algorithm": "logistic", "controls": {"penalty": 1e-4, "tolerance": 1e-12, "max_iterations": 0, "standardize": true}}
    ]);

    let report = command_json("positivity", &[], &request);
    assert!(report["degraded_exposure_laws"]
        .as_array()
        .is_some_and(|a| !a.is_empty()));
    assert!(report["degraded_nuisance_laws"]
        .as_array()
        .is_some_and(|a| !a.is_empty()));

    let bytes = serde_json::to_vec(&report).unwrap();
    let summary = margot_engine::report_export::summary(&bytes).unwrap();
    let mut text = Vec::new();
    margot_engine::report_export::write_text(&mut text, &summary).unwrap();
    let rendered = String::from_utf8(text).unwrap();
    assert!(rendered.contains("exposure law(s) degraded to mean-only"));
    assert!(rendered.contains("observation/nuisance law(s) degraded to mean-only"));
    let first_reason = report["degraded_exposure_laws"][0]["failure_reasons"][0]
        .as_str()
        .unwrap();
    assert!(
        rendered.contains(first_reason),
        "expected positivity text inspection to include failure reason {first_reason:?}: {rendered}"
    );

    let mut fail_exp = request.clone();
    fail_exp["config"]["fail_on_degraded_exposure_law"] = json!(true);
    let parsed_exp: margot_engine::PositivityInput = serde_json::from_value(fail_exp).unwrap();
    assert!(matches!(
        parsed_exp.run(),
        Err(margot_engine::EngineError::DegradedExposureLaw { ref records, .. })
            if !records.is_empty() && records.iter().all(|r| !r.failure_reasons.is_empty())
    ));

    let mut fail_obs = request.clone();
    fail_obs["config"]["exposure"] = json!([{"algorithm": "mean"}]);
    fail_obs["config"]["fail_on_degraded_nuisance_law"] = json!(true);
    let parsed_obs: margot_engine::PositivityInput = serde_json::from_value(fail_obs).unwrap();
    assert!(matches!(
        parsed_obs.run(),
        Err(margot_engine::EngineError::DegradedNuisanceLaw { ref records, .. })
            if !records.is_empty() && records.iter().all(|r| !r.failure_reasons.is_empty())
    ));

    // Omitting original_missingness and observation_reason in positivity JSON matches explicit
    // defaults bit-for-bit on cohort_digest and exposure_law_digests.
    let mut explicit_req = audit(&run, false, true);
    let masks = explicit_req["cohort"]["observation_masks"]["masks"]
        .as_array()
        .unwrap()
        .clone();
    let r1: Vec<bool> = serde_json::from_value(masks[0].clone()).unwrap();
    let r2: Vec<bool> = serde_json::from_value(masks[1].clone()).unwrap();
    explicit_req["cohort"]["observation_reason"] =
        json!([margot_data::default_observation_reason(&r1, &r2)]);
    let mut def_miss = serde_json::Map::new();
    for (t, exp_col) in explicit_req["cohort"]["exposure"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let vals: Vec<Option<i32>> = serde_json::from_value(exp_col.clone()).unwrap();
        def_miss.insert(
            format!("A{}", t + 1),
            json!(margot_data::default_missingness(&vals)),
        );
    }
    for (name, cov) in explicit_req["cohort"]["covariates"].as_object().unwrap() {
        let vals: Vec<Option<f64>> = serde_json::from_value(cov["values"].clone()).unwrap();
        def_miss.insert(name.clone(), json!(margot_data::default_missingness(&vals)));
    }
    explicit_req["cohort"]["original_missingness"] = Value::Object(def_miss);
    let exp_parsed: margot_engine::PositivityInput =
        serde_json::from_value(explicit_req.clone()).unwrap();
    let exp_rep = exp_parsed.run().unwrap();

    let mut omitted_req = explicit_req;
    omitted_req["cohort"]
        .as_object_mut()
        .unwrap()
        .remove("original_missingness");
    omitted_req["cohort"]
        .as_object_mut()
        .unwrap()
        .remove("observation_reason");
    let omit_parsed: margot_engine::PositivityInput = serde_json::from_value(omitted_req).unwrap();
    let omit_rep = omit_parsed.run().unwrap();
    assert_eq!(omit_rep.cohort_digest, exp_rep.cohort_digest);
    assert_eq!(omit_rep.exposure_law_digests, exp_rep.exposure_law_digests);
}

#[test]
fn positivity_preview_cap_supports_positive_and_per_occasion_trim_scopes() {
    let type7 = |mut vals: Vec<f64>, p: f64| -> f64 {
        vals.sort_unstable_by(f64::total_cmp);
        let rank = (vals.len() - 1) as f64 * p;
        let lo = rank.floor() as usize;
        let hi = rank.ceil() as usize;
        let h = rank.fract();
        if vals[hi] == vals[lo] {
            vals[lo]
        } else {
            (1.0 - h) * vals[lo] + h * vals[hi]
        }
    };
    let kish_ess = |weights: &[f64]| -> f64 {
        let max = weights.iter().copied().fold(0.0, f64::max);
        let (s, q) = weights.iter().fold((0.0, 0.0), |(s, q), &w| {
            let v = w / max;
            (s + v, q + v * v)
        });
        s * s / q
    };

    let run = serde_json::to_value(input(3, false, 16)).unwrap();
    let trim_p = 0.8;
    let mut req_occ = audit(&run, false, true);
    req_occ["config"]["trim"] = json!(trim_p);
    req_occ["config"]["trim_scope"] = json!("per_occasion_positive");
    req_occ["config"]["report_detail"] = json!("full");
    let rep_occ = command_json("positivity", &[], &req_occ);

    let mut req_all = audit(&run, false, true);
    req_all["config"]["trim"] = json!(trim_p);
    let rep_all = command_json("positivity", &[], &req_all);

    let mut req_pos = audit(&run, false, true);
    req_pos["config"]["trim"] = json!(trim_p);
    req_pos["config"]["trim_scope"] = json!("pooled_positive");
    let rep_pos = command_json("positivity", &[], &req_pos);

    // Independently reconstruct pre-outcome joint step factors for `static` (which has both
    // structural policy zeros on A_t = 0 and dropout zeros, plus distinct wave-1/wave-2 laws).
    let cohort_obj = &req_occ["cohort"];
    let ids = cohort_obj["participant_id"].as_array().unwrap();
    let base_w = cohort_obj["baseline_population_weight"].as_array().unwrap();
    let masks = cohort_obj["observation_masks"]["masks"].as_array().unwrap();
    let raw_ratios = rep_occ["policies"]["static"]["raw_exposure_ratios"]
        .as_object()
        .unwrap();
    let laws = rep_occ["cross_fitted_laws"].as_object().unwrap();

    let mut w_by_id = std::collections::BTreeMap::new();
    let mut step_by_occ = [Vec::<f64>::new(), Vec::<f64>::new()];
    let mut weights_canon = Vec::new();
    for (i, id_v) in ids.iter().enumerate() {
        let id = id_v.as_str().unwrap();
        let w = base_w[i].as_f64().unwrap();
        let m1 = masks[1][i].as_bool().unwrap();
        let m2 = masks[2][i].as_bool().unwrap();
        w_by_id.insert(id.to_owned(), (w, m1, m2));
    }
    for (id, (w, m1, m2)) in &w_by_id {
        weights_canon.push(*w);
        let r_arr = raw_ratios[id].as_array().unwrap();
        let l_arr = laws[id].as_array().unwrap();
        let j0 = if *m1 {
            let r = r_arr[0]["value"].as_f64().unwrap();
            let q = l_arr[0]["q"].as_f64().unwrap();
            r / q
        } else {
            0.0
        };
        let j1 = if *m2 {
            let r = r_arr[1]["value"].as_f64().unwrap();
            let q = l_arr[1]["q"].as_f64().unwrap();
            r / q
        } else {
            0.0
        };
        step_by_occ[0].push(j0);
        step_by_occ[1].push(j1);
    }
    let all_vals: Vec<f64> = step_by_occ[0]
        .iter()
        .chain(&step_by_occ[1])
        .copied()
        .collect();
    let pos_vals: Vec<f64> = all_vals.iter().copied().filter(|&v| v > 0.0).collect();
    let pos_occ0: Vec<f64> = step_by_occ[0]
        .iter()
        .copied()
        .filter(|&v| v > 0.0)
        .collect();
    let pos_occ1: Vec<f64> = step_by_occ[1]
        .iter()
        .copied()
        .filter(|&v| v > 0.0)
        .collect();

    let exp_all = type7(all_vals, trim_p);
    let exp_pos = type7(pos_vals, trim_p);
    let exp_occ0 = type7(pos_occ0, trim_p);
    let exp_occ1 = type7(pos_occ1, trim_p);
    // Ensure zeros actually shift the quantile and the two occasions have distinct distributions.
    assert!(
        exp_all < exp_pos,
        "expected zeros to lower pooled_all ({exp_all}) below pooled_positive ({exp_pos})"
    );
    assert!(
        (exp_occ0 - exp_occ1).abs() > 1e-6,
        "expected distinct occasion thresholds ({exp_occ0} vs {exp_occ1})"
    );
    let capped_ess_for = |caps: [f64; 2]| -> f64 {
        let cw: Vec<f64> = weights_canon
            .iter()
            .enumerate()
            .map(|(i, &w)| w * step_by_occ[0][i].min(caps[0]) * step_by_occ[1][i].min(caps[1]))
            .collect();
        kish_ess(&cw)
    };
    let exp_ess_all = capped_ess_for([exp_all, exp_all]);
    let exp_ess_pos = capped_ess_for([exp_pos, exp_pos]);
    let exp_ess_occ = capped_ess_for([exp_occ0, exp_occ1]);

    let cap_all = &rep_all["policies"]["static"]["preview_cap"];
    assert!(cap_all.get("trim_scope").is_none());
    assert!((cap_all["threshold"].as_f64().unwrap() - exp_all).abs() < 1e-12);
    assert!((cap_all["capped_ess"].as_f64().unwrap() - exp_ess_all).abs() < 1e-12);

    let cap_pos = &rep_pos["policies"]["static"]["preview_cap"];
    assert_eq!(cap_pos["trim_scope"], "pooled_positive");
    assert!((cap_pos["threshold"].as_f64().unwrap() - exp_pos).abs() < 1e-12);
    assert!(cap_pos.get("thresholds_by_occasion").is_none());
    assert!((cap_pos["capped_ess"].as_f64().unwrap() - exp_ess_pos).abs() < 1e-12);

    let cap_occ = &rep_occ["policies"]["static"]["preview_cap"];
    assert_eq!(cap_occ["trim_scope"], "per_occasion_positive");
    assert!(cap_occ["threshold"].is_null());
    let by_occ = cap_occ["thresholds_by_occasion"].as_array().unwrap();
    assert_eq!(by_occ.len(), 2);
    assert!((by_occ[0].as_f64().unwrap() - exp_occ0).abs() < 1e-12);
    assert!((by_occ[1].as_f64().unwrap() - exp_occ1).abs() < 1e-12);
    assert!((cap_occ["capped_ess"].as_f64().unwrap() - exp_ess_occ).abs() < 1e-12);

    // Exported positivity tables append scoped columns at the end and render text preview caps.
    let summary =
        margot_engine::report_export::summary(&serde_json::to_vec(&rep_occ).unwrap()).unwrap();
    let mut text_out = Vec::new();
    margot_engine::report_export::write_text(&mut text_out, &summary).unwrap();
    let text = String::from_utf8(text_out).unwrap();
    assert!(
        text.contains("occ 1:")
            && text.contains("occ 2:")
            && text.contains("[per_occasion_positive]")
    );
    let dir = std::env::temp_dir().join(format!("margot-pos-trim-scope-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    margot_engine::report_export::export(&dir, true, &summary).unwrap();
    let policies_csv = std::fs::read_to_string(dir.join("policies.csv")).unwrap();
    assert!(policies_csv
        .lines()
        .next()
        .unwrap()
        .ends_with(",capped_ess,trim_scope,thresholds_by_occasion"));
    let support_csv = std::fs::read_to_string(dir.join("support.csv")).unwrap();
    assert!(support_csv
        .lines()
        .next()
        .unwrap()
        .ends_with(",cap_threshold"));
    let _ = std::fs::remove_dir_all(&dir);

    // Default pooled_all export preserves exact v0.5.0 headers without appending scoped columns.
    let summary_all =
        margot_engine::report_export::summary(&serde_json::to_vec(&rep_all).unwrap()).unwrap();
    margot_engine::report_export::export(&dir, true, &summary_all).unwrap();
    let policies_all = std::fs::read_to_string(dir.join("policies.csv")).unwrap();
    assert!(policies_all
        .lines()
        .next()
        .unwrap()
        .ends_with(",capped_ess"));
    let support_all = std::fs::read_to_string(dir.join("support.csv")).unwrap();
    assert!(support_all
        .lines()
        .next()
        .unwrap()
        .ends_with(",retention_cluster_ess_ratio"));
    let _ = std::fs::remove_dir_all(&dir);

    // Direct Rust PositivityInput honours embedded TrimScope on PositivityConfig::trim.
    let mut rust_req: margot_engine::PositivityInput = serde_json::from_value(req_all).unwrap();
    rust_req.config.trim = Some(
        margot_core::Trim::with_scope(trim_p, margot_core::TrimScope::PerOccasionPositive).unwrap(),
    );
    let rust_rep = rust_req.run().unwrap();
    let rust_cap = rust_rep.policies["static"].preview_cap.as_ref().unwrap();
    assert_eq!(
        rust_cap.trim_scope,
        margot_core::TrimScope::PerOccasionPositive
    );
    assert_eq!(rust_cap.threshold, None);
    let rust_by_occ = rust_cap.thresholds_by_occasion.as_ref().unwrap();
    assert_eq!(rust_by_occ.len(), 2);
    assert!((rust_by_occ[0].unwrap() - exp_occ0).abs() < 1e-12);
    assert!((rust_by_occ[1].unwrap() - exp_occ1).abs() < 1e-12);
    assert!((rust_cap.capped_ess.unwrap() - exp_ess_occ).abs() < 1e-12);
}

#[test]
fn t1_positivity_with_final_mask_fits_terminal_q_warms_law_store_and_reports_paired_leverage() {
    let n = 48usize;
    let ids: Vec<String> = (0..n).map(|i| format!("p{i:03}")).collect();
    let x: Vec<Option<f64>> = (0..n)
        .map(|i| Some(((i % 12) as f64 - 5.5) / 3.0))
        .collect();
    let a1: Vec<Option<i32>> = (0..n)
        .map(|i| Some(if (i % 5 == 0) || (i % 3 == 0) { 1 } else { 0 }))
        .collect();
    let r2: Vec<bool> = (0..n).map(|i| i % 6 != 5).collect();
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + 0.25 * (i % 4) as f64).collect();
    let y: Vec<Option<f64>> = (0..n)
        .map(|i| {
            r2[i].then(|| {
                0.5 + 0.6 * f64::from(a1[i].unwrap())
                    + 0.3 * x[i].unwrap()
                    + 0.05 * ((i % 7) as f64)
            })
        })
        .collect();

    let law_dir = std::env::temp_dir().join(format!(
        "margot_t1_pos_final_mask_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&law_dir);
    let opts = margot_engine::PipelineOptions {
        law_store_dir: Some(law_dir.clone()),
        ..Default::default()
    };

    let req = json!({
        "schema_version": 1,
        "policies": {
            "static_1": { "kind": "deterministic_map", "images": [1, 1] },
            "natural": { "kind": "deterministic_map", "images": [0, 1] }
        },
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "trim": 0.95,
            "trim_scope": "per_occasion_positive",
            "report_detail": "full",
            "exposure": [{ "algorithm": "multinomial" }],
            "observation": [{ "algorithm": "logistic" }]
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": weights,
            "exposure_domain": [0, 1],
            "exposure": [a1],
            "covariates": {
                "L1": { "available_occasion": 1, "values": x }
            },
            "history_map": [["L1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": { "kind": "complete" },
            "final_mask": r2
        }
    });
    let pos_in: margot_engine::PositivityInput = serde_json::from_value(req).unwrap();
    let pos = pos_in.run_with_options(&opts).unwrap();
    let pos_val = serde_json::to_value(&pos).unwrap();

    assert_eq!(pos.baseline.censoring_mode, "terminal_only");
    let obs_laws = pos
        .observation_laws
        .as_ref()
        .expect("T=1 terminal q fitted");
    assert_eq!(obs_laws.len(), 1);
    assert_eq!(obs_laws[0].occasion, 1);
    assert_eq!(obs_laws[0].observed_next, r2.iter().filter(|&&b| b).count());

    let pol = &pos.policies["static_1"];
    let ret = pol.occasions[0]
        .pre_outcome_retention_adjusted
        .as_ref()
        .expect("retention-adjusted ESS present at T=1");
    assert!(ret.ess.unwrap() > 0.0);
    assert_ne!(
        ret.ess.unwrap().to_bits(),
        pol.occasions[0].exposure_only.ess.unwrap().to_bits()
    );
    let cap = pol.preview_cap.as_ref().unwrap();
    assert_eq!(cap.preview_basis, "joint_through_q_T");

    // Verify paired_contrast leverage numerically against raw cross-fitted laws.
    let pc = pol
        .paired_contrast
        .as_ref()
        .expect("paired_contrast present");
    assert_eq!(pc.basis, "joint_through_q_T");
    let laws_map = pos_val["cross_fitted_laws"].as_object().unwrap();
    let raw_ratios = pos_val["policies"]["static_1"]["raw_exposure_ratios"]
        .as_object()
        .unwrap();
    let mut w_pol = vec![0.0; n];
    let mut w_nc = vec![0.0; n];
    for i in 0..n {
        if !r2[i] {
            continue;
        }
        let id = &ids[i];
        let q = laws_map[id][0]["q"].as_f64().unwrap();
        let r = raw_ratios[id][0]["value"].as_f64().unwrap();
        w_pol[i] = weights[i] * r / q;
        w_nc[i] = weights[i] / q;
    }
    let s_pol: f64 = w_pol.iter().sum();
    let s_nc: f64 = w_nc.iter().sum();
    let d: Vec<f64> = (0..n).map(|i| w_pol[i] / s_pol - w_nc[i] / s_nc).collect();
    let d2: Vec<f64> = d.iter().map(|v| v * v).collect();
    let exp_d2_sum: f64 = d2.iter().sum();
    let exp_max = d2.iter().copied().fold(0.0_f64, f64::max) / exp_d2_sum;
    let exp_n_var = (exp_d2_sum * exp_d2_sum) / d2.iter().map(|v| v * v).sum::<f64>();
    assert!((pc.d2_sum - exp_d2_sum).abs() < 1e-12);
    assert!((pc.sqrt_d2_sum - exp_d2_sum.sqrt()).abs() < 1e-12);
    assert!((pc.max_unit_d2_share.unwrap() - exp_max).abs() < 1e-12);
    assert!((pc.n_var.unwrap() - exp_n_var).abs() < 1e-10);
    assert!(cap.capped_paired_contrast.is_some());

    // Natural policy must yield zero paired contrast distance.
    let nat_pc = pos.policies["natural"].paired_contrast.as_ref().unwrap();
    assert_eq!(nat_pc.d2_sum, 0.0);
    assert!(nat_pc.n_var.is_none());

    // subsequent T=1 paired estimation with the same final_mask recovers g1 and terminal q1
    let est_req = json!({
        "schema_version": 2,
        "natural": [[0, 1]],
        "shift": [[1, 1]],
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "trim": 1.0,
            "inference": "interval_required",
            "weight_mechanism": "known_baseline_rule",
            "outcome_kind": "continuous",
            "report_detail": "compact",
            "record_timings": true,
            "exposure": [{ "algorithm": "multinomial" }],
            "observation": [{ "algorithm": "logistic" }],
            "terminal": [{ "algorithm": "ridge" }],
            "stage_one": []
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": weights,
            "exposure_domain": [0, 1],
            "exposure": [a1],
            "covariates": {
                "L1": { "available_occasion": 1, "values": x }
            },
            "history_map": [["L1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": [vec![true; n], r2],
            "outcome": y
        }
    });
    let est_in: margot_engine::MultiWaveRunInput = serde_json::from_value(est_req).unwrap();
    let est = est_in.run_with_options(&opts).unwrap();
    let rec = est
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec.recovered_shared_laws, 2);
    assert_eq!(rec.recovered_terminal_observation_laws, 2);

    let _ = std::fs::remove_dir_all(&law_dir);
}

#[test]
fn positivity_final_mask_edge_cases_clusters_continuous_and_override_cache() {
    let n = 96usize;
    let ids: Vec<String> = (0..n).map(|i| format!("p{i:03}")).collect();
    let clusters: Vec<String> = (0..n).map(|i| format!("c{:02}", i / 4)).collect();
    let x: Vec<Option<f64>> = (0..n)
        .map(|i| Some(((i % 12) as f64 - 5.5) / 3.0))
        .collect();
    let a1: Vec<Option<i32>> = (0..n)
        .map(|i| Some(if (i % 5 == 0) || (i % 3 == 0) { 1 } else { 0 }))
        .collect();
    let a2: Vec<Option<i32>> = (0..n)
        .map(|i| Some(if (i % 4 == 0) || (i % 7 == 0) { 1 } else { 0 }))
        .collect();
    let r1 = vec![true; n];
    let r2: Vec<bool> = (0..n).map(|i| i % 3 != 2).collect();
    let r3: Vec<bool> = (0..n).map(|i| r2[i] && (i % 5 != 4)).collect();
    let a2_exp: Vec<Option<i32>> = (0..n).map(|i| r2[i].then(|| a2[i].unwrap())).collect();
    let weights: Vec<f64> = (0..n).map(|i| 1.0 + 0.25 * (i % 4) as f64).collect();

    // 1. T = 2 complete + final_mask (terminal_only) fits q2 only and keeps all two waves in preview_cap.
    let req_t2_term = json!({
        "schema_version": 1,
        "policies": { "shift_w2": { "kind": "deterministic_map", "by_occasion": [[0, 1], [1, 1]] } },
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "trim": 0.95,
            "trim_scope": "per_occasion_positive",
            "exposure": [{ "algorithm": "multinomial" }],
            "observation_final": [{ "algorithm": "logistic" }]
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": clusters,
            "baseline_population_weight": weights,
            "exposure_domain": [0, 1],
            "exposure": [a1, a2],
            "covariates": { "L1": { "available_occasion": 1, "values": x } },
            "history_map": [["L1"], ["L1", "A1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": { "kind": "complete" },
            "final_mask": r3
        }
    });
    let pos_t2_term = serde_json::from_value::<margot_engine::PositivityInput>(req_t2_term)
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(pos_t2_term.baseline.censoring_mode, "terminal_only");
    let obs_term = pos_t2_term.observation_laws.as_ref().unwrap();
    assert_eq!(obs_term.len(), 1);
    assert_eq!(obs_term[0].occasion, 2);
    let pc_term = pos_t2_term.policies["shift_w2"]
        .paired_contrast
        .as_ref()
        .unwrap();
    assert_eq!(pc_term.basis, "joint_through_q_T");
    assert!(pc_term.d2_sum > 0.0);
    assert!(pc_term.n_var.unwrap() > 1.0 && pc_term.n_var.unwrap() <= 24.0);
    let cap_term = pos_t2_term.policies["shift_w2"]
        .preview_cap
        .as_ref()
        .unwrap();
    assert_eq!(cap_term.preview_basis, "joint_through_q_T");
    assert!(cap_term.capped_paired_contrast.as_ref().unwrap().d2_sum > 0.0);

    // 2. T = 2 explicit masks WITHOUT final_mask on a wave-2-only shift carries r2 into capped_paired_contrast.
    let req_t2_no_fm = json!({
        "schema_version": 1,
        "policies": { "shift_w2": { "kind": "deterministic_map", "by_occasion": [[0, 1], [1, 1]] } },
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "trim": 0.95,
            "trim_scope": "per_occasion_positive",
            "exposure": [{ "algorithm": "multinomial" }],
            "observation": [{ "algorithm": "logistic" }]
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": weights,
            "exposure_domain": [0, 1],
            "exposure": [a1, a2_exp],
            "covariates": { "L1": { "available_occasion": 1, "values": x } },
            "history_map": [["L1"], ["L1", "A1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": { "kind": "explicit", "masks": [r1, r2] }
        }
    });
    let pos_t2_no_fm = serde_json::from_value::<margot_engine::PositivityInput>(req_t2_no_fm)
        .unwrap()
        .run()
        .unwrap();
    let cap_no_fm = pos_t2_no_fm.policies["shift_w2"]
        .preview_cap
        .as_ref()
        .unwrap();
    assert_eq!(
        cap_no_fm.preview_basis,
        "pre_outcome_joint_through_q_T_minus_1"
    );
    let cpc_no_fm = cap_no_fm.capped_paired_contrast.as_ref().unwrap();
    assert_eq!(
        cpc_no_fm.basis,
        "pre_outcome_exposure_through_T_q_through_T_minus_1"
    );
    assert!(cpc_no_fm.d2_sum > 0.0);

    // 3. T = 1 continuous exposure + final_mask fits terminal q1 cleanly.
    let a1_cont: Vec<Option<f64>> = (0..n).map(|i| Some(0.1 + 0.015 * (i as f64))).collect();
    let a1_shift: Vec<Option<f64>> = a1_cont
        .iter()
        .map(|v| v.map(|z| if z <= 0.75 { z + 0.08 } else { z }))
        .collect();
    let req_cont = json!({
        "schema_version": 1,
        "policies": {
            "shift": { "kind": "shifted_exposure", "values": [a1_shift] }
        },
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "trim": 0.95,
            "trim_scope": "per_occasion_positive",
            "exposure": [{ "algorithm": "logistic" }],
            "observation": [{ "algorithm": "logistic" }]
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": weights,
            "exposure_continuous": [a1_cont],
            "covariates": { "L1": { "available_occasion": 1, "values": x } },
            "history_map": [["L1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": { "kind": "complete" },
            "final_mask": r2
        }
    });
    let pos_cont = serde_json::from_value::<margot_engine::PositivityInput>(req_cont)
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(pos_cont.observation_laws.as_ref().unwrap().len(), 1);
    assert_eq!(
        pos_cont.policies["shift"]
            .paired_contrast
            .as_ref()
            .unwrap()
            .basis,
        "joint_through_q_T"
    );

    // 4. Reject final_mask without observation library and reject short explicit mask without panicking.
    let req_no_obs = json!({
        "schema_version": 1,
        "policies": {},
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "exposure": [{ "algorithm": "multinomial" }]
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": weights,
            "exposure_domain": [0, 1],
            "exposure": [a1],
            "covariates": { "L1": { "available_occasion": 1, "values": x } },
            "history_map": [["L1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": { "kind": "complete" },
            "final_mask": r2
        }
    });
    assert!(
        serde_json::from_value::<margot_engine::PositivityInput>(req_no_obs)
            .unwrap()
            .run()
            .is_err()
    );

    let short_mask = margot_data::ExposureCohort::new(margot_data::ExposureCohortColumns {
        participant_id: vec!["a".into(), "b".into()],
        cluster_id: None,
        baseline_population_weight: vec![1.0, 1.0],
        exposure_domain: vec![0, 1],
        exposure: vec![vec![Some(0), Some(1)], vec![Some(0), Some(1)]],
        exposure_continuous: None,
        covariates: std::collections::BTreeMap::new(),
        history_map: vec![vec![], vec!["A1".into()]],
        weight_dependencies: vec![],
        observation_masks: margot_data::ObservationMasks::Explicit {
            masks: vec![vec![true, true], vec![true]],
        },
        original_missingness: std::collections::BTreeMap::new(),
        observation_reason: vec![],
        final_mask: Some(vec![true, true]),
        final_observation_reason: Some(vec![
            margot_data::ObservationReason::Observed,
            margot_data::ObservationReason::Observed,
        ]),
    });
    assert!(short_mask.is_err());

    // 5. T = 2 explicit masks + final_mask + observation_final warms law_store_dir for both q1 and q2.
    let y_t2: Vec<Option<f64>> = (0..n)
        .map(|i| {
            r3[i].then(|| {
                0.3 + 0.5 * f64::from(a1[i].unwrap())
                    + 0.4 * f64::from(a2_exp[i].unwrap())
                    + 0.2 * x[i].unwrap()
            })
        })
        .collect();
    let t2_law_dir = std::env::temp_dir().join(format!(
        "margot_t2_explicit_final_mask_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = std::fs::remove_dir_all(&t2_law_dir);
    let t2_opts = margot_engine::PipelineOptions {
        law_store_dir: Some(t2_law_dir.clone()),
        ..Default::default()
    };
    let obs_final_lib = json!([
        { "algorithm": "mean" },
        { "algorithm": "logistic" }
    ]);
    let req_t2_exp_fm = json!({
        "schema_version": 1,
        "policies": { "static_1": { "kind": "deterministic_map", "images": [1, 1] } },
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "exposure": [{ "algorithm": "multinomial" }],
            "observation": [{ "algorithm": "logistic" }],
            "observation_final": obs_final_lib
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": weights,
            "exposure_domain": [0, 1],
            "exposure": [a1, a2_exp],
            "covariates": { "L1": { "available_occasion": 1, "values": x } },
            "history_map": [["L1"], ["L1", "A1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": { "kind": "explicit", "masks": [r1, r2] },
            "final_mask": r3
        }
    });
    let pos_t2_exp = serde_json::from_value::<margot_engine::PositivityInput>(req_t2_exp_fm)
        .unwrap()
        .run_with_options(&t2_opts)
        .unwrap();
    assert_eq!(pos_t2_exp.observation_laws.as_ref().unwrap().len(), 2);
    let est_t2_req = json!({
        "schema_version": 2,
        "natural": [[0, 1], [0, 1]],
        "shift": [[1, 1], [1, 1]],
        "config": {
            "outer_folds": 2,
            "inner_folds": 2,
            "root_seed": 42,
            "combiner": "simplex",
            "trim": 1.0,
            "inference": "interval_required",
            "weight_mechanism": "known_baseline_rule",
            "outcome_kind": "continuous",
            "report_detail": "compact",
            "record_timings": true,
            "exposure": [{ "algorithm": "multinomial" }],
            "observation": [{ "algorithm": "logistic" }],
            "observation_r3": obs_final_lib,
            "terminal": [{ "algorithm": "ridge" }],
            "stage_one": [{ "algorithm": "ridge" }]
        },
        "cohort": {
            "participant_id": ids,
            "cluster_id": null,
            "baseline_population_weight": weights,
            "exposure_domain": [0, 1],
            "exposure": [a1, a2_exp],
            "covariates": { "L1": { "available_occasion": 1, "values": x } },
            "history_map": [["L1"], ["L1", "A1"]],
            "weight_dependencies": ["L1"],
            "observation_masks": [r1, r2, r3],
            "outcome": y_t2
        }
    });
    let est_t2 = serde_json::from_value::<margot_engine::MultiWaveRunInput>(est_t2_req)
        .unwrap()
        .run_with_options(&t2_opts)
        .unwrap();
    let rec_t2 = est_t2
        .timings
        .as_ref()
        .and_then(|t| t.law_recovery.as_ref())
        .unwrap();
    assert_eq!(rec_t2.recovered_shared_laws, 6);
    assert_eq!(rec_t2.recovered_terminal_observation_laws, 2);
    let _ = std::fs::remove_dir_all(&t2_law_dir);
}
