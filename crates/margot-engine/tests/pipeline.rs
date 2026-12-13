#![forbid(unsafe_code)]
pub mod common;
use margot_core::{InferenceRequest, OutcomeKind, Trim, WeightMechanism};
use margot_data::{
    assign_folds, assign_nested_folds, CohortColumns, Covariate, Missingness, ObservationReason,
    PreparedCohort, Role, Stage,
};
use margot_engine::{ensemble::*, EngineError, PolicyImages, ReportDetail, RunInput};
use margot_learners::{Controls, CvPenaltyGrid, ResponseKind};
use std::{
    collections::BTreeMap,
    io::Write,
    process::{Command, Stdio},
};

const FIXTURE: &str = include_str!("../../../fixtures/lmtp-two-wave-synthetic.json");

fn candidate(algorithm: Algorithm) -> Candidate {
    Candidate {
        algorithm,
        controls: Controls::default(),
        penalty_grid: None,
    }
}

// Each independent unit contains the exact same factorial population. A1 and A2 are
// independent fair coins. L2=2*A1+W mediates the effect of A1. Independent censoring
// leaves three quarters observed at occasion two and one half observed at the outcome.
fn population(binary: bool) -> RunInput {
    population_with_repeats(binary, 1)
}

fn population_with_repeats(binary: bool, repeats: usize) -> RunInput {
    factorial_population(binary, 12, repeats, |i| (!i.is_multiple_of(4), i % 4 >= 2))
}

fn factorial_population(
    binary: bool,
    clusters: usize,
    repeats: usize,
    observed: fn(usize) -> (bool, bool),
) -> RunInput {
    let mut input: RunInput = serde_json::from_str(FIXTURE).unwrap();
    let n = clusters * 32 * repeats;
    let mut w = Vec::new();
    let mut l = Vec::new();
    let mut c = CohortColumns {
        participant_id: Vec::new(),
        cluster_id: Some(Vec::new()),
        baseline_population_weight: Vec::new(),
        exposure_domain: vec![0, 1],
        exposure: Default::default(),
        covariates: BTreeMap::new(),
        history_map: [vec!["W".into()], vec!["W".into(), "A1".into(), "L2".into()]],
        weight_dependencies: vec!["W".into()],
        observation_masks: Default::default(),
        original_missingness: BTreeMap::new(),
        observation_reason: Default::default(),
        outcome: Vec::new(),
    };
    for i in 0..n {
        let cluster = i / (32 * repeats);
        let baseline = (i / 16 % 2) as i32;
        let a1 = (i / 8 % 2) as i32;
        let a2 = (i / 4 % 2) as i32;
        let (second, final_obs) = observed(i);
        let late = 2 * a1 + baseline;
        c.participant_id.push(format!("p{i:04}"));
        c.cluster_id
            .as_mut()
            .unwrap()
            .push(format!("c{cluster:02}"));
        c.baseline_population_weight.push(f64::from(1 + baseline));
        w.push(Some(f64::from(baseline)));
        l.push(second.then_some(f64::from(late)));
        c.exposure[0].push(Some(a1));
        c.exposure[1].push(second.then_some(a2));
        for (mask, v) in c
            .observation_masks
            .iter_mut()
            .zip([true, second, final_obs])
        {
            mask.push(v);
        }
        for (name, reached) in [
            ("A1", true),
            ("A2", second),
            ("W", true),
            ("L2", second),
            ("Y", final_obs),
        ] {
            c.original_missingness
                .entry(name.into())
                .or_default()
                .push(if reached {
                    Missingness::Recorded
                } else {
                    Missingness::AfterDropout
                });
        }
        c.observation_reason[0].push(if second {
            ObservationReason::Observed
        } else {
            ObservationReason::Lost
        });
        c.observation_reason[1].push(if !second {
            ObservationReason::NotReached
        } else if final_obs {
            ObservationReason::Observed
        } else {
            ObservationReason::Lost
        });
        let y = if binary { a2 } else { 1 + late + 3 * a2 };
        c.outcome.push(final_obs.then_some(f64::from(y)));
    }
    c.covariates.insert(
        "W".into(),
        Covariate {
            available: Stage::First,
            values: w,
        },
    );
    c.covariates.insert(
        "L2".into(),
        Covariate {
            available: Stage::Second,
            values: l,
        },
    );
    input.cohort = c;
    input.config.outer_folds = 3;
    input.config.record_timings = false;
    input.config.exposure = vec![
        candidate(Algorithm::ProportionalOdds),
        candidate(Algorithm::Multinomial),
    ];
    input.config.observation = vec![candidate(Algorithm::Mean)];
    input.config.outcome_kind = if binary {
        OutcomeKind::Binary
    } else {
        OutcomeKind::Continuous
    };
    input.config.terminal = vec![candidate(if binary {
        Algorithm::Logistic
    } else {
        Algorithm::Ridge
    })];
    input.config.stage_one = vec![
        candidate(Algorithm::ElasticNet {
            alpha: 0.5,
            standardize: true,
        }),
        candidate(Algorithm::Ridge),
    ];
    input
}

fn support_input(observed: fn(usize) -> (bool, bool)) -> RunInput {
    let mut x = factorial_population(false, 8, 1, observed);
    x.config.outer_folds = 2;
    x.config.trim = Trim::UNTRIMMED;
    x.config.inference = InferenceRequest::PointAllowed;
    x.config.exposure = vec![candidate(Algorithm::Mean)];
    x.config.terminal = vec![candidate(Algorithm::Mean)];
    x.config.stage_one = vec![candidate(Algorithm::Mean)];
    x
}

#[test]
fn shifted_destinations_need_observed_responses_at_both_occasions() {
    let first = support_input(|i| (i % 16 < 8, i % 16 < 8));
    let second = || support_input(|i| (true, i % 8 < 4));
    for (occasion, input) in [(1, first), (2, second())] {
        let err = input.run().unwrap_err().to_string();
        assert!(
            err.contains("policy-demanded level unseen in outcome training fold")
                && err.contains(&format!("occasion {occasion} (level 1)")),
            "{err}"
        );
    }
    let mut identity = second();
    identity.shift = identity.natural.clone();
    assert_eq!(identity.run().unwrap().contrast.point, 0.0);
}

#[test]
fn nested_terminal_support_is_checked_before_sharing_targets() {
    for threads in [1, 4] {
        let mut x = support_input(|i| (true, i % 8 < 4));
        x.config.max_threads = threads;
        let cohort = PreparedCohort::new(x.cohort.clone()).unwrap();
        let folds = assign_folds(&cohort, 2, x.config.root_seed).unwrap();
        // each outer training set has one response at level 1. one
        // inner split holds out that response and loses support.
        for fold in 0..2 {
            let id = folds
                .partition(fold)
                .unwrap()
                .baseline_rows(margot_data::Side::Validation)
                .find(|r| r.observed[2])
                .unwrap()
                .id;
            let i = x
                .cohort
                .participant_id
                .iter()
                .position(|s| s == id)
                .unwrap();
            x.cohort.exposure[1][i] = Some(1);
        }
        let err = x.run().unwrap_err().to_string();
        assert!(
            err.contains("/inner/") && err.contains("policy-demanded level unseen"),
            "{err}"
        );
    }
}

#[test]
fn terminal_policy_path_must_have_an_outcome_even_after_resume() {
    let dir = common::Directory::create();
    for _ in 0..2 {
        // both exposures have responses at level 1, but never together.
        let x = support_input(|i| (true, i % 16 < 12));
        let err = x.run_with_options(&dir.options()).unwrap_err().to_string();
        assert!(
            err.contains(
                "shift: empty cumulative positive policy support through terminal observation"
            ),
            "{err}"
        );
        assert!(dir.0.join("stage_one_shift_fold_0.json").is_file());
    }
}

#[test]
fn exact_paired_effects_and_reproducible_reports_for_both_outcomes() {
    for binary in [true, false] {
        let result = population(binary).run().unwrap();
        let natural = if binary {
            0.5
        } else {
            1.0 + 2.0 / 3.0 + 1.0 + 1.5
        };
        let effect = if binary { 0.5 } else { 2.5 };
        assert!((result.natural.point - natural).abs() < 1e-9);
        assert!((result.shift.point - natural - effect).abs() < 1e-9);
        assert!((result.contrast.point - effect).abs() < 1e-9);
        assert_eq!(result.contrast.participant_d.len(), 384);
        assert_eq!(result.contrast.unit_u.len(), 12);
        assert!(result.contrast.confidence_interval.is_some());
        let shared = margot_core::encoding::ordered_digest(&result.cross_fitted_laws);
        assert_eq!(result.shared_law_digest, shared);
        let exposure: Vec<_> = result
            .cross_fitted_laws
            .iter()
            .map(|(id, steps)| (id, steps.each_ref().map(|s| s.as_ref().map(|law| &law.g))))
            .collect();
        let observation: Vec<_> = result
            .cross_fitted_laws
            .iter()
            .map(|(id, steps)| (id, steps.each_ref().map(|s| s.as_ref().map(|law| law.q))))
            .collect();
        for arm in [&result.shift_factors, &result.natural_factors] {
            assert_eq!(arm.shared_law_digest, shared);
            assert_eq!(
                arm.exposure_digest,
                margot_core::encoding::ordered_digest(&exposure)
            );
            assert_eq!(
                arm.observation_digest,
                margot_core::encoding::ordered_digest(&observation)
            );
        }
        for (id, steps) in &result.cross_fitted_laws {
            let i = id[1..].parse::<usize>().unwrap();
            let observations = [!i.is_multiple_of(4), i % 4 >= 2];
            let codes = [i / 8 % 2, i / 4 % 2];
            for (t, law) in steps.iter().enumerate() {
                assert_eq!(law.is_some(), t == 0 || observations[0]);
                if let Some(law) = law {
                    let q = [0.75, 2.0 / 3.0][t];
                    assert!((law.g[1] - 0.5).abs() < 1e-10 && (law.q - q).abs() < 1e-12);
                    assert!(
                        (result.natural_factors.raw_joint[id][t]
                            - if observations[t] { 1.0 / q } else { 0.0 })
                        .abs()
                            < 1e-12
                    );
                    let ratio = if codes[t] == 0 { 0.0 } else { 1.0 / law.g[1] };
                    assert!(
                        (result.shift_factors.raw_exposure_ratios[id][t].unwrap() - ratio).abs()
                            < 1e-12
                    );
                    let h = if observations[t] { ratio / law.q } else { 0.0 };
                    assert!((result.shift_factors.raw_joint[id][t] - h).abs() < 1e-12);
                } else {
                    assert_eq!(result.shift_factors.raw_exposure_ratios[id][t], None);
                    assert_eq!(result.shift_factors.raw_joint[id][t], 0.0);
                }
            }
        }
        let s = &result.shift_factors.support;
        assert_eq!(s[0].reached_censored, 96);
        assert_eq!(s[1].unreached, 96);
        assert_eq!(s[0].policy_zero_on_observed, 144);
        assert_eq!(s[1].policy_zero_on_observed, 96);
        assert_eq!(s[0].exposure_ratio_outside_fraction, Some(0.5));
        assert_eq!(
            serde_json::to_vec(&result).unwrap(),
            serde_json::to_vec(&population(binary).run().unwrap()).unwrap()
        );
        // One observed-law bundle per distinct full/inner stage-one partition, shared by both arms.
        assert_eq!(
            result
                .learning
                .iter()
                .filter(|r| r.task.ends_with("/g1"))
                .count(),
            3 * (1 + 2)
        );
    }
}
#[test]
fn nonlexicographic_input_ids_recover_the_exact_binary_policy_effect_in_both_reports() {
    let run = |detail| {
        // Use powers of two for cohort, fold and risk-set sizes so every weight is exact in binary64.
        let mut input = factorial_population(true, 16, 1, |i| (i % 4 >= 2, i % 4 == 3));
        input.config.outer_folds = 2;
        input.config.report_detail = detail;
        let cohort = &mut input.cohort;
        for (i, id) in cohort.participant_id.iter_mut().enumerate() {
            *id = match i {
                0 => "100".into(),
                1 => "20".into(),
                _ => format!("p{i}"),
            };
        }
        // Each cluster has a fair A2 and Y = A2. Assigning everyone A2 = 1
        // raises the risk from one half to one, with independent censoring.
        cohort.baseline_population_weight.fill(1.0);
        for library in [
            &mut input.config.exposure,
            &mut input.config.observation,
            &mut input.config.terminal,
            &mut input.config.stage_one,
        ] {
            *library = vec![candidate(Algorithm::Mean)];
        }
        input.shift = PolicyImages::ByOccasion([vec![0, 1], vec![1, 1]]);
        input.config.skip_identity_exposure_laws = true;
        input.run().unwrap()
    };
    let full = run(ReportDetail::Full);
    let compact = run(ReportDetail::Compact);
    for (a, b, truth) in [
        (full.natural, compact.natural, 0.5_f64),
        (full.shift, compact.shift, 1.0),
        (full.contrast, compact.contrast, 0.5),
    ] {
        assert_eq!(a.point.to_bits(), truth.to_bits());
        assert_eq!(a.point.to_bits(), b.point.to_bits());
    }
}

#[test]
fn compact_preserves_scientific_results_and_learning_for_both_outcomes() {
    for binary in [false, true] {
        let run = |detail| {
            let mut input = population_with_repeats(binary, 2);
            assert_eq!(input.config.report_detail, ReportDetail::Full);
            input.config.report_detail = detail;
            input.config.request_risk_ratio = true;
            if binary {
                input.config.combiner = Combiner::NormalisedNnls;
                input.config.all_zero_policy = AllZeroPolicy::BestValidationLoss;
            }
            input.config.terminal[0].penalty_grid = Some(CvPenaltyGrid {
                penalties: vec![0.1, 0.01],
                folds: 2,
            });
            input.config.terminal.push(candidate(if binary {
                Algorithm::Ridge
            } else {
                Algorithm::Logistic
            }));
            input.run().unwrap()
        };
        let mut full = run(ReportDetail::Full);
        let compact = run(ReportDetail::Compact);
        let compact_bytes = serde_json::to_vec(&compact).unwrap();
        assert!(compact_bytes.len() * 2 < serde_json::to_vec(&full).unwrap().len());
        for (a, b) in [
            (&mut full.natural, &compact.natural),
            (&mut full.shift, &compact.shift),
            (&mut full.contrast, &compact.contrast),
        ] {
            assert_eq!(a.point.to_bits(), b.point.to_bits());
            assert_eq!(
                a.standard_error.unwrap().to_bits(),
                b.standard_error.unwrap().to_bits()
            );
            assert_eq!(
                a.confidence_interval.unwrap().map(f64::to_bits),
                b.confidence_interval.unwrap().map(f64::to_bits)
            );
            a.augmented_outcome.clear();
            a.participant_d.clear();
            a.unit_u.clear();
            a.unit_d.clear();
        }
        let a = full.risk_ratio.as_ref().unwrap();
        let b = compact.risk_ratio.as_ref().unwrap();
        for (x, y) in [
            (a.ratio, b.ratio),
            (a.log_ratio, b.log_ratio),
            (a.log_variance, b.log_variance),
            (a.log_standard_error, b.log_standard_error),
        ] {
            assert_eq!(x.unwrap().to_bits(), y.unwrap().to_bits());
        }
        assert_eq!(
            a.confidence_interval.unwrap().map(f64::to_bits),
            b.confidence_interval.unwrap().map(f64::to_bits)
        );
        for (a, b) in [
            (&mut full.natural_factors, &compact.natural_factors),
            (&mut full.shift_factors, &compact.shift_factors),
        ] {
            for (x, y) in a.support.iter().zip(&b.support) {
                assert_eq!(
                    x.raw_joint_outside_fraction.to_bits(),
                    y.raw_joint_outside_fraction.to_bits()
                );
                for (v, w) in [
                    (x.effective_sample_size, y.effective_sample_size),
                    (x.fraction_positive_above_cap, y.fraction_positive_above_cap),
                    (
                        x.exposure_ratio_outside_fraction,
                        y.exposure_ratio_outside_fraction,
                    ),
                ] {
                    assert_eq!(v.map(f64::to_bits), w.map(f64::to_bits));
                }
            }
            a.raw_joint.clear();
            a.raw_exposure_ratios.clear();
        }
        for (a, b) in full.learning.iter_mut().zip(&compact.learning) {
            a.inner_membership.clear();
            for (x, y) in a.candidates.iter_mut().zip(&b.candidates) {
                assert_eq!(x.weight.to_bits(), y.weight.to_bits());
                assert_eq!(
                    x.validation_loss.map(f64::to_bits),
                    y.validation_loss.map(f64::to_bits)
                );
                x.validation_predictions.clear();
                x.fits.clear();
                assert!(y.fits.is_empty());
                for selection in &mut x.tuning {
                    selection.fold_membership.clear();
                }
            }
        }
        full.outer_membership.clear();
        full.cross_fitted_laws.clear();
        full.config.report_detail = ReportDetail::Compact;
        // Compare every remaining field, including fit and law digests, failures and tuning.
        assert_eq!(serde_json::to_vec(&full).unwrap(), compact_bytes);
    }
}

#[test]
fn second_occasion_only_policy_recovers_the_effect_and_changes_stage_one_targets() {
    let mut input = population(false);
    input.shift = serde_json::from_str("[[0,1],[1,1]]").unwrap();
    input.config.stage_one = vec![candidate(Algorithm::Ridge)];
    let report = input.run().unwrap();
    assert_eq!(
        report.policy_images[1],
        PolicyImages::ByOccasion([vec![0, 1], vec![1, 1]])
    );
    // Raising A2 alone adds 3 for half the population. A1 and its mediator keep their natural values.
    let natural = 1.0 + 2.0 / 3.0 + 1.0 + 1.5;
    assert!((report.natural.point - natural).abs() < 1e-9);
    assert!((report.shift.point - natural - 1.5).abs() < 1e-9);
    assert!((report.contrast.point - 1.5).abs() < 1e-9);
    for (id, ratios) in &report.shift_factors.raw_exposure_ratios {
        let i = id[1..].parse::<usize>().unwrap();
        assert_eq!(ratios[0], Some(1.0));
        assert_eq!(
            report.shift_factors.raw_joint[id][0],
            report.natural_factors.raw_joint[id][0]
        );
        if i.is_multiple_of(4) {
            // With h1 = 0, phi1 is exactly the arm's m1 at the unchanged first exposure.
            assert_eq!(ratios[1], None);
            let diff = report.shift.augmented_outcome[id] - report.natural.augmented_outcome[id];
            assert!((diff - 1.5).abs() < 1e-9, "{id}: {diff}");
        } else {
            let a2 = i / 4 % 2;
            let ratio = ratios[1].unwrap();
            assert!((ratio - 2.0 * a2 as f64).abs() < 1e-10);
            let joint = if i % 4 >= 2 { 1.5 * ratio } else { 0.0 };
            assert!((report.shift_factors.raw_joint[id][1] - joint).abs() < 1e-10);
        }
    }
}

#[test]
fn skipping_a_shared_identity_law_recovers_the_second_occasion_effect_with_a_missing_inner_class() {
    let fixture = || {
        let mut input = population(false);
        input.shift = PolicyImages::ByOccasion([vec![0, 1], vec![1, 1]]);
        input.config.exposure = vec![candidate(Algorithm::Multinomial)];
        input.config.stage_one = vec![candidate(Algorithm::Ridge)];
        let cohort = PreparedCohort::new(input.cohort.clone()).unwrap();
        let config = &input.config;
        let outer = assign_folds(&cohort, config.outer_folds, config.root_seed)
            .unwrap()
            .partition(0)
            .unwrap();
        let inner = assign_nested_folds(
            &outer,
            config.inner_folds,
            config.root_seed,
            "outer/0/m1/g1",
        )
        .unwrap();
        // One cluster per g1 validation fold carries A1=1. The outer g1 ensemble can fit,
        // but a deeper training split loses the class. A2 stays balanced in every cluster.
        let carriers = [0, 1].map(|fold| {
            inner
                .partition(fold)
                .unwrap()
                .baseline_rows(margot_data::Side::Validation)
                .next()
                .unwrap()
                .cluster
                .unwrap()
        });
        for (a1, cluster) in input.cohort.exposure[0]
            .iter_mut()
            .zip(input.cohort.cluster_id.as_ref().unwrap())
        {
            if !carriers.contains(&cluster.as_str()) {
                *a1 = Some(0);
            }
        }
        input
    };
    let strict = fixture();
    assert!(!strict.config.skip_identity_exposure_laws);
    let EngineError::AllCandidatesFailed { task, candidates } = strict.run().unwrap_err() else {
        panic!("expected missing exposure class");
    };
    assert!(
        task.starts_with("outer/0/m1/inner/") && task.ends_with("/g1"),
        "{task}"
    );
    let cause = candidates[0].failure.as_deref().unwrap();
    assert!(
        cause.contains("MissingClasses") && cause.contains("missing: [1]"),
        "{cause}"
    );

    let mut input = fixture();
    input.config.skip_identity_exposure_laws = true;
    let report = input.run().unwrap();
    assert!((report.contrast.point - 1.5).abs() < 1e-9);
    assert!(report.learning.iter().all(|r| !r.task.ends_with("/g1")));
    let q1: Vec<_> = report
        .learning
        .iter()
        .filter(|r| r.task.ends_with("/q1"))
        .collect();
    assert_eq!(q1.len(), 9); // three outer contexts, each with two nested contexts
    for record in q1 {
        assert_eq!(
            record.skipped_identity_exposure_law.as_ref().unwrap(),
            &record.task.replace("/q1", "/g1")
        );
    }
    for factors in &report.training_factors {
        assert!(factors.support[0].skipped_identity_exposure_law);
        assert!(!factors.support[1].skipped_identity_exposure_law);
    }
    for arm in [&report.natural_factors, &report.shift_factors] {
        assert!(arm.support[0].skipped_identity_exposure_law);
        assert!(!arm.support[1].skipped_identity_exposure_law);
        for (id, laws) in &report.cross_fitted_laws {
            let first = laws[0].as_ref().unwrap();
            assert!(first.g.is_empty());
            assert!((first.q - 0.75).abs() < 1e-12);
            assert_eq!(arm.raw_exposure_ratios[id][0], Some(1.0));
            if let Some(second) = &laws[1] {
                assert_eq!(second.g.len(), 2);
            }
        }
    }
}

#[test]
fn skipped_second_occasion_ratios_are_absent_for_unreached_rows() {
    let run = |skip| {
        let mut input = population(false);
        input.shift = PolicyImages::ByOccasion([vec![1, 1], vec![0, 1]]);
        input.config.skip_identity_exposure_laws = skip;
        input.run().unwrap()
    };
    let fitted = run(false);
    let report = run(true);
    for (with_fit, with_skip) in [
        (&fitted.natural, &report.natural),
        (&fitted.shift, &report.shift),
        (&fitted.contrast, &report.contrast),
    ] {
        assert_eq!(
            serde_json::to_vec(with_fit).unwrap(),
            serde_json::to_vec(with_skip).unwrap()
        );
    }
    for arm in [&report.natural_factors, &report.shift_factors] {
        assert!(!arm.support[0].skipped_identity_exposure_law);
        assert!(arm.support[1].skipped_identity_exposure_law);
        assert_eq!(arm.support[1].unreached, 96);
        assert_eq!(arm.support[1].reached, 288);
        assert_eq!(arm.support[1].exposure_ratio_outside_fraction, Some(0.0));
        for (id, ratios) in &arm.raw_exposure_ratios {
            let i = id[1..].parse::<usize>().unwrap();
            assert_eq!(ratios[1], (!i.is_multiple_of(4)).then_some(1.0));
        }
    }
}

#[test]
fn outer_outcome_mutation_leaves_every_owned_training_fit_unchanged() {
    let original = population(false).run().unwrap();
    let mut modified = population(false);
    let i = modified
        .cohort
        .outcome
        .iter()
        .position(Option::is_some)
        .unwrap();
    let fold = original.outer_membership[&modified.cohort.participant_id[i]];
    modified.cohort.outcome[i] = Some(1000.0);
    let changed = modified.run().unwrap();
    let prefix = format!("outer/{fold}/");
    let records = |report: &margot_engine::LmtpRunReport| {
        serde_json::to_vec(
            &report
                .learning
                .iter()
                .filter(|r| r.task.starts_with(&prefix))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    assert_eq!(records(&original), records(&changed));
    assert_eq!(original.shared_law_digest, changed.shared_law_digest);
    assert_ne!(original.natural.point, changed.natural.point);
    // Independent paired cluster variance from raw totals and target weight total.
    let totals = &changed.contrast.unit_u;
    let mean = totals.values().sum::<f64>() / 12.0;
    let direct = 12.0 / 11.0
        * totals
            .values()
            .map(|u| ((u - mean) / 576.0).powi(2))
            .sum::<f64>();
    let variance = changed.contrast.variance.unwrap();
    assert!(variance > 0.0 && (variance - direct).abs() < 1e-10);
    let paired = changed.natural.variance.unwrap() + changed.shift.variance.unwrap()
        - 2.0 * changed.arm_covariance.unwrap();
    assert!((variance - paired).abs() < 1e-10);
}
#[test]
fn trimmed_intervals_are_labelled_and_weight_requirements_apply() {
    let mut input = population(false);
    input.config.trim = Trim::try_from(0.99).unwrap();
    input.config.inference = InferenceRequest::PointAllowed;
    let report = input.run().unwrap();
    assert!(report.contrast.standard_error.is_some());
    assert!(report.arm_covariance.is_some());
    assert!(report.shift_factors.threshold.is_some());
    assert!(report
        .training_factors
        .iter()
        .all(|r| r.threshold.is_some()));
    assert_eq!(
        report.regularisation_status,
        margot_core::RegularisationStatus::Trimmed
    );
    assert!(report.regularisation_note.unwrap().contains("bias"));
    assert!(report.interval_unavailable_reasons.is_empty());
    for trim in [Trim::UNTRIMMED, Trim::try_from(0.999).unwrap()] {
        for mechanism in [None, Some(WeightMechanism::Estimated)] {
            let mut input = population(false);
            input.config.trim = trim;
            input.config.weight_mechanism = mechanism;
            assert!(matches!(
                input.run(),
                Err(EngineError::IntervalUnavailable(_))
            ));
        }
    }
    let mut input = population(false);
    input.config.inference = InferenceRequest::PointOnly;
    let report = input.run().unwrap();
    assert!(report.contrast.variance.is_none() && report.natural.confidence_interval.is_none());
}
#[test]
fn grid_selection_is_nested_by_cluster_and_failures_remain_visible() {
    let input = population(false);
    let cohort = PreparedCohort::new(input.cohort).unwrap();
    let splits = assign_folds(&cohort, 3, 4).unwrap();
    let part = splits.partition(0).unwrap();
    let kind = ResponseKind::Real;
    let role = Role::Outcome(Stage::Second);
    let mut elastic = candidate(Algorithm::Lasso { standardize: true });
    elastic.controls.max_iterations = 1000;
    elastic.penalty_grid = Some(CvPenaltyGrid {
        folds: 3,
        penalties: vec![1.0, 0.1, 0.01],
    });
    let lib = [candidate(Algorithm::Logistic), elastic];
    let spec = EnsembleSpec {
        kind: &kind,
        library: &lib,
        combiner: Combiner::NormalisedNnls,
        all_zero_policy: AllZeroPolicy::Fail,
        inner_folds: 2,
        root_seed: 42,
    };
    let (_, record) = fit_ensemble(&part, role, spec, "test").unwrap();
    assert!(record.candidates[0]
        .failure
        .as_ref()
        .unwrap()
        .contains("UnsupportedResponse"));
    let cv = &record.candidates[1].tuning;
    assert_eq!(cv.len(), 3);
    assert_eq!(record.candidates[1].weight, 1.0);
    assert!(matches!(
        record.combination,
        EnsembleCombination::SingleCandidateDirect { .. }
    ));
    for selection in cv {
        let mut cluster_folds = BTreeMap::new();
        let inner = selection
            .context
            .strip_prefix("test/inner/")
            .and_then(|s| s.split('/').next())
            .and_then(|s| s.parse::<u16>().ok());
        for (id, &f) in &selection.fold_membership {
            assert!(record.inner_membership.contains_key(id));
            assert_ne!(Some(record.inner_membership[id]), inner);
            let cluster = id[1..].parse::<usize>().unwrap() / 32;
            assert!(cluster_folds.insert(cluster, f).is_none_or(|old| old == f));
        }
        assert_eq!(selection.selected, Some(0.01));
    }
    let failed = fit_ensemble(
        &part,
        role,
        EnsembleSpec {
            library: &lib[..1],
            ..spec
        },
        "failure",
    );
    let Err(error) = failed else {
        panic!("unsupported candidate fitted successfully")
    };
    let message = error.to_string();
    assert!(
        message.contains("AllCandidatesFailed: failure (candidates: 1)")
            && message.contains("UnsupportedResponse")
    );
    assert!(!message.contains("validation_predictions"));
    assert!(
        matches!(error,EngineError::AllCandidatesFailed{candidates,..} if candidates.len()==1 && candidates[0].failure.is_some())
    );
}
#[test]
fn cli_reads_fixture_and_stdin_and_reports_invalid_input() {
    let cli = env!("CARGO_BIN_EXE_margot-run");
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/lmtp-two-wave-synthetic.json"
    );
    let file = Command::new(cli).arg(path).output().unwrap();
    assert!(
        file.status.success(),
        "{}",
        String::from_utf8_lossy(&file.stdout)
    );
    let timed: serde_json::Value = serde_json::from_slice(&file.stdout).unwrap();
    assert_eq!(timed["schema_version"], 1);
    assert!(timed["timings"]["total_seconds"].as_f64().unwrap() > 0.0);
    for (text, ok) in [(FIXTURE, true), ("{}", false)] {
        let mut child = Command::new(cli)
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.success(), ok);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        if ok {
            assert_eq!(report["contrast"], timed["contrast"]);
        } else {
            assert_eq!(report["status"], "failed");
        }
    }
}

#[test]
fn stage_one_inner_targets_and_fits_exclude_the_inner_validation_outcome() {
    let report = population(false).run().unwrap();
    let task = "outer/0/m1/shift";
    let record = report.learning.iter().find(|r| r.task == task).unwrap();
    let mut changed = population(false);
    let (i, id) = changed
        .cohort
        .participant_id
        .iter()
        .enumerate()
        .find(|(i, id)| {
            record.inner_membership.get(id) == Some(&0)
                && changed.cohort.outcome[*i].is_some()
                && changed.cohort.exposure[1][*i] == Some(1)
        })
        .unwrap();
    let held = id.clone();
    changed.cohort.outcome[i] = Some(123.0);
    let updated = changed.run().unwrap();
    let after = updated.learning.iter().find(|r| r.task == task).unwrap();
    for (a, b) in record.candidates.iter().zip(&after.candidates) {
        let get = |r: &CandidateRecord| {
            r.fits
                .iter()
                .filter(|f| {
                    f.diagnostics["task_identity"]
                        .as_str()
                        .unwrap()
                        .starts_with("outer/0/m1/shift/inner/0/")
                })
                .map(|f| (f.training_digest.clone(), f.coefficient_digest.clone()))
                .collect::<Vec<_>>()
        };
        let before = get(a);
        assert!(!before.is_empty());
        assert_eq!(before, get(b));
        assert_eq!(
            a.validation_predictions[&held],
            b.validation_predictions[&held]
        );
    }
    // The same mutation changes the validation response for this split.
    // The candidate predictions above must stay fixed even while their risk changes.
    assert_ne!(
        record.candidates[0].validation_loss,
        after.candidates[0].validation_loss
    );
}

#[test]
fn final_cap_pools_all_held_out_steps_once_and_reports_strict_exceedances() {
    let mut input = population(false);
    input.config.trim = Trim::try_from(0.99).unwrap();
    input.config.inference = InferenceRequest::PointAllowed;
    // Each cluster has one rare, reached A1=1, with one extra success in cluster zero.
    // Its outer fold has five held-out successes and the lowest fitted exposure mass.
    // Five of 768 step factors exceed the 99th percentile.
    input.config.exposure = vec![candidate(Algorithm::Mean)];
    for (i, code) in input.cohort.exposure[0].iter_mut().enumerate() {
        *code = Some(i32::from(i % 32 == 3 || i == 7));
    }
    let result = input.run().unwrap();
    for arm in [&result.natural_factors, &result.shift_factors] {
        let mut raw: Vec<_> = arm.raw_joint.values().flatten().copied().collect();
        raw.sort_by(f64::total_cmp);
        let rank = (raw.len() - 1) as f64 * 0.99;
        let lo = rank.floor() as usize;
        let threshold = raw[lo] + rank.fract() * (raw[lo + 1] - raw[lo]);
        assert!((arm.threshold.unwrap() - threshold).abs() < 1e-12);
        for (t, s) in arm.support.iter().enumerate() {
            let count = arm
                .raw_joint
                .values()
                .filter(|v| v[t] > arm.threshold.unwrap())
                .count();
            assert_eq!(count, s.positive_above_cap);
            assert_eq!(
                s.unreached + s.reached_censored + s.policy_zero_on_observed + s.positive,
                384
            );
        }
    }
    assert!(result
        .shift_factors
        .support
        .iter()
        .any(|s| s.positive_above_cap > 0));
}

#[test]
fn multinomial_penalty_search_uses_five_cluster_disjoint_folds() {
    let mut input = population(false);
    // Twenty-four units leave eight training units at the deepest three-by-two split.
    for (i, id) in input
        .cohort
        .cluster_id
        .as_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *id = format!("unit{}", i / 16);
    }
    let cohort = PreparedCohort::new(input.cohort).unwrap();
    let outer = assign_folds(&cohort, 3, 33).unwrap();
    let part = outer.partition(0).unwrap();
    let mut model = candidate(Algorithm::Multinomial);
    model.penalty_grid = Some(CvPenaltyGrid {
        folds: 5,
        penalties: vec![0.4, 0.2],
    });
    let library = [model];
    let kind = ResponseKind::Categorical(vec![0, 1]);
    let (_, record) = fit_ensemble(
        &part,
        Role::Exposure(Stage::First),
        EnsembleSpec {
            kind: &kind,
            library: &library,
            combiner: Combiner::Simplex,
            all_zero_policy: AllZeroPolicy::Fail,
            inner_folds: 2,
            root_seed: 33,
        },
        "g1",
    )
    .unwrap();
    for tuning in &record.candidates[0].tuning {
        assert_eq!(
            tuning
                .fold_membership
                .values()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            5
        );
        assert_eq!(tuning.losses.len(), 2);
        assert!(tuning.losses.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn exact_zero_in_multinomial_tuning_excludes_only_the_affected_penalty() {
    let mut c = population(false).cohort;
    c.exposure_domain = vec![0, 1, 2];
    for (i, a) in c.exposure[0].iter_mut().enumerate() {
        let level = (i % 3) as i32;
        *a = Some(level);
        // When the first cluster is held out, the weakly penalised fit assigns
        // zero probability to class zero at the extrapolated predictor.
        c.covariates.get_mut("W").unwrap().values[i] =
            Some(if i == 0 { 1000.0 } else { f64::from(level - 1) });
    }
    let cohort = PreparedCohort::new(c).unwrap();
    let splits = assign_folds(&cohort, 3, 42).unwrap();
    let (_, first_fold) = splits.membership().find(|(id, _)| *id == "p0000").unwrap();
    let part = splits.partition((first_fold + 1) % 3).unwrap();
    let mut model = candidate(Algorithm::Multinomial);
    model.penalty_grid = Some(CvPenaltyGrid {
        folds: 2,
        penalties: vec![1000.0, 0.1],
    });
    let (_, record) = fit_ensemble(
        &part,
        Role::Exposure(Stage::First),
        EnsembleSpec {
            kind: &ResponseKind::Categorical(vec![0, 1, 2]),
            library: &[model],
            combiner: Combiner::Simplex,
            all_zero_policy: AllZeroPolicy::Fail,
            inner_folds: 2,
            root_seed: 42,
        },
        "g1",
    )
    .unwrap();
    let tuning = record.candidates[0].tuning.last().unwrap();
    assert_eq!(tuning.selected, Some(1000.0));
    assert!(tuning.losses[0].is_finite());
    assert_eq!(tuning.losses[1], f64::INFINITY);
    assert!(tuning
        .failed_penalties
        .iter()
        .any(|failure| failure.penalty == 0.1
            && failure.fold == tuning.fold_membership["p0000"]
            && failure.cause == "zero predicted probability for observed class"));
}

#[test]
fn outer_stage_one_refit_uses_the_union_of_inner_validation_targets() {
    let mut input = population(false);
    for library in [
        &mut input.config.exposure,
        &mut input.config.terminal,
        &mut input.config.stage_one,
    ] {
        *library = vec![candidate(Algorithm::Mean)];
    }
    let cohort = PreparedCohort::new(input.cohort.clone()).unwrap();
    let outer = assign_folds(&cohort, 3, input.config.root_seed).unwrap();
    let part = outer.partition(0).unwrap();
    let inner = assign_nested_folds(&part, 2, input.config.root_seed, "outer/0/m1").unwrap();
    let membership: BTreeMap<_, _> = inner.membership().collect();
    for (i, id) in input.cohort.participant_id.iter().enumerate() {
        let second_group = membership.get(id.as_str()) == Some(&1);
        if second_group && i / 8 % 2 == 1 && input.cohort.observation_masks[1][i] {
            input.cohort.exposure[1][i] = Some(1);
        }
        if input.cohort.outcome[i].is_some() {
            input.cohort.outcome[i] = Some(f64::from(u8::from(second_group)));
        }
    }
    let result = input.run().unwrap();
    // In the two equal groups Y is 0 and 1, respectively, and P(A2=1) is 1/2 and 3/4.
    // Scoring each group with the other group's laws gives mean targets 1/3 and 3/2.
    // Using full-training laws for both groups instead gives 3/5.
    let censored: Vec<_> = part
        .baseline_rows(margot_data::Side::Validation)
        .filter(|r| !r.observed[1])
        .collect();
    assert_eq!(censored.len(), 32);
    for row in censored {
        let m1 = result.shift.augmented_outcome[row.id];
        assert!((m1 - 11.0 / 12.0).abs() < 1e-12, "{m1}");
        assert!((m1 - 3.0 / 5.0).abs() > 0.3);
    }
    assert!(result.recursion.contains("out-of-fold"));
}

#[test]
fn exact_outcome_regressions_recover_truth_with_confounding_and_misspecified_exposure() {
    let mut input = population_with_repeats(false, 16);
    let mut ridge = candidate(Algorithm::Ridge);
    ridge.controls.penalty = 1e-10;
    input.config.exposure = vec![candidate(Algorithm::Mean)];
    input.config.terminal = vec![ridge.clone()];
    input.config.stage_one = vec![ridge];
    let c = &mut input.cohort;
    for i in 0..c.participant_id.len() {
        let w = (i / 16 % 2) as i32;
        let exposure = |b, d| i32::from(if w == 1 { b || d } else { b && d });
        let a1 = exposure(i / 8 % 2 == 1, i / 32 % 2 == 1);
        let a2 = exposure(i / 4 % 2 == 1, i / 64 % 2 == 1);
        let coin = (i / 128 % 2) as i32;
        let l2 = 2 * a1 + w + coin;
        c.exposure[0][i] = Some(a1);
        c.exposure[1][i] = c.observation_masks[1][i].then_some(a2);
        c.covariates.get_mut("L2").unwrap().values[i] =
            c.observation_masks[1][i].then_some(f64::from(l2));
        // An independent, balanced sign leaves the conditional expectation unchanged.
        let noise = 2 * (i / 256 % 2) as i32 - 1;
        c.outcome[i] =
            c.observation_masks[2][i].then_some(f64::from(1 + 4 * a1 + 2 * l2 + 3 * a2 + noise));
    }
    let result = input.run().unwrap();
    // Paired rows differ only in terminal noise. For observed A1=A2=1,
    // the shifted arm scales their outcome difference by both misspecified factors.
    let h1 = 1.0 / (7.0 / 12.0 * 0.75);
    let h2 = 1.0 / (7.0 / 12.0 * (2.0 / 3.0));
    let phi = &result.shift.augmented_outcome;
    assert!((phi["p0287"] - phi["p0031"] - 2.0 * h1 * h2).abs() < 1e-7);
    // Both conditional exposure probabilities are 1/4 or 3/4 according to W.
    // In the weighted population E(W)=2/3 and E(A1)=E(A2)=7/12.
    let natural = 2.0 + 2.0 * (2.0 / 3.0) + 11.0 * (7.0 / 12.0);
    let shift = 2.0 + 2.0 * (2.0 / 3.0) + 11.0;
    for laws in result.cross_fitted_laws.values() {
        for (stage, law) in laws.iter().enumerate() {
            if let Some(law) = law {
                assert!((law.g[1] - 7.0 / 12.0).abs() < 1e-12);
                assert!((law.q - [0.75, 2.0 / 3.0][stage]).abs() < 1e-12);
            }
        }
    }
    assert!((result.natural.point - natural).abs() < 1e-7);
    assert!((result.shift.point - shift).abs() < 1e-7);
    assert!((result.contrast.point - (shift - natural)).abs() < 1e-7);
}

#[test]
fn single_candidate_and_all_zero_policies_handle_standardised_outcomes() {
    let mut input = population(false);
    let split_labels: BTreeMap<String, u16> = {
        let cohort = PreparedCohort::new(input.cohort.clone()).unwrap();
        let outer = assign_folds(&cohort, 3, 42).unwrap();
        let part = outer.partition(0).unwrap();
        let inner = assign_nested_folds(&part, 2, 42, "signed").unwrap();
        inner.membership().map(|(id, f)| (id.into(), f)).collect()
    };
    for (id, y) in input
        .cohort
        .participant_id
        .iter()
        .zip(&mut input.cohort.outcome)
    {
        if y.is_some() {
            *y = Some(if split_labels.get(id) == Some(&0) {
                -1.0
            } else {
                1.0
            });
        }
    }
    let cohort = PreparedCohort::new(input.cohort).unwrap();
    let outer = assign_folds(&cohort, 3, 42).unwrap();
    let part = outer.partition(0).unwrap();
    let library = [candidate(Algorithm::Mean), candidate(Algorithm::Mean)];
    let spec = EnsembleSpec {
        kind: &ResponseKind::Real,
        library: &library,
        combiner: Combiner::NormalisedNnls,
        all_zero_policy: AllZeroPolicy::Fail,
        inner_folds: 2,
        root_seed: 42,
    };
    let fit = |spec| fit_ensemble(&part, Role::Outcome(Stage::Second), spec, "signed");
    for all_zero_policy in [AllZeroPolicy::Fail, AllZeroPolicy::BestValidationLoss] {
        let (_, direct) = fit(EnsembleSpec {
            library: &library[..1],
            all_zero_policy,
            ..spec
        })
        .unwrap();
        assert!(matches!(
            direct.combination,
            EnsembleCombination::SingleCandidateDirect { .. }
        ));
        assert_eq!(direct.candidates[0].weight, 1.0);
        assert!(direct.all_zero_fallback_reason.is_none());
    }
    assert!(
        matches!(fit(spec), Err(EngineError::CombinationFailed { cause, .. }) if cause.contains("AllZeroSolution"))
    );
    let (_, best) = fit(EnsembleSpec {
        all_zero_policy: AllZeroPolicy::BestValidationLoss,
        ..spec
    })
    .unwrap();
    assert_eq!(best.combination.weights(), [1.0, 0.0]);
    assert!(best
        .candidates
        .iter()
        .all(|r| (r.validation_loss.unwrap() - 4.0).abs() < 1e-12));
    assert_eq!(
        best.all_zero_fallback_reason,
        Some("normalised_nnls_all_zero_solution")
    );
}

#[test]
fn penalty_nonconvergence_excludes_only_the_failed_grid_value() {
    let input = population(false);
    let cohort = PreparedCohort::new(input.cohort).unwrap();
    let outer = assign_folds(&cohort, 3, 42).unwrap();
    let part = outer.partition(0).unwrap();
    let mut lasso = candidate(Algorithm::Lasso { standardize: true });
    lasso.controls.max_iterations = 1;
    lasso.penalty_grid = Some(CvPenaltyGrid {
        folds: 2,
        penalties: vec![1000.0, 0.01],
    });
    let (_, record) = fit_ensemble(
        &part,
        Role::Outcome(Stage::Second),
        EnsembleSpec {
            kind: &ResponseKind::Real,
            library: &[lasso],
            combiner: Combiner::Simplex,
            all_zero_policy: AllZeroPolicy::Fail,
            inner_folds: 2,
            root_seed: 42,
        },
        "m2",
    )
    .unwrap();
    assert_eq!(record.candidates[0].tuning.len(), 3);
    for selection in &record.candidates[0].tuning {
        assert_eq!(selection.selected, Some(1000.0));
        assert!(selection.losses[0].is_finite());
        assert_eq!(selection.losses[1], f64::INFINITY);
        assert_eq!(selection.failed_penalties.len(), 2);
        for (fold, failure) in selection.failed_penalties.iter().enumerate() {
            assert_eq!(failure.fold as usize, fold);
            assert_eq!(failure.penalty, 0.01);
            assert_eq!(failure.cause, "DidNotConverge");
        }
    }
}

#[test]
fn sequential_and_parallel_outer_folds_emit_identical_untimed_json() {
    let run = |threads| {
        let mut input = population(false);
        input.config.outer_folds = 4;
        input.config.max_threads = threads;
        serde_json::to_vec(&input.run().unwrap()).unwrap()
    };
    let serial = run(1);
    assert_eq!(serial, run(4));
    assert_eq!(serial, run(8));
}

#[test]
fn binary_report_pairs_log_influences_before_aggregating_by_sampling_unit() {
    for clustered in [false, true] {
        let make_input = |scale| {
            let mut input = population(true);
            if !clustered {
                input.cohort.cluster_id = None;
            }
            let cohort = PreparedCohort::new(input.cohort.clone()).unwrap();
            let folds =
                assign_folds(&cohort, input.config.outer_folds, input.config.root_seed).unwrap();
            let membership: BTreeMap<_, _> = folds.membership().collect();
            let c = &mut input.cohort;
            c.baseline_population_weight.fill(scale);
            c.exposure[0].fill(Some(1));
            c.covariates.get_mut("L2").unwrap().values.fill(Some(1.0));
            for mask in &mut c.observation_masks {
                mask.fill(true);
            }
            for reasons in &mut c.observation_reason {
                reasons.fill(ObservationReason::Observed);
            }
            for values in c.original_missingness.values_mut() {
                values.fill(Missingness::Recorded);
            }

            // Each outer fold has 128 rows, fair A2 and average Y=1/2. The first half
            // has Y=A2 and the second half has independent A2 and Y. Under cluster
            // sampling each half comprises two intact clusters of 32 participants.
            let mut sizes = [0; 3];
            for (i, id) in c.participant_id.iter().enumerate() {
                let size = &mut sizes[usize::from(membership[id.as_str()])];
                let k = *size;
                *size += 1;
                let a2 = k % 2;
                c.exposure[1][i] = Some(a2);
                c.outcome[i] = Some(f64::from(if k < 64 { a2 } else { k / 2 % 2 }));
            }
            assert_eq!(sizes, [128; 3]);
            input.config.exposure = vec![candidate(Algorithm::Mean)];
            input.config.terminal = vec![candidate(Algorithm::Mean)];
            input.config.stage_one = vec![candidate(Algorithm::Mean)];
            input
        };
        let input = make_input(1.0);
        let ids = input.cohort.participant_id.clone();
        let weights = input.cohort.baseline_population_weight.clone();
        let result = input.run().unwrap();
        let rr = result.risk_ratio.unwrap();
        let total = weights.iter().sum::<f64>();
        let mean = |values: &BTreeMap<String, f64>| {
            ids.iter()
                .zip(&weights)
                .map(|(id, w)| w * values[id])
                .sum::<f64>()
                / total
        };
        let a = mean(&result.shift.augmented_outcome);
        let b = mean(&result.natural.augmented_outcome);
        assert!((a - 0.75).abs() < 1e-12 && (b - 0.5).abs() < 1e-12);
        let mut units = BTreeMap::new();
        for (i, (id, w)) in ids.iter().zip(weights).enumerate() {
            let paired = (result.shift.augmented_outcome[id] - a) / a
                - (result.natural.augmented_outcome[id] - b) / b;
            *units
                .entry(if clustered { i / 32 } else { i })
                .or_insert(0.0) += w / total * paired;
        }
        let k = units.len() as f64;
        let variance = k / (k - 1.0) * units.values().map(|u| u * u).sum::<f64>();
        // The participant influences have mean square 4/9. Equal-sized clusters
        // have average influence +1/3 or -1/3. Apply the finite-unit correction.
        let hand_variance = if clustered {
            1.0 / 99.0
        } else {
            4.0 / (9.0 * 383.0)
        };
        assert!((variance - hand_variance).abs() < 1e-12);
        assert!((rr.ratio.unwrap() - 1.5).abs() < 1e-12);
        let ratio = a / b;
        let se = variance.sqrt();
        assert!((rr.ratio.unwrap() - ratio).abs() < 1e-12);
        assert!((rr.log_ratio.unwrap() - ratio.ln()).abs() < 1e-12);
        assert!((rr.log_variance.unwrap() - variance).abs() < 1e-12);
        assert!((rr.log_standard_error.unwrap() - se).abs() < 1e-12);
        let ci = rr.confidence_interval.unwrap();
        assert!((ci[0] - ratio * (-margot_sdr::NORMAL_975 * se).exp()).abs() < 1e-12);
        assert!((ci[1] - ratio * (margot_sdr::NORMAL_975 * se).exp()).abs() < 1e-12);
        let scaled = make_input(8.0).run().unwrap().risk_ratio.unwrap();
        assert!((scaled.ratio.unwrap() - ratio).abs() < 1e-12);
        assert!((scaled.log_standard_error.unwrap() - se).abs() < 1e-12);
    }
}

#[test]
fn binary_report_gates_log_intervals_and_continuous_ratios_require_opt_in() {
    let mut input = population(true);
    input.config.trim = Trim::try_from(0.99).unwrap();
    input.config.inference = InferenceRequest::PointAllowed;
    let rr = input.run().unwrap().risk_ratio.unwrap();
    assert!(rr.ratio.unwrap() > 0.0 && rr.confidence_interval.is_some());
    assert!(rr.interval_unavailable_reasons.is_empty());
    let mut input = population(true);
    input.config.inference = InferenceRequest::IntervalRequired;
    input.config.terminal = vec![candidate(Algorithm::Mean)];
    input.config.stage_one = vec![candidate(Algorithm::Mean)];
    for y in input.cohort.outcome.iter_mut().flatten() {
        *y = 0.0;
    }
    let result = input.run().unwrap();
    assert!(result.contrast.confidence_interval.is_some());
    let rr = result.risk_ratio.unwrap();
    assert!(rr.ratio.is_none() && rr.log_standard_error.is_none());
    assert_eq!(
        rr.interval_unavailable_reasons,
        ["risk_ratio_nonpositive_arm_mean"]
    );
    assert!(population(false).run().unwrap().risk_ratio.is_none());
    let mut input = population(false);
    input.config.request_risk_ratio = true;
    let result = input.run().unwrap();
    assert!(
        (result.risk_ratio.unwrap().ratio.unwrap() - result.shift.point / result.natural.point)
            .abs()
            < 1e-12
    );
}

fn tree_stack_input(binary: bool) -> serde_json::Value {
    use margot_learners::{ForestConfig, HistGbmConfig};
    let mut input = population(binary);
    let library = |linear| {
        vec![
            candidate(Algorithm::Mean),
            candidate(linear),
            candidate(Algorithm::Forest(ForestConfig {
                n_trees: 7,
                max_depth: 3,
                ..Default::default()
            })),
            candidate(Algorithm::HistGbm(HistGbmConfig {
                n_rounds: 6,
                ..Default::default()
            })),
        ]
    };
    input.config.outer_folds = 4;
    input.config.combiner = Combiner::NormalisedNnls;
    input.config.all_zero_policy = AllZeroPolicy::BestValidationLoss;
    input.config.exposure = vec![candidate(Algorithm::ProportionalOdds)];
    input.config.observation = library(Algorithm::Logistic);
    input.config.terminal = library(if binary {
        Algorithm::Logistic
    } else {
        Algorithm::Ridge
    });
    input.config.stage_one = library(Algorithm::Ridge);
    if binary {
        for (i, y) in input.cohort.outcome.iter_mut().enumerate() {
            if y.is_some() && (i / 32).is_multiple_of(3) {
                *y = Some((i / 16 % 2) as f64);
            }
        }
    } else {
        let observed: Vec<_> = input.cohort.outcome.iter().flatten().copied().collect();
        let n = observed.len() as f64;
        let mean = observed.iter().sum::<f64>() / n;
        let sd = (observed.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        for y in input.cohort.outcome.iter_mut().flatten() {
            *y = (*y - mean) / sd;
        }
    }
    serde_json::json!({
        "schema_version": input.schema_version, "cohort": input.cohort, "natural": input.natural,
        "shift": input.shift, "config": input.config
    })
}

// Independently fit the terminal and observation ensembles on each complement, then
// reconstruct every natural-arm target used in the first outer fold's full refit.
fn natural_refit_digest(input: &RunInput, kind: &ResponseKind) -> String {
    use margot_data::Side;
    use margot_learners::DesignMatrix;
    let config = &input.config;
    let cohort = PreparedCohort::new(input.cohort.clone()).unwrap();
    let folds = assign_folds(&cohort, config.outer_folds, config.root_seed).unwrap();
    let outer = folds.partition(0).unwrap();
    let inner =
        assign_nested_folds(&outer, config.inner_folds, config.root_seed, "outer/0/m1").unwrap();
    let mut targets = BTreeMap::new();
    for f in 0..config.inner_folds {
        let split = inner.partition(f).unwrap();
        let predict = |role: Role, kind, library, label| {
            let spec = EnsembleSpec {
                kind,
                library,
                combiner: config.combiner,
                all_zero_policy: config.all_zero_policy,
                inner_folds: config.inner_folds,
                root_seed: config.root_seed,
            };
            let task = format!("outer/0/m1/inner/{f}/{label}");
            let (model, _) = fit_ensemble(&split, role, spec, &task).unwrap();
            let x = DesignMatrix::from_view(&split.predict_on(Side::Validation, role).unwrap())
                .unwrap();
            x.row_ids()
                .iter()
                .cloned()
                .zip(model.predict(&x).unwrap().into_iter().map(|p| p[0]))
                .collect::<BTreeMap<_, _>>()
        };
        let m = predict(Role::Outcome(Stage::Second), kind, &config.terminal, "m2");
        let q = predict(
            Role::Observation(Stage::Second),
            &ResponseKind::Binary,
            &config.observation,
            "q2",
        );
        for row in split
            .baseline_rows(Side::Validation)
            .filter(|row| row.observed[1])
        {
            let m2 = m[row.id];
            let z = row
                .outcome
                .map_or(m2, |y| m2 + (1.0 / q[row.id]) * (y - m2));
            assert!(targets.insert(row.id.to_owned(), z).is_none());
        }
    }
    let train = outer
        .training(Role::Outcome(Stage::First), Some(&targets))
        .unwrap();
    let x = DesignMatrix::from_view(train.predictors()).unwrap();
    assert_eq!(targets.len(), x.rows());
    margot_core::encoding::ordered_digest(&(
        ResponseKind::Real,
        x.names(),
        x.row_ids(),
        (0..x.rows()).map(|i| x.row(i)).collect::<Vec<_>>(),
        train.response(),
        train.weights(),
    ))
}

#[test]
fn four_family_stack_replays_across_workers_and_uses_held_out_stage_one_targets() {
    for binary in [false, true] {
        let mut json = tree_stack_input(binary);
        let input: RunInput = serde_json::from_slice(&serde_json::to_vec(&json).unwrap()).unwrap();
        let kind = if binary {
            ResponseKind::Binary
        } else {
            ResponseKind::Real
        };
        let expected = natural_refit_digest(&input, &kind);
        let serial = input.run().unwrap();
        json["config"]["max_threads"] = 4.into();
        let mut child = Command::new(env!("CARGO_BIN_EXE_margot-run"))
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        serde_json::to_writer(child.stdin.take().unwrap(), &json).unwrap();
        let parallel = child.wait_with_output().unwrap();
        assert!(
            parallel.status.success(),
            "{}",
            String::from_utf8_lossy(&parallel.stdout)
        );
        let mut serial_bytes = serde_json::to_vec(&serial).unwrap();
        serial_bytes.push(b'\n');
        assert!(
            serial_bytes == parallel.stdout,
            "serial and parallel reports differ"
        );
        for record in &serial.learning {
            if record.task.ends_with("/g1") || record.task.ends_with("/g2") {
                continue;
            }
            assert_eq!(record.candidates.len(), 4);
            if record.task.ends_with("/m2") {
                assert_eq!(record.response_kind, kind);
            } else if record.task.ends_with("/q1") || record.task.ends_with("/q2") {
                assert_eq!(record.response_kind, ResponseKind::Binary);
            } else {
                assert_eq!(record.response_kind, ResponseKind::Real);
            }
            for c in &record.candidates {
                assert!(c.failure.is_none(), "{} {:?}", record.task, c.failure);
                assert!(
                    c.validation_loss.unwrap().is_finite() && !c.validation_predictions.is_empty()
                );
            }
        }
        let natural = serial
            .learning
            .iter()
            .find(|r| r.task == "outer/0/m1/natural")
            .unwrap();
        let mut refits = 0;
        for c in natural.candidates.iter().filter(|c| c.weight > 0.0) {
            assert_eq!(c.fits.last().unwrap().training_digest, expected);
            refits += 1;
        }
        assert!(refits > 0);
        if binary {
            let rr = serial.risk_ratio.unwrap();
            let ratio = rr.ratio.unwrap();
            assert!((ratio - serial.shift.point / serial.natural.point).abs() < 1e-12);
            let [lo, hi] = rr.confidence_interval.unwrap();
            assert!(0.0 < lo && lo < ratio && ratio < hi && hi.is_finite());
            assert!((lo.ln() + hi.ln() - 2.0 * ratio.ln()).abs() < 1e-12);
        } else {
            assert!(
                serial.contrast.point.is_finite() && serial.contrast.confidence_interval.is_some()
            );
            assert!(serial.risk_ratio.is_none());
        }
    }
}

#[test]
fn five_family_reports_are_byte_identical_across_nested_thread_budgets() {
    use margot_learners::XbartConfig;
    let fixture = tree_stack_input(false);
    let xbart = candidate(Algorithm::Xbart(XbartConfig {
        n_trees: 3,
        burn_in: 1,
        n_sweeps: 2,
        max_depth: 2,
        // Exercise two quantile resolutions on the same training rows.
        max_bins: 8,
        ..Default::default()
    }));
    let run = |threads| {
        let mut run: RunInput = serde_json::from_value(fixture.clone()).unwrap();
        for library in [
            &mut run.config.observation,
            &mut run.config.terminal,
            &mut run.config.stage_one,
        ] {
            library.push(xbart.clone());
        }
        run.config.outer_folds = 3;
        assert!(!run.config.record_timings);
        run.config.max_threads = threads;
        run.run().unwrap()
    };
    let serial = run(1);
    for record in serial.learning.iter().filter(|r| r.library.len() == 5) {
        assert!(
            record
                .candidates
                .iter()
                .all(|c| c.failure.is_none() && c.validation_loss.is_some()),
            "{}",
            record.task
        );
    }
    let expected = serde_json::to_vec(&serial).unwrap();
    for threads in [2, 3, 8, 10] {
        assert!(
            expected == serde_json::to_vec(&run(threads)).unwrap(),
            "untimed report changed with {threads} threads"
        );
    }
}

#[test]
fn parallel_binary_candidate_failure_preserves_the_untimed_report() {
    let run = |threads| {
        let mut input = population(true);
        input.config.max_threads = threads;
        input.config.terminal = [Algorithm::Logistic, Algorithm::Ridge, Algorithm::Mean]
            .map(candidate)
            .into();
        input.run().unwrap()
    };
    let serial = run(1);
    let mut terminals = serial
        .learning
        .iter()
        .filter(|r| r.task.ends_with("/m2"))
        .peekable();
    assert!(terminals.peek().is_some());
    for record in terminals {
        let [logistic, ridge, mean] = record.candidates.as_slice() else {
            panic!("unexpected terminal library");
        };
        assert!(ridge
            .failure
            .as_deref()
            .unwrap()
            .contains("UnsupportedResponse"));
        assert!(ridge.validation_loss.is_none() && ridge.weight == 0.0);
        assert!(logistic.failure.is_none() && mean.failure.is_none());
    }
    assert!(serde_json::to_vec(&serial).unwrap() == serde_json::to_vec(&run(10)).unwrap());
}

#[test]
fn zero_worker_budget_is_rejected() {
    let mut input: RunInput = serde_json::from_str(FIXTURE).unwrap();
    input.config.max_threads = 0;
    assert!(
        matches!(input.run(), Err(EngineError::Invalid(reason)) if reason.contains("max_threads"))
    );
}

fn rare_exposure_input(combiner: Combiner) -> RunInput {
    use margot_learners::ForestConfig;
    let mut input = population(false);
    let c = &mut input.cohort;
    c.exposure_domain = vec![0, 1, 2];
    input.natural = PolicyImages::Shared(vec![0, 1, 2]);
    input.shift = PolicyImages::ByOccasion([vec![0, 1, 1], vec![0, 1, 2]]);
    input.config.skip_identity_exposure_laws = true;
    for (i, a) in c.exposure[0].iter_mut().enumerate() {
        // One rare exposure per cluster. The first cluster's rare row shares
        // its history with class zero in every other cluster.
        let rare = i % 32 == 2;
        let w = if rare {
            *a = Some(2);
            f64::from(u8::from(i != 2))
        } else {
            2.0 * f64::from(a.unwrap())
        };
        c.covariates.get_mut("W").unwrap().values[i] = Some(w);
    }
    input.config.combiner = combiner;
    input.config.exposure = [1, 3]
        .map(|n_trees| {
            candidate(Algorithm::Forest(ForestConfig {
                n_trees,
                min_node_size: 1,
                max_depth: 2,
                ..Default::default()
            }))
        })
        .into();
    input.config.terminal = vec![candidate(Algorithm::Mean)];
    input.config.stage_one = vec![candidate(Algorithm::Mean)];
    input
}

#[test]
fn zero_forest_mass_reaches_stacking_ratios_and_support() {
    for combiner in [Combiner::Simplex, Combiner::NormalisedNnls] {
        let input = rare_exposure_input(combiner);
        let labels: BTreeMap<_, _> = input
            .cohort
            .participant_id
            .iter()
            .cloned()
            .zip(
                input.cohort.exposure[0]
                    .iter()
                    .zip(&input.cohort.baseline_population_weight)
                    .map(|(a, &w)| (a.unwrap() as usize, w)),
            )
            .collect();
        let report = input.run().unwrap();
        let mut validation_zeros = 0;
        for record in report.learning.iter().filter(|r| r.task.ends_with("/g1")) {
            let EnsembleCombination::Optimised(fit) = &record.combination else {
                panic!("expected both forest candidates in {}", record.task);
            };
            assert_eq!(fit.weights.len(), 2);
            assert!(fit.weights.iter().all(|w| (0.0..=1.0).contains(w)));
            assert!((fit.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(fit.kkt_residual.is_finite() && fit.relative_kkt_residual.is_finite());
            for c in &record.candidates {
                assert!(c.failure.is_none());
                let mut brier = 0.0;
                let mut total = 0.0;
                for (id, p) in &c.validation_predictions {
                    let (a, w) = labels[id];
                    validation_zeros += usize::from(a == 2 && p[a] == 0.0);
                    brier += w * p
                        .iter()
                        .enumerate()
                        .map(|(k, v)| (v - f64::from(u8::from(a == k))).powi(2))
                        .sum::<f64>();
                    total += w;
                }
                assert!((c.validation_loss.unwrap() - brier / total).abs() < 1e-12);
            }
        }
        assert!(validation_zeros > 0);
        assert_eq!(
            report.cross_fitted_laws["p0002"][0].as_ref().unwrap().g[2],
            0.0
        );
        let mut zeros = 0;
        for (id, &(a, _)) in &labels {
            let p = &report.cross_fitted_laws[id][0].as_ref().unwrap().g;
            if p[a] == 0.0 {
                zeros += 1;
                assert_eq!(report.natural_factors.raw_exposure_ratios[id][0], Some(1.0));
                let shifted = if a == 2 { 0.0 } else { 1.0 };
                assert_eq!(
                    report.shift_factors.raw_exposure_ratios[id][0],
                    Some(shifted)
                );
            }
        }
        for factors in [&report.natural_factors, &report.shift_factors] {
            assert_eq!(factors.support[0].zero_observed_mass, zeros);
            assert_eq!(factors.support[1].zero_observed_mass, 0);
            assert!(factors
                .raw_exposure_ratios
                .values()
                .flatten()
                .flatten()
                .all(|r| r.is_finite()));
            assert!(factors.raw_joint.values().flatten().all(|r| r.is_finite()));
            assert!(factors
                .support
                .iter()
                .all(|s| s.effective_sample_size.unwrap().is_finite()));
        }
        for estimate in [&report.natural, &report.shift, &report.contrast] {
            assert!(estimate.point.is_finite() && estimate.standard_error.unwrap().is_finite());
        }
    }
}

#[test]
fn zero_forest_mass_rejects_a_nonidentity_division() {
    let mut input = rare_exposure_input(Combiner::Simplex);
    input.shift = PolicyImages::ByOccasion([vec![2, 1, 2], vec![0, 1, 2]]);
    assert!(input
        .run()
        .unwrap_err()
        .to_string()
        .contains("nonidentity preimage requires positive denominator"));
}

#[test]
fn coefficient_digest_includes_base_margins_and_leaf_probabilities() {
    use margot_learners::{
        DesignMatrix, FitRequest, ForestConfig, HistGbmConfig, Learner, WeightedForestLearner,
        WeightedHistGbmLearner,
    };
    let forest = ForestConfig {
        n_trees: 1,
        sample_fraction: 0.001,
        min_node_size: 1,
        ..Default::default()
    };
    let boost = HistGbmConfig {
        n_rounds: 1,
        ..Default::default()
    };
    let kind = ResponseKind::Categorical(vec![0, 1, 2]);
    let fit = |rotation, algorithm, learner: &dyn Learner| {
        let mut c = population(false).cohort;
        c.exposure_domain = vec![0, 1, 2];
        c.covariates.get_mut("W").unwrap().values.fill(Some(0.0));
        c.baseline_population_weight.fill(1.0);
        // Constant predictors and dyadic priors give identical zero Newton steps.
        // Rotating the labels also changes the one-draw forest leaf's class.
        for (i, a) in c.exposure[0].iter_mut().enumerate() {
            *a = Some(([0, 0, 1, 2][i % 4] + rotation) % 3);
        }
        let cohort = PreparedCohort::new(c).unwrap();
        let folds = assign_folds(&cohort, 3, 42).unwrap();
        let part = folds.partition(0).unwrap();
        let role = Role::Exposure(Stage::First);
        let (_, record) = fit_ensemble(
            &part,
            role,
            EnsembleSpec {
                kind: &kind,
                library: &[candidate(algorithm)],
                combiner: Combiner::Simplex,
                all_zero_policy: AllZeroPolicy::Fail,
                inner_folds: 2,
                root_seed: 42,
            },
            "g1",
        )
        .unwrap();
        let refit = record.candidates[0].fits.last().unwrap();
        let train = part.training(role, None).unwrap();
        let x = DesignMatrix::from_view(train.predictors()).unwrap();
        let request = FitRequest::from_training("g1", &kind, &x, &train)
            .unwrap()
            .with_random_stream(refit.diagnostics["random_stream"].as_u64().unwrap());
        let model = learner.fit(request).unwrap();
        let params = model.tree_parameters().unwrap();
        assert_eq!(
            margot_core::encoding::ordered_digest(&params),
            refit.coefficient_digest
        );
        (
            refit.coefficient_digest.clone(),
            serde_json::to_value(params).unwrap(),
        )
    };
    for (algorithm, learner, field) in [
        (
            Algorithm::Forest(forest),
            &WeightedForestLearner { config: forest } as &dyn Learner,
            "/ProbabilityForest/trees/0/leaf_probs",
        ),
        (
            Algorithm::HistGbm(boost),
            &WeightedHistGbmLearner { config: boost },
            "/SoftmaxBoost/base_margins",
        ),
    ] {
        let (first_digest, mut first) = fit(0, algorithm, learner);
        let (second_digest, mut second) = fit(1, algorithm, learner);
        assert_ne!(
            first.pointer_mut(field).unwrap().take(),
            second.pointer_mut(field).unwrap().take()
        );
        // Comparing bytes also distinguishes signed zero in the retained trees.
        assert_eq!(
            first.to_string(),
            second.to_string(),
            "only {field} should differ"
        );
        assert_ne!(first_digest, second_digest);
    }
}

fn seven_class_rr_input(threads: usize, combiner: Combiner) -> RunInput {
    use margot_learners::{ForestConfig, HistGbmConfig, XbartConfig};
    let mut input = population_with_repeats(true, 2);
    let c = &mut input.cohort;
    c.exposure_domain = (0..7).collect();
    input.natural = PolicyImages::Shared(c.exposure_domain.clone());
    input.shift = PolicyImages::Shared(vec![0, 1, 2, 3, 4, 6, 6]);

    let mut state = 20261203_u64;
    let mut uniform = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut w2 = Vec::new();
    let mut w3 = Vec::new();
    for i in 0..c.participant_id.len() {
        // Each cluster contains every baseline cell. One cycle retains support for
        // all seven levels even on the smallest nested training complement.
        let cell = i % 64 / 8;
        let slot = i % 8;
        let w = if cell & 1 == 0 { -1.0 } else { 1.0 };
        let v = if cell & 2 == 0 { -1.0 } else { 1.0 };
        let z = if cell & 4 == 0 { 0.2 } else { 0.8 };
        let interaction = w * v > 0.0;
        let favoured = 2 * i32::from(interaction) + 4 * i32::from(z > 0.4);
        let anchor = cell == 0 && slot < 7;
        let mut exposure = |preferred| {
            if anchor {
                slot as i32
            } else if uniform() < 0.4 {
                preferred
            } else {
                (7.0 * uniform()) as i32
            }
        };
        let a1 = exposure(favoured);
        let a2 = exposure((favoured + i32::from(a1 >= 4)) % 7);
        let second = anchor || uniform() < if interaction && a1 >= 3 { 0.68 } else { 0.9 };
        let final_obs = second && uniform() < if z > 0.4 && a2 >= 3 { 0.68 } else { 0.9 };
        let risk =
            0.36 + 0.18 * f64::from(u8::from(a2 >= 4)) + 0.10 * f64::from(u8::from(interaction));
        let y = f64::from(u8::from(uniform() < risk));
        c.covariates.get_mut("W").unwrap().values[i] = Some(w);
        w2.push(Some(v));
        w3.push(Some(z));
        c.baseline_population_weight[i] = if w > 0.0 { 1.5 } else { 1.0 };
        c.exposure[0][i] = Some(a1);
        c.exposure[1][i] = second.then_some(a2);
        c.covariates.get_mut("L2").unwrap().values[i] = second.then_some(w * v + f64::from(a1));
        c.observation_masks[1][i] = second;
        c.observation_masks[2][i] = final_obs;
        c.observation_reason[0][i] = if second {
            ObservationReason::Observed
        } else {
            ObservationReason::Lost
        };
        c.observation_reason[1][i] = if !second {
            ObservationReason::NotReached
        } else if final_obs {
            ObservationReason::Observed
        } else {
            ObservationReason::Lost
        };
        c.outcome[i] = final_obs.then_some(y);
        for (name, reached) in [("L2", second), ("A2", second), ("Y", final_obs)] {
            c.original_missingness.get_mut(name).unwrap()[i] = if reached {
                Missingness::Recorded
            } else {
                Missingness::AfterDropout
            };
        }
    }
    for (name, values) in [("W2", w2), ("W3", w3)] {
        c.covariates.insert(
            name.into(),
            Covariate {
                available: Stage::First,
                values,
            },
        );
        c.original_missingness.insert(
            name.into(),
            vec![Missingness::Recorded; c.participant_id.len()],
        );
        for history in &mut c.history_map {
            history.push(name.into());
        }
    }

    let forest = Algorithm::Forest(ForestConfig {
        n_trees: 9,
        max_depth: 2,
        min_node_size: 6,
        max_bins: 8,
        ..Default::default()
    });
    let boost = Algorithm::HistGbm(HistGbmConfig {
        n_rounds: 4,
        max_depth: 2,
        max_bins: 8,
        ..Default::default()
    });
    input.config.exposure = [Algorithm::Mean, Algorithm::ProportionalOdds, forest, boost]
        .map(candidate)
        .into();
    input.config.observation = [Algorithm::Mean, Algorithm::Logistic, forest, boost]
        .map(candidate)
        .into();
    input.config.terminal = input.config.observation.clone();
    input
        .config
        .terminal
        .push(candidate(Algorithm::Xbart(XbartConfig {
            n_trees: 3,
            n_sweeps: 2,
            burn_in: 1,
            max_depth: 2,
            max_bins: 8,
            ..Default::default()
        })));
    input.config.stage_one = vec![candidate(Algorithm::Ridge)];
    input.config.combiner = combiner;
    input.config.outer_folds = 2;
    input.config.max_threads = threads;
    input
}

#[test]
fn seven_class_exposure_trees_stack_and_resume_with_binary_risk_ratios() {
    use std::{fs, time::SystemTime};

    for combiner in [Combiner::Simplex, Combiner::NormalisedNnls] {
        let serial = seven_class_rr_input(1, combiner).run().unwrap();
        let rr = serial.risk_ratio.as_ref().unwrap();
        let ratio = rr.ratio.unwrap();
        let [lo, hi] = rr.confidence_interval.unwrap();
        assert!(lo > 0.0 && lo <= ratio && ratio <= hi && hi.is_finite());
        assert!((ratio - serial.shift.point / serial.natural.point).abs() < 1e-12);
        for role in ["/g1", "/g2", "/q1", "/q2", "/m2"] {
            let records: Vec<_> = serial
                .learning
                .iter()
                .filter(|r| r.task.ends_with(role))
                .collect();
            assert!(!records.is_empty(), "{role}");
            for r in records {
                for c in &r.candidates {
                    assert!(c.failure.is_none(), "{} {:?}", r.task, c.failure);
                    assert!(c.validation_loss.unwrap().is_finite());
                    assert!(c.fits.iter().all(|f| f.coefficient_digest.len() == 64));
                }
                if role.starts_with("/g") {
                    for c in &r.candidates[2..] {
                        assert!(!c.validation_predictions.is_empty());
                        for row in c.validation_predictions.values() {
                            assert_eq!(row.len(), 7);
                            assert_eq!(row.iter().sum::<f64>(), 1.0);
                        }
                    }
                }
            }
        }
        let expected = serde_json::to_vec(&serial).unwrap();
        let dir = common::Directory::create();
        let options = dir.options();
        let parallel = seven_class_rr_input(8, combiner)
            .run_with_options(&options)
            .unwrap();
        assert!(serde_json::to_vec(&parallel).unwrap() == expected);

        // Keep one fold's shared laws and force the other fold to refit them.
        let kept = dir.0.join("shared_fold_0.json");
        fs::File::options()
            .write(true)
            .open(&kept)
            .unwrap()
            .set_modified(SystemTime::UNIX_EPOCH)
            .unwrap();
        let missing = dir.0.join("shared_fold_1.json");
        let original = fs::read(&missing).unwrap();
        fs::remove_file(&missing).unwrap();
        let resumed = seven_class_rr_input(1, combiner)
            .run_with_options(&options)
            .unwrap();
        assert!(serde_json::to_vec(&resumed).unwrap() == expected);
        assert!(fs::read(&missing).unwrap() == original);
        assert_eq!(
            fs::metadata(kept).unwrap().modified().unwrap(),
            SystemTime::UNIX_EPOCH
        );
    }
}

#[test]
fn v1_tagged_identity_occasion_skips_and_degraded_exposure_law_surfaces() {
    let make_tagged = |skip| {
        let mut x = population(false);
        x.config.trim = Trim::try_from(0.99).unwrap();
        x.natural = serde_json::from_value(
            serde_json::json!({"kind": "deterministic_map", "images": [0, 1]}),
        )
        .unwrap();
        x.shift = serde_json::from_value(
            serde_json::json!({"kind": "deterministic_map", "by_occasion": [[0, 1], [1, 1]]}),
        )
        .unwrap();
        x.config.skip_identity_exposure_laws = skip;
        x
    };
    let skipped = make_tagged(true).run().unwrap();
    assert!(skipped.shift_factors.support[0].skipped_identity_exposure_law);
    assert!(!skipped.shift_factors.support[1].skipped_identity_exposure_law);
    assert!(skipped.learning.iter().all(|r| !r.task.ends_with("/g1")));
    let unskipped = make_tagged(false).run().unwrap();
    assert_eq!(skipped.natural.point, unskipped.natural.point);
    assert_eq!(skipped.shift.point, unskipped.shift.point);
    assert_eq!(skipped.contrast.point, unskipped.contrast.point);

    // Trigger exposure candidate failure collapse to mean on an unskipped wave in schema v1.
    let make_degraded = |fail| {
        let mut degraded = population(false);
        degraded.natural = PolicyImages::Shared(vec![0, 1]);
        degraded.shift = PolicyImages::ByOccasion([vec![0, 1], vec![1, 1]]);
        degraded.config.skip_identity_exposure_laws = true;
        degraded.config.fail_on_degraded_exposure_law = fail;
        let mut stalled_po = candidate(Algorithm::ProportionalOdds);
        stalled_po.controls.penalty = 1e-12;
        stalled_po.controls.max_iterations = 1;
        stalled_po.controls.tolerance = 1e-300;
        degraded.config.exposure = vec![candidate(Algorithm::Mean), stalled_po];
        degraded
    };
    let report = make_degraded(false).run().unwrap();
    assert!(!report.degraded_exposure_laws.is_empty());
    assert!(report.degraded_exposure_laws.iter().all(|d| {
        d.failed_candidates == vec!["1/proportional_odds".to_owned()]
            && d.surviving_candidates == vec!["0/mean".to_owned()]
    }));
    let bytes = serde_json::to_vec(&report).unwrap();
    let summary = margot_engine::report_export::summary(&bytes).unwrap();
    let mut text = Vec::new();
    margot_engine::report_export::write_text(&mut text, &summary).unwrap();
    assert!(String::from_utf8(text)
        .unwrap()
        .contains("exposure law(s) degraded to mean-only after candidate failure"));

    assert!(matches!(
        make_degraded(true).run(),
        Err(margot_engine::EngineError::DegradedExposureLaw { ref tasks, ref records })
            if !tasks.is_empty()
                && records.len() == tasks.len()
                && records.iter().all(|d| {
                    d.failed_candidates == vec!["1/proportional_odds".to_owned()]
                        && !d.failure_reasons.is_empty()
                        && d.surviving_candidates == vec!["0/mean".to_owned()]
                })
    ));
}

#[test]
fn absent_non_destination_level_fits_active_classes_without_degrading() {
    let make_input = |shift_wave2: Vec<i32>| {
        let mut x = population(false);
        x.cohort.exposure_domain = vec![0, 1, 2];
        x.natural = serde_json::from_value(
            serde_json::json!({"kind": "deterministic_map", "images": [0, 1, 2]}),
        )
        .unwrap();
        x.shift = serde_json::from_value(
            serde_json::json!({"kind": "deterministic_map", "by_occasion": [[0, 1, 2], shift_wave2]}),
        )
        .unwrap();
        x.config.skip_identity_exposure_laws = true;
        x.config.fail_on_degraded_exposure_law = true;
        x.config.exposure = vec![
            candidate(Algorithm::Mean),
            candidate(Algorithm::ProportionalOdds),
            candidate(Algorithm::Multinomial),
            candidate(Algorithm::Forest(margot_learners::ForestConfig {
                n_trees: 8,
                min_node_size: 2,
                max_depth: 4,
                max_bins: 16,
                mtry: None,
                sample_fraction: 1.0,
            })),
            candidate(Algorithm::HistGbm(margot_learners::HistGbmConfig {
                n_rounds: 8,
                learning_rate: 0.1,
                max_depth: 3,
                max_bins: 16,
                l2_leaf: 1.0,
                min_child_weight: 0.01,
                min_split_gain: 0.0,
            })),
        ];
        x
    };
    // Level 2 is absent in the data and receives no shifted mass under [0, 1, 1].
    let report = make_input(vec![0, 1, 1]).run().unwrap();
    assert!(report.degraded_exposure_laws.is_empty());

    // A tagged policy that shifts observed mass into the absent level 2 must still fail closed.
    let err = make_input(vec![1, 2, 2]).run().unwrap_err();
    assert!(
        err.to_string().contains("zero fitted mass"),
        "expected zero fitted mass failure, got: {err:?}"
    );
}
