use margot_data::{Missingness, MultiWaveCohortColumns, MultiWaveCovariate, ObservationReason};
use margot_engine::{MultiWavePolicyImages, MultiWaveRunConfig, MultiWaveRunInput};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const FIXTURE: &str = include_str!("../../../../fixtures/lmtp-two-wave-synthetic.json");

pub fn input(waves: usize, binary: bool, clusters: usize) -> MultiWaveRunInput {
    input_atoms(
        waves,
        binary,
        clusters,
        &(0..(1 << waves)).collect::<Vec<_>>(),
    )
}

pub fn input_atoms(
    waves: usize,
    binary: bool,
    clusters: usize,
    atoms: &[i32],
) -> MultiWaveRunInput {
    // Every independent unit contains the same exposure combinations crossed with
    // dropout after 0 through T transitions. Cluster weights vary between 1 and 2.
    let mut c = MultiWaveCohortColumns {
        participant_id: Vec::new(),
        cluster_id: Some(Vec::new()),
        baseline_population_weight: Vec::new(),
        exposure_domain: vec![0, 1],
        exposure: vec![Vec::new(); waves],
        exposure_continuous: None,
        covariates: BTreeMap::new(),
        history_map: Vec::new(),
        weight_dependencies: vec!["W".into()],
        observation_masks: vec![Vec::new(); waves + 1],
        original_missingness: BTreeMap::new(),
        observation_reason: vec![Vec::new(); waves],
        outcome: Vec::new(),
    };
    let mut history = vec!["W".to_string()];
    let mut w = Vec::new();
    let mut late = Vec::new();
    for t in 0..waves {
        if t > 0 {
            history.push(format!("A{t}"));
        }
        if t == 2 {
            history.push("L3".to_string());
        }
        c.history_map.push(history.clone());
    }
    for unit in 0..clusters {
        for &atom in atoms {
            for d in 0..=waves {
                let id = format!("p{unit}-{atom}-{d}");
                c.participant_id.push(id);
                c.cluster_id.as_mut().unwrap().push(format!("u{unit}"));
                let weight = (1 + unit % 2) as f64;
                c.baseline_population_weight.push(weight);
                w.push(Some(weight));
                late.push((d >= 2).then_some((unit % 3) as f64));
                let mut sum = 0;
                let mut last = 0;
                for t in 0..waves {
                    last = (atom >> t) & 1;
                    sum += last;
                    c.exposure[t].push((t <= d).then_some(last));
                    c.observation_masks[t].push(t <= d);
                    c.observation_reason[t].push(if t > d {
                        ObservationReason::NotReached
                    } else if t == d {
                        ObservationReason::Lost
                    } else {
                        ObservationReason::Observed
                    });
                }
                c.observation_masks[waves].push(d == waves);
                c.outcome.push((d == waves).then_some(if binary {
                    f64::from(last)
                } else {
                    1. + f64::from(sum)
                }));
            }
        }
    }
    let missing = |mask: &[bool]| {
        mask.iter()
            .map(|&r| {
                if r {
                    Missingness::Recorded
                } else {
                    Missingness::AfterDropout
                }
            })
            .collect::<Vec<_>>()
    };
    for t in 0..waves {
        c.original_missingness
            .insert(format!("A{}", t + 1), missing(&c.observation_masks[t]));
    }
    c.original_missingness
        .insert("Y".into(), missing(&c.observation_masks[waves]));
    c.original_missingness
        .insert("W".into(), missing(&c.observation_masks[0]));
    c.covariates.insert(
        "W".into(),
        MultiWaveCovariate {
            available_occasion: 1,
            values: w,
        },
    );
    if waves >= 3 {
        c.original_missingness
            .insert("L3".into(), missing(&c.observation_masks[2]));
        c.covariates.insert(
            "L3".into(),
            MultiWaveCovariate {
                available_occasion: 3,
                values: late,
            },
        );
    }
    let mut cfg = serde_json::from_str::<Value>(FIXTURE).unwrap()["config"].clone();
    for field in ["exposure", "observation", "terminal", "stage_one"] {
        cfg[field] = json!([{"algorithm":"mean"}]);
    }
    cfg["outer_folds"] = json!(2);
    cfg["inner_folds"] = json!(2);
    cfg["record_timings"] = json!(false);
    cfg["outcome_kind"] = json!(if binary { "binary" } else { "continuous" });
    MultiWaveRunInput {
        schema_version: 2,
        cohort: c,
        config: serde_json::from_value::<MultiWaveRunConfig>(cfg).unwrap(),
        natural: MultiWavePolicyImages::Shared(vec![0, 1]),
        shift: MultiWavePolicyImages::Shared(vec![1, 1]),
    }
}
