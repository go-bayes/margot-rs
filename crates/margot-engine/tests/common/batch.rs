use margot_engine::{BatchRunInput, RunInput};
use serde_json::{json, Value};

const FIXTURE: &str = include_str!("../../../../fixtures/lmtp-two-wave-synthetic.json");

/// Start from standalone requests, then transpose their shared and endpoint fields into a batch.
pub fn inputs() -> (BatchRunInput, Vec<RunInput>) {
    inputs_with_binary_dropout(true)
}

pub fn inputs_with_binary_dropout(drop_binary: bool) -> (BatchRunInput, Vec<RunInput>) {
    let mut base: Value = serde_json::from_str(FIXTURE).unwrap();
    // Sixteen independent units leave enough training units for nested penalty selection.
    let c = &mut base["cohort"];
    for field in ["participant_id", "cluster_id"] {
        let ids = c[field].as_array_mut().unwrap();
        let second: Vec<_> = ids
            .iter()
            .map(|id| json!(format!("rep-{}", id.as_str().unwrap())))
            .collect();
        ids.extend(second);
    }
    fn repeat(column: &mut Value) {
        let rows = column.as_array_mut().unwrap();
        rows.extend_from_within(..);
    }
    for field in ["baseline_population_weight", "outcome"] {
        repeat(&mut c[field]);
    }
    for field in ["exposure", "observation_masks", "observation_reason"] {
        for column in c[field].as_array_mut().unwrap() {
            repeat(column);
        }
    }
    for column in c["covariates"].as_object_mut().unwrap().values_mut() {
        repeat(&mut column["values"]);
    }
    for column in c["original_missingness"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        repeat(column);
    }
    let mean = json!([{"algorithm": "mean"}]);
    let forest = json!({"algorithm": {"forest": {"n_trees": 8, "min_node_size": 4}}});
    base["config"]["exposure"] = json!([{"algorithm": "mean"}, {"algorithm": "proportional_odds"}]);
    base["config"]["observation"] = json!([{"algorithm": "mean"}, {"algorithm": {"forest": {"n_trees": 8, "min_node_size": 64}}}]);
    base["config"]["terminal"] = json!([forest]);
    base["config"]["stage_one"] = mean.clone();
    base["config"]["profile"] = json!("pooled_quantile99");
    base["config"]["inference"] = json!("point_allowed");
    base["config"]["record_timings"] = json!(false);
    let y = base["cohort"]["outcome"].as_array().unwrap();
    let observed: Vec<_> = y.iter().filter_map(Value::as_f64).collect();
    let centre = observed.iter().sum::<f64>() / observed.len() as f64;
    let sd = (observed.iter().map(|v| (v - centre).powi(2)).sum::<f64>()
        / (observed.len() - 1) as f64)
        .sqrt();
    let mut shared = base["cohort"].clone();
    let fields = shared.as_object_mut().unwrap();
    fields.remove("outcome");
    let masks = fields.remove("observation_masks").unwrap();
    let reasons = fields.remove("observation_reason").unwrap();
    shared["r1_mask"] = masks[0].clone();
    shared["r2_mask"] = masks[1].clone();
    shared["r2_observation_reason"] = reasons[0].clone();
    shared["original_missingness"]
        .as_object_mut()
        .unwrap()
        .remove("Y");

    let mut endpoints = Vec::new();
    let mut runs = Vec::new();
    for name in ["zscore_continuous", "binary_rr", "zscore_extra_dropout"] {
        let binary = name == "binary_rr";
        let mut run = base.clone();
        let kind = if binary { "binary" } else { "continuous" };
        run["config"]["outcome_kind"] = json!(kind);
        run["config"]["request_risk_ratio"] = json!(binary);
        let c = &mut run["cohort"];
        for (i, original) in y.iter().enumerate() {
            let Some(value) = original.as_f64() else {
                continue;
            };
            if (binary && drop_binary && i % 16 == 3)
                || (name == "zscore_extra_dropout" && i % 16 == 2)
            {
                c["observation_masks"][2][i] = json!(false);
                c["outcome"][i] = Value::Null;
                c["observation_reason"][1][i] = json!("item_missing");
                c["original_missingness"]["Y"][i] = json!("item_missing");
            } else {
                c["outcome"][i] = if binary {
                    json!(u8::from(value >= 3.0))
                } else {
                    json!((value - centre) / sd)
                };
            }
        }
        let mut endpoint = json!({
            "name": name, "outcome_kind": kind, "request_risk_ratio": binary,
            "outcome": c["outcome"], "outcome_original_missingness": c["original_missingness"]["Y"],
            "r3_mask": c["observation_masks"][2], "r3_observation_reason": c["observation_reason"][1],
        });
        if binary {
            // Distinct R3 library, retaining the common R2 learner; stage one always fits a real response.
            for (role, library) in [
                ("observation_r3", mean.clone()),
                ("terminal", mean.clone()),
                ("stage_one", json!([forest])),
            ] {
                run["config"][role] = library.clone();
                endpoint[role] = library;
            }
        }
        endpoints.push(endpoint);
        runs.push(serde_json::from_value(run).unwrap());
    }
    let input = json!({
        "schema_version": 1, "shared": shared, "config": base["config"],
        "natural": base["natural"], "shift": base["shift"], "outcomes": endpoints,
    });
    (serde_json::from_value(input).unwrap(), runs)
}

/// Transpose three independent standalone requests. Within each unit the outcomes
/// have different final masks, including a reached row observed for just one endpoint.
pub fn three_wave() -> (
    margot_engine::MultiWaveBatchRunInput,
    Vec<margot_engine::MultiWaveRunInput>,
) {
    use margot_data::{Missingness, ObservationReason};
    let mut outcomes = Vec::new();
    let mut singles = Vec::new();
    for (j, name) in ["zscore_continuous", "binary_rr", "zscore_extra_dropout"]
        .iter()
        .enumerate()
    {
        let mut run = super::multi_wave::input_atoms(3, j == 1, 16, &[0, 1, 6, 7]);
        run.config.fitting.request_risk_ratio = j == 1;
        let c = &mut run.cohort;
        let values: Vec<_> = c.outcome.iter().flatten().copied().collect();
        let centre = values.iter().sum::<f64>() / values.len() as f64;
        let sd = (values.iter().map(|y| (y - centre).powi(2)).sum::<f64>()
            / (values.len() - 1) as f64)
            .sqrt();
        for (i, y) in c.outcome.iter_mut().enumerate() {
            let Some(value) = *y else {
                continue;
            };
            if (j == 1 && i % 16 == 3) || (j == 2 && i % 16 == 7) {
                *y = None;
                c.observation_masks[3][i] = false;
                c.observation_reason[2][i] = ObservationReason::ItemMissing;
                c.original_missingness.get_mut("Y").unwrap()[i] = Missingness::ItemMissing;
            } else if j != 1 {
                *y = Some((value - centre) / sd);
            }
        }
        let mut spec = json!({
            "name":name, "outcome_kind":run.config.fitting.outcome_kind, "request_risk_ratio": j == 1,
            "final_mask":c.observation_masks[3], "final_observation_reason":c.observation_reason[2],
            "outcome":c.outcome, "outcome_original_missingness":c.original_missingness["Y"]
        });
        if j == 2 {
            for (role, algorithm) in [
                ("observation_final", "logistic"),
                ("terminal", "ridge"),
                ("stage_one", "ridge"),
            ] {
                let library = json!([{"algorithm":algorithm}, {"algorithm":"mean"}]);
                spec[role] = library.clone();
                let library = serde_json::from_value(library).unwrap();
                match role {
                    "observation_final" => run.config.fitting.observation_r3 = Some(library),
                    "terminal" => run.config.fitting.terminal = library,
                    _ => run.config.fitting.stage_one = library,
                }
            }
        }
        outcomes.push(spec);
        singles.push(run);
    }
    let mut batch = serde_json::to_value(&singles[0]).unwrap();
    let mut shared = batch.as_object_mut().unwrap().remove("cohort").unwrap();
    shared["observation_masks"].as_array_mut().unwrap().pop();
    shared["observation_reason"].as_array_mut().unwrap().pop();
    shared.as_object_mut().unwrap().remove("outcome");
    shared["original_missingness"]
        .as_object_mut()
        .unwrap()
        .remove("Y");
    batch["shared"] = shared;
    batch["outcomes"] = Value::Array(outcomes);
    (serde_json::from_value(batch).unwrap(), singles)
}
