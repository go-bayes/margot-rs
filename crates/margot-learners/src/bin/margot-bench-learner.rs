#![forbid(unsafe_code)]
use margot_learners::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{self, Read, Write},
    process::ExitCode,
    time::Instant,
};

const USAGE:&str = "margot-bench-learner [FILE|-] [--learner mean|ridge|logistic|multinomial|proportional_odds|lasso|elastic_net|forest|hist_gbm|xbart|hal] [--kind real|binary|categorical] [--domain 0,1,2] [--penalty 0.1] [--alpha 0.5] [--standardize true|false] [--forest-config JSON | --hist-gbm-config JSON | --xbart-config JSON | --hal-config JSON] [--random-stream U64]\nJSON: features (rows), response, weights, folds; optional row_ids, cluster_ids, feature_names, learner, response_kind, controls, forest_config, hist_gbm_config, xbart_config, hal_config, random_stream. CSV: response,weight,fold, optional row_id and cluster_id, remaining columns are ordered predictors. Input defaults to stdin. Examples are in fixtures/.";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    features: Vec<Vec<f64>>,
    response: Vec<f64>,
    weights: Vec<f64>,
    folds: Vec<u32>,
    row_ids: Option<Vec<String>>,
    cluster_ids: Option<Vec<String>>,
    feature_names: Option<Vec<String>>,
    learner: Option<String>,
    response_kind: Option<ResponseKind>,
    controls: Option<Controls>,
    alpha: Option<f64>,
    standardize: Option<bool>,
    forest_config: Option<ForestConfig>,
    hist_gbm_config: Option<HistGbmConfig>,
    xbart_config: Option<XbartConfig>,
    hal_config: Option<HalConfig>,
    random_stream: Option<u64>,
}
#[derive(Default)]
struct Args {
    path: Option<String>,
    learner: Option<String>,
    kind: Option<String>,
    domain: Option<Vec<i32>>,
    penalty: Option<f64>,
    alpha: Option<f64>,
    standardize: Option<bool>,
    forest_config: Option<ForestConfig>,
    hist_gbm_config: Option<HistGbmConfig>,
    xbart_config: Option<XbartConfig>,
    hal_config: Option<HalConfig>,
    random_stream: Option<u64>,
}
impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut out = Self::default();
        while let Some(key) = args.next() {
            if key.starts_with("--") {
                let value = args
                    .next()
                    .ok_or_else(|| format!("missing value for {key}"))?;
                match key.as_str() {
                    "--learner" => out.learner = Some(value),
                    "--kind" => out.kind = Some(value),
                    "--domain" => {
                        out.domain = Some(
                            value
                                .split(',')
                                .map(|x| {
                                    x.parse::<i32>()
                                        .map_err(|_| "invalid domain code".to_owned())
                                })
                                .collect::<Result<_, _>>()?,
                        )
                    }
                    "--forest-config" => {
                        out.forest_config = Some(
                            serde_json::from_str(&value)
                                .map_err(|e| format!("invalid forest config: {e}"))?,
                        )
                    }
                    "--xbart-config" => {
                        out.xbart_config = Some(
                            serde_json::from_str(&value)
                                .map_err(|e| format!("invalid XBART config: {e}"))?,
                        );
                    }
                    "--hal-config" => {
                        out.hal_config = Some(
                            serde_json::from_str(&value)
                                .map_err(|e| format!("invalid HAL config: {e}"))?,
                        );
                    }
                    "--hist-gbm-config" => {
                        out.hist_gbm_config = Some(
                            serde_json::from_str(&value)
                                .map_err(|e| format!("invalid hist_gbm config: {e}"))?,
                        )
                    }
                    "--random-stream" => {
                        out.random_stream =
                            Some(value.parse().map_err(|_| "invalid random stream")?)
                    }
                    "--alpha" => out.alpha = Some(value.parse().map_err(|_| "invalid alpha")?),
                    "--standardize" => {
                        out.standardize = Some(value.parse().map_err(|_| "invalid standardize")?)
                    }
                    "--penalty" => {
                        out.penalty = Some(value.parse().map_err(|_| "invalid penalty")?)
                    }
                    _ => return Err(format!("unknown option {key}")),
                }
            } else if out.path.replace(key).is_some() {
                return Err("expected one input path".into());
            }
        }
        Ok(out)
    }
}

// CSV supports quoted fields, doubled quotes, embedded newlines and CRLF records.
fn records(text: &str) -> Result<Vec<Vec<String>>, String> {
    let mut chars = text.chars().peekable();
    let mut records = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut closed = false;
    while let Some(c) = chars.next() {
        if quoted {
            if c == '"' {
                if chars.next_if_eq(&'"').is_some() {
                    field.push('"');
                } else {
                    quoted = false;
                    closed = true;
                }
            } else {
                field.push(c);
            }
            continue;
        }
        if closed && !matches!(c, ',' | '\r' | '\n') {
            return Err("unexpected text after quoted CSV field".into());
        }
        match c {
            '"' if field.is_empty() && !closed => quoted = true,
            '"' => return Err("unexpected quote in CSV field".into()),
            ',' => {
                row.push(std::mem::take(&mut field));
                closed = false;
            }
            '\n' | '\r' => {
                if c == '\r' {
                    let _ = chars.next_if_eq(&'\n');
                }
                row.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut row));
                closed = false;
            }
            _ => field.push(c),
        }
    }
    if quoted {
        return Err("unterminated CSV quote".into());
    }
    if closed || !row.is_empty() || !field.is_empty() {
        row.push(field);
        records.push(row);
    }
    Ok(records)
}
fn csv(text: &str) -> Result<Input, String> {
    let mut records = records(text)?.into_iter();
    let names = records.next().ok_or("empty CSV")?;
    if names.iter().any(String::is_empty)
        || names.iter().collect::<BTreeSet<_>>().len() != names.len()
    {
        return Err("empty or duplicate CSV header".into());
    }
    let index = |key: &str| names.iter().position(|name| name == key);
    let response = index("response").ok_or("missing response")?;
    let weight = index("weight").ok_or("missing weight")?;
    let fold = index("fold").ok_or("missing fold")?;
    let id = index("row_id");
    let cluster = index("cluster_id");
    let predictors: Vec<_> = (0..names.len())
        .filter(|&i| ![response, weight, fold].contains(&i) && Some(i) != id && Some(i) != cluster)
        .collect();
    let mut out = Input {
        features: vec![],
        response: vec![],
        weights: vec![],
        folds: vec![],
        row_ids: id.map(|_| vec![]),
        cluster_ids: cluster.map(|_| vec![]),
        feature_names: Some(predictors.iter().map(|&i| names[i].clone()).collect()),
        learner: None,
        response_kind: None,
        controls: None,
        alpha: None,
        standardize: None,
        forest_config: None,
        hist_gbm_config: None,
        xbart_config: None,
        hal_config: None,
        random_stream: None,
    };
    for row in records {
        if row.len() != names.len() {
            return Err("ragged CSV".into());
        }
        let number = |i: usize| {
            row[i]
                .parse::<f64>()
                .map_err(|_| format!("invalid number in {}", names[i]))
        };
        out.response.push(number(response)?);
        out.weights.push(number(weight)?);
        out.folds.push(
            row[fold]
                .parse()
                .map_err(|_| "fold requires an unsigned integer")?,
        );
        if let (Some(i), Some(ids)) = (id, &mut out.row_ids) {
            ids.push(row[i].clone());
        }
        if let (Some(i), Some(ids)) = (cluster, &mut out.cluster_ids) {
            ids.push(row[i].clone());
        }
        out.features.push(
            predictors
                .iter()
                .map(|&i| number(i))
                .collect::<Result<_, _>>()?,
        );
    }
    Ok(out)
}
#[derive(Serialize)]
struct FoldResult {
    fold: u32,
    training_rows: usize,
    held_out_rows: usize,
    diagnostics: FitDiagnostics,
    coefficients: Vec<f64>,
    prediction_seconds: f64,
}

fn benchmark(input: Input, args: Args) -> Result<Value, Value> {
    let start = Instant::now();
    let n = input.features.len();
    let p = input.features.first().map_or(0, Vec::len);
    let names = input
        .feature_names
        .unwrap_or_else(|| (0..p).map(|j| format!("x{j}")).collect());
    let ids = input
        .row_ids
        .unwrap_or_else(|| (0..n).map(|i| i.to_string()).collect());
    if n == 0
        || names.len() != p
        || input
            .features
            .iter()
            .any(|r| r.len() != p || r.iter().any(|v| !v.is_finite()))
        || ids.len() != n
        || ids.iter().any(String::is_empty)
        || ids.iter().collect::<BTreeSet<_>>().len() != n
        || input.weights.len() != n
        || input.response.len() != n
        || input.folds.len() != n
    {
        return Err(json!("invalid or unaligned benchmark columns"));
    }
    if let Some(clusters) = &input.cluster_ids {
        if clusters.len() != n || clusters.iter().any(String::is_empty) {
            return Err(json!("invalid cluster IDs"));
        }
        let mut assigned = BTreeMap::new();
        for (id, &fold) in clusters.iter().zip(&input.folds) {
            if assigned.insert(id, fold).is_some_and(|old| old != fold) {
                return Err(json!("cluster crosses fold boundary"));
            }
        }
    }
    let learner = args
        .learner
        .or(input.learner)
        .ok_or(json!("specify learner"))?;
    let alpha = args
        .alpha
        .or(input.alpha)
        .unwrap_or(if learner == "lasso" { 1.0 } else { 0.5 });
    if learner == "lasso" && alpha != 1.0 {
        return Err(json!("lasso requires alpha = 1"));
    }
    let standardize = args.standardize.or(input.standardize).unwrap_or(false);
    let elastic = WeightedElasticNetLearner { alpha, standardize };
    let forest_config = args.forest_config.or(input.forest_config);
    let hist_gbm_config = args.hist_gbm_config.or(input.hist_gbm_config);
    let xbart_config = args.xbart_config.or(input.xbart_config);
    let hal_config = args.hal_config.or(input.hal_config);
    if (xbart_config.is_some() && learner != "xbart")
        || (forest_config.is_some() && learner != "forest")
        || (hist_gbm_config.is_some() && learner != "hist_gbm")
        || (hal_config.is_some() && learner != "hal")
    {
        return Err(json!("learner config must match the selected learner"));
    }
    let forest = WeightedForestLearner {
        config: forest_config.unwrap_or_default(),
    };
    let gbm = WeightedHistGbmLearner {
        config: hist_gbm_config.unwrap_or_default(),
    };
    let xbart = WeightedXbartLearner {
        config: xbart_config.unwrap_or_default(),
    };
    let hal = WeightedHalLearner {
        config: hal_config.unwrap_or_default(),
    };
    let stream = args.random_stream.or(input.random_stream).unwrap_or(0);
    let solver: &dyn Learner = match learner.as_str() {
        "forest" => &forest,
        "xbart" => &xbart,
        "hist_gbm" => &gbm,
        "hal" => &hal,
        "mean" => &WeightedMeanLearner,
        "ridge" => &WeightedRidgeLearner,
        "logistic" => &WeightedLogisticRidgeLearner,
        "proportional_odds" => &WeightedProportionalOddsLearner,
        "lasso" | "elastic_net" => &elastic,
        "multinomial" => &WeightedMultinomialRidgeLearner,
        _ => return Err(json!("unknown learner")),
    };
    let kind = match (args.kind.as_deref(), args.domain, input.response_kind) {
        (Some("real"), None, _) => ResponseKind::Real,
        (Some("binary"), None, _) => ResponseKind::Binary,
        (Some("categorical") | None, Some(domain), _) => ResponseKind::Categorical(domain),
        (Some("categorical"), None, Some(kind @ ResponseKind::Categorical(_))) => kind,
        (None, None, Some(kind)) => kind,
        (None, None, None) if learner == "logistic" => ResponseKind::Binary,
        (None, None, None)
            if matches!(
                learner.as_str(),
                "ridge" | "lasso" | "elastic_net" | "forest" | "hist_gbm" | "xbart" | "hal"
            ) =>
        {
            ResponseKind::Real
        }
        _ => return Err(json!("specify response kind and categorical domain")),
    };
    let mut controls = input.controls.unwrap_or_default();
    if let Some(penalty) = args.penalty {
        controls.penalty = penalty;
    }
    if let Some(stdz) = args.standardize.or(input.standardize) {
        controls.standardize = stdz;
    }
    let folds: BTreeSet<_> = input.folds.iter().copied().collect();
    if folds.len() < 2 {
        return Err(json!("at least two realised folds required"));
    }
    let mut predictions = vec![Vec::new(); n];
    let mut reports = Vec::new();
    let design = |indices: &[usize]| {
        DesignMatrix::new(
            indices.iter().map(|&i| ids[i].clone()).collect(),
            names.clone(),
            indices
                .iter()
                .flat_map(|&i| input.features[i].iter().copied())
                .collect(),
        )
        .map_err(|e| json!(e))
    };
    for fold in folds {
        let (validation, training): (Vec<_>, Vec<_>) =
            (0..n).partition(|&i| input.folds[i] == fold);
        let train = design(&training)?;
        let valid = design(&validation)?;
        let y: Vec<_> = training.iter().map(|&i| input.response[i]).collect();
        let w: Vec<_> = training.iter().map(|&i| input.weights[i]).collect();
        let task = format!("outer/{fold}/{learner}");
        let request = FitRequest::unchecked_for_benchmark(&task, &kind, &train, &y, &w)
            .with_controls(controls)
            .with_random_stream(stream);
        let model = solver
            .fit(request)
            .map_err(|e| json!({"fold":fold,"fit_error":e}))?;
        let prediction_start = Instant::now();
        let result = model
            .predict(PredictRequest { features: &valid })
            .map_err(|e| json!({"fold":fold,"prediction_error":e}))?;
        let prediction_seconds = prediction_start.elapsed().as_secs_f64();
        for (&i, value) in validation.iter().zip(result.values) {
            predictions[i] = value;
        }
        let coefficients = model.coefficients().to_vec();
        reports.push(FoldResult {
            fold,
            training_rows: training.len(),
            held_out_rows: validation.len(),
            diagnostics: model.diagnostics,
            coefficients,
            prediction_seconds,
        });
    }
    Ok(
        json!({"status":"ok","learner":learner,"response_kind":kind,"row_ids":ids,"feature_names":names,"folds":input.folds,
        "held_out_predictions":predictions,"fold_results":reports,"elastic_net_controls":matches!(learner.as_str(),"lasso"|"elastic_net").then_some(json!({"alpha":alpha,"standardize":standardize})),"wall_seconds":start.elapsed().as_secs_f64()}),
    )
}
fn run() -> Result<Value, Value> {
    let args = Args::parse(env::args().skip(1)).map_err(|e| json!(e))?;
    let text = match args.path.as_deref() {
        None | Some("-") => {
            let mut s = String::new();
            io::stdin()
                .lock()
                .read_to_string(&mut s)
                .map_err(|e| json!(e.to_string()))?;
            s
        }
        Some(path) => fs::read_to_string(path).map_err(|e| json!(e.to_string()))?,
    };
    let input = if text.trim_start().starts_with('{') {
        serde_json::from_str(&text).map_err(|e| json!(e.to_string()))?
    } else {
        csv(&text).map_err(|e| json!(e))?
    };
    benchmark(input, args)
}
fn main() -> ExitCode {
    if env::args()
        .nth(1)
        .is_some_and(|s| s == "--help" || s == "-h")
    {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let (value, code) = match run() {
        Ok(v) => (v, ExitCode::SUCCESS),
        Err(e) => (json!({"status":"failed","error":e}), ExitCode::from(2)),
    };
    let mut stdout = io::stdout().lock();
    if serde_json::to_writer(&mut stdout, &value).is_err() || writeln!(stdout).is_err() {
        return ExitCode::FAILURE;
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_csv_and_invalid_records() {
        let data =
            csv("row_id,response,weight,fold,\"visit, score\"\r\n\"a\"\"b\",1,2,0,3\r\n").unwrap();
        assert_eq!(data.row_ids.unwrap(), ["a\"b"]);
        assert_eq!(data.feature_names.unwrap(), ["visit, score"]);
        assert_eq!(data.features, [vec![3.0]]);
        assert!(csv("response,weight,fold\n3,2\n").is_err());
        assert!(records("\"unfinished field").is_err());
    }
}
