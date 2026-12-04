//! A probability forest minimises Brier impurity at each split. Boosting takes a
//! regularised Newton step within each leaf. Both retain the training weight scale
//! throughout a tree, including when comparing the Hessian to a child threshold.
mod arena;
mod categorical;
mod link;
mod xbart;
use self::arena::{
    FlatTree, Growth, HistogramBinner, ProbabilityTree, SplitMix64, Totals, TreeBuilder,
    TreeScratch,
};
use super::{admit_workspace, missing_classes, validate_request, Classes, Weights};
use crate::{
    Failure, FitDiagnostics, FitError, FitOutcome, FitRequest, FittedModel, Learner, ModelForm,
    ResponseKind,
};
pub use arena::BinnedFeatures;
use serde::{Deserialize, Serialize};
use std::time::Instant;
pub use xbart::{WeightedXbartLearner, XbartConfig};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ForestConfig {
    pub n_trees: usize,
    pub mtry: Option<usize>,
    /// Minimum number of draws in each child, counting repeated draws of one row.
    pub min_node_size: usize,
    /// Maximum number of splits on a root-to-leaf path (1 to 64).
    pub max_depth: usize,
    pub max_bins: usize,
    /// Draw ceil(fraction * positive rows) uniformly with replacement.
    pub sample_fraction: f64,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            mtry: None,
            min_node_size: 5,
            max_depth: 12,
            max_bins: 64,
            sample_fraction: 1.0,
        }
    }
}

impl ForestConfig {
    pub fn validate(&self, p: usize) -> Result<(), Failure> {
        if self.n_trees == 0
            || self.min_node_size == 0
            || !(1..=64).contains(&self.max_depth)
            || !(2..=256).contains(&self.max_bins)
            || self.mtry.is_some_and(|m| m == 0 || m > p)
            || !(self.sample_fraction > 0.0 && self.sample_fraction <= 1.0)
        {
            return Err(Failure::InvalidControls);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HistGbmConfig {
    pub n_rounds: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub max_bins: usize,
    /// Fraction of this round's root Hessian used as the leaf penalty.
    pub l2_leaf: f64,
    /// Minimum child Hessian as a fraction of this round's root Hessian.
    pub min_child_weight: f64,
    pub min_split_gain: f64,
}

impl Default for HistGbmConfig {
    fn default() -> Self {
        Self {
            n_rounds: 100,
            learning_rate: 0.05,
            max_depth: 4,
            max_bins: 64,
            l2_leaf: 1e-2,
            min_child_weight: 1e-3,
            min_split_gain: 0.0,
        }
    }
}

impl HistGbmConfig {
    pub fn validate(&self) -> Result<(), Failure> {
        if self.n_rounds == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.learning_rate > 1.0
            || !(1..=12).contains(&self.max_depth)
            || !(2..=256).contains(&self.max_bins)
            || [self.l2_leaf, self.min_child_weight, self.min_split_gain]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Failure::InvalidControls);
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct WeightedForestLearner {
    pub config: ForestConfig,
}
#[derive(Default)]
pub struct WeightedHistGbmLearner {
    pub config: HistGbmConfig,
}

impl Learner for WeightedForestLearner {
    fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::Forest(self.config), None)
    }
}

impl WeightedForestLearner {
    pub fn fit_binned(&self, r: FitRequest<'_>, binned: &BinnedFeatures<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::Forest(self.config), Some(binned))
    }
}

impl Learner for WeightedHistGbmLearner {
    fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::HistGbm(self.config), None)
    }
}

impl WeightedHistGbmLearner {
    pub fn fit_binned(&self, r: FitRequest<'_>, binned: &BinnedFeatures<'_>) -> FitOutcome {
        fit_tree(r, TreeSettings::HistGbm(self.config), Some(binned))
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeSettings {
    Forest(ForestConfig),
    HistGbm(HistGbmConfig),
    Xbart(XbartConfig),
}

/// For histogram boosting, `FitDiagnostics::iterations` counts boosting rounds.
/// Each categorical softmax round fits one tree per class. Its diagonal Hessian
/// approximation, `2 * p * (1 - p)`, has a floor of `1e-12` before case weighting.
#[derive(Clone, Debug, Serialize)]
pub struct TreeDiagnostics {
    pub settings: TreeSettings,
    pub sampling: &'static str,
    pub split_loss: &'static str,
    pub rows_per_tree: usize,
    pub resolved_mtry: usize,
    pub thresholds_per_feature: Vec<usize>,
    pub binned_bytes: usize,
    pub total_nodes: usize,
}

#[derive(Debug, Copy, Clone, Serialize)]
struct LearningRate(f64);

impl LearningRate {
    fn increment(self, leaf: f64) -> f64 {
        self.0 * leaf
    }
}

#[derive(Debug, Serialize)]
enum Aggregation {
    Average,
    Posterior {
        centre: f64,
        scale: f64,
        sweeps: usize,
        // The fitted parameters already encode sweep width in the tree count.
        #[serde(skip)]
        n_trees: usize,
        logistic: bool,
    },
    Boost {
        initial: f64,
        rate: LearningRate,
        logistic: bool,
    },
}
impl Aggregation {
    fn initial(&self) -> f64 {
        match self {
            Self::Average | Self::Posterior { .. } => 0.0,
            Self::Boost { initial, .. } => *initial,
        }
    }
    fn increment(&self, leaf: f64) -> f64 {
        match self {
            Self::Average | Self::Posterior { .. } => leaf,
            Self::Boost { rate, .. } => rate.increment(leaf),
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct TreeEnsemble {
    aggregation: Aggregation,
    trees: Vec<FlatTree>,
}
impl TreeEnsemble {
    pub(crate) fn predict(&self, x: &[f64]) -> Result<f64, Failure> {
        let sum_trees = || -> Result<f64, Failure> {
            self.trees
                .iter()
                .try_fold(self.aggregation.initial(), |sum, tree| {
                    Ok(sum + self.aggregation.increment(tree.predict(x)?))
                })
        };
        let prediction = match self.aggregation {
            Aggregation::Posterior {
                centre,
                scale,
                sweeps,
                n_trees,
                logistic,
            } => {
                // A constant real response retains zero trees per sweep.
                if sweeps == 0
                    || sweeps.checked_mul(n_trees) != Some(self.trees.len())
                    || (n_trees == 0 && (logistic || scale != 0.0))
                {
                    return Err(Failure::NumericalFailure);
                }
                if logistic {
                    let mut probability_sum = 0.0;
                    for sweep in self.trees.chunks_exact(n_trees) {
                        let mut logit = centre;
                        for tree in sweep {
                            logit += tree.predict(x)?;
                        }
                        probability_sum += link::probabilities(logit).0;
                    }
                    probability_sum / sweeps as f64
                } else {
                    centre + scale * (sum_trees()? / sweeps as f64)
                }
            }
            Aggregation::Average => sum_trees()? / self.trees.len() as f64,
            Aggregation::Boost { logistic, .. } => {
                let score = sum_trees()?;
                super::finite(&[score])?;
                if logistic {
                    link::probabilities(score).0
                } else {
                    score
                }
            }
        };
        super::finite(&[prediction])?;
        Ok(prediction)
    }
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum TreeModel {
    Scalar(TreeEnsemble),
    Categorical(categorical::CategoricalModel),
}

impl TreeModel {
    pub(crate) fn predict_into(
        &self,
        x: &[f64],
        scratch: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Failure> {
        match self {
            Self::Scalar(model) => {
                out.clear();
                out.push(model.predict(x)?);
                Ok(())
            }
            Self::Categorical(model) => model.predict_into(x, scratch, out),
        }
    }
}

fn training_rows(
    r: &FitRequest<'_>,
    binary: bool,
) -> Result<(Weights, Classes, Vec<usize>), Failure> {
    let weights = Weights::new(r.case_weights, r.features.rows())?;
    let classes = Classes::new(r, &weights)?;
    if binary && classes.counts.contains(&0) {
        return Err(Failure::OneClassBinary {
            observed: u8::from(classes.counts[0] > 0),
        });
    }
    if matches!(r.response_kind, ResponseKind::Categorical(_)) {
        let missing = missing_classes(&classes.domain, &classes.counts);
        if !missing.is_empty() {
            return Err(classes.missing_error(missing));
        }
    }
    let positive: Vec<_> = weights
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.0).then_some(i))
        .collect();
    Ok((weights, classes, positive))
}

fn fit_tree(
    r: FitRequest<'_>,
    settings: TreeSettings,
    binned: Option<&BinnedFeatures<'_>>,
) -> FitOutcome {
    fit(r, settings, binned).map_err(|failure| FitError {
        task_identity: r.task_identity.into(),
        failure,
    })
}

// training_rows returns the positive indices in ascending order.
fn covers_positive_once(rows: &[usize], positive: &[usize]) -> bool {
    if rows.len() != positive.len() {
        return false;
    }
    if rows == positive {
        return true;
    }
    let mut ordered = rows.to_vec();
    ordered.sort_unstable();
    ordered == positive
}

fn fit(
    r: FitRequest<'_>,
    settings: TreeSettings,
    binned: Option<&BinnedFeatures<'_>>,
) -> Result<FittedModel, Failure> {
    let start = Instant::now();
    validate_request(&r)?;
    let binary = match r.response_kind {
        ResponseKind::Real => false,
        ResponseKind::Binary => true,
        ResponseKind::Categorical(_) if matches!(settings, TreeSettings::Xbart(_)) => {
            return Err(Failure::UnsupportedResponse)
        }
        ResponseKind::Categorical(_) => false,
    };
    let n = r.features.rows();
    let p = r.features.names().len();
    let n_positive = r.case_weights.iter().filter(|&&w| w > 0.0).count();
    let (growth, count, max_bins, draws, sampling, algorithm) = match settings {
        TreeSettings::Xbart(c) => return xbart::fit(r, c, binary, n_positive, start, binned),
        TreeSettings::Forest(c) => {
            c.validate(p)?;
            let draws = (c.sample_fraction * n_positive as f64).ceil() as usize;
            (
                Growth {
                    depth: c.max_depth,
                    min_size: c.min_node_size,
                    mtry: c.mtry.unwrap_or_else(|| p.isqrt().max(1)),
                    l2: 0.0,
                    min_h: 0.0,
                    min_gain: 0.0,
                    forest: true,
                },
                c.n_trees,
                c.max_bins,
                draws,
                "uniform bootstrap of positive-weight rows with replacement",
                "weighted_histogram_forest_v1",
            )
        }
        TreeSettings::HistGbm(c) => {
            c.validate()?;
            (
                Growth {
                    depth: c.max_depth,
                    min_size: 1,
                    mtry: p,
                    l2: c.l2_leaf,
                    min_h: c.min_child_weight,
                    min_gain: c.min_split_gain,
                    forest: false,
                },
                c.n_rounds,
                c.max_bins,
                n_positive,
                "all positive-weight rows each round",
                "weighted_histogram_gbm_v2",
            )
        }
    };
    let domain = match r.response_kind {
        ResponseKind::Categorical(levels) => Some(levels.as_slice()),
        _ => None,
    };
    let bound = growth.workspace(
        n,
        p,
        max_bins,
        draws,
        count,
        domain.map(|levels| levels.len()),
    );
    let bound = admit_workspace(&r, bound, domain)?;
    let (weights, classes, positive) = training_rows(&r, binary)?;
    let mut local = None;
    let binner = HistogramBinner::for_fit(&r, &positive, max_bins, binned, &mut local)?;
    let training = TreeTraining {
        r: &r,
        weights: &weights,
        classes: &classes,
        positive: &positive,
        binner,
        growth,
        count,
        draws,
    };
    let fitted = match (r.response_kind, settings) {
        (ResponseKind::Categorical(_), TreeSettings::HistGbm(c)) => {
            training.softmax_boost(LearningRate(c.learning_rate))?
        }
        (ResponseKind::Categorical(_), TreeSettings::Forest(_)) => training.probability_forest()?,
        _ => training.scalar(settings, binary)?,
    };
    let loss = fitted.loss;
    let gradient = fitted.gradient;
    super::finite(&[loss, gradient])?;
    let diagnostics = TreeDiagnostics {
        settings,
        sampling,
        resolved_mtry: growth.mtry,
        rows_per_tree: draws,
        split_loss: match (growth.forest, r.response_kind) {
            (true, ResponseKind::Categorical(_)) => {
                "bag-normalised multiclass Brier impurity reduction"
            }
            (true, ResponseKind::Real) => "bag-normalised squared error reduction",
            (true, ResponseKind::Binary) => "bag-normalised Brier impurity reduction",
            (false, _) => {
                "training-normalised Newton gain with L2 leaf penalty and minimum split gain"
            }
        },
        thresholds_per_feature: binner.cuts.iter().map(Vec::len).collect(),
        binned_bytes: n * p,
        total_nodes: fitted.nodes,
    };
    Ok(FittedModel {
        form: ModelForm::Trees(fitted.model),
        coefficients: Vec::new(),
        names: r.features.names.clone(),
        kind: r.response_kind.clone(),
        diagnostics: FitDiagnostics {
            request_source: r.request_source,
            task_identity: r.task_identity.into(),
            algorithm,
            elastic_net: None,
            trees: Some(diagnostics),
            objective_definition: fitted.objective,
            controls: r.controls,
            iterations: count,
            objective: loss,
            // Gradients are with respect to the individual training predictions (logits for log loss).
            // Fixed-round tree growth has no coefficient convergence criterion.
            gradient_inf_norm: gradient,
            relative_gradient_norm: gradient / (1.0 + gradient),
            class_domain: classes.domain,
            class_counts: classes.counts,
            missing_classes: Vec::new(),
            weight_scale: weights.scale,
            scaled_weight_total: weights.scaled_total,
            workspace_bound_bytes: bound,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            random_stream: r.random_stream,
            threads: 1,
        },
    })
}

struct TreeTraining<'a> {
    r: &'a FitRequest<'a>,
    weights: &'a Weights,
    classes: &'a Classes,
    positive: &'a [usize],
    binner: &'a HistogramBinner,
    growth: Growth,
    count: usize,
    draws: usize,
}

struct Trained {
    model: TreeModel,
    nodes: usize,
    objective: &'static str,
    loss: f64,
    gradient: f64,
}

impl TreeTraining<'_> {
    fn bootstrap(&self, rows: &mut Vec<usize>, rng: &mut SplitMix64) {
        rows.clear();
        rows.extend((0..self.draws).map(|_| self.positive[rng.index(self.positive.len())]));
    }

    fn scalar(&self, settings: TreeSettings, binary: bool) -> Result<Trained, Failure> {
        let Self {
            r,
            weights,
            classes,
            positive,
            binner,
            growth,
            count,
            draws,
        } = *self;
        let n = r.features.rows();
        let aggregation = if let TreeSettings::HistGbm(c) = settings {
            Aggregation::Boost {
                initial: if binary {
                    link::log_positive(classes.mass[0]) - link::log_positive(classes.mass[1])
                } else {
                    positive
                        .iter()
                        .map(|&i| weights.values[i] * r.response[i])
                        .sum()
                },
                rate: LearningRate(c.learning_rate),
                logistic: binary,
            }
        } else {
            Aggregation::Average
        };
        let need_scores = !growth.forest || r.compute_training_diagnostics();
        let mut scores = if need_scores {
            vec![aggregation.initial(); n]
        } else {
            Vec::new()
        };
        let mut terms = vec![Totals::default(); n];
        let mut trees = Vec::with_capacity(count);
        let mut tree = FlatTree::with_capacity(growth.max_nodes(draws));
        let mut rows = Vec::with_capacity(draws);
        let mut scratch = TreeScratch::default();
        for t in 0..count {
            r.active()?;
            let mut rng = SplitMix64::for_tree(r.random_stream, t);
            if growth.forest {
                // Sampling is uniform. Case weights act once in the empirical split loss.
                // Multiplicities contribute to the bag's total, which stays fixed in descendants.
                self.bootstrap(&mut rows, &mut rng);
                let mass: f64 = rows.iter().map(|&i| weights.values[i]).sum();
                for &i in &rows {
                    let w = weights.values[i] / mass;
                    terms[i] = Totals::row(-w * r.response[i], w);
                }
            } else {
                rows.clear();
                rows.extend_from_slice(positive);
                for &i in &rows {
                    let w = weights.values[i];
                    let y = r.response[i];
                    terms[i] = if binary {
                        let (p, q) = link::probabilities(scores[i]);
                        Totals::row(w * if y == 1.0 { -q } else { p }, w * p * q)
                    } else {
                        Totals::row(w * (scores[i] - y), w)
                    };
                }
            }
            let round_growth = if growth.forest {
                growth
            } else {
                growth.relative_to_root(rows.iter().map(|&i| terms[i].h).sum())
            };
            let mut builder = TreeBuilder {
                scratch: &mut scratch,
                bins: binner,
                terms: &terms,
                classes: None,
                growth: &round_growth,
                rng: &mut rng,
                request: r,
            };
            if need_scores {
                let increment_score = |i: usize, increment: f64| {
                    scores[i] += increment;
                    if scores[i].is_finite() {
                        Ok(())
                    } else {
                        Err(Failure::NumericalFailure)
                    }
                };
                builder.build_scored(
                    &mut rows,
                    &mut tree,
                    positive,
                    |v| aggregation.increment(v),
                    increment_score,
                )?;
            } else {
                builder.build(&mut rows, &mut tree, |_, _| Ok(()))?;
            }
            trees.push(tree.retain_nodes(t + 1 == count));
        }
        let logistic = binary && !growth.forest;
        let mut loss = 0.0;
        let mut gradient = 0.0_f64;
        if need_scores {
            for &i in positive {
                let w = weights.values[i];
                let y = r.response[i];
                let residual = if logistic {
                    let (p, q) = link::probabilities(scores[i]);
                    if y == 1.0 {
                        -q
                    } else {
                        p
                    }
                } else if growth.forest {
                    scores[i] / count as f64 - y
                } else {
                    scores[i] - y
                };
                loss += if logistic {
                    w * link::log_loss(scores[i], y)
                } else {
                    0.5 * w * residual * residual
                };
                gradient = gradient.max((w * residual).abs());
            }
        }

        Ok(Trained {
            nodes: trees.iter().map(FlatTree::node_count).sum(),
            model: TreeModel::Scalar(TreeEnsemble { aggregation, trees }),
            objective: if logistic {
                "normalised training log loss of the final ensemble"
            } else {
                "normalised training half squared error of the final ensemble"
            },
            loss,
            gradient,
        })
    }
}

impl TreeBuilder<'_> {
    fn build_scored(
        &mut self,
        rows: &mut [usize],
        tree: &mut FlatTree,
        positive: &[usize],
        increment: impl Fn(f64) -> f64,
        mut add_score: impl FnMut(usize, f64) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        if self.growth.forest || !covers_positive_once(rows, positive) {
            self.build(rows, tree, |_, _| Ok(()))?;
            for &i in positive {
                add_score(i, increment(tree.predict(self.request.features.row(i))?))?;
            }
            Ok(())
        } else {
            self.build(rows, tree, |leaf_rows, value| {
                let step = increment(value);
                for &i in leaf_rows {
                    add_score(i, step)?;
                }
                Ok(())
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_leaf_sums_repeated_subnormal_draws_before_normalising() {
        let x = crate::DesignMatrix::new(
            (0..5).map(|i| i.to_string()).collect(),
            vec!["constant".into()],
            vec![0.0; 5],
        )
        .unwrap();
        let kind = ResponseKind::Categorical(vec![0, 1, 2]);
        let eps = f64::from_bits(1);
        let weights = [1.0, eps, eps, eps, eps];
        // stream 23 draws rows [0, 0, 0, 3, 3], giving class 1 mass 2 * eps in the only leaf.
        let request = FitRequest::unchecked_for_benchmark(
            "subnormal leaf",
            &kind,
            &x,
            &[0., 2., 2., 1., 2.],
            &weights,
        )
        .with_random_stream(23);
        let model = WeightedForestLearner {
            config: ForestConfig {
                n_trees: 1,
                ..Default::default()
            },
        }
        .fit(request)
        .unwrap();
        let prediction = model
            .predict(crate::PredictRequest { features: &x })
            .unwrap();
        assert_eq!(prediction.values[0], [1.0, eps, 0.0]);
    }

    #[test]
    fn leaf_updates_require_one_visit_to_each_positive_row() {
        let positive = [0, 2, 5];
        assert!(covers_positive_once(&positive, &positive));
        assert!(covers_positive_once(&[5, 0, 2], &positive));
        for sample in [&[2, 5][..], &[2, 2, 5], &[0, 1, 5], &[0, 2, 5, 5]] {
            assert!(!covers_positive_once(sample, &positive));
        }
    }

    #[test]
    fn xbart_rejects_malformed_retained_sweeps() {
        for (sweeps, n_trees, retained) in [
            (0, 2, 0),
            (2, 0, 0),
            (2, 2, 3),
            (2, 2, 2),
            (usize::MAX, 2, 0),
        ] {
            let model = TreeEnsemble {
                aggregation: Aggregation::Posterior {
                    centre: 0.0,
                    scale: 1.0,
                    sweeps,
                    n_trees,
                    logistic: true,
                },
                trees: (0..retained)
                    .map(|_| {
                        let mut tree = FlatTree::with_capacity(1);
                        tree.push_leaf(0.0);
                        tree
                    })
                    .collect(),
            };
            assert_eq!(model.predict(&[]), Err(Failure::NumericalFailure));
        }
    }
}
