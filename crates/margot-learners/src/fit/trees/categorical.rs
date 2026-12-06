//! Class indices always follow the declared exposure domain, including unordered codes.
use super::{
    link, Failure, FlatTree, LearningRate, ProbabilityTree, SplitMix64, Totals, Trained,
    TreeBuilder, TreeModel, TreeScratch, TreeTraining,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub(crate) struct CategoricalModel(Ensemble);

fn logit_gradient(probabilities: &[f64], class: usize, label: usize) -> f64 {
    if class == label {
        // The true-class probability can round to one while other classes retain mass.
        -probabilities[..class]
            .iter()
            .chain(&probabilities[class + 1..])
            .sum::<f64>()
    } else {
        probabilities[class]
    }
}

#[derive(Debug, Serialize)]
enum Ensemble {
    SoftmaxBoost {
        base_margins: Vec<f64>,
        learning_rate: LearningRate,
        // Round-major order. Every class uses the same pre-round probabilities.
        trees: Vec<FlatTree>,
        #[serde(skip_serializing_if = "Option::is_none")]
        active_classes: Option<(usize, Vec<usize>)>,
    },
    ProbabilityForest {
        classes: usize,
        trees: Vec<ProbabilityTree>,
    },
}

impl CategoricalModel {
    pub(super) fn predict_into(
        &self,
        x: &[f64],
        margins: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) -> Result<(), Failure> {
        match &self.0 {
            Ensemble::SoftmaxBoost {
                base_margins,
                learning_rate,
                trees,
                active_classes,
            } => {
                margins.clear();
                margins.extend_from_slice(base_margins);
                for round in trees.chunks_exact(base_margins.len()) {
                    for (margin, tree) in margins.iter_mut().zip(round) {
                        *margin += learning_rate.increment(tree.predict(x)?);
                    }
                }
                if let Some((full_k, indices)) = active_classes {
                    let mut active_probs = vec![0.0; margins.len()];
                    link::softmax(margins, &mut active_probs)?;
                    out.clear();
                    out.resize(*full_k, 0.0);
                    for (&idx, &p) in indices.iter().zip(&active_probs) {
                        out[idx] = p;
                    }
                } else {
                    out.resize(margins.len(), 0.0);
                    link::softmax(margins, out)?;
                }
                Ok(())
            }
            Ensemble::ProbabilityForest { classes, trees } => {
                out.clear();
                out.resize(*classes, 0.0);
                for tree in trees {
                    for (sum, &v) in out.iter_mut().zip(tree.probabilities(x, *classes)?) {
                        *sum += v;
                    }
                }
                // Each tree contributes one unit of probability mass.
                link::normalise(out)?;
                Ok(())
            }
        }
    }

    pub(super) fn predict_batch_slices(
        &self,
        features: &crate::DesignMatrix,
        mut emit: impl FnMut(usize, &[f64]) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        const BLOCK: usize = 256;
        let n = features.rows();
        match &self.0 {
            Ensemble::SoftmaxBoost {
                base_margins,
                learning_rate,
                trees,
                active_classes,
            } => {
                let k = base_margins.len();
                let mut margins = vec![0.0_f64; BLOCK * k];
                let mut probs = vec![0.0_f64; k];
                let mut full_probs = vec![
                    0.0_f64;
                    active_classes.as_ref().map_or(0, |(full_k, _)| *full_k)
                ];
                for start in (0..n).step_by(BLOCK) {
                    let len = (n - start).min(BLOCK);
                    for row in 0..len {
                        margins[row * k..(row + 1) * k].copy_from_slice(base_margins);
                    }
                    for round in trees.chunks_exact(k) {
                        for (c, tree) in round.iter().enumerate() {
                            for row in 0..len {
                                margins[row * k + c] += learning_rate
                                    .increment(tree.predict(features.row(start + row))?);
                            }
                        }
                    }
                    for row in 0..len {
                        link::softmax(&margins[row * k..(row + 1) * k], &mut probs)?;
                        if let Some((_, indices)) = active_classes {
                            full_probs.fill(0.0);
                            for (&idx, &p) in indices.iter().zip(&probs) {
                                full_probs[idx] = p;
                            }
                            emit(start + row, &full_probs)?;
                        } else {
                            emit(start + row, &probs)?;
                        }
                    }
                }
                Ok(())
            }
            Ensemble::ProbabilityForest { classes, trees } => {
                let k = *classes;
                let mut sums = vec![0.0_f64; BLOCK * k];
                for start in (0..n).step_by(BLOCK) {
                    let len = (n - start).min(BLOCK);
                    sums[..len * k].fill(0.0);
                    for tree in trees {
                        for row in 0..len {
                            let p = tree.probabilities(features.row(start + row), k)?;
                            for (dst, &v) in sums[row * k..(row + 1) * k].iter_mut().zip(p) {
                                *dst += v;
                            }
                        }
                    }
                    for row in 0..len {
                        let out = &mut sums[row * k..(row + 1) * k];
                        link::normalise(out)?;
                        emit(start + row, out)?;
                    }
                }
                Ok(())
            }
        }
    }
}

impl TreeTraining<'_> {
    pub(super) fn softmax_boost(&self, rate: LearningRate) -> Result<Trained, Failure> {
        let full_k = self.classes.domain.len();
        let (reduced, active_classes) = if self.classes.counts.contains(&0) {
            let (active, indices) = self.classes.compact_active();
            (Some(active), Some((full_k, indices)))
        } else {
            (None, None)
        };
        let classes = reduced.as_ref().unwrap_or(self.classes);
        let k = classes.domain.len();
        let n = self.r.features.rows();
        let total: f64 = classes.mass.iter().sum();
        let mut base_margins: Vec<_> = classes
            .mass
            .iter()
            .map(|&mass| link::log_positive(mass / total))
            .collect();
        let centre = base_margins.iter().sum::<f64>() / k as f64;
        for margin in &mut base_margins {
            *margin -= centre;
        }
        let mut margins = base_margins.repeat(n);
        let mut probabilities = vec![0.0; n * k];
        let mut terms = vec![Totals::default(); n];
        let mut rows = Vec::with_capacity(self.positive.len());
        let mut scratch = TreeScratch::default();
        let tree_count = self.count * k;
        let mut trees = Vec::with_capacity(tree_count);
        let mut tree = FlatTree::with_capacity(self.growth.max_nodes(self.draws));
        for round in 0..self.count {
            self.r.active()?;
            for &i in self.positive {
                let row = i * k..(i + 1) * k;
                link::softmax(&margins[row.clone()], &mut probabilities[row])?;
            }
            for class in 0..k {
                self.r.active()?;
                rows.clear();
                rows.extend_from_slice(self.positive);
                let mut root_h = 0.0;
                for &i in &rows {
                    let row = &probabilities[i * k..(i + 1) * k];
                    let p = row[class];
                    let w = self.weights.values[i];
                    let g = logit_gradient(row, class, classes.labels[i]);
                    let h = w * (2.0 * p * (1.0 - p)).max(1e-12);
                    terms[i] = Totals::row(w * g, h.max(f64::from_bits(1)));
                    root_h += terms[i].h;
                }
                let growth = self.growth.relative_to_root(root_h);
                let mut rng = SplitMix64::for_tree(self.r.random_stream, round * k + class);
                let mut builder = TreeBuilder {
                    scratch: &mut scratch,
                    bins: self.binner,
                    terms: &terms,
                    classes: None,
                    growth: &growth,
                    rng: &mut rng,
                    request: self.r,
                };
                builder.build_scored(
                    &mut rows,
                    &mut tree,
                    self.positive,
                    |v| rate.increment(v),
                    |i, step| {
                        let margin = &mut margins[i * k + class];
                        *margin += step;
                        super::super::finite(&[*margin])
                    },
                )?;
                trees.push(tree.retain_nodes(trees.len() + 1 == tree_count));
            }
        }

        let mut loss = 0.0;
        let mut gradient = 0.0_f64;
        for &i in self.positive {
            let row = i * k..(i + 1) * k;
            let f = &margins[row.clone()];
            let p = &mut probabilities[row];
            let sum_exp = link::softmax(f, p)?;
            let label = classes.labels[i];
            let w = self.weights.values[i];
            let max = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            loss += w * ((max - f[label]) + link::log_positive(sum_exp));
            for class in 0..k {
                gradient = gradient.max((w * logit_gradient(p, class, label)).abs());
            }
        }
        Ok(Trained {
            nodes: trees.iter().map(FlatTree::node_count).sum(),
            model: TreeModel::Categorical(CategoricalModel(Ensemble::SoftmaxBoost {
                base_margins,
                learning_rate: rate,
                trees,
                active_classes,
            })),
            objective: "normalised training multiclass log loss of the final ensemble",
            loss,
            gradient,
        })
    }

    pub(super) fn probability_forest(&self) -> Result<Trained, Failure> {
        let k = self.classes.domain.len();
        let n = self.weights.values.len();
        let mut terms = vec![Totals::default(); n];
        let mut counts = vec![0u32; n];
        let mut rows = Vec::with_capacity(self.draws);
        let mut scratch = TreeScratch::default();
        let mut trees = Vec::with_capacity(self.count);
        for t in 0..self.count {
            self.r.active()?;
            let mut rng = SplitMix64::for_tree(self.r.random_stream, t);
            self.bootstrap_collapsed(&mut counts, &mut rows, &mut rng);
            // Keep each draw's full weight until the class totals are summed in the leaf,
            // collapsing duplicate bootstrap draws via multiplicity in ascending row order.
            for &i in &rows {
                let mult = counts[i];
                terms[i] = Totals::weighted_row(
                    0.0,
                    f64::from(mult) * self.weights.values[i],
                    mult as usize,
                );
            }
            trees.push(
                TreeBuilder {
                    scratch: &mut scratch,
                    bins: self.binner,
                    terms: &terms,
                    classes: Some(self.classes),
                    growth: &self.growth,
                    rng: &mut rng,
                    request: self.r,
                }
                .build_probabilities(&mut rows)?,
            );
        }
        let nodes = trees.iter().map(ProbabilityTree::node_count).sum();
        let model = CategoricalModel(Ensemble::ProbabilityForest { classes: k, trees });
        let mut loss = 0.0;
        let mut gradient = 0.0_f64;
        if self.r.compute_training_diagnostics() {
            let mut scratch_margins = Vec::new();
            let mut probabilities = Vec::with_capacity(k);
            for &i in self.positive {
                self.r.active()?;
                let w = self.weights.values[i];
                model.predict_into(
                    self.r.features.row(i),
                    &mut scratch_margins,
                    &mut probabilities,
                )?;
                for (class, &p) in probabilities.iter().enumerate() {
                    let residual = p - f64::from(u8::from(self.classes.labels[i] == class));
                    loss += 0.5 * w * residual * residual;
                    gradient = gradient.max((w * residual).abs());
                }
            }
        }
        Ok(Trained {
            nodes,
            model: TreeModel::Categorical(model),
            objective: "normalised training half multiclass Brier score of the final ensemble",
            loss,
            gradient,
        })
    }
}
