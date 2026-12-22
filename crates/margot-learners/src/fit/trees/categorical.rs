//! Class indices always follow the declared exposure domain, including unordered codes.
use super::{
    link, Failure, FlatTree, Grower, LearningRate, ProbabilityTree, SplitMix64, Totals, Trained,
    TreeBuilder, TreeModel, TreeTraining,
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
                let mut full_probs =
                    vec![0.0_f64; active_classes.as_ref().map_or(0, |(full_k, _)| *full_k)];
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
        // margins and probabilities hold one column of n rows per class.
        let mut margins = Vec::with_capacity(n * k);
        for &margin in &base_margins {
            margins.resize(margins.len() + n, margin);
        }
        let mut probabilities = vec![0.0; n * k];
        let mut others = vec![0.0; n];
        let mut growers = Vec::new();
        let tree_count = self.count * k;
        let mut trees = Vec::with_capacity(tree_count);
        for round in 0..self.count {
            self.r.active()?;
            link::softmax_by_class(&margins, &classes.labels, &mut probabilities, &mut others)?;
            // every class uses the probabilities from the start of the round, so its tree does
            // not depend on the others.
            let first = trees.len();
            trees.resize_with(first + k, || FlatTree::with_capacity(0));
            let jobs = margins
                .chunks_exact_mut(n)
                .zip(probabilities.chunks_exact(n))
                .zip(&mut trees[first..])
                .enumerate();
            self.run(
                jobs,
                &mut growers,
                |(class, ((margins, p), tree)), grower| {
                    let Grower {
                        scratch,
                        terms,
                        rows,
                        ..
                    } = grower;
                    rows.clear();
                    rows.extend_from_slice(self.positive);
                    let mut root_h = 0.0;
                    for &i in &*rows {
                        // the true-class probability can round to one while others retain mass.
                        let g = if classes.labels[i] == class {
                            -others[i]
                        } else {
                            p[i]
                        };
                        let w = self.weights.values[i];
                        let h = w * (2.0 * p[i] * (1.0 - p[i])).max(1e-12);
                        terms[i] = Totals::row(w * g, h.max(f64::from_bits(1)));
                        root_h += terms[i].h;
                    }
                    let growth = self.growth.relative_to_root(root_h);
                    let mut rng = SplitMix64::for_tree(self.r.random_stream, round * k + class);
                    let mut builder = TreeBuilder {
                        scratch,
                        bins: self.binner,
                        terms,
                        classes: None,
                        growth: &growth,
                        rng: &mut rng,
                        request: self.r,
                    };
                    builder.build_from_all(rows, &mut grower.tree, |rows, value| {
                        let step = rate.increment(value);
                        for &i in rows {
                            margins[i] += step;
                            super::super::finite(&[margins[i]])?;
                        }
                        Ok(())
                    })?;
                    *tree = grower
                        .tree
                        .retain_nodes(round * k + class + 1 == tree_count);
                    Ok(())
                },
            )?;
        }

        let mut loss = 0.0;
        let mut gradient = 0.0_f64;
        let (mut f, mut p) = (vec![0.0; k], vec![0.0; k]);
        for &i in self.positive {
            for (f, column) in f.iter_mut().zip(margins.chunks_exact(n)) {
                *f = column[i];
            }
            let sum_exp = link::softmax(&f, &mut p)?;
            let label = classes.labels[i];
            let w = self.weights.values[i];
            let max = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            loss += w * ((max - f[label]) + link::log_positive(sum_exp));
            for class in 0..k {
                gradient = gradient.max((w * logit_gradient(&p, class, label)).abs());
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
        let trees = self.forest(
            || ProbabilityTree::with_capacity(0),
            // keep each draw's full weight until the class totals are summed in the leaf.
            |rows, counts, terms| {
                for &i in rows {
                    let mult = counts[i];
                    let mass = f64::from(mult) * self.weights.values[i];
                    terms[i] = Totals::weighted_row(0.0, mass, mult as usize);
                }
            },
            |builder, rows, _, _| builder.build_probabilities(rows),
        )?;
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
