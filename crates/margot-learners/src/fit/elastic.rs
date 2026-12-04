use super::*;

/// Decreasing fixed penalties. The engine evaluates the path on cluster-disjoint
/// validation folds, pooling validation losses by baseline weight.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CvPenaltyGrid {
    pub folds: u16,
    pub penalties: Vec<f64>,
}
impl CvPenaltyGrid {
    pub fn validate(&self) -> Result<(), Failure> {
        if self.folds < 2
            || self.penalties.is_empty()
            || self.penalties.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || self.penalties.windows(2).any(|v| v[0] <= v[1])
        {
            return Err(Failure::InvalidControls);
        }
        Ok(())
    }
}

pub struct WeightedElasticNetLearner {
    pub alpha: f64,
    pub standardize: bool,
}
impl WeightedElasticNetLearner {
    fn fit_from(&self, r: FitRequest<'_>, start: Option<&[f64]>) -> FitOutcome {
        fit(
            r,
            Method::Elastic {
                alpha: self.alpha,
                standardize: self.standardize,
                start,
            },
        )
        .map_err(|failure| FitError {
            task_identity: r.task_identity.into(),
            failure,
        })
    }
    /// Warm-start each penalty from the preceding solution on exactly the same rows.
    pub fn fit_path(
        &self,
        r: FitRequest<'_>,
        penalties: &[f64],
    ) -> Result<Vec<FittedModel>, FitError> {
        self.penalty_fits(r, penalties)?.collect()
    }

    /// Yield each fit separately so validation can exclude a nonconvergent penalty.
    /// Continue from the most recent converged coefficients on these training rows.
    pub fn penalty_fits<'a>(
        &'a self,
        r: FitRequest<'a>,
        penalties: &'a [f64],
    ) -> Result<impl Iterator<Item = FitOutcome> + 'a, FitError> {
        if penalties.is_empty() || penalties.windows(2).any(|v| v[0] <= v[1]) {
            return Err(FitError {
                task_identity: r.task_identity.into(),
                failure: Failure::InvalidControls,
            });
        }
        let mut start = None::<Vec<f64>>;
        Ok(penalties.iter().map(move |&penalty| {
            let request = r.with_controls(Controls {
                penalty,
                ..r.controls
            });
            let model = self.fit_from(request, start.as_deref())?;
            start = Some(model.coefficients().to_vec());
            Ok(model)
        }))
    }
}
impl Learner for WeightedElasticNetLearner {
    fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
        self.fit_from(r, None)
    }
}

fn shrink(value: f64, threshold: f64) -> f64 {
    value.signum() * (value.abs() - threshold).max(0.0)
}
pub(super) fn solve(
    r: &FitRequest<'_>,
    w: &Weights,
    alpha: f64,
    standardize: bool,
    start: Option<&[f64]>,
) -> Result<Solution, Failure> {
    let p = r.features.names.len();
    let n = r.features.rows();
    let (y_anchor, y_delta_mean) = anchored_response_moments(r.response, w)?;
    let mut anchors = vec![0.0; p];
    let mut delta_means = vec![0.0; p];
    let mut means = vec![0.0; p];
    let mut scales = vec![1.0; p];
    let mut squares = vec![0.0; p];
    let mut cols = Vec::with_capacity(p);
    let mut beta = vec![0.0; p];
    let mut residual: Vec<_> = r
        .response
        .iter()
        .zip(&w.values)
        .map(|(&y, &wi)| {
            if wi > 0.0 {
                (y - y_anchor) - y_delta_mean
            } else {
                0.0
            }
        })
        .collect();
    let first = w.values.iter().position(|w| *w > 0.0).unwrap();
    for j in 0..p {
        r.active()?;
        // Centre first at an observed value to preserve constant columns and 53-bit precision.
        let anchor = r.features.row(first)[j];
        let delta_mean = (0..n)
            .filter(|&i| w.values[i] > 0.0)
            .map(|i| w.values[i] * (r.features.row(i)[j] - anchor))
            .sum::<f64>();
        anchors[j] = anchor;
        delta_means[j] = delta_mean;
        means[j] = anchor + delta_mean;
        let mut col: Vec<_> = (0..n)
            .map(|i| {
                if w.values[i] > 0.0 {
                    (r.features.row(i)[j] - anchor) - delta_mean
                } else {
                    0.0
                }
            })
            .collect();
        let max_abs = col.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        let variance = if max_abs > 0.0 {
            let scaled_sq: f64 = col
                .iter()
                .zip(&w.values)
                .map(|(&x, &wi)| {
                    let z = x / max_abs;
                    (wi * z) * z
                })
                .sum();
            let scale = max_abs * scaled_sq.sqrt();
            finite(&[scale])?;
            if standardize {
                scales[j] = scale;
                for v in &mut col {
                    *v /= scale;
                }
                1.0
            } else {
                let v = scale * scale;
                finite(&[v])?;
                v
            }
        } else {
            if standardize {
                scales[j] = 0.0;
            }
            0.0
        };
        squares[j] = variance;
        if let Some(start) = start {
            beta[j] = if scales[j] > 0.0 {
                start[j + 1] * scales[j]
            } else {
                0.0
            };
            for (e, x) in residual.iter_mut().zip(&col) {
                *e -= beta[j] * x;
            }
        }
        cols.push(col);
    }
    let l1 = r.controls.penalty * alpha;
    let l2 = r.controls.penalty * (1.0 - alpha);
    let score = |j: usize, res: &[f64]| -> f64 {
        cols[j]
            .iter()
            .zip(&w.values)
            .zip(res)
            .map(|((x, w), e)| (w * x) * e)
            .sum()
    };
    let mut active: Vec<_> = (0..p)
        .map(|j| beta[j] != 0.0 || score(j, &residual).abs() > l1)
        .collect();
    let mut intercept_delta = 0.0;
    for iter in 1..=r.controls.max_iterations {
        r.active()?;
        let offset = inner(&w.values, &residual);
        intercept_delta += offset;
        for e in &mut residual {
            *e -= offset;
        }
        for (j, &included) in active.iter().enumerate() {
            if !included {
                continue;
            }
            let update = shrink(score(j, &residual) + squares[j] * beta[j], l1);
            let next = if update == 0.0 {
                0.0
            } else {
                update / (squares[j] + l2)
            };
            let change = next - beta[j];
            beta[j] = next;
            if change != 0.0 {
                for (e, x) in residual.iter_mut().zip(&cols[j]) {
                    *e -= change * x;
                }
            }
        }
        let g0 = inner(&w.values, &residual).abs();
        let mut absolute = g0;
        let mut relative = g0
            / (1.0
                + w.values
                    .iter()
                    .zip(&residual)
                    .map(|(w, e)| w * e.abs())
                    .sum::<f64>());
        // Scan the active face first. Before accepting a solution, check every excluded slope.
        for included in [true, false] {
            if !included && relative > r.controls.tolerance {
                break;
            }
            for j in 0..p {
                if active[j] != included {
                    continue;
                }
                let g = l2 * beta[j] - score(j, &residual);
                let violation = if beta[j] == 0.0 {
                    (g.abs() - l1).max(0.0)
                } else {
                    (g + l1 * beta[j].signum()).abs()
                };
                let scale = 1.0
                    + l1
                    + (l2 * beta[j]).abs()
                    + cols[j]
                        .iter()
                        .zip(&w.values)
                        .zip(&residual)
                        .map(|((x, w), e)| (w * x * e).abs())
                        .sum::<f64>();
                finite(&[g, scale, violation])?;
                absolute = absolute.max(violation);
                relative = relative.max(violation / scale);
                if !included && violation > r.controls.tolerance * scale {
                    active[j] = true;
                }
            }
        }
        if relative <= r.controls.tolerance {
            let loss = 0.5
                * residual
                    .iter()
                    .zip(&w.values)
                    .map(|(e, w)| w * e * e)
                    .sum::<f64>()
                + l1 * beta.iter().map(|x| x.abs()).sum::<f64>()
                + 0.5 * l2 * inner(&beta, &beta);
            let standardized = if standardize {
                let mut scaled_coef = Vec::with_capacity(p + 1);
                scaled_coef.push(intercept_delta);
                scaled_coef.extend_from_slice(&beta);
                let stdz = FeatureStandardizer::from_anchored_moments(
                    anchors.clone(),
                    delta_means.clone(),
                    scales.clone(),
                )?;
                Some(
                    stdz.into_prediction(scaled_coef)
                        .with_response_origin(y_anchor, y_delta_mean),
                )
            } else {
                None
            };
            for (b, s) in beta.iter_mut().zip(scales) {
                if s > 0.0 {
                    *b /= s;
                } else {
                    *b = 0.0;
                }
            }
            let centred_b0 = intercept_delta - inner(&means, &beta);
            let linear_origin = if standardize {
                None
            } else {
                Some((y_anchor, y_delta_mean, centred_b0))
            };
            let mut coefficients = vec![y_anchor + (y_delta_mean + centred_b0)];
            coefficients.extend(beta);
            return Ok(Solution {
                coefficients,
                standardized,
                linear_origin,
                iterations: iter,
                gradient: absolute,
                relative_gradient: relative,
                loss,
            });
        }
    }
    Err(Failure::DidNotConverge)
}
