use super::*;
use std::collections::HashMap;

/// Configuration for pure-Rust screened zero-order Highly Adaptive Lasso (HAL).
///
/// Builds deterministic right-continuous indicator basis functions `I(x_j >= c)`
/// (degree 1) and, when `max_degree == 2`, screened pairwise tensor-product
/// indicators `I(x_a >= c_a) * I(x_b >= c_b)` strictly from positive-weight
/// training rows, then fits unstandardised L1-penalised weighted Gaussian or
/// logistic regression (variation-norm regularisation) via warm-started
/// active-set coordinate descent over packed bitsets.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HalConfig {
    /// Maximum tensor interaction degree: `1` (additive) or `2` (screened pairwise).
    pub max_degree: usize,
    /// Maximum interior quantile knots per feature for 1D indicator basis functions.
    pub max_knots_1d: usize,
    /// Maximum coarse quantile knots per screened feature for 2D tensor interactions.
    pub max_knots_2d: usize,
    /// Maximum number of top features screened into 2D interactions.
    pub screen_features: usize,
    /// Maximum number of retained 2D interaction basis functions (ranked by marginal score).
    pub max_2d_basis: usize,
    /// Minimum positive-weight support fraction in `(0, 0.5)` for continuous/2D indicators.
    pub min_support: f64,
    /// Small L2 ridge stabiliser (`>= 0.0`) to keep collinear indicator systems strictly convex.
    pub l2_stabilizer: f64,
    /// Auto-scaled penalty path length when `penalty_grid` is omitted (`0` = fixed `controls.penalty`).
    pub n_lambda: usize,
    /// Ratio `lambda_min / lambda_max` in `(0, 1)` for auto-scaled penalty paths.
    pub lambda_min_ratio: f64,
}

impl Default for HalConfig {
    fn default() -> Self {
        Self {
            max_degree: 2,
            max_knots_1d: 16,
            max_knots_2d: 5,
            screen_features: 12,
            max_2d_basis: 384,
            min_support: 0.01,
            l2_stabilizer: 1e-6,
            n_lambda: 20,
            lambda_min_ratio: 1e-3,
        }
    }
}

impl HalConfig {
    pub fn validate(&self) -> Result<(), Failure> {
        if !(1..=2).contains(&self.max_degree)
            || self.max_knots_1d == 0
            || self.n_lambda == 1
            || !self.min_support.is_finite()
            || self.min_support <= 0.0
            || self.min_support >= 0.5
            || !self.l2_stabilizer.is_finite()
            || self.l2_stabilizer < 0.0
            || !self.lambda_min_ratio.is_finite()
            || self.lambda_min_ratio <= 0.0
            || self.lambda_min_ratio >= 1.0
        {
            return Err(Failure::InvalidControls);
        }
        if self.max_degree == 2 && self.max_2d_basis > 0 && self.max_knots_2d == 0 {
            return Err(Failure::InvalidControls);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct HalDiagnostics {
    pub config: HalConfig,
    pub basis_1d_count: usize,
    pub basis_2d_count: usize,
    pub active_terms: usize,
    pub l1_norm: f64,
    pub lambda_max: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct HalTerm {
    pub coef: f64,
    pub feature_a: usize,
    pub cut_a: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_b: Option<(usize, f64)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct HalModel {
    pub intercept: f64,
    pub terms: Vec<HalTerm>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_origin: Option<(f64, f64)>,
    pub is_binary: bool,
}

impl HalModel {
    pub(crate) fn predict_row(&self, x: &[f64]) -> Result<f64, Failure> {
        let mut eta = self.intercept;
        for term in &self.terms {
            if x[term.feature_a] >= term.cut_a && term.feature_b.is_none_or(|(fb, cb)| x[fb] >= cb)
            {
                eta += term.coef;
            }
        }
        if self.is_binary {
            let p = sigmoid(eta);
            if !(0.0..=1.0).contains(&p) || !p.is_finite() {
                return Err(Failure::InvalidProbability);
            }
            Ok(p)
        } else {
            let pred = match self.response_origin {
                Some((ya, ydm)) => ya + (ydm + eta),
                None => eta,
            };
            if !pred.is_finite() {
                return Err(Failure::NumericalFailure);
            }
            Ok(pred)
        }
    }
}

pub struct WeightedHalLearner {
    pub config: HalConfig,
}

impl Learner for WeightedHalLearner {
    fn fit(&self, r: FitRequest<'_>) -> FitOutcome {
        let penalty = r.controls.penalty;
        if !penalty.is_finite() || penalty <= 0.0 {
            return Err(FitError {
                task_identity: r.task_identity.into(),
                failure: Failure::InvalidControls,
            });
        }
        let mut fits = self.fit_path(r, &[penalty])?;
        Ok(fits.pop().expect("single penalty fit"))
    }
}

impl WeightedHalLearner {
    /// Compute a data-driven decreasing log-spaced penalty grid strictly from `r`.
    /// Returns `Ok(None)` when the response or basis is constant (`lambda_max == 0`).
    pub fn auto_penalty_grid(
        &self,
        r: FitRequest<'_>,
        folds: u16,
    ) -> Result<Option<CvPenaltyGrid>, FitError> {
        self.auto_penalty_grid_inner(r, folds)
            .map_err(|failure| FitError {
                task_identity: r.task_identity.into(),
                failure,
            })
    }

    fn auto_penalty_grid_inner(
        &self,
        r: FitRequest<'_>,
        folds: u16,
    ) -> Result<Option<CvPenaltyGrid>, Failure> {
        self.config.validate()?;
        if folds < 2 || self.config.n_lambda < 2 {
            return Err(Failure::InvalidControls);
        }
        validate_request(&r)?;
        let binary = match r.response_kind {
            ResponseKind::Real => false,
            ResponseKind::Binary => true,
            ResponseKind::Categorical(_) => return Err(Failure::UnsupportedResponse),
        };
        let w = Weights::new(r.case_weights, r.features.rows())?;
        let classes = if binary {
            let cls = Classes::new(&r, &w)?;
            if cls.observed_count() < 2 {
                let observed = u8::from(cls.counts[0] > 0);
                return Err(Failure::OneClassBinary { observed });
            }
            Some(cls)
        } else {
            None
        };
        let (y_anchor, y_delta_mean, wr_init) =
            initial_weighted_residuals(&r, &w, binary, classes.as_ref())?;
        let _ = (y_anchor, y_delta_mean);
        let basis = HalBasis::build(&r, &w, &wr_init, &self.config)?;
        let lambda_max = basis.lambda_max(&wr_init);
        if !lambda_max.is_finite() || lambda_max <= 0.0 {
            return Ok(None);
        }
        let n_lam = self.config.n_lambda;
        let log_max = lambda_max.ln();
        let log_min = (lambda_max * self.config.lambda_min_ratio).ln();
        let mut penalties = Vec::with_capacity(n_lam);
        for i in 0..n_lam {
            let frac = i as f64 / (n_lam - 1) as f64;
            let lam = (log_max + frac * (log_min - log_max)).exp();
            if penalties
                .last()
                .is_none_or(|&prev: &f64| lam < prev && lam > 0.0)
            {
                penalties.push(lam);
            }
        }
        if penalties.is_empty() {
            return Ok(None);
        }
        let grid = CvPenaltyGrid { folds, penalties };
        grid.validate()?;
        Ok(Some(grid))
    }

    /// Fit a warm-started decreasing penalty path on `r`, building the basis once.
    pub fn fit_path(
        &self,
        r: FitRequest<'_>,
        penalties: &[f64],
    ) -> Result<Vec<FittedModel>, FitError> {
        self.penalty_fits(r, penalties)?.collect()
    }

    /// Evaluate a decreasing penalty path, returning per-penalty outcomes so CV can
    /// handle individual nonconvergent penalties without aborting the whole grid.
    pub fn penalty_fits<'a>(
        &'a self,
        r: FitRequest<'a>,
        penalties: &'a [f64],
    ) -> Result<impl Iterator<Item = FitOutcome> + 'a, FitError> {
        let outcomes = self.solve_path(r, penalties).map_err(|failure| FitError {
            task_identity: r.task_identity.into(),
            failure,
        })?;
        Ok(outcomes.into_iter())
    }

    fn solve_path(&self, r: FitRequest<'_>, penalties: &[f64]) -> Result<Vec<FitOutcome>, Failure> {
        let started = Instant::now();
        self.config.validate()?;
        validate_request(&r)?;
        if penalties.is_empty()
            || penalties.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || penalties.windows(2).any(|v| v[0] <= v[1])
        {
            return Err(Failure::InvalidControls);
        }
        let binary = match r.response_kind {
            ResponseKind::Real => false,
            ResponseKind::Binary => true,
            ResponseKind::Categorical(_) => return Err(Failure::UnsupportedResponse),
        };
        let w = Weights::new(r.case_weights, r.features.rows())?;
        let classes = if binary {
            let cls = Classes::new(&r, &w)?;
            if cls.observed_count() < 2 {
                let observed = u8::from(cls.counts[0] > 0);
                return Err(Failure::OneClassBinary { observed });
            }
            Some(cls)
        } else {
            None
        };
        let (y_anchor, y_delta_mean, wr_init) =
            initial_weighted_residuals(&r, &w, binary, classes.as_ref())?;
        let mut basis = HalBasis::build(&r, &w, &wr_init, &self.config)?;
        let lambda_max = basis.lambda_max(&wr_init);

        let workspace_bound = basis.workspace_bytes(r.features.rows());
        if workspace_bound > r.workspace_bytes {
            return Err(Failure::WorkspaceExceeded);
        }

        let results = if binary {
            solve_logistic_path(
                &r,
                &w,
                classes.as_ref().expect("binary classes"),
                &mut basis,
                penalties,
                &self.config,
                lambda_max,
                workspace_bound,
                started,
            )?
        } else {
            solve_gaussian_path(
                &r,
                &w,
                y_anchor,
                y_delta_mean,
                &mut basis,
                penalties,
                &self.config,
                lambda_max,
                workspace_bound,
                started,
            )?
        };
        Ok(results)
    }
}

fn sigmoid(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

fn soft_threshold(value: f64, threshold: f64) -> f64 {
    value.signum() * (value.abs() - threshold).max(0.0)
}

fn initial_weighted_residuals(
    r: &FitRequest<'_>,
    w: &Weights,
    binary: bool,
    classes: Option<&Classes>,
) -> Result<(f64, f64, Vec<f64>), Failure> {
    let n = r.features.rows();
    if binary {
        let cls = classes.expect("binary classes");
        let p0 = cls.mass[0].clamp(1e-12, 1.0 - 1e-12);
        let wr = (0..n)
            .map(|i| {
                let wi = w.values[i];
                if wi > 0.0 {
                    wi * (r.response[i] - p0)
                } else {
                    0.0
                }
            })
            .collect();
        Ok((0.0, p0, wr))
    } else {
        let (y_anchor, y_delta_mean) = anchored_response_moments(r.response, w)?;
        let wr = (0..n)
            .map(|i| {
                let wi = w.values[i];
                if wi > 0.0 {
                    wi * ((r.response[i] - y_anchor) - y_delta_mean)
                } else {
                    0.0
                }
            })
            .collect();
        Ok((y_anchor, y_delta_mean, wr))
    }
}

struct BasisColumn {
    feature_a: usize,
    cut_a: f64,
    feature_b: Option<(usize, f64)>,
    bits: Vec<u64>,
    weight_sum: f64,
    indices: Option<Vec<u32>>,
}

impl BasisColumn {
    fn dot_slice(&self, values: &[f64]) -> f64 {
        if let Some(idx) = &self.indices {
            let mut sum = 0.0;
            for &i in idx {
                sum += values[i as usize];
            }
            return sum;
        }
        let mut sum = 0.0;
        for (w_idx, &word) in self.bits.iter().enumerate() {
            let mut m = word;
            let base = w_idx << 6;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                sum += values[base + tz];
                m &= m - 1;
            }
        }
        sum
    }

    fn ensure_indices(&mut self) -> &[u32] {
        if self.indices.is_none() {
            let mut idx = Vec::new();
            for (w_idx, &word) in self.bits.iter().enumerate() {
                let mut m = word;
                let base = w_idx << 6;
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    idx.push((base + tz) as u32);
                    m &= m - 1;
                }
            }
            self.indices = Some(idx);
        }
        self.indices.as_deref().expect("materialised indices")
    }
}

struct HalBasis {
    cols: Vec<BasisColumn>,
    basis_1d_count: usize,
    basis_2d_count: usize,
    words: usize,
}

impl HalBasis {
    fn workspace_bytes(&self, n: usize) -> usize {
        let bitset_bytes = self.cols.len().saturating_mul(self.words).saturating_mul(8);
        let solver_bytes = n
            .saturating_mul(8)
            .saturating_mul(8)
            .saturating_add(self.cols.len().saturating_mul(48));
        bitset_bytes.saturating_add(solver_bytes)
    }

    fn lambda_max(&self, wr_init: &[f64]) -> f64 {
        self.cols
            .iter()
            .map(|c| c.dot_slice(wr_init).abs())
            .fold(0.0_f64, f64::max)
    }

    fn build(
        r: &FitRequest<'_>,
        w: &Weights,
        wr_init: &[f64],
        cfg: &HalConfig,
    ) -> Result<Self, Failure> {
        let n = r.features.rows();
        let p = r.features.names().len();
        let words = n.div_ceil(64);
        if p == 0 || n == 0 {
            return Ok(Self {
                cols: Vec::new(),
                basis_1d_count: 0,
                basis_2d_count: 0,
                words,
            });
        }

        // Guard memory up front against pathological p * max_knots_1d.
        let est_1d = p.saturating_mul(cfg.max_knots_1d);
        let est_total = est_1d.saturating_add(if cfg.max_degree >= 2 {
            cfg.max_2d_basis
        } else {
            0
        });
        let est_bytes = est_total
            .saturating_mul(words)
            .saturating_mul(8)
            .saturating_add(n.saturating_mul(64));
        if est_bytes > r.workspace_bytes {
            return Err(Failure::WorkspaceExceeded);
        }

        let pos_rows: Vec<usize> = (0..n).filter(|&i| w.values[i] > 0.0).collect();
        let mut cols: Vec<BasisColumn> = Vec::new();
        let mut seen: HashMap<Vec<u64>, ()> = HashMap::new();
        let mut per_feature_1d: Vec<Vec<usize>> = vec![Vec::new(); p];
        let mut feature_scores = vec![0.0_f64; p];

        let mut vals = Vec::with_capacity(pos_rows.len());
        for j in 0..p {
            r.active()?;
            vals.clear();
            for &i in &pos_rows {
                vals.push(r.features.row(i)[j]);
            }
            vals.sort_unstable_by(f64::total_cmp);
            let mut distinct = vals.clone();
            distinct.dedup_by(|a, b| *a == *b);
            if distinct.len() <= 1 {
                continue;
            }
            let is_binary_feature = distinct.len() == 2;
            let cuts: Vec<f64> = if distinct.len() <= cfg.max_knots_1d + 1 {
                distinct[1..].to_vec()
            } else {
                let m = vals.len();
                let mut out = Vec::with_capacity(cfg.max_knots_1d);
                for k in 1..=cfg.max_knots_1d {
                    let idx = ((k * m) / (cfg.max_knots_1d + 1)).min(m - 1);
                    let c = vals[idx];
                    if c > distinct[0] && out.last().is_none_or(|&prev: &f64| prev != c) {
                        out.push(c);
                    }
                }
                out
            };

            for cut in cuts {
                let mut bits = vec![0u64; words];
                let mut w_sum = 0.0;
                for &i in &pos_rows {
                    if r.features.row(i)[j] >= cut {
                        bits[i >> 6] |= 1u64 << (i & 63);
                        w_sum += w.values[i];
                    }
                }
                let ok_support = if is_binary_feature {
                    w_sum > 0.0 && w_sum < 1.0
                } else {
                    w_sum >= cfg.min_support && w_sum <= 1.0 - cfg.min_support
                };
                if !ok_support || seen.contains_key(&bits) {
                    continue;
                }
                let col = BasisColumn {
                    feature_a: j,
                    cut_a: cut,
                    feature_b: None,
                    bits: bits.clone(),
                    weight_sum: w_sum,
                    indices: None,
                };
                let denom = (w_sum * (1.0 - w_sum)).sqrt();
                if denom > 0.0 {
                    let s = col.dot_slice(wr_init).abs() / denom;
                    if s.is_finite() && s > feature_scores[j] {
                        feature_scores[j] = s;
                    }
                }
                let idx = cols.len();
                seen.insert(bits, ());
                cols.push(col);
                per_feature_1d[j].push(idx);
            }
        }
        let basis_1d_count = cols.len();

        let mut basis_2d_count = 0usize;
        if cfg.max_degree >= 2 && cfg.max_2d_basis > 0 && p >= 2 {
            let mut ranked_features: Vec<usize> =
                (0..p).filter(|&j| !per_feature_1d[j].is_empty()).collect();
            ranked_features.sort_by(|&a, &b| {
                feature_scores[b]
                    .total_cmp(&feature_scores[a])
                    .then_with(|| a.cmp(&b))
            });
            ranked_features.truncate(cfg.screen_features.min(p));
            ranked_features.sort_unstable();

            // Select up to max_knots_2d interior quantile 1D basis columns per screened feature.
            let coarse: Vec<(usize, Vec<usize>)> = ranked_features
                .into_iter()
                .map(|j| {
                    let all = &per_feature_1d[j];
                    let picked = if all.len() <= cfg.max_knots_2d {
                        all.clone()
                    } else {
                        let k = cfg.max_knots_2d;
                        let mut out = Vec::with_capacity(k);
                        for m in 0..k {
                            let idx = (((m + 1) * all.len()) / (k + 1)).min(all.len() - 1);
                            let col_idx = all[idx];
                            if out.last().copied() != Some(col_idx) {
                                out.push(col_idx);
                            }
                        }
                        out
                    };
                    (j, picked)
                })
                .collect();

            struct Cand2D {
                score: f64,
                col: BasisColumn,
            }
            let mut cands: Vec<Cand2D> = Vec::new();
            let mut buf_bits = vec![0u64; words];

            for ii in 0..coarse.len() {
                r.active()?;
                let (fa, ref cols_a) = coarse[ii];
                for &(fb, ref cols_b) in &coarse[ii + 1..] {
                    for &ia in cols_a {
                        for &ib in cols_b {
                            let bits_a = &cols[ia].bits;
                            let bits_b = &cols[ib].bits;
                            let mut w_sum = 0.0;
                            let mut wr_sum = 0.0;
                            for wi in 0..words {
                                let word = bits_a[wi] & bits_b[wi];
                                buf_bits[wi] = word;
                                let mut m = word;
                                let base = wi << 6;
                                while m != 0 {
                                    let tz = m.trailing_zeros() as usize;
                                    let row = base + tz;
                                    w_sum += w.values[row];
                                    wr_sum += wr_init[row];
                                    m &= m - 1;
                                }
                            }
                            if w_sum < cfg.min_support
                                || w_sum > 1.0 - cfg.min_support
                                || seen.contains_key(&buf_bits)
                            {
                                continue;
                            }
                            let denom = (w_sum * (1.0 - w_sum)).sqrt();
                            let score = if denom > 0.0 {
                                (wr_sum.abs() / denom).max(0.0)
                            } else {
                                0.0
                            };
                            let bits = buf_bits.clone();
                            seen.insert(bits.clone(), ());
                            cands.push(Cand2D {
                                score,
                                col: BasisColumn {
                                    feature_a: fa,
                                    cut_a: cols[ia].cut_a,
                                    feature_b: Some((fb, cols[ib].cut_a)),
                                    bits,
                                    weight_sum: w_sum,
                                    indices: None,
                                },
                            });
                        }
                    }
                }
            }

            cands.sort_by(|x, y| {
                y.score
                    .total_cmp(&x.score)
                    .then_with(|| x.col.feature_a.cmp(&y.col.feature_a))
                    .then_with(|| x.col.cut_a.total_cmp(&y.col.cut_a))
                    .then_with(|| {
                        let xb = x.col.feature_b.unwrap();
                        let yb = y.col.feature_b.unwrap();
                        xb.0.cmp(&yb.0).then_with(|| xb.1.total_cmp(&yb.1))
                    })
            });
            cands.truncate(cfg.max_2d_basis);
            basis_2d_count = cands.len();
            cols.extend(cands.into_iter().map(|c| c.col));
        }

        Ok(Self {
            cols,
            basis_1d_count,
            basis_2d_count,
            words,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fitted_hal(
    r: &FitRequest<'_>,
    w: &Weights,
    classes: Option<&Classes>,
    basis: &HalBasis,
    cfg: &HalConfig,
    penalty: f64,
    intercept: f64,
    beta: &[f64],
    response_origin: Option<(f64, f64)>,
    is_binary: bool,
    iterations: usize,
    loss: f64,
    gradient: f64,
    relative_gradient: f64,
    lambda_max: f64,
    workspace_bound: usize,
    started: Instant,
) -> FittedModel {
    let mut terms = Vec::new();
    let mut l1_norm = 0.0;
    for (col, &b) in basis.cols.iter().zip(beta) {
        if b != 0.0 {
            l1_norm += b.abs();
            terms.push(HalTerm {
                coef: b,
                feature_a: col.feature_a,
                cut_a: col.cut_a,
                feature_b: col.feature_b,
            });
        }
    }
    let active_terms = terms.len();
    let model = HalModel {
        intercept,
        terms,
        response_origin,
        is_binary,
    };
    let (class_domain, class_counts, missing_classes) = match classes {
        Some(cls) => (
            cls.domain.clone(),
            cls.counts.clone(),
            missing_classes(&cls.domain, &cls.counts),
        ),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let controls = Controls {
        penalty,
        ..r.controls
    };
    FittedModel {
        form: ModelForm::Hal(model),
        kind: r.response_kind.clone(),
        names: r.features.names().to_vec(),
        coefficients: Vec::new(),
        raw_coefficients_overflowed: false,
        standardized: None,
        linear_origin: None,
        active_classes: None,
        diagnostics: FitDiagnostics {
            request_source: r.request_source,
            task_identity: r.task_identity.into(),
            algorithm: if is_binary {
                "screened_hal_logistic_v1"
            } else {
                "screened_hal_gaussian_v1"
            },
            elastic_net: None,
            trees: None,
            hal: Some(HalDiagnostics {
                config: *cfg,
                basis_1d_count: basis.basis_1d_count,
                basis_2d_count: basis.basis_2d_count,
                active_terms,
                l1_norm,
                lambda_max,
            }),
            objective_definition: if is_binary {
                "normalised weighted log loss + lambda * ||beta||_1 + l2/2 * ||beta||_2^2 on zero-order HAL indicators"
            } else {
                "normalised weighted half squared error + lambda * ||beta||_1 + l2/2 * ||beta||_2^2 on zero-order HAL indicators"
            },
            controls,
            iterations,
            objective: loss,
            gradient_inf_norm: gradient,
            relative_gradient_norm: relative_gradient,
            class_domain,
            class_counts,
            missing_classes,
            weight_scale: w.scale,
            scaled_weight_total: w.scaled_total,
            workspace_bound_bytes: workspace_bound,
            elapsed_seconds: started.elapsed().as_secs_f64(),
            random_stream: r.random_stream,
            threads: 1,
        },
    }
}

fn dot_bitset_and(a: &[u64], b: &[u64], values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (w_idx, (&wa, &wb)) in a.iter().zip(b).enumerate() {
        let mut m = wa & wb;
        let base = w_idx << 6;
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            sum += values[base + tz];
            m &= m - 1;
        }
    }
    sum
}

struct ActiveGram {
    in_set: Vec<bool>,
    cols: Vec<usize>,
    y_dot: Vec<f64>,
    w_sum: Vec<f64>,
    gram: Vec<Vec<f64>>,
}

impl ActiveGram {
    fn new(m: usize) -> Self {
        Self {
            in_set: vec![false; m],
            cols: Vec::new(),
            y_dot: Vec::new(),
            w_sum: Vec::new(),
            gram: Vec::new(),
        }
    }

    fn activate(&mut self, k: usize, basis: &mut HalBasis, wr_orig: &[f64], weights: &[f64]) {
        if self.in_set[k] {
            return;
        }
        self.in_set[k] = true;
        basis.cols[k].ensure_indices();
        let c_a = basis.cols[k].dot_slice(wr_orig);
        let w_a = basis.cols[k].weight_sum;
        let a = self.cols.len();
        let mut row = Vec::with_capacity(a + 1);
        for (b, &kb) in self.cols.iter().enumerate() {
            let g_ab = dot_bitset_and(&basis.cols[k].bits, &basis.cols[kb].bits, weights);
            row.push(g_ab);
            self.gram[b].push(g_ab);
        }
        row.push(w_a);
        self.cols.push(k);
        self.y_dot.push(c_a);
        self.w_sum.push(w_a);
        self.gram.push(row);
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_gaussian_path(
    r: &FitRequest<'_>,
    w: &Weights,
    y_anchor: f64,
    y_delta_mean: f64,
    basis: &mut HalBasis,
    penalties: &[f64],
    cfg: &HalConfig,
    lambda_max: f64,
    workspace_bound: usize,
    started: Instant,
) -> Result<Vec<FitOutcome>, Failure> {
    let n = r.features.rows();
    let m = basis.cols.len();
    let l2 = cfg.l2_stabilizer;
    let tol = r.controls.tolerance;
    let max_iter = r.controls.max_iterations;

    let y_centered: Vec<f64> = (0..n)
        .map(|i| {
            if w.values[i] > 0.0 {
                (r.response[i] - y_anchor) - y_delta_mean
            } else {
                0.0
            }
        })
        .collect();
    let wr_orig: Vec<f64> = (0..n).map(|i| w.values[i] * y_centered[i]).collect();

    let mut beta = vec![0.0; m];
    let mut intercept_delta = 0.0_f64;
    let mut residual = y_centered.clone();
    let mut wr = wr_orig.clone();
    let mut gram_cache = ActiveGram::new(m);
    let mut outcomes = Vec::with_capacity(penalties.len());

    for &lambda in penalties {
        r.active()?;
        if m == 0 {
            let loss = 0.5
                * residual
                    .iter()
                    .zip(&w.values)
                    .map(|(&e, &wi)| wi * e * e)
                    .sum::<f64>();
            outcomes.push(Ok(build_fitted_hal(
                r,
                w,
                None,
                basis,
                cfg,
                lambda,
                0.0,
                &beta,
                Some((y_anchor, y_delta_mean)),
                false,
                0,
                loss,
                0.0,
                0.0,
                lambda_max,
                workspace_bound,
                started,
            )));
            continue;
        }

        // Snapshot warm-start state so a nonconvergent penalty never corrupts subsequent steps.
        let snap_beta = beta.clone();
        let snap_intercept = intercept_delta;
        let snap_residual = residual.clone();
        let snap_wr = wr.clone();

        for (k, &bk) in beta.iter().enumerate() {
            if !gram_cache.in_set[k] && (bk != 0.0 || basis.cols[k].dot_slice(&wr).abs() > lambda) {
                gram_cache.activate(k, basis, &wr_orig, &w.values);
            }
        }

        let mut converged = None;
        for iter in 1..=max_iter {
            r.active()?;
            // Solve the current active-set subproblem via O(A^2) coordinate descent using the
            // cached active Gram matrix, then reconstruct residuals once without drift.
            let active_n = gram_cache.cols.len();
            if active_n > 0 {
                let inner_limit = (max_iter.saturating_mul(8)).clamp(500, 4000);
                for _ in 0..inner_limit {
                    let next_int = -gram_cache
                        .cols
                        .iter()
                        .zip(&gram_cache.w_sum)
                        .map(|(&kb, &wb)| wb * beta[kb])
                        .sum::<f64>();
                    let mut max_step = (next_int - intercept_delta).abs();
                    intercept_delta = next_int;

                    for a in 0..active_n {
                        let ka = gram_cache.cols[a];
                        let wa = gram_cache.w_sum[a];
                        let g_row = &gram_cache.gram[a];
                        let mut cross = wa * intercept_delta;
                        for (b, &kb) in gram_cache.cols.iter().enumerate() {
                            if b != a {
                                cross += g_row[b] * beta[kb];
                            }
                        }
                        let z = gram_cache.y_dot[a] - cross;
                        let next = {
                            let s = soft_threshold(z, lambda);
                            if s == 0.0 {
                                0.0
                            } else {
                                s / (wa + l2)
                            }
                        };
                        let change = next - beta[ka];
                        if change != 0.0 {
                            beta[ka] = next;
                            max_step = max_step.max(change.abs());
                        }
                    }
                    if max_step <= tol * 0.01 {
                        break;
                    }
                }
                // Final exact intercept alignment on active set.
                intercept_delta = -gram_cache
                    .cols
                    .iter()
                    .zip(&gram_cache.w_sum)
                    .map(|(&kb, &wb)| wb * beta[kb])
                    .sum::<f64>();
            }

            for i in 0..n {
                residual[i] = if w.values[i] > 0.0 {
                    y_centered[i] - intercept_delta
                } else {
                    0.0
                };
            }
            for &ka in &gram_cache.cols {
                let bk = beta[ka];
                if bk != 0.0 {
                    let idx = basis.cols[ka].indices.as_deref().expect("active indices");
                    for &i in idx {
                        residual[i as usize] -= bk;
                    }
                }
            }
            for i in 0..n {
                wr[i] = w.values[i] * residual[i];
            }

            let wr_abs_sum: f64 = wr.iter().map(|v| v.abs()).sum();
            let g0 = wr.iter().sum::<f64>().abs();
            let mut absolute = g0;
            let mut relative = g0 / (1.0 + wr_abs_sum);

            let mut to_activate = Vec::new();
            for included in [true, false] {
                if !included && relative > tol {
                    break;
                }
                for (k, col) in basis.cols.iter().enumerate() {
                    if gram_cache.in_set[k] != included {
                        continue;
                    }
                    let s = col.dot_slice(&wr);
                    let g = l2 * beta[k] - s;
                    let violation = if beta[k] == 0.0 {
                        (g.abs() - lambda).max(0.0)
                    } else {
                        (g + lambda * beta[k].signum()).abs()
                    };
                    let scale = 1.0 + lambda + (l2 * beta[k]).abs() + wr_abs_sum;
                    finite(&[g, scale, violation])?;
                    absolute = absolute.max(violation);
                    relative = relative.max(violation / scale);
                    if !included && violation > tol * scale {
                        to_activate.push(k);
                    }
                }
            }
            for k in to_activate {
                gram_cache.activate(k, basis, &wr_orig, &w.values);
            }

            if relative <= tol {
                let loss = 0.5
                    * residual
                        .iter()
                        .zip(&w.values)
                        .map(|(&e, &wi)| wi * e * e)
                        .sum::<f64>()
                    + lambda * beta.iter().map(|x| x.abs()).sum::<f64>()
                    + 0.5 * l2 * inner(&beta, &beta);
                finite(&[loss])?;
                converged = Some((iter, loss, absolute, relative));
                break;
            }
        }

        if let Some((iter, loss, absolute, relative)) = converged {
            outcomes.push(Ok(build_fitted_hal(
                r,
                w,
                None,
                basis,
                cfg,
                lambda,
                intercept_delta,
                &beta,
                Some((y_anchor, y_delta_mean)),
                false,
                iter,
                loss,
                absolute,
                relative,
                lambda_max,
                workspace_bound,
                started,
            )));
        } else {
            beta = snap_beta;
            intercept_delta = snap_intercept;
            residual = snap_residual;
            wr = snap_wr;
            outcomes.push(Err(FitError {
                task_identity: r.task_identity.into(),
                failure: Failure::DidNotConverge,
            }));
        }
    }

    Ok(outcomes)
}

fn logistic_objective(
    y: &[f64],
    w: &[f64],
    eta: &[f64],
    beta: &[f64],
    lambda: f64,
    l2: f64,
) -> f64 {
    let mut nll = 0.0;
    for i in 0..y.len() {
        let wi = w[i];
        if wi > 0.0 {
            let e = eta[i];
            let log1p_exp = if e > 0.0 {
                e + (-e).exp().ln_1p()
            } else {
                e.exp().ln_1p()
            };
            nll += wi * (log1p_exp - y[i] * e);
        }
    }
    nll + lambda * beta.iter().map(|x| x.abs()).sum::<f64>() + 0.5 * l2 * inner(beta, beta)
}

#[allow(clippy::too_many_arguments)]
fn solve_logistic_path(
    r: &FitRequest<'_>,
    w: &Weights,
    classes: &Classes,
    basis: &mut HalBasis,
    penalties: &[f64],
    cfg: &HalConfig,
    lambda_max: f64,
    workspace_bound: usize,
    started: Instant,
) -> Result<Vec<FitOutcome>, Failure> {
    let n = r.features.rows();
    let m = basis.cols.len();
    let l2 = cfg.l2_stabilizer;
    let tol = r.controls.tolerance;
    let max_iter = r.controls.max_iterations;

    let p0 = classes.mass[0].clamp(1e-12, 1.0 - 1e-12);
    let mut intercept = (p0 / (1.0 - p0)).ln();
    let mut beta = vec![0.0; m];
    let mut eta = vec![intercept; n];
    let mut active = vec![false; m];
    let mut g_vec = vec![0.0; n];
    let mut h_vec = vec![0.0; n];
    let mut r_h = vec![0.0; n];
    let mut d_beta = vec![0.0; m];
    let mut d_eta = vec![0.0; n];
    let mut trial_eta = vec![0.0; n];
    let mut trial_beta = vec![0.0; m];
    let mut outcomes = Vec::with_capacity(penalties.len());

    for &lambda in penalties {
        r.active()?;
        if m == 0 {
            let loss = logistic_objective(r.response, &w.values, &eta, &beta, lambda, l2);
            outcomes.push(Ok(build_fitted_hal(
                r,
                w,
                Some(classes),
                basis,
                cfg,
                lambda,
                intercept,
                &beta,
                None,
                true,
                0,
                loss,
                0.0,
                0.0,
                lambda_max,
                workspace_bound,
                started,
            )));
            continue;
        }

        let snap_intercept = intercept;
        let snap_beta = beta.clone();
        let snap_eta = eta.clone();

        let mut converged = None;
        for iter in 1..=max_iter {
            r.active()?;
            let mut g_abs_sum = 0.0;
            let mut g_sum = 0.0;
            let mut h_sum = 0.0;
            for i in 0..n {
                let wi = w.values[i];
                if wi > 0.0 {
                    let p = sigmoid(eta[i]);
                    let gi = wi * (r.response[i] - p);
                    let hi = wi * (p * (1.0 - p)).max(1e-5);
                    g_vec[i] = gi;
                    h_vec[i] = hi;
                    g_sum += gi;
                    g_abs_sum += gi.abs();
                    h_sum += hi;
                } else {
                    g_vec[i] = 0.0;
                    h_vec[i] = 0.0;
                }
            }

            // Check exact logistic KKT conditions and activate violating basis terms.
            let g0 = g_sum.abs();
            let mut absolute = g0;
            let mut relative = g0 / (1.0 + g_abs_sum);
            for (k, col) in basis.cols.iter_mut().enumerate() {
                let s = col.dot_slice(&g_vec);
                let g = l2 * beta[k] - s;
                let violation = if beta[k] == 0.0 {
                    (g.abs() - lambda).max(0.0)
                } else {
                    (g + lambda * beta[k].signum()).abs()
                };
                let scale = 1.0 + lambda + (l2 * beta[k]).abs() + g_abs_sum;
                finite(&[g, scale, violation])?;
                absolute = absolute.max(violation);
                relative = relative.max(violation / scale);
                if !active[k] && (beta[k] != 0.0 || violation > tol * scale) {
                    active[k] = true;
                    col.ensure_indices();
                }
            }

            let cur_obj = logistic_objective(r.response, &w.values, &eta, &beta, lambda, l2);
            finite(&[cur_obj])?;
            if relative <= tol {
                converged = Some((iter, cur_obj, absolute, relative));
                break;
            }

            // Solve proximal-Newton quadratic subproblem on the active set via coordinate descent.
            r_h.copy_from_slice(&g_vec);
            d_beta.fill(0.0);
            d_eta.fill(0.0);
            let mut d0 = 0.0_f64;

            for _ in 0..16 {
                let rhs0: f64 = r_h.iter().sum();
                let step0 = rhs0 / h_sum.max(1e-12);
                if step0 != 0.0 {
                    d0 += step0;
                    for i in 0..n {
                        if h_vec[i] > 0.0 {
                            d_eta[i] += step0;
                            r_h[i] -= h_vec[i] * step0;
                        }
                    }
                }
                let mut max_delta = step0.abs();
                for (k, col) in basis.cols.iter().enumerate() {
                    if !active[k] {
                        continue;
                    }
                    let idx = col.indices.as_deref().expect("active indices");
                    let mut rh_k = 0.0;
                    let mut h_k = 0.0;
                    for &i in idx {
                        let ii = i as usize;
                        rh_k += r_h[ii];
                        h_k += h_vec[ii];
                    }
                    let cur_b = beta[k] + d_beta[k];
                    let z = rh_k + h_k * cur_b;
                    let next_b = {
                        let s = soft_threshold(z, lambda);
                        if s == 0.0 {
                            0.0
                        } else {
                            s / (h_k + l2).max(1e-12)
                        }
                    };
                    let delta = next_b - cur_b;
                    if delta != 0.0 {
                        d_beta[k] += delta;
                        max_delta = max_delta.max(delta.abs());
                        for &i in idx {
                            let ii = i as usize;
                            d_eta[ii] += delta;
                            r_h[ii] -= h_vec[ii] * delta;
                        }
                    }
                }
                if max_delta <= tol * 0.1 {
                    break;
                }
            }

            // Proximal-Newton Armijo backtracking line search on the exact penalised logistic objective.
            let mut dir_smooth = -g_sum * d0;
            let mut l1_cur = 0.0;
            let mut l1_next = 0.0;
            for (k, col) in basis.cols.iter().enumerate() {
                if active[k] && d_beta[k] != 0.0 {
                    let gk = l2 * beta[k] - col.dot_slice(&g_vec);
                    dir_smooth += gk * d_beta[k];
                }
                l1_cur += beta[k].abs();
                l1_next += (beta[k] + d_beta[k]).abs();
            }
            let delta_q = dir_smooth + lambda * (l1_next - l1_cur);
            let armijo_slope = if delta_q < 0.0 { 1e-4 * delta_q } else { 0.0 };
            let mut step = 1.0;
            let mut accepted = false;
            for _ in 0..30 {
                for i in 0..n {
                    trial_eta[i] = eta[i] + step * d_eta[i];
                }
                for k in 0..m {
                    trial_beta[k] = beta[k] + step * d_beta[k];
                }
                let trial_obj =
                    logistic_objective(r.response, &w.values, &trial_eta, &trial_beta, lambda, l2);
                if trial_obj.is_finite()
                    && trial_obj <= cur_obj + step * armijo_slope + 1e-13 * cur_obj.abs().max(1.0)
                {
                    intercept += step * d0;
                    eta.copy_from_slice(&trial_eta);
                    beta.copy_from_slice(&trial_beta);
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        if let Some((iter, loss, absolute, relative)) = converged {
            outcomes.push(Ok(build_fitted_hal(
                r,
                w,
                Some(classes),
                basis,
                cfg,
                lambda,
                intercept,
                &beta,
                None,
                true,
                iter,
                loss,
                absolute,
                relative,
                lambda_max,
                workspace_bound,
                started,
            )));
        } else {
            intercept = snap_intercept;
            beta = snap_beta;
            eta = snap_eta;
            outcomes.push(Err(FitError {
                task_identity: r.task_identity.into(),
                failure: Failure::DidNotConverge,
            }));
        }
    }

    Ok(outcomes)
}
