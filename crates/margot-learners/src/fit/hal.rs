use super::*;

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
    /// Maximum interior weighted-quantile knots per feature for 1D indicator basis functions.
    pub max_knots_1d: usize,
    /// Maximum coarse interior knots per screened feature for 2D tensor interactions.
    pub max_knots_2d: usize,
    /// Maximum number of top features screened into 2D interactions.
    pub screen_features: usize,
    /// Maximum number of retained 2D interaction basis functions (ranked by marginal score).
    pub max_2d_basis: usize,
    /// Minimum positive-weight support fraction in `(0, 0.5)` for continuous/2D indicators.
    pub min_support: f64,
    /// Small L2 ridge stabiliser (`>= 0.0`) to keep collinear indicator systems strictly convex.
    pub l2_stabilizer: f64,
    /// Auto-scaled penalty ratio path length when `penalty_grid` is omitted (`0` = fixed `controls.penalty`).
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
            n_lambda: 16,
            lambda_min_ratio: 5e-3,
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

    /// Data-independent decreasing log-spaced penalty ratios from `1.0` down to `lambda_min_ratio`.
    pub fn ratio_grid(&self) -> Result<Vec<f64>, Failure> {
        self.validate()?;
        if self.n_lambda < 2 {
            return Err(Failure::InvalidControls);
        }
        let n_lam = self.n_lambda;
        let log_ratio = self.lambda_min_ratio.ln();
        let mut ratios = Vec::with_capacity(n_lam);
        for i in 0..n_lam {
            let r = if i == 0 {
                1.0
            } else {
                let frac = i as f64 / (n_lam - 1) as f64;
                (frac * log_ratio).exp()
            };
            if r.is_finite() && r > 0.0 && ratios.last().is_none_or(|&prev: &f64| r < prev) {
                ratios.push(r);
            }
        }
        if ratios.len() < 2 {
            return Err(Failure::InvalidControls);
        }
        Ok(ratios)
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

struct PreparedHal {
    binary: bool,
    w: Weights,
    uniform_w: Option<f64>,
    classes: Option<Classes>,
    y_anchor: f64,
    y_delta_mean: f64,
    basis: HalBasis,
    lambda_max: f64,
}

impl WeightedHalLearner {
    fn prepare(&self, r: &FitRequest<'_>) -> Result<PreparedHal, Failure> {
        self.config.validate()?;
        validate_request(r)?;
        let binary = match r.response_kind {
            ResponseKind::Real => false,
            ResponseKind::Binary => true,
            ResponseKind::Categorical(_) => return Err(Failure::UnsupportedResponse),
        };
        let w = Weights::new(r.case_weights, r.features.rows())?;
        let mut first_pos = None;
        let mut is_uniform = true;
        for &wi in &w.values {
            if wi > 0.0 {
                match first_pos {
                    None => first_pos = Some(wi),
                    Some(w0) if (wi - w0).abs() > 1e-15 * w0 => {
                        is_uniform = false;
                        break;
                    }
                    _ => {}
                }
            }
        }
        let uniform_w = is_uniform.then_some(first_pos.unwrap_or(0.0));
        let classes = if binary {
            let cls = Classes::new(r, &w)?;
            if cls.observed_count() < 2 {
                let observed = u8::from(cls.counts[0] > 0);
                return Err(Failure::OneClassBinary { observed });
            }
            Some(cls)
        } else {
            None
        };
        let (y_anchor, y_delta_mean, wr_init) =
            initial_weighted_residuals(r, &w, binary, classes.as_ref())?;
        let basis = HalBasis::build(r, &w, &wr_init, &self.config)?;
        let lambda_max = basis.lambda_max(&wr_init);
        Ok(PreparedHal {
            binary,
            w,
            uniform_w,
            classes,
            y_anchor,
            y_delta_mean,
            basis,
            lambda_max,
        })
    }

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
        if folds < 2 {
            return Err(Failure::InvalidControls);
        }
        let ratios = self.config.ratio_grid()?;
        let prep = self.prepare(&r)?;
        if !prep.lambda_max.is_finite() || prep.lambda_max <= 0.0 {
            return Ok(None);
        }
        let mut penalties = Vec::with_capacity(ratios.len());
        for &ratio in &ratios {
            let lam = prep.lambda_max * ratio;
            if lam.is_finite() && lam > 0.0 && penalties.last().is_none_or(|&prev: &f64| lam < prev)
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
        let outcomes = self
            .solve_path(r, penalties, false)
            .map_err(|failure| FitError {
                task_identity: r.task_identity.into(),
                failure,
            })?;
        Ok(outcomes.into_iter())
    }

    /// Warm-start along `penalties[0..=target_idx]` and return the model at `target_idx`.
    pub fn fit_to_penalty_index(
        &self,
        r: FitRequest<'_>,
        penalties: &[f64],
        target_idx: usize,
    ) -> FitOutcome {
        let prefix = penalties.get(..=target_idx).ok_or_else(|| FitError {
            task_identity: r.task_identity.into(),
            failure: Failure::InvalidControls,
        })?;
        let mut outcomes = self
            .solve_path(r, prefix, true)
            .map_err(|failure| FitError {
                task_identity: r.task_identity.into(),
                failure,
            })?;
        outcomes.pop().unwrap_or_else(|| {
            Err(FitError {
                task_identity: r.task_identity.into(),
                failure: Failure::InvalidControls,
            })
        })
    }

    /// Evaluate prespecified decreasing ratios `lambda_j / lambda_max` strictly on `r`,
    /// computing `lambda_max` from `r` alone (zero validation leakage).
    pub fn auto_ratio_fits<'a>(
        &'a self,
        r: FitRequest<'a>,
        ratios: &'a [f64],
    ) -> Result<impl Iterator<Item = FitOutcome> + 'a, FitError> {
        let outcomes = self
            .solve_ratio_path(r, ratios, false)
            .map_err(|failure| FitError {
                task_identity: r.task_identity.into(),
                failure,
            })?;
        Ok(outcomes.into_iter())
    }

    /// Warm-start along `ratios[0..=target_idx]` (scaled by `r`'s own `lambda_max`) and
    /// return the final model at `target_idx`.
    pub fn fit_to_ratio_index(
        &self,
        r: FitRequest<'_>,
        ratios: &[f64],
        target_idx: usize,
    ) -> FitOutcome {
        let prefix = ratios.get(..=target_idx).ok_or_else(|| FitError {
            task_identity: r.task_identity.into(),
            failure: Failure::InvalidControls,
        })?;
        let mut outcomes = self
            .solve_ratio_path(r, prefix, true)
            .map_err(|failure| FitError {
                task_identity: r.task_identity.into(),
                failure,
            })?;
        outcomes.pop().unwrap_or_else(|| {
            Err(FitError {
                task_identity: r.task_identity.into(),
                failure: Failure::InvalidControls,
            })
        })
    }

    fn solve_ratio_path(
        &self,
        r: FitRequest<'_>,
        ratios: &[f64],
        keep_last_only: bool,
    ) -> Result<Vec<FitOutcome>, Failure> {
        let started = Instant::now();
        if ratios.is_empty()
            || ratios.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || ratios.windows(2).any(|v| v[0] <= v[1])
        {
            return Err(Failure::InvalidControls);
        }
        let mut prep = self.prepare(&r)?;
        let penalties: Vec<f64> = if !prep.lambda_max.is_finite() || prep.lambda_max <= 0.0 {
            // Constant response or empty basis: intercept-only at every ratio.
            ratios.to_vec()
        } else {
            ratios
                .iter()
                .map(|&ratio| {
                    let lam = prep.lambda_max * ratio;
                    if lam.is_finite() && lam > 0.0 {
                        lam
                    } else {
                        f64::MIN_POSITIVE
                    }
                })
                .collect()
        };
        self.solve_prepared(&r, &mut prep, &penalties, keep_last_only, started)
    }

    fn solve_path(
        &self,
        r: FitRequest<'_>,
        penalties: &[f64],
        keep_last_only: bool,
    ) -> Result<Vec<FitOutcome>, Failure> {
        let started = Instant::now();
        if penalties.is_empty()
            || penalties.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || penalties.windows(2).any(|v| v[0] <= v[1])
        {
            return Err(Failure::InvalidControls);
        }
        let mut prep = self.prepare(&r)?;
        self.solve_prepared(&r, &mut prep, penalties, keep_last_only, started)
    }

    fn solve_prepared(
        &self,
        r: &FitRequest<'_>,
        prep: &mut PreparedHal,
        penalties: &[f64],
        keep_last_only: bool,
        started: Instant,
    ) -> Result<Vec<FitOutcome>, Failure> {
        let n = r.features.rows();
        let output_models = if keep_last_only { 1 } else { penalties.len() };
        let base_bytes = prep
            .basis
            .base_workspace_bytes(n, prep.binary, output_models);
        if base_bytes > r.workspace_bytes {
            return Err(Failure::WorkspaceExceeded);
        }
        if prep.binary {
            solve_logistic_path(
                r,
                &prep.w,
                prep.classes.as_ref().expect("binary classes"),
                &mut prep.basis,
                penalties,
                &self.config,
                prep.lambda_max,
                base_bytes,
                keep_last_only,
                started,
            )
        } else {
            solve_gaussian_path(
                r,
                &prep.w,
                prep.uniform_w,
                prep.y_anchor,
                prep.y_delta_mean,
                &mut prep.basis,
                penalties,
                &self.config,
                prep.lambda_max,
                base_bytes,
                keep_last_only,
                started,
            )
        }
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

fn binary_null_intercept(cls: &Classes) -> Result<f64, Failure> {
    let p1 = cls.mass[0];
    let p0 = cls.mass[1];
    if !p1.is_finite() || !p0.is_finite() || p1 <= 0.0 || p0 <= 0.0 {
        return Err(Failure::NumericalFailure);
    }
    let intercept = p1.ln() - p0.ln();
    finite(&[intercept])?;
    Ok(intercept)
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
        let intercept = binary_null_intercept(cls)?;
        let p0 = sigmoid(intercept);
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

/// Shared KKT violation calculation for one basis coefficient under L1 + L2 penalty.
#[inline]
fn coeff_kkt_violation(
    dot_wr: f64,
    beta_k: f64,
    lambda: f64,
    l2: f64,
    grad_abs_sum: f64,
) -> Result<(f64, f64), Failure> {
    let g = l2 * beta_k - dot_wr;
    let violation = if beta_k == 0.0 {
        (g.abs() - lambda).max(0.0)
    } else {
        (g + lambda * beta_k.signum()).abs()
    };
    let scale = 1.0 + lambda + (l2 * beta_k).abs() + grad_abs_sum;
    finite(&[g, scale, violation])?;
    Ok((violation, scale))
}

struct BasisColumn {
    feature_a: usize,
    cut_a: f64,
    feature_b: Option<(usize, f64)>,
    bits: Vec<u64>,
    weight_sum: f64,
    nnz: usize,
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

    fn ensure_indices(&mut self, live_bytes: &mut usize, limit: usize) -> Result<&[u32], Failure> {
        if self.indices.is_none() {
            let add_bytes = self.nnz.saturating_mul(std::mem::size_of::<u32>());
            if live_bytes.saturating_add(add_bytes) > limit {
                return Err(Failure::WorkspaceExceeded);
            }
            let mut idx = Vec::with_capacity(self.nnz);
            for (w_idx, &word) in self.bits.iter().enumerate() {
                let mut m = word;
                let base = w_idx << 6;
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    idx.push((base + tz) as u32);
                    m &= m - 1;
                }
            }
            *live_bytes = live_bytes.saturating_add(add_bytes);
            self.indices = Some(idx);
        }
        Ok(self.indices.as_deref().expect("materialised indices"))
    }
}

struct HalBasis {
    cols: Vec<BasisColumn>,
    basis_1d_count: usize,
    basis_2d_count: usize,
    words: usize,
    build_peak_bytes: usize,
}

impl HalBasis {
    fn base_workspace_bytes(&self, n: usize, binary: bool, output_models: usize) -> usize {
        let bitset_bytes = self
            .cols
            .len()
            .saturating_mul(self.words)
            .saturating_mul(std::mem::size_of::<u64>());
        let n_vecs = if binary { 11 } else { 6 };
        let solver_bytes = n
            .saturating_mul(n_vecs)
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(self.cols.len().saturating_mul(64));
        let model_bytes = output_models
            .saturating_mul(self.cols.len())
            .saturating_mul(std::mem::size_of::<HalTerm>());
        bitset_bytes
            .saturating_add(solver_bytes)
            .saturating_add(model_bytes)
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
                build_peak_bytes: 0,
            });
        }

        let bitset_col_bytes = words.saturating_mul(std::mem::size_of::<u64>());
        // Base overhead: positive-row index + gathered column + scratch vectors.
        let mut live_bytes = n
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(n.saturating_mul(std::mem::size_of::<f64>() * 3));
        if live_bytes > r.workspace_bytes {
            return Err(Failure::WorkspaceExceeded);
        }
        let mut build_peak_bytes = live_bytes;

        let pos_rows: Vec<usize> = (0..n).filter(|&i| w.values[i] > 0.0).collect();
        let w_total: f64 = pos_rows.iter().map(|&i| w.values[i]).sum();
        let mut cols: Vec<BasisColumn> = Vec::new();
        let mut per_feature_1d: Vec<Vec<usize>> = vec![Vec::new(); p];
        let mut feature_scores = vec![0.0_f64; p];

        let mut col_vals = vec![0.0_f64; n];
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(pos_rows.len());

        for j in 0..p {
            r.active()?;
            pairs.clear();
            for &i in &pos_rows {
                let v = r.features.row(i)[j];
                col_vals[i] = v;
                pairs.push((v, w.values[i]));
            }
            pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            let mut distinct = Vec::new();
            for &(v, _) in &pairs {
                if distinct.last().is_none_or(|&prev: &f64| prev != v) {
                    distinct.push(v);
                }
            }
            if distinct.len() <= 1 {
                continue;
            }
            let is_binary_feature = distinct.len() == 2;
            let cuts: Vec<f64> = if distinct.len() <= cfg.max_knots_1d + 1 {
                distinct[1..].to_vec()
            } else {
                // Weighted empirical quantiles so skewed survey/IPW weights and
                // zero-inflated point masses at the minimum are represented faithfully.
                let mut out = Vec::with_capacity(cfg.max_knots_1d);
                let mut cum = 0.0;
                let mut p_idx = 0usize;
                for k in 1..=cfg.max_knots_1d {
                    let target = (k as f64 / (cfg.max_knots_1d + 1) as f64) * w_total;
                    while p_idx + 1 < pairs.len() && cum + pairs[p_idx].1 < target {
                        cum += pairs[p_idx].1;
                        p_idx += 1;
                    }
                    let c = pairs[p_idx].0;
                    if c > distinct[0] && out.last().is_none_or(|&prev: &f64| prev != c) {
                        out.push(c);
                    }
                }
                // Guard zero-inflated features whose mass at distinct[0] exceeds K/(K+1).
                if out.is_empty() {
                    out.push(distinct[1]);
                }
                out
            };

            // Preserve distinct predictors even if two predictors coincide on training rows;
            // only deduplicate identical cuts within the same feature.
            let mut last_bits_for_feature: Option<Vec<u64>> = None;
            for cut in cuts {
                if live_bytes.saturating_add(bitset_col_bytes) > r.workspace_bytes {
                    return Err(Failure::WorkspaceExceeded);
                }
                let mut bits = vec![0u64; words];
                let mut w_sum = 0.0;
                let mut nnz = 0usize;
                for &i in &pos_rows {
                    if col_vals[i] >= cut {
                        bits[i >> 6] |= 1u64 << (i & 63);
                        w_sum += w.values[i];
                        nnz += 1;
                    }
                }
                let ok_support = if is_binary_feature {
                    w_sum > 0.0 && w_sum < w_total
                } else {
                    w_sum >= cfg.min_support * w_total && w_sum <= (1.0 - cfg.min_support) * w_total
                };
                if !ok_support || last_bits_for_feature.as_ref() == Some(&bits) {
                    continue;
                }
                let col = BasisColumn {
                    feature_a: j,
                    cut_a: cut,
                    feature_b: None,
                    bits,
                    weight_sum: w_sum,
                    nnz,
                    indices: None,
                };
                let denom = (w_sum * (w_total - w_sum).max(0.0)).sqrt();
                if denom > 0.0 {
                    let s = col.dot_slice(wr_init).abs() / denom;
                    if s.is_finite() && s > feature_scores[j] {
                        feature_scores[j] = s;
                    }
                }
                last_bits_for_feature = Some(col.bits.clone());
                let idx = cols.len();
                cols.push(col);
                live_bytes = live_bytes.saturating_add(bitset_col_bytes);
                per_feature_1d[j].push(idx);
            }
        }
        let basis_1d_count = cols.len();

        let mut basis_2d_count = 0usize;
        if cfg.max_degree >= 2 && cfg.max_2d_basis > 0 && cfg.screen_features > 0 && p >= 2 {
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

            // Score 2D pairs without allocating bitsets; materialise bitsets only for the
            // top max_2d_basis retained interactions so peak screening RAM stays O(1).
            #[derive(Clone, Copy)]
            struct Cand2D {
                score: f64,
                ia: usize,
                ib: usize,
                weight_sum: f64,
                nnz: usize,
            }
            let mut actual_pairs = 0usize;
            for ii in 0..coarse.len() {
                let la = coarse[ii].1.len();
                for (_, cols_b) in &coarse[ii + 1..] {
                    actual_pairs = actual_pairs.saturating_add(la.saturating_mul(cols_b.len()));
                }
            }
            let cand_bytes = actual_pairs.saturating_mul(std::mem::size_of::<Cand2D>());
            let screen_peak = live_bytes.saturating_add(cand_bytes);
            if screen_peak > r.workspace_bytes {
                return Err(Failure::WorkspaceExceeded);
            }
            build_peak_bytes = build_peak_bytes.max(screen_peak);
            let mut cands: Vec<Cand2D> = Vec::with_capacity(actual_pairs);
            let uniform_w = {
                let first = pos_rows.first().map(|&i| w.values[i]).unwrap_or(0.0);
                pos_rows
                    .iter()
                    .all(|&i| (w.values[i] - first).abs() <= 1e-15 * first)
                    .then_some(first)
            };
            let min_sup_w = cfg.min_support * w_total;
            let max_sup_w = (1.0 - cfg.min_support) * w_total;

            for ii in 0..coarse.len() {
                r.active()?;
                let (_, ref cols_a) = coarse[ii];
                for (_, cols_b) in &coarse[ii + 1..] {
                    for &ia in cols_a {
                        let bits_a = &cols[ia].bits;
                        for &ib in cols_b {
                            let bits_b = &cols[ib].bits;
                            let (w_sum, wr_sum, nnz) = if let Some(uw) = uniform_w {
                                // Fast popcnt support check before scanning wr_init.
                                let mut cnt = 0usize;
                                for wi in 0..words {
                                    cnt += (bits_a[wi] & bits_b[wi]).count_ones() as usize;
                                }
                                let ws = cnt as f64 * uw;
                                if ws < min_sup_w || ws > max_sup_w {
                                    continue;
                                }
                                let mut wrs = 0.0;
                                for wi in 0..words {
                                    let mut m = bits_a[wi] & bits_b[wi];
                                    let base = wi << 6;
                                    while m != 0 {
                                        let tz = m.trailing_zeros() as usize;
                                        wrs += wr_init[base + tz];
                                        m &= m - 1;
                                    }
                                }
                                (ws, wrs, cnt)
                            } else {
                                let mut ws = 0.0;
                                let mut wrs = 0.0;
                                let mut cnt = 0usize;
                                for wi in 0..words {
                                    let mut m = bits_a[wi] & bits_b[wi];
                                    let base = wi << 6;
                                    while m != 0 {
                                        let tz = m.trailing_zeros() as usize;
                                        let row = base + tz;
                                        ws += w.values[row];
                                        wrs += wr_init[row];
                                        cnt += 1;
                                        m &= m - 1;
                                    }
                                }
                                if ws < min_sup_w || ws > max_sup_w {
                                    continue;
                                }
                                (ws, wrs, cnt)
                            };
                            let denom = (w_sum * (w_total - w_sum).max(0.0)).sqrt();
                            let score = if denom > 0.0 {
                                (wr_sum.abs() / denom).max(0.0)
                            } else {
                                0.0
                            };
                            cands.push(Cand2D {
                                score,
                                ia,
                                ib,
                                weight_sum: w_sum,
                                nnz,
                            });
                        }
                    }
                }
            }

            cands.sort_by(|x, y| {
                y.score
                    .total_cmp(&x.score)
                    .then_with(|| cols[x.ia].feature_a.cmp(&cols[y.ia].feature_a))
                    .then_with(|| cols[x.ia].cut_a.total_cmp(&cols[y.ia].cut_a))
                    .then_with(|| cols[x.ib].feature_a.cmp(&cols[y.ib].feature_a))
                    .then_with(|| cols[x.ib].cut_a.total_cmp(&cols[y.ib].cut_a))
            });
            cands.truncate(cfg.max_2d_basis);

            let needed_2d_bytes = cands.len().saturating_mul(bitset_col_bytes);
            let post_2d = live_bytes.saturating_add(needed_2d_bytes);
            if post_2d > r.workspace_bytes {
                return Err(Failure::WorkspaceExceeded);
            }
            live_bytes = post_2d;
            build_peak_bytes = build_peak_bytes.max(live_bytes);
            basis_2d_count = cands.len();
            cols.reserve(basis_2d_count);
            for c in cands {
                let fa = cols[c.ia].feature_a;
                let cut_a = cols[c.ia].cut_a;
                let fb = cols[c.ib].feature_a;
                let cut_b = cols[c.ib].cut_a;
                let mut bits = Vec::with_capacity(words);
                for wi in 0..words {
                    bits.push(cols[c.ia].bits[wi] & cols[c.ib].bits[wi]);
                }
                cols.push(BasisColumn {
                    feature_a: fa,
                    cut_a,
                    feature_b: Some((fb, cut_b)),
                    bits,
                    weight_sum: c.weight_sum,
                    nnz: c.nnz,
                    indices: None,
                });
            }
        }

        build_peak_bytes = build_peak_bytes.max(live_bytes);
        Ok(Self {
            cols,
            basis_1d_count,
            basis_2d_count,
            words,
            build_peak_bytes,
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
            workspace_bound_bytes: workspace_bound.max(basis.build_peak_bytes),
            elapsed_seconds: started.elapsed().as_secs_f64(),
            random_stream: r.random_stream,
            threads: 1,
        },
    }
}

fn dot_bitset_and(a: &[u64], b: &[u64], values: &[f64], uniform_w: Option<f64>) -> f64 {
    if let Some(uw) = uniform_w {
        let mut count = 0u64;
        for (&wa, &wb) in a.iter().zip(b) {
            count += u64::from((wa & wb).count_ones());
        }
        return count as f64 * uw;
    }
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

    #[allow(clippy::too_many_arguments)]
    fn activate(
        &mut self,
        r: &FitRequest<'_>,
        k: usize,
        basis: &mut HalBasis,
        wr_orig: &[f64],
        weights: &[f64],
        uniform_w: Option<f64>,
        live_bytes: &mut usize,
    ) -> Result<(), Failure> {
        if self.in_set[k] {
            return Ok(());
        }
        r.active()?;
        let a = self.cols.len();
        let gram_add = (2 * a + 1).saturating_mul(std::mem::size_of::<f64>());
        let idx_add = if basis.cols[k].indices.is_none() {
            basis.cols[k].nnz.saturating_mul(std::mem::size_of::<u32>())
        } else {
            0
        };
        if live_bytes.saturating_add(gram_add).saturating_add(idx_add) > r.workspace_bytes {
            return Err(Failure::WorkspaceExceeded);
        }
        basis.cols[k].ensure_indices(live_bytes, r.workspace_bytes)?;
        *live_bytes = live_bytes.saturating_add(gram_add);
        self.in_set[k] = true;

        let c_a = basis.cols[k].dot_slice(wr_orig);
        let w_a = basis.cols[k].weight_sum;
        let feat_a = basis.cols[k].feature_a;
        let is_1d_a = basis.cols[k].feature_b.is_none();
        let mut row = Vec::with_capacity(a + 1);
        for (b, &kb) in self.cols.iter().enumerate() {
            if b & 63 == 63 {
                r.active()?;
            }
            // Exact O(1) overlap for nested 1D cuts on the same feature.
            let g_ab = if is_1d_a
                && basis.cols[kb].feature_b.is_none()
                && basis.cols[kb].feature_a == feat_a
            {
                w_a.min(basis.cols[kb].weight_sum)
            } else {
                dot_bitset_and(
                    &basis.cols[k].bits,
                    &basis.cols[kb].bits,
                    weights,
                    uniform_w,
                )
            };
            row.push(g_ab);
            self.gram[b].push(g_ab);
        }
        row.push(w_a);
        self.cols.push(k);
        self.y_dot.push(c_a);
        self.w_sum.push(w_a);
        self.gram.push(row);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_gaussian_path(
    r: &FitRequest<'_>,
    w: &Weights,
    uniform_w: Option<f64>,
    y_anchor: f64,
    y_delta_mean: f64,
    basis: &mut HalBasis,
    penalties: &[f64],
    cfg: &HalConfig,
    lambda_max: f64,
    base_bytes: usize,
    keep_last_only: bool,
    started: Instant,
) -> Result<Vec<FitOutcome>, Failure> {
    let n = r.features.rows();
    let m = basis.cols.len();
    let l2 = cfg.l2_stabilizer;
    let tol = r.controls.tolerance;
    let max_iter = r.controls.max_iterations;

    let w_total: f64 = w.values.iter().sum();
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
    let wr_orig_sum: f64 = wr_orig.iter().sum();

    let mut beta = vec![0.0; m];
    let mut intercept_delta = wr_orig_sum / w_total;
    let mut residual: Vec<f64> = (0..n)
        .map(|i| {
            if w.values[i] > 0.0 {
                y_centered[i] - intercept_delta
            } else {
                0.0
            }
        })
        .collect();
    let mut wr: Vec<f64> = (0..n).map(|i| w.values[i] * residual[i]).collect();
    let mut gram_cache = ActiveGram::new(m);
    let mut live_bytes = base_bytes;
    let mut g_act: Vec<f64> = Vec::new();
    let mut outcomes = Vec::with_capacity(if keep_last_only { 1 } else { penalties.len() });

    for (p_idx, &lambda) in penalties.iter().enumerate() {
        r.active()?;
        let emit_this = !keep_last_only || p_idx + 1 == penalties.len();
        if m == 0 {
            let loss = 0.5
                * residual
                    .iter()
                    .zip(&w.values)
                    .map(|(&e, &wi)| wi * e * e)
                    .sum::<f64>();
            let wr_abs_sum: f64 = wr.iter().map(|v| v.abs()).sum();
            let g0 = wr.iter().sum::<f64>().abs();
            let rel = g0 / (1.0 + wr_abs_sum);
            if emit_this {
                if finite(&[loss, g0, rel]).is_err() {
                    outcomes.push(Err(FitError {
                        task_identity: r.task_identity.into(),
                        failure: Failure::NumericalFailure,
                    }));
                } else {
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
                        0,
                        loss,
                        g0,
                        rel,
                        lambda_max,
                        live_bytes,
                        started,
                    )));
                }
            }
            continue;
        }

        // Snapshot warm-start state so a nonconvergent/nonfinite penalty never corrupts later steps.
        let snap_beta = beta.clone();
        let snap_intercept = intercept_delta;
        let snap_residual = residual.clone();
        let snap_wr = wr.clone();

        // Gradually activate top-K violating inactive columns so ActiveGram stays compact.
        const MAX_ACTIVATE_PER_ITER: usize = 64;
        {
            let mut initial_viol: Vec<(f64, usize)> = Vec::new();
            for (k, &bk) in beta.iter().enumerate() {
                if !gram_cache.in_set[k] {
                    if bk != 0.0 {
                        gram_cache.activate(
                            r,
                            k,
                            basis,
                            &wr_orig,
                            &w.values,
                            uniform_w,
                            &mut live_bytes,
                        )?;
                    } else {
                        let v = basis.cols[k].dot_slice(&wr).abs() - lambda;
                        if v > 0.0 {
                            initial_viol.push((v, k));
                        }
                    }
                }
            }
            if initial_viol.len() > MAX_ACTIVATE_PER_ITER {
                initial_viol.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                initial_viol.truncate(MAX_ACTIVATE_PER_ITER);
            }
            for (_, k) in initial_viol {
                gram_cache.activate(
                    r,
                    k,
                    basis,
                    &wr_orig,
                    &w.values,
                    uniform_w,
                    &mut live_bytes,
                )?;
            }
        }

        let mut nz_pos: Vec<usize> = Vec::new();
        let mut step_result: Result<(usize, f64, f64, f64), Failure> = Err(Failure::DidNotConverge);
        for iter in 1..=max_iter {
            r.active()?;
            let active_n = gram_cache.cols.len();
            if active_n > 0 {
                // Store g_act[a] = y_dot[a] - sum_b G[a][b] * beta[kb] (intercept factored out)
                // so every coordinate update is a pure contiguous SIMD-friendly AXPY over g_row.
                intercept_delta = (wr_orig_sum
                    - gram_cache
                        .cols
                        .iter()
                        .zip(&gram_cache.w_sum)
                        .map(|(&kb, &wb)| wb * beta[kb])
                        .sum::<f64>())
                    / w_total;
                g_act.resize(active_n, 0.0);
                for (a, ga) in g_act.iter_mut().enumerate().take(active_n) {
                    let g_row = &gram_cache.gram[a];
                    let mut fit_dot = 0.0;
                    for (b, &kb) in gram_cache.cols.iter().enumerate() {
                        let bb = beta[kb];
                        if bb != 0.0 {
                            fit_dot += g_row[b] * bb;
                        }
                    }
                    *ga = gram_cache.y_dot[a] - fit_dot;
                }

                let inner_limit = (max_iter.saturating_mul(6)).clamp(300, 2400);
                let mut sweep = 0usize;
                while sweep < inner_limit {
                    if sweep & 63 == 63 {
                        r.active()?;
                    }
                    // Full sweep over active_n to identify the current nonzero working subset.
                    let mut max_step = 0.0_f64;
                    let mut max_abs_beta = intercept_delta.abs();
                    nz_pos.clear();
                    for a in 0..active_n {
                        let ka = gram_cache.cols[a];
                        let old_b = beta[ka];
                        let wa = gram_cache.w_sum[a];
                        let grad_a = g_act[a] - wa * intercept_delta;
                        if old_b == 0.0 && grad_a.abs() <= lambda {
                            continue;
                        }
                        let z = grad_a + wa * old_b;
                        let next_b = {
                            let s = soft_threshold(z, lambda);
                            if s == 0.0 {
                                0.0
                            } else {
                                s / (wa + l2)
                            }
                        };
                        let delta = next_b - old_b;
                        if delta != 0.0 {
                            beta[ka] = next_b;
                            let d_int = -(wa * delta) / w_total;
                            intercept_delta += d_int;
                            max_step = max_step.max(delta.abs()).max(d_int.abs());
                            let g_row = &gram_cache.gram[a];
                            for (ga, &gab) in g_act.iter_mut().zip(g_row) {
                                *ga -= gab * delta;
                            }
                        }
                        if next_b != 0.0 {
                            nz_pos.push(a);
                            max_abs_beta = max_abs_beta.max(next_b.abs());
                        }
                    }
                    sweep += 1;
                    if max_step <= tol * 0.02 * (1.0 + max_abs_beta) {
                        break;
                    }
                    // Tight sub-sweeps over the nonzero subset only (Friedman-Hastie-Tibshirani).
                    if !nz_pos.is_empty() && nz_pos.len() * 4 < active_n * 3 {
                        for _ in 0..12 {
                            if sweep >= inner_limit {
                                break;
                            }
                            if sweep & 63 == 63 {
                                r.active()?;
                            }
                            let mut sub_step = 0.0_f64;
                            let mut sub_max_b = intercept_delta.abs();
                            for &a in &nz_pos {
                                let ka = gram_cache.cols[a];
                                let old_b = beta[ka];
                                let wa = gram_cache.w_sum[a];
                                let z = (g_act[a] - wa * intercept_delta) + wa * old_b;
                                let next_b = {
                                    let s = soft_threshold(z, lambda);
                                    if s == 0.0 {
                                        0.0
                                    } else {
                                        s / (wa + l2)
                                    }
                                };
                                let delta = next_b - old_b;
                                if delta != 0.0 {
                                    beta[ka] = next_b;
                                    let d_int = -(wa * delta) / w_total;
                                    intercept_delta += d_int;
                                    sub_step = sub_step.max(delta.abs()).max(d_int.abs());
                                    let g_row = &gram_cache.gram[a];
                                    for (ga, &gab) in g_act.iter_mut().zip(g_row) {
                                        *ga -= gab * delta;
                                    }
                                }
                                sub_max_b = sub_max_b.max(next_b.abs());
                            }
                            sweep += 1;
                            if sub_step <= tol * 0.02 * (1.0 + sub_max_b) {
                                break;
                            }
                        }
                    }
                }
            }

            // Recompute exact stationarity intercept unconditionally (handles active_n == 0 too).
            let active_w_dot: f64 = gram_cache
                .cols
                .iter()
                .zip(&gram_cache.w_sum)
                .map(|(&kb, &wb)| wb * beta[kb])
                .sum();
            intercept_delta = (wr_orig_sum - active_w_dot) / w_total;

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

            let mut to_activate: Vec<(f64, usize)> = Vec::new();
            let mut numeric_err = None;
            'kkt: for included in [true, false] {
                if !included && relative > tol {
                    break;
                }
                for (k, col) in basis.cols.iter().enumerate() {
                    if gram_cache.in_set[k] != included {
                        continue;
                    }
                    let s = col.dot_slice(&wr);
                    match coeff_kkt_violation(s, beta[k], lambda, l2, wr_abs_sum) {
                        Ok((violation, scale)) => {
                            absolute = absolute.max(violation);
                            relative = relative.max(violation / scale);
                            if !included && violation > tol * scale {
                                to_activate.push((violation / scale, k));
                            }
                        }
                        Err(e) => {
                            numeric_err = Some(e);
                            break 'kkt;
                        }
                    }
                }
            }
            if let Some(err) = numeric_err {
                step_result = Err(err);
                break;
            }
            if to_activate.len() > MAX_ACTIVATE_PER_ITER {
                to_activate.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                to_activate.truncate(MAX_ACTIVATE_PER_ITER);
            }
            for (_, k) in to_activate {
                gram_cache.activate(
                    r,
                    k,
                    basis,
                    &wr_orig,
                    &w.values,
                    uniform_w,
                    &mut live_bytes,
                )?;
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
                if finite(&[loss, absolute, relative]).is_err() {
                    step_result = Err(Failure::NumericalFailure);
                } else {
                    step_result = Ok((iter, loss, absolute, relative));
                }
                break;
            }
        }

        match step_result {
            Ok((iter, loss, absolute, relative)) => {
                if emit_this {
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
                        live_bytes,
                        started,
                    )));
                }
            }
            Err(failure) => {
                beta = snap_beta;
                intercept_delta = snap_intercept;
                residual = snap_residual;
                wr = snap_wr;
                if emit_this {
                    outcomes.push(Err(FitError {
                        task_identity: r.task_identity.into(),
                        failure,
                    }));
                }
            }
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
    base_bytes: usize,
    keep_last_only: bool,
    started: Instant,
) -> Result<Vec<FitOutcome>, Failure> {
    let n = r.features.rows();
    let m = basis.cols.len();
    let l2 = cfg.l2_stabilizer;
    let tol = r.controls.tolerance;
    let max_iter = r.controls.max_iterations;

    let mut intercept = binary_null_intercept(classes)?;
    let mut beta = vec![0.0; m];
    let mut eta = vec![intercept; n];
    let mut active = vec![false; m];
    let mut active_list: Vec<usize> = Vec::new();
    let mut g_vec = vec![0.0; n];
    let mut h_vec = vec![0.0; n];
    let mut r_h = vec![0.0; n];
    let mut d_beta = vec![0.0; m];
    let mut d_eta = vec![0.0; n];
    let mut trial_eta = vec![0.0; n];
    let mut trial_beta = vec![0.0; m];
    let mut col_dot_g = vec![0.0; m];
    let mut col_h_diag: Vec<f64> = Vec::new();
    let mut live_bytes = base_bytes;
    let mut outcomes = Vec::with_capacity(if keep_last_only { 1 } else { penalties.len() });

    let reconstruct_eta =
        |eta: &mut [f64], intercept: f64, beta: &[f64], basis: &HalBasis, active_list: &[usize]| {
            eta.fill(intercept);
            for &k in active_list {
                let bk = beta[k];
                if bk != 0.0 {
                    let idx = basis.cols[k].indices.as_deref().expect("active indices");
                    for &i in idx {
                        eta[i as usize] += bk;
                    }
                }
            }
        };

    for (p_idx, &lambda) in penalties.iter().enumerate() {
        r.active()?;
        let emit_this = !keep_last_only || p_idx + 1 == penalties.len();
        if m == 0 {
            let loss = logistic_objective(r.response, &w.values, &eta, &beta, lambda, l2);
            let mut g_sum = 0.0;
            let mut g_abs_sum = 0.0;
            for ((&yi, &wi), &ei) in r.response.iter().zip(&w.values).zip(&eta) {
                if wi > 0.0 {
                    let gi = wi * (yi - sigmoid(ei));
                    g_sum += gi;
                    g_abs_sum += gi.abs();
                }
            }
            let g0 = g_sum.abs();
            let rel = g0 / (1.0 + g_abs_sum);
            if emit_this {
                if finite(&[loss, g0, rel]).is_err() {
                    outcomes.push(Err(FitError {
                        task_identity: r.task_identity.into(),
                        failure: Failure::NumericalFailure,
                    }));
                } else {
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
                        g0,
                        rel,
                        lambda_max,
                        live_bytes,
                        started,
                    )));
                }
            }
            continue;
        }

        let snap_intercept = intercept;
        let snap_beta = beta.clone();
        let snap_eta = eta.clone();

        // Seed active set with any newly violating columns for this lambda.
        {
            let mut g_abs_sum = 0.0;
            for i in 0..n {
                let wi = w.values[i];
                if wi > 0.0 {
                    let gi = wi * (r.response[i] - sigmoid(eta[i]));
                    g_vec[i] = gi;
                    g_abs_sum += gi.abs();
                } else {
                    g_vec[i] = 0.0;
                }
            }
            let _ = g_abs_sum;
            for k in 0..m {
                if !active[k] && (beta[k] != 0.0 || basis.cols[k].dot_slice(&g_vec).abs() > lambda)
                {
                    basis.cols[k].ensure_indices(&mut live_bytes, r.workspace_bytes)?;
                    active[k] = true;
                    active_list.push(k);
                }
            }
        }

        let mut step_result: Result<(usize, f64, f64, f64), Failure> = Err(Failure::DidNotConverge);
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

            // Active-first KKT check: scan inactive columns only once the active set converges.
            let g0 = g_sum.abs();
            let mut absolute = g0;
            let mut relative = g0 / (1.0 + g_abs_sum);
            let mut numeric_err = None;
            for &k in &active_list {
                let s = basis.cols[k].dot_slice(&g_vec);
                col_dot_g[k] = s;
                match coeff_kkt_violation(s, beta[k], lambda, l2, g_abs_sum) {
                    Ok((violation, scale)) => {
                        absolute = absolute.max(violation);
                        relative = relative.max(violation / scale);
                    }
                    Err(e) => {
                        numeric_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(err) = numeric_err {
                step_result = Err(err);
                break;
            }

            if relative <= tol {
                // Reconstruct eta cleanly from (intercept, beta) to eliminate incremental drift,
                // then verify full KKT over both active and inactive columns.
                reconstruct_eta(&mut eta, intercept, &beta, basis, &active_list);
                g_abs_sum = 0.0;
                g_sum = 0.0;
                h_sum = 0.0;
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
                let g0_full = g_sum.abs();
                absolute = g0_full;
                relative = g0_full / (1.0 + g_abs_sum);
                let mut to_activate = Vec::new();
                for (k, col) in basis.cols.iter().enumerate() {
                    let s = col.dot_slice(&g_vec);
                    col_dot_g[k] = s;
                    match coeff_kkt_violation(s, beta[k], lambda, l2, g_abs_sum) {
                        Ok((violation, scale)) => {
                            absolute = absolute.max(violation);
                            relative = relative.max(violation / scale);
                            if !active[k] && violation > tol * scale {
                                to_activate.push(k);
                            }
                        }
                        Err(e) => {
                            numeric_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(err) = numeric_err {
                    step_result = Err(err);
                    break;
                }
                for k in to_activate {
                    basis.cols[k].ensure_indices(&mut live_bytes, r.workspace_bytes)?;
                    active[k] = true;
                    active_list.push(k);
                }
            }

            let cur_obj = logistic_objective(r.response, &w.values, &eta, &beta, lambda, l2);
            if finite(&[cur_obj, absolute, relative]).is_err() {
                step_result = Err(Failure::NumericalFailure);
                break;
            }
            if relative <= tol {
                step_result = Ok((iter, cur_obj, absolute, relative));
                break;
            }

            // Precompute column Hessian diagonals once for this proximal-Newton step.
            col_h_diag.resize(active_list.len(), 0.0);
            for (pos, &k) in active_list.iter().enumerate() {
                let idx = basis.cols[k].indices.as_deref().expect("active indices");
                let mut hk = 0.0;
                for &i in idx {
                    hk += h_vec[i as usize];
                }
                col_h_diag[pos] = hk;
            }

            // Solve proximal-Newton quadratic subproblem on the active set via coordinate descent.
            r_h.copy_from_slice(&g_vec);
            d_beta.fill(0.0);
            d_eta.fill(0.0);
            let mut d0 = 0.0_f64;

            for sweep in 0..16 {
                if sweep & 3 == 3 {
                    r.active()?;
                }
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
                let mut max_abs_b = (intercept + d0).abs();
                for (pos, &k) in active_list.iter().enumerate() {
                    let idx = basis.cols[k].indices.as_deref().expect("active indices");
                    let mut rh_k = 0.0;
                    for &i in idx {
                        rh_k += r_h[i as usize];
                    }
                    let h_k = col_h_diag[pos];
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
                    max_abs_b = max_abs_b.max(next_b.abs());
                }
                if max_delta <= tol * 0.1 * (1.0 + max_abs_b) {
                    break;
                }
            }

            // Proximal-Newton Armijo backtracking line search reusing cached col_dot_g.
            let mut dir_smooth = -g_sum * d0;
            let mut l1_cur = 0.0;
            let mut l1_next = 0.0;
            for &k in &active_list {
                let db = d_beta[k];
                if db != 0.0 {
                    let gk = l2 * beta[k] - col_dot_g[k];
                    dir_smooth += gk * db;
                }
                l1_cur += beta[k].abs();
                l1_next += (beta[k] + db).abs();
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
                step_result = Err(Failure::LineSearchStalled);
                break;
            }
        }

        match step_result {
            Ok((iter, loss, absolute, relative)) => {
                if emit_this {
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
                        live_bytes,
                        started,
                    )));
                }
            }
            Err(failure) => {
                intercept = snap_intercept;
                beta = snap_beta;
                eta = snap_eta;
                if emit_this {
                    outcomes.push(Err(FitError {
                        task_identity: r.task_identity.into(),
                        failure,
                    }));
                }
            }
        }
    }

    Ok(outcomes)
}
