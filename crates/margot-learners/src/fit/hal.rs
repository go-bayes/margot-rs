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
    w_pos: Vec<f64>,
    y_pos: Vec<f64>,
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
        let n = r.features.rows();
        let pos_rows: Vec<usize> = (0..n).filter(|&i| w.values[i] > 0.0).collect();
        let w_pos: Vec<f64> = pos_rows.iter().map(|&i| w.values[i]).collect();
        let y_pos: Vec<f64> = pos_rows.iter().map(|&i| r.response[i]).collect();
        let uniform_w = w_pos.first().copied().and_then(|w0| {
            w_pos
                .iter()
                .all(|&wi| (wi - w0).abs() <= 1e-15 * w0)
                .then_some(w0)
        });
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
            initial_weighted_residuals(r, &w, &w_pos, &y_pos, binary, classes.as_ref())?;
        let basis = HalBasis::build(r, &pos_rows, &w_pos, uniform_w, &wr_init, &self.config)?;
        let lambda_max = basis.lambda_max(&wr_init);
        Ok(PreparedHal {
            binary,
            w,
            w_pos,
            y_pos,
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
        let n_pos = prep.w_pos.len();
        let output_models = if keep_last_only { 1 } else { penalties.len() };
        let base_bytes = prep
            .basis
            .base_workspace_bytes(n_pos, prep.binary, output_models);
        if base_bytes > r.workspace_bytes {
            return Err(Failure::WorkspaceExceeded);
        }
        if prep.binary {
            solve_logistic_path(
                r,
                &prep.w,
                &prep.w_pos,
                &prep.y_pos,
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
                &prep.w_pos,
                &prep.y_pos,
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
    w_pos: &[f64],
    y_pos: &[f64],
    binary: bool,
    classes: Option<&Classes>,
) -> Result<(f64, f64, Vec<f64>), Failure> {
    if binary {
        let cls = classes.expect("binary classes");
        let intercept = binary_null_intercept(cls)?;
        let p0 = sigmoid(intercept);
        let wr = w_pos
            .iter()
            .zip(y_pos)
            .map(|(&wi, &yi)| wi * (yi - p0))
            .collect();
        Ok((0.0, p0, wr))
    } else {
        let (y_anchor, y_delta_mean) = anchored_response_moments(r.response, w)?;
        let wr = w_pos
            .iter()
            .zip(y_pos)
            .map(|(&wi, &yi)| wi * ((yi - y_anchor) - y_delta_mean))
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

#[inline]
fn fill_nibble_lut(values: &[f64], out: &mut Vec<[f64; 16]>) {
    let words = values.len().div_ceil(64);
    let groups = words * 16;
    out.clear();
    out.reserve(groups);
    let mut g_idx = 0usize;
    let n = values.len();
    while g_idx < groups {
        let base = g_idx * 4;
        if base >= n {
            out.push([0.0; 16]);
        } else {
            let v0 = values[base];
            let v1 = if base + 1 < n { values[base + 1] } else { 0.0 };
            let v2 = if base + 2 < n { values[base + 2] } else { 0.0 };
            let v3 = if base + 3 < n { values[base + 3] } else { 0.0 };
            let s01 = v0 + v1;
            let t0 = v2;
            let t1 = v0 + v2;
            let t2 = v1 + v2;
            let t3 = s01 + v2;
            out.push([
                0.0,
                v0,
                v1,
                s01,
                t0,
                t1,
                t2,
                t3,
                v3,
                v0 + v3,
                v1 + v3,
                s01 + v3,
                t0 + v3,
                t1 + v3,
                t2 + v3,
                t3 + v3,
            ]);
        }
        g_idx += 1;
    }
}

#[inline]
fn dot_word_lut(m: u64, base_g: usize, lut: &[[f64; 16]]) -> f64 {
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let l0 = m & 0xFFFF;
    if l0 != 0 {
        let g = &lut[base_g..base_g + 4];
        s0 += g[0][(l0 & 0xF) as usize] + g[1][((l0 >> 4) & 0xF) as usize];
        s1 += g[2][((l0 >> 8) & 0xF) as usize] + g[3][((l0 >> 12) & 0xF) as usize];
    }
    let l1 = (m >> 16) & 0xFFFF;
    if l1 != 0 {
        let g = &lut[base_g + 4..base_g + 8];
        s0 += g[0][(l1 & 0xF) as usize] + g[1][((l1 >> 4) & 0xF) as usize];
        s1 += g[2][((l1 >> 8) & 0xF) as usize] + g[3][((l1 >> 12) & 0xF) as usize];
    }
    let l2 = (m >> 32) & 0xFFFF;
    if l2 != 0 {
        let g = &lut[base_g + 8..base_g + 12];
        s0 += g[0][(l2 & 0xF) as usize] + g[1][((l2 >> 4) & 0xF) as usize];
        s1 += g[2][((l2 >> 8) & 0xF) as usize] + g[3][((l2 >> 12) & 0xF) as usize];
    }
    let l3 = m >> 48;
    if l3 != 0 {
        let g = &lut[base_g + 12..base_g + 16];
        s0 += g[0][(l3 & 0xF) as usize] + g[1][((l3 >> 4) & 0xF) as usize];
        s1 += g[2][((l3 >> 8) & 0xF) as usize] + g[3][((l3 >> 12) & 0xF) as usize];
    }
    s0 + s1
}

#[inline]
fn dot_bitset_and_lut(a: &[u64], b: &[u64], lut: &[[f64; 16]], word_sums: &[f64]) -> f64 {
    let words = a.len().min(b.len());
    let mut sum = 0.0;
    for w_idx in 0..words {
        let m = a[w_idx] & b[w_idx];
        if m == 0 {
            continue;
        }
        if m == u64::MAX {
            sum += word_sums[w_idx];
            continue;
        }
        sum += dot_word_lut(m, w_idx << 4, lut);
    }
    sum
}

#[inline]
fn fill_word_sums(values: &[f64], out: &mut Vec<f64>) {
    let words = values.len().div_ceil(64);
    out.clear();
    out.reserve(words);
    for chunk in values.chunks(64) {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let (quads, rem) = chunk.as_chunks::<4>();
        for &[v0, v1, v2, v3] in quads {
            s0 += v0;
            s1 += v1;
            s2 += v2;
            s3 += v3;
        }
        for &v in rem {
            s0 += v;
        }
        out.push((s0 + s1) + (s2 + s3));
    }
}

#[inline]
fn valid_word_mask(w_idx: usize, words: usize, n: usize) -> u64 {
    if w_idx + 1 < words {
        u64::MAX
    } else {
        let rem = n & 63;
        if rem == 0 {
            if n == 0 {
                0
            } else {
                u64::MAX
            }
        } else {
            (1u64 << rem) - 1
        }
    }
}

#[inline]
fn axpy_sub(dst: &mut [f64], src: &[f64], scale: f64) {
    let len = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..len].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..len].as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
        dc[0] -= sc[0] * scale;
        dc[1] -= sc[1] * scale;
        dc[2] -= sc[2] * scale;
        dc[3] -= sc[3] * scale;
    }
    for (d, &s) in d_rem.iter_mut().zip(s_rem) {
        *d -= s * scale;
    }
}

impl BasisColumn {
    fn dot_slice(&self, values: &[f64]) -> f64 {
        if let Some(idx) = &self.indices {
            let mut s0 = 0.0;
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            let mut s3 = 0.0;
            let (quads, rem) = idx.as_chunks::<4>();
            for &[i0, i1, i2, i3] in quads {
                s0 += values[i0 as usize];
                s1 += values[i1 as usize];
                s2 += values[i2 as usize];
                s3 += values[i3 as usize];
            }
            for &i in rem {
                s0 += values[i as usize];
            }
            return (s0 + s1) + (s2 + s3);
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

    fn dot_slice_with_lut(&self, lut: &[[f64; 16]], word_sums: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (w_idx, (&word, &w_sum)) in self.bits.iter().zip(word_sums).enumerate() {
            if word == 0 {
                continue;
            }
            if word == u64::MAX {
                sum += w_sum;
                continue;
            }
            sum += dot_word_lut(word, w_idx << 4, lut);
        }
        sum
    }

    fn dot_slice_with_word_sums(&self, values: &[f64], word_sums: &[f64]) -> f64 {
        let n = values.len();
        if self.indices.is_some() && self.nnz.saturating_mul(2) <= n {
            return self.dot_slice(values);
        }
        let words = self.bits.len();
        let mut sum = 0.0;
        for (w_idx, (&word, &w_sum)) in self.bits.iter().zip(word_sums).enumerate() {
            if word == 0 {
                continue;
            }
            let mask = valid_word_mask(w_idx, words, n);
            if word == mask {
                sum += w_sum;
                continue;
            }
            let base = w_idx << 6;
            let ones = word.count_ones();
            let valid_ones = mask.count_ones();
            if ones.saturating_mul(2) > valid_ones {
                let mut inv = (!word) & mask;
                let mut sub = 0.0;
                while inv != 0 {
                    let tz = inv.trailing_zeros() as usize;
                    sub += values[base + tz];
                    inv &= inv - 1;
                }
                sum += w_sum - sub;
            } else {
                let mut m = word;
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    sum += values[base + tz];
                    m &= m - 1;
                }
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
        pos_rows: &[usize],
        w_pos: &[f64],
        uniform_w: Option<f64>,
        wr_init: &[f64],
        cfg: &HalConfig,
    ) -> Result<Self, Failure> {
        let n_pos = pos_rows.len();
        let p = r.features.names().len();
        let words = n_pos.div_ceil(64);
        if p == 0 || n_pos == 0 {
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
        let mut live_bytes = n_pos
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(n_pos.saturating_mul(std::mem::size_of::<f64>() * 3));
        if live_bytes > r.workspace_bytes {
            return Err(Failure::WorkspaceExceeded);
        }
        let mut build_peak_bytes = live_bytes;

        let w_total: f64 = w_pos.iter().sum();
        let mut cols: Vec<BasisColumn> = Vec::new();
        let mut per_feature_1d: Vec<Vec<usize>> = vec![Vec::new(); p];
        let mut feature_scores = vec![0.0_f64; p];

        let mut col_vals = vec![0.0_f64; n_pos];
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n_pos);

        for j in 0..p {
            r.active()?;
            pairs.clear();
            for (idx, (&orig_row, &wi)) in pos_rows.iter().zip(w_pos).enumerate() {
                let v = r.features.row(orig_row)[j];
                col_vals[idx] = v;
                pairs.push((v, wi));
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
                for (i, (&val, &wi)) in col_vals.iter().zip(w_pos).enumerate() {
                    if val >= cut {
                        bits[i >> 6] |= 1u64 << (i & 63);
                        w_sum += wi;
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
                                        ws += w_pos[row];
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

#[inline]
fn nested_subset_weight(a: &BasisColumn, b: &BasisColumn, wa: f64, wb: f64) -> Option<f64> {
    match (a.feature_b, b.feature_b) {
        (None, None) => {
            if a.feature_a == b.feature_a {
                Some(if a.cut_a >= b.cut_a { wa } else { wb })
            } else {
                None
            }
        }
        (Some((fb, cb)), None) => {
            if (b.feature_a == a.feature_a && a.cut_a >= b.cut_a)
                || (b.feature_a == fb && cb >= b.cut_a)
            {
                Some(wa)
            } else {
                None
            }
        }
        (None, Some((fb, cb))) => {
            if (a.feature_a == b.feature_a && b.cut_a >= a.cut_a)
                || (a.feature_a == fb && cb >= a.cut_a)
            {
                Some(wb)
            } else {
                None
            }
        }
        (Some((fb1, cb1)), Some((fb2, cb2))) => {
            if a.feature_a == b.feature_a && fb1 == fb2 {
                if a.cut_a >= b.cut_a && cb1 >= cb2 {
                    Some(wa)
                } else if b.cut_a >= a.cut_a && cb2 >= cb1 {
                    Some(wb)
                } else {
                    None
                }
            } else {
                None
            }
        }
    }
}

fn dot_bitset_and(
    a: &[u64],
    b: &[u64],
    values: &[f64],
    word_sums: &[f64],
    uniform_w: Option<f64>,
) -> f64 {
    if let Some(uw) = uniform_w {
        let len = a.len().min(b.len());
        let (ac, ar) = a[..len].as_chunks::<4>();
        let (bc, br) = b[..len].as_chunks::<4>();
        let mut c0 = 0u64;
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let mut c3 = 0u64;
        for (wa, wb) in ac.iter().zip(bc) {
            c0 += u64::from((wa[0] & wb[0]).count_ones());
            c1 += u64::from((wa[1] & wb[1]).count_ones());
            c2 += u64::from((wa[2] & wb[2]).count_ones());
            c3 += u64::from((wa[3] & wb[3]).count_ones());
        }
        for (&wa, &wb) in ar.iter().zip(br) {
            c0 += u64::from((wa & wb).count_ones());
        }
        return (c0 + c1 + c2 + c3) as f64 * uw;
    }
    let n = values.len();
    let words = a.len().min(b.len());
    let mut sum = 0.0;
    for w_idx in 0..words {
        let m = a[w_idx] & b[w_idx];
        if m == 0 {
            continue;
        }
        let mask = valid_word_mask(w_idx, words, n);
        let w_sum = word_sums[w_idx];
        if m == mask {
            sum += w_sum;
            continue;
        }
        let base = w_idx << 6;
        let ones = m.count_ones();
        let valid_ones = mask.count_ones();
        if ones.saturating_mul(2) > valid_ones {
            let mut inv = (!m) & mask;
            let mut sub = 0.0;
            while inv != 0 {
                let tz = inv.trailing_zeros() as usize;
                sub += values[base + tz];
                inv &= inv - 1;
            }
            sum += w_sum - sub;
        } else {
            let mut cur = m;
            while cur != 0 {
                let tz = cur.trailing_zeros() as usize;
                sum += values[base + tz];
                cur &= cur - 1;
            }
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
        w_word_sums: &[f64],
        w_lut: Option<&[[f64; 16]]>,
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
        let mut row = Vec::with_capacity(a + 1);
        for (b, &kb) in self.cols.iter().enumerate() {
            if b & 63 == 63 {
                r.active()?;
            }
            // Exact O(1) overlap for nested indicator cuts on shared features.
            let g_ab = nested_subset_weight(
                &basis.cols[k],
                &basis.cols[kb],
                w_a,
                basis.cols[kb].weight_sum,
            )
            .unwrap_or_else(|| {
                if uniform_w.is_none() {
                    if let Some(lut) = w_lut {
                        return dot_bitset_and_lut(
                            &basis.cols[k].bits,
                            &basis.cols[kb].bits,
                            lut,
                            w_word_sums,
                        );
                    }
                }
                dot_bitset_and(
                    &basis.cols[k].bits,
                    &basis.cols[kb].bits,
                    weights,
                    w_word_sums,
                    uniform_w,
                )
            });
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
    w_pos: &[f64],
    y_pos: &[f64],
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
    let m = basis.cols.len();
    let l2 = cfg.l2_stabilizer;
    let tol = r.controls.tolerance;
    let max_iter = r.controls.max_iterations;

    let w_total: f64 = w_pos.iter().sum();
    let y_centered: Vec<f64> = y_pos
        .iter()
        .map(|&yi| (yi - y_anchor) - y_delta_mean)
        .collect();
    let wr_orig: Vec<f64> = w_pos
        .iter()
        .zip(&y_centered)
        .map(|(&wi, &yc)| wi * yc)
        .collect();
    let wr_orig_sum: f64 = wr_orig.iter().sum();

    let mut beta = vec![0.0; m];
    let mut intercept_delta = wr_orig_sum / w_total;
    let mut residual: Vec<f64> = y_centered.iter().map(|&yc| yc - intercept_delta).collect();
    let mut wr: Vec<f64> = w_pos
        .iter()
        .zip(&residual)
        .map(|(&wi, &ri)| wi * ri)
        .collect();
    let mut gram_cache = ActiveGram::new(m);
    let mut live_bytes = base_bytes;
    let mut g_act: Vec<f64> = Vec::new();
    let mut w_word_sums: Vec<f64> = Vec::new();
    fill_word_sums(w_pos, &mut w_word_sums);
    let mut w_lut: Vec<[f64; 16]> = Vec::new();
    let lut_bytes = basis
        .words
        .saturating_mul(16)
        .saturating_mul(std::mem::size_of::<[f64; 16]>());
    let use_w_lut =
        uniform_w.is_none() && live_bytes.saturating_add(lut_bytes) <= r.workspace_bytes;
    if use_w_lut {
        fill_nibble_lut(w_pos, &mut w_lut);
    }
    let w_lut_opt = use_w_lut.then_some(w_lut.as_slice());
    let mut wr_word_sums: Vec<f64> = Vec::new();
    let mut wr_lut: Vec<[f64; 16]> = Vec::new();
    let mut nz_init: Vec<(usize, f64)> = Vec::new();
    let mut sub_gram: Vec<f64> = Vec::new();
    let mut sub_g: Vec<f64> = Vec::new();
    let mut sub_w: Vec<f64> = Vec::new();
    let mut sub_beta: Vec<f64> = Vec::new();
    let mut sub_snap: Vec<f64> = Vec::new();
    let mut outcomes = Vec::with_capacity(if keep_last_only { 1 } else { penalties.len() });

    for (p_idx, &lambda) in penalties.iter().enumerate() {
        r.active()?;
        let emit_this = !keep_last_only || p_idx + 1 == penalties.len();
        if m == 0 {
            let loss = 0.5
                * residual
                    .iter()
                    .zip(w_pos)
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
            fill_word_sums(&wr, &mut wr_word_sums);
            let use_wr_lut = live_bytes.saturating_add(lut_bytes) <= r.workspace_bytes;
            if use_wr_lut {
                fill_nibble_lut(&wr, &mut wr_lut);
            }
            let mut initial_viol: Vec<(f64, usize)> = Vec::new();
            for (k, &bk) in beta.iter().enumerate() {
                if !gram_cache.in_set[k] {
                    if bk != 0.0 {
                        gram_cache.activate(
                            r,
                            k,
                            basis,
                            &wr_orig,
                            w_pos,
                            &w_word_sums,
                            w_lut_opt,
                            uniform_w,
                            &mut live_bytes,
                        )?;
                    } else {
                        let dot = if use_wr_lut {
                            basis.cols[k].dot_slice_with_lut(&wr_lut, &wr_word_sums)
                        } else {
                            basis.cols[k].dot_slice_with_word_sums(&wr, &wr_word_sums)
                        };
                        let v = dot.abs() - lambda;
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
                    w_pos,
                    &w_word_sums,
                    w_lut_opt,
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
                // using symmetric AXPY over nonzero coefficients only: O(nnz * active_n).
                nz_init.clear();
                let mut w_beta_dot = 0.0;
                for (b, (&kb, &wb)) in gram_cache.cols.iter().zip(&gram_cache.w_sum).enumerate() {
                    let bb = beta[kb];
                    if bb != 0.0 {
                        w_beta_dot += wb * bb;
                        nz_init.push((b, bb));
                    }
                }
                intercept_delta = (wr_orig_sum - w_beta_dot) / w_total;
                g_act.clear();
                g_act.extend_from_slice(&gram_cache.y_dot[..active_n]);
                for &(b, bb) in &nz_init {
                    axpy_sub(&mut g_act[..active_n], &gram_cache.gram[b][..active_n], bb);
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
                            axpy_sub(&mut g_act[..active_n], &gram_cache.gram[a][..active_n], delta);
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
                    // Tight sub-sweeps over the nonzero working subset in a contiguous L1 sub-Gram,
                    // flushing only the net coefficient delta back to full g_act once at the end.
                    const MAX_SUB_GRAM_DIM: usize = 512;
                    let s = nz_pos.len();
                    let sub_gram_bytes = s
                        .saturating_mul(s)
                        .saturating_mul(std::mem::size_of::<f64>());
                    let w_lut_bytes = if use_w_lut { lut_bytes } else { 0 };
                    let can_use_sub_gram = s > 0
                        && s * 4 < active_n * 3
                        && s <= MAX_SUB_GRAM_DIM
                        && live_bytes
                            .saturating_add(w_lut_bytes)
                            .saturating_add(sub_gram_bytes)
                            <= r.workspace_bytes;
                    if can_use_sub_gram {
                        sub_g.clear();
                        sub_w.clear();
                        sub_beta.clear();
                        sub_snap.clear();
                        sub_gram.clear();
                        sub_gram.reserve(s * s);
                        for &a in &nz_pos {
                            let ka = gram_cache.cols[a];
                            sub_g.push(g_act[a]);
                            sub_w.push(gram_cache.w_sum[a]);
                            let ba = beta[ka];
                            sub_beta.push(ba);
                            sub_snap.push(ba);
                            let g_row = &gram_cache.gram[a];
                            for &b in &nz_pos {
                                sub_gram.push(g_row[b]);
                            }
                        }
                        for _ in 0..24 {
                            if sweep >= inner_limit {
                                break;
                            }
                            if sweep & 63 == 63 {
                                r.active()?;
                            }
                            let mut sub_step = 0.0_f64;
                            let mut sub_max_b = intercept_delta.abs();
                            for i in 0..s {
                                let old_b = sub_beta[i];
                                let wa = sub_w[i];
                                let z = (sub_g[i] - wa * intercept_delta) + wa * old_b;
                                let next_b = {
                                    let st = soft_threshold(z, lambda);
                                    if st == 0.0 {
                                        0.0
                                    } else {
                                        st / (wa + l2)
                                    }
                                };
                                let delta = next_b - old_b;
                                if delta != 0.0 {
                                    sub_beta[i] = next_b;
                                    let d_int = -(wa * delta) / w_total;
                                    intercept_delta += d_int;
                                    sub_step = sub_step.max(delta.abs()).max(d_int.abs());
                                    axpy_sub(
                                        &mut sub_g[..s],
                                        &sub_gram[i * s..(i + 1) * s],
                                        delta,
                                    );
                                }
                                sub_max_b = sub_max_b.max(next_b.abs());
                            }
                            sweep += 1;
                            if sub_step <= tol * 0.02 * (1.0 + sub_max_b) {
                                break;
                            }
                        }
                        // Flush net deltas back to full g_act once, then restore exact sub_g on nz_pos.
                        for (i, &a) in nz_pos.iter().enumerate() {
                            let ka = gram_cache.cols[a];
                            let new_b = sub_beta[i];
                            beta[ka] = new_b;
                            let net_delta = new_b - sub_snap[i];
                            if net_delta != 0.0 {
                                axpy_sub(
                                    &mut g_act[..active_n],
                                    &gram_cache.gram[a][..active_n],
                                    net_delta,
                                );
                            }
                        }
                        for (i, &a) in nz_pos.iter().enumerate() {
                            g_act[a] = sub_g[i];
                        }
                    } else if s > 0 && s * 4 < active_n * 3 {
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
                                    let st = soft_threshold(z, lambda);
                                    if st == 0.0 {
                                        0.0
                                    } else {
                                        st / (wa + l2)
                                    }
                                };
                                let delta = next_b - old_b;
                                if delta != 0.0 {
                                    beta[ka] = next_b;
                                    let d_int = -(wa * delta) / w_total;
                                    intercept_delta += d_int;
                                    sub_step = sub_step.max(delta.abs()).max(d_int.abs());
                                    axpy_sub(
                                        &mut g_act[..active_n],
                                        &gram_cache.gram[a][..active_n],
                                        delta,
                                    );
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

            for (res, &yc) in residual.iter_mut().zip(&y_centered) {
                *res = yc - intercept_delta;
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
            for ((wri, &wi), &ri) in wr.iter_mut().zip(w_pos).zip(&residual) {
                *wri = wi * ri;
            }

            fill_word_sums(&wr, &mut wr_word_sums);
            let use_wr_lut = live_bytes.saturating_add(lut_bytes) <= r.workspace_bytes;
            if use_wr_lut {
                fill_nibble_lut(&wr, &mut wr_lut);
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
                    let s = if use_wr_lut {
                        col.dot_slice_with_lut(&wr_lut, &wr_word_sums)
                    } else {
                        col.dot_slice_with_word_sums(&wr, &wr_word_sums)
                    };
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
                    w_pos,
                    &w_word_sums,
                    w_lut_opt,
                    uniform_w,
                    &mut live_bytes,
                )?;
            }

            if relative <= tol {
                let loss = 0.5
                    * residual
                        .iter()
                        .zip(w_pos)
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
    w_pos: &[f64],
    y_pos: &[f64],
    classes: &Classes,
    basis: &mut HalBasis,
    penalties: &[f64],
    cfg: &HalConfig,
    lambda_max: f64,
    base_bytes: usize,
    keep_last_only: bool,
    started: Instant,
) -> Result<Vec<FitOutcome>, Failure> {
    let n = w_pos.len();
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
    let mut g_word_sums: Vec<f64> = Vec::new();
    let mut h_word_sums: Vec<f64> = Vec::new();
    let mut h_lut: Vec<[f64; 16]> = Vec::new();
    let mut g_lut: Vec<[f64; 16]> = Vec::new();
    let mut work_cols: Vec<usize> = Vec::new();
    let mut gram_cols: Vec<usize> = Vec::new();
    let mut h_gram_vec: Vec<f64> = Vec::new();
    let mut gram_h_sum = 0.0_f64;
    let mut work_h_diag: Vec<f64> = Vec::new();
    let mut work_gram: Vec<f64> = Vec::new();
    let mut work_r: Vec<f64> = Vec::new();
    let mut work_b: Vec<f64> = Vec::new();
    let mut work_init_b: Vec<f64> = Vec::new();
    let mut work_nz: Vec<usize> = Vec::new();
    let mut live_bytes = base_bytes;
    let lut_bytes = basis
        .words
        .saturating_mul(16)
        .saturating_mul(std::mem::size_of::<[f64; 16]>());
    let mut outcomes = Vec::with_capacity(if keep_last_only { 1 } else { penalties.len() });

    const MAX_LOGISTIC_ACTIVATE_PER_ITER: usize = 64;
    const MAX_LOGISTIC_GRAM_DIM: usize = 1024;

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
            let loss = logistic_objective(y_pos, w_pos, &eta, &beta, lambda, l2);
            let mut g_sum = 0.0;
            let mut g_abs_sum = 0.0;
            for ((&yi, &wi), &ei) in y_pos.iter().zip(w_pos).zip(&eta) {
                let gi = wi * (yi - sigmoid(ei));
                g_sum += gi;
                g_abs_sum += gi.abs();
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

        // Seed active set with nonzero support plus top-K newly violating columns for this lambda.
        {
            for i in 0..n {
                g_vec[i] = w_pos[i] * (y_pos[i] - sigmoid(eta[i]));
            }
            fill_word_sums(&g_vec, &mut g_word_sums);
            let mut initial_viol: Vec<(f64, usize)> = Vec::new();
            for k in 0..m {
                if !active[k] {
                    if beta[k] != 0.0 {
                        basis.cols[k].ensure_indices(&mut live_bytes, r.workspace_bytes)?;
                        active[k] = true;
                        active_list.push(k);
                    } else {
                        let v = basis.cols[k]
                            .dot_slice_with_word_sums(&g_vec, &g_word_sums)
                            .abs()
                            - lambda;
                        if v > 0.0 {
                            initial_viol.push((v, k));
                        }
                    }
                }
            }
            if initial_viol.len() > MAX_LOGISTIC_ACTIVATE_PER_ITER {
                initial_viol.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                initial_viol.truncate(MAX_LOGISTIC_ACTIVATE_PER_ITER);
            }
            for (_, k) in initial_viol {
                basis.cols[k].ensure_indices(&mut live_bytes, r.workspace_bytes)?;
                active[k] = true;
                active_list.push(k);
            }
        }

        let mut step_result: Result<(usize, f64, f64, f64), Failure> = Err(Failure::DidNotConverge);
        let mut gram_valid = false;
        let mut gram_reuse_count = 0usize;
        for iter in 1..=max_iter {
            r.active()?;
            let mut g_abs_sum = 0.0;
            let mut g_sum = 0.0;
            let mut h_sum = 0.0;
            for i in 0..n {
                let wi = w_pos[i];
                let p = sigmoid(eta[i]);
                let gi = wi * (y_pos[i] - p);
                let hi = wi * (p * (1.0 - p)).max(1e-5);
                g_vec[i] = gi;
                h_vec[i] = hi;
                g_sum += gi;
                g_abs_sum += gi.abs();
                h_sum += hi;
            }

            // Active-first KKT check: scan inactive columns only once the active set converges.
            let g0 = g_sum.abs();
            let mut absolute = g0;
            let mut relative = g0 / (1.0 + g_abs_sum);
            let mut numeric_err = None;
            let use_g_lut = active_list.len() >= 16
                && live_bytes.saturating_add(lut_bytes) <= r.workspace_bytes;
            if use_g_lut {
                fill_word_sums(&g_vec, &mut g_word_sums);
                fill_nibble_lut(&g_vec, &mut g_lut);
            }
            for &k in &active_list {
                let s = if use_g_lut {
                    basis.cols[k].dot_slice_with_lut(&g_lut, &g_word_sums)
                } else {
                    basis.cols[k].dot_slice(&g_vec)
                };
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
                    let wi = w_pos[i];
                    let p = sigmoid(eta[i]);
                    let gi = wi * (y_pos[i] - p);
                    let hi = wi * (p * (1.0 - p)).max(1e-5);
                    g_vec[i] = gi;
                    h_vec[i] = hi;
                    g_sum += gi;
                    g_abs_sum += gi.abs();
                    h_sum += hi;
                }
                fill_word_sums(&g_vec, &mut g_word_sums);
                let use_g_lut_full = live_bytes.saturating_add(lut_bytes) <= r.workspace_bytes;
                if use_g_lut_full {
                    fill_nibble_lut(&g_vec, &mut g_lut);
                }
                let g0_full = g_sum.abs();
                absolute = g0_full;
                relative = g0_full / (1.0 + g_abs_sum);
                let mut to_activate: Vec<(f64, usize)> = Vec::new();
                for (k, col) in basis.cols.iter().enumerate() {
                    let s = if use_g_lut_full {
                        col.dot_slice_with_lut(&g_lut, &g_word_sums)
                    } else {
                        col.dot_slice_with_word_sums(&g_vec, &g_word_sums)
                    };
                    col_dot_g[k] = s;
                    match coeff_kkt_violation(s, beta[k], lambda, l2, g_abs_sum) {
                        Ok((violation, scale)) => {
                            absolute = absolute.max(violation);
                            relative = relative.max(violation / scale);
                            if !active[k] && violation > tol * scale {
                                to_activate.push((violation / scale, k));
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
                if to_activate.len() > MAX_LOGISTIC_ACTIVATE_PER_ITER {
                    to_activate.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    to_activate.truncate(MAX_LOGISTIC_ACTIVATE_PER_ITER);
                }
                for (_, k) in to_activate {
                    basis.cols[k].ensure_indices(&mut live_bytes, r.workspace_bytes)?;
                    active[k] = true;
                    active_list.push(k);
                }
            }

            let cur_obj = logistic_objective(y_pos, w_pos, &eta, &beta, lambda, l2);
            if finite(&[cur_obj, absolute, relative]).is_err() {
                step_result = Err(Failure::NumericalFailure);
                break;
            }
            if relative <= tol {
                step_result = Ok((iter, cur_obj, absolute, relative));
                break;
            }

            // Build compact working set for this proximal-Newton step: all nonzero
            // coefficients plus top violating zero coordinates inside active_list.
            work_cols.clear();
            let mut work_viol: Vec<(f64, usize)> = Vec::new();
            for &k in &active_list {
                if beta[k] != 0.0 {
                    work_cols.push(k);
                } else {
                    let v = col_dot_g[k].abs() - lambda;
                    if v > 0.0 {
                        work_viol.push((v, k));
                    }
                }
            }
            if work_viol.len() > MAX_LOGISTIC_ACTIVATE_PER_ITER {
                work_viol.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                work_viol.truncate(MAX_LOGISTIC_ACTIVATE_PER_ITER);
            }
            for (_, k) in work_viol {
                work_cols.push(k);
            }

            let s = work_cols.len();
            let gram_bytes = s
                .saturating_mul(s)
                .saturating_mul(std::mem::size_of::<f64>())
                .saturating_add(n.saturating_mul(std::mem::size_of::<f64>()));
            let use_gram = s > 0
                && s <= MAX_LOGISTIC_GRAM_DIM
                && live_bytes.saturating_add(gram_bytes) <= r.workspace_bytes;

            let mut d0 = 0.0_f64;
            let mut used_reused_gram = false;
            if s == 0 {
                d0 = g_sum / h_sum.max(1e-12);
            } else if use_gram {
                // Exact Gram-space proximal-Newton quadratic solver in L1/L2 cache.
                // Reuse the cached Hessian-Gram matrix (exact chord-Newton) when the
                // working set is unchanged and diagonal Hessian weights shifted by <= 25%,
                // always paired with the exact current gradient and Armijo line search.
                let can_reuse_gram = gram_valid
                    && gram_reuse_count < 4
                    && gram_cols == work_cols
                    && h_vec
                        .iter()
                        .zip(&h_gram_vec)
                        .all(|(&hn, &ho)| (hn - ho).abs() <= 0.25 * ho.max(1e-12));

                work_r.clear();
                work_b.clear();
                work_init_b.clear();
                for &k in &work_cols {
                    work_r.push(col_dot_g[k]);
                    let bk = beta[k];
                    work_b.push(bk);
                    work_init_b.push(bk);
                }

                if can_reuse_gram {
                    gram_reuse_count += 1;
                    used_reused_gram = true;
                } else {
                    fill_word_sums(&h_vec, &mut h_word_sums);
                    let use_h_lut = live_bytes
                        .saturating_add(gram_bytes)
                        .saturating_add(lut_bytes)
                        <= r.workspace_bytes;
                    if use_h_lut {
                        fill_nibble_lut(&h_vec, &mut h_lut);
                    }
                    work_h_diag.clear();
                    for &k in &work_cols {
                        let hk = if use_h_lut {
                            basis.cols[k].dot_slice_with_lut(&h_lut, &h_word_sums)
                        } else {
                            basis.cols[k].dot_slice_with_word_sums(&h_vec, &h_word_sums)
                        };
                        work_h_diag.push(hk);
                    }
                    work_gram.resize(s * s, 0.0);
                    for a in 0..s {
                        if a & 31 == 31 {
                            r.active()?;
                        }
                        let ka = work_cols[a];
                        let ha = work_h_diag[a];
                        work_gram[a * s + a] = ha;
                        let col_a = &basis.cols[ka];
                        for b in (a + 1)..s {
                            let kb = work_cols[b];
                            let col_b = &basis.cols[kb];
                            let hab = nested_subset_weight(col_a, col_b, ha, work_h_diag[b])
                                .unwrap_or_else(|| {
                                    if use_h_lut {
                                        dot_bitset_and_lut(
                                            &col_a.bits,
                                            &col_b.bits,
                                            &h_lut,
                                            &h_word_sums,
                                        )
                                    } else {
                                        dot_bitset_and(
                                            &col_a.bits,
                                            &col_b.bits,
                                            &h_vec,
                                            &h_word_sums,
                                            None,
                                        )
                                    }
                                });
                            work_gram[a * s + b] = hab;
                            work_gram[b * s + a] = hab;
                        }
                    }
                    gram_cols.clear();
                    gram_cols.extend_from_slice(&work_cols);
                    h_gram_vec.clear();
                    h_gram_vec.extend_from_slice(&h_vec);
                    gram_h_sum = h_sum;
                    gram_valid = true;
                    gram_reuse_count = 0;
                }

                let inv_h_sum = 1.0 / gram_h_sum.max(1e-12);
                d0 = g_sum * inv_h_sum;
                let inner_tol = (relative * 0.01).clamp(tol * 0.02, 5e-4);
                let inner_limit = 600usize;
                let mut sweep = 0usize;
                while sweep < inner_limit {
                    if sweep & 63 == 63 {
                        r.active()?;
                    }
                    let mut max_delta = 0.0_f64;
                    let mut max_abs_b = (intercept + d0).abs();
                    work_nz.clear();
                    for a in 0..s {
                        let cur_b = work_b[a];
                        let ha = work_h_diag[a];
                        let grad_a = work_r[a] - ha * d0;
                        if cur_b == 0.0 && grad_a.abs() <= lambda {
                            continue;
                        }
                        let z = grad_a + ha * cur_b;
                        let next_b = {
                            let st = soft_threshold(z, lambda);
                            if st == 0.0 {
                                0.0
                            } else {
                                st / (ha + l2).max(1e-12)
                            }
                        };
                        let delta = next_b - cur_b;
                        if delta != 0.0 {
                            work_b[a] = next_b;
                            let d_int = -(ha * delta) * inv_h_sum;
                            d0 += d_int;
                            max_delta = max_delta.max(delta.abs()).max(d_int.abs());
                            axpy_sub(&mut work_r[..s], &work_gram[a * s..(a + 1) * s], delta);
                        }
                        if next_b != 0.0 {
                            work_nz.push(a);
                            max_abs_b = max_abs_b.max(next_b.abs());
                        }
                    }
                    sweep += 1;
                    if max_delta <= inner_tol * (1.0 + max_abs_b) {
                        break;
                    }
                    if !work_nz.is_empty() && work_nz.len() * 4 < s * 3 {
                        for _ in 0..12 {
                            if sweep >= inner_limit {
                                break;
                            }
                            let mut sub_delta = 0.0_f64;
                            let mut sub_max_b = (intercept + d0).abs();
                            for &a in &work_nz {
                                let cur_b = work_b[a];
                                let ha = work_h_diag[a];
                                let z = (work_r[a] - ha * d0) + ha * cur_b;
                                let next_b = {
                                    let st = soft_threshold(z, lambda);
                                    if st == 0.0 {
                                        0.0
                                    } else {
                                        st / (ha + l2).max(1e-12)
                                    }
                                };
                                let delta = next_b - cur_b;
                                if delta != 0.0 {
                                    work_b[a] = next_b;
                                    let d_int = -(ha * delta) * inv_h_sum;
                                    d0 += d_int;
                                    sub_delta = sub_delta.max(delta.abs()).max(d_int.abs());
                                    axpy_sub(
                                        &mut work_r[..s],
                                        &work_gram[a * s..(a + 1) * s],
                                        delta,
                                    );
                                }
                                sub_max_b = sub_max_b.max(next_b.abs());
                            }
                            sweep += 1;
                            if sub_delta <= inner_tol * (1.0 + sub_max_b) {
                                break;
                            }
                        }
                    }
                }
                let mut h_db_dot = 0.0;
                for (a, &k) in work_cols.iter().enumerate() {
                    let db = work_b[a] - work_init_b[a];
                    d_beta[k] = db;
                    if db != 0.0 {
                        h_db_dot += work_h_diag[a] * db;
                    }
                }
                d0 = (g_sum - h_db_dot) * inv_h_sum;
            } else {
                gram_valid = false;
                // Row-space fallback when working set exceeds Gram cap or workspace budget.
                col_h_diag.resize(work_cols.len(), 0.0);
                for (pos, &k) in work_cols.iter().enumerate() {
                    col_h_diag[pos] = basis.cols[k].dot_slice(&h_vec);
                }
                r_h.copy_from_slice(&g_vec);
                for &k in &work_cols {
                    d_beta[k] = 0.0;
                }
                for sweep in 0..16 {
                    if sweep & 3 == 3 {
                        r.active()?;
                    }
                    let rhs0: f64 = r_h.iter().sum();
                    let step0 = rhs0 / h_sum.max(1e-12);
                    if step0 != 0.0 {
                        d0 += step0;
                        for (rh, &hi) in r_h.iter_mut().zip(&h_vec) {
                            *rh -= hi * step0;
                        }
                    }
                    let mut max_delta = step0.abs();
                    let mut max_abs_b = (intercept + d0).abs();
                    for (pos, &k) in work_cols.iter().enumerate() {
                        let rh_k = basis.cols[k].dot_slice(&r_h);
                        let h_k = col_h_diag[pos];
                        let cur_b = beta[k] + d_beta[k];
                        let z = rh_k + h_k * cur_b;
                        let next_b = {
                            let st = soft_threshold(z, lambda);
                            if st == 0.0 {
                                0.0
                            } else {
                                st / (h_k + l2).max(1e-12)
                            }
                        };
                        let delta = next_b - cur_b;
                        if delta != 0.0 {
                            d_beta[k] += delta;
                            max_delta = max_delta.max(delta.abs());
                            let idx = basis.cols[k].indices.as_deref().expect("active indices");
                            for &i in idx {
                                let ii = i as usize;
                                r_h[ii] -= h_vec[ii] * delta;
                            }
                        }
                        max_abs_b = max_abs_b.max(next_b.abs());
                    }
                    if max_delta <= tol * 0.1 * (1.0 + max_abs_b) {
                        break;
                    }
                }
            }
            d_eta.fill(d0);
            for &k in &work_cols {
                let db = d_beta[k];
                if db != 0.0 {
                    let idx = basis.cols[k].indices.as_deref().expect("active indices");
                    for &i in idx {
                        d_eta[i as usize] += db;
                    }
                }
            }

            // Proximal-Newton Armijo backtracking line search reusing cached col_dot_g.
            let mut dir_smooth = -g_sum * d0;
            let mut l1_cur = 0.0;
            let mut l1_next = 0.0;
            for &k in &work_cols {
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
            trial_beta.copy_from_slice(&beta);
            for _ in 0..30 {
                for i in 0..n {
                    trial_eta[i] = eta[i] + step * d_eta[i];
                }
                for &k in &work_cols {
                    trial_beta[k] = beta[k] + step * d_beta[k];
                }
                let trial_obj =
                    logistic_objective(y_pos, w_pos, &trial_eta, &trial_beta, lambda, l2);
                if trial_obj.is_finite()
                    && trial_obj <= cur_obj + step * armijo_slope + 1e-13 * cur_obj.abs().max(1.0)
                {
                    intercept += step * d0;
                    eta.copy_from_slice(&trial_eta);
                    for &k in &work_cols {
                        beta[k] = trial_beta[k];
                    }
                    if step < 1.0 {
                        gram_valid = false;
                    }
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            for &k in &work_cols {
                d_beta[k] = 0.0;
            }
            if !accepted {
                if used_reused_gram {
                    gram_valid = false;
                    continue;
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dot_bits(bits: &[u64], values: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (i, &v) in values.iter().enumerate() {
            if (bits[i >> 6] >> (i & 63)) & 1 != 0 {
                sum += v;
            }
        }
        sum
    }

    fn naive_dot_and(a: &[u64], b: &[u64], values: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (i, &v) in values.iter().enumerate() {
            if ((a[i >> 6] & b[i >> 6]) >> (i & 63)) & 1 != 0 {
                sum += v;
            }
        }
        sum
    }

    #[test]
    fn nibble_lut_word_sums_and_bitset_dots_match_naive_across_tail_lengths() {
        for n in [0usize, 1, 3, 4, 5, 63, 64, 65, 127, 128, 129, 191, 192, 193] {
            let words = n.div_ceil(64);
            let values: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 0.37).sin() + 0.1 * ((i % 7) as f64 - 3.0))
                .collect();
            let mut word_sums = Vec::new();
            let mut lut = Vec::new();
            fill_word_sums(&values, &mut word_sums);
            fill_nibble_lut(&values, &mut lut);
            assert_eq!(word_sums.len(), words);
            assert_eq!(lut.len(), words * 16);

            // Test empty, full, sparse, dense, and alternating patterns.
            let patterns: Vec<Vec<u64>> = (0..6)
                .map(|pat| {
                    let mut bits = vec![0u64; words];
                    for i in 0..n {
                        let on = match pat {
                            0 => false,
                            1 => true,
                            2 => i % 11 == 0,
                            3 => i % 5 != 0,
                            4 => i % 2 == 0,
                            _ => ((i * 37 + 13) % 10) < 7,
                        };
                        if on {
                            bits[i >> 6] |= 1u64 << (i & 63);
                        }
                    }
                    bits
                })
                .collect();

            for bits in &patterns {
                let col = BasisColumn {
                    feature_a: 0,
                    cut_a: 0.0,
                    feature_b: None,
                    bits: bits.clone(),
                    weight_sum: 0.0,
                    nnz: bits.iter().map(|w| w.count_ones() as usize).sum(),
                    indices: None,
                };
                let expected = naive_dot_bits(bits, &values);
                let got_ws = col.dot_slice_with_word_sums(&values, &word_sums);
                let got_lut = col.dot_slice_with_lut(&lut, &word_sums);
                assert!(
                    (got_ws - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "n={n}: ws={got_ws} expected={expected}"
                );
                assert!(
                    (got_lut - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "n={n}: lut={got_lut} expected={expected}"
                );
            }

            for a in &patterns {
                for b in &patterns {
                    let expected = naive_dot_and(a, b, &values);
                    let got_and = dot_bitset_and(a, b, &values, &word_sums, None);
                    let got_lut = dot_bitset_and_lut(a, b, &lut, &word_sums);
                    assert!(
                        (got_and - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                        "n={n}: and={got_and} expected={expected}"
                    );
                    assert!(
                        (got_lut - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                        "n={n}: and_lut={got_lut} expected={expected}"
                    );

                    // Uniform-weight popcnt path.
                    let uw = 0.25;
                    let u_expected = naive_dot_and(a, b, &vec![uw; n]);
                    let u_got = dot_bitset_and(a, b, &[], &[], Some(uw));
                    assert!((u_got - u_expected).abs() <= 1e-12 * (1.0 + u_expected.abs()));
                }
            }
        }
    }

    #[test]
    fn axpy_sub_and_nested_subset_weight_match_exact_identities() {
        for len in [0usize, 1, 3, 4, 5, 7, 8, 17] {
            let mut dst: Vec<f64> = (0..len).map(|i| 1.5 * i as f64 - 2.0).collect();
            let src: Vec<f64> = (0..len).map(|i| -0.75 * i as f64 + 0.5).collect();
            let scale = 1.25;
            let expected: Vec<f64> = dst
                .iter()
                .zip(&src)
                .map(|(&d, &s)| d - s * scale)
                .collect();
            axpy_sub(&mut dst, &src, scale);
            assert_eq!(dst, expected);
        }

        let mk = |fa, ca, fb| BasisColumn {
            feature_a: fa,
            cut_a: ca,
            feature_b: fb,
            bits: Vec::new(),
            weight_sum: 0.0,
            nnz: 0,
            indices: None,
        };
        let c1_low = mk(0, 0.2, None);
        let c1_hi = mk(0, 0.7, None);
        let c1_other = mk(1, 0.5, None);
        let c2_a = mk(0, 0.7, Some((1, 0.5)));
        let c2_b = mk(0, 0.4, Some((1, 0.3)));
        let c2_cross = mk(0, 0.8, Some((1, 0.2)));

        assert_eq!(nested_subset_weight(&c1_low, &c1_hi, 0.8, 0.3), Some(0.3));
        assert_eq!(nested_subset_weight(&c1_hi, &c1_low, 0.3, 0.8), Some(0.3));
        assert_eq!(nested_subset_weight(&c1_low, &c1_other, 0.8, 0.5), None);
        assert_eq!(nested_subset_weight(&c2_a, &c1_low, 0.2, 0.8), Some(0.2));
        assert_eq!(nested_subset_weight(&c1_other, &c2_a, 0.5, 0.2), Some(0.2));
        assert_eq!(nested_subset_weight(&c2_b, &c1_hi, 0.4, 0.3), None);
        assert_eq!(nested_subset_weight(&c2_a, &c2_b, 0.2, 0.4), Some(0.2));
        assert_eq!(nested_subset_weight(&c2_b, &c2_a, 0.4, 0.2), Some(0.2));
        assert_eq!(nested_subset_weight(&c2_a, &c2_cross, 0.2, 0.25), None);
    }
}
