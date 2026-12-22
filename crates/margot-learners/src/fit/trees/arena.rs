//! Training-only column bins and contiguous trees. Prediction uses the original feature units.
use super::{validate_request, Failure, FitRequest, ForestConfig, Weights};
use crate::DesignMatrix;
use serde::Serialize;
use std::mem::size_of;

pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    const STEP: u64 = 0x9e3779b97f4a7c15;

    pub(super) fn for_tree(stream: u64, index: usize) -> Self {
        let mut seed = Self(stream.wrapping_add(Self::STEP.wrapping_mul(index as u64)));
        Self(seed.next())
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(Self::STEP);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// 52 random bits at the midpoint of an equal-width cell in (0, 1).
    pub(super) fn uniform(&mut self) -> f64 {
        ((self.next() >> 12) as f64 + 0.5) / ((1u64 << 52) as f64)
    }

    pub(super) fn index(&mut self, len: usize) -> usize {
        let range = len as u64;
        let reject = range.wrapping_neg() % range;
        loop {
            let value = self.next();
            if value >= reject {
                return (value % range) as usize;
            }
        }
    }
}

/// Quantile cuts and column-major bin codes for one immutable training design.
pub struct BinnedFeatures<'a> {
    features: &'a DesignMatrix,
    positive: Vec<usize>,
    layouts: Vec<HistogramBinner>,
}

impl<'a> BinnedFeatures<'a> {
    /// Use the default tree resolution (64 bins).
    pub fn from_training(r: &FitRequest<'a>) -> Result<Self, Failure> {
        Self::with_bin_counts(r, &[ForestConfig::default().max_bins])
    }

    /// Sort each positive-weight training column once for all requested resolutions.
    pub fn with_bin_counts(r: &FitRequest<'a>, counts: &[usize]) -> Result<Self, Failure> {
        validate_request(r)?;
        if counts.is_empty() {
            return Err(Failure::InvalidControls);
        }
        let mut requested = [false; 257];
        for &k in counts {
            if !(2..=256).contains(&k) {
                return Err(Failure::InvalidControls);
            }
            requested[k] = true;
        }
        let resolutions = (2..=256).filter(|&k| requested[k]);
        let count = resolutions.clone().count();
        let n = r.features.rows();
        let p = r.features.names().len();
        // Bound the shared allocation before materialising any layout or sort buffer.
        let scratch = n
            .checked_mul(2 * size_of::<f64>() + size_of::<usize>())
            .ok_or(Failure::WorkspaceExceeded)?;
        let bytes = resolutions
            .clone()
            .try_fold(scratch, |sum, k| {
                let column = (2usize).checked_mul(n)?.checked_add(
                    (k - 1) * size_of::<f64>() + size_of::<Vec<f64>>() + 2 * size_of::<usize>(),
                )?;
                sum.checked_add(p.checked_mul(column)?)?
                    .checked_add(size_of::<usize>() + size_of::<HistogramBinner>())
            })
            .and_then(|bytes| bytes.checked_add(count * size_of::<usize>()))
            .ok_or(Failure::WorkspaceExceeded)?;
        if bytes > r.workspace_bytes || bytes > isize::MAX as usize {
            return Err(Failure::WorkspaceExceeded);
        }
        let mut sizes = Vec::with_capacity(count);
        sizes.extend(resolutions);
        // the counts at the root save time but are optional, so they never cause a refusal.
        let count_bytes = p * sizes.iter().sum::<usize>() * size_of::<u32>();
        let count_roots = count_bytes <= r.workspace_bytes - bytes;
        let weights = Weights::new(r.case_weights, n)?;
        let mut positive = Vec::with_capacity(n);
        positive.extend(
            weights
                .values
                .iter()
                .enumerate()
                .filter_map(|(i, &w)| (w > 0.0).then_some(i)),
        );
        drop(weights);
        Ok(Self {
            features: r.features,
            layouts: HistogramBinner::fit_many(r, &positive, &sizes, count_roots)?,
            positive,
        })
    }

    fn layout(
        &self,
        r: &FitRequest<'_>,
        positive: &[usize],
        max_bins: usize,
    ) -> Result<&HistogramBinner, Failure> {
        if !std::ptr::eq(self.features, r.features) || self.positive != positive {
            return Err(Failure::InvalidDesign);
        }
        self.layouts
            .iter()
            .find(|b| b.max_bins == max_bins)
            .ok_or(Failure::InvalidControls)
    }
}

#[cfg(target_arch = "aarch64")]
const ROW_MAJOR_SCALAR_LIMIT: usize = 96 * 1024;
#[cfg(not(target_arch = "aarch64"))]
const ROW_MAJOR_SCALAR_LIMIT: usize = 32 * 1024;

#[cfg(target_arch = "aarch64")]
const ROW_MAJOR_CAT_LIMIT: usize = 112 * 1024;
#[cfg(not(target_arch = "aarch64"))]
const ROW_MAJOR_CAT_LIMIT: usize = 32 * 1024;

const MAX_ROW_MAJOR_HIST_BYTES: usize = if ROW_MAJOR_SCALAR_LIMIT > ROW_MAJOR_CAT_LIMIT {
    ROW_MAJOR_SCALAR_LIMIT
} else {
    ROW_MAJOR_CAT_LIMIT
};

// root histograms hold gradient and curvature only: 64 cells for each feature, visited in
// blocks of features whose cells stay in the l1 data cache.
const ROOT_STRIDE: usize = 64;
const ROOT_FEATURES: usize = 64;

#[inline]
const fn scalar_slot_stride(n_bins: usize) -> usize {
    if n_bins <= 2 {
        2
    } else if n_bins <= 64 {
        64
    } else {
        256
    }
}

#[inline(always)]
fn accumulate_4way<const N: usize, const MASK: usize>(
    totals: &mut [Totals; N],
    codes: &[u8],
    i_chunks: &[[usize; 4]],
    t_chunks: &[[Totals; 4]],
    i_rem: &[usize],
    t_rem: &[Totals],
) {
    for (&[i0, i1, i2, i3], &[t0, t1, t2, t3]) in i_chunks.iter().zip(t_chunks) {
        let c0 = usize::from(codes[i0]) & MASK;
        let c1 = usize::from(codes[i1]) & MASK;
        let c2 = usize::from(codes[i2]) & MASK;
        let c3 = usize::from(codes[i3]) & MASK;
        let s0 = &mut totals[c0];
        s0.g += t0.g;
        s0.h += t0.h;
        s0.count += t0.count;
        let s1 = &mut totals[c1];
        s1.g += t1.g;
        s1.h += t1.h;
        s1.count += t1.count;
        let s2 = &mut totals[c2];
        s2.g += t2.g;
        s2.h += t2.h;
        s2.count += t2.count;
        let s3 = &mut totals[c3];
        s3.g += t3.g;
        s3.h += t3.h;
        s3.count += t3.count;
    }
    for (&i, t) in i_rem.iter().zip(t_rem) {
        let slot = &mut totals[usize::from(codes[i]) & MASK];
        slot.g += t.g;
        slot.h += t.h;
        slot.count += t.count;
    }
}

#[inline(always)]
fn accumulate_feature_tile(
    cells: &mut [Totals],
    codes: &[u8],
    i_chunks: &[[usize; 4]],
    t_chunks: &[[Totals; 4]],
    i_rem: &[usize],
    t_rem: &[Totals],
    first_tile: bool,
) {
    let n_bins = cells.len();
    if n_bins == 2 {
        let (mut c0, mut c1) = if first_tile {
            (Totals::default(), Totals::default())
        } else {
            (cells[0], cells[1])
        };
        for (&[i0, i1, i2, i3], &[t0, t1, t2, t3]) in i_chunks.iter().zip(t_chunks) {
            let s0 = if codes[i0] == 0 { &mut c0 } else { &mut c1 };
            s0.g += t0.g;
            s0.h += t0.h;
            s0.count += t0.count;
            let s1 = if codes[i1] == 0 { &mut c0 } else { &mut c1 };
            s1.g += t1.g;
            s1.h += t1.h;
            s1.count += t1.count;
            let s2 = if codes[i2] == 0 { &mut c0 } else { &mut c1 };
            s2.g += t2.g;
            s2.h += t2.h;
            s2.count += t2.count;
            let s3 = if codes[i3] == 0 { &mut c0 } else { &mut c1 };
            s3.g += t3.g;
            s3.h += t3.h;
            s3.count += t3.count;
        }
        for (&i, t) in i_rem.iter().zip(t_rem) {
            let s = if codes[i] == 0 { &mut c0 } else { &mut c1 };
            s.g += t.g;
            s.h += t.h;
            s.count += t.count;
        }
        cells[0] = c0;
        cells[1] = c1;
    } else if n_bins <= 64 {
        let mut acc = [Totals::default(); 64];
        if !first_tile {
            acc[..n_bins].copy_from_slice(cells);
        }
        accumulate_4way::<64, 63>(&mut acc, codes, i_chunks, t_chunks, i_rem, t_rem);
        cells.copy_from_slice(&acc[..n_bins]);
    } else {
        let mut acc = [Totals::default(); 256];
        if !first_tile {
            acc[..n_bins].copy_from_slice(cells);
        }
        accumulate_4way::<256, 255>(&mut acc, codes, i_chunks, t_chunks, i_rem, t_rem);
        cells.copy_from_slice(&acc[..n_bins]);
    }
}

pub(super) struct HistogramBinner {
    pub(super) cuts: Vec<Vec<f64>>,
    pub(super) offsets: Vec<usize>,
    codes: Vec<u8>,
    row_codes: Vec<u8>,
    non_constant: Vec<usize>,
    // rows per bin over every positive-weight row, or empty. trees that start from all of
    // them (boosting and XBART) reuse these counts at each root.
    root_counts: Box<[u32]>,
    smallest_feature: Option<usize>,
    n: usize,
    max_bins: usize,
}

impl HistogramBinner {
    pub(super) fn for_fit<'a>(
        r: &FitRequest<'_>,
        positive: &[usize],
        max_bins: usize,
        shared: Option<&'a BinnedFeatures<'_>>,
        local: &'a mut Option<Self>,
    ) -> Result<&'a Self, Failure> {
        if let Some(binned) = shared {
            return binned.layout(r, positive, max_bins);
        }
        let own = Self::fit_many(r, positive, &[max_bins], true)?.pop();
        Ok(local.insert(own.unwrap()))
    }

    fn fit_many(
        r: &FitRequest<'_>,
        positive: &[usize],
        sizes: &[usize],
        count_roots: bool,
    ) -> Result<Vec<Self>, Failure> {
        let n = r.features.rows();
        let p = r.features.names().len();
        let count_roots = count_roots && u32::try_from(positive.len()).is_ok();
        let mut layouts: Vec<_> = sizes
            .iter()
            .map(|&max_bins| {
                let mut offsets = Vec::with_capacity(p + 1);
                offsets.push(0);
                Self {
                    cuts: Vec::with_capacity(p),
                    offsets,
                    codes: vec![0; n * p],
                    row_codes: Vec::new(),
                    non_constant: Vec::with_capacity(p),
                    root_counts: Box::default(),
                    smallest_feature: None,
                    n,
                    max_bins,
                }
            })
            .collect();
        let mut col_vals = Vec::with_capacity(positive.len());
        let mut values = Vec::with_capacity(positive.len());
        for j in 0..p {
            r.active()?;
            col_vals.clear();
            col_vals.extend(positive.iter().map(|&i| r.features.row(i)[j]));
            values.clear();
            values.extend_from_slice(&col_vals);
            values.sort_unstable_by(f64::total_cmp);
            for layout in &mut layouts {
                let thresholds = Self::thresholds(&values, layout.max_bins);
                if !thresholds.is_empty() {
                    layout.non_constant.push(j);
                    let n_bins = thresholds.len() + 1;
                    let update_smallest = layout
                        .smallest_feature
                        .is_none_or(|prev| n_bins < layout.cuts[prev].len() + 1);
                    if update_smallest {
                        layout.smallest_feature = Some(j);
                    }
                    let column = &mut layout.codes[j * n..(j + 1) * n];
                    for (&i, &value) in positive.iter().zip(&col_vals) {
                        column[i] = thresholds.partition_point(|&cut| cut < value) as u8;
                    }
                }
                layout
                    .offsets
                    .push(layout.offsets[j] + thresholds.len() + 1);
                layout.cuts.push(thresholds);
            }
        }
        for layout in &mut layouts {
            if count_roots {
                layout.root_counts = vec![0; layout.offsets[p]].into_boxed_slice();
                for &j in &layout.non_constant {
                    let counts = &mut layout.root_counts[layout.offsets[j]..];
                    let column = &layout.codes[j * n..(j + 1) * n];
                    for &i in positive {
                        counts[usize::from(column[i])] += 1;
                    }
                }
            }
            if layout.offsets[p] * size_of::<Totals>() <= MAX_ROW_MAJOR_HIST_BYTES {
                let mut row_codes = vec![0u8; n * p];
                for &j in &layout.non_constant {
                    let column = &layout.codes[j * n..(j + 1) * n];
                    for &i in positive {
                        row_codes[i * p + j] = column[i];
                    }
                }
                layout.row_codes = row_codes;
            }
        }
        Ok(layouts)
    }

    fn thresholds(values: &[f64], max_bins: usize) -> Vec<f64> {
        let last = values[values.len() - 1];
        let mut thresholds = Vec::with_capacity(max_bins - 1);
        // Retain rare levels of low-cardinality features. For wider features use
        // empirical quantiles of the positive-weight training rows, counting each once.
        let distinct = 1 + values
            .windows(2)
            .filter(|v| v[0] != v[1])
            .take(max_bins)
            .count();
        if distinct <= max_bins {
            thresholds.extend(values.windows(2).filter(|v| v[0] != v[1]).map(|v| v[0]));
        } else {
            for k in 1..max_bins {
                let rank = (k as u128 * values.len() as u128).div_ceil(max_bins as u128) as usize;
                let cut = values[rank - 1];
                if cut < last && thresholds.last() != Some(&cut) {
                    thresholds.push(cut);
                }
            }
        }
        if thresholds.is_empty() && distinct > 1 {
            // Every requested quantile can equal a repeated maximum.
            let first_max = values.partition_point(|&value| value < last);
            thresholds.push(values[first_max - 1]);
        }
        thresholds
    }

    pub(super) fn binned_bytes(&self) -> usize {
        self.codes.len() + self.row_codes.len()
    }

    pub(super) fn column(&self, feature: usize) -> &[u8] {
        &self.codes[feature * self.n..(feature + 1) * self.n]
    }

    pub(super) fn partition<'a>(
        &self,
        rows: &'a mut [usize],
        feature: usize,
        cut: usize,
    ) -> (&'a mut [usize], &'a mut [usize]) {
        let codes = self.column(feature);
        let cut = cut as u8;
        let mut pivot = 0;
        // swap without branching on the code, which is close to random within a node.
        for i in 0..rows.len() {
            let row = rows[i];
            let first_right = rows[pivot];
            let goes_left = codes[row] <= cut;
            rows[i] = if goes_left { first_right } else { row };
            rows[pivot] = if goes_left { row } else { first_right };
            pivot += usize::from(goes_left);
        }
        rows.split_at_mut(pivot)
    }

    /// Branchless stable two-buffer partition preserving ascending row indices on both sides,
    /// eliminating ~50% data-dependent branch mispredictions while keeping sequential memory access.
    pub(super) fn partition_stable<'a>(
        &self,
        rows: &'a mut [usize],
        feature: usize,
        cut: usize,
        right_buf: &mut Vec<usize>,
    ) -> (&'a mut [usize], &'a mut [usize]) {
        let codes = self.column(feature);
        let cut = cut as u8;
        let n = rows.len();
        if right_buf.len() < n {
            right_buf.resize(n, 0);
        }
        let right_slice = &mut right_buf[..n];
        let mut left = 0usize;
        let mut right = 0usize;
        for i in 0..n {
            let row = rows[i];
            let goes_left = usize::from(codes[row] <= cut);
            rows[left] = row;
            right_slice[right] = row;
            left += goes_left;
            right += 1 - goes_left;
        }
        rows[left..].copy_from_slice(&right_slice[..right]);
        rows.split_at_mut(left)
    }

    #[cfg(test)]
    pub(super) fn histogram(
        &self,
        rows: &[usize],
        terms: &[Totals],
        r: &FitRequest<'_>,
        hist: &mut Vec<Totals>,
    ) -> Result<(), Failure> {
        self.histogram_with_scratch(rows, terms, r, hist, &mut Vec::new())
    }

    pub(super) fn histogram_with_scratch(
        &self,
        rows: &[usize],
        terms: &[Totals],
        r: &FitRequest<'_>,
        hist: &mut Vec<Totals>,
        block_gh: &mut Vec<Totals>,
    ) -> Result<(), Failure> {
        let total_bins = *self.offsets.last().unwrap();
        hist.clear();
        hist.resize(total_bins, Totals::default());
        if self.non_constant.is_empty() {
            return Ok(());
        }
        if !self.row_codes.is_empty() && total_bins * size_of::<Totals>() <= ROW_MAJOR_SCALAR_LIMIT
        {
            let p = self.cuts.len();
            let offsets = &self.offsets[..p];
            let row_codes = &self.row_codes;
            if self.non_constant.len() == p {
                let (off_chunks, off_rem) = offsets.as_chunks::<4>();
                for block in rows.chunks(256) {
                    r.active()?;
                    for &i in block {
                        let t = terms[i];
                        let row = &row_codes[i * p..(i + 1) * p];
                        let (code_chunks, code_rem) = row.as_chunks::<4>();
                        for (&[o0, o1, o2, o3], &[c0, c1, c2, c3]) in
                            off_chunks.iter().zip(code_chunks)
                        {
                            let b0 = o0 + usize::from(c0);
                            let b1 = o1 + usize::from(c1);
                            let b2 = o2 + usize::from(c2);
                            let b3 = o3 + usize::from(c3);
                            let h0 = &mut hist[b0];
                            h0.g += t.g;
                            h0.h += t.h;
                            h0.count += t.count;
                            let h1 = &mut hist[b1];
                            h1.g += t.g;
                            h1.h += t.h;
                            h1.count += t.count;
                            let h2 = &mut hist[b2];
                            h2.g += t.g;
                            h2.h += t.h;
                            h2.count += t.count;
                            let h3 = &mut hist[b3];
                            h3.g += t.g;
                            h3.h += t.h;
                            h3.count += t.count;
                        }
                        for (&off, &code) in off_rem.iter().zip(code_rem) {
                            let cell = &mut hist[off + usize::from(code)];
                            cell.g += t.g;
                            cell.h += t.h;
                            cell.count += t.count;
                        }
                    }
                }
            } else {
                for block in rows.chunks(256) {
                    r.active()?;
                    for &i in block {
                        let t = terms[i];
                        let row = &row_codes[i * p..(i + 1) * p];
                        for &feature in &self.non_constant {
                            let cell = &mut hist[offsets[feature] + usize::from(row[feature])];
                            cell.g += t.g;
                            cell.h += t.h;
                            cell.count += t.count;
                        }
                    }
                }
            }
            return Ok(());
        }
        const HIST_TILE: usize = 1024;
        let tile = rows.len().min(HIST_TILE);
        if block_gh.len() < tile {
            block_gh.resize(tile, Totals::default());
        }
        for (tile_idx, block) in rows.chunks(HIST_TILE).enumerate() {
            r.active()?;
            let gh = &mut block_gh[..block.len()];
            for (slot, &i) in gh.iter_mut().zip(block) {
                *slot = terms[i];
            }
            let (i_chunks, i_rem) = block.as_chunks::<4>();
            let (t_chunks, t_rem) = gh.as_chunks::<4>();
            let first_tile = tile_idx == 0;
            for &feature in &self.non_constant {
                let cells = &mut hist[self.offsets[feature]..self.offsets[feature + 1]];
                let codes = self.column(feature);
                accumulate_feature_tile(cells, codes, i_chunks, t_chunks, i_rem, t_rem, first_tile);
            }
        }
        Ok(())
    }

    /// Whether `root_histogram` can be used in place of the general histogram.
    pub(super) fn counts_roots(&self) -> bool {
        !self.root_counts.is_empty()
    }

    /// Histogram of every positive-weight row, each present once in ascending order.
    /// The bin counts are already known, so only gradient and curvature are summed.
    pub(super) fn root_histogram(
        &self,
        rows: &[usize],
        terms: &[Totals],
        r: &FitRequest<'_>,
        hist: &mut Vec<Totals>,
        pairs: &mut Vec<[f64; 2]>,
    ) -> Result<(), Failure> {
        debug_assert!(rows.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(rows.iter().all(|&i| terms[i].count == 1));
        let total_bins = *self.offsets.last().unwrap();
        hist.clear();
        if self.non_constant.is_empty() {
            hist.resize(total_bins, Totals::default());
            return Ok(());
        }
        pairs.clear();
        // the fixed stride needs up to 64 cells per feature. close to 64 bins, the table and
        // the bin counts fit within the one histogram that the admitted workspace never uses.
        if !self.row_codes.is_empty() && (52..=ROOT_STRIDE).contains(&self.max_bins) {
            let p = self.cuts.len();
            pairs.resize(p * ROOT_STRIDE, [0.0; 2]);
            let (tables, _) = pairs.as_chunks_mut::<ROOT_STRIDE>();
            for block in rows.chunks(256) {
                r.active()?;
                for (part, tables) in tables.chunks_mut(ROOT_FEATURES).enumerate() {
                    let first = part * ROOT_FEATURES;
                    for &i in block {
                        let Totals { g, h, .. } = terms[i];
                        let codes = &self.row_codes[i * p + first..][..tables.len()];
                        for (table, &code) in tables.iter_mut().zip(codes) {
                            let cell = &mut table[usize::from(code) % ROOT_STRIDE];
                            cell[0] += g;
                            cell[1] += h;
                        }
                    }
                }
            }
            hist.reserve(total_bins);
            for (table, offsets) in tables.iter().zip(self.offsets.windows(2)) {
                let counts = &self.root_counts[offsets[0]..offsets[1]];
                hist.extend(table.iter().zip(counts).map(Totals::from_pair));
            }
            return Ok(());
        }
        pairs.resize(total_bins, [0.0; 2]);
        let mut local = [[0.0; 2]; 256];
        for block in rows.chunks(1024) {
            r.active()?;
            for &feature in &self.non_constant {
                let codes = self.column(feature);
                let cells = &mut pairs[self.offsets[feature]..self.offsets[feature + 1]];
                local[..cells.len()].copy_from_slice(cells);
                for &i in block {
                    let Totals { g, h, .. } = terms[i];
                    let cell = &mut local[usize::from(codes[i])];
                    cell[0] += g;
                    cell[1] += h;
                }
                cells.copy_from_slice(&local[..cells.len()]);
            }
        }
        hist.extend(pairs.iter().zip(&self.root_counts).map(Totals::from_pair));
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn histogram_features(
        &self,
        rows: &[usize],
        features: &[usize],
        terms: &[Totals],
        r: &FitRequest<'_>,
        hist: &mut [Totals],
    ) -> Result<(), Failure> {
        self.histogram_features_with_scratch(rows, features, terms, r, hist, &mut Vec::new())
    }

    pub(super) fn histogram_features_with_scratch(
        &self,
        rows: &[usize],
        features: &[usize],
        terms: &[Totals],
        r: &FitRequest<'_>,
        hist: &mut [Totals],
        block_gh: &mut Vec<Totals>,
    ) -> Result<(), Failure> {
        for &feature in features {
            hist[self.offsets[feature]..self.offsets[feature + 1]].fill(Totals::default());
        }
        const HIST_TILE: usize = 1024;
        let tile = rows.len().min(HIST_TILE);
        if block_gh.len() < tile {
            block_gh.resize(tile, Totals::default());
        }
        for (tile_idx, block) in rows.chunks(HIST_TILE).enumerate() {
            r.active()?;
            let gh = &mut block_gh[..block.len()];
            for (slot, &i) in gh.iter_mut().zip(block) {
                *slot = terms[i];
            }
            let (i_chunks, i_rem) = block.as_chunks::<4>();
            let (t_chunks, t_rem) = gh.as_chunks::<4>();
            let first_tile = tile_idx == 0;
            for &feature in features {
                let cells = &mut hist[self.offsets[feature]..self.offsets[feature + 1]];
                if cells.len() <= 1 {
                    continue;
                }
                let codes = self.column(feature);
                accumulate_feature_tile(cells, codes, i_chunks, t_chunks, i_rem, t_rem, first_tile);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
enum TreeNode {
    Leaf {
        leaf_value: f64,
    },
    ProbabilityLeaf {
        offset: u32,
    },
    Split {
        feature: u32,
        threshold: f64,
        left: u32,
        right: u32,
    },
}

#[derive(Debug, Serialize)]
pub(super) struct FlatTree<P: AsRef<[f64]> = [f64; 0]> {
    nodes: Vec<TreeNode>,
    // The scalar tree carries a zero-sized pool and keeps its original serialisation.
    #[serde(skip_serializing_if = "empty_pool")]
    leaf_probs: P,
}

fn empty_pool<P: AsRef<[f64]>>(pool: &P) -> bool {
    pool.as_ref().is_empty()
}

pub(super) type ProbabilityTree = FlatTree<Vec<f64>>;

impl<P: Default + AsRef<[f64]>> FlatTree<P> {
    pub(super) fn with_capacity(nodes: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(nodes),
            leaf_probs: P::default(),
        }
    }

    pub(super) fn push_leaf(&mut self, leaf_value: f64) -> usize {
        let node = self.nodes.len();
        self.nodes.push(TreeNode::Leaf { leaf_value });
        node
    }

    pub(super) fn set_split(
        &mut self,
        node: usize,
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    ) -> Result<(), Failure> {
        self.nodes[node] = TreeNode::Split {
            feature: u32::try_from(feature).map_err(|_| Failure::WorkspaceExceeded)?,
            threshold,
            left: u32::try_from(left).map_err(|_| Failure::WorkspaceExceeded)?,
            right: u32::try_from(right).map_err(|_| Failure::WorkspaceExceeded)?,
        };
        Ok(())
    }

    pub(super) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn leaf(&self, x: &[f64]) -> Result<&TreeNode, Failure> {
        let mut at = 0;
        loop {
            let node = self.nodes.get(at).ok_or(Failure::NumericalFailure)?;
            match *node {
                TreeNode::Leaf { .. } | TreeNode::ProbabilityLeaf { .. } => return Ok(node),
                TreeNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    let value = x.get(feature as usize).ok_or(Failure::InvalidDesign)?;
                    at = if *value <= threshold {
                        left as usize
                    } else {
                        right as usize
                    };
                }
            }
        }
    }
}

impl FlatTree {
    pub(super) fn clear(&mut self) {
        self.nodes.clear();
    }

    pub(super) fn retain_nodes(&mut self, last_tree: bool) -> Self {
        // Move the growth buffer into the last tree to stay within the admitted bound.
        let nodes = if last_tree {
            std::mem::take(&mut self.nodes)
        } else {
            self.nodes.clone()
        };
        Self {
            nodes,
            leaf_probs: [],
        }
    }

    pub(super) fn predict(&self, x: &[f64]) -> Result<f64, Failure> {
        let TreeNode::Leaf { leaf_value } = self.leaf(x)? else {
            return Err(Failure::NumericalFailure);
        };
        Ok(*leaf_value)
    }

    pub(super) fn is_valid_scalar_dag(&self, p: usize) -> bool {
        let n = self.nodes.len();
        n > 0
            && self
                .nodes
                .iter()
                .enumerate()
                .all(|(idx, node)| match *node {
                    TreeNode::Leaf { .. } => true,
                    TreeNode::Split {
                        feature,
                        left,
                        right,
                        ..
                    } => {
                        (feature as usize) < p
                            && (left as usize) > idx
                            && (right as usize) > idx
                            && (left as usize) < n
                            && (right as usize) < n
                    }
                    TreeNode::ProbabilityLeaf { .. } => false,
                })
    }

    /// Evaluate this tree over `dst.len()` contiguous rows starting at `start` using 4-way
    /// interleaved descent while preserving exact per-row floating-point accumulation.
    pub(super) fn predict_add_block_validated(
        &self,
        features: &crate::DesignMatrix,
        start: usize,
        dst: &mut [f64],
        validated_dag: bool,
        mut apply: impl FnMut(&mut f64, f64),
    ) -> Result<(), Failure> {
        if !validated_dag || dst.len() < 4 {
            for (offset, slot) in dst.iter_mut().enumerate() {
                apply(slot, self.predict(features.row(start + offset))?);
            }
            return Ok(());
        }
        let nodes = self.nodes.as_slice();
        let (chunks, rem) = dst.as_chunks_mut::<4>();
        let mut row_idx = start;
        for out in chunks {
            let r0 = features.row(row_idx);
            let r1 = features.row(row_idx + 1);
            let r2 = features.row(row_idx + 2);
            let r3 = features.row(row_idx + 3);
            let mut a0 = 0usize;
            let mut a1 = 0usize;
            let mut a2 = 0usize;
            let mut a3 = 0usize;
            loop {
                let mut active = false;
                if let TreeNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } = nodes[a0]
                {
                    a0 = if r0[feature as usize] <= threshold {
                        left as usize
                    } else {
                        right as usize
                    };
                    active = true;
                }
                if let TreeNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } = nodes[a1]
                {
                    a1 = if r1[feature as usize] <= threshold {
                        left as usize
                    } else {
                        right as usize
                    };
                    active = true;
                }
                if let TreeNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } = nodes[a2]
                {
                    a2 = if r2[feature as usize] <= threshold {
                        left as usize
                    } else {
                        right as usize
                    };
                    active = true;
                }
                if let TreeNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } = nodes[a3]
                {
                    a3 = if r3[feature as usize] <= threshold {
                        left as usize
                    } else {
                        right as usize
                    };
                    active = true;
                }
                if !active {
                    break;
                }
            }
            let TreeNode::Leaf { leaf_value: v0 } = nodes[a0] else {
                return Err(Failure::NumericalFailure);
            };
            let TreeNode::Leaf { leaf_value: v1 } = nodes[a1] else {
                return Err(Failure::NumericalFailure);
            };
            let TreeNode::Leaf { leaf_value: v2 } = nodes[a2] else {
                return Err(Failure::NumericalFailure);
            };
            let TreeNode::Leaf { leaf_value: v3 } = nodes[a3] else {
                return Err(Failure::NumericalFailure);
            };
            apply(&mut out[0], v0);
            apply(&mut out[1], v1);
            apply(&mut out[2], v2);
            apply(&mut out[3], v3);
            row_idx += 4;
        }
        for slot in rem {
            let x = features.row(row_idx);
            let mut at = 0usize;
            loop {
                match nodes[at] {
                    TreeNode::Leaf { leaf_value } => {
                        apply(slot, leaf_value);
                        break;
                    }
                    TreeNode::Split {
                        feature,
                        threshold,
                        left,
                        right,
                    } => {
                        at = if x[feature as usize] <= threshold {
                            left as usize
                        } else {
                            right as usize
                        };
                    }
                    TreeNode::ProbabilityLeaf { .. } => return Err(Failure::NumericalFailure),
                }
            }
            row_idx += 1;
        }
        Ok(())
    }
}

impl ProbabilityTree {
    pub(super) fn probabilities(&self, x: &[f64], k: usize) -> Result<&[f64], Failure> {
        let TreeNode::ProbabilityLeaf { offset } = *self.leaf(x)? else {
            return Err(Failure::NumericalFailure);
        };
        let offset = offset as usize;
        self.leaf_probs
            .get(offset..)
            .and_then(|tail| tail.get(..k))
            .ok_or(Failure::NumericalFailure)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Totals {
    pub(super) g: f64,
    pub(super) h: f64,
    pub(super) count: usize,
}

impl Totals {
    pub(super) fn row(g: f64, h: f64) -> Self {
        Self { g, h, count: 1 }
    }
    pub(super) fn weighted_row(g: f64, h: f64, count: usize) -> Self {
        Self { g, h, count }
    }
    fn from_pair((&[g, h], &count): (&[f64; 2], &u32)) -> Self {
        Self {
            g,
            h,
            count: count as usize,
        }
    }
    pub(super) fn add(&mut self, other: Self) {
        self.g += other.g;
        self.h += other.h;
        self.count += other.count;
    }
    fn score(self, lambda: f64) -> f64 {
        self.g / (self.h + lambda) * self.g
    }
}

#[derive(Clone, Copy)]
pub(super) struct Growth {
    pub(super) depth: usize,
    pub(super) min_size: usize,
    pub(super) mtry: usize,
    pub(super) l2: f64,
    pub(super) min_h: f64,
    pub(super) min_gain: f64,
    pub(super) forest: bool,
}

impl Growth {
    pub(super) fn relative_to_root(self, root_hessian: f64) -> Self {
        Self {
            l2: self.l2 * root_hessian,
            min_h: self.min_h * root_hessian,
            ..self
        }
    }

    #[inline]
    fn gain_with_root(
        &self,
        left: Totals,
        right: Totals,
        parent_h: f64,
        inv_parent_h: f64,
        parent_score: f64,
    ) -> (f64, f64) {
        // Compare gains at the precision of their operands. This retains the first
        // candidate when rescaling weights only changes floating-point roundoff.
        let eps = 64.0 * f64::EPSILON;
        if self.forest {
            // Equivalent to the weighted squared-error reduction using the three scores.
            let a = left.g / left.h;
            let b = right.g / right.h;
            let difference = a - b;
            let factor = if inv_parent_h.is_finite() {
                (left.h * inv_parent_h) * right.h
            } else {
                (left.h / parent_h) * right.h
            };
            let gain = factor * difference * difference;
            return (gain, eps * factor * difference.abs() * (a.abs() + b.abs()));
        }
        let children = left.score(self.l2) + right.score(self.l2);
        let gain = 0.5 * (children - parent_score) - self.min_gain;
        (
            gain,
            eps * (0.5 * children + 0.5 * parent_score + self.min_gain),
        )
    }

    fn admits(&self, child: Totals) -> bool {
        // Count is exact. A Hessian equal to the threshold can round to either side.
        child.count >= self.min_size
            && child.h > 0.0
            && self.min_h - child.h <= 32.0 * f64::EPSILON * self.min_h
    }

    pub(super) fn max_nodes(&self, rows: usize) -> usize {
        let leaves = (rows / self.min_size)
            .max(1)
            .min(1usize.checked_shl(self.depth as u32).unwrap_or(usize::MAX));
        leaves.saturating_mul(2) - 1
    }

    // Admit the retained ensemble, row workspaces and one sibling histogram per
    // active depth before allocation. Scalar trees need no class storage.
    pub(super) fn workspace(
        &self,
        n: usize,
        p: usize,
        bins: usize,
        draws: usize,
        rounds: usize,
        classes: Option<usize>,
    ) -> Result<usize, Failure> {
        let k = classes.unwrap_or(0);
        let trees = match classes {
            Some(0 | 1) => return Err(Failure::InvalidResponse),
            Some(k) if !self.forest => rounds.checked_mul(k).ok_or(Failure::WorkspaceExceeded)?,
            _ => rounds,
        };
        let mut bytes = 0usize;
        let mut charge = |factors: &[usize]| -> Option<()> {
            bytes =
                bytes.checked_add(factors.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?)?;
            Some(())
        };
        let bound = (|| {
            charge(&[2, n, p])?; // column-major and row-major codes
            charge(&[p, bins - 1, size_of::<f64>()])?; // thresholds
            charge(&[p, size_of::<Vec<f64>>() + 6 * size_of::<usize>()])?; // offsets, feature order, recount and diagnostics
            charge(&[n, size_of::<Totals>() + size_of::<[u64; 8]>()])?; // weights, labels, indices, sort scratch and margins
            charge(&[self.depth + 1, p, bins, size_of::<Totals>()])?;
            charge(&[256, size_of::<Totals>()])?; // fixed stack suffix scan
            let tile = n.min(1024);
            charge(&[tile, size_of::<Totals>()])?; // lazy block_terms gather scratch
            if self.forest {
                let slot = if classes.is_some() {
                    bins
                } else {
                    scalar_slot_stride(bins)
                };
                let mtry_bins = self.mtry.min(p).checked_mul(slot)?;
                charge(&[mtry_bins, size_of::<Totals>()])?; // small_totals
                if classes.is_none() {
                    charge(&[256 + 128, size_of::<Totals>()])?; // touched_table + packed_totals + packed_suffix
                }
            }
            charge(&[trees, size_of::<FlatTree>()])?;
            charge(&[trees, self.max_nodes(draws), size_of::<TreeNode>()])?;
            charge(&[128])?; // offsets sentinel and binary class vectors
            if classes.is_some() {
                charge(&[k, 128])?; // class lookup, supports, priors and per-row prediction
                charge(&[tile, size_of::<(f64, usize, usize)>()])?; // lazy block_hlc gather scratch
                if self.forest {
                    charge(&[trees, size_of::<Vec<f64>>()])?;
                    let leaves = self.max_nodes(draws).div_ceil(2);
                    charge(&[trees, leaves, k, size_of::<f64>()])?;
                    charge(&[self.depth + 1, p, bins, k, size_of::<ClassCell>()])?;
                    let mtry_bins = self.mtry.min(p).checked_mul(bins)?;
                    charge(&[mtry_bins, k, size_of::<f64>()])?; // small_classes
                    charge(&[256 + 128, size_of::<Totals>()])?; // touched_cat_totals + packed_totals + packed_suffix
                    charge(&[256 + 64, k, size_of::<f64>()])?; // touched_cat_classes + packed_cat_classes
                    charge(&[bins + 1, k, size_of::<f64>()])?; // suffix and left scan
                } else {
                    charge(&[2, n, k, size_of::<f64>()])?; // margins and frozen probabilities
                }
            }
            Some(())
        })();
        bound
            .map(|()| bytes)
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or(Failure::WorkspaceExceeded)
    }
}

// Return true when cancellation requires a direct count of this feature's rows.
fn subtract_histogram(parent: &mut [Totals], small: &[Totals], root_mass: f64) -> bool {
    let mut recount = false;
    for (bin, sub) in parent.iter_mut().zip(small) {
        if sub.count == 0 {
            continue;
        }
        bin.count -= sub.count;
        if bin.count == 0 {
            *bin = Totals::default();
        } else {
            bin.g -= sub.g;
            bin.h -= sub.h;
            recount |= (sub.h > 0.0 && bin.h < 1e-8 * root_mass)
                || (sub.g != 0.0 && bin.g.abs() < 1e-8 * sub.g.abs());
        }
    }
    recount
}

pub(super) fn subtract_totals_per_feature(
    parent: &mut [Totals],
    small: &[Totals],
    offsets: &[usize],
    root_mass: f64,
    recount: &mut Vec<usize>,
) {
    recount.clear();
    for (feature, window) in offsets.windows(2).enumerate() {
        let (start, end) = (window[0], window[1]);
        if end - start <= 1 {
            continue;
        }
        if subtract_histogram(&mut parent[start..end], &small[start..end], root_mass) {
            recount.push(feature);
        }
    }
}

#[derive(Clone, Copy)]
struct Split {
    feature: usize,
    cut: usize,
    gain: f64,
    roundoff: f64,
    left_count: usize,
}

#[derive(Default)]
struct Histogram {
    totals: Vec<Totals>,
    // Counts distinguish empty class cells from tiny masses lost to cancellation.
    classes: Vec<ClassCell>,
}

#[derive(Default, Clone, Copy)]
struct ClassCell {
    mass: f64,
    count: usize,
}

impl Histogram {
    /// Subtract the directly counted child feature by feature. Only features with a
    /// cancelled nonempty bin are returned for direct recount.
    fn subtract_per_feature(
        &mut self,
        child: &Self,
        offsets: &[usize],
        k: usize,
        root_mass: f64,
        recount: &mut Vec<usize>,
    ) {
        recount.clear();
        for (feature, window) in offsets.windows(2).enumerate() {
            let (start, end) = (window[0], window[1]);
            if end - start <= 1 {
                continue;
            }
            let mut needs_recount = subtract_histogram(
                &mut self.totals[start..end],
                &child.totals[start..end],
                root_mass,
            );
            if k > 0 {
                for (cell, sub) in self.classes[start * k..end * k]
                    .iter_mut()
                    .zip(&child.classes[start * k..end * k])
                {
                    cell.count -= sub.count;
                    if cell.count == 0 {
                        cell.mass = 0.0;
                    } else if sub.count > 0 {
                        cell.mass -= sub.mass;
                        needs_recount |= cell.mass < 1e-8 * root_mass;
                    }
                }
            }
            if needs_recount {
                recount.push(feature);
            }
        }
    }
}

// cuts whose child sums are held at once. one feature has at most 63 at the default bins.
const CUT_CHUNK: usize = 64;

/// Child sums at consecutive cuts of one feature, laid out so that a loop over the cuts
/// runs in vector lanes. Both children are large enough at every cut.
pub(super) struct CutSums<'a> {
    pub(super) first: usize,
    // gradient and curvature on each side.
    pub(super) left: &'a [[f64; 2]],
    pub(super) right: &'a [[f64; 2]],
    // training rows up to the previous cut and up to this one. a cut above an empty bin
    // repeats the count, and is not a candidate.
    pub(super) before: &'a [usize],
    pub(super) left_rows: &'a [usize],
}

/// Reusable buffers for `CutSums`, within the charge for one 256-bin suffix.
#[derive(Default)]
pub(super) struct CutScan {
    left: Vec<[f64; 2]>,
    right: Vec<[f64; 2]>,
    rows: Vec<usize>,
}

impl CutScan {
    // the most cuts that one feature can have.
    const MAX_CUTS: usize = 255;

    /// Sum the bins of one feature from both ends, then visit the cuts whose children are
    /// both admitted. Bins hold no negative curvature, so these cuts are consecutive.
    #[inline(always)]
    pub(super) fn visit(
        &mut self,
        bins: &[Totals],
        admits: impl Fn(Totals) -> bool,
        mut visitor: impl FnMut(CutSums<'_>) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let cuts = bins.len() - 1;
        if cuts == 0 {
            return Ok(());
        }
        if self.right.is_empty() {
            self.left = vec![[0.0; 2]; CUT_CHUNK];
            self.rows = vec![0; CUT_CHUNK + 1];
            self.right = vec![[0.0; 2]; Self::MAX_CUTS];
        }
        let right = &mut self.right[..cuts];
        let from_right = right.iter_mut().zip(&bins[1..]).rev();
        let mut node = Totals::default();
        let together = cuts <= CUT_CHUNK;
        if together {
            // neither running sum waits for the other.
            let mut sum = Totals::default();
            let left = self.left[..cuts].iter_mut().zip(&mut self.rows[1..=cuts]);
            for (((slot, rows), &bin), (right, &last)) in left.zip(bins).zip(from_right) {
                sum.add(bin);
                *slot = [sum.g, sum.h];
                *rows = sum.count;
                node.add(last);
                *right = [node.g, node.h];
            }
        } else {
            for (right, &last) in from_right {
                node.add(last);
                *right = [node.g, node.h];
            }
        }
        let node_rows = node.count + bins[0].count;
        let mut sum = Totals::default();
        for (index, bins) in bins[..cuts].chunks(CUT_CHUNK).enumerate() {
            let len = bins.len();
            let first = index * CUT_CHUNK;
            self.rows[0] = sum.count;
            if !together {
                let left = self.left[..len].iter_mut().zip(&mut self.rows[1..=len]);
                for ((slot, rows), &bin) in left.zip(bins) {
                    sum.add(bin);
                    *slot = [sum.g, sum.h];
                    *rows = sum.count;
                }
            }
            let (left, right) = (&self.left[..len], &self.right[first..first + len]);
            let (before, left_rows) = (&self.rows[..len], &self.rows[1..=len]);
            let side = |[g, h]: [f64; 2], count| admits(Totals { g, h, count });
            let Some(start) = (0..len).find(|&cut| side(left[cut], left_rows[cut])) else {
                continue;
            };
            let admits_right = |&cut: &usize| side(right[cut], node_rows - left_rows[cut]);
            let Some(last) = (start..len).rfind(admits_right) else {
                break;
            };
            visitor(CutSums {
                first: first + start,
                left: &left[start..=last],
                right: &right[start..=last],
                before: &before[start..=last],
                left_rows: &left_rows[start..=last],
            })?;
        }
        Ok(())
    }

    /// Offer every cut of one feature, given its consecutive bins or only the occupied ones.
    #[allow(clippy::too_many_arguments)]
    fn scan(
        &mut self,
        growth: &Growth,
        bins: &[Totals],
        feature: usize,
        bin_of: impl Fn(usize) -> usize,
        parent_h: f64,
        parent_score: f64,
        best: &mut Option<Split>,
    ) -> Result<(), Failure> {
        let inv_parent_h = parent_h.recip();
        let evaluate = |[left_g, left_h]: [f64; 2], [right_g, right_h]: [f64; 2]| {
            let (left, right) = (Totals::row(left_g, left_h), Totals::row(right_g, right_h));
            growth.gain_with_root(left, right, parent_h, inv_parent_h, parent_score)
        };
        let admits = |child| growth.admits(child);
        self.visit(bins, admits, |sums| {
            let len = sums.left.len();
            let mut gains = [f64::NEG_INFINITY; CUT_CHUNK];
            let gains = &mut gains[..len];
            let (right, before) = (&sums.right[..len], &sums.before[..len]);
            let left_rows = &sums.left_rows[..len];
            let mut invalid = 0u64;
            for cut in 0..len {
                let (gain, roundoff) = evaluate(sums.left[cut], right[cut]);
                let occupied = left_rows[cut] > before[cut];
                invalid |= u64::from(occupied & !(gain.is_finite() & roundoff.is_finite()));
                gains[cut] = if occupied { gain } else { f64::NEG_INFINITY };
            }
            if invalid != 0 {
                return Err(Failure::NumericalFailure);
            }
            // an improvement exceeds the best gain, or zero, so most features stop here.
            if largest(gains) <= best.map_or(0.0, |s| s.gain) {
                return Ok(());
            }
            for (cut, &gain) in gains.iter().enumerate() {
                if gain <= best.map_or(0.0, |s| s.gain) {
                    continue;
                }
                let (_, roundoff) = evaluate(sums.left[cut], right[cut]);
                let improves = best.map_or(gain > roundoff, |s| {
                    gain - s.gain > roundoff.max(s.roundoff)
                });
                if improves {
                    *best = Some(Split {
                        feature,
                        cut: bin_of(sums.first + cut),
                        gain,
                        roundoff,
                        left_count: left_rows[cut],
                    });
                }
            }
            Ok(())
        })
    }
}

/// Largest value, ignoring NaN.
pub(super) fn largest(values: &[f64]) -> f64 {
    let (chunks, rest) = values.as_chunks::<8>();
    let mut lanes = [f64::NEG_INFINITY; 8];
    for chunk in chunks {
        for (lane, &value) in lanes.iter_mut().zip(chunk) {
            *lane = if value > *lane { value } else { *lane };
        }
    }
    lanes.iter().chain(rest).copied().fold(lanes[0], f64::max)
}

trait ClassMass: Copy {
    fn mass(self) -> f64;
}

impl ClassMass for ClassCell {
    #[inline(always)]
    fn mass(self) -> f64 {
        self.mass
    }
}

impl ClassMass for f64 {
    #[inline(always)]
    fn mass(self) -> f64 {
        self
    }
}

// 52 bits lift a subnormal weight into the normal range. A node has at most
// 2^64 draws of weight at most one, so 64 more bits cover division by its mass.
const GAIN_SCALE: f64 = (1_u128 << (52 + 64)) as f64;

/// The Gini reduction, scaled by `GAIN_SCALE`, and its roundoff. It is the product of the
/// child mass fractions times the squared distance between their class probabilities.
#[inline(always)]
fn gini_gain(left: &[f64], right: &[f64], node_mass: f64) -> (f64, f64) {
    let mut left_mass = 0.0;
    let mut right_mass = 0.0;
    for (&a, &b) in left.iter().zip(right) {
        left_mass += a;
        right_mass += b;
    }
    let mass = left_mass + right_mass;
    let scaled_small_share = (left_mass.min(right_mass) * GAIN_SCALE) / node_mass;
    let factor = scaled_small_share * (left_mass.max(right_mass) / mass);
    let mut squared = 0.0;
    let mut error = 0.0;
    for (&a, &b) in left.iter().zip(right) {
        let (a, b) = (a / left_mass, b / right_mass);
        let difference = a - b;
        squared += difference * difference;
        error += difference.abs() * (a + b);
    }
    (factor * squared, 64.0 * f64::EPSILON * factor * error)
}

/// Class masses on either side of the cuts of one feature.
#[derive(Default)]
struct ClassScan {
    node: Vec<f64>,
    left: Vec<f64>,
    // inclusive sums from the last occupied bin keep a rare right child independent of
    // left-child roundoff. they are built only for a feature with a promising cut.
    right: Vec<f64>,
    right_totals: Vec<Totals>,
}

impl ClassScan {
    /// Set the node's class masses, from its rows or from the bins of the next feature.
    fn begin_node(&mut self, k: usize, masses: impl Iterator<Item = (usize, f64)>) {
        self.left.resize(k, 0.0);
        self.node.clear();
        self.node.resize(k, 0.0);
        for (class, mass) in masses {
            self.node[class] += mass;
        }
    }

    /// Offer the cut above each occupied bin of one feature. Bins are given in order.
    #[allow(clippy::too_many_arguments)]
    fn scan<M: ClassMass>(
        &mut self,
        growth: &Growth,
        parent: Totals,
        feature: usize,
        occupied: &[u8],
        totals: &[Totals],
        cells: &[M],
        best: &mut Option<Split>,
    ) -> Result<(), Failure> {
        macro_rules! scan {
            ($k:literal) => {
                self.scan_classes::<$k, M>(growth, parent, feature, occupied, totals, cells, best)
            };
        }
        match self.node.len() {
            2 => scan!(2),
            3 => scan!(3),
            4 => scan!(4),
            5 => scan!(5),
            6 => scan!(6),
            7 => scan!(7),
            8 => scan!(8),
            _ => scan!(0),
        }
    }

    /// `K` is the number of classes, or zero when it is known only at run time.
    #[allow(clippy::too_many_arguments)]
    fn scan_classes<const K: usize, M: ClassMass>(
        &mut self,
        growth: &Growth,
        parent: Totals,
        feature: usize,
        occupied: &[u8],
        totals: &[Totals],
        cells: &[M],
        best: &mut Option<Split>,
    ) -> Result<(), Failure> {
        let k = if K == 0 { self.node.len() } else { K };
        let node = &self.node[..k];
        let left_classes = &mut self.left[..k];
        left_classes.fill(0.0);
        let (mass, squares, _) = moments(node, node);
        // the gain equals sum(left^2)/left + sum(right^2)/right - sum(node^2)/node, up to
        // scale. a cut can improve only if its first two terms exceed this bound. the slack
        // covers the roundoff of a sum over every row, and of sums over the classes that are
        // then divided by the mass of one side, at least 1e-4 of the node's.
        let roundoff = f64::EPSILON * (8.0 * parent.count as f64 + 4e4 * k as f64);
        let slack = (1e-8 + roundoff) * mass;
        // cuts with a smaller side are always scored in full. in a node this light, that is
        // every cut, since the products below could underflow.
        let smallest = if mass > 1e-80 {
            1e-4 * mass
        } else {
            f64::INFINITY
        };
        let bound = |best: &Option<Split>| {
            squares / mass + best.map_or(0.0, |s| s.gain) / GAIN_SCALE * parent.h - slack
        };
        let mut needed = bound(best);
        let mut suffix_ready = false;
        let mut left = Totals::default();
        for (index, &bin) in occupied[..occupied.len() - 1].iter().enumerate() {
            let bin = usize::from(bin);
            left.add(totals[bin]);
            if parent.count - left.count < growth.min_size {
                break;
            }
            for (sum, cell) in left_classes.iter_mut().zip(&cells[bin * k..(bin + 1) * k]) {
                *sum += cell.mass();
            }
            if left.count < growth.min_size {
                continue;
            }
            let (left_mass, left_squares, cross) = moments(left_classes, node);
            let right_mass = mass - left_mass;
            if left_mass.min(right_mass) > smallest {
                let right_squares = squares - 2.0 * cross + left_squares;
                if left_squares * right_mass + right_squares * left_mass
                    <= needed * (left_mass * right_mass)
                {
                    continue;
                }
            }
            if !suffix_ready {
                let more = (occupied.len() * k).saturating_sub(self.right.len());
                self.right.reserve_exact(more);
                self.right.resize(self.right.len() + more, 0.0);
                self.right_totals.resize(256, Totals::default());
                sum_from_right::<K, M>(
                    k,
                    occupied,
                    totals,
                    cells,
                    &mut self.right,
                    &mut self.right_totals,
                );
                suffix_ready = true;
            }
            if !growth.admits(left) || !growth.admits(self.right_totals[index + 1]) {
                continue;
            }
            let right_classes = &self.right[(index + 1) * k..(index + 2) * k];
            let (gain, roundoff) = gini_gain(left_classes, right_classes, parent.h);
            if !gain.is_finite() || !roundoff.is_finite() {
                return Err(Failure::NumericalFailure);
            }
            let improves = best.map_or(gain > roundoff, |s| {
                gain - s.gain > roundoff.max(s.roundoff)
            });
            if improves {
                *best = Some(Split {
                    feature,
                    cut: bin,
                    gain,
                    roundoff,
                    left_count: left.count,
                });
                needed = bound(best);
            }
        }
        Ok(())
    }
}

/// The bins that hold at least one row, in order.
fn occupied_bins<'a>(totals: &[Totals], buffer: &'a mut [u8; 256]) -> &'a [u8] {
    let mut len = 0;
    for (bin, total) in totals.iter().enumerate() {
        buffer[len % 256] = bin as u8;
        len += usize::from(total.count > 0);
    }
    &buffer[..len]
}

/// Inclusive totals and class masses from the last occupied bin.
fn sum_from_right<const K: usize, M: ClassMass>(
    k: usize,
    occupied: &[u8],
    totals: &[Totals],
    cells: &[M],
    classes: &mut [f64],
    sums: &mut [Totals],
) {
    let k = if K == 0 { k } else { K };
    let mut sum = Totals::default();
    for (index, &bin) in occupied.iter().enumerate().rev() {
        let bin = usize::from(bin);
        sum.add(totals[bin]);
        sums[index] = sum;
        let (own, after) = classes[index * k..].split_at_mut(k);
        for (class, slot) in own.iter_mut().enumerate() {
            let next = if index + 1 < occupied.len() {
                after[class]
            } else {
                0.0
            };
            *slot = next + cells[bin * k + class].mass();
        }
    }
}

/// Sum of `a`, sum of its squares and its product with `b`, summed in lanes.
#[inline(always)]
fn moments(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let mut sums = [[0.0; 2]; 3];
    let (a_pairs, a_rest) = a.as_chunks::<2>();
    let (b_pairs, b_rest) = b.as_chunks::<2>();
    for (a, b) in a_pairs.iter().zip(b_pairs) {
        for lane in 0..2 {
            sums[0][lane] += a[lane];
            sums[1][lane] += a[lane] * a[lane];
            sums[2][lane] += a[lane] * b[lane];
        }
    }
    for (&a, &b) in a_rest.iter().zip(b_rest) {
        sums[0][0] += a;
        sums[1][0] += a * a;
        sums[2][0] += a * b;
    }
    let [sum, squares, cross] = sums.map(|[x, y]| x + y);
    (sum, squares, cross)
}

#[derive(Default)]
pub(super) struct TreeScratch {
    histograms: Vec<Histogram>,
    class_scan: ClassScan,
    features: Vec<usize>,
    recount_features: Vec<usize>,
    right_rows: Vec<usize>,
    small_totals: Vec<Totals>,
    small_classes: Vec<f64>,
    sampled_features: Vec<(usize, usize, usize)>,
    /// Lazy all-zero 256-bin table for high-bin (> 32) small-node touched-bin accumulation.
    touched_table: Vec<Totals>,
    /// Lazy all-zero 256-bin tables for tiny-node (`rows.len() <= 64`) categorical accumulation.
    touched_cat_totals: Vec<Totals>,
    touched_cat_classes: Vec<f64>,
    /// Lazy tile gather buffers (`block_terms` up to `min(n, 1024)`, `block_hlc` up to `min(n, 256)`).
    block_terms: Vec<Totals>,
    block_hlc: Vec<(f64, usize, usize)>,
    packed_totals: Vec<Totals>,
    packed_suffix: Vec<Totals>,
    root_pairs: Vec<[f64; 2]>,
    cut_scan: CutScan,
}

pub(super) struct TreeBuilder<'a> {
    pub(super) scratch: &'a mut TreeScratch,
    pub(super) bins: &'a HistogramBinner,
    pub(super) terms: &'a [Totals],
    pub(super) classes: Option<&'a super::Classes>,
    pub(super) growth: &'a Growth,
    pub(super) rng: &'a mut SplitMix64,
    pub(super) request: &'a FitRequest<'a>,
}

impl TreeBuilder<'_> {
    pub(super) fn build(
        &mut self,
        rows: &mut [usize],
        tree: &mut FlatTree,
        mut on_leaf: impl FnMut(&[usize], f64) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        tree.clear();
        self.build_with(rows, tree, false, |_, _, rows, value| on_leaf(rows, value))
    }

    /// Grow from every positive-weight row, each present once in ascending order.
    pub(super) fn build_from_all(
        &mut self,
        rows: &mut [usize],
        tree: &mut FlatTree,
        mut on_leaf: impl FnMut(&[usize], f64) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        tree.clear();
        self.build_with(rows, tree, true, |_, _, rows, value| on_leaf(rows, value))
    }

    pub(super) fn build_probabilities(
        &mut self,
        rows: &mut [usize],
    ) -> Result<ProbabilityTree, Failure> {
        let classes = self.classes.ok_or(Failure::InvalidResponse)?;
        let k = classes.domain.len();
        let terms = self.terms;
        let total_count: usize = rows.iter().map(|&i| terms[i].count).sum();
        let nodes = self.growth.max_nodes(total_count.max(rows.len()));
        let mut tree = ProbabilityTree {
            nodes: Vec::with_capacity(nodes),
            leaf_probs: Vec::with_capacity(nodes.div_ceil(2) * k),
        };
        self.build_with(rows, &mut tree, false, |tree, node, rows, _| {
            let offset = tree.leaf_probs.len();
            tree.leaf_probs.resize(offset + k, 0.0);
            let probs = &mut tree.leaf_probs[offset..];
            for &i in rows {
                probs[classes.labels[i]] += terms[i].h;
            }
            super::link::normalise(probs)?;
            tree.nodes[node] = TreeNode::ProbabilityLeaf {
                offset: u32::try_from(offset).map_err(|_| Failure::WorkspaceExceeded)?,
            };
            Ok(())
        })?;
        Ok(tree)
    }

    fn histogram(&mut self, rows: &[usize], hist: &mut Histogram) -> Result<(), Failure> {
        let Some(classes) = self.classes else {
            return self.bins.histogram_with_scratch(
                rows,
                self.terms,
                self.request,
                &mut hist.totals,
                &mut self.scratch.block_terms,
            );
        };
        let k = classes.domain.len();
        let bins = *self.bins.offsets.last().unwrap();
        hist.totals.clear();
        hist.totals.resize(bins, Totals::default());
        hist.classes.clear();
        hist.classes.resize(bins * k, ClassCell::default());
        if self.bins.non_constant.is_empty() {
            return Ok(());
        }
        let hist_bytes = bins * size_of::<Totals>() + bins * k * size_of::<ClassCell>();
        if !self.bins.row_codes.is_empty() && hist_bytes <= ROW_MAJOR_CAT_LIMIT {
            let p = self.bins.cuts.len();
            let offsets = &self.bins.offsets;
            let row_codes = &self.bins.row_codes;
            for block in rows.chunks(256) {
                self.request.active()?;
                for &i in block {
                    let t = self.terms[i];
                    let label = classes.labels[i];
                    let row = &row_codes[i * p..(i + 1) * p];
                    for &feature in &self.bins.non_constant {
                        let bin = offsets[feature] + usize::from(row[feature]);
                        let total = &mut hist.totals[bin];
                        total.h += t.h;
                        total.count += t.count;
                        let cell = &mut hist.classes[bin * k + label];
                        cell.mass += t.h;
                        cell.count += t.count;
                    }
                }
            }
            return Ok(());
        }
        let tile = rows.len().min(256);
        if self.scratch.block_hlc.len() < tile {
            self.scratch.block_hlc.resize(tile, (0.0, 0, 0));
        }
        let block_hlc = &mut self.scratch.block_hlc;
        for block in rows.chunks(256) {
            self.request.active()?;
            for (slot, &i) in block_hlc[..block.len()].iter_mut().zip(block) {
                let t = self.terms[i];
                *slot = (t.h, classes.labels[i], t.count);
            }
            for &feature in &self.bins.non_constant {
                let start = self.bins.offsets[feature];
                let end = self.bins.offsets[feature + 1];
                let totals = &mut hist.totals[start..end];
                let cells = &mut hist.classes[start * k..end * k];
                let codes = self.bins.column(feature);
                for (&i, &(h, label, count)) in block.iter().zip(&block_hlc[..block.len()]) {
                    let bin = usize::from(codes[i]);
                    totals[bin].h += h;
                    totals[bin].count += count;
                    let cell = &mut cells[bin * k + label];
                    cell.mass += h;
                    cell.count += count;
                }
            }
        }
        Ok(())
    }

    fn histogram_features(
        &mut self,
        rows: &[usize],
        features: &[usize],
        hist: &mut Histogram,
    ) -> Result<(), Failure> {
        let Some(classes) = self.classes else {
            return self.bins.histogram_features_with_scratch(
                rows,
                features,
                self.terms,
                self.request,
                &mut hist.totals,
                &mut self.scratch.block_terms,
            );
        };
        let k = classes.domain.len();
        for &feature in features {
            let start = self.bins.offsets[feature];
            let end = self.bins.offsets[feature + 1];
            hist.totals[start..end].fill(Totals::default());
            hist.classes[start * k..end * k].fill(ClassCell::default());
        }
        let tile = rows.len().min(256);
        if self.scratch.block_hlc.len() < tile {
            self.scratch.block_hlc.resize(tile, (0.0, 0, 0));
        }
        let block_hlc = &mut self.scratch.block_hlc;
        for block in rows.chunks(256) {
            self.request.active()?;
            for (slot, &i) in block_hlc[..block.len()].iter_mut().zip(block) {
                let t = self.terms[i];
                *slot = (t.h, classes.labels[i], t.count);
            }
            for &feature in features {
                let start = self.bins.offsets[feature];
                let end = self.bins.offsets[feature + 1];
                if end - start <= 1 {
                    continue;
                }
                let totals = &mut hist.totals[start..end];
                let cells = &mut hist.classes[start * k..end * k];
                let codes = self.bins.column(feature);
                for (&i, &(h, label, count)) in block.iter().zip(&block_hlc[..block.len()]) {
                    let bin = usize::from(codes[i]);
                    totals[bin].h += h;
                    totals[bin].count += count;
                    let cell = &mut cells[bin * k + label];
                    cell.mass += h;
                    cell.count += count;
                }
            }
        }
        Ok(())
    }

    fn small_forest_limit(&self) -> usize {
        if !self.growth.forest || self.growth.mtry >= self.bins.non_constant.len() {
            return 0;
        }
        // When mtry is less than half of active predictors, direct mtry-only counting
        // beats full-p histogram construction and sibling subtraction at every depth.
        if self.growth.mtry.saturating_mul(2) < self.bins.non_constant.len() {
            return usize::MAX;
        }
        if self.classes.is_some() {
            192
        } else {
            256
        }
    }

    fn build_with<P: Default + AsRef<[f64]>>(
        &mut self,
        rows: &mut [usize],
        tree: &mut FlatTree<P>,
        all_rows: bool,
        mut on_leaf: impl FnMut(&mut FlatTree<P>, usize, &[usize], f64) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        self.scratch.features.clear();
        self.scratch.features.extend(0..self.bins.cuts.len());
        let small_limit = self.small_forest_limit();
        if small_limit > 0 && rows.len() <= small_limit {
            self.grow_small_forest(tree, rows, 0, &mut on_leaf)?;
            return Ok(());
        }
        let mut hist = self.scratch.histograms.pop().unwrap_or_default();
        if all_rows && self.classes.is_none() && self.bins.counts_roots() {
            self.bins.root_histogram(
                rows,
                self.terms,
                self.request,
                &mut hist.totals,
                &mut self.scratch.root_pairs,
            )?;
        } else {
            self.histogram(rows, &mut hist)?;
        }
        self.grow(tree, rows, &mut hist, 0, None, &mut on_leaf)?;
        self.scratch.histograms.push(hist);
        Ok(())
    }

    fn split(&mut self, hist: &Histogram, parent: Totals) -> Result<Option<Split>, Failure> {
        let mut best: Option<Split> = None;
        let k = self.classes.map_or(0, |c| c.domain.len());
        let parent_score = if self.growth.forest || k > 0 {
            0.0
        } else {
            parent.score(self.growth.l2)
        };
        let features = &mut self.scratch.features;
        for j in 0..self.growth.mtry.min(features.len()) {
            // In boosting all features compete. The stream orders ties. In a forest
            // the first mtry positions are a uniform sample without replacement.
            let other = j + self.rng.index(features.len() - j);
            features.swap(j, other);
            let feature = features[j];
            let start = self.bins.offsets[feature];
            let end = self.bins.offsets[feature + 1];
            let bins = &hist.totals[start..end];
            if bins.len() < 2 {
                continue;
            }
            if k == 0 {
                let scan = &mut self.scratch.cut_scan;
                scan.scan(
                    self.growth,
                    bins,
                    feature,
                    |cut| cut,
                    parent.h,
                    parent_score,
                    &mut best,
                )?;
                continue;
            }
            let mut buffer = [0; 256];
            let occupied = occupied_bins(bins, &mut buffer);
            if occupied.len() < 2 {
                continue;
            }
            let cells = &hist.classes[start * k..end * k];
            let masses = cells.chunks_exact(k).flat_map(|bin| bin.iter().enumerate());
            let scan = &mut self.scratch.class_scan;
            scan.begin_node(k, masses.map(|(class, cell)| (class, cell.mass)));
            scan.scan(
                self.growth,
                parent,
                feature,
                occupied,
                bins,
                cells,
                &mut best,
            )?;
        }
        Ok(best)
    }

    /// Build compact L1d-resident histograms only for the mtry sampled features on forest
    /// nodes, using specialised paths for small nodes (`rows.len() <= 64`, touched-bin scan),
    /// binary features (`n_bins == 2`), and 256-row tiled accumulation for larger nodes.
    fn split_small_forest(
        &mut self,
        rows: &[usize],
        parent: Totals,
    ) -> Result<Option<Split>, Failure> {
        let mut best: Option<Split> = None;
        let k = self.classes.map_or(0, |c| c.domain.len());
        let inv_parent_h = parent.h.recip();
        let features = &mut self.scratch.features;
        let small_totals = &mut self.scratch.small_totals;
        let small_classes = &mut self.scratch.small_classes;
        let sampled = &mut self.scratch.sampled_features;

        sampled.clear();
        let mut total_bins = 0usize;
        for j in 0..self.growth.mtry.min(features.len()) {
            let other = j + self.rng.index(features.len() - j);
            features.swap(j, other);
            let feature = features[j];
            let n_bins = self.bins.offsets[feature + 1] - self.bins.offsets[feature];
            if n_bins < 2 {
                continue;
            }
            sampled.push((feature, total_bins, n_bins));
            total_bins += n_bins;
        }
        if sampled.is_empty() {
            return Ok(None);
        }

        if let Some(classes) = self.classes {
            let scan = &mut self.scratch.class_scan;
            let masses = rows.iter().map(|&i| (classes.labels[i], self.terms[i].h));
            scan.begin_node(k, masses);
            // Tiny categorical nodes (<= 64 rows): sparse touched-bin path avoids zeroing
            // mtry * bins * k arrays and scanning empty bins while preserving bit identity.
            if rows.len() <= 64 {
                if self.scratch.block_hlc.len() < rows.len() {
                    self.scratch.block_hlc.resize(rows.len(), (0.0, 0, 0));
                }
                let block_hlc = &mut self.scratch.block_hlc[..rows.len()];
                for (slot, &i) in block_hlc.iter_mut().zip(rows) {
                    let t = self.terms[i];
                    *slot = (t.h, classes.labels[i], t.count);
                }
                if self.scratch.touched_cat_totals.len() < 256 {
                    self.scratch
                        .touched_cat_totals
                        .resize(256, Totals::default());
                }
                let cat_table_len = 256 * k;
                if self.scratch.touched_cat_classes.len() < cat_table_len {
                    self.scratch.touched_cat_classes.resize(cat_table_len, 0.0);
                }
                let cat_totals = &mut self.scratch.touched_cat_totals[..256];
                let cat_classes = &mut self.scratch.touched_cat_classes[..cat_table_len];
                let mut touched = [0u8; 64];
                for &(feature, _, _) in sampled.iter() {
                    let codes = self.bins.column(feature);
                    let mut masks = [0u64; 4];
                    for (&i, &(h, label, count)) in rows.iter().zip(block_hlc.iter()) {
                        let bin = usize::from(codes[i]);
                        masks[bin >> 6] |= 1u64 << (bin & 63);
                        let slot = &mut cat_totals[bin];
                        slot.h += h;
                        slot.count += count;
                        cat_classes[bin * k + label] += h;
                    }
                    let mut n_touched = 0;
                    for (word, mut mask) in masks.into_iter().enumerate() {
                        while mask != 0 {
                            touched[n_touched] = (word << 6) as u8 + mask.trailing_zeros() as u8;
                            n_touched += 1;
                            mask &= mask - 1;
                        }
                    }
                    let touched = &touched[..n_touched];
                    if n_touched >= 2 {
                        let (totals, cells) = (&*cat_totals, &*cat_classes);
                        scan.scan(
                            self.growth,
                            parent,
                            feature,
                            touched,
                            totals,
                            cells,
                            &mut best,
                        )?;
                    }
                    for &bin in touched {
                        let bin = usize::from(bin);
                        cat_totals[bin] = Totals::default();
                        cat_classes[bin * k..(bin + 1) * k].fill(0.0);
                    }
                }
                return Ok(best);
            }

            small_totals.clear();
            small_totals.resize(total_bins, Totals::default());
            small_classes.clear();
            small_classes.resize(total_bins * k, 0.0);
            let tile = rows.len().min(256);
            if self.scratch.block_hlc.len() < tile {
                self.scratch.block_hlc.resize(tile, (0.0, 0, 0));
            }
            let block_hlc = &mut self.scratch.block_hlc;
            for block in rows.chunks(256) {
                self.request.active()?;
                for (slot, &i) in block_hlc[..block.len()].iter_mut().zip(block) {
                    let t = self.terms[i];
                    *slot = (t.h, classes.labels[i], t.count);
                }
                for &(feature, offset, n_bins) in sampled.iter() {
                    let totals = &mut small_totals[offset..offset + n_bins];
                    let cells = &mut small_classes[offset * k..(offset + n_bins) * k];
                    let codes = self.bins.column(feature);
                    for (&i, &(h, label, count)) in block.iter().zip(&block_hlc[..block.len()]) {
                        let bin = usize::from(codes[i]);
                        totals[bin].h += h;
                        totals[bin].count += count;
                        cells[bin * k + label] += h;
                    }
                }
            }
            let mut buffer = [0; 256];
            for &(feature, offset, n_bins) in sampled.iter() {
                let totals = &small_totals[offset..offset + n_bins];
                let cells = &small_classes[offset * k..(offset + n_bins) * k];
                let occupied = occupied_bins(totals, &mut buffer);
                if occupied.len() >= 2 {
                    scan.scan(
                        self.growth,
                        parent,
                        feature,
                        occupied,
                        totals,
                        cells,
                        &mut best,
                    )?;
                }
            }
            return Ok(best);
        }

        // Tiny nodes (<= 64 rows): once-gathered terms + selective touched-bin path avoids
        // zeroing and scanning sparse per-feature bin arrays.
        if rows.len() <= 64 {
            if self.scratch.block_terms.len() < rows.len() {
                self.scratch
                    .block_terms
                    .resize(rows.len(), Totals::default());
            }
            let block_terms = &mut self.scratch.block_terms[..rows.len()];
            for (slot, &i) in block_terms.iter_mut().zip(rows) {
                *slot = self.terms[i];
            }
            if self.scratch.touched_table.len() < 256 {
                self.scratch.touched_table.resize(256, Totals::default());
            }
            if self.scratch.packed_totals.len() < 64 {
                self.scratch.packed_totals.resize(64, Totals::default());
            }
            if self.scratch.packed_suffix.len() < 64 {
                self.scratch.packed_suffix.resize(64, Totals::default());
            }
            let table: &mut [Totals; 256] =
                (&mut self.scratch.touched_table[..256]).try_into().unwrap();
            let packed: &mut [Totals; 64] =
                (&mut self.scratch.packed_totals[..64]).try_into().unwrap();
            let packed_suffix: &mut [Totals; 64] =
                (&mut self.scratch.packed_suffix[..64]).try_into().unwrap();
            let mut touched = [0u8; 64];
            for &(feature, _, n_bins) in sampled.iter() {
                let codes = self.bins.column(feature);
                if n_bins == 2 {
                    let mut left = Totals::default();
                    let mut right = Totals::default();
                    for (&i, t) in rows.iter().zip(block_terms.iter()) {
                        if codes[i] == 0 {
                            left.g += t.g;
                            left.h += t.h;
                            left.count += t.count;
                        } else {
                            right.g += t.g;
                            right.h += t.h;
                            right.count += t.count;
                        }
                    }
                    if left.count > 0
                        && right.count > 0
                        && self.growth.admits(left)
                        && self.growth.admits(right)
                    {
                        let (gain, roundoff) =
                            self.growth
                                .gain_with_root(left, right, parent.h, inv_parent_h, 0.0);
                        if !gain.is_finite() || !roundoff.is_finite() {
                            return Err(Failure::NumericalFailure);
                        }
                        let improves = best.as_ref().map_or(gain > roundoff, |s| {
                            gain - s.gain > roundoff.max(s.roundoff)
                        });
                        if improves {
                            best = Some(Split {
                                feature,
                                cut: 0,
                                gain,
                                roundoff,
                                left_count: left.count,
                            });
                        }
                    }
                    continue;
                }
                let n_touched = if n_bins <= 64 {
                    debug_assert!(n_bins <= 64);
                    let mut mask = 0u64;
                    for (&i, t) in rows.iter().zip(block_terms.iter()) {
                        let code = usize::from(codes[i]) & 63;
                        mask |= 1u64 << code;
                        let slot = &mut table[code];
                        slot.g += t.g;
                        slot.h += t.h;
                        slot.count += t.count;
                    }
                    let count = mask.count_ones() as usize;
                    if count >= 2 {
                        let mut m = mask;
                        let mut idx = 0usize;
                        while m != 0 {
                            let bin = m.trailing_zeros() as usize;
                            m &= m - 1;
                            touched[idx] = bin as u8;
                            let slot = &mut table[bin];
                            packed[idx] = *slot;
                            *slot = Totals::default();
                            idx += 1;
                        }
                    } else if count == 1 {
                        table[mask.trailing_zeros() as usize] = Totals::default();
                    }
                    count
                } else {
                    let mut count = 0usize;
                    for (&i, t) in rows.iter().zip(block_terms.iter()) {
                        let code = codes[i];
                        let slot = &mut table[usize::from(code)];
                        if slot.count == 0 {
                            touched[count] = code;
                            count += 1;
                        }
                        slot.g += t.g;
                        slot.h += t.h;
                        slot.count += t.count;
                    }
                    if count >= 2 {
                        touched[..count].sort_unstable();
                        for (idx, &code) in touched[..count].iter().enumerate() {
                            let slot = &mut table[usize::from(code)];
                            packed[idx] = *slot;
                            *slot = Totals::default();
                        }
                    } else if count == 1 {
                        table[usize::from(touched[0])] = Totals::default();
                    }
                    count
                };
                if n_touched >= 2 {
                    let mut right = Totals::default();
                    for idx in (0..n_touched).rev() {
                        packed_suffix[idx] = right;
                        right.add(packed[idx]);
                    }
                    let mut left = Totals::default();
                    for idx in 0..n_touched - 1 {
                        left.add(packed[idx]);
                        let right = packed_suffix[idx];
                        if right.count < self.growth.min_size {
                            break;
                        }
                        if !self.growth.admits(left) || !self.growth.admits(right) {
                            continue;
                        }
                        let (gain, roundoff) =
                            self.growth
                                .gain_with_root(left, right, parent.h, inv_parent_h, 0.0);
                        if !gain.is_finite() || !roundoff.is_finite() {
                            return Err(Failure::NumericalFailure);
                        }
                        let improves = best.map_or(gain > roundoff, |s| {
                            gain - s.gain > roundoff.max(s.roundoff)
                        });
                        if improves {
                            best = Some(Split {
                                feature,
                                cut: usize::from(touched[idx]),
                                gain,
                                roundoff,
                                left_count: left.count,
                            });
                        }
                    }
                }
            }
            return Ok(best);
        }

        // Compact scalar mtry path: per-feature 2/64/256-bin slots avoid inner bounds checks
        // and over-zeroing binary features while matching Growth::workspace exactly.
        let mut scalar_total = 0usize;
        for entry in sampled.iter_mut() {
            entry.1 = scalar_total;
            scalar_total += scalar_slot_stride(entry.2);
        }
        small_totals.clear();
        small_totals.resize(scalar_total, Totals::default());
        let tile = rows.len().min(256);
        if self.scratch.block_terms.len() < tile {
            self.scratch.block_terms.resize(tile, Totals::default());
        }
        let block_terms = &mut self.scratch.block_terms;
        for block in rows.chunks(256) {
            self.request.active()?;
            let b_len = block.len();
            for (slot, &i) in block_terms[..b_len].iter_mut().zip(block) {
                *slot = self.terms[i];
            }
            let (i_chunks, i_rem) = block.as_chunks::<4>();
            let (t_chunks, t_rem) = block_terms[..b_len].as_chunks::<4>();
            for &(feature, base, n_bins) in sampled.iter() {
                let codes = self.bins.column(feature);
                if n_bins == 2 {
                    let totals = &mut small_totals[base..base + 2];
                    let mut l_g = totals[0].g;
                    let mut l_h = totals[0].h;
                    let mut l_c = totals[0].count;
                    let mut r_g = totals[1].g;
                    let mut r_h = totals[1].h;
                    let mut r_c = totals[1].count;
                    for (&i, t) in block.iter().zip(&block_terms[..b_len]) {
                        if codes[i] == 0 {
                            l_g += t.g;
                            l_h += t.h;
                            l_c += t.count;
                        } else {
                            r_g += t.g;
                            r_h += t.h;
                            r_c += t.count;
                        }
                    }
                    totals[0] = Totals {
                        g: l_g,
                        h: l_h,
                        count: l_c,
                    };
                    totals[1] = Totals {
                        g: r_g,
                        h: r_h,
                        count: r_c,
                    };
                } else if n_bins <= 64 {
                    debug_assert!(n_bins <= 64);
                    let totals: &mut [Totals; 64] =
                        (&mut small_totals[base..base + 64]).try_into().unwrap();
                    accumulate_4way::<64, 63>(totals, codes, i_chunks, t_chunks, i_rem, t_rem);
                } else {
                    let totals: &mut [Totals; 256] =
                        (&mut small_totals[base..base + 256]).try_into().unwrap();
                    accumulate_4way::<256, 255>(totals, codes, i_chunks, t_chunks, i_rem, t_rem);
                }
            }
        }
        for &(feature, base, n_bins) in sampled.iter() {
            let totals = &small_totals[base..base + n_bins];
            if n_bins == 2 {
                let left = totals[0];
                let right = totals[1];
                if left.count > 0
                    && right.count > 0
                    && self.growth.admits(left)
                    && self.growth.admits(right)
                {
                    let (gain, roundoff) =
                        self.growth
                            .gain_with_root(left, right, parent.h, inv_parent_h, 0.0);
                    if !gain.is_finite() || !roundoff.is_finite() {
                        return Err(Failure::NumericalFailure);
                    }
                    let improves = best.as_ref().map_or(gain > roundoff, |s| {
                        gain - s.gain > roundoff.max(s.roundoff)
                    });
                    if improves {
                        best = Some(Split {
                            feature,
                            cut: 0,
                            gain,
                            roundoff,
                            left_count: left.count,
                        });
                    }
                }
                continue;
            }
            let Some(lo) = totals.iter().position(|t| t.count > 0) else {
                continue;
            };
            let hi = totals.iter().rposition(|t| t.count > 0).unwrap();
            if lo >= hi {
                continue;
            }
            self.scratch.cut_scan.scan(
                self.growth,
                &totals[lo..=hi],
                feature,
                |cut| cut + lo,
                parent.h,
                0.0,
                &mut best,
            )?;
        }
        Ok(best)
    }

    fn grow_small_forest<P: Default + AsRef<[f64]>>(
        &mut self,
        tree: &mut FlatTree<P>,
        rows: &mut [usize],
        depth: usize,
        on_leaf: &mut impl FnMut(&mut FlatTree<P>, usize, &[usize], f64) -> Result<(), Failure>,
    ) -> Result<usize, Failure> {
        self.request.active()?;
        let mut total = Totals::default();
        for &i in rows.iter() {
            total.add(self.terms[i]);
        }
        let stop = depth == self.growth.depth
            || rows.len() < 2
            || total.count / 2 < self.growth.min_size
            || self.bins.smallest_feature.is_none()
            || {
                let first = self.request.response[rows[0]];
                rows[1..].iter().all(|&i| self.request.response[i] == first)
            };
        if stop {
            let (node, _, value) = self.leaf(tree, rows)?;
            on_leaf(tree, node, rows, value)?;
            return Ok(node);
        }
        let Some(split) = self.split_small_forest(rows, total)? else {
            let (node, _, value) = self.leaf(tree, rows)?;
            on_leaf(tree, node, rows, value)?;
            return Ok(node);
        };
        let node = tree.push_leaf(0.0);
        let (left, right) = self.bins.partition_stable(
            rows,
            split.feature,
            split.cut,
            &mut self.scratch.right_rows,
        );
        let threshold = self.bins.cuts[split.feature][split.cut];
        if depth + 1 == self.growth.depth {
            let (l, _, left_value) = self.leaf(tree, left)?;
            let (r, _, right_value) = self.leaf(tree, right)?;
            on_leaf(tree, l, left, left_value)?;
            on_leaf(tree, r, right, right_value)?;
            tree.set_split(node, split.feature, threshold, l, r)?;
            return Ok(node);
        }
        let left_smaller = split.left_count <= total.count.saturating_sub(split.left_count);
        let (small, large) = if left_smaller {
            (left, right)
        } else {
            (right, left)
        };
        let small_node = self.grow_small_forest(tree, small, depth + 1, on_leaf)?;
        let large_node = self.grow_small_forest(tree, large, depth + 1, on_leaf)?;
        let (left, right) = if left_smaller {
            (small_node, large_node)
        } else {
            (large_node, small_node)
        };
        tree.set_split(node, split.feature, threshold, left, right)?;
        Ok(node)
    }

    /// Consume an already-built histogram for one forest split and hand both children
    /// directly to `grow_small_forest`, eliminating redundant recounts on mixed-size splits.
    fn grow_one_hist_then_small_forest<P: Default + AsRef<[f64]>>(
        &mut self,
        tree: &mut FlatTree<P>,
        rows: &mut [usize],
        hist: &Histogram,
        depth: usize,
        on_leaf: &mut impl FnMut(&mut FlatTree<P>, usize, &[usize], f64) -> Result<(), Failure>,
    ) -> Result<usize, Failure> {
        self.request.active()?;
        let total = self.total_from_hist(hist).unwrap_or_default();
        let stop = depth == self.growth.depth
            || rows.len() < 2
            || total.count / 2 < self.growth.min_size
            || self.bins.smallest_feature.is_none()
            || {
                let first = self.request.response[rows[0]];
                rows[1..].iter().all(|&i| self.request.response[i] == first)
            };
        if stop {
            let (node, _, value) = self.leaf(tree, rows)?;
            on_leaf(tree, node, rows, value)?;
            return Ok(node);
        }
        let Some(split) = self.split(hist, total)? else {
            let (node, _, value) = self.leaf(tree, rows)?;
            on_leaf(tree, node, rows, value)?;
            return Ok(node);
        };
        let node = tree.push_leaf(0.0);
        let (left, right) = self.bins.partition_stable(
            rows,
            split.feature,
            split.cut,
            &mut self.scratch.right_rows,
        );
        let threshold = self.bins.cuts[split.feature][split.cut];
        if depth + 1 == self.growth.depth {
            let (l, _, left_value) = self.leaf(tree, left)?;
            let (r, _, right_value) = self.leaf(tree, right)?;
            on_leaf(tree, l, left, left_value)?;
            on_leaf(tree, r, right, right_value)?;
            tree.set_split(node, split.feature, threshold, l, r)?;
            return Ok(node);
        }
        let left_smaller = split.left_count <= total.count.saturating_sub(split.left_count);
        let (small, large) = if left_smaller {
            (left, right)
        } else {
            (right, left)
        };
        let small_node = self.grow_small_forest(tree, small, depth + 1, on_leaf)?;
        let large_node = self.grow_small_forest(tree, large, depth + 1, on_leaf)?;
        let (left, right) = if left_smaller {
            (small_node, large_node)
        } else {
            (large_node, small_node)
        };
        tree.set_split(node, split.feature, threshold, left, right)?;
        Ok(node)
    }

    fn leaf<P: Default + AsRef<[f64]>>(
        &self,
        tree: &mut FlatTree<P>,
        rows: &[usize],
    ) -> Result<(usize, Totals, f64), Failure> {
        // Compute the actual leaf on its rows, including bootstrap multiplicity.
        let mut total = Totals::default();
        for &i in rows {
            total.add(self.terms[i]);
        }
        let denom = total.h + self.growth.l2;
        let leaf_value = if denom == 0.0 && total.g == 0.0 {
            0.0
        } else {
            -total.g / denom
        };
        if !leaf_value.is_finite() {
            return Err(Failure::NumericalFailure);
        }
        Ok((tree.push_leaf(leaf_value), total, leaf_value))
    }

    fn total_from_hist(&self, hist: &Histogram) -> Option<Totals> {
        let feature = self.bins.smallest_feature?;
        let mut total = Totals::default();
        for &bin in &hist.totals[self.bins.offsets[feature]..self.bins.offsets[feature + 1]] {
            total.add(bin);
        }
        Some(total)
    }

    fn grow<P: Default + AsRef<[f64]>>(
        &mut self,
        tree: &mut FlatTree<P>,
        rows: &mut [usize],
        hist: &mut Histogram,
        depth: usize,
        root_mass: Option<f64>,
        on_leaf: &mut impl FnMut(&mut FlatTree<P>, usize, &[usize], f64) -> Result<(), Failure>,
    ) -> Result<usize, Failure> {
        self.request.active()?;
        let total = if root_mass.is_none() {
            let mut sum = Totals::default();
            for &i in rows.iter() {
                sum.add(self.terms[i]);
            }
            sum
        } else {
            self.total_from_hist(hist).unwrap_or_default()
        };
        let stop = depth == self.growth.depth
            || rows.len() < 2
            || total.count / 2 < self.growth.min_size
            || self.bins.smallest_feature.is_none()
            || (self.growth.forest && {
                let first = self.request.response[rows[0]];
                rows[1..].iter().all(|&i| self.request.response[i] == first)
            });
        if stop {
            let (node, _, value) = self.leaf(tree, rows)?;
            on_leaf(tree, node, rows, value)?;
            return Ok(node);
        }
        let root_mass = root_mass.unwrap_or(total.h);
        let Some(split) = self.split(hist, total)? else {
            let (node, _, value) = self.leaf(tree, rows)?;
            on_leaf(tree, node, rows, value)?;
            return Ok(node);
        };
        let node = tree.push_leaf(0.0);
        let (left, right) = self.bins.partition_stable(
            rows,
            split.feature,
            split.cut,
            &mut self.scratch.right_rows,
        );
        let threshold = self.bins.cuts[split.feature][split.cut];
        if depth + 1 == self.growth.depth
            || (!self.growth.forest && left.len().max(right.len()) / 2 < self.growth.min_size)
        {
            let (l, _, left_value) = self.leaf(tree, left)?;
            let (r, _, right_value) = self.leaf(tree, right)?;
            on_leaf(tree, l, left, left_value)?;
            on_leaf(tree, r, right, right_value)?;
            tree.set_split(node, split.feature, threshold, l, r)?;
            return Ok(node);
        }
        let left_smaller = split.left_count <= total.count.saturating_sub(split.left_count);
        let (small, large) = if left_smaller {
            (left, right)
        } else {
            (right, left)
        };
        let small_limit = self.small_forest_limit();
        if small_limit > 0 && large.len() <= small_limit {
            let small_node = self.grow_small_forest(tree, small, depth + 1, on_leaf)?;
            let large_node = self.grow_small_forest(tree, large, depth + 1, on_leaf)?;
            let (left, right) = if left_smaller {
                (small_node, large_node)
            } else {
                (large_node, small_node)
            };
            tree.set_split(node, split.feature, threshold, left, right)?;
            return Ok(node);
        }
        let mut small_hist = self.scratch.histograms.pop().unwrap_or_default();
        self.histogram(small, &mut small_hist)?;
        let k = self.classes.map_or(0, |c| c.domain.len());
        hist.subtract_per_feature(
            &small_hist,
            &self.bins.offsets,
            k,
            root_mass,
            &mut self.scratch.recount_features,
        );
        if !self.scratch.recount_features.is_empty() {
            let recount = std::mem::take(&mut self.scratch.recount_features);
            self.histogram_features(large, &recount, hist)?;
            self.scratch.recount_features = recount;
        }
        let small_node = if small_limit > 0 && small.len() <= small_limit {
            // Reuse the already-built `small_hist` for this node's split before transitioning
            // its children to `grow_small_forest`, avoiding a redundant recount of `small`.
            let built =
                self.grow_one_hist_then_small_forest(tree, small, &small_hist, depth + 1, on_leaf)?;
            self.scratch.histograms.push(small_hist);
            built
        } else {
            let built = self.grow(
                tree,
                small,
                &mut small_hist,
                depth + 1,
                Some(root_mass),
                on_leaf,
            )?;
            self.scratch.histograms.push(small_hist);
            built
        };
        let large_node = self.grow(tree, large, hist, depth + 1, Some(root_mass), on_leaf)?;
        let (left, right) = if left_smaller {
            (small_node, large_node)
        } else {
            (large_node, small_node)
        };
        tree.set_split(node, split.feature, threshold, left, right)?;
        Ok(node)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fit::trees::TreeModel, DesignMatrix, Learner, ResponseKind};

    // bins from a random table with empty bins, rare rows and a wide range of weights.
    fn random_bins(rng: &mut SplitMix64, len: usize) -> Vec<Totals> {
        (0..len)
            .map(|_| match rng.index(4) {
                0 => Totals::default(),
                kind => {
                    let h = rng.uniform() * [1.0, 1e-3, 1e-9][kind - 1];
                    Totals::weighted_row(h * (rng.uniform() - 0.5), h, 1 + rng.index(4))
                }
            })
            .collect()
    }

    fn sum(bins: impl Iterator<Item = Totals>) -> Totals {
        bins.fold(Totals::default(), |mut sum, bin| {
            sum.add(bin);
            sum
        })
    }

    fn split_bits(split: Option<Split>) -> Option<(usize, usize, u64, u64, usize)> {
        split.map(|s| {
            let (gain, roundoff) = (s.gain.to_bits(), s.roundoff.to_bits());
            (s.feature, s.cut, gain, roundoff, s.left_count)
        })
    }

    // the rule for replacing the best split, without any shortcut.
    fn offer(best: &mut Option<Split>, split: Split) {
        if best.map_or(split.gain > split.roundoff, |s| {
            split.gain - s.gain > split.roundoff.max(s.roundoff)
        }) {
            *best = Some(split);
        }
    }

    #[test]
    fn cut_scan_chooses_the_split_of_a_plain_scan() {
        let mut rng = SplitMix64::for_tree(11, 0);
        let mut scan = CutScan::default();
        for (forest, l2, min_h) in [(true, 0.0, 0.0), (false, 1e-3, 0.0), (false, 0.1, 0.05)] {
            for min_size in [1, 6] {
                let growth = Growth {
                    depth: 3,
                    min_size,
                    mtry: 1,
                    l2,
                    min_h,
                    min_gain: 0.0,
                    forest,
                };
                let (mut best, mut plain) = (None, None);
                // the first feature is constant, and long features take several chunks.
                for (feature, len) in [1, 2, 3, 40, 63, 64, 65, 66, 129, 200, 256, 5]
                    .into_iter()
                    .enumerate()
                {
                    let bins = random_bins(&mut rng, len);
                    let node = sum(bins.iter().copied());
                    if node.count == 0 {
                        continue;
                    }
                    let score = node.score(l2);
                    scan.scan(&growth, &bins, feature, |bin| bin, node.h, score, &mut best)
                        .unwrap();
                    for cut in (0..len - 1).filter(|&cut| bins[cut].count > 0) {
                        let left = sum(bins[..=cut].iter().copied());
                        let right = sum(bins[cut + 1..].iter().rev().copied());
                        if growth.admits(left) && growth.admits(right) {
                            let (gain, roundoff) =
                                growth.gain_with_root(left, right, node.h, node.h.recip(), score);
                            let left_count = left.count;
                            offer(
                                &mut plain,
                                Split {
                                    feature,
                                    cut,
                                    gain,
                                    roundoff,
                                    left_count,
                                },
                            );
                        }
                    }
                    assert_eq!(split_bits(best), split_bits(plain), "feature {feature}");
                }
                assert!(best.is_some());
            }
        }
    }

    // offer every cut of each feature to the scan under test and to one that skips nothing.
    fn compare_class_scans(k: usize, min_size: usize, features: &[(Vec<Totals>, Vec<f64>)]) {
        let growth = Growth {
            depth: 3,
            min_size,
            mtry: 1,
            l2: 0.0,
            min_h: 0.0,
            min_gain: 0.0,
            forest: true,
        };
        let mut scan = ClassScan::default();
        let (mut best, mut plain) = (None, None);
        for (feature, (totals, cells)) in features.iter().enumerate() {
            let bins = totals.len();
            let parent = sum(totals.iter().copied());
            let mut buffer = [0; 256];
            let occupied = occupied_bins(totals, &mut buffer);
            let masses = cells.iter().enumerate().map(|(at, &mass)| (at % k, mass));
            scan.begin_node(k, masses);
            scan.scan(&growth, parent, feature, occupied, totals, cells, &mut best)
                .unwrap();
            for cut in (0..bins - 1).filter(|&cut| totals[cut].count > 0) {
                let class_sums = |bins: &mut dyn Iterator<Item = usize>| {
                    let mut sums = vec![0.0; k];
                    for bin in bins {
                        for (sum, cell) in sums.iter_mut().zip(&cells[bin * k..]) {
                            *sum += cell;
                        }
                    }
                    sums
                };
                let left = sum(totals[..=cut].iter().copied());
                let right = sum(totals[cut + 1..].iter().rev().copied());
                if growth.admits(left) && growth.admits(right) {
                    let (gain, roundoff) = gini_gain(
                        &class_sums(&mut (0..=cut)),
                        &class_sums(&mut (cut + 1..bins).rev()),
                        parent.h,
                    );
                    let left_count = left.count;
                    offer(
                        &mut plain,
                        Split {
                            feature,
                            cut,
                            gain,
                            roundoff,
                            left_count,
                        },
                    );
                }
            }
            assert_eq!(
                split_bits(best),
                split_bits(plain),
                "{k} classes, {feature}"
            );
        }
    }

    // bins and class masses of one feature, given each row's bin, class and mass.
    fn class_bins(
        bins: usize,
        k: usize,
        rows: impl Iterator<Item = (usize, usize, f64)>,
    ) -> (Vec<Totals>, Vec<f64>) {
        let (mut totals, mut cells) = (vec![Totals::default(); bins], vec![0.0; bins * k]);
        for (bin, class, mass) in rows {
            totals[bin].add(Totals::row(0.0, mass));
            cells[bin * k + class] += mass;
        }
        (totals, cells)
    }

    #[test]
    fn class_scan_chooses_the_split_of_a_scan_that_skips_nothing() {
        let mut rng = SplitMix64::for_tree(12, 0);
        for k in 2..=10 {
            for trial in 0..60 {
                // small weights, alone or mixed, and a rare class test the bound that skips cuts.
                let scale = [1.0, 1e-75, 1e-120][trial / 3 % 3];
                let kinds = [1.0, 1e-7, 1e-300 / scale];
                // every feature splits the same rows.
                let rows: Vec<_> = (0..150)
                    .map(|_| {
                        let mass = rng.uniform() * kinds[rng.index(trial % 3 + 1)] * scale;
                        (rng.index(k).min(rng.index(k)), mass)
                    })
                    .collect();
                let features: Vec<_> = (0..6)
                    .map(|feature| {
                        let bins = [2, 9, 64][feature % 3];
                        let rows = rows.iter().map(|&(class, mass)| {
                            // some features follow the class and some do not.
                            let noise = rng.index(bins);
                            let bin = if feature < 3 {
                                noise.min(class % bins)
                            } else {
                                noise
                            };
                            (bin, class, mass)
                        });
                        class_bins(bins, k, rows)
                    })
                    .collect();
                compare_class_scans(k, 1 + trial % 3, &features);
            }
        }
    }

    #[test]
    fn class_scan_keeps_a_small_gain_beside_a_dominant_class() {
        // the square of each small mass is just under half a unit in the last place of one, so
        // the node's sum of squares is exactly one and subtraction leaves nothing on the right.
        // the second feature is still slightly better. classes with odd numbers are absent,
        // since the even ones are summed together.
        let rows = 20_702;
        let mass = |row| match row {
            0 => 1.0,
            1 => 2e-10,
            _ => 1.045e-8,
        };
        let k = 2 * rows;
        let feature = |left| {
            class_bins(
                2,
                k,
                (0..rows).map(|row| (usize::from(row >= left), 2 * row, mass(row))),
            )
        };
        compare_class_scans(k, 1, &[feature(2), feature(1)]);
    }

    #[test]
    fn root_histogram_equals_the_general_histogram() {
        let n = 1500;
        for p in [3, 70] {
            let mut rng = SplitMix64::for_tree(13, p);
            let x = DesignMatrix::new(
                (0..n).map(|i| i.to_string()).collect(),
                (0..p).map(|j| format!("x{j}")).collect(),
                // features two and six are constant, and others have few levels.
                (0..n * p)
                    .map(|at| match at % p % 7 {
                        2 | 6 => 1.0,
                        1 => rng.index(5) as f64,
                        _ => rng.uniform(),
                    })
                    .collect(),
            )
            .unwrap();
            let weights: Vec<_> = (0..n).map(|i| [1.0, 0.0, 0.3, 2.0][i % 4]).collect();
            let y = vec![0.0; n];
            let r =
                FitRequest::unchecked_for_benchmark("root", &ResponseKind::Real, &x, &y, &weights);
            let positive: Vec<_> = (0..n).filter(|&i| weights[i] > 0.0).collect();
            let terms: Vec<_> = (0..n)
                .map(|_| Totals::row(rng.uniform() - 0.5, rng.uniform()))
                .collect();
            let (mut root, mut general) = (Vec::new(), Vec::new());
            let (mut pairs, mut scratch) = (Vec::new(), Vec::new());
            for max_bins in [2, 40, 52, 64, 65, 256] {
                let shared = BinnedFeatures::with_bin_counts(&r, &[max_bins]).unwrap();
                let bins = shared.layout(&r, &positive, max_bins).unwrap();
                bins.root_histogram(&positive, &terms, &r, &mut root, &mut pairs)
                    .unwrap();
                bins.histogram_with_scratch(&positive, &terms, &r, &mut general, &mut scratch)
                    .unwrap();
                assert_eq!(root.len(), general.len());
                for &feature in &bins.non_constant {
                    for at in bins.offsets[feature]..bins.offsets[feature + 1] {
                        let [a, b] = [root[at], general[at]]
                            .map(|t| (t.g.to_bits(), t.h.to_bits(), t.count));
                        assert_eq!(a, b, "{p} features, {max_bins} bins, feature {feature}");
                    }
                }
            }
        }
    }

    #[test]
    fn root_counts_are_kept_only_where_they_fit_and_change_no_tree() {
        let (n, p) = (200, 3);
        let mut rng = SplitMix64::for_tree(14, 0);
        let x = DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            (0..n * p).map(|_| rng.uniform()).collect(),
        )
        .unwrap();
        let y: Vec<_> = (0..n).map(|i| x.row(i)[0] * x.row(i)[1]).collect();
        let weights = vec![1.0; n];
        let r = FitRequest::unchecked_for_benchmark("roots", &ResponseKind::Real, &x, &y, &weights);
        let bins = |bytes| BinnedFeatures::from_training(&r.with_workspace_bytes(bytes));
        // sorting, then codes, cuts and offsets for each feature, then the layout itself.
        let word = size_of::<usize>();
        let codes_and_cuts = p * (2 * n + 63 * 8 + 5 * word);
        let layout = size_of::<HistogramBinner>() + 2 * word;
        let required = n * (16 + word) + codes_and_cuts + layout;
        assert!(matches!(
            bins(required - 1),
            Err(Failure::WorkspaceExceeded)
        ));
        let counted = required + p * 64 * 4;
        let [none, without, with] = [required, counted - 1, counted].map(|b| bins(b).unwrap());
        assert!(!none.layouts[0].counts_roots() && !without.layouts[0].counts_roots());
        assert!(with.layouts[0].counts_roots());
        let boosting = crate::WeightedHistGbmLearner::default();
        let xbart = crate::WeightedXbartLearner::default();
        let trees = |fit: crate::FitOutcome| match fit.unwrap().form {
            crate::ModelForm::Trees(model) => serde_json::to_string(&model).unwrap(),
            _ => panic!("expected trees"),
        };
        for (a, b) in [
            (boosting.fit_binned(r, &with), boosting.fit_binned(r, &none)),
            (xbart.fit_binned(r, &with), xbart.fit_binned(r, &none)),
        ] {
            assert_eq!(trees(a), trees(b));
        }
    }

    #[test]
    fn a_fitted_tree_holds_no_more_nodes_than_admission_allows() {
        let x: Vec<_> = (0..5).map(f64::from).collect();
        let ids = (0..5).map(|i| i.to_string()).collect();
        let design = DesignMatrix::new(ids, vec!["x".into()], x.clone()).unwrap();
        let weights = [1.0; 5];
        let r = FitRequest::unchecked_for_benchmark(
            "nodes",
            &ResponseKind::Real,
            &design,
            &x,
            &weights,
        );
        let boosting = crate::WeightedHistGbmLearner {
            config: crate::HistGbmConfig {
                n_rounds: 2,
                l2_leaf: 0.0,
                min_child_weight: 0.0,
                ..Default::default()
            },
        };
        let forest = crate::WeightedForestLearner {
            config: crate::ForestConfig {
                n_trees: 2,
                min_node_size: 1,
                ..Default::default()
            },
        };
        // five rows give at most five leaves, and so nine nodes.
        for (fitted, full) in [(boosting.fit(r), true), (forest.fit(r), false)] {
            let crate::ModelForm::Trees(TreeModel::Scalar(ensemble)) = fitted.unwrap().form else {
                panic!("expected scalar trees");
            };
            for tree in &ensemble.trees {
                assert!(tree.nodes.capacity() <= 9);
                assert!(!full || tree.nodes.len() == 9);
            }
        }
    }

    #[test]
    fn gini_gain_is_scale_invariant_with_a_subnormal_child_on_either_side() {
        let pure_split = |left, right| gini_gain(&[left, 0.0], &[0.0, right], left + right);
        let eps = f64::from_bits(1);
        assert_eq!(pure_split(eps, eps), pure_split(1.0, 1.0));
        let (gain, roundoff) = pure_split(eps, 3.0);
        assert!(gain > roundoff);
        assert_eq!((gain, roundoff), pure_split(3.0, eps));
        assert_eq!((gain, roundoff), pure_split(2.0 * eps, 6.0));
    }

    #[test]
    fn sibling_recount_compares_a_rare_class_to_the_root() {
        let histogram = |rare, common, count| Histogram {
            totals: vec![
                Totals {
                    g: 0.0,
                    h: rare + common,
                    count: 2 * count,
                },
                Totals::default(),
            ],
            classes: vec![
                ClassCell { mass: rare, count },
                ClassCell {
                    mass: common,
                    count,
                },
                ClassCell::default(),
                ClassCell::default(),
            ],
        };
        let mut parent = histogram(1e-6, 0.3, 2);
        let small = histogram(9.95e-7, 0.1, 1);
        let mut recount = Vec::new();
        parent.subtract_per_feature(&small, &[0, 2], 2, 1.0, &mut recount);
        assert_eq!(recount, vec![0]);
    }

    #[test]
    fn prediction_rejects_mismatched_leaf_storage() {
        let mut scalar = FlatTree::with_capacity(1);
        scalar.nodes.push(TreeNode::ProbabilityLeaf { offset: 0 });
        assert_eq!(scalar.predict(&[]), Err(Failure::NumericalFailure));
        let mut forest = ProbabilityTree::with_capacity(1);
        forest.push_leaf(1.0);
        assert_eq!(forest.probabilities(&[], 3), Err(Failure::NumericalFailure));
        forest.nodes[0] = TreeNode::ProbabilityLeaf { offset: u32::MAX };
        assert_eq!(forest.probabilities(&[], 3), Err(Failure::NumericalFailure));
    }

    #[test]
    fn mixed_resolutions_retain_quantiles_signed_zero_and_rare_levels() {
        let x = DesignMatrix::new(
            (0..9).map(|i| i.to_string()).collect(),
            ["wide", "signed", "rare", "constant"]
                .map(str::to_owned)
                .to_vec(),
            [
                [-0., -0., 1., 4.],
                [0., -0., 2., 4.],
                [1., 1., 9., 4.],
                [2., 1., 9., 4.],
                [9., 1., 9., 4.],
                [9., 1., 9., 4.],
                [9., 1., 9., 4.],
                [9., 1., 9., 4.],
                [-75., 20., 0., 8.],
            ]
            .into_iter()
            .flatten()
            .collect(),
        )
        .unwrap();
        let weights = [1., 1., 1., 1., 1., 1., 1., 1., 0.];
        let request = FitRequest::unchecked_for_benchmark(
            "quantiles",
            &ResponseKind::Real,
            &x,
            &[0.; 9],
            &weights,
        );
        let shared = BinnedFeatures::with_bin_counts(&request, &[4, 2, 4]).unwrap();
        let positive = [0, 1, 2, 3, 4, 5, 6, 7];
        // Even the same matrix and weights cannot reuse bins for a filtered support.
        assert!(matches!(
            HistogramBinner::for_fit(&request, &positive[1..], 2, Some(&shared), &mut None),
            Err(Failure::InvalidDesign)
        ));
        let coarse = shared.layout(&request, &positive, 2).unwrap();
        assert_eq!(coarse.cuts[0], [2.0]);
        assert_eq!(coarse.column(0), [0, 0, 0, 0, 1, 1, 1, 1, 0]);
        // The median is the repeated maximum, so the last smaller value is the sole cut.
        assert_eq!(coarse.cuts[2], [2.0]);
        assert_eq!(coarse.column(2), [0, 0, 1, 1, 1, 1, 1, 1, 0]);
        let fine = shared.layout(&request, &positive, 4).unwrap();
        assert_eq!(
            fine.cuts[0]
                .iter()
                .copied()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            [0.0_f64.to_bits(), 1.0_f64.to_bits(), 2.0_f64.to_bits()]
        );
        assert_eq!(fine.column(0), [0, 0, 1, 2, 3, 3, 3, 3, 0]);
        for layout in [coarse, fine] {
            assert_eq!(layout.cuts[1][0].to_bits(), (-0.0_f64).to_bits());
            assert!(layout.cuts[3].is_empty());
            assert_eq!(layout.column(3), [0; 9]);
        }
    }

    #[test]
    fn extreme_weight_sibling_recount_agrees_with_direct_split() {
        // Feature zero isolates the heavy row. Both children occupy bin zero of feature one.
        let x = DesignMatrix::new(
            (0..4).map(|i| i.to_string()).collect(),
            vec!["group".into(), "level".into()],
            vec![0., 0., 1., 0., 1., 1., 1., 2.],
        )
        .unwrap();
        let y = [10., 0., 1., 2.00000001];
        let w = [1., 1e-10, 1e-10, 1e-10];
        let r = FitRequest::unchecked_for_benchmark("recount", &ResponseKind::Real, &x, &y, &w);
        let all = [0, 1, 2, 3];
        let mut local = None;
        let bins = HistogramBinner::for_fit(&r, &all, 8, None, &mut local).unwrap();
        let terms: Vec<_> = y
            .iter()
            .zip(w)
            .map(|(y, w)| Totals::row(-y * w, w))
            .collect();
        let mut small = Vec::new();
        let mut parent = Vec::new();
        bins.histogram(&all[..1], &terms, &r, &mut small).unwrap();
        bins.histogram(&all, &terms, &r, &mut parent).unwrap();
        assert!(subtract_histogram(&mut parent, &small, w.iter().sum()));
        let growth = Growth {
            depth: 2,
            min_size: 1,
            mtry: 2,
            l2: 0.,
            min_h: 0.,
            min_gain: 0.,
            forest: true,
        };
        let mut rng = SplitMix64::for_tree(3, 0);
        let mut scratch = TreeScratch::default();
        let mut builder = TreeBuilder {
            scratch: &mut scratch,
            bins,
            terms: &terms,
            classes: None,
            growth: &growth,
            rng: &mut rng,
            request: &r,
        };
        let mut rows = all;
        let mut direct = FlatTree::with_capacity(builder.growth.max_nodes(rows.len()));
        builder
            .build(&mut rows, &mut direct, |_, _| Ok(()))
            .unwrap();
        let tree = direct.retain_nodes(false);
        let child_growth = Growth { depth: 1, ..growth };
        builder.growth = &child_growth;
        builder
            .build(&mut [1, 2, 3], &mut direct, |_, _| Ok(()))
            .unwrap();
        let mut total = Totals::default();
        for &term in &terms[1..] {
            total.add(term);
        }
        // Subtraction alone changes the preferred threshold from 1 to 0.
        builder.scratch.features.copy_from_slice(&[0, 1]);
        assert_eq!(
            builder
                .split(
                    &Histogram {
                        totals: parent,
                        ..Default::default()
                    },
                    total
                )
                .unwrap()
                .unwrap()
                .cut,
            0
        );
        let TreeNode::Split {
            feature: 0, right, ..
        } = tree.nodes[0]
        else {
            panic!("expected heavy-row split")
        };
        let split = |node: &TreeNode| match node {
            TreeNode::Split {
                feature, threshold, ..
            } => (*feature as usize, *threshold),
            _ => panic!("expected a split"),
        };
        assert_eq!(split(&direct.nodes[0]), (1, 1.0));
        assert_eq!(split(&tree.nodes[right as usize]), split(&direct.nodes[0]));
        for &i in &all[1..] {
            assert_eq!(
                tree.predict(x.row(i)).unwrap(),
                direct.predict(x.row(i)).unwrap()
            );
        }
    }

    #[test]
    fn row_major_and_column_major_histogram_paths_agree_bit_for_bit() {
        let n = 64;
        let p = 5;
        let mut data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            for j in 0..p {
                let v = if j == 2 {
                    1.0
                } else {
                    ((i * (j + 3) * 19 + j * 7) % 31) as f64
                };
                data.push(v);
            }
            y.push((i % 3) as f64);
            w.push(1.0 + (i % 4) as f64 * 0.25);
        }
        let x = DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            data,
        )
        .unwrap();
        let kind = ResponseKind::Real;
        let r = FitRequest::unchecked_for_benchmark("hist-paths", &kind, &x, &y, &w);
        let positive: Vec<usize> = (0..n).collect();
        let mut local = None;
        let binner = HistogramBinner::for_fit(&r, &positive, 16, None, &mut local).unwrap();
        let terms: Vec<Totals> = (0..n).map(|i| Totals::row(-w[i] * y[i], w[i])).collect();
        let mut via_row_major = Vec::new();
        binner
            .histogram(&positive, &terms, &r, &mut via_row_major)
            .unwrap();
        let mut via_col_major = vec![Totals::default(); *binner.offsets.last().unwrap()];
        let all_features: Vec<usize> = (0..p).collect();
        binner
            .histogram_features(&positive, &all_features, &terms, &r, &mut via_col_major)
            .unwrap();
        assert_eq!(via_row_major.len(), via_col_major.len());
        for (a, b) in via_row_major.iter().zip(&via_col_major) {
            assert_eq!(a.count, b.count);
            assert_eq!(a.g.to_bits(), b.g.to_bits());
            assert_eq!(a.h.to_bits(), b.h.to_bits());
        }
    }

    #[test]
    fn wide_design_column_major_histogram_matches_direct_feature_accumulation() {
        // 80 features * 64 bins * 24 B = 122,880 B > 96 KB forces the column-major path on all archs.
        let n = 320;
        let p = 80;
        let mut data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            for j in 0..p {
                data.push(((i * (j + 5) * 13 + j * 11) % 97) as f64);
            }
            y.push(((i * 7) % 11) as f64 * 0.25);
            w.push(1.0 + (i % 5) as f64 * 0.2);
        }
        let x = DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            data,
        )
        .unwrap();
        let kind = ResponseKind::Real;
        let r = FitRequest::unchecked_for_benchmark("wide-hist", &kind, &x, &y, &w);
        let positive: Vec<usize> = (0..n).collect();
        let mut local = None;
        let binner = HistogramBinner::for_fit(&r, &positive, 64, None, &mut local).unwrap();
        assert!(*binner.offsets.last().unwrap() * size_of::<Totals>() > 96 * 1024);
        let terms: Vec<Totals> = (0..n).map(|i| Totals::row(-w[i] * y[i], w[i])).collect();
        let mut via_hist = Vec::new();
        binner
            .histogram(&positive, &terms, &r, &mut via_hist)
            .unwrap();
        let mut via_features = vec![Totals::default(); *binner.offsets.last().unwrap()];
        let all_features: Vec<usize> = (0..p).collect();
        binner
            .histogram_features(&positive, &all_features, &terms, &r, &mut via_features)
            .unwrap();
        for (a, b) in via_hist.iter().zip(&via_features) {
            assert_eq!(a.count, b.count);
            assert_eq!(a.g.to_bits(), b.g.to_bits());
            assert_eq!(a.h.to_bits(), b.h.to_bits());
        }
    }

    #[test]
    fn direct_mtry_forest_split_matches_full_histogram_split_for_small_and_large_nodes() {
        for n in [96usize, 400usize] {
            let p = 12;
            let mut data = Vec::with_capacity(n * p);
            let mut y = Vec::with_capacity(n);
            let mut w = Vec::with_capacity(n);
            for i in 0..n {
                for j in 0..p {
                    data.push(((i * (j + 2) * 17 + j * 5) % 41) as f64 - 20.0);
                }
                let signal = (data[i * p] > 0.0) as i32 as f64 * 2.0 + 0.1 * data[i * p + 3];
                y.push(signal);
                w.push(1.0 + (i % 3) as f64 * 0.5);
            }
            let x = DesignMatrix::new(
                (0..n).map(|i| i.to_string()).collect(),
                (0..p).map(|j| format!("x{j}")).collect(),
                data,
            )
            .unwrap();
            let kind = ResponseKind::Real;
            let r = FitRequest::unchecked_for_benchmark("mtry-parity", &kind, &x, &y, &w);
            let positive: Vec<usize> = (0..n).collect();
            let mut local = None;
            let binner = HistogramBinner::for_fit(&r, &positive, 32, None, &mut local).unwrap();
            let terms: Vec<Totals> = (0..n).map(|i| Totals::row(-w[i] * y[i], w[i])).collect();
            let growth = Growth {
                depth: 6,
                min_size: 5,
                mtry: 3,
                l2: 0.0,
                min_h: 0.0,
                min_gain: 0.0,
                forest: true,
            };
            let mut parent = Totals::default();
            for &i in &positive {
                parent.add(terms[i]);
            }
            let mut scratch_a = TreeScratch::default();
            scratch_a.features.extend(0..p);
            let mut rng_a = SplitMix64::for_tree(42, 0);
            let mut builder_a = TreeBuilder {
                scratch: &mut scratch_a,
                bins: binner,
                terms: &terms,
                classes: None,
                growth: &growth,
                rng: &mut rng_a,
                request: &r,
            };
            let mut hist = Histogram::default();
            builder_a.histogram(&positive, &mut hist).unwrap();
            let split_hist = builder_a.split(&hist, parent).unwrap().unwrap();

            let mut scratch_b = TreeScratch::default();
            scratch_b.features.extend(0..p);
            let mut rng_b = SplitMix64::for_tree(42, 0);
            let mut builder_b = TreeBuilder {
                scratch: &mut scratch_b,
                bins: binner,
                terms: &terms,
                classes: None,
                growth: &growth,
                rng: &mut rng_b,
                request: &r,
            };
            let split_direct = builder_b
                .split_small_forest(&positive, parent)
                .unwrap()
                .unwrap();

            assert_eq!(split_hist.feature, split_direct.feature);
            assert_eq!(split_hist.cut, split_direct.cut);
            assert!((split_hist.gain - split_direct.gain).abs() <= 1e-12);
        }
    }

    #[test]
    fn direct_mtry_complete_tree_matches_full_histogram_for_scalar_and_categorical_bootstrap() {
        let n = 160usize;
        let p = 14usize;
        let mut data = Vec::with_capacity(n * p);
        let mut y_real = Vec::with_capacity(n);
        let mut y_cat = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            for j in 0..p {
                if j % 3 == 0 {
                    data.push(if (i + j) % 2 == 0 { 0.0 } else { 1.0 });
                } else {
                    data.push(((i * (j + 3) * 19 + j * 7) % 37) as f64 - 18.0);
                }
            }
            let score = 2.0 * data[i * p] + 0.15 * data[i * p + 1] - 0.1 * data[i * p + 4];
            y_real.push(score);
            y_cat.push(if score < -0.5 {
                0.0
            } else if score < 1.2 {
                1.0
            } else {
                2.0
            });
            w.push(0.5 + (i % 5) as f64 * 0.4);
        }
        let x = DesignMatrix::new(
            (0..n).map(|i| i.to_string()).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            data,
        )
        .unwrap();
        let positive: Vec<usize> = (0..n).collect();
        // Repeated bootstrap indices sorted (matching TreeTraining::bootstrap).
        let mut boot_rows: Vec<usize> = (0..n).map(|i| (i * 13 + (i % 7) * 5) % n).collect();
        boot_rows.sort_unstable();

        let growth = Growth {
            depth: 6,
            min_size: 4,
            mtry: 4,
            l2: 0.0,
            min_h: 0.0,
            min_gain: 0.0,
            forest: true,
        };

        // 1. Complete scalar tree parity (exercises both >64 tiled, <=64 touched-bin, and 2-bin paths).
        let real_kind = ResponseKind::Real;
        let r_real = FitRequest::unchecked_for_benchmark("tree-real", &real_kind, &x, &y_real, &w);
        let mut local = None;
        let binner = HistogramBinner::for_fit(&r_real, &positive, 32, None, &mut local).unwrap();
        let terms_real: Vec<Totals> = (0..n)
            .map(|i| Totals::row(-w[i] * y_real[i], w[i]))
            .collect();

        let mut rows_a = boot_rows.clone();
        let mut scratch_a = TreeScratch::default();
        scratch_a.features.extend(0..p);
        let mut rng_a = SplitMix64::for_tree(101, 0);
        let mut tree_hist = FlatTree::<[f64; 0]>::with_capacity(64);
        {
            let mut builder_a = TreeBuilder {
                scratch: &mut scratch_a,
                bins: binner,
                terms: &terms_real,
                classes: None,
                growth: &growth,
                rng: &mut rng_a,
                request: &r_real,
            };
            let mut hist = Histogram::default();
            builder_a.histogram(&rows_a, &mut hist).unwrap();
            builder_a
                .grow(
                    &mut tree_hist,
                    &mut rows_a,
                    &mut hist,
                    0,
                    None,
                    &mut |_, _, _, _| Ok(()),
                )
                .unwrap();
        }

        let mut rows_b = boot_rows.clone();
        let mut scratch_b = TreeScratch::default();
        scratch_b.features.extend(0..p);
        let mut rng_b = SplitMix64::for_tree(101, 0);
        let mut tree_direct = FlatTree::<[f64; 0]>::with_capacity(64);
        {
            let mut builder_b = TreeBuilder {
                scratch: &mut scratch_b,
                bins: binner,
                terms: &terms_real,
                classes: None,
                growth: &growth,
                rng: &mut rng_b,
                request: &r_real,
            };
            builder_b
                .grow_small_forest(&mut tree_direct, &mut rows_b, 0, &mut |_, _, _, _| Ok(()))
                .unwrap();
        }
        assert_eq!(tree_hist.node_count(), tree_direct.node_count());
        for i in 0..n {
            let pa = tree_hist.predict(x.row(i)).unwrap();
            let pb = tree_direct.predict(x.row(i)).unwrap();
            assert!(
                (pa - pb).abs() <= 1e-12,
                "scalar tree mismatch at row {i}: {pa} vs {pb}"
            );
        }

        // 2. Complete weighted categorical tree parity with repeated bootstrap rows.
        let cat_kind = ResponseKind::Categorical(vec![0, 1, 2]);
        let r_cat = FitRequest::unchecked_for_benchmark("tree-cat", &cat_kind, &x, &y_cat, &w);
        let weights = crate::fit::Weights::new(&w, n).unwrap();
        let classes = crate::fit::Classes::new(&r_cat, &weights).unwrap();
        let terms_cat: Vec<Totals> = (0..n)
            .map(|i| Totals::row(0.0, weights.values[i]))
            .collect();

        let mut rows_ca = boot_rows.clone();
        let mut scratch_ca = TreeScratch::default();
        scratch_ca.features.extend(0..p);
        let mut rng_ca = SplitMix64::for_tree(202, 0);
        let mut ptree_hist = ProbabilityTree::with_capacity(64);
        {
            let mut builder = TreeBuilder {
                scratch: &mut scratch_ca,
                bins: binner,
                terms: &terms_cat,
                classes: Some(&classes),
                growth: &growth,
                rng: &mut rng_ca,
                request: &r_cat,
            };
            let mut hist = Histogram::default();
            builder.histogram(&rows_ca, &mut hist).unwrap();
            let k = classes.domain.len();
            builder
                .grow(
                    &mut ptree_hist,
                    &mut rows_ca,
                    &mut hist,
                    0,
                    None,
                    &mut |t, node, r, _| {
                        let offset = t.leaf_probs.len();
                        t.leaf_probs.resize(offset + k, 0.0);
                        for &row in r {
                            t.leaf_probs[offset + classes.labels[row]] += terms_cat[row].h;
                        }
                        crate::fit::trees::link::normalise(&mut t.leaf_probs[offset..])?;
                        t.nodes[node] = TreeNode::ProbabilityLeaf {
                            offset: offset as u32,
                        };
                        Ok(())
                    },
                )
                .unwrap();
        }

        let mut rows_cb = boot_rows;
        let mut scratch_cb = TreeScratch::default();
        scratch_cb.features.extend(0..p);
        let mut rng_cb = SplitMix64::for_tree(202, 0);
        let mut ptree_direct = ProbabilityTree::with_capacity(64);
        {
            let mut builder = TreeBuilder {
                scratch: &mut scratch_cb,
                bins: binner,
                terms: &terms_cat,
                classes: Some(&classes),
                growth: &growth,
                rng: &mut rng_cb,
                request: &r_cat,
            };
            let k = classes.domain.len();
            builder
                .grow_small_forest(&mut ptree_direct, &mut rows_cb, 0, &mut |t, node, r, _| {
                    let offset = t.leaf_probs.len();
                    t.leaf_probs.resize(offset + k, 0.0);
                    for &row in r {
                        t.leaf_probs[offset + classes.labels[row]] += terms_cat[row].h;
                    }
                    crate::fit::trees::link::normalise(&mut t.leaf_probs[offset..])?;
                    t.nodes[node] = TreeNode::ProbabilityLeaf {
                        offset: offset as u32,
                    };
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(ptree_hist.node_count(), ptree_direct.node_count());
        let k = classes.domain.len();
        for i in 0..n {
            let pa = ptree_hist.probabilities(x.row(i), k).unwrap();
            let pb = ptree_direct.probabilities(x.row(i), k).unwrap();
            for (va, vb) in pa.iter().zip(pb) {
                assert_eq!(va.to_bits(), vb.to_bits());
            }
        }
    }

    #[test]
    fn collapsed_multiplicity_bootstrap_matches_repeated_rows_for_scalar_and_categorical() {
        let n = 180;
        let p = 10;
        let mut x_data = Vec::with_capacity(n * p);
        let mut y_scalar = Vec::with_capacity(n);
        let mut y_cat = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            for j in 0..p {
                // Include 2-bin binary columns and multi-bin columns with near-tied values.
                let v = if j % 3 == 0 {
                    ((i + j) % 2) as f64
                } else {
                    ((i * (j + 5) * 13) % 37) as f64 / 10.0
                };
                x_data.push(v);
            }
            y_scalar.push(0.4 * ((i % 9) as f64) - 0.15 * ((i % 4) as f64));
            y_cat.push(f64::from((i % 3) as i32));
            w.push(0.5 + ((i * 7) % 11) as f64 * 0.3);
        }
        let x = DesignMatrix::new(
            (0..n).map(|i| format!("r{i}")).collect(),
            (0..p).map(|j| format!("x{j}")).collect(),
            x_data,
        )
        .unwrap();
        let positive: Vec<usize> = (0..n).collect();
        let r =
            FitRequest::unchecked_for_benchmark("collapse", &ResponseKind::Real, &x, &y_scalar, &w);
        let weights = crate::fit::Weights::new(&w, n).unwrap();
        let binners = HistogramBinner::fit_many(&r, &positive, &[32], true).unwrap();
        let binner = &binners[0];
        let growth = Growth {
            depth: 7,
            min_size: 4,
            mtry: 3,
            l2: 0.0,
            min_h: 0.0,
            min_gain: 0.0,
            forest: true,
        };
        let mut rng_draw = SplitMix64::for_tree(999, 0);
        let mut repeated_rows = Vec::with_capacity(n);
        let mut counts = vec![0u32; n];
        for _ in 0..n {
            let idx = positive[rng_draw.index(n)];
            repeated_rows.push(idx);
            counts[idx] += 1;
        }
        repeated_rows.sort_unstable();
        let collapsed_rows: Vec<usize> = positive
            .iter()
            .copied()
            .filter(|&i| counts[i] > 0)
            .collect();

        let mass_rep: f64 = repeated_rows.iter().map(|&i| weights.values[i]).sum();
        let mass_col: f64 = collapsed_rows
            .iter()
            .map(|&i| f64::from(counts[i]) * weights.values[i])
            .sum();
        let mut terms_rep = vec![Totals::default(); n];
        for &i in &repeated_rows {
            let wi = weights.values[i] / mass_rep;
            terms_rep[i] = Totals::row(-wi * y_scalar[i], wi);
        }
        let mut terms_col = vec![Totals::default(); n];
        for &i in &collapsed_rows {
            let wi = f64::from(counts[i]) * weights.values[i] / mass_col;
            terms_col[i] = Totals::weighted_row(-wi * y_scalar[i], wi, counts[i] as usize);
        }

        let mut tree_rep = FlatTree::with_capacity(128);
        let mut rows_a = repeated_rows.clone();
        let mut sc_a = TreeScratch::default();
        let mut rng_a = SplitMix64::for_tree(777, 0);
        TreeBuilder {
            scratch: &mut sc_a,
            bins: binner,
            terms: &terms_rep,
            classes: None,
            growth: &growth,
            rng: &mut rng_a,
            request: &r,
        }
        .build(&mut rows_a, &mut tree_rep, |_, _| Ok(()))
        .unwrap();

        let mut tree_col = FlatTree::with_capacity(128);
        let mut rows_b = collapsed_rows.clone();
        let mut sc_b = TreeScratch::default();
        let mut rng_b = SplitMix64::for_tree(777, 0);
        TreeBuilder {
            scratch: &mut sc_b,
            bins: binner,
            terms: &terms_col,
            classes: None,
            growth: &growth,
            rng: &mut rng_b,
            request: &r,
        }
        .build(&mut rows_b, &mut tree_col, |_, _| Ok(()))
        .unwrap();

        assert_eq!(tree_rep.node_count(), tree_col.node_count());
        for i in 0..n {
            let pa = tree_rep.predict(x.row(i)).unwrap();
            let pb = tree_col.predict(x.row(i)).unwrap();
            assert!((pa - pb).abs() < 1e-12, "row {i}: rep={pa} col={pb}");
        }

        // Categorical ProbabilityForest collapsed vs repeated-rows parity.
        let kind_cat = ResponseKind::Categorical(vec![0, 1, 2]);
        let r_cat = FitRequest::unchecked_for_benchmark("collapse_cat", &kind_cat, &x, &y_cat, &w);
        let classes = crate::fit::Classes::new(&r_cat, &weights).unwrap();
        let terms_cat_rep: Vec<_> = weights
            .values
            .iter()
            .map(|&wi| Totals::row(0.0, wi))
            .collect();
        let mut terms_cat_col = vec![Totals::default(); n];
        for &i in &collapsed_rows {
            terms_cat_col[i] = Totals::weighted_row(
                0.0,
                f64::from(counts[i]) * weights.values[i],
                counts[i] as usize,
            );
        }
        let mut rows_ca = repeated_rows;
        let mut sc_ca = TreeScratch::default();
        let mut rng_ca = SplitMix64::for_tree(888, 0);
        let pt_rep = TreeBuilder {
            scratch: &mut sc_ca,
            bins: binner,
            terms: &terms_cat_rep,
            classes: Some(&classes),
            growth: &growth,
            rng: &mut rng_ca,
            request: &r_cat,
        }
        .build_probabilities(&mut rows_ca)
        .unwrap();

        let mut rows_cb = collapsed_rows;
        let mut sc_cb = TreeScratch::default();
        let mut rng_cb = SplitMix64::for_tree(888, 0);
        let pt_col = TreeBuilder {
            scratch: &mut sc_cb,
            bins: binner,
            terms: &terms_cat_col,
            classes: Some(&classes),
            growth: &growth,
            rng: &mut rng_cb,
            request: &r_cat,
        }
        .build_probabilities(&mut rows_cb)
        .unwrap();

        assert_eq!(pt_rep.node_count(), pt_col.node_count());
        for i in 0..n {
            let pa = pt_rep.probabilities(x.row(i), 3).unwrap();
            let pb = pt_col.probabilities(x.row(i), 3).unwrap();
            for (va, vb) in pa.iter().zip(pb) {
                assert!((va - vb).abs() < 1e-12, "row {i}: rep={va} col={vb}");
            }
        }
    }

    #[test]
    fn predict_add_block_matches_scalar_across_tail_lengths_and_fallbacks() {
        let ids: Vec<_> = (0..11).map(|i| format!("r{i}")).collect();
        let data: Vec<f64> = (0..11)
            .flat_map(|i| [i as f64 * 0.25, ((i * 7) % 11) as f64 * 0.1])
            .collect();
        let x = DesignMatrix::new(ids, vec!["x0".into(), "x1".into()], data.clone()).unwrap();
        let mut tree = FlatTree::with_capacity(7);
        let root = tree.push_leaf(0.0);
        let left = tree.push_leaf(0.0);
        let ll = tree.push_leaf(-1.25);
        let lr = tree.push_leaf(0.75);
        tree.set_split(left, 1, 0.45, ll, lr).unwrap();
        let right = tree.push_leaf(2.5);
        tree.set_split(root, 0, 1.1, left, right).unwrap();
        assert!(tree.is_valid_scalar_dag(2));

        for len in [1usize, 3, 4, 5, 11] {
            let mut got = vec![0.0; len];
            tree.predict_add_block_validated(&x, 0, &mut got, true, |dst, v| *dst += v)
                .unwrap();
            for (i, &val) in got.iter().enumerate() {
                assert_eq!(val.to_bits(), tree.predict(x.row(i)).unwrap().to_bits());
            }
        }

        let bad = FlatTree {
            nodes: vec![
                TreeNode::Split {
                    feature: 0,
                    threshold: 1.0,
                    left: 0,
                    right: 1,
                },
                TreeNode::Leaf { leaf_value: 1.0 },
            ],
            leaf_probs: [],
        };
        assert!(!bad.is_valid_scalar_dag(2));
        let prob_leaf = FlatTree {
            nodes: vec![TreeNode::ProbabilityLeaf { offset: 0 }],
            leaf_probs: [],
        };
        assert!(!prob_leaf.is_valid_scalar_dag(2));
        let mut err_buf = vec![0.0; 5];
        assert!(prob_leaf
            .predict_add_block_validated(&x, 0, &mut err_buf, false, |dst, v| *dst += v)
            .is_err());

        // Public ID-keyed prediction APIs reject ID-free DesignMatrix::new_scoring.
        use crate::Learner;
        let y: Vec<f64> = (0..11).map(|i| i as f64 * 0.2).collect();
        let w = vec![1.0; 11];
        let req = FitRequest::unchecked_for_benchmark("t", &ResponseKind::Real, &x, &y, &w);
        let fitted = crate::WeightedForestLearner {
            config: crate::ForestConfig {
                n_trees: 4,
                max_depth: 3,
                min_node_size: 2,
                max_bins: 8,
                ..crate::ForestConfig::default()
            },
        }
        .fit(req)
        .unwrap();
        let scoring = DesignMatrix::new_scoring(vec!["x0".into(), "x1".into()], 11, data).unwrap();
        assert_eq!(
            fitted
                .predict(crate::PredictRequest { features: &scoring })
                .unwrap_err(),
            Failure::InvalidDesign
        );
        assert_eq!(
            fitted
                .predict_slices(crate::PredictRequest { features: &scoring }, |_, _| Ok(()))
                .unwrap_err(),
            Failure::InvalidDesign
        );
        let mut pos_vals = Vec::with_capacity(11);
        fitted
            .predict_positional_slices(crate::PredictRequest { features: &scoring }, |_, row| {
                pos_vals.push(row[0]);
                Ok(())
            })
            .unwrap();
        let full = fitted
            .predict(crate::PredictRequest { features: &x })
            .unwrap();
        for (a, b) in pos_vals.iter().zip(&full.values) {
            assert_eq!(a.to_bits(), b[0].to_bits());
        }
    }

    #[test]
    fn small_forest_bitmask_and_boundary_bins_match_full_histogram_splits() {
        for (n, max_bins) in [(64usize, 64usize), (65, 64), (64, 80), (65, 80)] {
            let ids: Vec<_> = (0..n).map(|i| format!("u{i:03}")).collect();
            let mut data = Vec::with_capacity(n * 4);
            let mut y = Vec::with_capacity(n);
            for i in 0..n {
                let x0 = (i as f64) / (n as f64);
                let x1 = ((i * 17) % n) as f64 / (n as f64);
                let x2 = f64::from((i % 2) as u8);
                let x3 = ((i * 31) % 7) as f64;
                data.extend_from_slice(&[x0, x1, x2, x3]);
                y.push(if x0 > 0.5 { 1.5 } else { -0.5 } + 0.2 * x2);
            }
            let x = DesignMatrix::new(
                ids,
                vec!["x0".into(), "x1".into(), "x2".into(), "x3".into()],
                data,
            )
            .unwrap();
            let w = vec![1.0; n];
            let req = FitRequest::unchecked_for_benchmark("b", &ResponseKind::Real, &x, &y, &w);
            let positive: Vec<usize> = (0..n).collect();
            let binner = HistogramBinner::fit_many(&req, &positive, &[max_bins], true)
                .unwrap()
                .pop()
                .unwrap();
            let terms: Vec<Totals> = y.iter().map(|&yi| Totals::row(-yi, 1.0)).collect();
            let growth = Growth {
                depth: 4,
                min_size: 2,
                mtry: 2,
                l2: 0.0,
                min_h: 0.0,
                min_gain: 0.0,
                forest: true,
            };
            let mut parent = Totals::default();
            for &t in &terms {
                parent.add(t);
            }
            let mut sc_ref = TreeScratch {
                features: (0..4).collect(),
                ..Default::default()
            };
            let mut rng_ref = SplitMix64::for_tree(1234, 0);
            let mut hist = Histogram::default();
            let mut builder_ref = TreeBuilder {
                scratch: &mut sc_ref,
                bins: &binner,
                terms: &terms,
                classes: None,
                growth: &growth,
                rng: &mut rng_ref,
                request: &req,
            };
            builder_ref.histogram(&positive, &mut hist).unwrap();
            let split_ref = builder_ref.split(&hist, parent).unwrap();

            let mut sc_fast = TreeScratch {
                features: (0..4).collect(),
                ..Default::default()
            };
            let mut rng_fast = SplitMix64::for_tree(1234, 0);
            let mut builder_fast = TreeBuilder {
                scratch: &mut sc_fast,
                bins: &binner,
                terms: &terms,
                classes: None,
                growth: &growth,
                rng: &mut rng_fast,
                request: &req,
            };
            let split_fast = builder_fast.split_small_forest(&positive, parent).unwrap();

            assert_eq!(
                split_fast.map(|s| (s.feature, s.cut, s.gain.to_bits(), s.left_count)),
                split_ref.map(|s| (s.feature, s.cut, s.gain.to_bits(), s.left_count)),
                "mismatch at n={n}, max_bins={max_bins}"
            );
        }
    }

    #[test]
    fn small_forest_categorical_sparse_and_dense_match_full_histogram_splits() {
        for (n, max_bins, k) in [
            (24usize, 64usize, 3usize),
            (64, 64, 5),
            (65, 64, 5),
            (64, 80, 4),
            (64, 140, 2),
            (65, 140, 4),
        ] {
            let ids: Vec<_> = (0..n).map(|i| format!("u{i:03}")).collect();
            let mut data = Vec::with_capacity(n * 4);
            let mut y = Vec::with_capacity(n);
            let mut labels = Vec::with_capacity(n);
            let mut w = Vec::with_capacity(n);
            for i in 0..n {
                let x0 = (i as f64) / (n as f64);
                let x1 = ((i * 17) % n) as f64 / (n as f64);
                let x2 = f64::from((i % 2) as u8);
                let x3 = ((i * 31) % 7) as f64;
                data.extend_from_slice(&[x0, x1, x2, x3]);
                let cls = (i + usize::from(x0 > 0.45) + usize::from(x2 > 0.5)) % k;
                y.push(cls as f64);
                labels.push(cls);
                w.push(0.5 + ((i * 13) % 9) as f64 * 0.25);
            }
            let x = DesignMatrix::new(
                ids,
                vec!["x0".into(), "x1".into(), "x2".into(), "x3".into()],
                data,
            )
            .unwrap();
            let kind = ResponseKind::Categorical((0..k as i32).collect());
            let req = FitRequest::unchecked_for_benchmark("b", &kind, &x, &y, &w);
            let positive: Vec<usize> = (0..n).collect();
            let binner = HistogramBinner::fit_many(&req, &positive, &[max_bins], true)
                .unwrap()
                .pop()
                .unwrap();
            let terms: Vec<Totals> = w.iter().map(|&wi| Totals::row(0.0, wi)).collect();
            let mut counts = vec![0usize; k];
            let mut mass = vec![0.0f64; k];
            for (&cls, &wi) in labels.iter().zip(&w) {
                counts[cls] += 1;
                mass[cls] += wi;
            }
            let classes = crate::fit::Classes {
                labels,
                counts,
                mass,
                domain: (0..k as i32).collect(),
            };
            let growth = Growth {
                depth: 4,
                min_size: 2,
                mtry: 3,
                l2: 0.0,
                min_h: 0.0,
                min_gain: 0.0,
                forest: true,
            };
            let mut parent = Totals::default();
            for &t in &terms {
                parent.add(t);
            }
            let mut sc_ref = TreeScratch {
                features: (0..4).collect(),
                ..Default::default()
            };
            let mut rng_ref = SplitMix64::for_tree(4321, 0);
            let mut hist = Histogram::default();
            let mut builder_ref = TreeBuilder {
                scratch: &mut sc_ref,
                bins: &binner,
                terms: &terms,
                classes: Some(&classes),
                growth: &growth,
                rng: &mut rng_ref,
                request: &req,
            };
            builder_ref.histogram(&positive, &mut hist).unwrap();
            let split_ref = builder_ref.split(&hist, parent).unwrap();

            let mut sc_fast = TreeScratch {
                features: (0..4).collect(),
                ..Default::default()
            };
            let mut rng_fast = SplitMix64::for_tree(4321, 0);
            let mut builder_fast = TreeBuilder {
                scratch: &mut sc_fast,
                bins: &binner,
                terms: &terms,
                classes: Some(&classes),
                growth: &growth,
                rng: &mut rng_fast,
                request: &req,
            };
            let split_fast = builder_fast.split_small_forest(&positive, parent).unwrap();

            assert_eq!(
                split_fast.map(|s| (s.feature, s.cut, s.gain.to_bits(), s.left_count)),
                split_ref.map(|s| (s.feature, s.cut, s.gain.to_bits(), s.left_count)),
                "categorical mismatch at n={n}, max_bins={max_bins}, k={k}"
            );
        }
    }
}
