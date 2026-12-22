//! Row-major predictor values shared between folds.
use crate::cohort::{PredictionView, ViewMode};
use std::{
    borrow::Cow,
    fmt,
    sync::{Arc, Mutex, PoisonError, Weak},
};

/// Row-major predictor values for selected rows. Selections may share one copy of the values,
/// but each shows only its own rows.
/// ```compile_fail
/// fn leak(rows: &margot_data::FeatureRows) { let _ = &rows.values; }
/// ```
#[derive(Clone)]
pub struct FeatureRows {
    values: Arc<Vec<f64>>,
    width: usize,
    len: usize,
    // the row of `values` at each position. without it, the selection is every row in order.
    index: Option<Vec<usize>>,
}

impl FeatureRows {
    /// Every row of a matrix, or `None` if `values` does not fill it exactly.
    pub fn new(values: Vec<f64>, len: usize, width: usize) -> Option<Self> {
        (len.checked_mul(width) == Some(values.len())).then(|| Self {
            values: Arc::new(values),
            width,
            len,
            index: None,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        let at = self.position(i);
        &self.values[at * self.width..(at + 1) * self.width]
    }

    /// The given rows of this selection, sharing its values.
    pub fn select(&self, rows: &[usize]) -> Self {
        Self {
            values: Arc::clone(&self.values),
            width: self.width,
            len: rows.len(),
            index: Some(rows.iter().map(|&i| self.position(i)).collect()),
        }
    }

    /// These rows alone, copied only when others share the values.
    pub fn dense(&self) -> Cow<'_, [f64]> {
        if self.index.is_none() {
            return Cow::Borrowed(self.values.as_slice());
        }
        let mut values = Vec::with_capacity(self.len * self.width);
        for i in 0..self.len {
            values.extend_from_slice(self.row(i));
        }
        Cow::Owned(values)
    }

    #[inline]
    fn position(&self, i: usize) -> usize {
        assert!(i < self.len, "unknown predictor row");
        self.index.as_ref().map_or(i, |index| index[i])
    }
}

impl fmt::Debug for FeatureRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries((0..self.len).map(|i| self.row(i)))
            .finish()
    }
}

/// Row-major copies of a cohort's predictor columns. Folds differ in the rows they use, not in
/// the values, so one copy serves every fold for as long as any design still holds it.
#[derive(Default)]
pub(crate) struct SharedRows(Mutex<Vec<Entry>>);

struct Entry {
    // within one cohort, a name always means the same column.
    names: Vec<String>,
    shifted: Option<Vec<Option<u64>>>,
    // where the copy holds each row that has every value present and finite.
    positions: Vec<Option<usize>>,
    values: Weak<Vec<f64>>,
}

impl Clone for SharedRows {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PredictionView<'_> {
    /// This view's rows from the copy that the cohort's folds share. `None` if the cohort keeps
    /// no such copy or a row here lacks a finite value.
    pub fn shared_rows(&self) -> Option<FeatureRows> {
        let store = self.shared?;
        let rows = |values, index: Vec<usize>| FeatureRows {
            values,
            width: self.columns.len(),
            len: index.len(),
            index: Some(index),
        };
        // compare bits, since zero equals negative zero.
        let shifted = match self.mode {
            ViewMode::Standard => None,
            ViewMode::Paired { shifted, .. } => Some(shifted.iter().map(|v| v.map(f64::to_bits))),
        };
        let same_shift = |copy: &Option<Vec<Option<u64>>>| match (copy, shifted.clone()) {
            (None, None) => true,
            (Some(copy), Some(shifted)) => copy.iter().copied().eq(shifted),
            _ => false,
        };
        // building under the lock makes other folds wait for this copy instead of making one.
        let mut entries = store.0.lock().unwrap_or_else(PoisonError::into_inner);
        entries.retain(|e| e.values.strong_count() > 0);
        for e in entries.iter() {
            if e.names == self.names && same_shift(&e.shifted) {
                if let Some(values) = e.values.upgrade() {
                    return Some(rows(values, self.select(&e.positions)?));
                }
            }
        }
        let (values, positions) = self.complete_rows();
        let selected = self.select(&positions)?;
        let values = Arc::new(values);
        entries.push(Entry {
            names: self.names.clone(),
            shifted: shifted.map(Iterator::collect),
            positions,
            values: Arc::downgrade(&values),
        });
        Some(rows(values, selected))
    }

    /// Where the copy holds each row of this view, if it holds them all.
    fn select(&self, positions: &[Option<usize>]) -> Option<Vec<usize>> {
        let observed = self.rows.iter().copied();
        match self.mode {
            ViewMode::Standard => observed.map(|i| positions[i]).collect(),
            // a paired view's shifted copies follow the observed rows.
            ViewMode::Paired { .. } => {
                let shifted = observed.clone().map(|i| i + self.ids.len());
                observed.chain(shifted).map(|i| positions[i]).collect()
            }
        }
    }

    fn complete_rows(&self) -> (Vec<f64>, Vec<Option<usize>>) {
        let all = PredictionView {
            is_outcome: self.is_outcome,
            domain: self.domain,
            ids: self.ids,
            rows: (0..self.ids.len()).collect(),
            columns: self.columns.clone(),
            names: Vec::new(),
            mode: self.mode,
            shared: None,
        };
        let mut values = Vec::with_capacity(all.len() * self.columns.len());
        let mut complete = 0;
        let positions = (0..all.len())
            .map(|i| {
                let start = values.len();
                all.push_features_into(i, &mut values)?;
                if !values[start..].iter().all(|v: &f64| v.is_finite()) {
                    values.truncate(start);
                    return None;
                }
                complete += 1;
                Some(complete - 1)
            })
            .collect();
        // incomplete rows leave spare room, which is never written and so uses no memory. do not
        // shrink the vector: once freed, it would be too small to reuse for the next copy.
        (values, positions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cohort::Column;

    struct Cohort {
        ids: [Vec<String>; 3],
        covariate: Vec<Option<f64>>,
        earlier: Vec<Option<i32>>,
        exposure: Vec<Option<f64>>,
        shared: SharedRows,
    }

    impl Cohort {
        fn new() -> Self {
            Self {
                ids: ["", "a", "b"].map(|copy| (0..7).map(|i| format!("{i}{copy}")).collect()),
                // rows two and five are incomplete.
                covariate: [0.5, -0.0, f64::NAN, 3.0, 4.0, 5.0, 6.0].map(Some).to_vec(),
                earlier: [2, 0, 1, 1, 0, 2, 2].map(Some).to_vec(),
                exposure: (0..7)
                    .map(|i| (i != 5).then_some(f64::from(i) / 7.0))
                    .collect(),
                shared: SharedRows::default(),
            }
        }

        fn view<'a>(
            &'a self,
            rows: &[usize],
            shifted: Option<&'a [Option<f64>]>,
        ) -> PredictionView<'a> {
            PredictionView {
                is_outcome: false,
                domain: &[],
                ids: &self.ids[0],
                rows: rows.to_vec(),
                columns: vec![
                    Column::Real(&self.covariate),
                    Column::Exposure(&self.earlier),
                    Column::Real(&self.exposure),
                ],
                names: ["w", "A1", "A2"].map(str::to_owned).to_vec(),
                mode: shifted.map_or(ViewMode::Standard, |shifted| ViewMode::Paired {
                    shifted,
                    copy0_ids: &self.ids[1],
                    copy1_ids: &self.ids[2],
                }),
                shared: Some(&self.shared),
            }
        }
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn shared_rows_equal_each_view_row_and_show_no_other() {
        let cohort = Cohort::new();
        let shifted: Vec<_> = (0..7).map(|i| Some(-0.25 * f64::from(i))).collect();
        for shifted in [None, Some(shifted.as_slice())] {
            for rows in [&[0, 1, 3, 4, 6][..], &[6, 3], &[]] {
                let view = cohort.view(rows, shifted);
                let shared = view.shared_rows().unwrap();
                assert_eq!(shared.len(), view.len());
                let own: Vec<_> = (0..view.len()).map(|i| view.features(i).unwrap()).collect();
                for (i, row) in own.iter().enumerate() {
                    assert_eq!(bits(shared.row(i)), bits(row));
                }
                assert_eq!(bits(&shared.dense()), bits(&own.concat()));
                assert_eq!(format!("{shared:?}"), format!("{own:?}"));
            }
        }
    }

    #[test]
    fn folds_share_one_copy_until_the_last_is_dropped() {
        let cohort = Cohort::new();
        let first = cohort.view(&[0, 1], None).shared_rows().unwrap();
        let second = cohort.view(&[1, 6], None).shared_rows().unwrap();
        assert!(Arc::ptr_eq(&first.values, &second.values));
        // only the complete rows are held.
        assert_eq!(first.values.len(), 5 * 3);
        let shifted = [Some(0.0); 7];
        let paired = cohort.view(&[0], Some(&shifted)).shared_rows().unwrap();
        assert!(!Arc::ptr_eq(&first.values, &paired.values));
        drop(first);
        let third = cohort.view(&[3], None).shared_rows().unwrap();
        assert!(Arc::ptr_eq(&second.values, &third.values));
        drop((second, third, paired));
        let entries = cohort.shared.0.lock().unwrap();
        assert!(entries.iter().all(|e| e.values.strong_count() == 0));
        drop(entries);
        let _copy = cohort.view(&[0], None).shared_rows().unwrap();
        assert_eq!(cohort.shared.0.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_selection_of_rows_reaches_only_those_rows() {
        let all = FeatureRows::new((0..12).map(f64::from).collect(), 6, 2).unwrap();
        assert!(matches!(all.dense(), Cow::Borrowed(values) if values.len() == 12));
        let some = all.select(&[4, 0, 5]);
        let nested = some.select(&[2, 0]);
        assert_eq!(nested.dense().as_ref(), [10.0, 11.0, 8.0, 9.0]);
        assert_eq!(format!("{nested:?}"), "[[10.0, 11.0], [8.0, 9.0]]");
        for beyond in [&all, &some, &nested].map(|rows| (rows.clone(), rows.len())) {
            let read = std::panic::catch_unwind(|| beyond.0.row(beyond.1).len());
            assert!(read.is_err());
        }
        assert!(FeatureRows::new(vec![0.0; 5], 3, 2).is_none());
        assert_eq!(FeatureRows::new(vec![], 3, 0).unwrap().row(2), [0.0; 0]);
    }

    #[test]
    fn a_row_without_every_value_finite_is_never_shared() {
        for incomplete in [2, 5] {
            let cohort = Cohort::new();
            assert!(cohort.view(&[0, incomplete], None).shared_rows().is_none());
            let _copy = cohort.view(&[0, 1], None).shared_rows().unwrap();
            assert!(cohort.view(&[0, incomplete], None).shared_rows().is_none());
        }
        let cohort = Cohort::new();
        let mut shifted = [Some(1.0); 7];
        shifted[3] = None;
        assert!(cohort.view(&[0, 3], Some(&shifted)).shared_rows().is_none());
        assert!(cohort.view(&[0, 4], Some(&shifted)).shared_rows().is_some());
    }

    #[test]
    fn shifts_that_differ_only_in_the_sign_of_zero_are_kept_apart() {
        let cohort = Cohort::new();
        let (positive, negative) = ([Some(0.0); 7], [Some(-0.0); 7]);
        let first = cohort.view(&[0], Some(&positive)).shared_rows().unwrap();
        let second = cohort.view(&[0], Some(&negative)).shared_rows().unwrap();
        assert_eq!(first.row(1)[2].to_bits(), 0.0_f64.to_bits());
        assert_eq!(second.row(1)[2].to_bits(), (-0.0_f64).to_bits());
    }
}
