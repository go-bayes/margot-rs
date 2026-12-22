//! Row-major predictor values shared between folds.
use crate::cohort::{PredictionView, ViewMode};
use std::sync::{Arc, Mutex, PoisonError, Weak};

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
    /// Row-major values for every complete row of the cohort, and where this view's rows are
    /// among them. `None` if the cohort keeps no shared copy or a row here lacks a finite value.
    pub fn shared_values(&self) -> Option<(Arc<Vec<f64>>, Vec<usize>)> {
        let store = self.shared?;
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
                    return Some((values, self.select(&e.positions)?));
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
        Some((values, selected))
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
    fn shared_rows_equal_each_view_row_bit_for_bit() {
        let cohort = Cohort::new();
        let shifted: Vec<_> = (0..7).map(|i| Some(-0.25 * f64::from(i))).collect();
        for shifted in [None, Some(shifted.as_slice())] {
            for rows in [&[0, 1, 3, 4, 6][..], &[6, 3], &[]] {
                let view = cohort.view(rows, shifted);
                let (values, selected) = view.shared_values().unwrap();
                assert_eq!(selected.len(), view.len());
                for (i, at) in selected.into_iter().enumerate() {
                    let row = &values[at * 3..(at + 1) * 3];
                    assert_eq!(bits(row), bits(&view.features(i).unwrap()));
                }
            }
        }
    }

    #[test]
    fn folds_share_one_copy_until_the_last_is_dropped() {
        let cohort = Cohort::new();
        let (first, _) = cohort.view(&[0, 1], None).shared_values().unwrap();
        let (second, _) = cohort.view(&[1, 6], None).shared_values().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        // only the complete rows are held.
        assert_eq!(first.len(), 5 * 3);
        let shifted = [Some(0.0); 7];
        let (paired, _) = cohort.view(&[0], Some(&shifted)).shared_values().unwrap();
        assert!(!Arc::ptr_eq(&first, &paired));
        drop(first);
        let (third, _) = cohort.view(&[3], None).shared_values().unwrap();
        assert!(Arc::ptr_eq(&second, &third));
        drop((second, third, paired));
        let entries = cohort.shared.0.lock().unwrap();
        assert!(entries.iter().all(|e| e.values.strong_count() == 0));
        drop(entries);
        let _copy = cohort.view(&[0], None).shared_values().unwrap();
        assert_eq!(cohort.shared.0.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_row_without_every_value_finite_is_never_shared() {
        for incomplete in [2, 5] {
            let cohort = Cohort::new();
            assert!(cohort
                .view(&[0, incomplete], None)
                .shared_values()
                .is_none());
            let _copy = cohort.view(&[0, 1], None).shared_values().unwrap();
            assert!(cohort
                .view(&[0, incomplete], None)
                .shared_values()
                .is_none());
        }
        let cohort = Cohort::new();
        let mut shifted = [Some(1.0); 7];
        shifted[3] = None;
        assert!(cohort
            .view(&[0, 3], Some(&shifted))
            .shared_values()
            .is_none());
        assert!(cohort
            .view(&[0, 4], Some(&shifted))
            .shared_values()
            .is_some());
    }

    #[test]
    fn shifts_that_differ_only_in_the_sign_of_zero_are_kept_apart() {
        let cohort = Cohort::new();
        let (positive, negative) = ([Some(0.0); 7], [Some(-0.0); 7]);
        let first = cohort.view(&[0], Some(&positive)).shared_values().unwrap();
        let second = cohort.view(&[0], Some(&negative)).shared_values().unwrap();
        let last = |(values, selected): (Arc<Vec<f64>>, Vec<usize>)| values[selected[1] * 3 + 2];
        assert_eq!(last(first).to_bits(), 0.0_f64.to_bits());
        assert_eq!(last(second).to_bits(), (-0.0_f64).to_bits());
    }
}
