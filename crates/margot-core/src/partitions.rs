use crate::{
    encoding::{digest, ordered_digest, seed},
    schema::*,
};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Unit {
    pub key: String,
    pub template: usize,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct Summary {
    pub units: u64,
    pub rows: u64,
    pub r2: u64,
    pub r3: u64,
    pub weights: [f64; 3],
    pub exposure_counts: [[u64; 3]; 2],
    pub outcome_exposure_counts: [[u64; 3]; 2],
}
#[derive(Clone, Debug, Serialize)]
pub struct UnitSet {
    pub id: String,
    pub membership_digest: String,
    pub metadata_digest: String,
    pub summary: Summary,
    #[serde(skip)]
    pub units: Vec<usize>,
}
#[derive(Clone, Debug, Serialize)]
pub struct Split {
    pub id: String,
    pub parent: String,
    pub algorithm: String,
    pub seed: u64,
    pub assignment_digest: String,
    /// Fold labels follow the canonical unit order of parent; reconstruct from the request.
    pub assignments: Vec<u16>,
    pub training: Vec<String>,
    pub validation: Vec<String>,
}
pub struct Partitions {
    pub units: Vec<Unit>,
    pub sets: BTreeMap<String, UnitSet>,
    pub splits: Vec<Split>,
}

/// Deterministic balanced assignment in canonical independent-unit order.
pub fn assign_units(
    keys: &[&str],
    folds: u16,
    root_seed: u64,
    context: &str,
) -> Result<(u64, Vec<u16>, String), Failure> {
    if folds < 2 || keys.len() < usize::from(folds) || keys.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Diagnostic::error(
            "partition_infeasible",
            "execution.folds",
            keys.len(),
            "two or more feasible folds of sorted unique units",
        ));
    }
    let membership = ordered_digest(&keys);
    let split_seed = seed(&("split-v1", root_seed, context, &membership));
    let mut rank: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(i, key)| (seed(&(split_seed, key)), i))
        .collect();
    rank.sort_unstable();
    let mut assignments = vec![0; keys.len()];
    for (rank, (_, i)) in rank.into_iter().enumerate() {
        assignments[i] = (rank % usize::from(folds)) as u16;
    }
    let identity = ordered_digest(&(&membership, &assignments));
    Ok((split_seed, assignments, identity))
}
impl Partitions {
    pub fn new(req: &PlanRequest) -> Self {
        let mut units = Vec::new();
        for (t, template) in req.data.unit_templates.iter().enumerate() {
            for i in 0..template.copies {
                units.push(Unit {
                    key: format!("{}/{i}", template.id_prefix),
                    template: t,
                });
            }
        }
        units.sort_by(|a, b| a.key.cmp(&b.key));
        let mut out = Self {
            units,
            sets: BTreeMap::new(),
            splits: Vec::new(),
        };
        out.add_set("all".into(), (0..out.units.len()).collect(), req);
        out
    }
    fn add_set(&mut self, id: String, indices: Vec<usize>, req: &PlanRequest) {
        let mut s = Summary::default();
        for &i in &indices {
            let t = &req.data.unit_templates[self.units[i].template];
            s.units += 1;
            s.rows += t.rows;
            s.r2 += t.observed_block;
            s.r3 += t.observed_outcome;
            for k in 0..3 {
                s.weights[k] += t.weight_totals[k];
            }
            for k in 0..2 {
                for j in 0..3 {
                    s.exposure_counts[k][j] += t.exposure_counts[k][j];
                    s.outcome_exposure_counts[k][j] += t.outcome_exposure_counts[k][j];
                }
            }
        }
        let keys: Vec<_> = indices.iter().map(|&i| &self.units[i].key).collect();
        let contents: Vec<_> = indices
            .iter()
            .map(|&i| {
                (
                    &self.units[i].key,
                    &req.data.unit_templates[self.units[i].template],
                )
            })
            .collect();
        let set = UnitSet {
            id: id.clone(),
            membership_digest: digest(&keys),
            metadata_digest: digest(&contents),
            summary: s,
            units: indices,
        };
        self.sets.insert(id, set);
    }
    pub fn split(
        &mut self,
        parent: &str,
        id: &str,
        folds: u16,
        root_seed: u64,
        req: &PlanRequest,
    ) -> Result<Split, Failure> {
        let members = self.sets[parent].units.clone();
        let retained: usize = self.sets.values().map(|s| s.units.len()).sum();
        if retained.saturating_add(members.len().saturating_mul(usize::from(folds))) > 2_000_000 {
            return Err(Diagnostic::error(
                "planner_membership_limit",
                "data.unit_templates",
                retained,
                "at most 2,000,000 retained unit memberships; use a smaller invented planning fixture",
            ));
        }
        if folds < 2 || members.len() < usize::from(folds) {
            return Err(Diagnostic::error(
                "partition_infeasible",
                "execution.folds",
                members.len(),
                "at least two folds and enough independent units in every parent",
            ));
        }
        let keys: Vec<_> = members
            .iter()
            .map(|&i| self.units[i].key.as_str())
            .collect();
        let (split_seed, assignments, assignment_digest) =
            assign_units(&keys, folds, root_seed, id)?;
        let mut train = Vec::new();
        let mut valid = Vec::new();
        for f in 0..folds {
            let t = format!("{id}/train/{f}");
            let v = format!("{id}/valid/{f}");
            let ti = members
                .iter()
                .zip(&assignments)
                .filter(|(_, a)| **a != f)
                .map(|(i, _)| *i)
                .collect();
            let vi = members
                .iter()
                .zip(&assignments)
                .filter(|(_, a)| **a == f)
                .map(|(i, _)| *i)
                .collect();
            self.add_set(t.clone(), ti, req);
            self.add_set(v.clone(), vi, req);
            train.push(t);
            valid.push(v);
        }
        let split = Split {
            id: id.into(),
            parent: parent.into(),
            algorithm: "sha256-ranked-balanced-units-v1".into(),
            seed: split_seed,
            assignment_digest,
            assignments,
            training: train,
            validation: valid,
        };
        self.splits.push(split.clone());
        Ok(split)
    }
}

pub fn subset(a: &[usize], b: &[usize]) -> bool {
    a.iter().all(|x| b.binary_search(x).is_ok())
}

pub fn risk_rows(role: &str, summary: &Summary) -> u64 {
    match role {
        "g1" | "q1" => summary.rows,
        "g2" | "q2" | "Q1" => summary.r2,
        "Q2" => summary.r3,
        _ => 0,
    }
}
pub fn risk_weight(role: &str, summary: &Summary) -> f64 {
    match role {
        "g1" | "q1" => summary.weights[0],
        "g2" | "q2" | "Q1" => summary.weights[1],
        "Q2" => summary.weights[2],
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_identity_matches_the_canonical_digest() {
        let keys: &[&str] = &["100", "20", "escaped\"", "p10", "p2", "ō"];
        let membership = digest(&keys);
        assert_eq!(membership, ordered_digest(&keys));
        let seed_input = ("split-v1", u64::MAX, "outer/1", &membership);
        assert_eq!(digest(&seed_input), ordered_digest(&seed_input));
        let (split_seed, labels, identity) = assign_units(keys, 3, u64::MAX, "outer/1").unwrap();
        assert_eq!(split_seed, seed(&seed_input));
        for key in keys {
            assert_eq!(
                digest(&(split_seed, key)),
                ordered_digest(&(split_seed, key))
            );
        }
        assert_eq!(digest(&(&membership, &labels)), identity);
    }
}
