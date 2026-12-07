use crate::{
    encoding::{digest, seed},
    partitions::{risk_rows, risk_weight, subset, Partitions, Split, UnitSet},
    schema::*,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const ROLES: [&str; 6] = ["g1", "q1", "g2", "q2", "Q1", "Q2"];

#[derive(Clone, Debug, Serialize)]
pub struct FitDetails {
    pub candidate: String,
    pub features: Vec<String>,
    pub response: String,
    pub response_kind: String,
    pub target_task: Option<usize>,
    pub baseline_weight_column: String,
    pub loss: String,
    pub seed_namespace: String,
}
#[derive(Clone, Debug, Serialize)]
pub struct Task {
    pub id: usize,
    pub kind: String,
    pub context: String,
    pub role: Option<String>,
    pub arm: Option<String>,
    pub dependencies: Vec<usize>,
    pub read_set: String,
    pub read_roles: Vec<String>,
    pub rows: u64,
    pub width: u64,
    pub computation_key: String,
    pub seed: Option<u64>,
    pub memory_owner: String,
    pub fit: Option<FitDetails>,
    pub thread_tokens: u16,
    pub max_attempts: u8,
    pub execution_key: Option<String>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Ledger {
    pub training_contexts: u64,
    pub bundles: u64,
    pub mechanism_bundles: u64,
    pub outcome_bundles: u64,
    pub logical_fits: u64,
    pub inner_fits: u64,
    pub refits: u64,
    pub unique_fits: u64,
    pub ensemble_solves: u64,
    pub candidate_validation_predictions: u64,
    pub selected_prediction_requests: u64,
    pub selected_prediction_constituent_upper_bound: u64,
    pub training_targets: u64,
    pub factor_occasion_tasks: u64,
    pub training_caps: u64,
    pub final_caps: u64,
    pub final_stages: u64,
    pub planned_attempts: u64,
    pub actual_attempts: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct Graph {
    pub identity_scope: String,
    pub tasks: Vec<Task>,
    pub sets: BTreeMap<String, UnitSet>,
    pub splits: Vec<Split>,
    pub ledger: Ledger,
    pub fit_reuse_groups: BTreeMap<String, Vec<usize>>,
    pub graph_digest: String,
}

#[derive(Clone)]
struct Bundle {
    model: usize,
}
struct Targets {
    full: usize,
    inner_train: Vec<usize>,
    inner_valid: Vec<usize>,
}
struct ContextOutput {
    targets: Vec<(usize, usize)>,
    shards: Vec<usize>,
}

pub(crate) struct Builder<'a> {
    req: &'a PlanRequest,
    parts: Partitions,
    tasks: Vec<Task>,
    ledger: Ledger,
    outer_identity: String,
}
impl<'a> Builder<'a> {
    pub fn build(req: &'a PlanRequest) -> Result<Graph, Failure> {
        let mut b = Self {
            req,
            parts: Partitions::new(req),
            tasks: Vec::new(),
            ledger: Ledger::default(),
            outer_identity: String::new(),
        };
        let outer = b.parts.split(
            "all",
            "outer",
            req.execution.outer_folds,
            req.execution.seed,
            req,
        )?;
        b.outer_identity = outer.assignment_digest.clone();
        let mut shards_by_arm: Vec<Vec<usize>> = vec![Vec::new(); 2];
        for f in 0..usize::from(req.execution.outer_folds) {
            let root = &outer.training[f];
            let holdout = &outer.validation[f];
            let root_name = format!("root/{f}");
            let inner = match req.execution.tuning {
                Tuning::Tuned { inner_folds } => Some(b.parts.split(
                    root,
                    &format!("{root_name}/inner"),
                    inner_folds,
                    req.execution.seed,
                    req,
                )?),
                Tuning::Fixed { .. } => None,
            };
            let root_output =
                b.context(&root_name, &root_name, root, holdout, inner.as_ref(), false)?;
            let mut children = Vec::new();
            if let Some(split) = &inner {
                for v in 0..split.training.len() {
                    let name = format!("{root_name}/child/{v}");
                    let child_split = b.parts.split(
                        &split.training[v],
                        &format!("{name}/inner"),
                        split.training.len() as u16,
                        req.execution.seed,
                        req,
                    )?;
                    children.push(b.context(
                        &root_name,
                        &name,
                        &split.training[v],
                        &split.validation[v],
                        Some(&child_split),
                        true,
                    )?);
                }
            }
            for (a, shards) in shards_by_arm.iter_mut().enumerate() {
                b.check_outcome_support("Q1", root, holdout, a)?;
                let targets = Targets {
                    full: root_output.targets[a].0,
                    inner_train: children.iter().map(|x| x.targets[a].0).collect(),
                    inner_valid: children.iter().map(|x| x.targets[a].1).collect(),
                };
                let bundle = b.bundle(
                    &root_name,
                    &root_name,
                    root,
                    inner.as_ref(),
                    "Q1",
                    Some(a),
                    Some(targets),
                    false,
                )?;
                let mut deps = vec![root_output.shards[a]];
                for view in ["observed", "shifted"] {
                    deps.push(b.predict(&root_name, &bundle, holdout, "Q1", Some(a), view)?);
                }
                let shard = b.node(
                    "outer_shard",
                    &root_name,
                    None,
                    Some(a),
                    deps,
                    holdout,
                    vec!["components"],
                    b.rows(holdout),
                    1,
                    None,
                )?;
                shards.push(shard);
            }
        }
        let all_shards = shards_by_arm.iter().flatten().copied().collect();
        let barrier = b.node(
            "freeze_barrier",
            "final",
            None,
            None,
            all_shards,
            "all",
            vec![],
            b.rows("all"),
            1,
            None,
        )?;
        let mut final_scores = Vec::new();
        for (a, shards) in shards_by_arm.iter().enumerate() {
            let cap = if req.study.trim.is_trimmed() {
                let mut deps = shards.clone();
                deps.push(barrier);
                Some(b.node(
                    "final_cap",
                    "final",
                    None,
                    Some(a),
                    deps,
                    "all",
                    vec!["raw_factors"],
                    b.rows("all"),
                    2,
                    None,
                )?)
            } else {
                None
            };
            for (f, &shard) in shards.iter().enumerate() {
                let set = &outer.validation[f];
                let mut deps = vec![shard, barrier];
                if let Some(x) = cap {
                    deps.push(x);
                }
                let stage2 = b.node(
                    "final_stage",
                    &format!("root/{f}"),
                    Some("Q2"),
                    Some(a),
                    deps,
                    set,
                    vec!["outcome", "components"],
                    b.rows(set),
                    1,
                    None,
                )?;
                let stage1 = b.node(
                    "final_stage",
                    &format!("root/{f}"),
                    Some("Q1"),
                    Some(a),
                    vec![stage2, shard],
                    set,
                    vec!["components"],
                    b.rows(set),
                    1,
                    None,
                )?;
                final_scores.push(stage1);
            }
        }
        b.node(
            "paired_aggregation",
            "final",
            None,
            None,
            final_scores,
            "all",
            vec!["baseline_weights", "aligned_contributions"],
            b.rows("all"),
            1,
            None,
        )?;
        let mut reuse: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for t in &b.tasks {
            if t.kind == "inner_fit" || t.kind == "refit" {
                reuse
                    .entry(t.computation_key.clone())
                    .or_default()
                    .push(t.id);
            }
        }
        b.ledger.unique_fits = reuse.len() as u64;
        b.ledger.planned_attempts = b.ledger.unique_fits;
        b.ledger.selected_prediction_constituent_upper_bound =
            b.ledger.selected_prediction_requests * req.execution.libraries["g1"].len() as u64;
        let graph_digest = digest(&(&b.tasks, &b.parts.splits, &b.ledger));
        let graph = Graph {
            identity_scope: "metadata_preview_v1; not a verified checkpoint identity".into(),
            tasks: b.tasks,
            sets: b.parts.sets,
            splits: b.parts.splits,
            ledger: b.ledger,
            fit_reuse_groups: reuse,
            graph_digest,
        };
        validate_graph(&graph)?;
        Ok(graph)
    }

    fn rows(&self, set: &str) -> u64 {
        self.parts.sets[set].summary.rows
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "private DAG construction keeps statistical contexts and dependencies explicit"
    )]
    fn node(
        &mut self,
        kind: &str,
        context: &str,
        role: Option<&str>,
        arm: Option<usize>,
        mut deps: Vec<usize>,
        set: &str,
        reads: Vec<&str>,
        rows: u64,
        width: u64,
        key_seed: Option<(String, u64)>,
    ) -> Result<usize, Failure> {
        if self.tasks.len() >= MAX_TASKS {
            return Err(Diagnostic::error(
                "planner_task_limit",
                "execution",
                self.tasks.len(),
                "at most 50,000 graph tasks",
            ));
        }
        deps.sort_unstable();
        deps.dedup();
        let id = self.tasks.len();
        if deps.iter().any(|&i| i >= id) {
            return Err(Diagnostic::error(
                "graph_cycle",
                "graph",
                context,
                "earlier dependencies only",
            ));
        }
        let arm_id = arm.map(|a| self.req.study.policies[a].id.clone());
        let arm_semantics = arm.map(|a| &self.req.study.policies[a]);
        let combination = if kind == "ensemble_ready" || kind == "ensemble_solve" {
            Some((&self.req.execution.tuning, &self.req.execution.combiner))
        } else {
            None
        };
        let dependency_keys: Vec<_> = deps
            .iter()
            .map(|&i| &self.tasks[i].computation_key)
            .collect();
        let (key, random) = match key_seed {
            Some((key, s)) => (key, Some(s)),
            None => {
                let trim_scope = self.req.study.trim.scope();
                let key = if matches!(kind, "training_cap" | "final_cap")
                    && !trim_scope.is_pooled_all()
                {
                    digest(&(
                        kind,
                        context,
                        role,
                        arm_semantics,
                        &self.parts.sets[set].membership_digest,
                        &self.parts.sets[set].metadata_digest,
                        &dependency_keys,
                        self.req.study.trim.value(),
                        trim_scope,
                        combination,
                    ))
                } else {
                    digest(&(
                        kind,
                        context,
                        role,
                        arm_semantics,
                        &self.parts.sets[set].membership_digest,
                        &self.parts.sets[set].metadata_digest,
                        &dependency_keys,
                        self.req.study.trim.value(),
                        combination,
                    ))
                };
                (key, None)
            }
        };
        self.tasks.push(Task {
            id,
            kind: kind.into(),
            context: context.into(),
            role: role.map(Into::into),
            arm: arm_id,
            dependencies: deps,
            read_set: set.into(),
            read_roles: reads.into_iter().map(Into::into).collect(),
            rows,
            width,
            computation_key: key,
            seed: random,
            memory_owner: if context == "final" {
                "final_phase".into()
            } else {
                "fold_worker_envelope".into()
            },
            fit: None,
            thread_tokens: 1,
            max_attempts: 1,
            execution_key: None,
        });
        match kind {
            "inner_fit" => {
                self.ledger.inner_fits += 1;
                self.ledger.logical_fits += 1
            }
            "refit" => {
                self.ledger.refits += 1;
                self.ledger.logical_fits += 1
            }
            "ensemble_solve" => self.ledger.ensemble_solves += 1,
            "candidate_validation_prediction" => self.ledger.candidate_validation_predictions += 1,
            "selected_prediction" => self.ledger.selected_prediction_requests += 1,
            "training_target" => self.ledger.training_targets += 1,
            "factor" => self.ledger.factor_occasion_tasks += 1,
            "training_cap" => self.ledger.training_caps += 1,
            "final_cap" => self.ledger.final_caps += 1,
            "final_stage" => self.ledger.final_stages += 1,
            _ => {}
        }
        Ok(id)
    }

    fn check_risk(&self, role: &str, set: &str, training: bool) -> Result<(), Failure> {
        let s = &self.parts.sets[set].summary;
        if risk_rows(role, s) == 0 || risk_weight(role, s) <= 0.0 {
            return Err(Diagnostic::error(
                "empty_risk_set",
                &format!("partitions.{set}.{role}"),
                "empty rows or zero weight",
                "positive role-specific rows and weight after partitioning",
            ));
        }
        if training {
            let candidates = &self.req.execution.libraries[role];
            for id in candidates {
                let c = self
                    .req
                    .capabilities
                    .candidates
                    .iter()
                    .find(|c| &c.id == id)
                    .expect("validated candidate");
                if role.starts_with('g')
                    && s.exposure_counts[if role == "g1" { 0 } else { 1 }].contains(&0)
                    && !c.handles_missing_classes
                {
                    return Err(Diagnostic::error(
                        "missing_training_class",
                        &format!("partitions.{set}.{role}"),
                        id,
                        "declared missing-class capability",
                    ));
                }
                if role.starts_with('q') {
                    let (n, yes) = if role == "q1" {
                        (s.rows, s.r2)
                    } else {
                        (s.r2, s.r3)
                    };
                    if (yes == 0 || yes == n) && !c.handles_one_class_binary {
                        return Err(Diagnostic::error(
                            "one_class_binary",
                            &format!("partitions.{set}.{role}"),
                            id,
                            "declared constant-probability capability",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    fn check_outcome_support(
        &self,
        role: &str,
        train: &str,
        eval: &str,
        arm: usize,
    ) -> Result<(), Failure> {
        let stage = if role == "Q1" { 0 } else { 1 };
        let t = &self.parts.sets[train].summary;
        let e = &self.parts.sets[eval].summary;
        let observed = &t.outcome_exposure_counts[stage];
        // Prediction needs both natural and shifted levels on every reached row.
        for a in 0..3 {
            if t.exposure_counts[stage][a] + e.exposure_counts[stage][a] > 0 {
                let shifted = self.req.study.policies[arm].maps[stage][a] as usize;
                if observed[a] == 0 || observed[shifted] == 0 {
                    return Err(Diagnostic::error(
                        "shifted_outcome_support_absent",
                        &format!("partitions.{train}.{role}"),
                        "required level absent in outcome training risk set",
                        "observations at every required natural and shifted prediction level",
                    ));
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "private DAG construction keeps statistical contexts and dependencies explicit"
    )]
    fn fit(
        &mut self,
        root: &str,
        context: &str,
        set: &str,
        role: &str,
        arm: Option<usize>,
        candidate: &str,
        phase: &str,
        namespace: &str,
        target: Option<usize>,
        gate: Option<usize>,
    ) -> Result<usize, Failure> {
        self.check_risk(role, set, true)?;
        let stage = usize::from(role.ends_with('2'));
        let mut features = self.req.study.histories[stage].clone();
        if !role.starts_with('g') {
            features.push(self.req.study.exposures[stage].clone());
        }
        let c = self
            .req
            .capabilities
            .candidates
            .iter()
            .find(|c| c.id == candidate)
            .expect("validated candidate");
        let target_key = target.map(|i| self.tasks[i].computation_key.clone());
        let semantic_arm = if role == "Q2" && self.req.execution.terminal_q_sharing {
            None
        } else {
            arm.map(|a| &self.req.study.policies[a].id)
        };
        let set_meta = &self.parts.sets[set];
        let response = if role.starts_with('g') {
            &self.req.study.exposures[stage]
        } else if role.starts_with('q') {
            &self.req.study.observations[stage]
        } else {
            &self.req.study.outcome
        };
        let response_weight_contract = (
            response,
            if role.starts_with('Q') {
                Some(&self.req.study.outcome_scale)
            } else {
                None
            },
            &self.req.study.weight,
            &self.req.study.weight_dependencies,
        );
        let identity = (
            &self.outer_identity,
            root,
            namespace,
            role,
            semantic_arm,
            &set_meta.membership_digest,
            &set_meta.metadata_digest,
            &features,
            &target_key,
            c,
            &self.req.execution.losses[role],
            &self.req.execution.numeric,
            response_weight_contract,
        );
        let pre_key = digest(&identity);
        let random = seed(&("fit-seed-v1", self.req.execution.seed, &pre_key));
        let key = digest(&("primitive-fit-v1", pre_key, random));
        let rows = risk_rows(role, &set_meta.summary);
        let details = FitDetails {
            candidate: candidate.into(),
            features: features.clone(),
            response: response.clone(),
            response_kind: if role.starts_with('g') {
                "categorical"
            } else if role.starts_with('q') {
                "binary"
            } else {
                "real"
            }
            .into(),
            target_task: target,
            baseline_weight_column: self.req.study.weight.clone(),
            loss: self.req.execution.losses[role].clone(),
            seed_namespace: format!("{root}/{namespace}"),
        };
        let prep = self.node(
            "preprocess",
            context,
            Some(role),
            arm,
            vec![],
            set,
            vec!["training_predictors"],
            rows,
            features.len() as u64,
            None,
        )?;
        let mut deps = vec![prep];
        if let Some(x) = target {
            deps.push(x);
        }
        if let Some(x) = gate {
            deps.push(x);
        }
        let id = self.node(
            phase,
            context,
            Some(role),
            arm,
            deps,
            set,
            vec![
                "training_predictors",
                "training_response",
                "baseline_weights",
            ],
            rows,
            1,
            Some((key, random)),
        )?;
        self.tasks[id].fit = Some(details);
        Ok(id)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "private DAG construction keeps statistical contexts and dependencies explicit"
    )]
    fn bundle(
        &mut self,
        root: &str,
        context: &str,
        train: &str,
        inner: Option<&Split>,
        role: &str,
        arm: Option<usize>,
        targets: Option<Targets>,
        child: bool,
    ) -> Result<Bundle, Failure> {
        self.ledger.bundles += 1;
        if role.starts_with('Q') {
            self.ledger.outcome_bundles += 1;
        } else {
            self.ledger.mechanism_bundles += 1;
        }
        let candidates = self.req.execution.libraries[role].clone();
        let mut selection_inputs = Vec::new();
        if let Some(split) = inner {
            for v in 0..split.training.len() {
                self.check_risk(role, &split.validation[v], false)?;
                if let Some(a) = arm {
                    self.check_outcome_support(role, &split.training[v], &split.validation[v], a)?;
                }
                for candidate in &candidates {
                    let namespace = if child {
                        format!("nested/{context}/{v}")
                    } else if self.req.execution.root_child_reuse {
                        "base".into()
                    } else {
                        format!("root-inner/{v}")
                    };
                    let fit = self.fit(
                        root,
                        context,
                        &split.training[v],
                        role,
                        arm,
                        candidate,
                        "inner_fit",
                        &namespace,
                        targets.as_ref().map(|x| x.inner_train[v]),
                        None,
                    )?;
                    let n = risk_rows(role, &self.parts.sets[&split.validation[v]].summary);
                    let pred = self.node(
                        "candidate_validation_prediction",
                        context,
                        Some(role),
                        arm,
                        vec![fit],
                        &split.validation[v],
                        vec!["prediction_predictors"],
                        n,
                        if role.starts_with('g') { 3 } else { 1 },
                        None,
                    )?;
                    selection_inputs.push(pred);
                    let mut deps = vec![pred];
                    if let Some(t) = &targets {
                        deps.push(t.inner_valid[v]);
                        selection_inputs.push(t.inner_valid[v]);
                    }
                    selection_inputs.push(self.node(
                        "validation_loss",
                        context,
                        Some(role),
                        arm,
                        deps,
                        &split.validation[v],
                        vec!["validation_response", "baseline_weights"],
                        n,
                        1,
                        None,
                    )?);
                }
            }
        }
        let solve = if inner.is_some() {
            Some(self.node(
                "ensemble_solve",
                context,
                Some(role),
                arm,
                selection_inputs,
                train,
                vec![
                    "aligned_out_of_fold_predictions",
                    "validation_response_or_recursive_target",
                    "normalised_baseline_weights",
                    "validation_losses",
                ],
                self.rows(train),
                1,
                None,
            )?)
        } else {
            None
        };
        let mut deps = Vec::new();
        for candidate in &candidates {
            let namespace = if self.req.execution.root_child_reuse {
                "base".into()
            } else {
                format!("full/{context}")
            };
            deps.push(self.fit(
                root,
                context,
                train,
                role,
                arm,
                candidate,
                "refit",
                &namespace,
                targets.as_ref().map(|x| x.full),
                solve,
            )?);
        }
        if let Some(x) = solve {
            deps.push(x);
        }
        let model = self.node(
            "ensemble_ready",
            context,
            Some(role),
            arm,
            deps,
            train,
            vec!["model_handles", "combination_weights"],
            self.rows(train),
            1,
            None,
        )?;
        Ok(Bundle { model })
    }
    fn predict(
        &mut self,
        context: &str,
        bundle: &Bundle,
        set: &str,
        role: &str,
        arm: Option<usize>,
        view: &str,
    ) -> Result<usize, Failure> {
        let rows = if role.ends_with('2') {
            self.parts.sets[set].summary.r2
        } else {
            self.rows(set)
        };
        self.node(
            "selected_prediction",
            &format!("{context}/{view}"),
            Some(role),
            arm,
            vec![bundle.model],
            set,
            vec!["prediction_predictors"],
            rows,
            if role.starts_with('g') { 3 } else { 1 },
            None,
        )
    }
    fn context(
        &mut self,
        root: &str,
        context: &str,
        train: &str,
        eval: &str,
        inner: Option<&Split>,
        child: bool,
    ) -> Result<ContextOutput, Failure> {
        self.ledger.training_contexts += 1;
        let capped = self.req.study.trim.is_trimmed();
        let roles = if child && !capped {
            vec!["g2", "q2"]
        } else {
            vec!["g1", "q1", "g2", "q2"]
        };
        let mut train_pred: BTreeMap<&str, usize> = BTreeMap::new();
        let mut eval_pred = BTreeMap::new();
        for role in roles {
            let bundle = self.bundle(root, context, train, inner, role, None, None, child)?;
            if capped || role.ends_with('2') {
                train_pred.insert(
                    role,
                    self.predict(context, &bundle, train, role, None, "observed")?,
                );
            }
            if !child || role.ends_with('2') {
                eval_pred.insert(
                    role,
                    self.predict(context, &bundle, eval, role, None, "observed")?,
                );
            }
        }
        let mut targets = Vec::new();
        let mut shards = Vec::new();
        for a in 0..2 {
            let mut tf = Vec::new();
            let mut ef = Vec::new();
            for (stage, g, q) in [(0, "g1", "q1"), (1, "g2", "q2")] {
                if let (Some(&pg), Some(&pq)) = (train_pred.get(g), train_pred.get(q)) {
                    tf.push(self.node(
                        "factor",
                        context,
                        Some(if stage == 0 { "J1" } else { "J2" }),
                        Some(a),
                        vec![pg, pq],
                        train,
                        vec!["observation_masks", "probabilities", "policy"],
                        self.rows(train),
                        1,
                        None,
                    )?);
                }
                if let (Some(&pg), Some(&pq)) = (eval_pred.get(g), eval_pred.get(q)) {
                    ef.push(self.node(
                        "factor",
                        context,
                        Some(if stage == 0 { "J1" } else { "J2" }),
                        Some(a),
                        vec![pg, pq],
                        eval,
                        vec!["observation_masks", "probabilities", "policy"],
                        self.rows(eval),
                        1,
                        None,
                    )?);
                }
            }
            let cap = if capped {
                Some(self.node(
                    "training_cap",
                    context,
                    None,
                    Some(a),
                    tf.clone(),
                    train,
                    vec!["raw_factors"],
                    self.rows(train),
                    2,
                    None,
                )?)
            } else {
                None
            };
            self.check_risk("Q2", train, true)?;
            self.check_outcome_support("Q2", train, eval, a)?;
            let q2 = self.bundle(root, context, train, inner, "Q2", Some(a), None, child)?;
            let mut train_deps = tf;
            let mut eval_deps = ef.clone();
            for view in ["observed", "shifted"] {
                train_deps.push(self.predict(context, &q2, train, "Q2", Some(a), view)?);
                eval_deps.push(self.predict(context, &q2, eval, "Q2", Some(a), view)?);
            }
            if let Some(c) = cap {
                train_deps.push(c);
                if child {
                    eval_deps.push(c);
                }
            }
            let tr = self.node(
                "training_target",
                context,
                Some("Q1"),
                Some(a),
                train_deps,
                train,
                vec!["outcome", "components"],
                self.parts.sets[train].summary.r2,
                1,
                None,
            )?;
            let ev = if child {
                self.node(
                    "training_target",
                    context,
                    Some("Q1"),
                    Some(a),
                    eval_deps,
                    eval,
                    vec!["validation_outcome", "components"],
                    self.parts.sets[eval].summary.r2,
                    1,
                    None,
                )?
            } else {
                self.node(
                    "held_out_components",
                    context,
                    None,
                    Some(a),
                    eval_deps,
                    eval,
                    vec!["components"],
                    self.rows(eval),
                    6,
                    None,
                )?
            };
            targets.push((tr, ev));
            shards.push(ev);
        }
        Ok(ContextOutput { targets, shards })
    }
}

/// Check the logical DAG and the transitive information boundary of every fit.
pub fn validate_graph(graph: &Graph) -> Result<(), Failure> {
    for (i, t) in graph.tasks.iter().enumerate() {
        if t.id != i
            || t.dependencies.iter().any(|&d| d >= i)
            || !graph.sets.contains_key(&t.read_set)
        {
            return Err(Diagnostic::error(
                "graph_structure_invalid",
                "graph",
                i,
                "topologically ordered task IDs and known unit sets",
            ));
        }
        if t.kind == "inner_fit" || t.kind == "refit" {
            let allowed = &graph.sets[&t.read_set].units;
            let mut pending = t.dependencies.clone();
            let mut seen = BTreeSet::new();
            while let Some(d) = pending.pop() {
                if !seen.insert(d) {
                    continue;
                }
                let ancestor = &graph.tasks[d];
                if !subset(&graph.sets[&ancestor.read_set].units, allowed) {
                    return Err(Diagnostic::error(
                        "training_information_leak",
                        "graph",
                        format!("task {i} reads ancestor {d}"),
                        "every training dependency confined to the fit's training units",
                    ));
                }
                pending.extend(&ancestor.dependencies);
            }
        }
    }
    Ok(())
}
