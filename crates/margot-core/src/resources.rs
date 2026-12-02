use crate::{graph::Graph, schema::*};
use serde::{Deserialize, Serialize};
const MIB: u64 = 1_048_576;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Allocation {
    pub owner: String,
    pub bytes: u64,
    pub lifetime: String,
    pub basis: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResourcePlan {
    pub status: String,
    pub shared_bytes: u64,
    pub worker_bytes: u64,
    pub context_bytes_per_row: u64,
    pub context_live_rows: u64,
    pub adapter_bytes: u64,
    pub final_phase_bytes: u64,
    pub reserve_bytes: u64,
    pub requested_workers: u16,
    pub admitted_workers: u16,
    pub retained_storage_bytes: u64,
    pub write_staging_bytes: u64,
    pub peak_storage_bytes: u64,
    pub global_io_slots: u16,
    pub allocations: Vec<Allocation>,
    pub remaining_prerequisites: Vec<String>,
}
fn add(a: u64, b: u64) -> Result<u64, Failure> {
    a.checked_add(b).ok_or_else(overflow)
}
fn mul(a: u64, b: u64) -> Result<u64, Failure> {
    a.checked_mul(b).ok_or_else(overflow)
}
fn overflow() -> Failure {
    Diagnostic::error(
        "resource_arithmetic_overflow",
        "resources",
        "u64 overflow",
        "representable byte arithmetic",
    )
}
pub fn reserve(budget: u64, percent: u8) -> Result<u64, Failure> {
    // ceil(budget * percent / 100) without overflowing the intermediate product.
    add(
        mul(budget / 100, u64::from(percent))?,
        (budget % 100 * u64::from(percent)).div_ceil(100),
    )
}
pub fn context_bytes(c: u64, profile: Profile) -> Result<u64, Failure> {
    // R3: index + probabilities + factors + Q + targets + OOF + scratch + weights/response + state.
    let fixed = 8
        + 64
        + 32
        + 64
        + 48
        + 16
        + 8
        + if profile == Profile::PooledQuantile99 {
            16
        } else {
            0
        };
    add(fixed, mul(96, c)?)
}
pub fn plan(req: &PlanRequest, g: &Graph) -> Result<Option<ResourcePlan>, Failure> {
    let (Some(p), Some(env)) = (req.data.encoded_columns, req.capabilities.envelope.as_ref())
    else {
        return Ok(None);
    };
    let n = g.sets["all"].summary.rows;
    let c = req.execution.libraries["g1"].len() as u64;
    let root_rows = g.splits[0]
        .training
        .iter()
        .map(|s| g.sets[s].summary.rows)
        .max()
        .unwrap_or(0);
    let live_rows = if matches!(req.execution.tuning, Tuning::Tuned { .. }) {
        add(n, root_rows)?
    } else {
        n
    };
    let bytes_per_row = context_bytes(c, req.study.profile)?;
    let context = mul(live_rows, bytes_per_row)?;
    let adapter = mul(mul(mul(env.dense_matrices, 8)?, root_rows)?, p)?;
    let models = mul(c, env.model_bytes_per_candidate)?;
    let worker = add(
        add(add(add(context, adapter)?, models)?, env.worker_io_bytes)?,
        env.worker_overhead_bytes,
    )?;
    let shared = add(add(mul(mul(8, n)?, p)?, mul(40, n)?)?, 8 * MIB)?;
    let reserved = reserve(req.execution.memory_budget_bytes, env.reserve_percent)?;
    let base = add(add(shared, env.runner_bytes)?, reserved)?;
    let available = req.execution.memory_budget_bytes.saturating_sub(base);
    let workers = (available / worker)
        .min(u64::from(req.execution.thread_tokens))
        .min(u64::from(req.execution.requested_workers))
        .min(u64::from(req.execution.outer_folds)) as u16;
    let final_per_row = 8 * 2 * 2
        + 16 * 2 * 2
        + 16 * 2
        + 24
        + if req.study.profile == Profile::PooledQuantile99 {
            16
        } else {
            0
        };
    let final_phase = add(mul(n, final_per_row)?, env.worker_io_bytes)?;
    let mut retained = mul(g.ledger.unique_fits, env.serialised_model_bytes)?;
    let mut largest = env.serialised_model_bytes;
    // Conservative retention: every logical materialised array, even if future prediction reuse saves it.
    for task in &g.tasks {
        if [
            "candidate_validation_prediction",
            "selected_prediction",
            "training_target",
            "factor",
            "final_stage",
        ]
        .contains(&task.kind.as_str())
        {
            let file = add(mul(mul(task.rows, task.width)?, 8)?, 4096)?;
            retained = add(retained, file)?;
            largest = largest.max(file);
        }
    }
    retained = add(retained, mul(g.ledger.unique_fits, 4096)?)?;
    largest = largest.max(add(env.serialised_model_bytes, 4096)?);
    let storage = add(
        add(retained, largest)?,
        req.execution.existing_storage_bytes,
    )?;
    let mut status = "conditional";
    if workers == 0
        || add(base, final_phase)? > req.execution.memory_budget_bytes
        || storage > req.execution.storage_budget_bytes
    {
        status = "infeasible";
    }
    let allocation = |owner: &str, bytes: u64, lifetime: &str| Allocation {
        owner: owner.into(),
        bytes,
        lifetime: lifetime.into(),
        basis: "invented_upper_envelope; not measured or enforced".into(),
    };
    Ok(Some(ResourcePlan {status:status.into(),shared_bytes:shared,worker_bytes:worker,context_bytes_per_row:bytes_per_row,context_live_rows:live_rows,adapter_bytes:adapter,final_phase_bytes:final_phase,reserve_bytes:reserved,requested_workers:req.execution.requested_workers,admitted_workers:workers,retained_storage_bytes:retained,write_staging_bytes:largest,peak_storage_bytes:storage,global_io_slots:req.execution.io_concurrency,
        allocations:vec![allocation("shared_frame",shared,"all phases; shared ownership charged once"),allocation("runner",env.runner_bytes,"all phases"),allocation("reserve",reserved,"all phases"),allocation("worker_contexts",context,"root plus one child; parent OOF buffers remain live"),allocation("worker_adapter",adapter,"sequential preprocessing, fit and prediction maximum"),allocation("worker_models",models,"at most one C-model ensemble per worker"),allocation("worker_io",env.worker_io_bytes,"one serial write per worker"),allocation("worker_overhead",env.worker_overhead_bytes,"worker lifetime"),allocation("final_phase",final_phase,"after all worker components are committed and unloaded")],
        remaining_prerequisites:vec!["audit and enforce every adapter allocation bound".into(),"measure aggregate resident memory including allocator overhead".into(),"verify ownership, cancellation, serialisation and durable shard release".into(),"current storage bound retains every planned array; no reclaiming schedule is implemented".into()]}))
}
