// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf distributed partitioning primitives: the deterministic
//! `(worker_group_id, worker_group_count)` work partition.
//!
//! Kept free of dependencies on the crates that consume it (e.g. runtime,
//! dataset, multiturn, records), so each can depend on it without a cycle. The
//! process-role identity of a distributed run is not owned here: `MemberId` in
//! `aiperf_engine::distributed::join` is the constructed and
//! serialized role identity.

use std::collections::HashMap;
use std::num::NonZeroU32;

use crate::rng::RngRoot;

/// Passive resource quantities shared by credit admission and execution.
pub mod credit_flow;

/// Live distributed metrics heartbeats: mergeable t-digest sketches and
/// monotonic counters exchanged between worker groups and the controller.
pub mod heartbeat;
pub use heartbeat::{
    HeartbeatAccumulator, HeartbeatCounters, HeartbeatSaturation, MetricsHeartbeat,
};

/// Common autonomous marker floors over the actual per-group issuer widths.
pub mod marker_frontier;

/// Dense global dispatch-ordinal assignment.
pub mod issuance;
pub use issuance::{DirectIssuanceAuthority, DistributedAutonomousIssuer, IssuanceAuthority};

/// Host pooling of measured worker-group network RTTs: the probe summary a
/// worker group ships and the controller's pooling rule.
pub mod network_rtt;

/// Public platform hub location, without admission or endpoint credentials.
pub mod hub_locator;

/// SLURM environment → distributed topology mapping, used by `aiperf slurm run`
/// to derive controller/worker-group roles from `SLURM_*` variables. Sibling of
/// [`ModuloWorkerGroupPartition`], whose dense id space it targets.
pub mod slurm_topology;

/// A worker group's static slice of the deterministic trace-instance space.
///
/// Implementers MUST partition the `u64` instance-index space into `worker_group_count`
/// disjoint classes whose union is complete: for every `i`, exactly one
/// `worker_group_id in 0..worker_group_count` has `owns(i) == true`. Violating this silently drops
/// or double-issues trace instances, so the concrete impls validate their
/// parameters at construction.
pub trait WorkerGroupPartition {
    /// This worker group's zero-based identifier, in `0..worker_group_count`.
    fn worker_group_id(&self) -> u32;

    /// Total number of worker groups the workload budget is partitioned across (`>= 1`).
    fn worker_group_count(&self) -> u32;

    /// Whether this worker group owns — and therefore issues — the trace instance at
    /// `instance_index` (the instance's canonical index in the sampled space).
    fn owns(&self, instance_index: u64) -> bool;

    /// Derive this worker group's private child root for the named per-worker-group stream.
    ///
    /// Ownership-independent by construction: the derived seed depends only on
    /// `(base, identifier, worker_group_id)`, never on execution order or thread, so a
    /// worker group's selection/derivation stream is reproducible regardless of how many
    /// other worker groups exist or which thread runs it. Content identity is untouched —
    /// only per-worker-group selection streams key off the worker group.
    fn derive_worker_group_root(&self, base: RngRoot, identifier: &str) -> RngRoot;
}

/// Round-robin partition: worker group `k` owns every instance index `i` with
/// `i % worker_group_count == worker_group_id`.
///
/// The identity case `(0, 1)` ([`direct`](Self::direct)) owns the whole instance
/// space. Round-robin keeps each worker group's owned indices ascending, so
/// a worker group's `n`-th issued instance is exactly `n * worker_group_count + worker_group_id` — the
/// mapping the issuance authority uses to reconstruct a dense global dispatch
/// ordinal from a worker-group-local counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuloWorkerGroupPartition {
    worker_group_id: u32,
    worker_group_count: NonZeroU32,
}

/// The worker-group id that owns `index` under modulo placement.
///
/// `worker_group_count` is `NonZeroU32` so this can never divide by zero.
pub fn modulo_owner(index: u64, worker_group_count: NonZeroU32) -> u32 {
    (index % u64::from(worker_group_count.get())) as u32
}

/// The number of dispatch-stream positions in `[0, total)` that worker group `k` owns under
/// round-robin ownership (`position % worker_group_count == worker_group_id`) — `ceil((total-k)/C)`.
/// A phase's per-worker-group slice is the difference of this over the phase's `[base,
/// base+len)` window; over a single phase (`base=0`) it is just each worker group's share,
/// summing to `total`.
///
/// Lives here (not the velo-gated controller) so the thread-per-core sharded
/// scheduled runtime (`aiperf_engine::phase::sharded_scheduled`) reuses the identical round-robin
/// share **without** the `distributed` feature — the two-level `(worker_group × thread)` partition
/// tiles only if both levels use this exact `ceil((total-k)/C)` share.
pub fn owned_positions(total: u64, worker_group_id: u32, worker_group_count: u32) -> u64 {
    let count = worker_group_count as u64;
    let k = worker_group_id as u64;
    if k >= total {
        return 0;
    }
    (total - k).div_ceil(count)
}

/// Partition an authored slot cap by modulo residue, preserving the existing
/// autonomous one-slot floor. The caller supplies a validated nonzero topology.
/// Summing these caps may exceed the authored cap when it is below the group count.
pub fn owned_slot_cap(cap: u32, worker_group_id: u32, worker_group_count: u32) -> u32 {
    owned_positions(u64::from(cap), worker_group_id, worker_group_count).max(1) as u32
}

/// Env var carrying this process's zero-based worker group id (set by the controller).
pub const WORKER_GROUP_ID_ENV: &str = "AIPERF_WORKER_GROUP_ID";
/// Env var carrying the total worker group count (set by the controller).
pub const WORKER_GROUP_COUNT_ENV: &str = "AIPERF_WORKER_GROUP_COUNT";
/// Env var carrying the per-phase global ordinal bases as JSON (`{name: base}`).
///
/// A worker group's issue counters restart each phase, so its issuer recovers each
/// turn's single-worker-group-equivalent absolute slot from its phase-local slot by
/// adding the phase's run-global base. This name is the single owner of the wire
/// literal: the launcher writes it on the child `Command` and the kernel's
/// `controller_phase_ordinal_bases_by_name` reads it. It lives here, beside the
/// partition env names, so a writer and a reader cannot each declare their own copy
/// and silently drift apart — a drift would make the reader return an empty map and
/// stamp phase-local slots, colliding the next phase's ordinals with the previous
/// phase's at merge time.
pub const WORKER_GROUP_PHASE_ORDINAL_BASES_ENV: &str = "AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES";
/// Env var carrying controller-resolved tokenizer paths
/// (`{"name": "/resolved/path", ...}`) to same-host worker groups, so a child
/// skips every Hub round-trip and loads the tokenizer directly from the passed
/// path. The launcher writes it and the tokenizer resolver reads it; this is
/// the single owner of the wire literal.
pub const RESOLVED_TOKENIZERS_ENV: &str = "AIPERF_RESOLVED_TOKENIZERS";
/// Env var carrying the controller's oracle `name_or_path` decision for each
/// name in [`RESOLVED_TOKENIZERS_ENV`] (`{"name": "org/repo" | null, ...}`) to
/// same-host worker groups. A string is the Hub repository the controller
/// resolved online, so the worker group loads the controller's directory under
/// that id; `null` means the controller resolved offline, so the directory
/// loads under its own path. The controller decides once and every worker
/// group follows that decision, whatever its own offline environment, so all
/// processes select the same tokenizer class. A name with no entry carries no
/// decision. Cross-host worker groups receive the same map in the
/// authenticated tokenizer-ready signal. The launcher writes it and the
/// tokenizer resolver reads it.
pub const RESOLVED_TOKENIZER_NAME_OR_PATH_ENV: &str = "AIPERF_RESOLVED_TOKENIZER_NAME_OR_PATH";
/// Env var carrying the controller's canonical resolved repository for each
/// tokenizer name (`{"name": "org/repo", ...}`) to same-host worker groups.
/// Unlike `name_or_path`, this remains populated for an offline controller, so
/// prepared-artifact compatibility can bind repository identity independently
/// of the controller's online/offline class-selection decision.
pub const RESOLVED_TOKENIZER_REPOSITORY_ENV: &str = "AIPERF_RESOLVED_TOKENIZER_REPOSITORY";
/// Env var carrying per-phase sampler draw bases as JSON (`{name: base}`).
/// Kept separate from record ordinals so mixed session/request stops can
/// advance the sampler by the first bound without changing record numbering.
pub const WORKER_GROUP_PHASE_DRAW_BASES_ENV: &str = "AIPERF_WORKER_GROUP_PHASE_DRAW_BASES";

static CONTROLLER_PHASE_DRAW_BASES: std::sync::OnceLock<std::collections::BTreeMap<String, u64>> =
    std::sync::OnceLock::new();

/// Install the controller's sampler draw bases independently of record ordinals.
pub fn install_controller_phase_draw_bases(by_name: std::collections::BTreeMap<String, u64>) {
    let _ = CONTROLLER_PHASE_DRAW_BASES.set(by_name);
}

/// Parse controller-provisioned phase bases JSON into authored-phase-name → base.
///
/// Every authored name is retained. Unparseable JSON yields an empty map rather
/// than failing a run.
pub fn parse_phase_ordinal_bases(raw: &str) -> std::collections::BTreeMap<String, u64> {
    serde_json::from_str(raw).unwrap_or_default()
}

/// Controller-authored draw bases, falling back to the launcher's dedicated env
/// carrier. Malformed or absent input yields an empty map and local computation.
pub fn controller_phase_draw_bases_by_name() -> std::collections::BTreeMap<String, u64> {
    if let Some(bases) = CONTROLLER_PHASE_DRAW_BASES.get() {
        return bases.clone();
    }
    let Some(raw) = crate::env::read_raw_os(WORKER_GROUP_PHASE_DRAW_BASES_ENV) else {
        return std::collections::BTreeMap::new();
    };
    parse_phase_ordinal_bases(&raw.to_string_lossy())
}

/// Draw bases for sampler consumers, keyed by authored phase name.
pub fn phase_draw_bases_from_env() -> HashMap<String, usize> {
    controller_phase_draw_bases_by_name()
        .into_iter()
        .map(|(name, base)| (name, base as usize))
        .collect()
}

impl ModuloWorkerGroupPartition {
    /// The identity partition: one worker group `(0, 1)` owning the entire instance space.
    ///
    /// `const` so it can seed the default single-process runtime with no fallible
    /// construction on the hot bootstrap path.
    pub const fn direct() -> Self {
        Self {
            worker_group_id: 0,
            worker_group_count: NonZeroU32::MIN,
        }
    }

    /// Reads this process's worker group partition from [`WORKER_GROUP_ID_ENV`] / [`WORKER_GROUP_COUNT_ENV`],
    /// or `None` when the process is not a worker group. This is how the ordinary execute
    /// path selects the autonomous issuer and the per-worker-group sampler without a new
    /// wire field; absent the vars the single-process path is byte-unchanged.
    pub fn from_env() -> Option<Self> {
        let worker_group_id = std::env::var(WORKER_GROUP_ID_ENV).ok()?.parse().ok()?;
        let worker_group_count = std::env::var(WORKER_GROUP_COUNT_ENV).ok()?.parse().ok()?;
        Self::new(worker_group_id, worker_group_count).ok()
    }

    /// Construct a validated round-robin partition.
    ///
    /// Fails when `worker_group_count == 0` (no owner for any index) or
    /// `worker_group_id >= worker_group_count` (this worker group would own nothing while some index is
    /// double-counted), so a live partition can never silently drop or double-own
    /// trace instances.
    pub fn new(
        worker_group_id: u32,
        worker_group_count: u32,
    ) -> Result<Self, WorkerGroupPartitionError> {
        let worker_group_count = NonZeroU32::new(worker_group_count)
            .ok_or(WorkerGroupPartitionError::ZeroWorkerGroups)?;
        if worker_group_id >= worker_group_count.get() {
            return Err(WorkerGroupPartitionError::IdOutOfRange {
                worker_group_id,
                worker_group_count: worker_group_count.get(),
            });
        }
        Ok(Self {
            worker_group_id,
            worker_group_count,
        })
    }
}

impl Default for ModuloWorkerGroupPartition {
    /// The identity `(0, 1)` partition — the single-process worker group of one.
    fn default() -> Self {
        Self::direct()
    }
}

impl WorkerGroupPartition for ModuloWorkerGroupPartition {
    fn worker_group_id(&self) -> u32 {
        self.worker_group_id
    }

    fn worker_group_count(&self) -> u32 {
        self.worker_group_count.get()
    }

    fn owns(&self, instance_index: u64) -> bool {
        modulo_owner(instance_index, self.worker_group_count) == self.worker_group_id
    }

    fn derive_worker_group_root(&self, base: RngRoot, identifier: &str) -> RngRoot {
        // `derive_indexed_root` already frames indexed splits as "adding another
        // worker cannot perturb any existing worker's sequence" — exactly the
        // per-worker-group primitive. Seedless roots stay seedless.
        base.derive_indexed_root(identifier, self.worker_group_id as u64)
    }
}

/// Error constructing a [`ModuloWorkerGroupPartition`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WorkerGroupPartitionError {
    /// `worker_group_count` was zero — no worker group could own any instance.
    #[error("worker_group_count must be at least 1, got 0")]
    ZeroWorkerGroups,
    /// `worker_group_id` was not strictly less than `worker_group_count`.
    #[error(
        "worker_group_id {worker_group_id} is out of range for worker_group_count {worker_group_count} (must be < worker_group_count)"
    )]
    IdOutOfRange {
        /// The out-of-range worker group identifier.
        worker_group_id: u32,
        /// The worker group count it was checked against.
        worker_group_count: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_bases_keep_every_authored_phase_name() {
        let bases = parse_phase_ordinal_bases(
            r#"{"warmup":0,"profiling":8,"recovery":208,"profiling_a":0,"profiling_b":8}"#,
        );
        assert_eq!(bases.get("warmup"), Some(&0));
        assert_eq!(bases.get("profiling"), Some(&8));
        assert_eq!(bases.get("recovery"), Some(&208));
        assert_eq!(bases.get("profiling_a"), Some(&0));
        assert_eq!(bases.get("profiling_b"), Some(&8));
        assert_eq!(bases.len(), 5);
    }

    #[test]
    fn owned_positions_sum_to_total_and_tile() {
        for total in [1_u64, 7, 100, 500, 501] {
            for count in 1..=8u32 {
                let sum: u64 = (0..count).map(|k| owned_positions(total, k, count)).sum();
                assert_eq!(sum, total, "total {total} count {count}");
            }
        }
    }

    #[test]
    fn direct_partition_owns_every_instance() {
        let partition = ModuloWorkerGroupPartition::direct();
        assert_eq!(partition.worker_group_id(), 0);
        assert_eq!(partition.worker_group_count(), 1);
        for i in 0..1000 {
            assert!(
                partition.owns(i),
                "identity partition must own instance {i}"
            );
        }
    }

    #[test]
    fn new_rejects_zero_worker_groups_and_out_of_range_id() {
        assert_eq!(
            ModuloWorkerGroupPartition::new(0, 0),
            Err(WorkerGroupPartitionError::ZeroWorkerGroups)
        );
        assert_eq!(
            ModuloWorkerGroupPartition::new(3, 3),
            Err(WorkerGroupPartitionError::IdOutOfRange {
                worker_group_id: 3,
                worker_group_count: 3,
            })
        );
        assert!(ModuloWorkerGroupPartition::new(2, 3).is_ok());
    }

    #[test]
    fn ownership_is_disjoint_and_complete_across_worker_groups() {
        // For any worker_group_count, every instance index is owned by exactly one worker group.
        for worker_group_count in 1..=8u32 {
            let worker_groups: Vec<_> = (0..worker_group_count)
                .map(|id| ModuloWorkerGroupPartition::new(id, worker_group_count).unwrap())
                .collect();
            for instance in 0..2000u64 {
                let owners = worker_groups.iter().filter(|c| c.owns(instance)).count();
                assert_eq!(
                    owners, 1,
                    "instance {instance} must be owned by exactly one of {worker_group_count} worker groups"
                );
            }
        }
    }

    #[test]
    fn round_robin_owned_indices_reconstruct_instance_index() {
        // A worker group's n-th owned instance (ascending) is n*worker_group_count + worker_group_id — the
        // mapping the issuance authority relies on for the dense global ordinal.
        let worker_group_count = 4u32;
        for worker_group_id in 0..worker_group_count {
            let worker_group =
                ModuloWorkerGroupPartition::new(worker_group_id, worker_group_count).unwrap();
            let owned: Vec<u64> = (0..10_000u64).filter(|&i| worker_group.owns(i)).collect();
            for (n, &instance) in owned.iter().enumerate() {
                assert_eq!(
                    instance,
                    n as u64 * worker_group_count as u64 + worker_group_id as u64
                );
            }
        }
    }

    /// `from_env` reads the current `AIPERF_WORKER_GROUP_ID`/`AIPERF_WORKER_GROUP_COUNT`.
    #[test]
    fn from_env_reads_worker_group_vars() {
        // SAFETY: single-threaded test body; every variable is restored before return.
        unsafe {
            let prior_id = std::env::var(WORKER_GROUP_ID_ENV).ok();
            let prior_count = std::env::var(WORKER_GROUP_COUNT_ENV).ok();
            std::env::remove_var(WORKER_GROUP_ID_ENV);
            std::env::remove_var(WORKER_GROUP_COUNT_ENV);

            // Neither env set: no identity.
            assert_eq!(
                ModuloWorkerGroupPartition::from_env(),
                None,
                "no env vars set → no identity"
            );

            // Both env vars set: expected partition.
            std::env::set_var(WORKER_GROUP_ID_ENV, "1");
            std::env::set_var(WORKER_GROUP_COUNT_ENV, "4");
            assert_eq!(
                ModuloWorkerGroupPartition::from_env(),
                Some(ModuloWorkerGroupPartition::new(1, 4).unwrap())
            );

            // Removing one env var → no identity.
            std::env::remove_var(WORKER_GROUP_ID_ENV);
            assert_eq!(
                ModuloWorkerGroupPartition::from_env(),
                None,
                "only count env set → no identity"
            );

            match prior_id {
                Some(value) => std::env::set_var(WORKER_GROUP_ID_ENV, value),
                None => std::env::remove_var(WORKER_GROUP_ID_ENV),
            }
            match prior_count {
                Some(value) => std::env::set_var(WORKER_GROUP_COUNT_ENV, value),
                None => std::env::remove_var(WORKER_GROUP_COUNT_ENV),
            }
        }
    }

    #[test]
    fn derive_worker_group_root_is_deterministic_distinct_and_ownership_independent() {
        let base = RngRoot::new(Some(42));
        let worker_group_count = 4u32;
        let roots: Vec<RngRoot> = (0..worker_group_count)
            .map(|id| {
                ModuloWorkerGroupPartition::new(id, worker_group_count)
                    .unwrap()
                    .derive_worker_group_root(base, "runner.arrival")
            })
            .collect();

        // Deterministic: same inputs → same derived root.
        let again = ModuloWorkerGroupPartition::new(1, worker_group_count)
            .unwrap()
            .derive_worker_group_root(base, "runner.arrival");
        assert_eq!(roots[1], again);

        // Distinct per worker group: no two worker groups share a selection stream.
        for i in 0..roots.len() {
            for j in (i + 1)..roots.len() {
                assert_ne!(roots[i], roots[j], "worker groups {i} and {j} share a root");
            }
        }

        // Seedless roots stay seedless (entropy semantics preserved).
        assert_eq!(
            ModuloWorkerGroupPartition::new(2, worker_group_count)
                .unwrap()
                .derive_worker_group_root(RngRoot::new(None), "runner.arrival"),
            RngRoot::new(None)
        );
    }
}
