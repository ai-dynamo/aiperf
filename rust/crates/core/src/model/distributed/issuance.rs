// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dense global dispatch-ordinal assignment.
//!
//! Every issued turn receives a **dense dispatch ordinal** — the record slot the
//! records-first re-ingest orders by, and the basis of worker-count-independent
//! byte parity. An
//! [`IssuanceAuthority`] maps a turn's dispatch indices to that ordinal.
//!
//! Within a phase a worker group's issue counters are phase-local (they restart at each
//! boundary); a position-addressed sampler instead continues the run-global draw frontier
//! across phases. The distributed ordinal is therefore its phase's
//! global base plus its phase-local slot — worker group `k`'s `m`-th turn of a phase whose
//! prior phases dispatched `base` turns is `base + m*count + k` — which equals the
//! absolute slot a single-worker-group run assigns that instance, so the merged report is
//! byte-identical. The single-process identity issuer keeps the cumulative flat slot.
//!
//! This is a single central assignment, never a shared atomic: a shared-atomic
//! self-issue interleaves nondeterministically and breaks run-to-run float
//! reproducibility.

use crate::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};

/// Assigns the dense global dispatch ordinal for each issued turn.
///
/// Object-safe so the runner holds `Rc<dyn IssuanceAuthority>`; the autonomous
/// issuer drops in behind this trait without touching the dispatch path. The
/// contract: over every worker group, `global_ordinal` must produce the dense `0..total`
/// absolute-slot space with no gap or collision, so the merged report re-ingests
/// cleanly in ordinal order.
pub trait IssuanceAuthority {
    /// Map a turn's dispatch indices to its record's dense absolute dispatch slot.
    ///
    /// `flat_local` is the worker group's cumulative dispatch index across all phases (`0, 1,
    /// 2, …` in issue order); `phase_ordinal_base` is the number of turns the run's
    /// prior phases dispatched globally (0 for the first phase); `within_phase_local`
    /// is the index within the current phase, reset at each phase boundary. The
    /// identity issuer uses `flat_local`; the distributed issuer uses
    /// `phase_ordinal_base + within_phase_local` because its issue counters are
    /// phase-local (see the module docs). `phase_index` identifies the executed
    /// configured phase even when two phases have the same static ordinal base.
    fn global_ordinal(
        &self,
        flat_local: usize,
        phase_ordinal_base: usize,
        within_phase_local: usize,
        phase_index: Option<usize>,
    ) -> usize;

    /// The turn's issue position within its configured phase across every
    /// worker group: the oracle's per-phase credit number, exported as
    /// `session_num` and restarting at zero for each phase; the record
    /// processor exports it as `credit_num`.
    ///
    /// `within_phase_local` is the issuing runtime's own per-phase credit id.
    /// `phase_index` is the configured phase identity, required for controller
    /// metadata lookup but unnecessary for a direct or residue-partitioned issuer.
    /// Controller-issued numbers must come from the actual dispatched credit;
    /// authored budgets and run-global ordinals cannot reconstruct them.
    fn phase_local_ordinal(&self, phase_index: Option<usize>, within_phase_local: usize) -> usize;

    /// The worker group partition this issuer serves (identity for the worker group of one).
    fn partition(&self) -> &dyn WorkerGroupPartition;
}

/// Identity issuer for a single-process worker group of one.
///
/// `global_ordinal == flat_local` preserves cumulative sequential dispatch order.
#[derive(Debug, Clone, Default)]
pub struct DirectIssuanceAuthority {
    partition: ModuloWorkerGroupPartition,
}

impl DirectIssuanceAuthority {
    /// Builds the identity `(0, 1)` issuer.
    pub fn new() -> Self {
        Self {
            partition: ModuloWorkerGroupPartition::direct(),
        }
    }
}

impl IssuanceAuthority for DirectIssuanceAuthority {
    fn global_ordinal(
        &self,
        flat_local: usize,
        _phase_ordinal_base: usize,
        _within_phase_local: usize,
        _phase_index: Option<usize>,
    ) -> usize {
        flat_local
    }

    /// The lone issuer's per-phase credit id is the phase position itself.
    fn phase_local_ordinal(&self, _phase_index: Option<usize>, within_phase_local: usize) -> usize {
        within_phase_local
    }

    fn partition(&self) -> &dyn WorkerGroupPartition {
        &self.partition
    }
}

/// Assigns global ordinals from a worker group's round-robin partition without a
/// coordinator hop.
///
/// A worker group's `m`-th turn *of a phase* is the absolute slot `phase_base + m *
/// worker_group_count + worker_group_id`, where `phase_base` is the turns dispatched by the run's
/// prior phases. For a [`ModuloWorkerGroupPartition`] — where worker group `k` draws its owned
/// instances of the phase in ascending order (a position-addressed sampler continues the
/// run-global frontier across phases) —
/// `m*worker_group_count + worker_group_id` is exactly the phase-local instance index, so within each
/// phase the union across worker groups is the dense `[phase_base, phase_base+phase_total)`
/// slot range and the whole run tiles `0..total`. A `worker_group_count == 1` partition
/// instead keeps the cumulative flat index, because the strided form assumes each
/// prior phase emitted exactly its reserved span. Under deterministic (sequential)
/// sampling, where per-phase dispatch order equals per-phase instance order, a merged
/// multi-worker-group report is byte-identical to the same run executed as one worker group.
#[derive(Debug, Clone)]
pub struct DistributedAutonomousIssuer {
    partition: ModuloWorkerGroupPartition,
}

impl DistributedAutonomousIssuer {
    /// Builds an autonomous issuer for a worker group's round-robin partition.
    pub fn new(partition: ModuloWorkerGroupPartition) -> Self {
        Self { partition }
    }
}

impl IssuanceAuthority for DistributedAutonomousIssuer {
    fn global_ordinal(
        &self,
        flat_local: usize,
        phase_ordinal_base: usize,
        within_phase_local: usize,
        _phase_index: Option<usize>,
    ) -> usize {
        // Single worker group: the run's own dispatch is already globally dense, so the flat
        // cumulative index IS the absolute slot. The strided `phase_base +
        // within_phase_local` form below assumes each prior phase emitted EXACTLY its
        // reserved `phase_ordinal_base` span — true for count/duration phases, but the
        // accelerated cache-warmup phase emits a runtime-determined number of pressure
        // records far exceeding its static prime reservation, which would overflow the
        // next phase's base and collide. The flat index is byte-identical to the strided
        // form whenever a prior phase emits exactly its reservation, so this only
        // changes (and fixes) the over-emitting case. Multi-worker-group tiling still needs the
        // strided form (each worker group owns a disjoint round-robin residue class).
        if self.partition.worker_group_count() == 1 {
            return flat_local;
        }
        phase_ordinal_base
            + within_phase_local * self.partition.worker_group_count() as usize
            + self.partition.worker_group_id() as usize
    }

    /// The strided phase slot without any base, so a prior phase that issued
    /// more or fewer turns than its budget cannot shift this phase's numbers.
    fn phase_local_ordinal(&self, _phase_index: Option<usize>, within_phase_local: usize) -> usize {
        let count = self.partition.worker_group_count() as usize;
        within_phase_local * count + self.partition.worker_group_id() as usize
    }

    fn partition(&self) -> &dyn WorkerGroupPartition {
        &self.partition
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_issuer_is_the_cumulative_slot_over_the_worker_group_of_one() {
        let issuer = DirectIssuanceAuthority::new();
        assert_eq!(issuer.partition().worker_group_id(), 0);
        assert_eq!(issuer.partition().worker_group_count(), 1);
        // Direct uses the cumulative flat index and ignores the base + phase-local one.
        for flat in 0..1000 {
            assert_eq!(issuer.global_ordinal(flat, 7, 999 - flat, None), flat);
        }
    }

    #[test]
    fn phase_local_ordinals_ignore_prior_phase_frontiers() {
        // A phase's position never depends on what earlier phases issued.
        let direct = DirectIssuanceAuthority::new();
        for within in 0..50 {
            assert_eq!(direct.phase_local_ordinal(None, within), within);
        }
        let lone = DistributedAutonomousIssuer::new(ModuloWorkerGroupPartition::direct());
        assert_eq!(lone.phase_local_ordinal(None, 3), 3);
        let mut slots: Vec<usize> = (0..3u32)
            .flat_map(|id| {
                let issuer = DistributedAutonomousIssuer::new(
                    ModuloWorkerGroupPartition::new(id, 3).unwrap(),
                );
                (0..4).map(move |within| issuer.phase_local_ordinal(None, within))
            })
            .collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..12).collect::<Vec<_>>());
    }

    #[test]
    fn direct_matches_a_distributed_issuer_over_one_worker_group_single_phase() {
        // Over one worker group and a single (base-0) phase, flat == within, so the identity
        // issuer and the distributed issuer agree — the property that keeps the worker group of
        // one byte-unchanged.
        let direct = DirectIssuanceAuthority::new();
        let distributed = DistributedAutonomousIssuer::new(ModuloWorkerGroupPartition::direct());
        for i in 0..500 {
            assert_eq!(
                direct.global_ordinal(i, 0, i, None),
                distributed.global_ordinal(i, 0, i, None)
            );
        }
    }

    #[test]
    fn distributed_issuers_tile_the_dense_ordinal_space_across_phase_bases() {
        // Two phases stacked by their global bases (warmup [0, W), profiling [W,
        // W+P)): within each phase the union over worker groups of the phase-local turns tiles
        // [base, base+phase_total), so the whole run tiles 0..total with no gap or
        // collision — the invariant the cumulative merge relies on. (flat is ignored.)
        for worker_group_count in 1..=8u32 {
            let issuers: Vec<_> = (0..worker_group_count)
                .map(|id| {
                    DistributedAutonomousIssuer::new(
                        ModuloWorkerGroupPartition::new(id, worker_group_count).unwrap(),
                    )
                })
                .collect();
            let warmup_per_worker_group = 7usize;
            let profiling_per_worker_group = 250usize;
            let warmup_total = worker_group_count as usize * warmup_per_worker_group;
            let mut ordinals: Vec<usize> = Vec::new();
            // `flat` is the run's cumulative dispatch index; the multi-worker-group strided form
            // ignores it, the single-worker-group form uses it. Feed the true running index so
            // the single-worker-group (worker_group_count == 1) case tiles densely off the flat ordinal.
            let mut flat = 0usize;
            for issuer in &issuers {
                for within in 0..warmup_per_worker_group {
                    ordinals.push(issuer.global_ordinal(flat, 0, within, None));
                    flat += 1;
                }
                for within in 0..profiling_per_worker_group {
                    ordinals.push(issuer.global_ordinal(flat, warmup_total, within, None));
                    flat += 1;
                }
            }
            ordinals.sort_unstable();
            let total = warmup_total + worker_group_count as usize * profiling_per_worker_group;
            assert_eq!(ordinals.len(), total);
            for (expected, actual) in ordinals.iter().copied().enumerate() {
                assert_eq!(
                    actual, expected,
                    "worker_group_count {worker_group_count} left a gap/collision"
                );
            }
        }
    }

    #[test]
    fn single_worker_group_uses_flat_ordinal_so_an_over_emitting_warmup_never_collides() {
        // The accelerated cache-warmup path: the WARMUP phase reserves a
        // small static prime span (here `warmup_reservation = 8`) but actually emits far
        // more pressure records (`warmup_actual = 722`). The strided `phase_base +
        // within` form would place profiling records at `8 + within`, colliding with the
        // warmup records already at `8..722`. The single-worker-group issuer instead uses the
        // flat cumulative dispatch index, so every record lands at a unique dense slot.
        let issuer = DistributedAutonomousIssuer::new(ModuloWorkerGroupPartition::direct());
        let warmup_reservation = 8usize;
        let warmup_actual = 722usize;
        let profiling = 214usize;
        let mut slots = Vec::new();
        let mut flat = 0usize;
        for within in 0..warmup_actual {
            slots.push(issuer.global_ordinal(flat, 0, within, None));
            flat += 1;
        }
        for within in 0..profiling {
            slots.push(issuer.global_ordinal(flat, warmup_reservation, within, None));
            flat += 1;
        }
        // Dense, unique, no collision: exactly `0..warmup_actual + profiling`.
        let mut sorted = slots.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..warmup_actual + profiling).collect::<Vec<_>>());
    }

    #[test]
    fn distributed_ordinal_is_the_phase_base_plus_instance_index_for_round_robin() {
        // Worker group k's j-th owned instance of a phase (ascending) is j*count + k; the
        // issuer's ordinal must equal base + that index so the merged report lands
        // each record at its single-worker-group absolute slot.
        let worker_group_count = 4u32;
        let base = 41usize;
        for worker_group_id in 0..worker_group_count {
            let partition =
                ModuloWorkerGroupPartition::new(worker_group_id, worker_group_count).unwrap();
            let issuer = DistributedAutonomousIssuer::new(partition);
            let owned: Vec<u64> = (0..10_000u64).filter(|&i| partition.owns(i)).collect();
            for (within, &instance) in owned.iter().enumerate() {
                assert_eq!(
                    issuer.global_ordinal(0, base, within, None) as u64,
                    base as u64 + instance
                );
            }
        }
    }
}
