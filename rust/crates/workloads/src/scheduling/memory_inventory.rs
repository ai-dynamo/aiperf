// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared retained-memory census publication seam for the runtime engines.
//!
//! One census bundles a root retained footprint with one worker-scope
//! footprint per answering worker — each produced by a single-threaded
//! traversal on its own reactor, never summed across scopes and never merged
//! across processes. Engines publish at bounded points — admission and final;
//! the graph engine also publishes on demand when the control command
//! triggers it (other engines reject the command as unavailable until they
//! wire a drain). Publication is best-effort diagnostics and must never fail
//! the run.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aiperf_core::host_probe::memory_footprint::MemoryFootprint;
use aiperf_core::protocol::runner_v2::event::{
    MemoryInventoryClassV2, MemoryInventoryCoverageV2, MemoryInventoryPointV2,
};

/// Shared on-demand census request cell: the control authority (on the
/// control-reader thread) sets it; the engine's coordinator reactor observes
/// and clears it at phase observation points. A census is never started from
/// the control thread itself.
///
/// The cell is created unarmed and the engine arms it exactly when a census
/// observer is installed; the authority rejects requests on an unarmed cell
/// as unavailable, so a command is never accepted without a consumer.
#[derive(Debug, Default)]
pub struct MemoryCensusTrigger {
    requested: AtomicBool,
    armed: AtomicBool,
}

impl MemoryCensusTrigger {
    /// Arm the cell: a census observer exists from this point. Called by the
    /// engine's phase runtime when it installs the on-demand observer.
    pub fn arm(&self) {
        self.armed.store(true, Ordering::SeqCst);
    }

    /// Whether a census observer has been installed.
    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::SeqCst)
    }

    /// Request one on-demand census. `false` when one is already pending —
    /// requests never queue or coalesce into multiple censuses.
    pub fn request(&self) -> bool {
        !self.requested.swap(true, Ordering::SeqCst)
    }

    /// Whether a census request is currently pending. Test-only: production
    /// paths use `take` at the observation point.
    #[cfg(any(test, feature = "test-util"))]
    pub fn is_pending(&self) -> bool {
        self.requested.load(Ordering::SeqCst)
    }

    /// Take a pending request, if any. Called on the engine's coordinator
    /// reactor before starting the census.
    pub fn take(&self) -> bool {
        self.requested.swap(false, Ordering::SeqCst)
    }
}

/// One worker's worker-scope retained-structure census result.
///
/// The footprint was produced by a single-threaded traversal on the worker's
/// own reactor; entries from different workers are independent scopes and
/// must never be summed (shared, root-owned structures are labelled, not
/// double-counted). This type is engine-neutral: the graph placement census
/// converts its entries at the census boundary, and other engines construct
/// it directly.
#[derive(Debug)]
pub struct MemoryWorkerCensusEntry {
    /// Stable worker identity (`worker_{index}`, matching the protocol-v2
    /// `WorkerStatusEntryV2::worker_id` convention).
    pub worker_id: String,
    /// The finished worker-scope footprint, or a bounded reason the worker
    /// could not answer (unavailable, or the census clock budget elapsed).
    pub result: Result<MemoryFootprint, String>,
}

/// One retained-memory census handed to the publication bridge: the root
/// census plus one worker-scope footprint per placement worker.
///
/// Each scope's footprint comes from its own single-threaded traversal;
/// scopes are independent and must never be summed into a cross-scope total.
/// Fields are crate-visible: producers inside this crate construct the census,
/// consumers outside it only receive it through [`MemoryInventorySink`].
pub struct MemoryInventoryCensus {
    /// Root retained census over the admitted input (plans, arenas, and the
    /// shared segment store, accounted once).
    pub root: MemoryFootprint,
    /// One entry per placement worker, in phase-then-worker order; a worker
    /// that could not answer carries its own bounded reason.
    pub workers: Vec<MemoryWorkerCensusEntry>,
    /// Which retention classes and workers this publication actually covered.
    pub coverage: MemoryInventoryCoverageV2,
}

/// Sink for the runtime's retained-memory census publications.
///
/// Production publishes through the protocol-v2 event stream; a run without
/// a live event channel passes `None` and no census is taken. Publication is
/// best-effort diagnostics and must never fail the benchmark.
pub trait MemoryInventorySink {
    /// Publish one census at the given point.
    fn publish(&self, point: MemoryInventoryPointV2, census: MemoryInventoryCensus);
}

/// The census publication pair handed to a phase runtime: the sink plus the
/// optional on-demand request cell shared with the control authority.
///
/// `None` at the call site means no publication at all; a bundled sink with
/// `on_demand: None` publishes the admission/final censuses only.
pub struct MemoryInventoryPublication {
    /// Census publications are written here (event stream + artifact).
    pub sink: Rc<dyn MemoryInventorySink>,
    /// Shared on-demand census request cell, when the control channel is
    /// wired. A run without it simply never censuses on demand.
    pub on_demand: Option<Arc<MemoryCensusTrigger>>,
}

/// Build the coverage block for one census publication from its worker
/// entries and the calling engine's own class claims. Each engine names
/// exactly the retention classes it censused; this helper never invents
/// them. Worker-local state is claimed present only when at least one worker
/// actually answered; with zero observed workers the class is listed absent
/// rather than implied by an empty scope set.
pub fn memory_inventory_coverage(
    workers: &[MemoryWorkerCensusEntry],
    mut classes_present: Vec<MemoryInventoryClassV2>,
    mut classes_absent: Vec<MemoryInventoryClassV2>,
) -> MemoryInventoryCoverageV2 {
    let workers_observed = workers.iter().filter(|entry| entry.result.is_ok()).count();
    let workers_unavailable = workers
        .iter()
        .filter(|entry| entry.result.is_err())
        .map(|entry| entry.worker_id.clone())
        .collect();
    if workers_observed > 0 {
        classes_present.push(MemoryInventoryClassV2::WorkerStatics);
    } else {
        classes_absent.push(MemoryInventoryClassV2::WorkerStatics);
    }
    MemoryInventoryCoverageV2 {
        classes_present,
        classes_absent,
        workers_expected: u32::try_from(workers.len()).unwrap_or(u32::MAX),
        workers_observed: u32::try_from(workers_observed).unwrap_or(u32::MAX),
        workers_unavailable,
        residency_note: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::host_probe::memory_footprint::MemoryTracker;

    fn census_entry(worker_id: &str, answered: bool) -> MemoryWorkerCensusEntry {
        MemoryWorkerCensusEntry {
            worker_id: worker_id.to_owned(),
            result: if answered {
                Ok(MemoryTracker::default().finish())
            } else {
                Err("unavailable for test".to_owned())
            },
        }
    }

    #[test]
    fn memory_inventory_coverage_claims_worker_statics_only_when_observed() {
        let zero = memory_inventory_coverage(
            &[census_entry("worker_0", false)],
            vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
            ],
            vec![
                MemoryInventoryClassV2::ActiveSinks,
                MemoryInventoryClassV2::Pins,
            ],
        );
        assert!(
            zero.classes_absent
                .contains(&MemoryInventoryClassV2::WorkerStatics)
        );
        assert!(
            !zero
                .classes_present
                .contains(&MemoryInventoryClassV2::WorkerStatics)
        );
        assert_eq!(zero.workers_expected, 1);
        assert_eq!(zero.workers_observed, 0);
        assert_eq!(zero.workers_unavailable, ["worker_0".to_owned()]);

        let mixed = memory_inventory_coverage(
            &[
                census_entry("worker_0", true),
                census_entry("worker_1", false),
            ],
            vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
            ],
            vec![
                MemoryInventoryClassV2::ActiveSinks,
                MemoryInventoryClassV2::Pins,
            ],
        );
        assert!(
            mixed
                .classes_present
                .contains(&MemoryInventoryClassV2::WorkerStatics)
        );
        assert_eq!(mixed.workers_observed, 1);
        assert_eq!(mixed.workers_unavailable, ["worker_1".to_owned()]);

        let all = memory_inventory_coverage(
            &[
                census_entry("worker_0", true),
                census_entry("worker_1", true),
            ],
            vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
            ],
            vec![
                MemoryInventoryClassV2::ActiveSinks,
                MemoryInventoryClassV2::Pins,
            ],
        );
        assert!(
            all.classes_present
                .contains(&MemoryInventoryClassV2::WorkerStatics)
        );
        assert_eq!(all.workers_observed, 2);
        assert!(all.workers_unavailable.is_empty());
    }

    #[test]
    fn memory_inventory_coverage_never_invents_an_engines_class_claims() {
        // A non-graph engine (e.g. the linear path with no plans/store census)
        // passes its own lists: nothing is claimed beyond them, and zero
        // observed workers lists worker state absent rather than present.
        let linear =
            memory_inventory_coverage(&[], Vec::new(), vec![MemoryInventoryClassV2::ActiveSinks]);
        assert!(linear.classes_present.is_empty());
        assert!(
            linear
                .classes_absent
                .contains(&MemoryInventoryClassV2::ActiveSinks)
        );
        assert!(
            linear
                .classes_absent
                .contains(&MemoryInventoryClassV2::WorkerStatics)
        );
        assert_eq!(linear.workers_expected, 0);
        assert_eq!(linear.workers_observed, 0);
        assert!(linear.workers_unavailable.is_empty());
    }
}
