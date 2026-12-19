// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation-baseline probes for the centralized least-loaded sticky router
//! hot path.
//!
//! These measure [`CentralizedRouterAdapter`] *plus* `aiperf-routing`
//! underneath it. `aiperf-routing` measures itself in isolation, with its
//! own counting allocator, in its own `allocation_probe` test;
//! whatever these probes report above those figures is this adapter's own
//! translation cost and nothing else.
//!
//! **`aiperf-routing`'s routing hot path costs one allocation per
//! route+settle cycle, flat in the worker count**, proven in isolation by
//! its own `allocation_probe` test. Its identities wrap
//! `Arc<str>`, so every clone on the routing path is a refcount bump; what
//! remains is the load-bucket index moving a worker between buckets on
//! dispatch and back on settlement. That index is deliberate: it is what
//! keeps least-loaded selection off an `O(W)` scan of the worker
//! population, which matters more than the allocation it costs.
//!
//! What these adapter-level probes measure on top of that is
//! [`CentralizedRouterAdapter::route`]'s own boundary cost:
//! `CorrelationId::from(correlation)` converts the caller's borrowed `&str`
//! into an owned identity, which allocates once per call regardless of
//! whether the session is new or already sticky-bound -- the routing
//! layer underneath does not distinguish the two. That is why a new-session
//! cycle here does not cost more than a warm one: both pay exactly the
//! adapter's one unavoidable owning conversion plus the same one bucket
//! transition beneath it.

#![cfg(test)]

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::allocation_probe::AllocationSample;
use uuid::Uuid;

use crate::scheduling::centralized_router::{CentralizedRouterAdapter, CentralizedSettleOutcome};

/// Upper bound on allocations per warm sticky-hit `route` + `settle` cycle
/// through the adapter.
///
/// Exactly two, and both are named: `route`'s own
/// `CorrelationId::from(correlation)` conversion at the adapter boundary,
/// and the one load-bucket transition `aiperf-routing` performs
/// underneath (dispatch moves the worker up a bucket, settlement moves it
/// back). Neither scales with the worker count.
const MAX_ALLOCATIONS_PER_WARM_CYCLE: u64 = 2;

/// Upper bound on allocations per `settle` of an already-known worker.
///
/// `settle` clones the worker's `WorkerId` to hand `settle_credit` an owned
/// borrow target; that clone is a refcount bump, not a heap allocation, and
/// the `CreditId` fold and map removal never allocate. The true cost is
/// exactly zero -- there is no allocation source left to name a margin for.
const MAX_ALLOCATIONS_PER_SETTLE: u64 = 0;

/// A distinct, non-degenerate uuid for `n`.
///
/// `Uuid::from_bytes([n; 16])` would make both halves identical, which the
/// adapter's XOR fold collapses to `CreditId(0)` for every `n`.
fn uuid(n: u64) -> Uuid {
    let low = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    Uuid::from_u128(((n as u128) << 64) | low as u128)
}

fn report(path: &str, iterations: u64, sample: AllocationSample) {
    println!(
        "AIPERF_ALLOCATION_SAMPLE {}",
        serde_json::json!({
            "path": path,
            "iterations": iterations,
            "allocation_count": sample.allocation_count,
            "allocated_bytes": sample.allocated_bytes,
            "allocation_count_per_iteration":
                sample.allocation_count as f64 / iterations as f64,
            "allocated_bytes_per_iteration":
                sample.allocated_bytes as f64 / iterations as f64,
        })
    );
}

/// The steady-state centralized hot path: a multi-turn session whose sticky
/// binding is already warm, routed and settled repeatedly.
///
/// Every iteration takes `route_credit`'s sticky-hit fast path (no
/// least-loaded rescan, no sticky create/rebind, no eviction) and then
/// releases the reservation, so the router's containers neither grow nor
/// rehash across the measured interval -- what remains is exactly the fixed
/// per-decision cost.
#[test]
fn warm_sticky_hit_route_and_settle_allocation_baseline() {
    const ITERATIONS: u64 = 10_000;
    const SESSION: &str = "warm-session";

    let adapter = CentralizedRouterAdapter::new(4).expect("adapter construction");

    // Warm the sticky binding and let every container reach its steady
    // capacity before the probe starts.
    for n in 0..64u64 {
        let index = adapter
            .route(uuid(n), SESSION, false, false, None, false)
            .expect("warmup route");
        adapter.settle(index, uuid(n)).expect("warmup settle");
    }

    let probe = AllocationProbe::start();
    for n in 0..ITERATIONS {
        let credit = uuid(1_000_000 + n);
        let index = adapter
            .route(credit, SESSION, false, false, None, false)
            .expect("warm route");
        std::hint::black_box(index);
        std::hint::black_box(adapter.settle(index, credit).expect("warm settle"));
    }
    let sample = probe.finish();

    report(
        "centralized_warm_sticky_route_and_settle",
        ITERATIONS,
        sample,
    );

    assert!(
        sample.allocation_count <= ITERATIONS * MAX_ALLOCATIONS_PER_WARM_CYCLE,
        "warm sticky-hit routing regressed past its measured baseline of {MAX_ALLOCATIONS_PER_WARM_CYCLE} \
         allocations per route+settle cycle: saw {} over {ITERATIONS} cycles",
        sample.allocation_count,
    );
}

/// `settle` for a worker the adapter already knows, isolated from routing,
/// so the warm-cycle figure above can be attributed between the two halves.
///
/// Settling an already-settled credit exercises the identical code path
/// (worker lookup, `CreditId` fold, map removal trial) without needing a
/// fresh reservation per iteration, so the measured interval stays free of
/// container growth.
#[test]
fn repeated_settle_for_a_known_worker_allocation_baseline() {
    const ITERATIONS: u64 = 10_000;

    let adapter = CentralizedRouterAdapter::new(4).expect("adapter construction");
    let credit = uuid(7);
    let index = adapter
        .route(credit, "settle-session", true, false, None, false)
        .expect("route");
    assert_eq!(
        adapter.settle(index, credit).expect("first settle"),
        CentralizedSettleOutcome::Settled
    );

    let probe = AllocationProbe::start();
    for _ in 0..ITERATIONS {
        std::hint::black_box(adapter.settle(index, credit).expect("repeat settle"));
    }
    let sample = probe.finish();

    report("centralized_settle_known_worker", ITERATIONS, sample);

    assert_eq!(
        sample.allocation_count,
        ITERATIONS * MAX_ALLOCATIONS_PER_SETTLE,
        "settle regressed past its measured baseline of {MAX_ALLOCATIONS_PER_SETTLE} allocation \
         per call: saw {} over {ITERATIONS} calls",
        sample.allocation_count,
    );
}

/// The cold path: every iteration is a NEW session, so `route_credit` runs
/// least-loaded selection and sticky-entry creation instead of the sticky-hit
/// fast path.
///
/// `aiperf-routing`'s own `allocation_probe` test
/// bounds both paths *inside the crate* directly and proves both are flat in
/// the worker count, so no cold-versus-warm differential is reconstructed
/// here. The bound at this layer is the adapter's own: new-session selection
/// costs no more than a warm hit, because both pay exactly one
/// `CorrelationId::from` conversion and one bucket transition per call.
///
/// Each iteration is a complete two-turn session (an opening non-final turn
/// that binds a sticky root, then a closing final turn that evicts it),
/// mirroring `aiperf-routing`'s own probe: a session that never closes
/// would instead measure `sticky_roots`' amortized growth, a real but
/// different cost documented in the crate's own probe module, not the
/// adapter's per-call boundary cost this test isolates.
#[test]
fn new_session_selection_costs_no_more_than_a_warm_sticky_hit_at_the_adapter() {
    const ITERATIONS: u64 = 5_000;

    let cold = CentralizedRouterAdapter::new(4).expect("adapter construction");
    for n in 0..64u64 {
        let session = format!("cold-warmup-{n}");
        let index = cold
            .route(uuid(n * 2), &session, false, false, None, false)
            .expect("warmup opening route");
        cold.settle(index, uuid(n * 2))
            .expect("warmup opening settle");
        let index = cold
            .route(uuid(n * 2 + 1), &session, true, false, None, false)
            .expect("warmup closing route");
        cold.settle(index, uuid(n * 2 + 1))
            .expect("warmup closing settle");
    }
    let sessions: Vec<String> = (0..ITERATIONS).map(|n| format!("cold-{n}")).collect();
    let cold_probe = AllocationProbe::start();
    for (n, session) in sessions.iter().enumerate() {
        let n = n as u64;
        let opening = uuid(3_000_000 + n * 2);
        let index = cold
            .route(opening, session, false, false, None, false)
            .expect("cold opening route");
        cold.settle(index, opening).expect("cold opening settle");
        let closing = uuid(3_000_000 + n * 2 + 1);
        let index = cold
            .route(closing, session, true, false, None, false)
            .expect("cold closing route");
        cold.settle(index, closing).expect("cold closing settle");
    }
    let cold_sample = cold_probe.finish();

    report(
        "centralized_new_session_route_and_settle",
        ITERATIONS,
        cold_sample,
    );

    assert!(
        cold_sample.allocation_count <= ITERATIONS * MAX_ALLOCATIONS_PER_WARM_CYCLE * 2,
        "new-session selection regressed past twice the warm sticky-hit bound \
         (2x{MAX_ALLOCATIONS_PER_WARM_CYCLE}/cycle for the two turns each session costs): \
         saw {} over {ITERATIONS} cycles",
        cold_sample.allocation_count,
    );
}
