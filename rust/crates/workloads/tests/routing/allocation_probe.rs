// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complexity probes for `crate::routing`'s own routing paths, measured
//! through a counting allocator.
//!
//! These measure the module in isolation: no adapter translation, no
//! `aiperf-engine` composition, nothing but [`RouterState`] and
//! [`aiperf_workloads::routing::transitions`]. The equivalent probes in
//! `aiperf-engine` measure the adapter *plus* this module; whatever they
//! report above these numbers is the adapter's own cost.
//!
//! This suite is its own test binary and installs the crate's one counting
//! allocator module (`src/test_counting_allocator.rs`), which records every
//! allocation on the thread that is currently inside an [`AllocationProbe`]
//! interval. It is the same
//! technique and the same `AIPERF_ALLOCATION_SAMPLE` reporting convention
//! that `aiperf-engine`'s probes use.
//!
//! # What these assert, and why it is not "zero"
//!
//! A literally zero-allocation warm routing path is not the property worth
//! having here. It would mean deriving the minimum load from an `O(W)` scan
//! of every registered worker on every non-sticky route — categorically
//! worse than the Python `StickyCreditRouter` reference this crate is pinned
//! to, which is `O(1)` amortized. **Selection complexity that matches or
//! beats that reference is** the property, so a load change moves a worker
//! between buckets and that transition can allocate.
//!
//! What these probes pin instead is the shape of that cost:
//!
//! - It is **bounded per operation**, not per worker: at most one bucket
//!   materialization per load change, whatever the population.
//! - It is **flat in the total worker count**. That is the assertion with
//!   teeth. Any reimplementation that reaches across the whole worker
//!   population per route — the exact defect the index exists to prevent —
//!   shows up as a figure that moves when only the worker count moves.
//!   `state::tests::selection_candidate_set_does_not_grow_with_the_total_worker_count`
//!   proves the same property directly on the candidate set; this file
//!   proves it on observable allocator traffic.
//!
//! Allocation that remains beyond the bucket transitions is confined to
//! operations that change the *shape* of the router's state rather than its
//! values: registering or losing a worker, a container outgrowing the
//! capacity it has already reached, and constructing an identity from fresh
//! bytes at the caller's boundary.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::allocation_probe::AllocationSample;

use aiperf_workloads::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};
use aiperf_workloads::routing::state::RouterState;
use aiperf_workloads::routing::transitions::{self, RouteCredit, RouteOutcome};

#[path = "../../src/test_counting_allocator.rs"]
mod test_counting_allocator;

const WORKERS: usize = 4;

/// Worker counts the scaling probes compare against each other. Two orders
/// of magnitude apart, so a per-route cost that is linear in the population
/// cannot hide inside measurement noise — there is none; these are exact
/// counts, not timings.
const SCALING_WORKER_COUNTS: [usize; 3] = [4, 64, 512];

/// One bucket transition per load change, and a route+settle cycle performs
/// exactly two (up on dispatch, back down on settle). Only the transition
/// that has to materialize a bucket the index had pruned actually allocates,
/// which is the upward one.
const MAX_ALLOCATIONS_PER_ROUTE_AND_SETTLE: u64 = 1;

/// The one allowed allocation's measured size: `bucket_insert` materializing
/// a fresh `Vec<BucketEntry>` (`state.rs`) for the load level the reservation
/// moves into, sized for its first entry. A count-only bound would pass a
/// change that keeps the allocation count flat while growing what each
/// allocation actually holds (e.g. an oversized initial capacity) -- this
/// catches that.
const MAX_BYTES_PER_ROUTE_AND_SETTLE: u64 = 160;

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

fn state_with_workers(workers: usize) -> RouterState {
    let mut state = RouterState::new();
    for index in 0..workers {
        state
            .register_worker(WorkerId::from(format!("worker-{index:04}")), Tick(0))
            .expect("worker registration");
    }
    state
}

fn route_and_settle(state: &mut RouterState, credit: &RouteCredit, tick: u64) -> WorkerId {
    let RouteOutcome::Dispatched { worker } =
        transitions::route_credit(state, credit, Tick(tick)).expect("route")
    else {
        panic!("expected a dispatch");
    };
    transitions::settle_credit(state, &worker, credit.credit).expect("settle");
    worker
}

/// Measure `iterations` warm sticky-hit route+settle cycles against a router
/// holding `workers` registered workers.
///
/// The warmup both pins the session and lets every container reach the
/// capacity this traffic shape needs, so the measured interval reflects
/// steady-state cost rather than capacity acquisition.
fn warm_cycle_sample(workers: usize, iterations: u64) -> AllocationSample {
    let mut state = state_with_workers(workers);
    let turn = RouteCredit {
        is_spawn: false,
        credit: CreditId(1),
        x_correlation_id: CorrelationId::from("warm-session"),
        parent_correlation_id: None,
        is_final_turn: false,
        has_forks: false,
        no_request: false,
    };

    for tick in 0..64 {
        route_and_settle(&mut state, &turn, tick);
    }

    let probe = AllocationProbe::start();
    for tick in 64..(64 + iterations) {
        std::hint::black_box(route_and_settle(&mut state, &turn, tick));
    }
    probe.finish()
}

/// Measure `iterations` complete two-turn sessions (an opening non-final turn
/// that selects a worker and binds a sticky root, then a final turn that hits
/// the binding and evicts it) against `workers` registered workers.
///
/// Every iteration uses a correlation id the router has never seen, so each
/// opening turn runs least-loaded selection rather than the sticky-hit fast
/// path — the branch whose complexity this probe is about. The sticky map ends
/// each iteration exactly as it started, so the figure is per-session cost,
/// not unbounded growth. Correlation ids are built up front: constructing one
/// from fresh bytes allocates, but that happens at the caller's boundary.
///
/// The warmup runs at least one session per worker. Selection spreads
/// successive new sessions across the population, and a worker's
/// active-credit map claims its first capacity on the first credit it is
/// ever handed; a shorter warmup would leave that one-time per-worker cost
/// inside the measured interval and make the figure look like it scaled with
/// the population when it is really a fixed startup cost paid once.
fn new_session_sample(workers: usize, iterations: u64) -> AllocationSample {
    let warmup = (workers as u64).max(64);
    let mut state = state_with_workers(workers);
    let sessions: Vec<CorrelationId> = (0..(iterations + warmup))
        .map(|n| CorrelationId::from(format!("session-{n:08}")))
        .collect();

    let session_cycle = |state: &mut RouterState, session: &CorrelationId, tick: u64| {
        let opening = RouteCredit {
            is_spawn: false,
            credit: CreditId(tick * 2),
            x_correlation_id: session.clone(),
            parent_correlation_id: None,
            is_final_turn: false,
            has_forks: false,
            no_request: false,
        };
        route_and_settle(state, &opening, tick);
        let closing = RouteCredit {
            is_spawn: false,
            credit: CreditId(tick * 2 + 1),
            x_correlation_id: session.clone(),
            parent_correlation_id: None,
            is_final_turn: true,
            has_forks: false,
            no_request: false,
        };
        route_and_settle(state, &closing, tick);
    };

    for tick in 0..warmup {
        session_cycle(&mut state, &sessions[tick as usize], tick);
    }

    let probe = AllocationProbe::start();
    for tick in warmup..(warmup + iterations) {
        session_cycle(&mut state, &sessions[tick as usize], tick);
    }
    probe.finish()
}

/// The steady-state hot path: a session whose sticky binding is already warm,
/// routed and settled repeatedly.
///
/// Every iteration takes `route_credit`'s sticky-hit fast path (no
/// least-loaded selection, no sticky create/rebind, no eviction) and then
/// releases the reservation, so no container grows across the measured
/// interval. What is left is the load accounting itself: the two bucket
/// transitions the reservation and its release perform.
#[test]
fn warm_sticky_hit_route_and_settle_costs_only_its_bucket_transitions() {
    const ITERATIONS: u64 = 10_000;

    let sample = warm_cycle_sample(WORKERS, ITERATIONS);
    report(
        "router_core_warm_sticky_route_and_settle",
        ITERATIONS,
        sample,
    );

    assert!(
        sample.allocation_count <= ITERATIONS * MAX_ALLOCATIONS_PER_ROUTE_AND_SETTLE,
        "the warm sticky-hit route+settle cycle regressed past its measured baseline of \
         {MAX_ALLOCATIONS_PER_ROUTE_AND_SETTLE} allocation per cycle: saw {} over {ITERATIONS} \
         cycles",
        sample.allocation_count,
    );
    assert!(
        sample.allocated_bytes <= ITERATIONS * MAX_BYTES_PER_ROUTE_AND_SETTLE,
        "the warm sticky-hit route+settle cycle's one permitted allocation grew past its \
         measured baseline of {MAX_BYTES_PER_ROUTE_AND_SETTLE} bytes per cycle: saw {} bytes \
         over {ITERATIONS} cycles -- an allocation-count bound alone would miss a change that \
         keeps the count flat while growing what each allocation holds",
        sample.allocated_bytes,
    );
}

/// `settle_credit` in isolation, so the warm-cycle figure above can be
/// attributed between its two halves.
///
/// Settling an already-settled credit exercises the identical lookup path
/// (slot lookup, map removal trial, cancellation-flag clear) without
/// needing a fresh reservation per iteration. It finds nothing to remove, so
/// it performs no bucket transition either — which is also the proof that a
/// duplicate return cannot drive the index below the load the slot reports.
#[test]
fn repeated_settle_for_a_known_worker_allocates_nothing() {
    const ITERATIONS: u64 = 10_000;

    let mut state = state_with_workers(WORKERS);
    let turn = RouteCredit {
        is_spawn: false,
        credit: CreditId(7),
        x_correlation_id: CorrelationId::from("settle-session"),
        parent_correlation_id: None,
        is_final_turn: true,
        has_forks: false,
        no_request: false,
    };
    let worker = route_and_settle(&mut state, &turn, 0);

    let probe = AllocationProbe::start();
    for _ in 0..ITERATIONS {
        std::hint::black_box(
            transitions::settle_credit(&mut state, &worker, turn.credit).expect("repeat settle"),
        );
    }
    let sample = probe.finish();

    report("router_core_settle_known_worker", ITERATIONS, sample);

    assert_eq!(
        sample,
        AllocationSample {
            allocation_count: 0,
            allocated_bytes: 0,
        },
        "a duplicate settle removes nothing and so must move nothing between buckets",
    );
}

/// The new-session path: every iteration is a correlation id the router has
/// never seen, so `route_credit` runs least-loaded selection instead of the
/// sticky-hit fast path.
#[test]
fn new_session_selection_and_sticky_lifecycle_allocation_baseline() {
    const ITERATIONS: u64 = 5_000;

    let sample = new_session_sample(WORKERS, ITERATIONS);
    report(
        "router_core_new_session_route_and_settle",
        ITERATIONS,
        sample,
    );

    // Two route+settle cycles per session (the opening turn and the closing
    // one), each allowed its single bucket materialization.
    assert!(
        sample.allocation_count <= ITERATIONS * MAX_ALLOCATIONS_PER_ROUTE_AND_SETTLE * 2,
        "new-session selection regressed past twice the per-cycle baseline (2 x \
         {MAX_ALLOCATIONS_PER_ROUTE_AND_SETTLE} for the two turns each session costs): saw {} \
         over {ITERATIONS} sessions",
        sample.allocation_count,
    );
    assert!(
        sample.allocated_bytes <= ITERATIONS * MAX_BYTES_PER_ROUTE_AND_SETTLE * 2,
        "new-session selection's two permitted allocations grew past twice the per-cycle byte \
         baseline (2 x {MAX_BYTES_PER_ROUTE_AND_SETTLE} bytes for the two turns each session \
         costs): saw {} bytes over {ITERATIONS} sessions",
        sample.allocated_bytes,
    );
}

/// **The assertion this probe exists for.** Routing cost must be a function of
/// the minimum-load bucket, never of the worker population.
///
/// Both branches are measured at 4, 64, and 512 workers with everything else
/// held identical, and every figure must come out the same. A
/// reimplementation that walks the whole worker population per route — the
/// `O(W)` scan the bucket index prevents — cannot hold that line: it either
/// allocates per population (caught directly) or, if it scans without
/// allocating, fails the companion structural proof in
/// `state::tests::selection_candidate_set_does_not_grow_with_the_total_worker_count`.
///
/// The new-session arm is the load-bearing one: it is the branch that
/// actually runs `select_least_loaded`. The warm arm is included because a
/// sticky hit must stay independent of the population too, and because an
/// index that copied a bucket per transition would show up here first.
#[test]
fn routing_cost_is_flat_in_the_total_worker_count() {
    const ITERATIONS: u64 = 2_000;

    let warm: Vec<(usize, AllocationSample)> = SCALING_WORKER_COUNTS
        .into_iter()
        .map(|workers| (workers, warm_cycle_sample(workers, ITERATIONS)))
        .collect();
    let new_session: Vec<(usize, AllocationSample)> = SCALING_WORKER_COUNTS
        .into_iter()
        .map(|workers| (workers, new_session_sample(workers, ITERATIONS)))
        .collect();

    for (workers, sample) in &warm {
        report(
            &format!("router_core_warm_sticky_route_and_settle_workers_{workers}"),
            ITERATIONS,
            *sample,
        );
    }
    for (workers, sample) in &new_session {
        report(
            &format!("router_core_new_session_route_and_settle_workers_{workers}"),
            ITERATIONS,
            *sample,
        );
    }

    let baseline = warm[0].1;
    for (workers, sample) in &warm {
        assert_eq!(
            *sample, baseline,
            "the warm sticky-hit path must cost the same at {workers} workers as at {} — a \
             figure that moves with the population means routing is reaching across it",
            warm[0].0,
        );
    }

    let baseline = new_session[0].1;
    for (workers, sample) in &new_session {
        assert_eq!(
            *sample, baseline,
            "least-loaded selection must cost the same at {workers} workers as at {} — a figure \
             that moves with the population is the O(W) scan regression this index prevents",
            new_session[0].0,
        );
    }
}

/// Worker registration is where allocation legitimately remains: the slot
/// vector grows, each record brings its own active-credit map, and the
/// load-zero bucket takes a new member.
///
/// Asserting it is non-zero is what proves the bounded assertions above are
/// measuring a live allocator rather than a probe that silently stopped
/// counting.
#[test]
fn worker_registration_allocates_and_proves_the_probe_is_live() {
    let probe = AllocationProbe::start();
    let state = state_with_workers(WORKERS);
    let sample = probe.finish();

    report("router_core_worker_registration", WORKERS as u64, sample);

    assert_eq!(state.worker_ids().count(), WORKERS);
    assert!(
        sample.allocation_count > 0,
        "registering workers must allocate; a zero here means the probe is not counting",
    );
}
