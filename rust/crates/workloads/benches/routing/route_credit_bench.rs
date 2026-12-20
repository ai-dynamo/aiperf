// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! New-session selection versus an existing sticky hit in
//! [`aiperf_workloads::routing::transitions::route_credit`].
//!
//! The two arms are deliberately shaped to differ in exactly one thing: which
//! branch of `route_credit` picks the worker.
//!
//! - **Sticky hit**: a non-final turn of a session that already has a live
//!   sticky binding. `route_credit` returns the pinned worker without
//!   consulting the load-bucket index at all.
//! - **New session**: a single-turn (`is_final_turn`, no forks) credit with a
//!   correlation id the router has never seen, so selection runs
//!   `select_least_loaded` over the minimum-load bucket and its three-key
//!   tie-break. That shape also creates no sticky entry (the policy's own
//!   rule: a final turn without forks is not worth pinning), which is what
//!   keeps router state bounded across the measured iterations rather than
//!   growing an entry per sample.
//!
//! Both arms perform exactly one `route_credit` plus one `settle_credit`, so
//! the delta is the selection work and nothing else.
//!
//! # The axis that matters: worker count
//!
//! Every arm is measured at three worker counts two orders of magnitude
//! apart, because that is the axis this crate's design is about.
//! `RouterState` keeps a load-keyed bucket index (`state`'s module docs give
//! the full invariant), so least-loaded selection reads the minimum bucket
//! and applies its tie-break to that bucket's occupants alone. **Neither arm
//! should grow linearly in the worker count**; an arm that does has lost the
//! index and gone back to scanning the population, which is the regression
//! these curves exist to expose.
//!
//! - **Least-loaded selection** costs `O(log D + k)`: an ordered-index
//!   lookup for the minimum load, then a pass over the `k` candidates in
//!   that one bucket, each reading its tie-break key straight off the
//!   bucket entry -- no per-candidate lookup. The bucket entry carries a
//!   duplicated copy of the tie-break key for exactly this reason: looking
//!   the key up by slot per candidate would be `O(k log W)` and, measured,
//!   is *slower* than the O(W) scan once `k` approaches `W`.
//! - **A sticky hit** does no selection at all, but is not flat either: it
//!   performs three worker lookups (registration check, dispatch, settle),
//!   each a binary search whose comparisons dereference an `Arc<str>` to
//!   compare id bytes, plus two bucket transitions for the load accounting.
//!   That is logarithmic, not constant.
//!
//! A `new_session` arm whose `k` is deliberately held at 2 while the
//! population varies (`new_session_small_min_bucket`) isolates the claim
//! directly: all but two workers are pushed off the minimum, so a curve that
//! still climbs with the population is measuring a scan, not a bucket.
//!
//! Timing is the wrong instrument for an exact bound, so nothing here
//! asserts one; `tests/allocation_probe.rs` asserts the same
//! flat-in-population property on allocator traffic, where the counts are
//! exact.
//!
//! Run with `cargo bench -p aiperf-workloads --bench routing_route_credit`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};

use aiperf_workloads::routing::events::CreditReservation;
use aiperf_workloads::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};
use aiperf_workloads::routing::state::RouterState;
use aiperf_workloads::routing::transitions::{self, RouteCredit, RouteOutcome};

const WORKER_COUNTS: [usize; 3] = [4, 64, 256];

/// A router with `workers` registered, dispatchable, zero-load workers.
fn state_with_workers(workers: usize) -> RouterState {
    let mut state = RouterState::new();
    for index in 0..workers {
        state
            .register_worker(WorkerId::from(format!("worker-{index:04}")), Tick(0))
            .expect("worker registration");
    }
    state
}

fn route_and_settle(state: &mut RouterState, credit: &RouteCredit, tick: u64) {
    let outcome = transitions::route_credit(state, credit, Tick(tick)).expect("route");
    let RouteOutcome::Dispatched { worker } = outcome else {
        panic!("expected a dispatch");
    };
    transitions::settle_credit(state, &worker, credit.credit).expect("settle");
}

fn bench_routing(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("route_credit");

    for workers in WORKER_COUNTS {
        group.bench_with_input(
            BenchmarkId::new("sticky_hit", workers),
            &workers,
            |bencher, &workers| {
                let mut state = state_with_workers(workers);
                // One non-final turn pins the session; every measured
                // iteration then takes the sticky-hit fast path.
                let turn = RouteCredit {
                    is_spawn: false,
                    credit: CreditId(1),
                    x_correlation_id: CorrelationId::from("warm-session"),
                    parent_correlation_id: None,
                    is_final_turn: false,
                    has_forks: false,
                    no_request: false,
                };
                route_and_settle(&mut state, &turn, 0);
                let mut tick = 1u64;
                bencher.iter(|| {
                    route_and_settle(&mut state, black_box(&turn), tick);
                    tick += 1;
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("new_session", workers),
            &workers,
            |bencher, &workers| {
                let mut state = state_with_workers(workers);
                // Correlation ids are built up front so string formatting is
                // not inside the measured interval.
                let sessions: Vec<CorrelationId> = (0..1024u64)
                    .map(|n| CorrelationId::from(format!("session-{n:06}")))
                    .collect();
                let mut next = 0usize;
                let mut tick = 0u64;
                bencher.iter(|| {
                    let credit = RouteCredit {
                        is_spawn: false,
                        credit: CreditId(tick),
                        x_correlation_id: sessions[next % sessions.len()].clone(),
                        parent_correlation_id: None,
                        is_final_turn: true,
                        has_forks: false,
                        no_request: false,
                    };
                    route_and_settle(&mut state, black_box(&credit), tick);
                    next += 1;
                    tick += 1;
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("new_session_small_min_bucket", workers),
            &workers,
            |bencher, &workers| {
                // Hold the minimum-load bucket at two occupants while the
                // population varies: every worker except the first two is
                // parked at load 1 by a reservation that is never settled.
                // Selection therefore has the same amount of candidate work
                // to do at 4 workers as at 256, and this arm's curve is a
                // direct reading of how much of the population routing still
                // touches.
                let mut state = state_with_workers(workers);
                for index in 2..workers {
                    state
                        .dispatch_credit(CreditReservation {
                            worker: WorkerId::from(format!("worker-{index:04}")),
                            credit: CreditId(1_000_000 + index as u64),
                            correlation_id: CorrelationId::from("parked"),
                            dispatched_at: Tick(0),
                        })
                        .expect("park a worker off the minimum bucket");
                }
                let sessions: Vec<CorrelationId> = (0..1024u64)
                    .map(|n| CorrelationId::from(format!("session-{n:06}")))
                    .collect();
                let mut next = 0usize;
                let mut tick = 0u64;
                bencher.iter(|| {
                    let credit = RouteCredit {
                        is_spawn: false,
                        credit: CreditId(tick),
                        x_correlation_id: sessions[next % sessions.len()].clone(),
                        parent_correlation_id: None,
                        is_final_turn: true,
                        has_forks: false,
                        no_request: false,
                    };
                    route_and_settle(&mut state, black_box(&credit), tick);
                    next += 1;
                    tick += 1;
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_routing);
criterion_main!(benches);
