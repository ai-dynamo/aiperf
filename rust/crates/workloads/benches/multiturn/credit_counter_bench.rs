// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Throughput gate for [`CreditCounter::increment_sent`] over a root turn and
//! its continuation turns.
//!
//! The bench uses only stable APIs, so it runs on both sides of a change: a
//! root turn followed by its continuation turns, the sequence every multi-turn
//! dataset session drives through issuance. The gate compares the median of three per-run medians on
//! each side (baseline and head alternating B, H, B, H, B, H in one session)
//! and passes within +3%.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench multiturn_credit_counter_bench
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_workloads::multiturn::{AuthoredTurn, AuthoredTurnStamp, CreditCounter, authored_turn};
use aiperf_workloads::timing::StopConfig;

/// Sessions replayed per timed iteration.
const SESSIONS: usize = 64;
/// Turns per session: one root turn plus its continuations.
const PLANNED_TURNS: usize = 4;

/// One turn built through the production authored-turn seam.
/// The shared session/correlation ID isolates `CreditCounter` behavior,
/// which is ID-blind; pre-flight assertions check session/turn shape.
fn sequence_turn(turn_index: usize) -> TurnToSend {
    authored_turn(
        AuthoredTurnStamp {
            session_id: "session".to_string(),
            correlation_id: "session".to_string(),
            turn_index,
            planned_turns: PLANNED_TURNS,
            is_owner_managed: false,
        },
        AuthoredTurn {
            endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: RegistryId::new("chat").expect("static id validates"),
            }),
            request_body: None,
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            effective_model: None,
            input_length: 1,
            max_output_tokens: 1,
            is_streaming: false,
            response_capture: ResponseCapture::Auto,
        },
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid::Uuid::from_u128(turn_index as u128 + 1),
    )
}

fn bench_increment_sent(criterion: &mut Criterion) {
    // Uncapped: the common dataset case, where neither stop bound fires.
    let stop = StopConfig::default();
    // Pre-build the session sequence outside any timed closure.
    let turns: Vec<TurnToSend> = (0..SESSIONS * PLANNED_TURNS)
        .map(|ordinal| sequence_turn(ordinal % PLANNED_TURNS))
        .collect();
    // Prove, outside any timed closure, that the sequence settles the counters
    // the regression gate reads, so it cannot time a failed fast path.
    {
        let mut counter = CreditCounter::default();
        for turn in &turns {
            counter.increment_sent(turn, &stop);
        }
        assert_eq!(counter.requests_sent(), (SESSIONS * PLANNED_TURNS) as u64);
        assert_eq!(counter.sent_sessions(), SESSIONS as u64);
    }

    criterion.bench_function(
        "credit_counter/increment_sent_root_continuation",
        |bencher| {
            bencher.iter(|| {
                let mut counter = CreditCounter::default();
                for turn in &turns {
                    black_box(counter.increment_sent(black_box(turn), black_box(&stop)));
                }
                black_box(counter.run_state(0, false))
            })
        },
    );

    // Absolute-only child case: report DAG-child increments without a
    // relative baseline gate, at the same increment volume.
    {
        let mut counter = CreditCounter::default();
        for _ in 0..SESSIONS * PLANNED_TURNS {
            counter.increment_sent_dag_child(&stop);
        }
        assert_eq!(counter.requests_sent(), (SESSIONS * PLANNED_TURNS) as u64);
        assert_eq!(counter.sent_sessions(), 0);
    }
    criterion.bench_function("credit_counter/increment_sent_dag_child", |bencher| {
        bencher.iter(|| {
            let mut counter = CreditCounter::default();
            for _ in 0..SESSIONS * PLANNED_TURNS {
                black_box(counter.increment_sent_dag_child(black_box(&stop)));
            }
            black_box(counter.run_state(0, false))
        })
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(100)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(10));
    targets = bench_increment_sent
}
criterion_main!(benches);
