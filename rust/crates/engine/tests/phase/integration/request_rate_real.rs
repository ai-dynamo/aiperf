// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linux real-clock characterization for high-rate request scheduling.
#![cfg(target_os = "linux")]

use std::future::Future;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_engine::phase::phase_runtime::run_scheduled_workload;
use aiperf_workloads::scheduling::request_rate::{RequestRateConfig, RequestRateWorkload};
use aiperf_workloads::scheduling::scheduled::{TurnDispatcher, Workload};
use aiperf_workloads::timing::StopConfig;
use async_trait::async_trait;

use crate::phase_integration::common;

const REQUESTS: u64 = 5_000;
const REQUEST_RATE: f64 = 5_000.0;
// Quiet-host calibration for the serial timing companion: achieved rate
// lands between ~4050 and ~4610 req/s against the 5000 req/s target
// (single-threaded LocalSet issuance plus real-clock wakeup granularity
// keeps it under target but consistently close). The band is widened
// around that observed range rather than pinned to it, so it still passes
// under ordinary host jitter while catching a genuinely collapsed issuer
// (e.g. an accidental halving of the rate) or a runaway one (issuing far
// faster than authored).
const MIN_ACHIEVED_RATE: f64 = 3_000.0;
const MAX_ACHIEVED_RATE: f64 = 5_500.0;
// Empirically observed coefficient of variation (stddev / mean) of
// inter-arrival gaps over repeated quiet-host runs: 1.06-1.57. Real-clock
// issuance under `ArrivalPattern::Constant` is not knife-edge — occasional
// scheduler catch-up bursts (bounded by `AIPERF_TIMING_MAX_CATCHUP_SECONDS`)
// widen the gap distribution — but a genuinely distorted arrival process
// (e.g. all requests admitted in one burst, or a stalled-then-dumped
// issuer) produces a CV far outside this range.
const MAX_INTER_ARRIVAL_CV: f64 = 4.0;

struct ImmediateDispatcher {
    clock: Rc<dyn Clock>,
    origin_ns: i64,
}

#[async_trait(?Send)]
impl TurnDispatcher for ImmediateDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let now_ns = self.clock.now_ns();
        let offset_ns = now_ns.saturating_sub(self.origin_ns);
        observer.on_admit(turn.uuid, offset_ns, 0);
        on_first_token(0);
        observer.on_token(turn.uuid, offset_ns);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns: now_ns,
            end_ns: now_ns,
            // This stub dispatcher has no transport frames: it completes
            // immediately, so the content signal coincides with `end_ns`.
            last_content_ns: Some(now_ns),
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: Default::default(),
        })
    }
}

fn run_local<F: Future>(future: F) -> F::Output {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, future)
}

#[test]
fn real_clock_delivers_exact_high_rate_request_count() {
    check_high_rate_request_count(false);
}

#[test]
#[ignore = "real-clock bounds require make test-runtime-timing-serial"]
fn real_clock_delivers_exact_high_rate_request_count_serial() {
    check_high_rate_request_count(true);
}

fn check_high_rate_request_count(enforces_timing_bounds: bool) {
    let (report, elapsed_ns) = run_local(async {
        let source = common::synthetic_prepared_source(1, 8, 1, None, "model").await;
        let workload: Rc<dyn Workload> = Rc::new(
            RequestRateWorkload::new(
                RequestRateConfig {
                    arrival_pattern: ArrivalPattern::Constant,
                    request_rate: Some(REQUEST_RATE),
                    arrival_smoothness: None,
                    session_concurrency: None,
                    prefill_concurrency: None,
                    seed: 7,
                },
                source,
            )
            .unwrap(),
        );
        let clock = RealClock::new();
        let start_ns = clock.now_ns();
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let report = run_scheduled_workload(
            workload,
            runtime_clock.clone(),
            start_ns,
            Rc::new(ImmediateDispatcher {
                clock: runtime_clock,
                origin_ns: start_ns,
            }),
            StopConfig {
                total_expected_requests: Some(REQUESTS),
                ..StopConfig::default()
            },
            true,
        )
        .await
        .unwrap();
        let elapsed_ns = clock.now_ns().saturating_sub(start_ns);
        (report, elapsed_ns)
    });

    assert_eq!(
        report.performance.request_counts.num_requests,
        REQUESTS as usize
    );
    assert_eq!(
        report.performance.request_counts.completed_requests,
        REQUESTS as usize
    );
    assert_eq!(report.turns.len(), REQUESTS as usize);

    let achieved_rate = REQUESTS as f64 * 1_000_000_000.0 / elapsed_ns as f64;
    eprintln!(
        "request_rate_real_receipt exact_count={REQUESTS} elapsed_ns={elapsed_ns} achieved_rate={achieved_rate:.3}"
    );
    if enforces_timing_bounds {
        assert!(
            (MIN_ACHIEVED_RATE..=MAX_ACHIEVED_RATE).contains(&achieved_rate),
            "target {REQUEST_RATE:.0} req/s delivered {achieved_rate:.3} req/s over {elapsed_ns}ns"
        );
    }

    let mut issued_offsets_ns: Vec<i64> = report.turns.iter().map(|t| t.issued_offset_ns).collect();
    issued_offsets_ns.sort_unstable();
    let gaps: Vec<f64> = issued_offsets_ns
        .windows(2)
        .map(|w| (w[1] - w[0]) as f64)
        .collect();
    let mean_gap = gaps.iter().sum::<f64>() / gaps.len() as f64;
    let variance = gaps.iter().map(|g| (g - mean_gap).powi(2)).sum::<f64>() / gaps.len() as f64;
    let cv = variance.sqrt() / mean_gap;
    eprintln!("request_rate_real_receipt inter_arrival_cv={cv:.4} mean_gap_ns={mean_gap:.1}");
    if enforces_timing_bounds {
        assert!(
            cv <= MAX_INTER_ARRIVAL_CV,
            "inter-arrival coefficient of variation {cv:.4} exceeds {MAX_INTER_ARRIVAL_CV}: \
             arrival process is distorted (mean gap {mean_gap:.1}ns)"
        );
    }
}
