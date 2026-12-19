// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-HTTP phased scheduling over the normal transport path.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_engine::transports::http::sink::TransportSink;
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, SingleTurnDatasetWorkload, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::{
    GracePeriod, NoopPhaseObserver, PhaseConfig, PhaseKind, PhaseObserver, StopConfig,
};
use axum::{Router, http::header, response::IntoResponse, routing::post};
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};

use crate::phase_integration::common;

const SSE: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n",
    "data: [DONE]\n\n",
);

#[tokio::test]
async fn seamless_phases_overlap_over_the_real_http_dispatcher() {
    let calls = Arc::new(AtomicUsize::new(0));
    let app = Router::new().route(
        "/v1/chat/completions",
        post({
            let calls = calls.clone();
            move || {
                let calls = calls.clone();
                async move {
                    let delay_ms = if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        30
                    } else {
                        5
                    };
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    ([(header::CONTENT_TYPE, "text/event-stream")], SSE).into_response()
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let local = tokio::task::LocalSet::new();
    let report = local
        .run_until(async move {
            let clock: Rc<dyn Clock> = RealClock::new();
            let start_ns = clock.now_ns();
            let sink = TransportSink::new_multi(
                clock.clone(),
                start_ns,
                &[format!("http://{address}")],
                "model",
                false,
            )
            .unwrap()
            .with_prepared_endpoints(common::chat_dispatch_table());
            let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(common::FixtureHttpDispatcher::new(
                sink,
                clock.clone(),
                start_ns,
                "model".into(),
            ));
            let observer: Rc<dyn PhaseObserver> = Rc::new(NoopPhaseObserver);
            run_scheduled_phases(
                vec![
                    ScheduledPhasePlan::new(
                        phase("predecessor", PhaseKind::Profiling, true),
                        one_request_workload().await,
                        ScheduledAncillaryPolicies::default(),
                    )
                    .with_start_ns(start_ns),
                    ScheduledPhasePlan::new(
                        phase("profiling", PhaseKind::Profiling, false),
                        one_request_workload().await,
                        ScheduledAncillaryPolicies::default(),
                    )
                    .with_start_ns(start_ns),
                ],
                clock,
                dispatcher,
                observer,
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await
        })
        .await
        .unwrap();

    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(report.phases.len(), 2);
    assert_eq!(report.reports.len(), 2);
    assert_eq!(report.phases[0].final_requests_completed, Some(1));
    assert_eq!(report.phases[1].final_requests_completed, Some(1));
    assert!(
        report.phases[1].start_ns.unwrap() < report.phases[0].requests_end_ns.unwrap(),
        "profiling must start while the seamless predecessor still waits for its HTTP return"
    );
}

#[tokio::test]
async fn execution_parity_policy_cancellation_trips_failure_abort_before_fifty_requests() {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            // The response stays open until the post-send policy timer fires.
            std::future::pending::<()>().await;
            ([(header::CONTENT_TYPE, "text/event-stream")], SSE)
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let observer = Rc::new(aiperf_workloads::timing::RecordingPhaseObserver::default());
    let captured = observer.clone();
    let result = tokio::task::LocalSet::new()
        .run_until(async move {
            let clock: Rc<dyn Clock> = RealClock::new();
            let start_ns = clock.now_ns();
            let sink = TransportSink::new_multi(
                clock.clone(),
                start_ns,
                &[format!("http://{address}")],
                "model",
                false,
            )
            .unwrap()
            .with_prepared_endpoints(common::chat_dispatch_table());
            let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(common::FixtureHttpDispatcher::new(
                sink,
                clock.clone(),
                start_ns,
                "model".into(),
            ));
            let conversations: Vec<_> = (0..50)
                .map(|index| {
                    serde_json::json!({
                        "session_id": format!("request-{index}"),
                        "turns": [{"text": "hello", "output_length": 1}]
                    })
                })
                .collect();
            let source = common::prepared_source_from_conversations(
                serde_json::json!(conversations),
                "model",
                1,
            )
            .await;
            let workload: Rc<dyn Workload> =
                Rc::new(SingleTurnDatasetWorkload::new(source, 10).unwrap());
            let config = PhaseConfig::new(
                "profiling",
                PhaseKind::Profiling,
                StopConfig {
                    total_expected_requests: Some(50),
                    ..StopConfig::default()
                },
            )
            .with_concurrency(Some(10), None)
            .with_failed_request_threshold(Some(0.5))
            .with_grace_period(GracePeriod::Infinite);
            let policy = aiperf_workloads::scheduling::ancillary::AncillaryTimingConfig {
                cancellation_rate_percent: Some(100.0),
                cancellation_delay_ns: 0,
                ..Default::default()
            };
            run_scheduled_phases(
                vec![ScheduledPhasePlan::new(
                    config,
                    workload,
                    ScheduledAncillaryPolicies {
                        cancellation_policy: policy.cancellation_policy(7).unwrap(),
                        ..Default::default()
                    },
                )],
                clock,
                dispatcher,
                observer,
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await
        })
        .await;
    server.abort();
    let error = result
        .expect_err("100% policy errors must trip the failure abort, not finish all 50 requests");
    assert!(
        format!("{error:#}").contains("failed-request-threshold"),
        "{error:#}"
    );
    let events = captured.events();
    let stats = &events.last().expect("terminal phase snapshot").stats;
    assert!(
        stats.was_cancelled,
        "failure threshold must cancel the phase: {stats:?}"
    );
    assert!(
        stats.requests_sent < 50,
        "the abort must stop admission early: {stats:?}"
    );
    assert!(
        stats.request_errors >= 10,
        "policy errors must clear the abort grace floor: {stats:?}"
    );
    assert_eq!(
        stats.requests_completed, stats.request_errors,
        "every returned record is a policy error: {stats:?}"
    );
}

fn phase(id: &str, kind: PhaseKind, seamless: bool) -> PhaseConfig {
    PhaseConfig::new(
        id,
        kind,
        StopConfig {
            total_expected_requests: Some(1),
            ..StopConfig::default()
        },
    )
    .with_grace_period(GracePeriod::Infinite)
    .with_seamless(seamless)
}

async fn one_request_workload() -> Rc<dyn Workload> {
    let source = common::synthetic_prepared_source(1, 4, 1, None, "model").await;
    Rc::new(SingleTurnDatasetWorkload::new(source, 1).unwrap())
}
