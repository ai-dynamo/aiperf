// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original native worker-session close, report and recovery boundaries.

use crate::request_integration::session_worker_fixtures::*;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::model::exchange::credit::CreditIdentity;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::request_execution::dispatch::{MeasuredContext, PreparedTurn, RequestExecutor};
use aiperf_core::transport_http_wire::{
    client::pool::ConnectionManager, config::ClientConfig, models::RequestConfig,
    transport::http_transport::HttpTransport,
};
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use std::{collections::HashMap, rc::Rc, sync::Arc};
use tokio_util::sync::CancellationToken;
use url::Url;
use {
    aiperf_engine::capture::execute::capture::ConfiguredDispatcher,
    aiperf_engine::capture::execute::capture::RunCapture,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};
use {
    aiperf_engine::request::turn_execution::build_colocated_for_probe,
    aiperf_engine::request::turn_execution::integration_support::ThreadPerCoreProbe,
    aiperf_engine::request::turn_execution::integration_support::build_native_for_probe as build_native,
};
use {
    aiperf_engine::transports::http::sink::TransportSink,
    aiperf_engine::transports::http::sink::TransportSinkConfig,
};

#[test]
fn independent_worker_compositions_close_only_their_own_session() {
    use aiperf_core::config::model::DispatchMode;
    // Independent builds a workers=1 backend on each reactor in
    // execute_scheduled_shard. This proves that composition, not a live-agent
    // frontend or arrival pacing.
    {
        let mode = DispatchMode::Independent;
        let (events, released) = std::sync::mpsc::channel();
        let warmed = Arc::new(tokio::sync::Barrier::new(2));
        let closed_first = Arc::new(tokio::sync::Barrier::new(2));
        let mut workers = Vec::new();
        for worker_id in 0..2 {
            let events = events.clone();
            let warmed = warmed.clone();
            let closed_first = closed_first.clone();
            workers.push(std::thread::spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                runtime.block_on(tokio::task::LocalSet::new().run_until(async move {
                    // A test watchdog prevents a peer's pre-barrier failure
                    // from stranding the other worker forever.
                    tokio::time::timeout(std::time::Duration::from_secs(10), async move {
                        let (url, server) = chat_server().await;
                        let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
                        let backend = build_native(
                            ObservedSinkBuilder {
                                base: url.to_string(),
                                worker_id,
                                releases: events,
                            },
                            1,
                            clock.clone(),
                            RealClockAnchor::now(),
                            None,
                        )
                        .unwrap();
                        let dispatcher = configured(backend.clone(), clock.clone());

                        let observer =
                            NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
                        let first = dispatcher
                            .dispatch_turn(worker_turn(0), &observer, &|_| {})
                            .await
                            .unwrap();
                        assert_eq!(
                            first.terminal,
                            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                        );
                        warmed.wait().await;
                        if worker_id == 0 {
                            dispatcher.close_session("shared-session");
                        }
                        closed_first.wait().await;
                        if worker_id == 1 {
                            let next = dispatcher
                                .dispatch_turn(worker_turn(1), &observer, &|_| {})
                                .await
                                .unwrap();
                            assert_eq!(
                                next.terminal,
                                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                            );
                            assert_eq!(
                                next.http.connection_reused,
                                Some(true),
                                "{mode:?}: closing worker 0 must not retire worker 1"
                            );
                            dispatcher.close_session("shared-session");
                        }
                        dispatcher.reports.seal_reports().await.unwrap();
                        backend.shutdown().await.unwrap();
                        server.abort();
                        let _ = server.await;
                    })
                    .await
                    .expect("worker composition proof must settle");
                }));
            }));
        }
        drop(events);
        // Join every worker even when one fails, so no reactor survives the test.
        let failures = workers
            .into_iter()
            .filter_map(|worker| worker.join().err())
            .count();
        assert_eq!(failures, 0, "{mode:?}");
        let mut events: Vec<_> = released.into_iter().collect();
        events.sort();
        assert_eq!(
            events,
            vec![(0, "shared-session".into()), (1, "shared-session".into())],
            "{mode:?}"
        );
    }
}

/// Native mock proof of retirement through both production HTTP compositions.
#[tokio::test]
#[ignore = "requires an explicitly started, source-bound native mock server"]
async fn native_mock_sticky_guard_close_inspects_standard_records() {
    use aiperf_workloads::timing::phase::SessionEnd;
    let base = std::env::var("AIPERF_SESSION_CLOSE_MOCK_URL")
        .expect("proof requires AIPERF_SESSION_CLOSE_MOCK_URL; absence is not a pass");
    tokio::task::LocalSet::new()
        .run_until(async {
            for wrapped in [false, true] {
                let clock: Rc<dyn Clock> = RealClock::new();
                let pool = Rc::new(ObservedPool::default());
                let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &aiperf_core::registry::EndpointId::new("chat").unwrap(),
                        aiperf_core::endpoints::RawEndpointConfig {
                            streaming: true,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
                table.push(endpoint).unwrap();
                let sink = TransportSink::new_multi_configured_with_connections(
                    clock.clone(),
                    0,
                    std::slice::from_ref(&base),
                    "m",
                    TransportSinkConfig {
                        connection_reuse: ConnectionReuseStrategy::StickyUserSessions,
                        ..Default::default()
                    },
                    pool.clone(),
                )
                .unwrap()
                .with_prepared_endpoints(Rc::new(table));
                let backend: Rc<dyn RequestExecutor> = if wrapped {
                    build_colocated_for_probe(sink, Some(Box::new(UnusedMaterializer)), clock.clone())
                } else {
                    build_colocated_for_probe(sink, None, clock.clone())
                };
                let capture = Rc::new(RunCapture::from_policy(
                    clock.clone(),
                    0,
                    MetricsConfig::default(),
                    RunCapturePolicy {
                        is_raw_enabled: false,
                        needs_live_record: true,
                        needs_adaptive_record: false,
                        is_exact_fold: false,
                        drops_agentic_overflow_records: false,
                    },
                    aiperf_engine::kernel::distributed_hooks::issuance_authority_from_env(),
                    HashMap::new(),
                ));
                let dispatcher = Rc::new(ConfiguredDispatcher::new(backend.clone(), "m".into(), capture.clone()));
                dispatcher.reports.configure().unwrap();
                let reports = dispatcher.reports.clone();
                let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                    clock.clone(),
                    0,
                    dispatcher,
                    aiperf_workloads::timing::StopConfig::default(),
                    false,
                 aiperf_workloads::timing::cancellation::Phase::Profiling);
                runtime.add_record_processor(Rc::new(aiperf_engine::capture::execute::capture::CapturePhaseProcessor {
                    capture: capture.clone(),
                    phase: aiperf_core::model::metrics::Phase::Profiling,
                    identity: aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                        phase_index: 0, authored_phase_index: Some(0), phase_name: "profiling".into(),
                        phase_kind: aiperf_workloads::timing::phase::PhaseKind::Profiling, profiling_index: Some(0),
                    },
                    has_credit_timestamp: true,
                    fanout: None,
                }));
                let first = runtime.open_session(std::num::NonZeroU32::new(3).unwrap()).unwrap();
                let survivor = runtime.open_session(std::num::NonZeroU32::new(3).unwrap()).unwrap();
                let id = first.id().to_string();
                for (guard, reused) in [(&first, false), (&first, true), (&survivor, false)] {
                    native_mock_turn(&runtime, &capture, guard, reused).await;
                }
                // The actual pool binding exists before guard retirement.
                let (other, other_server) = server().await;
                assert!(pool.acquire(&other, &ClientConfig::default(), clock.clone(),
                    ConnectionReuseStrategy::StickyUserSessions, Some(&id),
                    &mut TraceData::default()).await.is_err());
                first.close(SessionEnd::Finished).await.unwrap();
                assert_eq!(&*pool.released.borrow(), std::slice::from_ref(&id));
                let wire = HttpTransport::with_connection_manager(
                    clock, ClientConfig::default(), pool.clone());
                let restarted = wire.get(&RequestConfig::new(other.as_str())
                    .reuse(ConnectionReuseStrategy::StickyUserSessions)
                    .correlation_id(&id).final_turn(false)).await;
                assert!(!restarted.has_error(), "{:?}", restarted.error);
                assert!(restarted.trace.unwrap().connection_reused_ns.is_none());
                // Closing the first guard did not retire the other session's socket.
                native_mock_turn(&runtime, &capture, &survivor, true).await;
                let survivor_id = survivor.id().to_string();
                survivor.close(SessionEnd::Finished).await.unwrap();
                assert_eq!(&*pool.released.borrow(), &[id.clone(), survivor_id]);
                // Release the probe's new binding, not a scheduler-owned session.
                wire.release_session(&id);
                assert_eq!(runtime.active_session_count(), 0);
                assert_eq!(runtime.session_retire_errors(), 0);
                println!("S3D_NATIVE_STICKY_PROOF wrapped={wrapped} records=4 early_close_released=true survivor_reused=true");
                finish_session_reports(&runtime, &reports, backend.as_ref()).await;
                other_server.abort();
                let _ = other_server.await;
            }
        })
        .await;
}

async fn native_mock_turn(
    runtime: &Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    capture: &RunCapture,
    guard: &aiperf_workloads::scheduling::session::SessionGuard,
    reused: bool,
) {
    let mut turn = authored_chat_turn();
    turn.is_streaming = true;
    turn.max_output_tokens = 16;
    turn.response_capture = aiperf_core::model::exchange::transport::ResponseCapture::chat_message(
        std::num::NonZeroU32::new(1 << 20).unwrap(),
        std::num::NonZeroU32::new(1 << 20).unwrap(),
        None,
    );
    turn.request_body = Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(bytes::Bytes::from_static(
        br#"{"model":"m","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hello"}],"max_tokens":16,"ignore_eos":true}"#)));
    let (credit, outcome) = runtime
        .issue_turn_and_wait(guard, turn, &CancellationToken::new(), Box::new(|_| {}))
        .await
        .unwrap();
    assert_eq!(
        outcome.terminal,
        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
    );
    assert_eq!(outcome.http.connection_reused, Some(reused));
    let chat = outcome.chat_capture.unwrap();
    assert_eq!(chat.failure, None);
    assert!(
        chat.message
            .unwrap()
            .content
            .is_some_and(|content| !content.is_empty())
    );
    aiperf_engine::request::turn_execution::integration_support::finalize_terminal_processing_for_probe(
        runtime,
    )
    .await;
    let record = capture
        .take_streaming_record(credit.turn_uuid)
        .expect("ConfiguredDispatcher must deliver the normal worker RecordIngest");
    assert!(!record.errored && !record.canceled);
    assert_eq!(record.usage.completion_tokens, Some(16));
    assert!(record.first_token_ns.is_some());
    assert!(record.token_frame_count > 0);
    println!(
        "S3D_NATIVE_RECORD {}",
        serde_json::to_string(&record).unwrap()
    );
}

#[tokio::test]
async fn centralized_close_of_an_unbound_session_reaches_no_worker() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (events, released) = std::sync::mpsc::channel();
            let clock: Rc<dyn Clock> =
                aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let executor = build_native(
                ObservedSinkBuilder {
                    // No dispatch occurs: an absent endpoint cannot mask a close call.
                    base: "http://127.0.0.1:1".into(),
                    worker_id: 0,
                    releases: events,
                },
                2,
                clock,
                RealClockAnchor::now(),
                None,
            )
            .unwrap();
            let credits = executor
                .clone()
                .credit_transport()
                .expect("native placement");
            executor.close_session("shared-session");
            assert_eq!(credits.local_worker_losses(), 0);
            drop(credits);
            drop(executor);
            assert!(
                released.try_recv().is_err(),
                "a session the router never bound has no owning worker to close"
            );
        })
        .await;
}

/// Defensive worker-loss recovery: a queued final credit reclaimed before
/// dequeue forwards a materializer close even though it cannot dispatch. This
/// records forwarding only, without populating real retained conversation history.
#[tokio::test]
async fn worker_loss_reclaimed_queued_final_credit_defensively_forwards_materializer_close() {
    // No server is needed: the reclaimed credit must never dispatch.
    let url = Url::parse("http://127.0.0.1:1/").unwrap();
    let (events, _released) = std::sync::mpsc::channel();
    let (closes, closed) = std::sync::mpsc::channel();
    let placement = ThreadPerCoreProbe::new(
        MaterializingSinkBuilder {
            inner: ObservedSinkBuilder {
                base: url.to_string(),
                worker_id: 3,
                releases: events,
            },
            closes,
        },
        2,
        aiperf_core::clock::test_util::frozen_clock::FrozenClock::new(),
        RealClockAnchor::now(),
        None,
    )
    .unwrap();
    let executor = placement.executor();
    executor.set_run_origin(0).unwrap();
    let mut reports = report_channel(executor.as_ref(), 0);
    let mut releases = Vec::new();
    let senders = placement.command_senders().unwrap();
    for sender in senders {
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release, released) = tokio::sync::oneshot::channel();
        sender.pause_worker(entered, released).await.unwrap();
        entered_rx.recv().unwrap();
        releases.push(release);
    }
    let mut turn = PreparedTurn::from_turn(worker_turn(2), "m");
    let uuid = turn.request.uuid;
    assert!(turn.request.is_final_turn);
    turn.deferred = Some(CreditIdentity {
        cache_bust: None,
        conversation_id: "conversation".into(),
        x_correlation_id: "shared-session".into(),
        turn_index: 2,
        num_turns: 3,
    });
    executor
        .clone()
        .credit_transport()
        .expect("native placement")
        .send_credit(aiperf_core::request_execution::credit::RoutedCredit {
            turn,
            context: MeasuredContext {
                credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                arrival_ns: 0,
                input_length: 1,
                requested_output_length: 1,
                metadata: Default::default(),
                report: aiperf_core::request_execution::dispatch::ReportDemand {
                    ingest: aiperf_core::request_execution::dispatch::IngestDemand::None,
                    raw_exchange: false,
                    response_capture: false,
                },
                control_policy: control_policy(),
            },
            cancellation: aiperf_core::request_execution::credit::CreditCancellation::none(),
            responses: aiperf_core::request_execution::credit::CreditResponses::none(),
        })
        .unwrap();
    let lease = placement.credit_lease(uuid).unwrap();
    assert!(lease.claim_recovery(true));
    for release in releases {
        release.send(()).unwrap();
    }
    assert_eq!(
        closed
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap(),
        "shared-session"
    );
    assert!(closed.try_recv().is_err());
    let delivery = tokio::time::timeout(std::time::Duration::from_secs(10), reports.recv())
        .await
        .expect("reclaimed accepted credit must reconcile its report")
        .expect("one explicit failed report delivery");
    assert_eq!(delivery.uuid, uuid);
    let error = delivery
        .result
        .expect_err("a reclaimed unexecuted credit cannot have a ready report");
    assert_eq!(
        error,
        aiperf_core::request_execution::dispatch::RequestReportError::InvalidLifecycle
    );
    delivery.accepted.send(Err(error)).unwrap();
    assert!(
        executor.seal_reports().await.is_err(),
        "accepted report failure remains fatal through final seal"
    );
    assert!(matches!(
        reports.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Empty)
    ));
    assert!(executor.drain_records(10).unwrap().is_empty());
    assert!(
        closed.try_recv().is_err(),
        "final sealing must not close the session twice"
    );
    executor.shutdown().await.unwrap();
    drop(executor);
}
