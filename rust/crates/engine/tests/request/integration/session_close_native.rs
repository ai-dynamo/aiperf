// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native worker session retirement through real HTTP and report receipts.

use crate::request_integration::session_worker_fixtures::*;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::request_execution::dispatch::{CreditReportKind, MeasuredContext, PreparedTurn};
use aiperf_engine::request::turn_execution::integration_support::build_native_for_probe as build_native;
use std::rc::Rc;

/// A session retired before its planned final turn (an agent that submits
/// early) releases both the router's sticky binding and the owning worker's
/// sticky connection.
#[tokio::test]
async fn centralized_close_of_a_retired_session_reaches_its_owning_worker() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (url, server) = chat_server().await;
            let (events, released) = std::sync::mpsc::channel();
            let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let executor = build_native(
                ObservedSinkBuilder {
                    base: url.to_string(),
                    worker_id: 7,
                    releases: events,
                },
                2,
                clock,
                RealClockAnchor::now(),
                None,
            )
            .unwrap();
            executor.set_run_origin(0).unwrap();
            let mut reports = report_channel(executor.as_ref(), 0);
            let credits = executor
                .clone()
                .credit_transport()
                .expect("native placement");
            let turn = PreparedTurn::from_turn(worker_turn(0), "m");
            assert!(!turn.request.is_final_turn, "turn 0 of 3 binds the session");
            credits
                .send_credit(aiperf_core::request_execution::credit::RoutedCredit {
                    turn,
                    context: MeasuredContext {
                        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        arrival_ns: 0,
                        input_length: 1,
                        requested_output_length: 1,
                        metadata:
                            aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(
                            ),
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
            loop {
                let report = tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    credits.next_credit_report(),
                )
                .await
                .expect("the credit returns")
                .expect("the placement reports");
                if let CreditReportKind::CreditReturn(outcome) = report.kind {
                    let outcome = outcome.result.expect("the loopback dispatch succeeds");
                    assert_eq!(
                        outcome.outcome.terminal,
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                    );
                    break;
                }
            }
            assert!(
                released.try_recv().is_err(),
                "a non-final turn keeps its session"
            );
            executor.close_session("shared-session");
            let closed = released
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("the owning worker releases the retired session");
            assert_eq!(closed, (7, "shared-session".to_string()));
            // The binding is gone: a second close reaches no worker.
            executor.close_session("shared-session");
            drop(credits);
            let (sealed, ready) =
                tokio::join!(executor.seal_reports(), accept_reports(&mut reports, 1));
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            executor.shutdown().await.unwrap();
            drop(executor);
            assert!(released.try_recv().is_err());
            server.abort();
            let _ = server.await;
        })
        .await;
}

/// The thread-per-core `WorkerMessage::CloseSession` path retires the owning
/// worker's materializer session state alongside its transport state, exactly
/// once, and an unbound or repeated close reaches no materializer.
#[tokio::test]
async fn centralized_close_reaches_the_owning_worker_materializer_once() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (url, server) = chat_server().await;
            let (events, released) = std::sync::mpsc::channel();
            let (closes, closed) = std::sync::mpsc::channel();
            let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
            let executor = build_native(
                MaterializingSinkBuilder {
                    inner: ObservedSinkBuilder {
                        base: url.to_string(),
                        worker_id: 3,
                        releases: events,
                    },
                    closes,
                },
                2,
                clock,
                RealClockAnchor::now(),
                None,
            )
            .unwrap();
            executor.set_run_origin(0).unwrap();
            let mut reports = report_channel(executor.as_ref(), 0);
            let credits = executor
                .clone()
                .credit_transport()
                .expect("native placement");
            // Never bound by the router: no worker, so no materializer, sees it.
            executor.close_session("never-started");
            let turn = PreparedTurn::from_turn(worker_turn(0), "m");
            assert!(!turn.request.is_final_turn, "turn 0 of 3 binds the session");
            credits
                .send_credit(aiperf_core::request_execution::credit::RoutedCredit {
                    turn,
                    context: MeasuredContext {
                        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                        arrival_ns: 0,
                        input_length: 1,
                        requested_output_length: 1,
                        metadata:
                            aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata::default(
                            ),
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
            loop {
                let report = tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    credits.next_credit_report(),
                )
                .await
                .expect("the credit returns")
                .expect("the placement reports");
                if let CreditReportKind::CreditReturn(outcome) = report.kind {
                    let outcome = outcome.result.expect("the loopback dispatch succeeds");
                    assert_eq!(
                        outcome.outcome.terminal,
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                    );
                    break;
                }
            }
            assert!(
                closed.try_recv().is_err(),
                "a non-final turn keeps its session"
            );
            executor.close_session("shared-session");
            // The worker handles the materializer close before the transport
            // release, so the release event orders the materializer check.
            assert_eq!(
                released
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .expect("the owning worker releases the retired session"),
                (3, "shared-session".to_string())
            );
            assert_eq!(closed.try_recv().as_deref(), Ok("shared-session"));
            executor.close_session("shared-session");
            drop(credits);
            let (sealed, ready) =
                tokio::join!(executor.seal_reports(), accept_reports(&mut reports, 1));
            sealed.unwrap();
            assert_eq!(ready.len(), 1);
            executor.shutdown().await.unwrap();
            drop(executor);
            assert!(released.try_recv().is_err());
            assert!(
                closed.try_recv().is_err(),
                "an unbound or repeated close must not reach any worker materializer"
            );
            server.abort();
            let _ = server.await;
        })
        .await;
}
