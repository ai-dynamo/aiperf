// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual request placement and capture settlement proof.

use crate::capture::execute::capture::*;
use crate::capture::fixture_turns::dag_turn;
use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, TurnRecordProcessor};
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::Phase as MetricsPhase;
use aiperf_results::records::group_record_errors;
use aiperf_workloads::scheduling::phase_identity::PhaseIdentity;
use aiperf_workloads::timing::PhaseKind;
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use std::{rc::Rc, sync::Arc};
struct FailingCreditEndpoint {
    is_grpc: bool,
}

impl aiperf_core::endpoints::PreparedEndpointTableFactory for FailingCreditEndpoint {
    fn prepare_worker(&self) -> Result<aiperf_core::endpoints::PreparedEndpointTable> {
        let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()?.prepare(
            &aiperf_core::registry::EndpointId::new(if self.is_grpc {
                "kserve_v2_infer"
            } else {
                "chat"
            })?,
            aiperf_core::endpoints::RawEndpointConfig {
                urls: vec![
                    if self.is_grpc {
                        "grpc://127.0.0.1:1"
                    } else {
                        "http://127.0.0.1:1"
                    }
                    .into(),
                ],
                ..Default::default()
            },
        )?;
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        table.push(endpoint)?;
        Ok(table)
    }
}
/// Settlement-seam witness: the real send_credit fails, then the test calls
/// processor.process directly; this does not run the full scheduled runtime.
#[tokio::test(flavor = "current_thread")]
async fn synchronous_credit_send_failure_releases_begin_identity_at_settlement() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use aiperf_workloads::scheduling::scheduled::TurnCreditTransport;
            use {
                crate::request::turn_execution::ExecutionBackendConfig,
                crate::request::turn_execution::HttpExecutionFactory,
                crate::request::turn_execution::RequestExecutorFactory,
            };
            use {
                aiperf_core::request_execution::credit::CreditCancellation,
                aiperf_core::request_execution::credit::CreditResponses,
                aiperf_core::request_execution::credit::CreditTransport,
                aiperf_core::request_execution::credit::CreditTransportFault,
                aiperf_core::request_execution::credit::RoutedCredit,
            };

            struct RejectCredits;
            #[async_trait(?Send)]
            impl CreditTransport for RejectCredits {
                fn send_credit(&self, _credit: RoutedCredit) -> Result<()> {
                    Err(anyhow!("injected synchronous credit send failure"))
                }
                async fn next_credit_report(
                    &self,
                ) -> Option<aiperf_core::request_execution::dispatch::WorkerCreditReport>
                {
                    None
                }
                fn cancel_credits(&self) {}
                fn close_session(&self, _session_id: &str) {}
                fn local_worker_losses(&self) -> u64 {
                    0
                }
                fn transport_fault(&self) -> Option<CreditTransportFault> {
                    None
                }
            }

            for sketch in [false, true] {
                let anchor = aiperf_core::clock::RealClockAnchor::now();
                let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(anchor);
                let config = MetricsConfig {
                    storage_mode: if sketch {
                        aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression: 100.0 }
                    } else {
                        aiperf_core::model::metrics::MetricsStorageMode::Exact
                    },
                    ..Default::default()
                };
                let backend = HttpExecutionFactory
                    .build(ExecutionBackendConfig {
                        workers: 1,
                        coordinator_clock: clock.clone(),
                        real_clock_anchor: anchor,
                        base_urls: vec!["http://127.0.0.1:1".into()],
                        model: "model".into(),
                        transport: Default::default(),
                        prepared_endpoints: Some(Arc::new(FailingCreditEndpoint {
                            is_grpc: false,
                        })),
                        credit_materializer: None,
                        worker_labels: None,
                        virtual_worker_width: None,
                        token_accounting: None,
                        content_server_base: None,
                    })
                    .unwrap();
                let capture = Rc::new(RunCapture::new(
                    clock, 0, config, false, false, false, !sketch,
                ));
                // Composed over an explicitly rejecting credit transport: the
                // production constructor derives it from the backend, and this
                // proof needs a synchronous credit send failure.
                let dispatcher = ConfiguredDispatcher::new_with_credits(
                    backend,
                    "model".into(),
                    capture.clone(),
                    Rc::new(RejectCredits),
                );
                dispatcher.reports.configure().unwrap();
                let processor = CapturePhaseProcessor {
                    capture: capture.clone(),
                    phase: MetricsPhase::Profiling,
                    identity: PhaseIdentity {
                        phase_index: 0,
                        authored_phase_index: Some(0),
                        phase_name: "profiling".into(),
                        phase_kind: PhaseKind::Profiling,
                        profiling_index: Some(0),
                    },
                    has_credit_timestamp: true,
                    fanout: None,
                };
                let turn = dag_turn(0, None, None);
                let credit = turn.to_issued_credit(0, 0, None);
                processor.on_issue(&credit);
                let error = dispatcher
                    .send_credit(turn, CreditCancellation::none(), CreditResponses::none())
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("synchronous credit send failure")
                );
                assert_eq!(capture.fold_dispatch_ordinals.borrow().len(), 1);
                // This is the recorded processor seam used by placement's send-error
                // settlement, not a claim that the entire scheduled runtime ran here.
                processor
                    .process(
                        &credit,
                        &TurnDispatchOutcome {
                            completion_error:
                                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                            start_ns: 1,
                            end_ns: 2,
                            last_content_ns: None,
                            terminal: ReplayTerminalStatus::Failed,
                            response_text: String::new(),
                            model_response: Default::default(),
                            chat_capture: None,
                            prompt_tokens: None,
                            completion_tokens: None,
                            http: Default::default(),
                        },
                    )
                    .await
                    .unwrap();
                dispatcher.reports.seal_reports().await.unwrap();
                dispatcher.execution_backend.shutdown().await.unwrap();
                assert!(capture.fold_dispatch_ordinals.borrow().is_empty());
                assert!(capture.pending_dispatch_count_for_probe() == 0);
                let (_, errors) = capture.take_streamed();
                assert_eq!(errors.len(), 1);
                assert_eq!(errors[0].ingest.global_dispatch_index, Some(0));
                assert_eq!(
                    group_record_errors(&errors)
                        .iter()
                        .map(|e| e.count)
                        .sum::<usize>(),
                    1
                );
            }
        })
        .await;
}
