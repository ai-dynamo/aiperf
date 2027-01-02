// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native HTTP context-overflow capture boundary.

use super::capture_fixtures;
use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use capture_fixtures::dag_turn;
use std::rc::Rc;
use {
    aiperf_engine::capture::execute::capture::ConfiguredDispatcher,
    aiperf_engine::capture::execute::capture::RunCapture,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};

#[tokio::test]
async fn configured_dispatcher_context_overflow_is_independent_of_chat_and_raw_capture() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (status, error_message, expected_overflow) in [
                (
                    400_u16,
                    "This model's maximum context length is 4096 tokens.",
                    true,
                ),
                (413, "prompt is too long", true),
                // Harbor/litellm parity (oracle bf991e49): the vLLM and
                // Bedrock-via-proxy overflow phrasings classify too.
                (
                    400,
                    "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096 tokens.",
                    true,
                ),
                (
                    400,
                    "ValidationException: The input is too long for requested model",
                    true,
                ),
                (400, "provider unavailable", false),
                (413, "request payload is too large", false),
                (401, "provider unavailable", false),
                (403, "provider unavailable", false),
                (404, "provider unavailable", false),
                (429, "provider unavailable", false),
                (500, "provider unavailable", false),
            ] {
                for raw_enabled in [false, true] {
                    for chat_capture_enabled in [false, true] {
                        let app = axum::Router::new().route(
                            "/v1/chat/completions",
                            axum::routing::post(move || async move {
                                (
                                    http::StatusCode::from_u16(status).unwrap(),
                                    axum::Json(serde_json::json!({
                                        "error": error_message
                                    })),
                                )
                            }),
                        );
                        let listener =
                            tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                        let base = format!("http://{}", listener.local_addr().unwrap());
                        let server = tokio::task::spawn_local(async move {
                            axum::serve(listener, app).await.unwrap();
                        });
                        let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
                        let origin = clock.now_ns();
                        let capture = Rc::new(RunCapture::from_policy(
                            clock.clone(),
                            origin,
                            MetricsConfig::default(),
                            RunCapturePolicy {
                                is_raw_enabled: raw_enabled,
                                needs_live_record: false,
                                needs_adaptive_record: false,
                                is_exact_fold: false,
                                drops_agentic_overflow_records: false,
                            },
                            aiperf_engine::kernel::distributed_hooks::issuance_authority_from_env(),
                            Default::default(),
                        ));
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
                        let key = table.push(endpoint).unwrap();
                        let sink = aiperf_engine::transports::http::sink::TransportSink::new_multi_configured(
                            clock.clone(),
                            origin,
                            &[base],
                            "m",
                            Default::default(),
                        )
                        .unwrap()
                        .with_prepared_endpoints(Rc::new(table));
                        let sink = aiperf_engine::request::turn_execution::build_colocated_for_probe(
                            sink,
                            None,
                            clock.clone(),
                        );
                        let dispatcher =
                            ConfiguredDispatcher::new(sink, "m".to_string(), capture.clone());
                        dispatcher.reports.configure().unwrap();
                        dispatcher.reports.start().unwrap();
                        let mut turn = dag_turn(0, None, None);
                        turn.request_body = Some(
                            aiperf_core::segment_store::body_plan::RequestBody::Wire(
                                bytes::Bytes::from_static(
                                    br#"{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":2}"#,
                                ),
                            ),
                        );
                        turn.turn_index = 0;
                        turn.num_turns = 2;
                        turn.streaming = true;
                        turn.endpoint = aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
                            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                                key,
                                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
                            },
                        );
                        turn.response_capture = if chat_capture_enabled {
                            aiperf_core::model::exchange::transport::ResponseCapture::chat_message(
                                std::num::NonZeroU32::new(1 << 20).unwrap(),
                                std::num::NonZeroU32::new(4096).unwrap(),
                                None,
                            )
                        } else {
                            aiperf_core::model::exchange::transport::ResponseCapture::Auto
                        };
                        let uuid = turn.uuid;
                        let outcome = dispatcher
                            .dispatch_turn(
                                turn,
                                &NativeMetricsObserver::new(
                                    clock,
                                    origin,
                                    MetricsConfig::default(),
                                ),
                                &|_| {},
                            )
                            .await
                            .unwrap();
                        dispatcher.reports.seal_reports().await.unwrap();
                        dispatcher.execution_backend.shutdown().await.unwrap();
                        assert_ne!(outcome.terminal, ReplayTerminalStatus::Completed);
                        assert_eq!(
                            outcome.is_context_overflow(),
                            expected_overflow,
                            "status={status}, raw={raw_enabled}, chat={chat_capture_enabled}"
                        );
                        assert_eq!(
                            capture.context_overflow_for_probe().get(&uuid),
                            Some(&expected_overflow)
                        );
                        assert_eq!(
                            capture.raw_exchanges_for_probe().contains_key(&uuid),
                            raw_enabled
                        );
                        assert_eq!(outcome.chat_capture.is_some(), chat_capture_enabled);
                        if let Some(chat) = outcome.chat_capture {
                            let expected_failure = if expected_overflow {
                                aiperf_core::model::exchange::measure::DispatchFailure::ContextOverflow
                            } else {
                                aiperf_core::model::exchange::measure::DispatchFailure::Transport {
                                    kind: aiperf_core::model::exchange::measure::ErrorKind::Http,
                                    status: Some(status),
                                }
                            };
                            assert_eq!(chat.failure, Some(expected_failure));
                            assert!(chat.message.is_none());
                        }
                        server.abort();
                        let _ = server.await;
                    }
                }
            }
        })
        .await;
}
