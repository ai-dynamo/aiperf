// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native shadow-replay prepared issuer deadline proof.

use std::rc::Rc;

use aiperf_engine::runtime::extensions::AIPerfRegistry;
use aiperf_engine::runtime::streaming_execution::SynthesisAuthority;
use aiperf_engine::runtime::streaming_execution::integration_support::{
    ShadowReplayPreparedOperationParts, ShadowReplayPreparedOperationProbe,
};

/// Behavioral witness: a shadow_replay issuer built against a
/// prepared profile carrying an authored request deadline dispatches with
/// that deadline. A gated real socket receives the exact request, then remains
/// silent while SimClock proves pending just before, and Timeout at, 300ms.
#[test]
fn build_issuer_honors_the_prepared_timeout_contract() {
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::time::Duration;

    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;
    use aiperf_core::model::exchange::measure::ErrorKind;
    use aiperf_workloads::streaming::identity::LogicalReplayRunId;
    use aiperf_workloads::streaming::progress::StreamRunIdentity;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    // Authored requests must carry valid endpoint content: absence is refused
    // before dispatch, so it cannot witness the prepared transport deadline.
    const REQUEST_BODY: &[u8] = br#"{"model":"mock","messages":[{"role":"user","content":"hello"}],"max_completion_tokens":1,"stream":false}"#;
    // The socket remains live, but only the injected clock owns the deadline.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind gated server");
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let address = listener.local_addr().expect("gated server address");
    let url = format!("http://{address}");

    // Validate the endpoint through the real config path, then attach the
    // authored deadline to the prepared client (the field the issuer must
    // carry, registry.rs timeout_seconds -> total_timeout_ns).
    let run = aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "test".to_owned(),
        artifact_dir: std::path::PathBuf::new(),
        cfg: aiperf_core::config::model::BenchmarkConfig {
            endpoint: Some(
                serde_json::from_value(serde_json::json!({
                    "type": "chat",
                    "urls": [format!("{url}/v1")],
                    "url_strategy": "round_robin",
                    "streaming": false,
                    "use_legacy_max_tokens": false, "use_server_token_count": false,
                    "per_chunk_usage": false, "timeout_seconds": 21600.0,
                    "connection_reuse": "pooled", "ssl_verify": true,
                    "connection_limit": 2500, "keepalive_timeout": 300.0,
                    "download_video_content": false, "polling_interval_seconds": 0.1,
                    "extra": {}, "headers": {}, "http2": false,
                    "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference", "proxy_from_env": false
                }))
                .expect("endpoint decodes"),
            ),
            ..Default::default()
        },
        cli_command: None,
        label: "test".to_owned(),
        random_seed: None,
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    };
    let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin().expect("builtin registry");
    let mut profile =
        aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(&run, &endpoints)
            .expect("profile validates")
            .into_iter()
            .next()
            .expect("one profile");
    profile.client.total_timeout_ns = Some(300_000_000);

    let operation = ShadowReplayPreparedOperationProbe::new(ShadowReplayPreparedOperationParts {
        run_seed: run.random_seed.unwrap_or(0),
        run_identity: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x42; 32])),
        benchmark_id: run.benchmark_id.clone(),
        artifact_dir: run.artifact_dir.clone(),
        live_publisher: None,
        synthesis_authority: SynthesisAuthority::Unbound,
        max_actions: None,
        stop: aiperf_workloads::timing::StopConfig::default(),
        streams: serde_json::from_value(serde_json::json!({
            "reliability": {"partition_retry_limit": 3, "endpoint_retry_limit": 0, "export_retry_limit": 3, "retry_backoff_ms": 100, "partition_holes_before_admission_fence": null, "quarantines_before_admission_fence": null, "endpoint_failures_before_admission_fence": null},
                "items": [{
                "id": "replay",
                "source": {"id": "local", "config": {"root": "/tmp", "mode": {"kind": "finite"}, "suffix": ".parquet", "max_partition_bytes": 16777216, "max_scan_entries": 256}},
                "format": {"id": "baseten_trace"},
                "session_program": {"id": "conversation"},
                "limits": {"acquired_partitions": 4, "decoded_fragments": 64, "decoded_bytes": 1048576, "state_memory": 1048576, "state_disk": 0,
                "batch_freeze_interval_ms": 2000}
            }],
            "shadow_replay": {
                "stream": "replay",
                "actions": {"request": {"id": "scheduled_request"}},
                "time": {"mode": "relative"},
                "ordering": {"watermark": "source_order", "late": "drop"},
                "overload": {"mode": "backpressure"}
            }
        }))
        .expect("streams decode"),
        binding: Arc::new(aiperf_engine::request::http_execution::HttpNativeExecution::new(Arc::new(
            aiperf_engine::request::turn_execution::HttpExecutionFactory,
        ))),
        product_registry: Arc::new(AIPerfRegistry::empty_or_base()),
        transport_id: "http".to_owned(),
        endpoint_registry: endpoints,
        endpoint_profiles: Arc::new(vec![profile.clone()]),
        endpoint_urls: vec![format!("{url}/v1")],
        default_profile: profile,
        model: "mock".to_owned(),
        run_metadata: std::collections::BTreeMap::new(),
        restored: None,
    });

    let sim = Rc::new(SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let (issuer, executor, reports) = operation
        .build_issuer(
            clock.clone(),
            clock.now_ns(),
            aiperf_workloads::timing::StopConfig::default(),
        )
        .expect("build issuer");
    let turn = aiperf_workloads::multiturn::authored_turn(
        aiperf_workloads::multiturn::AuthoredTurnStamp {
            session_id: "s1".to_owned(),
            correlation_id: "s1".to_owned(),
            turn_index: 0,
            planned_turns: 1,
            is_owner_managed: false,
        },
        aiperf_workloads::multiturn::AuthoredTurn {
            endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
                aiperf_core::model::exchange::credit::PreparedEndpointReference {
                    key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                    endpoint_id: aiperf_core::registry::EndpointId::new("chat").expect("chat id"),
                },
            ),
            request_body: Some(aiperf_core::segment_store::body_plan::RequestBody::wire(
                bytes::Bytes::from_static(REQUEST_BODY),
            )),
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            effective_model: None,
            input_length: 1,
            max_output_tokens: 1,
            is_streaming: false,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        },
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid::Uuid::from_u128(1),
    );
    let uuid = turn.uuid;
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime"),
        async {
            let listener = tokio::net::TcpListener::from_std(listener).expect("async listener");
            let (body_received, received_body) = tokio::sync::oneshot::channel();
            let (release, response_gate) = tokio::sync::oneshot::channel();
            let server = tokio::task::spawn_local(async move {
                let (mut stream, _) = listener.accept().await.expect("issuer socket");
                let mut byte = [0_u8; 4096];
                let mut head = Vec::new();
                while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                    let n = stream.read(&mut byte).await.expect("request head");
                    assert_ne!(n, 0, "complete HTTP head required");
                    head.extend_from_slice(&byte[..n]);
                    assert!(head.len() <= 16 * 1024, "bounded request head");
                }
                let body_start = head.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
                let mut body = head.split_off(body_start);
                while body.len() < REQUEST_BODY.len() {
                    let n = stream.read(&mut byte).await.expect("request body");
                    assert_ne!(n, 0, "complete request body required");
                    body.extend_from_slice(&byte[..n]);
                }
                body_received.send(body).expect("body witness receiver");
                response_gate.await.expect("response release");
                // A response is possible only after the timeout was observed.
                let _ = stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                    .await;
            });
            let (completed, mut received) = tokio::sync::oneshot::channel();
            assert!(
                issuer.issue_turn(
                    turn,
                    0,
                    None,
                    Box::new(move |_, outcome| {
                        Box::pin(async move {
                            completed
                                .send(outcome.clone())
                                .expect("completion receiver");
                        })
                    })
                ),
                "prepared issuer accepts the request"
            );
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(2), received_body)
                    .await
                    .expect("live request dispatch watchdog")
                    .expect("request body"),
                REQUEST_BODY,
                "the deadline proof dispatches the exact valid chat body"
            );
            assert_eq!(
                sim.next_event_time(),
                Some(300_000_000),
                "the prepared deadline must be armed before any time advance"
            );
            sim.advance_to(299_999_999);
            assert!(
                futures::poll!(&mut received).is_pending(),
                "deadline must not fire early"
            );
            sim.advance_to(300_000_000);
            let outcome = tokio::time::timeout(Duration::from_secs(2), received)
                .await
                .expect("timeout completion watchdog")
                .expect("original dispatch completes");
            assert_eq!(sim.now_ns(), 300_000_000);
            assert!(
                !server.is_finished(),
                "server must not have responded before the deadline"
            );
            let sealed = reports.seal_reports().await;
            let drained = executor.drain_records(clock.now_ns());
            let shutdown = executor.shutdown().await;
            sealed.expect("original report owners seal before record extraction");
            shutdown.expect("executor shuts down after its reports join");
            let records = drained.expect("sealed native records");
            assert_eq!(records.len(), 1, "one original request record");
            let (record_uuid, record) = &records[0];
            assert_eq!(*record_uuid, uuid);
            assert_eq!(
                outcome.terminal,
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed
            );
            assert!(record.errored);
            assert!(
                !record.canceled,
                "a transport deadline is not caller cancellation"
            );
            let kind = record.error_details.as_ref().map(|error| error.kind);
            assert_eq!(
                kind,
                Some(ErrorKind::Timeout),
                "the issuer must dispatch with the prepared 300ms deadline"
            );
            assert_eq!(
                record.end_ns, 300_000_000,
                "record preserves the exact deadline"
            );
            release.send(()).expect("release response after deadline");
            server.await.expect("gated server joins");
        },
    );
}
