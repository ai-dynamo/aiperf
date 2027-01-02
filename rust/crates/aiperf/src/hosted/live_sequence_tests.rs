// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Same resolved document through native HTTP execution and the public seam.

use crate::hosted::scheduled_tests::zero_delay_host;
use crate::hosted::*;
use std::{collections::BTreeMap, sync::Arc};

struct MockServer {
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    address: std::net::SocketAddr,
}
impl Drop for MockServer {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            thread.join().expect("mock-server thread");
        }
    }
}
impl MockServer {
    fn new(recorder: Arc<aiperf_mock_server::request::recorder::RequestRecorder>) -> Self {
        let (ready, address) = std::sync::mpsc::sync_channel(1);
        let (stop, shutdown) = tokio::sync::oneshot::channel();
        let thread = std::thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async move {
                    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let address = listener.local_addr().unwrap();
                    let state = aiperf_mock_server::app::build_state_with_recorder(
                        aiperf_mock_server::MockServerConfig {
                            fast: true,
                            no_tokenizer: true,
                            record_request_bodies: true,
                            ..Default::default()
                        }
                        .apply_flags(),
                        Some(recorder),
                    )
                    .expect("mock-server state builds");
                    let router = aiperf_mock_server::build_router(state);
                    ready.send(address).unwrap();
                    axum::serve(listener, router.into_make_service())
                        .with_graceful_shutdown(async {
                            let _ = shutdown.await;
                        })
                        .await
                        .unwrap();
                });
        });
        Self {
            stop: Some(stop),
            thread: Some(thread),
            address: address.recv().expect("mock-server readiness"),
        }
    }
}

#[test]
fn live_and_seam_have_equal_nontrivial_request_sequences() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("requests.jsonl");
    std::fs::write(
        &source,
        concat!(
            "{\"raw_token_ids\":[11,12],\"output_length\":2}\n",
            "{\"raw_token_ids\":[21,22,23],\"output_length\":3}\n",
            "{\"raw_token_ids\":[31,32,33,34],\"output_length\":4}\n",
        ),
    )
    .unwrap();
    let recorded = root.path().join("live.jsonl");
    let recorder = Arc::new(
        aiperf_mock_server::request::recorder::RequestRecorder::open(
            recorded.to_str().unwrap(),
            Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer),
            true,
        )
        .unwrap(),
    );
    let server = MockServer::new(recorder.clone());
    let document = serde_json::json!({
        "schemaVersion": "2.0",
        "randomSeed": 17,
        "benchmark": {
            "model": "mock-model", "endpoint": {"type": "nvext_token_data", "url": format!("http://{}", server.address)},
            "tokenizer": {"name": "builtin"},
            "server_metrics": {"enabled": false, "discovery": {"mode": "disabled"}},
            "dataset": {"type": "file", "format": "single_turn", "path": source, "sampling": "sequential", "options": {}},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 3},
            "artifacts": {"dir": root.path().join("artifacts")}
        }
    }).to_string();
    let prepared = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&document),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap_or_else(|e| panic!("prepare: {e:?}"));
    // The live side executes the EXACT resolved document, not a reconstructed
    // list of HTTP requests or a different hand-built workload plan.
    let run = prepared.resolved_run().run.clone();
    let live = aiperf_engine::runtime::application::Application::stock(
        aiperf_results::report::io::distribution_identity::DistributionIdentity::current_image(),
    )
    .unwrap()
    .handle_v2(
        aiperf_engine::runtime::application::EnvelopeV2 {
            protocol_version: 2,
            operation: aiperf_engine::runtime::application::OperationV2::Execute,
            run,
        },
        &aiperf_engine::kernel::event_writer::Sequencer::default(),
        None,
    );
    assert_eq!(live.exit_code, 0, "native live run: {:?}", live.response);
    recorder.close();
    drop(server);
    let bodies = std::fs::read_to_string(format!("{}.bodies.jsonl", recorded.display())).unwrap();
    let live_sequence: Vec<_> = bodies
        .lines()
        .map(|line| {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(row["status"], 200, "live request failed: {row}");
            let body = &row["request_body"];
            // Use the token-native dialect's actual input, never placeholder
            // messages or a text-only endpoint that cannot transmit these ids.
            let prompt = body["nvext"]["token_data"]
                .as_array()
                .expect("raw token prompt on live wire");
            assert!(
                !prompt.is_empty(),
                "live input tokens must actually cross HTTP: {body}"
            );
            (
                body["model"].as_str().unwrap().to_owned(),
                prompt
                    .iter()
                    .map(|id| id.as_u64().unwrap() as u32)
                    .collect::<Vec<_>>(),
                body["max_tokens"].as_u64().unwrap() as u32,
            )
        })
        .collect();
    let mut work = prepared
        .participant(HostDisclosure {
            label: "A2d fixed-latency fake engine".into(),
            facts: BTreeMap::new(),
        })
        .unwrap();
    let output = work
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let mut output = zero_delay_host(output, &mut work);
    let mut now = 0;
    let mut ledger = LedgerDigestBuilder::new();
    let mut seam_sequence = Vec::new();
    for _ in 0..20 {
        assert!(output.cancels.is_empty());
        let mut facts = Vec::new();
        for request in output.submits {
            seam_sequence.push((
                request.model.as_str().to_owned(),
                request.prompt.ids.to_vec(),
                request.max_output_tokens,
            ));
            let arrival = now;
            let end = SimInstant::from_nanos(now + 100);
            for token in 0..request.max_output_tokens {
                facts.push(Observation::Token {
                    id: request.id,
                    at: end,
                    token_id: 1000 + token,
                });
            }
            facts.push(Observation::Terminal {
                id: request.id,
                at: end,
                status: TerminalStatus::Completed,
                echo: TerminalEcho {
                    arrival: SimInstant::from_nanos(arrival),
                    input_tokens: request.prompt.ids.len() as u32,
                },
                usage: Usage::default(),
                cause: None,
            });
            ledger
                .record(
                    request.id,
                    TerminalStatus::Completed,
                    end,
                    request.max_output_tokens,
                )
                .unwrap();
        }
        if work.is_finished() {
            break;
        }
        now = if facts.is_empty() {
            output
                .next_wakeup
                .expect("unfinished work must have an engine effect or timer")
                .as_nanos()
        } else {
            now + 100
        };
        output = work
            .step(StepInput {
                now: SimInstant::from_nanos(now),
                observations: &facts,
                halt: None,
            })
            .unwrap();
        output = zero_delay_host(output, &mut work);
    }
    assert!(work.is_finished());
    let report = work
        .finish(
            ledger.finish(),
            EngineEvidence {
                format: "fixed-latency".into(),
                body: serde_json::json!({"latency_ns":100}),
            },
        )
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    assert_eq!(report.ledger().by_status, [3, 0, 0, 0]);
    assert_eq!(
        live_sequence.len(),
        3,
        "empty/partial live sequence is not equivalence"
    );
    assert_ne!(
        live_sequence[0], live_sequence[1],
        "fixture must expose ordering errors"
    );
    assert_eq!(
        live_sequence, seam_sequence,
        "same document: live HTTP wire versus fake engine submissions"
    );
}
