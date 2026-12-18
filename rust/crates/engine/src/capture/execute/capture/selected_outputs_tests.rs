// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual HTTP framing/parser/reducer → capture → rooted selected-output controls.

use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::distributed::DirectIssuanceAuthority;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_results::records::selected_outputs::FragmentPresence;
use aiperf_workloads::timing::PhaseKind;
use bytes::Bytes;
use serde_json::{Value, json};
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::MetricsStorageMode,
    aiperf_core::model::metrics::Phase,
};
use {
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_results::records::writers::OutputsWallClock,
};
use {
    aiperf_core::request_execution::dispatch::MeasuredContext,
    aiperf_core::request_execution::dispatch::MeasuredOutcome,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::ReadyRequestReport,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
};

use crate::capture::execute::capture_service::RunCapturePolicy;
use crate::kernel::selected_outputs::SelectedOutputCapture;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::fsio::results_root::PreparedResultsRoot;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_workloads::scheduling::phase_identity::PhaseIdentity;
use {
    crate::capture::execute::capture::CapturePhaseProcessor,
    crate::capture::execute::capture::RunCapture,
};
use {
    crate::kernel::output_worker::OutputWorker, crate::kernel::output_worker::OutputWorkerHandle,
    crate::transports::http::sink::RecordReplayRequest,
    crate::transports::http::sink::TransportSink,
    crate::transports::http::sink::TransportSinkConfig,
};

const FLAT: &str = "R1C1R2C2🙂\n\"\\é";
const VISIBLE: &str = "C1C2🙂\n\"\\é";
const EPOCH: i64 = 1_700_000_000_000_000_000;

fn config() -> MetricsConfig {
    MetricsConfig {
        use_server_token_count: true,
        run_capabilities: Capabilities::STREAMING
            | Capabilities::OUTPUT_TOKENS
            | Capabilities::TOKENIZES_INPUT
            | Capabilities::REASONING,
        ..MetricsConfig::default()
    }
}

fn artifacts(contract: ProfileArtifactContract, enabled: bool) -> ArtifactSpec {
    ArtifactSpec {
        profile_contract: Some(contract),
        outputs_path: enabled.then(|| PathBuf::from("outputs.json")),
        ..ArtifactSpec::default()
    }
}

fn selected(
    root: Arc<PreparedResultsRoot>,
    output: OutputWorkerHandle,
) -> Rc<SelectedOutputCapture> {
    let clock =
        OutputsWallClock::at_run_origin(&UtcMonotonicAnchor::new(EPOCH, 0, 0).unwrap(), 0).unwrap();
    SelectedOutputCapture::prepare(
        Some(root),
        &artifacts(ProfileArtifactContract::AgentX1_0_12, true),
        Some(clock),
        config(),
        true,
        FragmentPresence::Present,
        output,
    )
    .unwrap()
    .unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn selected_worker_input_adopts_only_a_same_run_processor_writer() {
    fn assert_send<T: Send>() {}
    assert_send::<crate::kernel::selected_outputs::SelectedOutputsWorkerInput>();
    let root = tempfile::tempdir().unwrap();
    let prepared = Arc::new(PreparedResultsRoot::prepare(root.path()).unwrap());
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let foreign = OutputWorker::start_for_clock(true).unwrap();
    let target = selected(prepared, worker.handle());
    let input = target.worker_input();
    assert!(input.prepare_on(foreign.handle()).is_err());
    let local = worker.handle().inline_writer();
    let source = input.prepare_on(local.clone()).unwrap();
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = capture(clock.clone(), Some(source.clone()), true);
    let phase = processor(capture.clone());
    let turn = super::tests::dag_turn(0, None, None);
    let credit = turn.to_issued_credit(0, 0, None);
    phase.on_issue(&credit);
    let context = capture.begin(&turn);
    let (result, ingest) = producer(clock, turn.uuid, &context).await;
    let (outcome, receipt) =
        capture_operation_and_report(&capture, turn.uuid, result, ingest).unwrap();
    phase.process(&credit, &outcome).await.unwrap();
    receipt.await.unwrap().unwrap();
    let drained = source.close_shard().unwrap().drain().await.unwrap();
    local.finish_inline_writer().unwrap();
    let receipt = target.absorb_shard(drained).await.unwrap();
    assert_eq!(receipt.accepted_records, 1);
    target.finish().await.unwrap().unwrap();
    worker.shutdown().await.unwrap();
    foreign.shutdown().await.unwrap();
    let document: Value =
        serde_json::from_slice(&std::fs::read(root.path().join("outputs.json")).unwrap()).unwrap();
    let rows = document["data"].as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["response_text"], FLAT);
}

#[tokio::test(flavor = "current_thread")]
async fn selected_issue_authority_does_not_open_a_coordinator_writer_or_override_policy() {
    let root = tempfile::tempdir().unwrap();
    let prepared = Arc::new(PreparedResultsRoot::prepare(root.path()).unwrap());
    let output = OutputWorker::start_for_clock(true).unwrap();
    let target = selected(prepared, output.handle());
    let input = target.worker_input();
    let capture = capture(Rc::new(SimClock::new()), None, true);
    let mut turn = super::tests::dag_turn(0, None, None);
    assert!(!capture.issue(&turn).is_selected_text_authorized);
    capture.authorize_selected_output_issues(&input);
    assert!(capture.selected_outputs.is_none());
    let issue = capture.issue(&turn);
    assert!(issue.is_selected_text_authorized);
    assert!(issue.context.report.response_capture);
    turn.data_policy = TurnDataPolicy::restricted_transient();
    let restricted = capture.issue(&turn);
    assert!(!restricted.is_selected_text_authorized);
    assert!(!restricted.context.report.response_capture);
    // Retained coordinators do not own a spool, but their worker report still
    // needs the authoritative snapshot for processor-side selected submission.
    let retained = self::capture(Rc::new(SimClock::new()), None, false);
    retained.authorize_selected_output_issues(&input);
    let retained_issue = retained.issue(&super::tests::dag_turn(0, None, None));
    assert_eq!(
        retained_issue.context.report.ingest,
        aiperf_core::request_execution::dispatch::IngestDemand::Snapshot
    );
    // Only the target prepared above owns a spool; issuing authorization never
    // added another producer to the selected-output census.
    assert!(target.finish().await.unwrap().is_none());
    output.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn native_issue_authority_preserves_policy_without_opening_a_writer() {
    let capture = capture(Rc::new(SimClock::new()), None, true);
    let mut turn = super::tests::dag_turn(0, None, None);
    assert!(!capture.issue(&turn).context.report.response_capture);
    capture.authorize_native_output_issues();
    assert!(capture.record_lane.is_none());
    assert!(capture.selected_outputs.is_none());
    let issue = capture.issue(&turn);
    assert!(issue.context.report.response_capture);
    assert!(!issue.context.report.raw_exchange);
    assert!(!issue.is_selected_text_authorized);
    turn.data_policy = TurnDataPolicy::restricted_transient();
    assert!(!capture.issue(&turn).context.report.response_capture);
}

fn capture(
    clock: Rc<dyn Clock>,
    selected: Option<Rc<SelectedOutputCapture>>,
    fold: bool,
) -> Rc<RunCapture> {
    Rc::new(
        RunCapture::from_policy(
            clock,
            0,
            config(),
            RunCapturePolicy {
                is_raw_enabled: false,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold: fold,
                drops_agentic_overflow_records: false,
            },
            Rc::new(DirectIssuanceAuthority::new()),
            HashMap::new(),
        )
        .with_selected_outputs(selected),
    )
}

fn processor(capture: Rc<RunCapture>) -> CapturePhaseProcessor {
    CapturePhaseProcessor {
        capture,
        phase: Phase::Profiling,
        identity: PhaseIdentity {
            phase_index: 0,
            authored_phase_index: Some(0),
            phase_name: "profiling".into(),
            phase_kind: PhaseKind::Profiling,
            profiling_index: Some(0),
        },
        has_credit_timestamp: true,
        fanout: None,
    }
}

async fn producer(
    clock: Rc<dyn Clock>,
    uuid: uuid::Uuid,
    context: &MeasuredContext,
) -> (
    aiperf_core::request_execution::dispatch::DispatchResult,
    ReadyRequestReport,
) {
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut endpoints = PreparedEndpointTable::new();
    let reference = PreparedEndpointReference {
        key: endpoints.push(endpoint).unwrap(),
        endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
    };
    let sink = TransportSink::new_multi_configured(
        clock.clone(),
        0,
        &["http://127.0.0.1:1".into()],
        "m",
        TransportSinkConfig::default(),
    )
    .unwrap()
    .with_prepared_endpoints(Rc::new(endpoints));
    sink.set_run_origin(0);
    let frames = [
        (5_000_000, json!({"choices":[{"index":0,"delta":{"reasoning_content":"R1","content":"C1"}}]}).to_string()),
        (8_000_000, json!({"choices":[{"index":0,"delta":{"reasoning_content":"R2","content":"C2🙂\n\"\\é"}}]}).to_string()),
        (10_000_000, json!({"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":14,
            "completion_tokens_details":{"reasoning_tokens":3}}}).to_string()),
        (12_000_000, "[DONE]".to_string()),
    ];
    let wire = frames
        .iter()
        .map(|(_, data)| format!("data: {data}\r\n\r\n"))
        .collect::<String>();
    // A one-byte transport chunk splits UTF-8, JSON and CRLF framing. Only
    // timestamps are injected after the genuine framer has decoded messages.
    let chunks = wire
        .as_bytes()
        .iter()
        .map(|byte| {
            Ok::<_, aiperf_core::model::exchange::measure::ErrorDetails>(Bytes::copy_from_slice(&[
                *byte,
            ]))
        })
        .collect::<Vec<_>>();
    let mut messages = Vec::new();
    aiperf_core::transport_http_wire::sse::read_sse(
        futures::stream::iter(chunks),
        clock.clone(),
        aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
        |message| messages.push(message),
    )
    .await
    .unwrap();
    assert_eq!(messages.len(), frames.len());
    let mut record = RequestRecord::started(1_000_000);
    record.status = Some(200);
    record.recv_start_ns = Some(2_000_000);
    record.end_ns = Some(20_000_000);
    for (mut message, (at, _)) in messages.into_iter().zip(frames) {
        message.perf_ns = at;
        record.responses.push(Response::Sse(message));
    }
    let observer = NativeMetricsObserver::new(clock, 0, config());
    aiperf_core::request_execution::measure::begin_measured_request(&observer, uuid, context);
    let mut report =
        PendingRequestReport::new(uuid, context.report, context.control_policy.clone());
    let result = Box::pin(sink.replay_record(
        &observer,
        RecordReplayRequest {
            uuid,
            endpoint: &reference,
            model: "m",
            request_body: None,
            request_path: "/v1/chat/completions",
            record,
        },
        context.input_length,
        &mut report,
    ))
    .await
    .unwrap();
    let ready =
        aiperf_core::request_execution::measure::complete_request_report(&observer, &mut report)
            .await
            .unwrap();
    let ingest = ready.ingest.as_ref().unwrap();
    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
    assert_eq!(result.outcome.response_text, FLAT);
    assert_eq!(
        result.outcome.model_response.content.as_deref(),
        Some(VISIBLE)
    );
    assert_eq!(
        result.outcome.model_response.reasoning.as_deref(),
        Some("R1R2")
    );
    assert_eq!(ingest.last_response_end_ns(), 12_000_000);
    assert_eq!(ingest.last_content_ns, Some(8_000_000));
    assert_eq!(ingest.end_ns, 20_000_000);
    (result, ready)
}

fn capture_operation_and_report(
    capture: &Rc<RunCapture>,
    uuid: uuid::Uuid,
    result: aiperf_core::request_execution::dispatch::DispatchResult,
    ready: ReadyRequestReport,
) -> anyhow::Result<(
    aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    tokio::sync::oneshot::Receiver<
        Result<
            aiperf_core::request_execution::dispatch::ReportCompletionReceipt,
            aiperf_core::request_execution::dispatch::RequestReportError,
        >,
    >,
)> {
    let outcome = capture.capture_terminal_dispatch(
        uuid,
        Ok(MeasuredOutcome {
            uuid,
            settlement: ready.settlement,
            observations: None,
            control: ready.control,
            result: Ok(result),
        }),
    )?;
    let (accepted, receipt) = tokio::sync::oneshot::channel();
    capture.accept_report(RequestReportDelivery {
        uuid,
        result: Ok(ready),
        accepted,
    })?;
    Ok((outcome, receipt))
}

#[tokio::test(flavor = "current_thread")]
async fn paired_processor_spools_obey_revoke_before_and_after_publication_commit() {
    use crate::capture::execute::capture::RecordDisposition;
    use aiperf_core::clock::RealClockAnchor;
    use aiperf_core::request_execution::credit::CreditIssue;
    use {
        crate::capture::execute::capture_service::processors::ProcessorSet,
        crate::capture::execute::capture_service::processors::WorkerCaptureRecipe,
    };
    use {
        aiperf_core::fsio::results_root::PublicationAbort,
        aiperf_core::fsio::results_root::PublicationTestPoint,
        aiperf_core::fsio::results_root::SelectedPublicationStatus,
    };

    for (fold, after_commit) in [(true, false), (true, true), (false, false), (false, true)] {
        let dir = tempfile::tempdir().unwrap();
        let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
        let output = OutputWorker::start().unwrap();
        let selected = selected(root, output.handle());
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let coordinator = capture(clock.clone(), Some(selected.clone()), fold);
        let phase = processor(coordinator.clone());
        let mut processors = ProcessorSet::spawn(
            (0..2)
                .map(|worker| {
                    (
                        format!("aiperf-publication-{worker}-records"),
                        WorkerCaptureRecipe {
                            anchor: RealClockAnchor::now(),
                            origin_ns: 0,
                            metrics_config: config(),
                            policy: RunCapturePolicy {
                                is_raw_enabled: false,
                                needs_live_record: false,
                                needs_adaptive_record: false,
                                is_exact_fold: fold,
                                drops_agentic_overflow_records: false,
                            },
                            lane_paths: Default::default(),
                            output: output.handle(),
                            selected: Some(selected.worker_input()),
                            profile_contract: ProfileArtifactContract::AgentX1_0_12,
                            worker_label: Arc::from(format!("processor-{worker}")),
                            prefix_cache_lookup: None,
                            live: None,
                            accuracy_associations: None,
                            forwarded: None,
                        },
                    )
                })
                .collect(),
        )
        .unwrap();
        let destinations = processors.destinations();
        // Populate actual processor-thread-owned spools through the parser,
        // report delivery and terminal join, not direct record submission.
        for (worker, destination) in destinations.iter().enumerate() {
            let mut turn = super::tests::dag_turn(0, None, None);
            turn.uuid = uuid::Uuid::from_u128(worker as u128 + 1);
            turn.turn_index = 0;
            turn.num_turns = 1;
            turn.max_output_tokens = 32;
            turn.streaming = true;
            turn.endpoint = TurnEndpoint::Prepared(PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            });
            let credit = turn.to_issued_credit((1 - worker) as u64, 0, None);
            phase.on_issue(&credit);
            let custody = processors.issue(coordinator.issue(&turn)).unwrap();
            custody.forward(worker).unwrap();
            let fixture = capture(clock.clone(), Some(selected.clone()), fold);
            let context = fixture.begin(&turn);
            assert!(context.report.response_capture);
            let (result, ready) = producer(clock.clone(), turn.uuid, &context).await;
            let retained = ready.ingest.clone().unwrap();
            let settlement = ready.settlement;
            let control = ready.control;
            let (accepted, receipt) = tokio::sync::oneshot::channel();
            destination
                .deliver(RequestReportDelivery {
                    uuid: turn.uuid,
                    result: Ok(ready),
                    accepted,
                })
                .unwrap();
            assert!(
                processors
                    .disposition(
                        &custody,
                        RecordDisposition {
                            credit,
                            outcome: result.outcome,
                            phase: phase.phase,
                            identity: phase.identity.clone(),
                            has_credit_timestamp: true,
                            settlement: Some(settlement),
                            control: Some(control),
                            retry_of: None,
                        }
                    )
                    .unwrap()
                    .is_none()
            );
            receipt.await.unwrap().unwrap();
            if !fold {
                destination
                    .transfer_records(vec![(turn.uuid, retained)])
                    .unwrap();
            }
        }
        let outcomes = processors.seal().await.unwrap();
        let pending = outcomes
            .into_iter()
            .map(|outcome| outcome.selected.unwrap())
            .collect();
        drop(destinations);
        processors.join().unwrap();
        let receipts = crate::kernel::selected_outputs::finish_output_census(
            2,
            Some(&selected),
            pending,
            &[],
            false,
        )
        .await
        .unwrap();
        assert_eq!(receipts.len(), 2);
        assert!(receipts.iter().all(|receipt| receipt.accepted_records == 1));
        assert!(!dir.path().join("outputs.json").exists());
        let point = if after_commit {
            PublicationTestPoint::AfterCommit
        } else {
            PublicationTestPoint::BeforeCommit
        };
        let (entered, release) = output.handle().publication_gate_for_test(point);
        let finish = selected.finish();
        tokio::pin!(finish);
        tokio::select! {
            gate = entered => gate.unwrap(),
            result = &mut finish => panic!("publication missed gate: {result:?}"),
        }
        assert_eq!(
            selected.abort(),
            if after_commit {
                PublicationAbort::CommitAlreadyStarted
            } else {
                PublicationAbort::Revoked
            }
        );
        release.send(()).unwrap();
        let error = finish.await.unwrap_err();
        if after_commit {
            assert!(
                error
                    .to_string()
                    .contains("committed artifact receipt retained")
            );
        }
        assert_eq!(output.handle().pending_selected_for_test(), 0);
        if after_commit {
            let receipt = selected.publication_receipt().unwrap();
            assert_eq!(receipt.status, SelectedPublicationStatus::Published);
            let document: Value =
                serde_json::from_slice(&std::fs::read(receipt.path).unwrap()).unwrap();
            let rows = document["data"].as_array().unwrap();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0]["session_num"], 0);
            assert_eq!(rows[1]["session_num"], 1);
            for row in rows {
                assert_eq!(row["response_text"], FLAT);
                assert_eq!(row["request_start_ns"], EPOCH + 1_000_000);
                assert_eq!(row["request_end_ns"], EPOCH + 12_000_000);
                assert_eq!(row["metrics"]["request_latency"], 7.0);
                assert_eq!(row["metrics"]["input_sequence_length"], 7);
                assert!(
                    row["x_request_id"]
                        .as_str()
                        .is_some_and(|id| !id.is_empty())
                );
            }
            assert_ne!(rows[0]["x_request_id"], rows[1]["x_request_id"]);
        } else {
            assert_eq!(
                selected.publication_status(),
                SelectedPublicationStatus::Revoked
            );
            assert!(selected.publication_receipt().is_none());
            assert!(!dir.path().join("outputs.json").exists());
        }
        assert!(output.shutdown().await.is_err());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn actual_split_frame_producer_to_retained_and_fold_capture_preserves_interleaving_and_end() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for fold in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
                let output = OutputWorker::start().unwrap();
                let selected = selected(root, output.handle());
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let capture = capture(clock.clone(), Some(selected.clone()), fold);
                let processor = processor(capture.clone());
                let mut turn = super::tests::dag_turn(0, None, None);
                turn.turn_index = 0;
                turn.num_turns = 1;
                turn.max_output_tokens = 32;
                turn.streaming = true;
                turn.endpoint = TurnEndpoint::Prepared(PreparedEndpointReference {
                    key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                    endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
                });
                let credit = turn.to_issued_credit(0, 0, None);
                processor.on_issue(&credit);
                let context = capture.begin(&turn);
                assert_ne!(
                    context.report.ingest,
                    aiperf_core::request_execution::dispatch::IngestDemand::None
                );
                let (result, ingest) = producer(clock, turn.uuid, &context).await;
                let expected_tokens = ingest.ingest.as_ref().unwrap().tokens;
                let (_, release) = output.handle().gate_for_test().await.unwrap();
                let (outcome, receipt) =
                    capture_operation_and_report(&capture, turn.uuid, result, ingest).unwrap();
                processor.process(&credit, &outcome).await.unwrap();
                receipt.await.unwrap().unwrap();
                assert!(capture.selected_text_authority.borrow().is_empty());
                if !fold {
                    let native = CapturedModelOutput::from_parts(FLAT, Some("R1R2"));
                    assert_eq!(
                        capture.outputs.borrow().get(&turn.uuid),
                        Some(&native),
                        "retained Native fields survive, selected-only flat text does not"
                    );
                } else {
                    assert!(capture.outputs.borrow().is_empty());
                }
                assert!(capture.raw_exchanges.borrow().is_empty());
                assert_eq!(output.handle().backlog().pending_records, 1);
                assert!(tokio::spawn(async { true }).await.unwrap());
                assert!(!dir.path().join("outputs.json").exists());
                release.send(false).unwrap();
                selected.finish().await.unwrap().unwrap();
                output.shutdown().await.unwrap();
                let bytes = std::fs::read(dir.path().join("outputs.json")).unwrap();
                let document: Value = serde_json::from_slice(&bytes).unwrap();
                let row = &document["data"][0];
                assert_eq!(document["data"].as_array().unwrap().len(), 1);
                assert_eq!(row["response_text"], FLAT);
                assert_eq!(row["request_start_ns"], EPOCH + 1_000_000);
                assert_eq!(row["request_end_ns"], EPOCH + 12_000_000);
                assert_eq!(row["metrics"]["request_latency"], 7.0);
                assert_eq!(
                    row["metrics"]["input_sequence_length"].as_u64(),
                    expected_tokens.input
                );
                assert_eq!(
                    row["metrics"]["output_token_count"].as_u64(),
                    expected_tokens.output
                );
                assert_eq!(
                    row["metrics"]["output_sequence_length"].as_u64(),
                    expected_tokens.output_sequence_length()
                );
                assert!(!dir.path().join("raw.jsonl").exists());
            }
        })
        .await;
}

/// Sketch admission control: with the run-resolved storage policy actually
/// in Sketch mode (not the exact-fold flag), the capture folds and still
/// feeds the selected spool at the terminal join — the row keeps text,
/// wall-clock times and typed token counts, and the staged text is dropped
/// with the record. The records-level kernel equality under Sketch is proven
/// in the tests for `aiperf_results::records::selected_outputs`.
#[tokio::test(flavor = "current_thread")]
async fn actual_sketch_storage_fold_feeds_selected_spool_preserving_row() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let sketch = MetricsConfig {
                storage_mode: MetricsStorageMode::Sketch { compression: 100.0 },
                ..config()
            };
            let dir = tempfile::tempdir().unwrap();
            let root = Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap());
            let clock =
                OutputsWallClock::at_run_origin(&UtcMonotonicAnchor::new(EPOCH, 0, 0).unwrap(), 0)
                    .unwrap();
            let output = OutputWorker::start().unwrap();
            let selected = SelectedOutputCapture::prepare(
                Some(root),
                &artifacts(ProfileArtifactContract::AgentX1_0_12, true),
                Some(clock),
                sketch.clone(),
                true,
                FragmentPresence::Present,
                output.handle(),
            )
            .unwrap()
            .unwrap();
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let capture = Rc::new(
                RunCapture::from_policy(
                    clock.clone(),
                    0,
                    sketch,
                    RunCapturePolicy {
                        is_raw_enabled: false,
                        needs_live_record: false,
                        needs_adaptive_record: false,
                        // NOT exact-fold: the fold must come from the sketch
                        // storage policy itself (`metrics_only`).
                        is_exact_fold: false,
                        drops_agentic_overflow_records: false,
                    },
                    Rc::new(DirectIssuanceAuthority::new()),
                    HashMap::new(),
                )
                .with_selected_outputs(Some(selected.clone())),
            );
            assert!(
                capture.folds_records(),
                "sketch storage must select the real fold/discard mode"
            );
            let processor = processor(capture.clone());
            let mut turn = super::tests::dag_turn(0, None, None);
            turn.turn_index = 0;
            turn.num_turns = 1;
            turn.max_output_tokens = 32;
            turn.streaming = true;
            turn.endpoint = TurnEndpoint::Prepared(PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            });
            let credit = turn.to_issued_credit(0, 0, None);
            processor.on_issue(&credit);
            let context = capture.begin(&turn);
            assert_ne!(
                context.report.ingest,
                aiperf_core::request_execution::dispatch::IngestDemand::None
            );
            let (result, ingest) = producer(clock, turn.uuid, &context).await;
            let expected_tokens = ingest.ingest.as_ref().unwrap().tokens;
            let (outcome, receipt) =
                capture_operation_and_report(&capture, turn.uuid, result, ingest).unwrap();
            processor.process(&credit, &outcome).await.unwrap();
            receipt.await.unwrap().unwrap();
            assert!(capture.selected_text_authority.borrow().is_empty());
            assert!(
                capture.outputs.borrow().is_empty(),
                "the fold drops the staged text after the spool consumed it"
            );
            selected.finish().await.unwrap().unwrap();
            output.shutdown().await.unwrap();
            let bytes = std::fs::read(dir.path().join("outputs.json")).unwrap();
            let document: Value = serde_json::from_slice(&bytes).unwrap();
            let row = &document["data"][0];
            assert_eq!(document["data"].as_array().unwrap().len(), 1);
            assert_eq!(row["response_text"], FLAT);
            assert_eq!(row["request_start_ns"], EPOCH + 1_000_000);
            assert_eq!(row["request_end_ns"], EPOCH + 12_000_000);
            assert_eq!(row["metrics"]["request_latency"], 7.0);
            assert_eq!(
                row["metrics"]["input_sequence_length"].as_u64(),
                expected_tokens.input
            );
            assert_eq!(
                row["metrics"]["output_token_count"].as_u64(),
                expected_tokens.output
            );
            assert_eq!(
                row["metrics"]["output_sequence_length"].as_u64(),
                expected_tokens.output_sequence_length()
            );
            assert!(!dir.path().join("raw.jsonl").exists());
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn native_disabled_and_unauthorized_paths_do_not_gain_selected_text_or_publication() {
    let output = OutputWorker::start().unwrap();
    for (contract, enabled) in [
        (ProfileArtifactContract::Native, true),
        (ProfileArtifactContract::AgentX1_0_12, false),
    ] {
        let selected = SelectedOutputCapture::prepare(
            None,
            &artifacts(contract, enabled),
            None,
            config(),
            false,
            FragmentPresence::Absent,
            output.handle(),
        )
        .unwrap();
        assert!(selected.is_none());
        let capture = capture(Rc::new(SimClock::new()), selected, false);
        let turn = super::tests::dag_turn(0, None, None);
        assert_eq!(
            capture.begin(&turn).report.ingest,
            aiperf_core::request_execution::dispatch::IngestDemand::None
        );
        capture
            .record_model_output(turn.uuid, FLAT, Some("R1R2"), None)
            .unwrap();
        assert_eq!(
            capture.outputs.borrow().get(&turn.uuid),
            Some(&CapturedModelOutput::from_parts(FLAT, Some("R1R2")))
        );
        assert!(capture.selected_text_authority.borrow().is_empty());
    }
    let dir = tempfile::tempdir().unwrap();
    let selected = selected(
        Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap()),
        output.handle(),
    );
    let capture = capture(Rc::new(SimClock::new()), Some(selected.clone()), false);
    let mut restricted = super::tests::dag_turn(0, None, None);
    restricted.data_policy = TurnDataPolicy::restricted_transient();
    capture.begin(&restricted);
    assert!(
        capture
            .record_model_output(restricted.uuid, FLAT, Some("R1R2"), None)
            .is_err()
    );
    assert!(capture.outputs.borrow().is_empty());
    assert!(selected.finish().await.is_err());
    assert!(output.shutdown().await.is_err());
    assert!(!dir.path().join("outputs.json").exists());
}

#[tokio::test(flavor = "current_thread")]
async fn local_worker_spools_transfer_handles_and_merge_without_whole_json_projection() {
    use crate::capture::execute::capture_service::processors::ScheduledShardOutcome;
    tokio::task::LocalSet::new()
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let output = OutputWorker::start().unwrap();
            let coordinator = selected(
                Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap()),
                output.handle(),
            );
            let input = coordinator.worker_input();
            let mut combined = ScheduledShardOutcome::default();
            for ordinal in [1_u64, 0] {
                let local = input.prepare_processor().unwrap();
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let capture = capture(clock.clone(), Some(local.clone()), true);
                let processor = processor(capture.clone());
                let mut turn = super::tests::dag_turn(0, None, None);
                turn.uuid = uuid::Uuid::from_u128(u128::from(ordinal) + 100);
                turn.turn_index = 0;
                turn.num_turns = 1;
                turn.max_output_tokens = 32;
                let credit = turn.to_issued_credit(ordinal, 0, None);
                processor.on_issue(&credit);
                let context = capture.begin(&turn);
                let (result, ingest) = producer(clock, turn.uuid, &context).await;
                let (outcome, receipt) =
                    capture_operation_and_report(&capture, turn.uuid, result, ingest).unwrap();
                processor.process(&credit, &outcome).await.unwrap();
                receipt.await.unwrap().unwrap();
                combined
                    .absorb(ScheduledShardOutcome {
                        selected_outputs: vec![local.close_shard().unwrap()],
                        ..Default::default()
                    })
                    .unwrap();
                assert!(
                    !dir.path().join("outputs.json").exists(),
                    "worker must never publish"
                );
            }
            assert_eq!(combined.selected_outputs.len(), 2);
            let receipts = crate::kernel::selected_outputs::finish_output_census(
                2,
                Some(&coordinator),
                combined.selected_outputs,
                &[],
                false,
            )
            .await
            .unwrap();
            assert_eq!(receipts.len(), 2);
            assert!(receipts.iter().all(|receipt| receipt.accepted_records == 1));
            let publication = coordinator.finish().await.unwrap().unwrap();
            assert_eq!(publication.high_water.scratch_handles, 6);
            output.shutdown().await.unwrap();
            let document: Value =
                serde_json::from_slice(&std::fs::read(dir.path().join("outputs.json")).unwrap())
                    .unwrap();
            let data = document["data"].as_array().unwrap();
            assert_eq!(data.len(), 2);
            assert_eq!(data[0]["session_num"], 0);
            assert_eq!(data[1]["session_num"], 1);
            assert!(data.iter().all(|row| row["response_text"] == FLAT));
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn lost_success_worker_record_revokes_selected_publication_instead_of_fabricating_metrics() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let output = OutputWorker::start().unwrap();
            let selected = selected(
                Arc::new(PreparedResultsRoot::prepare(dir.path()).unwrap()),
                output.handle(),
            );
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let capture = capture(clock.clone(), Some(selected.clone()), false);
            let processor = processor(capture.clone());
            let turn = super::tests::dag_turn(0, None, None);
            let credit = turn.to_issued_credit(0, 0, None);
            processor.on_issue(&credit);
            let context = capture.begin(&turn);
            let (result, mut ready) = producer(clock, turn.uuid, &context).await;
            ready.ingest = None;
            assert!(capture_operation_and_report(&capture, turn.uuid, result, ready).is_err());
            assert!(capture.outputs.borrow().is_empty());
            assert!(capture.selected_text_authority.borrow().is_empty());
            assert!(selected.finish().await.is_err());
            assert!(output.shutdown().await.is_err());
            assert!(!dir.path().join("outputs.json").exists());
        })
        .await;
}
