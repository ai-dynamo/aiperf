// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

#[derive(Debug, Default, PartialEq, Eq)]
struct CheckpointTerminalCounts {
    chunk_count: u64,
    row_count: u64,
    byte_length: u64,
}

#[derive(Debug, Default)]
struct RecordingCheckpointState {
    chunks: Vec<Vec<u8>>,
    records: Vec<CapturedRecord>,
    terminal: Option<CheckpointTerminalCounts>,
}

#[derive(Debug, Default)]
struct RecordingCheckpointSink {
    state: std::sync::Mutex<RecordingCheckpointState>,
}

impl aiperf_results::records::request_checkpoint::RequestCheckpointSink
    for RecordingCheckpointSink
{
    fn write(
        &self,
        captured: &CapturedRecord,
        config: &MetricsConfig,
        values: Option<&aiperf_core::model::metrics::accumulator::RecordMetricValues>,
        include_trace: bool,
        wall_clock: &OutputsWallClock,
    ) -> Result<()> {
        if !aiperf_results::records::writers::is_records_side(captured) {
            return Ok(());
        }
        let mut row = Vec::new();
        let emitted = match values {
            Some(values) => aiperf_results::records::write_record_jsonl_row_with_values(
                &mut row,
                captured,
                config,
                include_trace,
                wall_clock,
                values,
            )?,
            None => aiperf_results::records::write_record_jsonl_row(
                &mut row,
                captured,
                config,
                include_trace,
                wall_clock,
            )?,
        };
        if emitted {
            let mut state = self.state.lock().unwrap();
            state.chunks.push(row);
            state.records.push(captured.clone());
        }
        Ok(())
    }

    fn finish(
        &self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + '_>> {
        Box::pin(async move {
            let mut state = self.state.lock().unwrap();
            let row_count = state.chunks.len() as u64;
            let byte_length = state.chunks.iter().map(Vec::len).sum::<usize>() as u64;
            state.terminal = Some(CheckpointTerminalCounts {
                chunk_count: row_count,
                row_count,
                byte_length,
            });
            Ok(())
        })
    }
}

fn assert_retained_checkpoint_matches_final(retry: bool, live_snapshot: bool) {
    let sink = Arc::new(RecordingCheckpointSink::default());
    let capture = Rc::new(
        skip_path_capture(Rc::new(SimClock::new()), false, false).with_request_checkpoint(Some(
            RequestCheckpointCapture {
                sink: sink.clone(),
                config: MetricsConfig::default(),
                include_trace: false,
                wall_clock: OutputsWallClock::Virtual,
            },
        )),
    );
    assert!(
        capture.wants_live_record(),
        "checkpoint-only retained capture must request worker snapshots"
    );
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
    let context = capture.begin(&turn);
    assert_eq!(context.report.ingest, IngestDemand::Snapshot);
    let retry_of = Uuid::from_u128(0xDA5);
    if retry {
        capture.retry_links.borrow_mut().insert(turn.uuid, retry_of);
        capture
            .record_model_output(
                turn.uuid,
                "visible response",
                Some("private reasoning"),
                Some(&[10, 11, 12]),
            )
            .unwrap();
    }
    let mut ingest = RecordIngest::minimal(1, 2, MetricsPhase::Profiling);
    ingest.first_token_ns = Some(1);
    ingest.last_token_ns = Some(2);
    if live_snapshot {
        capture.record_live(turn.uuid, ingest.clone());
    }
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
        start_ns: 1,
        end_ns: 2,
        last_content_ns: None,
        terminal: if live_snapshot {
            ReplayTerminalStatus::Completed
        } else {
            ReplayTerminalStatus::Failed
        },
        response_text: String::new(),
        model_response: Default::default(),
        chat_capture: None,
        prompt_tokens: None,
        completion_tokens: None,
        http: Default::default(),
    };
    processor.process_ready(&credit, &outcome).unwrap();
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(
            aiperf_results::records::request_checkpoint::RequestCheckpointSink::finish(
                sink.as_ref(),
            ),
        )
        .unwrap();

    let final_records = capture
        .finish(
            &HashMap::from([(turn.uuid, credit.issued_ns)]),
            if live_snapshot {
                vec![(turn.uuid, ingest)]
            } else {
                Vec::new()
            },
        )
        .unwrap();
    assert_eq!(final_records.len(), 1);
    let mut final_jsonl = Vec::new();
    assert!(
        aiperf_results::records::write_record_jsonl_row(
            &mut final_jsonl,
            &final_records[0],
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual,
        )
        .unwrap()
    );

    let state = sink.state.lock().unwrap();
    assert_eq!(state.chunks, vec![final_jsonl.clone()]);
    assert_eq!(
        state.terminal,
        Some(CheckpointTerminalCounts {
            chunk_count: 1,
            row_count: 1,
            byte_length: final_jsonl.len() as u64,
        })
    );
    assert_eq!(state.records.len(), 1);
    if retry {
        assert_eq!(state.records[0].output.retry_of, Some(retry_of));
        assert_eq!(state.records[0].output.response_text, None);
        assert_eq!(state.records[0].output.reasoning_text, None);
        assert_eq!(state.records[0].output.output_token_ids, None);
        assert_eq!(
            final_records[0].output.response_text.as_deref(),
            Some("visible response")
        );
        let row: serde_json::Value = serde_json::from_slice(&final_jsonl).unwrap();
        assert_eq!(row["retry_of"], retry_of.to_string());
    } else {
        assert_eq!(state.records[0].output.retry_of, None);
    }
}

#[test]
fn retained_checkpoint_only_rows_match_final_jsonl_and_terminal_bundle_counts() {
    assert_retained_checkpoint_matches_final(false, true);
}

#[test]
fn retained_retry_checkpoint_matches_final_jsonl_without_response_text() {
    assert_retained_checkpoint_matches_final(true, true);
}

#[test]
fn retained_checkpoint_only_failed_fallback_matches_final_jsonl() {
    assert_retained_checkpoint_matches_final(false, false);
}

#[test]
fn owned_issues_keep_coordinator_ordinals_when_admitted_to_other_captures() {
    fn assert_send<T: Send>() {}
    assert_send::<CaptureIssue>();
    assert_send::<RecordDisposition>();
    let make_capture = || {
        RunCapture::new(
            Rc::new(SimClock::new()),
            0,
            MetricsConfig::default(),
            false,
            false,
            false,
            false,
        )
    };
    let coordinator = make_capture();
    let processor = make_capture();
    let first = dag_turn(0, None, None);
    let mut second = dag_turn(0, None, None);
    second.uuid = Uuid::from_u128(2);
    let first_issue = coordinator.issue(&first);
    let second_issue = coordinator.issue(&second);
    assert!(coordinator.report_slots.borrow().is_empty());
    assert!(coordinator.identities.borrow().is_empty());
    processor.admit(second_issue);
    processor.admit(first_issue);
    let identities = processor.identities.borrow();
    assert_eq!(
        identities
            .iter()
            .map(|identity| identity.ordinal)
            .collect::<Vec<_>>(),
        vec![1, 0]
    );
    assert_eq!(processor.report_slots.borrow().len(), 2);
    drop(identities);
    let records = processor
        .finish(
            &HashMap::from([(first.uuid, 0), (second.uuid, 0)]),
            Vec::new(),
        )
        .unwrap();
    assert_eq!(
        records.iter().map(|record| record.uuid).collect::<Vec<_>>(),
        vec![first.uuid, second.uuid]
    );
    assert_eq!(
        records
            .iter()
            .map(|record| record.ingest.request_index)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1)]
    );
}

#[test]
fn owned_fold_issue_transfers_phase_slot_and_retry_without_renumbering() {
    let make_capture = || {
        RunCapture::new(
            Rc::new(SimClock::new()),
            0,
            MetricsConfig::default(),
            false,
            false,
            false,
            true,
        )
    };
    let coordinator = make_capture();
    let processor = make_capture();
    let turn = dag_turn(0, None, None);
    let retry_of = Uuid::from_u128(42);
    coordinator
        .pending_dispatch_slots
        .borrow_mut()
        .insert(turn.uuid, 7);
    coordinator
        .retry_links
        .borrow_mut()
        .insert(turn.uuid, retry_of);
    let issue = coordinator.issue(&turn);
    assert!(coordinator.pending_dispatch_slots.borrow().is_empty());
    assert!(coordinator.retry_links.borrow().is_empty());
    assert_eq!(issue.dispatch_within, Some(7));
    assert_eq!(issue.fold_ordinal, Some(0));
    processor.admit(issue);
    assert_eq!(
        processor.pending_dispatch_slots.borrow().get(&turn.uuid),
        Some(&7)
    );
    assert_eq!(
        processor.retry_links.borrow().get(&turn.uuid),
        Some(&retry_of)
    );
    assert_eq!(processor.take_fold_ordinal(turn.uuid), Some(0));
}

#[test]
fn processor_exact_fold_keeps_dense_rows_and_absolute_artifact_identity() {
    let make_capture = || {
        RunCapture::new(
            Rc::new(SimClock::new()),
            0,
            MetricsConfig::default(),
            false,
            false,
            false,
            true,
        )
    };
    let coordinator = Rc::new(make_capture());
    let processors = [make_capture(), make_capture()];
    let phase_processor = CapturePhaseProcessor {
        capture: coordinator.clone(),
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
    let mut reference = MetricsAccumulator::new();
    for ordinal in [10_003, 10_000, 10_001, 10_002] {
        let mut turn = dag_turn(0, None, None);
        turn.uuid = Uuid::from_u128(ordinal as u128 + 1);
        let credit = turn.to_issued_credit(ordinal as u64, 0, None);
        phase_processor.on_issue(&credit);
        let mut issue = coordinator.issue(&turn);
        issue.assigned.as_mut().unwrap().global_ordinal = Some(ordinal);
        let processor = &processors[ordinal % 2];
        processor.admit_processor(issue).unwrap();
        let request_index = processor.take_fold_ordinal(turn.uuid);
        assert_eq!(request_index, Some(ordinal));
        let mut record = RecordIngest::minimal(10, 90, MetricsPhase::Profiling);
        record.request_index = Some(0); // worker-local identity must not leak
        record.errored = true; // retain the artifact-facing captured record
        processor
            .fold_streaming(
                record.clone(),
                MetricsPhase::Profiling,
                &phase_processor.identity,
                true,
                request_index,
                &credit,
            )
            .unwrap();
        record.request_index = Some(ordinal);
        record.global_dispatch_index = Some(ordinal);
        record.phase_index = Some(0);
        record.phase_name = Some("profiling".into());
        record.phase_kind = Some(Cow::Borrowed("profiling"));
        record.profiling_index = Some(0);
        record.session_num = ordinal as u64;
        record.admit_ns = Some(0);
        reference.process_record(&record);
    }
    let mut merged = MetricsAccumulator::new();
    let mut artifact_ordinals = Vec::new();
    for processor in processors {
        let (partition, errors) = processor.take_streamed();
        assert_eq!(partition.column_store().row_count(), 2);
        assert_eq!(partition.column_store().start_ns().len(), 2);
        assert!(
            partition
                .column_store()
                .numeric_tags()
                .all(|tag| { partition.column_store().numeric_column(tag).unwrap().len() == 2 })
        );
        for record in errors {
            assert_eq!(
                record.ingest.request_index,
                record.ingest.global_dispatch_index
            );
            artifact_ordinals.push(record.ingest.request_index.unwrap());
        }
        merged.merge_ordinals(&partition).unwrap();
        assert_eq!(processor.accumulator.borrow().record_count(), 0);
    }
    artifact_ordinals.sort_unstable();
    assert_eq!(artifact_ordinals, vec![10_000, 10_001, 10_002, 10_003]);
    assert_eq!(merged.column_store().row_count(), 10_004);
    assert_eq!(
        &merged.column_store().session_nums()[10_000..],
        &[10_000, 10_001, 10_002, 10_003]
    );
    assert_eq!(merged.summarize(), reference.summarize());
}

#[tokio::test(flavor = "current_thread")]
async fn skipped_context_overflow_never_uses_unsuccessful_fallback() {
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let mut capture = RunCapture::new(
        clock,
        0,
        MetricsConfig::default(),
        false,
        false,
        true,
        false,
    );
    capture.drops_agentic_overflow_records = true;
    let turn = dag_turn(0, None, None);
    let credit = turn.to_issued_credit(0, 0, None);
    capture
        .context_overflow
        .borrow_mut()
        .insert(turn.uuid, true);
    for terminal in [
        ReplayTerminalStatus::Canceled,
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Rejected,
    ] {
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            terminal,
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            response_text: String::new(),
            model_response: Default::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        };
        capture.on_adaptive_issue(&credit);
        assert!(capture.take_terminal_sample(&credit, &outcome).is_none());
    }
}

/// Both issue-time metadata seams chain the cache-bust provenance fields
/// (turn path for direct dispatch, credit path for deferred/threaded).
#[test]
fn turn_and_credit_metadata_carry_cache_bust_fields() {
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = RunCapture::new(
        clock,
        0,
        MetricsConfig::default(),
        false,
        false,
        true,
        false,
    );
    let mut turn = dag_turn(0, None, None);
    turn.cache_bust_marker = Some("[rid:012345abcdef]\n\n".into());
    turn.cache_bust_target = Some("first_turn_prefix".into());
    let via_turn = capture.turn_metadata(&turn);
    assert_eq!(
        via_turn.cache_bust_marker.as_deref(),
        Some("[rid:012345abcdef]\n\n")
    );
    assert_eq!(
        via_turn.cache_bust_target.as_deref(),
        Some("first_turn_prefix")
    );
    let credit = turn.to_issued_credit(0, 0, None);
    let via_credit = capture.credit_metadata(&credit);
    assert_eq!(
        via_credit.cache_bust_marker.as_deref(),
        Some("[rid:012345abcdef]\n\n")
    );
    assert_eq!(
        via_credit.cache_bust_target.as_deref(),
        Some("first_turn_prefix")
    );
}

/// The pre-transport fallback (metrics-only fold's per-turn synthesis) runs
/// the full observer pipeline on the credit's metadata, so a request that
/// never reached the wire still exports the oracle's cache-bust fields —
/// with no payload involved anywhere.
#[tokio::test(flavor = "current_thread")]
async fn pretransport_fallback_ingest_carries_cache_bust_fields_without_payload() {
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = RunCapture::new(
        clock,
        0,
        MetricsConfig::default(),
        false,
        false,
        true,
        false,
    );
    let mut turn = dag_turn(0, None, None);
    turn.cache_bust_marker = Some("[rid:012345abcdef]\n\n".into());
    turn.cache_bust_target = Some("first_turn_prefix".into());
    let credit = turn.to_issued_credit(0, 0, None);
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
        terminal: ReplayTerminalStatus::Failed,
        start_ns: 0,
        end_ns: 1,
        last_content_ns: None,
        response_text: String::new(),
        model_response: Default::default(),
        chat_capture: None,
        prompt_tokens: None,
        completion_tokens: None,
        http: Default::default(),
    };
    let ingest = capture.synthesize_streaming_fallback(&credit, &outcome);
    assert!(ingest.synthesized_pre_transport);
    assert_eq!(
        ingest.cache_bust_marker.as_deref(),
        Some("[rid:012345abcdef]\n\n")
    );
    assert_eq!(
        ingest.cache_bust_target.as_deref(),
        Some("first_turn_prefix")
    );
}

/// Both issue-time metadata seams and the pre-transport error fallback carry
/// the loop-slice and one-token priming facts from the issued turn.
#[tokio::test(flavor = "current_thread")]
async fn slice_and_priming_facts_reach_metadata_and_error_fallback() {
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = RunCapture::new(
        clock,
        0,
        MetricsConfig::default(),
        false,
        false,
        true,
        false,
    );
    let mut load = dag_turn(0, None, None);
    load.outside_slice = true;
    load.output_token_limit_override = std::num::NonZeroU32::new(1);
    let mut slice = dag_turn(1, None, None);
    slice.slice_lane = Some(5);
    // A larger override is not a priming request.
    slice.output_token_limit_override = std::num::NonZeroU32::new(8);

    for (turn, outside, lane, primer) in
        [(&load, true, None, true), (&slice, false, Some(5), false)]
    {
        assert_eq!(turn.asks_for_one_token(), primer);
        let via_turn = capture.turn_metadata(turn);
        assert_eq!(
            (
                via_turn.outside_slice,
                via_turn.slice_lane,
                via_turn.asked_for_one_token
            ),
            (outside, lane, primer)
        );
        let credit = turn.to_issued_credit(0, 0, None);
        let via_credit = capture.credit_metadata(&credit);
        assert_eq!(
            (
                via_credit.outside_slice,
                via_credit.slice_lane,
                via_credit.asked_for_one_token
            ),
            (outside, lane, primer)
        );
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Present,
            terminal: ReplayTerminalStatus::Failed,
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            response_text: String::new(),
            model_response: Default::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        };
        let ingest = capture.synthesize_streaming_fallback(&credit, &outcome);
        assert!(ingest.errored);
        assert_eq!((ingest.outside_slice, ingest.slice_lane), (outside, lane));
    }
}

/// A prewarm turn (`generate: false`) that fails before any worker staged a
/// record must keep its suppression through the pre-transport fallback. The
/// issued credit carries the fact like the slice/priming fields, so the
/// synthesized metadata is the one the normal issue path builds and the row
/// stays out of every aggregate instead of counting as a terminal request.
#[tokio::test(flavor = "current_thread")]
async fn pretransport_fallback_excludes_a_prewarm_from_the_aggregate() {
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let capture = RunCapture::new(
        clock,
        0,
        MetricsConfig::default(),
        false,
        false,
        true,
        false,
    );
    let mut prewarm = dag_turn(0, None, None);
    prewarm.generate = Some(false);
    let mut measured = dag_turn(0, None, None);
    measured.uuid = Uuid::from_u128(0xDA7);

    for (turn, is_prewarm) in [(&prewarm, true), (&measured, false)] {
        // The normal issue path reads the fact off the turn directly.
        assert_eq!(capture.turn_metadata(turn).is_prewarm, is_prewarm);
        let credit = turn.to_issued_credit(0, 0, None);
        assert_eq!(capture.credit_metadata(&credit).is_prewarm, is_prewarm);

        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            terminal: ReplayTerminalStatus::Failed,
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            response_text: String::new(),
            model_response: Default::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        };
        let ingest = capture.synthesize_streaming_fallback(&credit, &outcome);
        assert!(ingest.synthesized_pre_transport);
        assert!(ingest.errored);
        assert_eq!(ingest.is_prewarm, is_prewarm);

        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
        accumulator.process_record(&ingest);
        let summary = accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
        assert_eq!(
            summary.finite_value(MetricTagId::ErrorRequestCount),
            (!is_prewarm).then_some(1.0),
            "a prewarm that failed before worker staging must stay out of the error count"
        );
        assert_eq!(
            summary.finite_value(MetricTagId::CompletedRequestCount),
            (!is_prewarm).then_some(1.0),
            "a prewarm must not count as a completed request"
        );
    }
}

/// Exercise the real deferred HTTP producer, not a manually stamped turn. A
/// failure before worker materialization must preserve authored suppression in
/// raw evidence while counting both explicit and implicit measured controls.
#[tokio::test(flavor = "current_thread")]
async fn deferred_single_turn_prewarm_survives_pretransport_failure_and_raw_capture() {
    use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
    use aiperf_core::model::exchange::credit::PreparedEndpointReference;
    use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::multiturn::{
        ConversationSource, DEFAULT_RESIDENT_DATASET_LOWERER, NativeDatasetConversationSource,
        PreparedEndpointTableResolver, PreparedTurnEndpointResolver, prepare_resident_dataset,
    };

    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("single_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!([
                {"session_id":"prewarm", "text":"hello", "extra":{"generate":false}},
                {"session_id":"measured", "text":"hello", "extra":{"generate":true}},
                {"session_id":"ordinary", "text":"hello"}
            ]))),
            &ComposeConfig::new("test-model", aiperf_core::rng::RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let endpoint_id = aiperf_core::registry::EndpointId::new("responses").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(&endpoint_id, RawEndpointConfig::default())
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver: Rc<dyn PreparedTurnEndpointResolver> = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();

    for sketch in [false, true] {
        let mut source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident.clone()),
            "test-model",
            4,
            resolver.clone(),
        )
        .unwrap()
        .with_deferred_turn_bodies(true);
        let capture = Rc::new(RunCapture::from_policy(
            Rc::new(SimClock::new()),
            0,
            MetricsConfig {
                storage_mode: if sketch {
                    aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression: 100.0 }
                } else {
                    aiperf_core::model::metrics::MetricsStorageMode::Exact
                },
                ..MetricsConfig::default()
            },
            RunCapturePolicy {
                is_raw_enabled: true,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold: !sketch,
                drops_agentic_overflow_records: false,
            },
            Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
            HashMap::new(),
        ));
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
        for (id, generate) in [Some(false), Some(true), None].into_iter().enumerate() {
            let session = source.next(None).unwrap();
            let turn = session.build_first_turn(None, Default::default()).unwrap();
            assert!(turn.deferred_body);
            assert!(turn.request_body.is_none());
            assert!(turn.messages.is_empty());
            assert!(!session.has_walking_state());
            assert_eq!(turn.generate, generate);
            let credit = turn.to_issued_credit(id as u64, 0, None);
            processor.on_issue(&credit);
            // ConfiguredDispatcher issues capture before worker placement. If
            // placement fails, route_disposition admits that original envelope
            // on the residual capture, without a worker report obligation.
            let issue = capture.issue(&turn);
            capture.admit_assigned(issue).unwrap();
            capture.report_slots.borrow_mut().remove(&turn.uuid);
            // The one-shot fallback observer's local row 0 is not its slot.
            assert_eq!(
                capture.fold_dispatch_ordinals.borrow().get(&turn.uuid),
                Some(&id),
                "pre-transport settlement must retain its admitted issue slot",
            );
            // Deliberately no worker record or deferred-body materialization:
            // settle exactly the failure that relies on credit-only metadata.
            processor
                .process_ready(
                    &credit,
                    &TurnDispatchOutcome {
                        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                        terminal: ReplayTerminalStatus::Failed,
                        start_ns: 0,
                        end_ns: 1,
                        last_content_ns: None,
                        response_text: String::new(),
                        model_response: Default::default(),
                        chat_capture: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        http: Default::default(),
                    },
                )
                .unwrap();
            assert!(!session.has_walking_state());
        }
        assert!(capture.fold_dispatch_ordinals.borrow().is_empty());
        let (accumulator, records) = capture.take_streamed();
        assert_eq!(accumulator.ingested_count(), 2);
        if !sketch {
            let store = accumulator.column_store();
            assert_eq!(store.row_count(), 3);
            assert_eq!(store.record_count(), 2);
            assert!(
                store.start_ns()[0].is_nan(),
                "prewarm must not occupy a metric slot"
            );
        }
        assert_eq!(records.len(), 3);
        for (id, (record, is_prewarm)) in records.iter().zip([true, false, false]).enumerate() {
            assert!(record.ingest.synthesized_pre_transport);
            assert!(record.ingest.errored);
            assert_eq!(record.ingest.is_prewarm, is_prewarm);
            assert_eq!(record.ingest.global_dispatch_index, Some(id));
            if !sketch {
                assert_eq!(record.ingest.request_index, Some(id));
            }
            let mut raw = Vec::new();
            aiperf_results::records::writers::write_raw_record_jsonl_row(
                &mut raw,
                record,
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            let row: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            assert_eq!(row["metadata"]["is_prewarm"], is_prewarm);
            assert!(row.get("payload").is_none());
            assert!(row["error"].is_object());
        }
        let summary = accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
        assert_eq!(
            summary.finite_value(MetricTagId::ErrorRequestCount),
            Some(2.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::CompletedRequestCount),
            Some(2.0)
        );
    }
}

/// A failed turn with no worker record must carry its issue-time metadata
/// through retained resolution or streaming settlement and the raw writer.
#[tokio::test(flavor = "current_thread")]
async fn payloadless_failure_exports_cache_bust_fields_through_retained_and_fold_paths() {
    for mode in ["retained", "exact_fold", "sketch"] {
        for enabled in [false, true] {
            let marker = enabled.then_some("[rid:012345abcdef]\n\n");
            let target = enabled.then_some("first_turn_prefix");
            let capture = Rc::new(RunCapture::from_policy(
                Rc::new(SimClock::new()),
                0,
                MetricsConfig {
                    storage_mode: if mode == "sketch" {
                        aiperf_core::model::metrics::MetricsStorageMode::Sketch {
                            compression: 100.0,
                        }
                    } else {
                        aiperf_core::model::metrics::MetricsStorageMode::Exact
                    },
                    ..MetricsConfig::default()
                },
                RunCapturePolicy {
                    is_raw_enabled: true,
                    needs_live_record: false,
                    needs_adaptive_record: false,
                    is_exact_fold: mode == "exact_fold",
                    drops_agentic_overflow_records: false,
                },
                Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
                HashMap::new(),
            ));
            let mut turn = dag_turn(0, None, None);
            turn.cache_bust_marker = marker.map(str::to_string);
            turn.cache_bust_target = target.map(str::to_string);
            assert!(turn.request_body.is_none());
            let credit = turn.to_issued_credit(0, 0, None);
            let processor = CapturePhaseProcessor {
                capture: capture.clone(),
                phase: MetricsPhase::Profiling,
                identity: PhaseIdentity {
                    phase_index: 0,
                    authored_phase_index: Some(0),
                    phase_name: "profiling".to_string(),
                    phase_kind: PhaseKind::Profiling,
                    profiling_index: Some(0),
                },
                has_credit_timestamp: true,
                fanout: None,
            };
            processor.on_issue(&credit);
            let context = capture.begin(&turn);
            assert_eq!(context.metadata.cache_bust_marker.as_deref(), marker);
            assert_eq!(context.metadata.cache_bust_target.as_deref(), target);
            if mode == "retained" {
                let identities = capture.identities.borrow();
                assert_eq!(identities.len(), 1);
                assert_eq!(
                    identities[0].context.metadata.cache_bust_marker.as_deref(),
                    marker
                );
                assert_eq!(
                    identities[0].context.metadata.cache_bust_target.as_deref(),
                    target
                );
            }
            // No worker measurement or transport exchange is supplied: the
            // production processor/finish must synthesize the failed record.
            let outcome = TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                terminal: ReplayTerminalStatus::Failed,
                start_ns: 0,
                end_ns: 1,
                last_content_ns: None,
                response_text: String::new(),
                model_response: Default::default(),
                chat_capture: None,
                prompt_tokens: None,
                completion_tokens: None,
                http: Default::default(),
            };
            processor.process_ready(&credit, &outcome).unwrap();
            let records = if mode == "retained" {
                // finish invokes resolve_records_by_uuid with the retained
                // identity context and an empty worker drain.
                capture
                    .finish(&HashMap::from([(turn.uuid, credit.issued_ns)]), Vec::new())
                    .unwrap()
            } else {
                // process invokes synthesize_streaming_fallback followed by
                // fold_streaming; the failed record survives error grouping.
                let (accumulator, records) = capture.take_streamed();
                let summary =
                    accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
                assert_eq!(
                    summary.finite_value(MetricTagId::ErrorRequestCount),
                    Some(1.0),
                    "{mode}"
                );
                records
            };
            assert_eq!(records.len(), 1, "{mode}");
            let record = &records[0];
            assert_eq!(record.uuid, turn.uuid);
            assert!(record.raw.is_none(), "{mode}");
            assert!(record.ingest.errored, "{mode}");
            assert!(!record.ingest.canceled, "{mode}");
            assert!(record.ingest.synthesized_pre_transport, "{mode}");
            // The raw row has no metrics object, so the absent-count claim is
            // asserted on the ingest counts the aggregate metrics consume.
            assert_eq!(record.ingest.tokens.output, None, "{mode}");
            assert_eq!(record.ingest.tokens.reasoning, None, "{mode}");
            assert_eq!(record.ingest.cache_bust_marker.as_deref(), marker);
            assert_eq!(record.ingest.cache_bust_target.as_deref(), target);
            let mut raw = Vec::new();
            aiperf_results::records::writers::write_raw_record_jsonl_row(
                &mut raw,
                record,
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                &aiperf_results::records::writers::OutputsWallClock::Virtual,
            )
            .unwrap();
            let row: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            assert!(row.get("payload").is_none(), "{mode}: {row}");
            assert!(row["error"].is_object(), "{mode}: {row}");
            if enabled {
                assert_eq!(row["cache_bust_marker"].as_str(), marker);
                assert_eq!(row["cache_bust_target"].as_str(), target);
            } else {
                assert!(row.get("cache_bust_marker").is_none(), "{mode}: {row}");
                assert!(row.get("cache_bust_target").is_none(), "{mode}: {row}");
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn fold_then_adaptive_processor_excludes_overflow_with_and_without_worker_record() {
    for sketch in [false, true] {
        for worker_record in [false, true] {
            for overflow in [false, true] {
                let capture = Rc::new(RunCapture::from_policy(
                    Rc::new(aiperf_core::clock::SimClock::new()),
                    0,
                    MetricsConfig {
                        storage_mode: if sketch {
                            aiperf_core::model::metrics::MetricsStorageMode::Sketch {
                                compression: 100.0,
                            }
                        } else {
                            aiperf_core::model::metrics::MetricsStorageMode::Exact
                        },
                        ..Default::default()
                    },
                    RunCapturePolicy {
                        is_raw_enabled: false,
                        needs_live_record: false,
                        needs_adaptive_record: true,
                        is_exact_fold: false,
                        drops_agentic_overflow_records: true,
                    },
                    crate::kernel::distributed_hooks::issuance_authority_from_env(),
                    HashMap::new(),
                ));
                assert_eq!(capture.folds_records(), sketch);
                assert!(!capture.exact_fold);
                let turn = dag_turn(0, None, None);
                let credit = turn.to_issued_credit(0, 0, None);
                let outcome = TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    terminal: ReplayTerminalStatus::Failed,
                    start_ns: 0,
                    end_ns: 1,
                    last_content_ns: None,
                    response_text: String::new(),
                    model_response: Default::default(),
                    chat_capture: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: Default::default(),
                };
                if worker_record {
                    let mut ingest = RecordIngest::minimal(0, 1, MetricsPhase::Profiling);
                    ingest.errored = true;
                    capture.record_live(turn.uuid, ingest);
                }
                let fold = CapturePhaseProcessor {
                    capture: capture.clone(),
                    phase: MetricsPhase::Profiling,
                    identity: PhaseIdentity {
                        phase_index: 0,
                        authored_phase_index: Some(0),
                        phase_name: "profiling".into(),
                        phase_kind: aiperf_workloads::timing::PhaseKind::Profiling,
                        profiling_index: Some(0),
                    },
                    has_credit_timestamp: false,
                    fanout: None,
                };
                let sampler: SharedWindowSampler = Rc::new(RefCell::new(Box::new(
                    aiperf_workloads::adaptive::TumblingWindowSampler::new(0),
                )));
                let adaptive = AdaptiveSamplerRecordProcessor {
                    source: capture.clone(),
                    sampler: sampler.clone(),
                };
                fold.on_issue(&credit);
                adaptive.on_issue(&credit);
                let outcome = capture
                    .capture_terminal_dispatch(
                        turn.uuid,
                        Ok(MeasuredOutcome {
                            uuid: turn.uuid,
                            settlement:
                                aiperf_core::request_execution::dispatch::OperationSettlement {
                                    terminal: outcome.terminal,
                                    at_ns: 1,
                                },
                            observations: Some(
                                aiperf_core::model::exchange::dispatch::ObservedRequestScalars {
                                    credit_issued_ns: 0,
                                    dispatch_start_ns: Some(0),
                                    first_token_ns: Some(0),
                                    last_token_ns: Some(1),
                                    token_frame_count: 2,
                                    usage: aiperf_core::model::exchange::dispatch::ObservedUsage {
                                        completion_tokens: Some(2),
                                        first_content_chunk_tokens: Some(1),
                                        ..Default::default()
                                    },
                                    first_content_chunk_explicit_empty: false,
                                },
                            ),
                            control:
                                aiperf_core::request_execution::dispatch::OperationControlFacts {
                                    context_overflow: overflow,
                                },
                            result: Ok(aiperf_core::request_execution::dispatch::DispatchResult {
                                outcome,
                                grpc_commit: None,
                                provider_origin: None,
                            }),
                        }),
                    )
                    .unwrap();
                fold.process_ready(&credit, &outcome).unwrap();
                adaptive.process(&credit, &outcome).await.unwrap();
                assert_eq!(
                    sampler.borrow_mut().take(10).total(),
                    usize::from(!overflow)
                );
                if sketch {
                    assert!(!capture.context_overflow.borrow().contains_key(&turn.uuid));
                    let summary = capture
                        .accumulator
                        .borrow()
                        .export_results(&ExportContext::phase(MetricsPhase::Profiling));
                    assert_eq!(
                        summary.skipped_context_overflow_count(),
                        if overflow { 1 } else { 0 }
                    );
                } else {
                    assert_eq!(
                        capture.context_overflow.borrow().get(&turn.uuid),
                        Some(&overflow)
                    );
                    register_identity(
                        &capture,
                        "overflow",
                        ReplayTerminalStatus::Failed,
                        &RequestFacts {
                            uuid: turn.uuid,
                            arrival_ns: 0,
                            token_times_ns: &[],
                            prompt_tokens: 0,
                            completion_tokens: 0,
                            start_ns: 0,
                            end_ns: 1,
                        },
                    );
                    let mut ingest = RecordIngest::minimal(0, 1, MetricsPhase::Profiling);
                    ingest.errored = true;
                    let records = capture
                        .finish(
                            &[(turn.uuid, 0)].into_iter().collect(),
                            vec![(turn.uuid, ingest)],
                        )
                        .unwrap();
                    assert_eq!(records.len(), 1);
                    assert_eq!(records[0].ingest.context_overflow, overflow);
                    assert_eq!(records[0].ingest.context_overflow_skip, overflow);
                }
            }
        }
    }
}

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::credit::TurnAccounting;

use super::*;

/// Distinct per-request facts for the `RunCapture::finish` join tests.
#[derive(Clone)]
struct RequestFacts {
    uuid: Uuid,
    arrival_ns: i64,
    token_times_ns: &'static [i64],
    prompt_tokens: u64,
    completion_tokens: u64,
    start_ns: i64,
    end_ns: i64,
}

/// Drive one request through a worker observer exactly as
/// `TransportSink::dispatch_measured` does: register begin-known
/// metadata (no `request_index` — the worker uses a dense-local arrival slot),
/// arrival, admit, per-token arrivals, terminal, and the authoritative
/// transport/usage response.
fn drive_worker_request(observer: &NativeMetricsObserver, facts: &RequestFacts) {
    observer.register_metadata(facts.uuid, RequestMetricMetadata::default());
    observer.on_arrival(
        facts.uuid,
        facts.arrival_ns,
        facts.prompt_tokens as usize,
        8,
    );
    observer.on_admit(facts.uuid, facts.arrival_ns, 0);
    for &at in facts.token_times_ns {
        observer.on_token(facts.uuid, at);
    }
    observer.on_terminal(facts.uuid, ReplayTerminalStatus::Completed);
    observer.record_response(
        facts.uuid,
        NativeResponseMetadata {
            start_ns: Some(facts.start_ns),
            end_ns: Some(facts.end_ns),
            prompt_tokens: Some(facts.prompt_tokens),
            completion_tokens: Some(facts.completion_tokens),
            ..NativeResponseMetadata::default()
        },
    );
}

/// Register a dispatch identity + its coordinator label, exactly as `begin`
/// and `label` do on the coordinator thread.
fn register_identity(
    capture: &RunCapture,
    x_correlation_id: &str,
    terminal: ReplayTerminalStatus,
    facts: &RequestFacts,
) {
    // A single-phase capture: the issuer's per-phase credit id is this
    // turn's position among the capture's identities.
    let credit_id = capture.identities.borrow().len() as u64;
    capture.identities.borrow_mut().push(CaptureIdentity {
        ordinal: credit_id as usize,
        uuid: facts.uuid,
        x_correlation_id: x_correlation_id.to_string(),
        dispatch_within: None,
        context: MeasuredContext {
            credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            arrival_ns: facts.arrival_ns,
            input_length: facts.prompt_tokens as usize,
            requested_output_length: 8,
            metadata: RequestMetricMetadata::default(),
            report: ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: OperationControlPolicy {
                context_overflow_substrings: Arc::from([]),
                classify_context_overflow:
                    aiperf_workloads::agentx::scenario::is_context_overflow_response,
            },
        },
    });
    capture.labels.borrow_mut().insert(
        facts.uuid,
        CaptureLabel {
            phase: MetricsPhase::Profiling,
            phase_index: None,
            execution_phase_index: None,
            phase_name: None,
            phase_kind: None,
            profiling_index: None,
            has_credit_timestamp: true,
            credit_id,
            terminal,
            start_ns: facts.start_ns,
            end_ns: facts.end_ns,
        },
    );
}

#[test]
fn completion_projection_matches_final_rows_without_consuming_join_facts() {
    for raw in [false, true] {
        for labelled in [false, true] {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let origin = 1_000;
            let capture = RunCapture::new(
                clock.clone(),
                origin,
                MetricsConfig::default(),
                raw,
                true,
                false,
                false,
            );
            let worker = NativeMetricsObserver::new(clock, origin, MetricsConfig::default());
            let (a, b, mut c) = facts();
            c.token_times_ns = &[];
            c.completion_tokens = 0;
            let requests = [a, b, c];
            let issued: HashMap<_, _> = requests
                .iter()
                .enumerate()
                .map(|(index, request)| (request.uuid, 37 + index as i64 * 7))
                .collect();
            for (index, request) in requests.iter().enumerate() {
                register_identity(
                    &capture,
                    &format!("corr-{index}"),
                    ReplayTerminalStatus::Completed,
                    request,
                );
                drive_worker_request(&worker, request);
                capture.record_live(
                    request.uuid,
                    worker.snapshot_record(request.uuid, index as u64).unwrap(),
                );
                capture
                    .record_http_exchange(
                        request.uuid,
                        bytes::Bytes::from_static(b"private-request-payload"),
                        aiperf_core::model::exchange::measure::RequestRecord {
                            error: (index == 1).then(|| {
                                aiperf_core::model::exchange::measure::ErrorDetails::http(
                                    503,
                                    "private-provider-fragment",
                                )
                            }),
                            ..aiperf_core::model::exchange::measure::RequestRecord::started(
                                request.start_ns,
                            )
                        },
                    )
                    .unwrap();
            }
            if !labelled {
                capture.labels.borrow_mut().clear();
            }
            capture
                .context_overflow
                .borrow_mut()
                .insert(requests[1].uuid, true);
            capture
                .retry_links
                .borrow_mut()
                .insert(requests[1].uuid, requests[0].uuid);
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("completion.jsonl");
            let artifact =
                aiperf_results::records::record_lane::EvalNodeRecordArtifact::open(&path).unwrap();
            for index in [2, 0, 1] {
                let request = &requests[index];
                let credit = IssuedCredit::new(
                    41 + index as u64,
                    origin + issued[&request.uuid],
                    request.uuid,
                    "conversation".into(),
                    format!("corr-{index}"),
                    "request".into(),
                    0,
                    1,
                    4,
                    Some(4),
                    8,
                    None,
                    None,
                    0,
                    None,
                    None,
                    TurnAccounting::Session,
                );
                let row = capture
                    .completed_suite_row(&credit, index)
                    .unwrap()
                    .unwrap();
                artifact.append_row(&row).unwrap();
                // Projection does not consume another live consumer's ingest;
                // the reserved completion permit owns exactly-once delivery.
                assert!(capture.live_records.borrow().contains_key(&request.uuid));
            }
            assert!(
                capture
                    .context_overflow
                    .borrow()
                    .contains_key(&requests[1].uuid)
            );
            assert!(
                capture
                    .error_details
                    .borrow()
                    .contains_key(&requests[1].uuid)
            );
            assert_eq!(
                capture.retry_links.borrow().get(&requests[1].uuid),
                Some(&requests[0].uuid)
            );
            artifact.finish().unwrap();
            let final_records = capture
                .finish(&issued, worker.finish_with_records().records)
                .unwrap();
            let mut expected = Vec::new();
            for index in [2, 0, 1] {
                aiperf_results::records::writers::write_suite_record_jsonl_row(
                    &mut expected,
                    &final_records[index],
                    &MetricsConfig::default(),
                    false,
                    &OutputsWallClock::Virtual,
                )
                .unwrap();
            }
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(bytes, expected, "raw={raw}, labelled={labelled}");
            let text = String::from_utf8(bytes).unwrap();
            assert!(!text.contains("private-provider-fragment"));
            assert!(!text.contains("private-request-payload"));
            let rows: Vec<serde_json::Value> = text
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(rows[0]["metadata"]["credit_issued_monotonic_ns"], 51);
            assert_eq!(rows[0]["metadata"]["global_dispatch_index"], 2);
            assert_eq!(rows[0]["metadata"]["session_num"], 2);
            assert!(rows[0]["metrics"].get("time_to_first_token").is_none());
            assert!(rows[0]["metrics"].get("inter_token_latency").is_none());
            assert_eq!(rows[2]["retry_of"], requests[0].uuid.to_string());
            assert_eq!(rows[2]["error"]["code"], 503);
        }
    }
}

fn facts() -> (RequestFacts, RequestFacts, RequestFacts) {
    (
        RequestFacts {
            uuid: Uuid::from_u128(0xA),
            arrival_ns: 1_000_000,
            token_times_ns: &[5_000_000, 8_000_000],
            prompt_tokens: 4,
            completion_tokens: 2,
            start_ns: 2_000_000,
            end_ns: 9_000_000,
        },
        RequestFacts {
            uuid: Uuid::from_u128(0xB),
            arrival_ns: 2_000_000,
            token_times_ns: &[6_000_000, 10_000_000, 14_000_000],
            prompt_tokens: 5,
            completion_tokens: 3,
            start_ns: 3_000_000,
            end_ns: 15_000_000,
        },
        RequestFacts {
            uuid: Uuid::from_u128(0xC),
            arrival_ns: 3_000_000,
            token_times_ns: &[7_000_000],
            prompt_tokens: 6,
            completion_tokens: 1,
            start_ns: 4_000_000,
            end_ns: 8_000_000,
        },
    )
}

/// A minimal dispatch-ready turn whose DAG identity the caller overrides
/// (every field the metadata builder does not read stays at its default).
pub(super) fn dag_turn(agent_depth: u32, parent: Option<&str>, root: Option<&str>) -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::from_u128(0xDA6),
        effective_model: None,
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 1,
        num_turns: 3,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap(),
            },
        ),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 3,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth,
        parent_correlation_id: parent.map(str::to_string),
        root_correlation_id: root.map(str::to_string),
        // Metadata-export helper, not a delegate child: root accounting,
        // matching the agentic-replay divergence (`agent_depth > 0` turns
        // keep `Session`).
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}

#[test]
fn replay_source_survives_credit_and_measurement_projection() {
    let capture = skip_path_capture(Rc::new(SimClock::new()), false, false);
    let mut turn = dag_turn(0, None, None);
    turn.turn_index = 0;
    turn.replay_source = Some(aiperf_core::model::exchange::replay_source::ReplaySource {
        trace_id: "original-trace".into(),
        outer_index: 17,
        inner_index: Some(9),
        kind: "weka_subagent".into(),
    });
    let credit = turn.to_issued_credit(0, 0, None);
    assert_eq!(credit.turn_index, 0);
    assert_eq!(credit.replay_source, turn.replay_source);
    assert_eq!(
        capture.turn_metadata(&turn).replay_source,
        turn.replay_source
    );
    assert_eq!(
        capture.credit_metadata(&credit).replay_source,
        turn.replay_source
    );
}

#[test]
fn capture_labels_export_authored_identity_without_changing_execution_position() {
    let capture = skip_path_capture(Rc::new(SimClock::new()), false, false);
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
        start_ns: 1,
        end_ns: 2,
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Completed,
        response_text: String::new(),
        model_response: Default::default(),
        chat_capture: None,
        prompt_tokens: None,
        completion_tokens: None,
        http: Default::default(),
    };
    for (execution, authored, profiling, kind) in [
        (0, None, None, PhaseKind::Warmup),
        (1, Some(0), Some(0), PhaseKind::Profiling),
        (0, Some(0), None, PhaseKind::Warmup),
        (1, Some(1), Some(0), PhaseKind::Profiling),
        (2, Some(2), Some(1), PhaseKind::Profiling),
    ] {
        let identity = PhaseIdentity {
            phase_index: execution,
            authored_phase_index: authored,
            phase_name: "authored-name".into(),
            phase_kind: kind,
            profiling_index: profiling,
        };
        let turn = dag_turn(0, None, None);
        let credit = turn.to_issued_credit(0, 0, None);
        let phase = if kind == PhaseKind::Warmup {
            MetricsPhase::Warmup
        } else {
            MetricsPhase::Profiling
        };
        capture.label(&credit, phase, &identity, true, &outcome);
        let labels = capture.labels.borrow();
        let label = &labels[&credit.turn_uuid];
        assert_eq!(label.execution_phase_index, Some(execution));
        assert_eq!(label.phase_index, authored);
        assert_eq!(label.profiling_index, profiling);
        assert_eq!(
            label.phase_name.as_deref(),
            authored.map(|_| "authored-name")
        );
    }
}

#[test]
fn capture_begin_preserves_explicit_materialization_phase_before_metric_join() {
    use aiperf_core::model::exchange::credit::CreditPhase;
    for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
        let capture = skip_path_capture(Rc::new(SimClock::new()), false, false);
        let mut turn = dag_turn(0, None, None);
        turn.credit_phase = phase;
        let context = capture.begin(&turn);
        assert_eq!(context.credit_phase, phase);
        assert!(capture.labels.borrow().is_empty());
    }
}

#[test]
fn raw_capture_begin_retains_only_ordinary_agent_wire_requests() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let mut capture = skip_path_capture(clock, false, false);
    capture.raw_enabled = true;
    let mut turn = dag_turn(0, None, None);
    turn.request_body = Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(
        bytes::Bytes::from_static(b"{}"),
    ));
    turn.request_headers
        .insert("authorization".to_owned(), "SECRET".to_owned());
    turn.response_capture = aiperf_core::model::exchange::transport::ResponseCapture::chat_message(
        std::num::NonZeroU32::new(1024).unwrap(),
        std::num::NonZeroU32::new(1024).unwrap(),
        None,
    );
    capture.begin(&turn);
    let pending = capture.pending_requests.borrow();
    let request = pending.get(&turn.uuid).expect("request retained at begin");
    assert_eq!(request.request_payload.as_ref(), b"{}");
    assert_eq!(
        request.record.request_headers["authorization"],
        aiperf_core::model::exchange::redact::REDACTED_VALUE
    );
    assert!(request.record.end_ns.is_none());
    assert!(
        request.record.cancellation_ns.is_none(),
        "retention is not cancellation"
    );
    drop(pending);
    capture.cancel_pending_request(Uuid::nil(), capture.clock.now_ns());
    assert_eq!(
        capture.pending_requests.borrow().len(),
        1,
        "unknown cancellation is a no-op"
    );
    capture.cancel_pending_request(turn.uuid, capture.clock.now_ns());
    assert_eq!(
        capture.pending_requests.borrow()[&turn.uuid]
            .record
            .cancellation_ns,
        Some(capture.clock.now_ns())
    );
    capture
        .record_http_exchange(
            turn.uuid,
            bytes::Bytes::from_static(br#"{"settled":true}"#),
            aiperf_core::model::exchange::measure::RequestRecord {
                end_ns: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        capture.pending_requests.borrow().is_empty(),
        "settlement drops the fallback immediately"
    );
    assert_eq!(
        capture.raw_exchanges.borrow()[&turn.uuid]
            .request_payload
            .as_ref(),
        br#"{"settled":true}"#
    );
    turn.data_policy = aiperf_core::model::exchange::credit::TurnDataPolicy::restricted_transient();
    assert!(
        capture.retain_agent_request(&turn).is_none(),
        "restricted content never retained"
    );
    turn.data_policy = aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary();
    turn.response_capture = aiperf_core::model::exchange::transport::ResponseCapture::Auto;
    assert!(
        capture.retain_agent_request(&turn).is_none(),
        "dataset path unaffected"
    );
    turn.response_capture = aiperf_core::model::exchange::transport::ResponseCapture::chat_message(
        std::num::NonZeroU32::new(1024).unwrap(),
        std::num::NonZeroU32::new(1024).unwrap(),
        None,
    );
    capture.raw_enabled = false;
    assert!(capture.retain_agent_request(&turn).is_none(), "capture off");
}

#[test]
fn raw_capture_fold_cancel_consumes_pending_request_without_changing_metrics() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let mut capture = skip_path_capture(clock, true, false);
    capture.raw_enabled = true;
    let mut turn = dag_turn(0, None, None);
    turn.request_body = Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(
        bytes::Bytes::from_static(b"{}"),
    ));
    turn.request_headers
        .insert("authorization".to_owned(), "SECRET".to_owned());
    turn.response_capture = aiperf_core::model::exchange::transport::ResponseCapture::chat_message(
        std::num::NonZeroU32::new(1024).unwrap(),
        std::num::NonZeroU32::new(1024).unwrap(),
        None,
    );
    capture.begin(&turn);
    assert!(
        capture.identities.borrow().is_empty(),
        "no finish-time identities"
    );
    assert_eq!(capture.pending_requests.borrow().len(), 1);
    capture.cancel_pending_request(turn.uuid, capture.clock.now_ns());
    let mut ingest = RecordIngest::minimal(2, 12, MetricsPhase::Profiling);
    ingest.canceled = true;
    let mut old_row = Vec::new();
    aiperf_results::records::writers::write_record_jsonl_row(
        &mut old_row,
        &CapturedRecord {
            uuid: turn.uuid,
            x_correlation_id: turn.x_correlation_id.clone(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: ingest.clone(),
        },
        &capture.metrics_config,
        false,
        &aiperf_results::records::writers::OutputsWallClock::Virtual,
    )
    .unwrap();
    capture
        .fold_record(
            ingest,
            turn.uuid,
            &turn.x_correlation_id,
            MetricsPhase::Profiling,
            None,
            None,
            None,
            None,
            0,
            None,
            None,
        )
        .unwrap();
    assert!(
        capture.pending_requests.borrow().is_empty(),
        "fallback released at fold"
    );
    let (_, records) = capture.take_streamed();
    assert_eq!(records.len(), 1);
    let record = &records[0];
    let raw = record
        .raw
        .as_ref()
        .expect("fold retains request-only exchange");
    assert_eq!(raw.request_payload.as_ref(), b"{}");
    assert_eq!(
        raw.record.request_headers["authorization"],
        aiperf_core::model::exchange::redact::REDACTED_VALUE
    );
    assert!(raw.record.cancellation_ns.is_some());
    assert!(raw.record.end_ns.is_none() && raw.record.status.is_none());
    assert!(raw.record.responses.is_empty() && raw.record.error.is_none());
    let mut new_row = Vec::new();
    aiperf_results::records::writers::write_record_jsonl_row(
        &mut new_row,
        record,
        &capture.metrics_config,
        false,
        &aiperf_results::records::writers::OutputsWallClock::Virtual,
    )
    .unwrap();
    assert_eq!(new_row, old_row, "standard cancelled row is byte-identical");
}

/// The issue-time metadata builders stamp the turn/credit DAG identity so
/// the scheduled path exports `agent_depth`/`parent_correlation_id`/
/// `root_correlation_id` exactly as issued.
#[test]
fn issue_time_metadata_stamps_dag_identity_from_credit_and_turn() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = skip_path_capture(clock, false, false);

    let credit = IssuedCredit::new(
        1,
        0,
        Uuid::from_u128(0xDA6),
        "conversation".to_string(),
        "session".to_string(),
        "request".to_string(),
        1,
        3,
        4,
        Some(4),
        2,
        None,
        None,
        2,
        Some("parent-session".to_string()),
        Some("root-session".to_string()),
        TurnAccounting::Session,
    );
    let from_credit = capture.credit_metadata(&credit);
    assert_eq!(from_credit.agent_depth, 2);
    assert_eq!(
        from_credit.parent_correlation_id.as_deref(),
        Some("parent-session")
    );
    assert_eq!(
        from_credit.root_correlation_id.as_deref(),
        Some("root-session")
    );

    let turn = dag_turn(3, Some("parent-turn"), Some("root-turn"));
    let from_turn = capture.turn_metadata(&turn);
    assert_eq!(from_turn.agent_depth, 3);
    assert_eq!(
        from_turn.parent_correlation_id.as_deref(),
        Some("parent-turn")
    );
    assert_eq!(from_turn.root_correlation_id.as_deref(), Some("root-turn"));

    let root_turn = dag_turn(0, None, None);
    let from_root = capture.turn_metadata(&root_turn);
    assert_eq!(from_root.agent_depth, 0);
    assert_eq!(from_root.parent_correlation_id, None);
    assert_eq!(from_root.root_correlation_id, None);
}

/// Worker records arrive per worker, not in global dispatch
/// order. `RunCapture::finish` must key each record to its identity by uuid,
/// emit rows in dispatch order, and stamp each record's `request_index` to its
/// global dispatch ordinal so the downstream re-ingest is collision-free
/// because a per-worker-local `request_index=Some(0)` collision would
/// otherwise panic `insert_record_at`.
#[test]
fn run_capture_finish_stamps_global_index_and_joins_worker_records() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = RunCapture::new(
        clock.clone(),
        0,
        MetricsConfig::default(),
        false,
        false,
        false,
        false,
    );
    let (a, b, c) = facts();
    // Dispatch order A, B, C.
    register_identity(&capture, "corr-a", ReplayTerminalStatus::Completed, &a);
    register_identity(&capture, "corr-b", ReplayTerminalStatus::Completed, &b);
    register_identity(&capture, "corr-c", ReplayTerminalStatus::Completed, &c);
    // Two workers: worker0 handled A then C (local slots 0, 1); worker1 handled
    // B (local slot 0). Concatenated drain order is [A, C, B] != dispatch order.
    let worker0 = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    let worker1 = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    drive_worker_request(&worker0, &a);
    drive_worker_request(&worker0, &c);
    drive_worker_request(&worker1, &b);
    let mut drained = worker0.finish_with_records().records;
    drained.extend(worker1.finish_with_records().records);
    assert_eq!(
        drained.iter().map(|(uuid, _)| *uuid).collect::<Vec<_>>(),
        vec![a.uuid, c.uuid, b.uuid],
    );
    // Both worker0 records carry local request_index Some(0)/Some(1) and
    // worker1's is Some(0): a raw re-ingest would collide.
    assert_eq!(drained[0].1.request_index, Some(0));
    assert_eq!(drained[2].1.request_index, Some(0));

    let issued: HashMap<Uuid, i64> = [(a.uuid, 111), (b.uuid, 222), (c.uuid, 333)]
        .into_iter()
        .collect();
    let captured = capture.finish(&issued, drained).unwrap();

    assert_eq!(
        captured.iter().map(|r| r.uuid).collect::<Vec<_>>(),
        vec![a.uuid, b.uuid, c.uuid],
    );
    assert_eq!(
        captured
            .iter()
            .map(|r| r.x_correlation_id.as_str())
            .collect::<Vec<_>>(),
        vec!["corr-a", "corr-b", "corr-c"],
    );
    // Global dispatch ordinal stamped dense 0..N-1 in dispatch order.
    assert_eq!(
        captured
            .iter()
            .map(|r| r.ingest.request_index)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1), Some(2)],
    );
    // uuid join: each row carries its own record; admit patched per uuid.
    for record in &captured {
        assert_eq!(record.ingest.correlation_id, record.uuid.to_string());
    }
    assert_eq!(captured[0].ingest.admit_ns, Some(111));
    assert_eq!(captured[1].ingest.admit_ns, Some(222));
    assert_eq!(captured[2].ingest.admit_ns, Some(333));
    // Re-ingest is collision-free (no insert_record_at panic) and counts all 3.
    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
    for record in &captured {
        accumulator.process_record(&record.ingest);
    }
    let summary = accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
    assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(3.0));
}

/// A phase-cancelled turn (grace expiry, run cancellation) leaves no record on
/// the retained path, exactly as the fold path never folds it: its identity is
/// skipped, its drained worker record and any unlabelled fallback are dropped,
/// and the survivors keep the ordinals they had without the discard.
#[test]
fn retained_finish_drops_phase_cancelled_turns_without_renumbering_survivors() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = RunCapture::new(
        clock.clone(),
        0,
        MetricsConfig::default(),
        false,
        false,
        false,
        false,
    );
    let (a, b, c) = facts();
    register_identity(&capture, "corr-a", ReplayTerminalStatus::Completed, &a);
    register_identity(&capture, "corr-b", ReplayTerminalStatus::Canceled, &b);
    register_identity(&capture, "corr-c", ReplayTerminalStatus::Completed, &c);
    // B drained a partial worker record before the phase cancelled it.
    let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    drive_worker_request(&worker, &a);
    drive_worker_request(&worker, &b);
    drive_worker_request(&worker, &c);
    capture.discard(b.uuid);
    // A discarded turn with no label and no drained record must not be
    // synthesized as a failure either.
    let orphan = Uuid::from_u128(0xF00D);
    capture.identities.borrow_mut().push(CaptureIdentity {
        ordinal: 3,
        uuid: orphan,
        x_correlation_id: "corr-orphan".to_string(),
        dispatch_within: None,
        context: MeasuredContext {
            credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            arrival_ns: 0,
            input_length: 1,
            requested_output_length: 1,
            metadata: RequestMetricMetadata::default(),
            report: ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: OperationControlPolicy {
                context_overflow_substrings: Arc::from([]),
                classify_context_overflow:
                    aiperf_workloads::agentx::scenario::is_context_overflow_response,
            },
        },
    });
    capture.discard(orphan);

    let issued: HashMap<Uuid, i64> = [(a.uuid, 111), (b.uuid, 222), (c.uuid, 333)]
        .into_iter()
        .collect();
    let captured = capture
        .finish(&issued, worker.finish_with_records().records)
        .unwrap();
    assert_eq!(
        captured.iter().map(|r| r.uuid).collect::<Vec<_>>(),
        vec![a.uuid, c.uuid],
    );
    assert_eq!(
        captured
            .iter()
            .map(|r| r.ingest.request_index)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(2)],
        "survivors keep their dispatch ordinals",
    );
    assert!(
        captured
            .iter()
            .all(|r| !r.ingest.canceled && !r.ingest.errored)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn sketch_streaming_errors_keep_retained_completion_tie_ordinals() {
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::metrics::MetricsStorageMode;
    use aiperf_results::records::group_record_errors_by_phase;

    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let build = |storage_mode, is_exact_fold| {
        Rc::new(RunCapture::from_policy(
            clock.clone(),
            0,
            MetricsConfig {
                storage_mode,
                ..MetricsConfig::default()
            },
            RunCapturePolicy {
                is_raw_enabled: false,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold,
                drops_agentic_overflow_records: false,
            },
            Rc::new(aiperf_core::model::distributed::issuance::DirectIssuanceAuthority::new()),
            HashMap::new(),
        ))
    };
    let retained = build(MetricsStorageMode::Exact, false);
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
        start_ns: 1,
        end_ns: 2,
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Completed,
        response_text: String::new(),
        model_response: Default::default(),
        chat_capture: None,
        prompt_tokens: None,
        completion_tokens: None,
        http: Default::default(),
    };
    let identity = PhaseIdentity {
        phase_index: 0,
        authored_phase_index: Some(0),
        phase_name: "profiling".into(),
        phase_kind: PhaseKind::Profiling,
        profiling_index: Some(0),
    };
    let mut baseline = None;
    for storage in [
        MetricsStorageMode::Exact,
        MetricsStorageMode::Sketch { compression: 500.0 },
    ] {
        let capture = build(storage, storage == MetricsStorageMode::Exact);
        let processor = CapturePhaseProcessor {
            capture: capture.clone(),
            phase: MetricsPhase::Profiling,
            identity: identity.clone(),
            has_credit_timestamp: true,
            fanout: None,
        };
        let mut credits = Vec::new();
        let mut drained = Vec::new();
        for (ordinal, uuid, message) in [
            (0, 20, "unused"),
            (1, 30, "unused"),
            (2, 10, "a"),
            (3, 3, "b"),
        ] {
            let mut turn = dag_turn(0, None, None);
            turn.uuid = Uuid::from_u128(uuid);
            let credit = IssuedCredit::new(
                ordinal,
                0,
                turn.uuid,
                "conversation".into(),
                "corr".into(),
                "request".into(),
                0,
                1,
                1,
                Some(1),
                1,
                None,
                None,
                0,
                None,
                None,
                TurnAccounting::Session,
            );
            processor.on_issue(&credit);
            capture.begin(&turn);
            if storage == MetricsStorageMode::Exact {
                retained.begin(&turn);
                retained.label(&credit, MetricsPhase::Profiling, &identity, true, &outcome);
            }
            let mut ingest = RecordIngest::minimal(1, 2, MetricsPhase::Profiling);
            if ordinal >= 2 {
                ingest.errored = true;
                ingest.error_details = Some(ErrorDetails::other(message));
            }
            // A worker-provided ordinal on one record must not leave ordinary
            // sketch with a mixed Some/None ordering key after capture joins it.
            ingest.global_dispatch_index = (ordinal == 2).then_some(999);
            capture.record_live(turn.uuid, ingest.clone());
            drained.push((turn.uuid, ingest));
            credits.push(credit);
        }
        // Complete in the opposite order; UUID order also opposes dispatch.
        for credit in credits.iter().rev() {
            processor.process_ready(credit, &outcome).unwrap();
        }
        assert!(capture.pending_dispatch_slots.borrow().is_empty());
        if matches!(storage, MetricsStorageMode::Sketch { .. }) {
            assert_eq!(capture.accumulator.borrow().record_count(), 0);
            assert_eq!(capture.accumulator.borrow().ingested_count(), 4);
        }
        let (_, errors) = capture.take_streamed();
        assert_eq!(
            errors
                .iter()
                .map(|r| r.ingest.global_dispatch_index)
                .collect::<Vec<_>>(),
            [Some(3), Some(2)]
        );
        assert!(capture.fold_dispatch_ordinals.borrow().is_empty());
        // Fresh issued UUIDs never reach begin. The first uses the real
        // processor's synthesized pre-begin cancellation fallback; the second
        // defensively normalizes a worker record carrying a stale global key.
        for (uuid, staged_worker) in [(40, false), (41, true)] {
            let mut unbegun = dag_turn(0, None, None);
            unbegun.uuid = Uuid::from_u128(uuid);
            let credit = unbegun.to_issued_credit(uuid as u64, 0, None);
            processor.on_issue(&credit);
            if staged_worker {
                let mut ingest = RecordIngest::minimal(1, 2, MetricsPhase::Profiling);
                ingest.canceled = true;
                ingest.global_dispatch_index = Some(999);
                capture.record_live(credit.turn_uuid, ingest);
            }
            let mut canceled_outcome = outcome.clone();
            canceled_outcome.terminal = ReplayTerminalStatus::Canceled;
            processor.process_ready(&credit, &canceled_outcome).unwrap();
            assert!(capture.pending_dispatch_slots.borrow().is_empty());
            assert!(capture.fold_dispatch_ordinals.borrow().is_empty());
            let (_, fallback_errors) = capture.take_streamed();
            assert_eq!(fallback_errors.len(), 1);
            assert_eq!(fallback_errors[0].uuid, credit.turn_uuid);
            assert_eq!(fallback_errors[0].ingest.global_dispatch_index, None);
            assert_eq!(
                group_record_errors_by_phase(&fallback_errors)[&0][0].code,
                Some(499)
            );
        }
        let groups = group_record_errors_by_phase(&errors);
        assert_eq!(
            groups[&0]
                .iter()
                .map(|e| e.message.as_str())
                .collect::<Vec<_>>(),
            ["a", "b"]
        );
        if storage == MetricsStorageMode::Exact {
            let issued = credits.iter().map(|c| (c.turn_uuid, 0)).collect();
            let records = retained.finish(&issued, drained).unwrap();
            baseline = Some(group_record_errors_by_phase(&records));
        }
        assert_eq!(Some(&groups), baseline.as_ref());
    }
}

#[test]
fn distributed_cancelled_dispatch_gaps_match_retained_and_fold_capture() {
    for group in 0..2 {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let build = |is_exact_fold| {
            RunCapture::from_policy(
                clock.clone(),
                0,
                MetricsConfig::default(),
                RunCapturePolicy {
                    is_raw_enabled: false,
                    needs_live_record: false,
                    needs_adaptive_record: false,
                    is_exact_fold,
                    drops_agentic_overflow_records: false,
                },
                Rc::new(
                    aiperf_core::model::distributed::issuance::DistributedAutonomousIssuer::new(
                        aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(group, 2)
                            .unwrap(),
                    ),
                ),
                HashMap::new(),
            )
        };
        let retained = build(false);
        let fold = build(true);
        let (a, b, c) = facts();
        let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        for fact in [&a, &b, &c] {
            register_identity(&retained, "corr", ReplayTerminalStatus::Completed, fact);
            drive_worker_request(&worker, fact);
        }
        retained.discard(b.uuid);
        let mut drained = worker.finish_with_records().records;
        // Retain the fold records for inspection through its error grouping lane.
        // These are completed error records, not phase-cancelled turns.
        for (_, ingest) in &mut drained {
            ingest.errored = true;
        }
        let identity = PhaseIdentity {
            phase_index: 0,
            authored_phase_index: Some(0),
            phase_name: "profiling".into(),
            phase_kind: PhaseKind::Profiling,
            profiling_index: Some(0),
        };
        for (local, (uuid, ingest)) in drained.iter().enumerate() {
            if *uuid == b.uuid {
                continue;
            }
            let credit = IssuedCredit::new(
                local as u64,
                0,
                *uuid,
                "conversation".into(),
                "corr".into(),
                "request".into(),
                0,
                1,
                1,
                Some(1),
                1,
                None,
                None,
                0,
                None,
                None,
                TurnAccounting::Session,
            );
            fold.fold_streaming(
                ingest.clone(),
                MetricsPhase::Profiling,
                &identity,
                true,
                Some(local),
                &credit,
            )
            .unwrap();
        }
        let issued = [(a.uuid, 0), (b.uuid, 0), (c.uuid, 0)]
            .into_iter()
            .collect();
        let retained = retained.finish(&issued, drained).unwrap();
        let (_, folded) = fold.take_streamed();
        let ordinals = |records: &[CapturedRecord]| {
            records
                .iter()
                .map(|record| record.ingest.global_dispatch_index)
                .collect::<Vec<_>>()
        };
        let expected = vec![Some(group as usize), Some(4 + group as usize)];
        assert_eq!(ordinals(&retained), expected);
        assert_eq!(ordinals(&folded), expected);
        assert_eq!(retained[1].ingest.session_num, 4 + u64::from(group));
        assert_eq!(folded[1].ingest.session_num, retained[1].ingest.session_num);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn scheduled_issue_stages_capture_slots_before_placement_across_repeated_roles() {
    struct CreditProbeDispatcher {
        capture: Rc<RunCapture>,
        expected_slot: usize,
    }
    #[async_trait(?Send)]
    impl TurnDispatcher for CreditProbeDispatcher {
        async fn dispatch_turn(
            &self,
            _turn: TurnToSend,
            _observer: &dyn RequestObserver,
            _on_first_token: &dyn Fn(i64),
        ) -> Result<TurnDispatchOutcome> {
            panic!("the seam test selects synchronous credit placement")
        }

        fn credit_transport(
            &self,
        ) -> Option<&dyn aiperf_workloads::scheduling::scheduled::TurnCreditTransport> {
            Some(self)
        }
    }
    #[async_trait(?Send)]
    impl aiperf_workloads::scheduling::scheduled::TurnCreditTransport for CreditProbeDispatcher {
        fn send_credit(
            &self,
            turn: TurnToSend,
            _cancellation: aiperf_core::request_execution::credit::CreditCancellation,
            _responses: aiperf_core::request_execution::credit::CreditResponses,
        ) -> Result<()> {
            // CreditPlacement calls this synchronously inside place(). A
            // producer moved after place() (or removed) fails here, before
            // begin can consume custody or labels can provide a fallback.
            assert_eq!(
                self.capture.pending_dispatch_slots.borrow().get(&turn.uuid),
                Some(&self.expected_slot),
            );
            self.capture.begin(&turn);
            Ok(())
        }

        async fn next_credit_report(
            &self,
        ) -> Option<aiperf_workloads::scheduling::scheduled::TurnCreditReport> {
            std::future::pending().await
        }

        fn cancel_credits(&self) {}

        fn local_worker_losses(&self) -> u64 {
            0
        }
    }

    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            for is_exact_fold in [false, true] {
                let capture = Rc::new(skip_path_capture(clock.clone(), is_exact_fold, false));
                for phase_index in 0..2 {
                    let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
                        clock.clone(),
                        0,
                        Rc::new(CreditProbeDispatcher {
                            capture: capture.clone(),
                            // The dispatch-slot counter is keyed by the AUTHORED
                            // phase name, so two phases that share the Profiling
                            // role but not a name each restart at 0. This fixture
                            // has no bases and proves slot restart, not disjointness.
                            expected_slot: 0,
                        }),
                        aiperf_workloads::timing::StopConfig::default(),
                        false,
                        aiperf_workloads::timing::cancellation::Phase::Profiling,
                    );
                    runtime.enable_credit_dispatch().unwrap();
                    runtime.add_record_processor(Rc::new(CapturePhaseProcessor {
                        capture: capture.clone(),
                        phase: MetricsPhase::Profiling,
                        identity: PhaseIdentity {
                            phase_index,
                            authored_phase_index: Some(phase_index),
                            phase_name: format!("profiling-{phase_index}"),
                            phase_kind: PhaseKind::Profiling,
                            profiling_index: Some(phase_index),
                        },
                        has_credit_timestamp: true,
                        fanout: None,
                    }));
                    let mut turn = dag_turn(0, None, None);
                    turn.uuid = Uuid::from_u128(phase_index as u128 + 1);
                    turn.turn_index = 0;
                    turn.num_turns = 1;
                    assert!(runtime.issue_turn(
                        turn.clone(),
                        0,
                        None,
                        Box::new(|_, _| Box::pin(async {})),
                    ));
                    // No terminal label exists and concrete credit IDs restart.
                    // The probe already began capture inside credit placement.
                    assert!(capture.labels.borrow().is_empty());
                    if is_exact_fold {
                        assert_eq!(
                            capture.pending_dispatch_slots.borrow().get(&turn.uuid),
                            Some(&0),
                        );
                        capture.discard(turn.uuid);
                    } else {
                        assert_eq!(
                            capture.identities.borrow().last().unwrap().dispatch_within,
                            Some(0),
                        );
                    }
                    assert!(capture.pending_dispatch_slots.borrow().is_empty());
                }
            }
        })
        .await;
}

#[test]
fn run_finalization_releases_unbegun_issue_slots_without_rewinding_phase_slots() {
    for is_exact_fold in [false, true] {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let capture = Rc::new(skip_path_capture(clock, is_exact_fold, false));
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
        processor.on_issue(&turn.to_issued_credit(0, 0, None));
        assert_eq!(capture.pending_dispatch_slots.borrow().len(), 1);
        assert!(capture.identities.borrow().is_empty());
        if is_exact_fold {
            // No record lane, begin, fold, or discard: still release custody.
            capture.close_record_lane().unwrap();
        } else {
            assert!(
                capture
                    .finish(&HashMap::new(), Vec::new())
                    .unwrap()
                    .is_empty()
            );
        }
        assert!(capture.pending_dispatch_slots.borrow().is_empty());
        assert_eq!(
            capture.dispatch_phase_slots.borrow().get("profiling"),
            Some(&1),
            "cleanup must not renumber consumed slots",
        );
    }
}

#[test]
fn warmup_cancelled_dispatch_slots_survive_without_labels_and_profiling_restarts() {
    for (cancelled_within, profiling_phases) in [
        (1, 1),
        (2, 1),
        (usize::MAX, 1),
        (1, 2),
        (2, 2),
        (usize::MAX, 2),
    ] {
        for group in 0..2 {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let build = |is_exact_fold| {
                Rc::new(RunCapture::from_policy(
                    clock.clone(),
                    0,
                    MetricsConfig::default(),
                    RunCapturePolicy {
                        is_raw_enabled: false,
                        needs_live_record: false,
                        needs_adaptive_record: false,
                        is_exact_fold,
                        drops_agentic_overflow_records: false,
                    },
                    Rc::new(
                        aiperf_core::model::distributed::issuance::DistributedAutonomousIssuer::new(
                            aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(
                                group, 2,
                            )
                            .unwrap(),
                        ),
                    ),
                    // One base per AUTHORED phase name: the controller keys its
                    // ordinal bases by name, so a phase whose name is not a
                    // canonical role spelling still gets its own cumulative block.
                    [
                        ("warmup".to_owned(), 0),
                        ("profiling".to_owned(), 6),
                        ("load".to_owned(), 12),
                    ]
                    .into_iter()
                    .collect(),
                ))
            };
            let retained = build(false);
            let fold = build(true);
            let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
            let mut issued = HashMap::new();
            let mut expected = Vec::new();
            let (a, b, c) = facts();
            for (phase_index, phase) in std::iter::once(MetricsPhase::Warmup)
                .chain(std::iter::repeat_n(
                    MetricsPhase::Profiling,
                    profiling_phases,
                ))
                .enumerate()
            {
                let identity = PhaseIdentity {
                    phase_index,
                    authored_phase_index: Some(phase_index),
                    phase_name: match phase_index {
                        0 => "warmup",
                        1 => "profiling",
                        _ => "load",
                    }
                    .into(),
                    phase_kind: if phase_index == 0 {
                        PhaseKind::Warmup
                    } else {
                        PhaseKind::Profiling
                    },
                    profiling_index: phase_index.checked_sub(1),
                };
                let processor = CapturePhaseProcessor {
                    capture: retained.clone(),
                    phase,
                    identity: identity.clone(),
                    has_credit_timestamp: true,
                    fanout: None,
                };
                for (within, base_fact) in [&a, &b, &c].into_iter().enumerate() {
                    let mut fact = base_fact.clone();
                    fact.uuid = Uuid::from_u128(fact.uuid.as_u128() + (phase_index as u128) * 256);
                    let credit = IssuedCredit::new(
                        within as u64,
                        0,
                        fact.uuid,
                        "conversation".into(),
                        "corr".into(),
                        "request".into(),
                        0,
                        1,
                        1,
                        Some(1),
                        1,
                        None,
                        None,
                        0,
                        None,
                        None,
                        TurnAccounting::Session,
                    );
                    // The real pre-placement hook runs even when cancellation
                    // means process()/label() never runs for this credit.
                    processor.on_issue(&credit);
                    CapturePhaseProcessor {
                        capture: fold.clone(),
                        phase,
                        identity: identity.clone(),
                        has_credit_timestamp: true,
                        fanout: None,
                    }
                    .on_issue(&credit);
                    let mut turn = dag_turn(0, None, None);
                    turn.uuid = fact.uuid;
                    retained.begin(&turn);
                    fold.begin(&turn);
                    assert!(retained.pending_dispatch_slots.borrow().is_empty());
                    drive_worker_request(&worker, &fact);
                    issued.insert(fact.uuid, 0);
                    if phase_index == 0 && within == cancelled_within {
                        retained.discard(fact.uuid);
                        fold.discard(fact.uuid);
                        assert!(!retained.labels.borrow().contains_key(&fact.uuid));
                        continue;
                    }
                    retained.labels.borrow_mut().insert(
                        fact.uuid,
                        CaptureLabel {
                            phase,
                            phase_index: Some(phase_index),
                            execution_phase_index: Some(phase_index),
                            phase_name: Some(identity.phase_name.clone()),
                            phase_kind: Some(
                                if phase_index == 0 {
                                    "warmup"
                                } else {
                                    "profiling"
                                }
                                .into(),
                            ),
                            profiling_index: identity.profiling_index,
                            has_credit_timestamp: true,
                            credit_id: within as u64,
                            terminal: ReplayTerminalStatus::Completed,
                            start_ns: fact.start_ns,
                            end_ns: fact.end_ns,
                        },
                    );
                    let mut ingest = worker.snapshot_record(fact.uuid, 0).unwrap();
                    // Retain fold rows through the existing error grouping lane.
                    ingest.errored = true;
                    fold.fold_streaming(
                        ingest,
                        phase,
                        &identity,
                        true,
                        Some(phase_index * 3 + within),
                        &credit,
                    )
                    .unwrap();
                    expected.push(Some(phase_index * 6 + within * 2 + group as usize));
                }
            }
            let retained = retained
                .finish(&issued, worker.finish_with_records().records)
                .unwrap();
            let (_, folded) = fold.take_streamed();
            for records in [&retained, &folded] {
                let actual: Vec<_> = records
                    .iter()
                    .map(|r| r.ingest.global_dispatch_index)
                    .collect();
                assert_eq!(
                    actual, expected,
                    "cancelled={cancelled_within} group={group}"
                );
                for profiling_index in 1..=profiling_phases {
                    let profiling = records
                        .iter()
                        .find(|r| r.ingest.phase_index == Some(profiling_index))
                        .unwrap();
                    assert_eq!(
                        profiling.ingest.global_dispatch_index,
                        Some(profiling_index * 6 + group as usize)
                    );
                    assert_eq!(profiling.ingest.session_num, u64::from(group));
                }
            }
        }
    }
}

/// `session_num` is the issuer's per-configured-phase credit id, not a
/// budget-derived subtraction from the run-global ordinal: a warmup that
/// issued two turns leaves the profiling phase numbered from zero even when
/// no phase ordinal base was supplied (single-process direct issuance).
#[test]
fn retained_session_num_restarts_per_configured_phase() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = RunCapture::new(
        clock.clone(),
        0,
        MetricsConfig::default(),
        false,
        false,
        false,
        false,
    );
    let (a, b, c) = facts();
    let d = RequestFacts {
        uuid: Uuid::from_u128(0xD),
        arrival_ns: 4_000_000,
        token_times_ns: &[9_000_000],
        prompt_tokens: 3,
        completion_tokens: 1,
        start_ns: 5_000_000,
        end_ns: 10_000_000,
    };
    let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    // Warmup issues A, B (credits 0, 1); profiling issues C, D (credits 0, 1).
    for (facts, phase, phase_index, credit_id) in [
        (&a, MetricsPhase::Warmup, 0, 0),
        (&b, MetricsPhase::Warmup, 0, 1),
        (&c, MetricsPhase::Profiling, 1, 0),
        (&d, MetricsPhase::Profiling, 1, 1),
    ] {
        register_identity(&capture, "corr", ReplayTerminalStatus::Completed, facts);
        let mut labels = capture.labels.borrow_mut();
        let label = labels.get_mut(&facts.uuid).unwrap();
        label.phase = phase;
        label.phase_index = Some(phase_index);
        label.execution_phase_index = Some(phase_index);
        label.credit_id = credit_id;
        drop(labels);
        drive_worker_request(&worker, facts);
    }
    let issued: HashMap<Uuid, i64> = [a.uuid, b.uuid, c.uuid, d.uuid]
        .into_iter()
        .map(|uuid| (uuid, 1))
        .collect();
    let captured = capture
        .finish(&issued, worker.finish_with_records().records)
        .unwrap();
    assert_eq!(
        captured
            .iter()
            .map(|r| (r.ingest.phase, r.ingest.session_num))
            .collect::<Vec<_>>(),
        vec![
            (MetricsPhase::Warmup, 0),
            (MetricsPhase::Warmup, 1),
            (MetricsPhase::Profiling, 0),
            (MetricsPhase::Profiling, 1),
        ],
    );
    // The run-global ordinal stays cumulative.
    assert_eq!(
        captured
            .iter()
            .map(|r| r.ingest.global_dispatch_index)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1), Some(2), Some(3)],
    );
}

/// The same request set produces a byte-identical re-ingested report whether it
/// drains from one worker or is split across two. `finish` stamps the
/// global dispatch ordinal in both cases, so the IEEE-754 fold order is
/// identical and no worker-count reorder occurs on the runner path.
#[test]
fn run_capture_finish_worker_split_matches_single_worker_byte_for_byte() {
    let build = |split: bool| -> (Vec<u8>, Option<f64>) {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let config = MetricsConfig::default();
        let capture = RunCapture::new(clock.clone(), 0, config.clone(), false, false, false, false);
        let (a, b, c) = facts();
        register_identity(&capture, "corr-a", ReplayTerminalStatus::Completed, &a);
        register_identity(&capture, "corr-b", ReplayTerminalStatus::Completed, &b);
        register_identity(&capture, "corr-c", ReplayTerminalStatus::Completed, &c);
        let drained = if split {
            let worker0 = NativeMetricsObserver::new(clock.clone(), 0, config.clone());
            let worker1 = NativeMetricsObserver::new(clock.clone(), 0, config.clone());
            drive_worker_request(&worker0, &a);
            drive_worker_request(&worker0, &c);
            drive_worker_request(&worker1, &b);
            let mut drained = worker0.finish_with_records().records;
            drained.extend(worker1.finish_with_records().records);
            drained
        } else {
            let worker = NativeMetricsObserver::new(clock.clone(), 0, config.clone());
            drive_worker_request(&worker, &a);
            drive_worker_request(&worker, &b);
            drive_worker_request(&worker, &c);
            worker.finish_with_records().records
        };
        let issued: HashMap<Uuid, i64> = [
            (a.uuid, 1_500_000),
            (b.uuid, 2_500_000),
            (c.uuid, 3_500_000),
        ]
        .into_iter()
        .collect();
        let captured = capture.finish(&issued, drained).unwrap();
        let mut accumulator = MetricsAccumulator::with_config(config);
        for record in &captured {
            accumulator.process_record(&record.ingest);
        }
        let summary = accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
        (
            serde_json::to_vec(&summary).unwrap(),
            summary.finite_value(MetricTagId::RequestCount),
        )
    };
    let (single_bytes, single_count) = build(false);
    let (split_bytes, split_count) = build(true);
    assert_eq!(single_count, Some(3.0));
    assert_eq!(split_count, Some(3.0));
    assert_eq!(
        single_bytes, split_bytes,
        "worker-split drain must re-ingest byte-identically to a single worker",
    );
}

/// The live-results sink must read a non-consuming clone. The
/// worker returns `snapshot_record` (not `drain_terminal_record`), so the
/// authoritative record stays in the worker observer and the end-of-run drain
/// still counts every live-emitted request — a live-results run cannot undercount.
#[test]
fn live_record_snapshot_does_not_consume_the_drain_record() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
    let (a, _b, _c) = facts();
    drive_worker_request(&observer, &a);
    // The live sink emits from this non-consuming clone.
    let live = observer.snapshot_record(a.uuid, 0);
    assert!(live.is_some(), "a terminal request yields a live snapshot");
    // The authoritative record is still present for the end-of-run drain.
    let drained = observer.finish_with_records().records;
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].0, a.uuid);
}

/// An identity that fails before any worker observer registers it has no drained
/// record. `finish` must synthesize an errored
/// fallback record so `RequestCount`/`ErrorRequestCount` stay exact and the run
/// does not abort fail-closed on the missing lookup.
#[test]
fn run_capture_finish_synthesizes_fallback_for_pre_worker_failures() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = RunCapture::new(
        clock.clone(),
        0,
        MetricsConfig::default(),
        false,
        false,
        false,
        false,
    );
    let (a, b, _c) = facts();
    register_identity(&capture, "corr-a", ReplayTerminalStatus::Completed, &a);
    // B is dispatched (identity + Failed label) but never reaches a worker.
    register_identity(&capture, "corr-b", ReplayTerminalStatus::Failed, &b);
    let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    drive_worker_request(&worker, &a);
    let drained = worker.finish_with_records().records;
    assert_eq!(drained.len(), 1);

    let issued: HashMap<Uuid, i64> = [(a.uuid, 111), (b.uuid, 222)].into_iter().collect();
    let captured = capture.finish(&issued, drained).unwrap();

    assert_eq!(
        captured.iter().map(|r| r.uuid).collect::<Vec<_>>(),
        vec![a.uuid, b.uuid],
    );
    assert_eq!(
        captured
            .iter()
            .map(|r| r.ingest.request_index)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1)],
    );
    assert!(!captured[0].ingest.errored);
    assert!(
        captured[1].ingest.errored,
        "the pre-worker failure is errored"
    );

    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
    for record in &captured {
        accumulator.process_record(&record.ingest);
    }
    let summary = accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
    // RequestCount counts successes only; the errored fallback lands in
    // ErrorRequestCount, so the total CompletedRequestCount is 2.
    assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(1.0));
    assert_eq!(
        summary.finite_value(MetricTagId::ErrorRequestCount),
        Some(1.0)
    );
    assert_eq!(
        summary.finite_value(MetricTagId::CompletedRequestCount),
        Some(2.0)
    );
}

/// Parity: coordinator-synthesized pre-transport records are
/// flagged so the export rows omit `root_correlation_id` exactly like the
/// pinned oracle's pre-transport error paths; worker-staged records are
/// not flagged.
#[test]
fn fallback_synthesis_flags_pre_transport_provenance() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = RunCapture::new(
        clock.clone(),
        0,
        MetricsConfig::default(),
        false,
        false,
        false,
        false,
    );
    let (a, b, _c) = facts();
    register_identity(&capture, "corr-a", ReplayTerminalStatus::Completed, &a);
    // B is dispatched but never reaches a worker: the exact-mode finish
    // synthesizes its record in `resolve_records_by_uuid`.
    register_identity(&capture, "corr-b", ReplayTerminalStatus::Failed, &b);
    let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    drive_worker_request(&worker, &a);
    let drained = worker.finish_with_records().records;

    let issued: HashMap<Uuid, i64> = [(a.uuid, 111), (b.uuid, 222)].into_iter().collect();
    let captured = capture.finish(&issued, drained).unwrap();

    assert!(!captured[0].ingest.synthesized_pre_transport);
    assert!(captured[1].ingest.synthesized_pre_transport);
    // No worker response exists to measure. Match the oracle's empty-response
    // token counts instead of turning an empty synthetic trace into real zeros.
    assert_eq!(captured[1].ingest.tokens.output, None);
    assert_eq!(captured[1].ingest.tokens.reasoning, None);

    // The metrics-only fold mode's per-turn fallback carries the same flag,
    // with the credit's registered DAG lineage root still on the ingest —
    // the omission happens at export, matching the oracle.
    let credit = IssuedCredit::new(
        0,
        0,
        b.uuid,
        "conversation".to_string(),
        "session".to_string(),
        "request".to_string(),
        0,
        1,
        4,
        Some(4),
        2,
        None,
        None,
        1,
        Some("parent-session".to_string()),
        Some("root-session".to_string()),
        TurnAccounting::Session,
    );
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
        chat_capture: None,
        start_ns: b.start_ns,
        end_ns: b.end_ns,
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Failed,
        response_text: String::new(),
        model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata::default(),
        prompt_tokens: None,
        completion_tokens: None,
        http: aiperf_core::model::exchange::measure::RequestTrace::default(),
    };
    let ingest = capture.synthesize_streaming_fallback(&credit, &outcome);
    assert!(ingest.synthesized_pre_transport);
    assert!(ingest.errored);
    assert_eq!(ingest.tokens.output, None);
    assert_eq!(ingest.tokens.reasoning, None);
    assert_eq!(
        ingest.root_correlation_id.as_deref(),
        Some("root-session"),
        "the registered lineage root stays on the ingest; only the export stamps omit it"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn credit_fallback_preserves_absent_input_measurement_in_fold_modes() {
    for sketch in [false, true] {
        for (hint, input_tokens, staged) in [
            (0, None, false),
            (1, None, false),
            (1, Some(0), false),
            (1, Some(4), false),
            (1, None, true),
            (1, Some(0), true),
            (1, Some(4), true),
        ] {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let config = MetricsConfig {
                storage_mode: if sketch {
                    aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression: 100.0 }
                } else {
                    aiperf_core::model::metrics::MetricsStorageMode::Exact
                },
                ..MetricsConfig::default()
            };
            let capture = Rc::new(RunCapture::new(
                clock.clone(),
                0,
                config,
                false,
                false,
                false,
                !sketch,
            ));
            let mut turn = dag_turn(0, None, None);
            turn.input_length = hint;
            turn.input_tokens = input_tokens;
            let credit = turn.to_issued_credit(0, 0, None);
            assert_eq!(credit.input_tokens, input_tokens);
            let mut context = capture.begin(&turn);
            // Worker materialization can replace a deferred placeholder. Its
            // measured record must win over the credit's optional count.
            let expected = if staged { Some(9) } else { input_tokens };
            if staged {
                context.metadata.client_input_tokens = Some(expected);
                let observer =
                    NativeMetricsObserver::new(clock.clone(), 0, capture.metrics_config.clone());
                observer.register_metadata(turn.uuid, context.metadata);
                observer.on_arrival(turn.uuid, 0, hint, turn.max_output_tokens);
                observer.on_terminal(turn.uuid, ReplayTerminalStatus::Failed);
                capture.record_live(turn.uuid, observer.snapshot_record(turn.uuid, 0).unwrap());
            }
            let outcome = TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                chat_capture: None,
                start_ns: 0,
                end_ns: 0,
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Failed,
                response_text: String::new(),
                model_response:
                    aiperf_core::model::exchange::measure::ModelResponseMetadata::default(),
                prompt_tokens: None,
                completion_tokens: None,
                http: aiperf_core::model::exchange::measure::RequestTrace::default(),
            };
            let processor = CapturePhaseProcessor {
                capture: capture.clone(),
                phase: MetricsPhase::Profiling,
                identity: PhaseIdentity {
                    phase_index: 0,
                    authored_phase_index: Some(0),
                    phase_name: "profiling".to_string(),
                    phase_kind: PhaseKind::Profiling,
                    profiling_index: Some(0),
                },
                has_credit_timestamp: true,
                fanout: None,
            };
            processor.process_ready(&credit, &outcome).unwrap();
            let (accumulator, records) = capture.take_streamed();
            let summary =
                accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
            assert_eq!(
                summary.finite_value(MetricTagId::ErrorRequestCount),
                Some(1.0)
            );
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].ingest.tokens.client_input, expected);
            assert_eq!(
                summary.finite_value(MetricTagId::ErrorInputSequenceLength),
                expected.map(|count| count as f64)
            );
            let mut raw = Vec::new();
            aiperf_results::records::writers::write_record_jsonl_row(
                &mut raw,
                &records[0],
                &capture.metrics_config,
                false,
                &aiperf_results::records::writers::OutputsWallClock::Virtual,
            )
            .unwrap();
            let row: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            match expected {
                Some(count) => assert_eq!(
                    row["metrics"]["error_isl"]["value"].as_f64(),
                    Some(count as f64)
                ),
                None => assert!(
                    row["metrics"].get("error_isl").is_none(),
                    "{}",
                    String::from_utf8_lossy(&raw)
                ),
            }
            println!(
                "sketch={sketch} hint={hint} input_tokens={input_tokens:?} worker_staged={staged}: {}",
                String::from_utf8_lossy(&raw)
            );
            // Retained fallback has the same optional materialized measurement.
            let retained = RunCapture::new(
                clock,
                0,
                MetricsConfig::default(),
                false,
                false,
                false,
                false,
            );
            retained.begin(&turn);
            let records = retained
                .resolve_records_by_uuid(
                    retained.identities.borrow().iter(),
                    &HashMap::new(),
                    Vec::new(),
                )
                .unwrap();
            assert_eq!(records[&turn.uuid].tokens.client_input, input_tokens);
        }
    }
}

/// Folding each completed record into the exact accumulator in
/// completion order, stamping the absolute dispatch `request_index` — and merging
/// that accumulator into the report yields byte-identical exported results to the
/// retained-record path's dispatch-order re-ingest, for BOTH the profiling and warmup
/// windows and including an errored record's accounting. This is the core contract:
/// exact-fold keeps exact NaN-sparse columns (not the sketch approximation), so the
/// mid-run fold-and-drop is invisible in the summary.
#[test]
fn exact_fold_matches_compatibility_retain_byte_for_byte() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let config = MetricsConfig::default();

    // Four realistic worker-drained records; array index i is dispatch ordinal i.
    let source_facts = [
        RequestFacts {
            uuid: Uuid::from_u128(0x11),
            arrival_ns: 1_000_000,
            token_times_ns: &[5_000_000, 8_000_000],
            prompt_tokens: 4,
            completion_tokens: 2,
            start_ns: 2_000_000,
            end_ns: 9_000_000,
        },
        RequestFacts {
            uuid: Uuid::from_u128(0x22),
            arrival_ns: 2_000_000,
            token_times_ns: &[6_000_000, 10_000_000, 14_000_000],
            prompt_tokens: 5,
            completion_tokens: 3,
            start_ns: 3_000_000,
            end_ns: 15_000_000,
        },
        RequestFacts {
            uuid: Uuid::from_u128(0x33),
            arrival_ns: 3_000_000,
            token_times_ns: &[7_000_000, 9_000_000],
            prompt_tokens: 6,
            completion_tokens: 2,
            start_ns: 4_000_000,
            end_ns: 12_000_000,
        },
        RequestFacts {
            uuid: Uuid::from_u128(0x44),
            arrival_ns: 4_000_000,
            token_times_ns: &[8_000_000],
            prompt_tokens: 7,
            completion_tokens: 1,
            start_ns: 5_000_000,
            end_ns: 8_000_000,
        },
    ];
    // Per-record coordinator-owned facts: phase (mix of warmup + profiling),
    // session number, admit ns, and whether the record errored (record 3).
    let phases = [
        MetricsPhase::Profiling,
        MetricsPhase::Warmup,
        MetricsPhase::Profiling,
        MetricsPhase::Profiling,
    ];
    let admits = [1_500_000i64, 2_500_000, 3_500_000, 4_500_000];
    let is_errored = [false, false, false, true];

    // Build the drained ingests fresh (dispatch order), applying the errored flag.
    let build_records = || -> Vec<RecordIngest> {
        source_facts
            .iter()
            .enumerate()
            .map(|(i, facts)| {
                let observer = NativeMetricsObserver::new(clock.clone(), 0, config.clone());
                drive_worker_request(&observer, facts);
                let mut ingest = observer
                    .finish_with_records()
                    .records
                    .into_iter()
                    .next()
                    .unwrap()
                    .1;
                ingest.errored = is_errored[i];
                ingest
            })
            .collect()
    };

    // Retained-record reference: patch coordinator-owned fields and process them
    // in dispatch order.
    let reference_summary = |phase: MetricsPhase| -> Vec<u8> {
        let mut accumulator = MetricsAccumulator::with_config(config.clone());
        for (i, mut ingest) in build_records().into_iter().enumerate() {
            ingest.phase = phases[i];
            ingest.session_num = i as u64;
            ingest.admit_ns = Some(admits[i]);
            ingest.request_index = Some(i);
            accumulator.process_record(&ingest);
        }
        serde_json::to_vec(&accumulator.export_results(&ExportContext::phase(phase))).unwrap()
    };

    // Fold each record in reverse completion order to validate order-independent
    // absolute-slot placement in the capture's exact
    // accumulator, then merge it into a fresh report accumulator.
    let subject_summary = |phase: MetricsPhase| -> Vec<u8> {
        let capture = RunCapture::new(clock.clone(), 0, config.clone(), false, false, false, true);
        assert!(
            capture.exact_fold && !capture.metrics_only,
            "exact-fold keeps EXACT storage, not sketch"
        );
        let records = build_records();
        for i in (0..records.len()).rev() {
            capture
                .fold_record(
                    records[i].clone(),
                    source_facts[i].uuid,
                    "corr",
                    phases[i],
                    None,
                    None,
                    None,
                    None,
                    i as u64,
                    Some(admits[i]),
                    Some(i),
                )
                .unwrap();
        }
        let (streamed, errored_records) = capture.take_streamed();
        assert_eq!(
            errored_records.len(),
            1,
            "only the errored record is retained; the rest are dropped"
        );
        let mut accumulator = MetricsAccumulator::with_config(config.clone());
        accumulator.merge(&streamed).unwrap();
        serde_json::to_vec(&accumulator.export_results(&ExportContext::phase(phase))).unwrap()
    };

    assert_eq!(
        reference_summary(MetricsPhase::Profiling),
        subject_summary(MetricsPhase::Profiling),
        "profiling window must be byte-identical to the retain path",
    );
    assert_eq!(
        reference_summary(MetricsPhase::Warmup),
        subject_summary(MetricsPhase::Warmup),
        "warmup window must be byte-identical to the retain path",
    );
}

#[tokio::test(flavor = "current_thread")]
async fn exact_fold_record_lane_reuses_row_values_without_changing_bytes_or_summary() {
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_results::records::writers::OutputsWallClock,
        aiperf_results::records::writers::RecordArtifact,
        aiperf_results::records::writers::write_record_jsonl_row,
    };

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("records.jsonl");
    let config = MetricsConfig::default();
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let mut capture = RunCapture::new(clock, 0, config.clone(), false, false, false, true);
    let lane = RecordArtifactLane::new(
        Some(RecordArtifact {
            path: path.clone(),
            wall_clock: OutputsWallClock::Virtual,
        }),
        None,
        None,
        None,
        None,
        true,
        aiperf_core::model::metrics::RecordMetricPolicy::of(&config),
        aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
    )
    .unwrap()
    .unwrap();
    let worker = crate::kernel::output_worker::OutputWorker::start().unwrap();
    capture.record_lane = Some(worker.handle().adopt_native(lane, config.clone()).unwrap());
    let mut expected_bytes = Vec::new();
    let mut reference = MetricsAccumulator::with_config(config.clone());
    for (case, row) in [7, 1, 9, 11].into_iter().enumerate() {
        let start = 1_000_000_000 + case as i64 * 200_000_000;
        let mut ingest = RecordIngest::minimal(start, start + 150_000_000, MetricsPhase::Profiling);
        ingest.request_index = Some(row);
        ingest.session_num = case as u64;
        ingest.admit_ns = Some(start - 5_000_000);
        ingest.errored = case == 1;
        ingest.canceled = case == 2;
        ingest.is_prewarm = case == 3;
        if case == 0 {
            ingest.first_token_ns = Some(start + 20_000_000);
            let arrivals: Vec<_> = (0..1001)
                .map(|gap| start + 20_000_000 + gap * 10_000)
                .collect();
            ingest.set_token_arrivals(&arrivals);
            ingest.tokens.input = Some(100);
            ingest.tokens.output = Some(1001);
        }
        let uuid = Uuid::from_u128(case as u128 + 1);
        let captured = CapturedRecord {
            uuid,
            x_correlation_id: "corr".to_owned(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: ingest.clone(),
        };
        write_record_jsonl_row(
            &mut expected_bytes,
            &captured,
            &config,
            true,
            &OutputsWallClock::Virtual,
        )
        .unwrap();
        reference.process_record(&ingest);
        capture
            .fold_record(
                ingest,
                uuid,
                "corr",
                MetricsPhase::Profiling,
                None,
                None,
                None,
                None,
                case as u64,
                Some(start - 5_000_000),
                Some(row),
            )
            .unwrap();
    }
    let receipt = capture.finish_record_lane().await.unwrap().unwrap();
    assert_eq!(receipt.accepted_records, 4);
    assert_eq!(receipt.processed_records, 4);
    assert_eq!(receipt.native_rows.records, 3);
    assert_eq!(receipt.native_rows.records_filtered, 1);
    assert!(receipt.is_flushed);
    worker.shutdown().await.unwrap();
    assert_eq!(std::fs::read(path).unwrap(), expected_bytes);
    let (streamed, _) = capture.take_streamed();
    assert_eq!(
        serde_json::to_vec(&streamed.export_results(&ExportContext::all())).unwrap(),
        serde_json::to_vec(&reference.export_results(&ExportContext::all())).unwrap(),
    );
}

/// Exact-fold sets the fold-and-drop flags (so the worker consumes each record out
/// of its observer) and assigns dense `0..N` dispatch ordinals at begin, consumed
/// once at completion. A plain exact (retain) capture folds nothing.
#[test]
fn exact_fold_flags_and_dense_dispatch_ordinals() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let config = MetricsConfig::default();
    let capture = RunCapture::new(clock.clone(), 0, config.clone(), false, false, false, true);
    assert!(
        capture.folds_records(),
        "exact-fold is a fold-and-drop mode"
    );
    assert!(
        capture.wants_live_record(),
        "the worker must return each record so the fold can consume it"
    );
    let a = Uuid::from_u128(0xA1);
    let b = Uuid::from_u128(0xB2);
    let c = Uuid::from_u128(0xC3);
    assert_eq!(capture.assign_fold_ordinal(a), 0);
    assert_eq!(capture.assign_fold_ordinal(b), 1);
    assert_eq!(capture.assign_fold_ordinal(c), 2);
    assert_eq!(capture.take_fold_ordinal(b), Some(1));
    assert_eq!(capture.take_fold_ordinal(b), None, "consumed exactly once");
    assert_eq!(capture.take_fold_ordinal(a), Some(0));
    assert_eq!(capture.take_fold_ordinal(c), Some(2));

    // The default exact (retain) capture folds nothing and needs no live record.
    let retain = RunCapture::new(clock, 0, config, false, false, false, false);
    assert!(!retain.folds_records());
    assert!(!retain.wants_live_record());
}

/// The mid-run cache-reporting hint latches once per capture: the first
/// record reporting prompt tokens without cache reads warns, later ones do
/// not, and a reported cache-read of 0 never triggers it.
#[test]
fn cache_hint_latches_once_per_capture() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = RunCapture::new(
        clock,
        0,
        MetricsConfig::default(),
        false,
        false,
        false,
        false,
    );
    let mut ingest = RecordIngest::minimal(
        1_000_000,
        2_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );

    // No usage: no latch.
    capture.hint_cache_reporting(&ingest);
    assert!(!capture.cache_hint_emitted.get());

    // A reported cache-read of 0 counts as reported: no latch.
    ingest.usage.prompt_tokens = Some(9);
    ingest.usage.prompt_cache_read_tokens = Some(0);
    capture.hint_cache_reporting(&ingest);
    assert!(!capture.cache_hint_emitted.get());

    // Prompt tokens without cache reads: warn once and latch.
    ingest.usage.prompt_cache_read_tokens = None;
    capture.hint_cache_reporting(&ingest);
    assert!(capture.cache_hint_emitted.get());

    // Latched: subsequent triggering records do not re-warn (the latch
    // short-circuits before the predicate).
    capture.hint_cache_reporting(&ingest);
    assert!(capture.cache_hint_emitted.get());
}

#[test]
fn default_capture_preserves_error_details_without_raw_payloads() {
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::exchange::measure::ErrorKind;
    use aiperf_core::model::exchange::measure::ReportTypeOverride;
    use aiperf_core::model::exchange::measure::RequestRecord;

    let cases = [
        ErrorDetails {
            response_observation: Some(
                aiperf_core::model::exchange::measure::error::ResponseErrorObservation::ChatFirstChoiceInteger,
            ),
            ..ErrorDetails::invalid_inference_result(1)
        },
        ErrorDetails::http(401, "authentication rejected"),
        ErrorDetails::http(500, "inference server failed"),
        ErrorDetails::from(std::io::Error::new(
            std::io::ErrorKind::ConnectionRefused,
            "TCP connect: Connection refused",
        )),
        ErrorDetails {
            kind: ErrorKind::Timeout,
            ..ErrorDetails::other("response deadline elapsed")
        },
        ErrorDetails {
            kind: ErrorKind::Http,
            code: Some(503),
            message: "failed https://alice:credential@host.test/v1?opaque=private-value".into(),
            cause: Some("https://host.test/?opaque=private-cause".into()),
            cause_chain: Some(vec!["https://host.test/?opaque=private-chain".into()]),
            response_observation: None,
            timeout_deadline: None,
            report_type_override: Some(ReportTypeOverride::Endpoint(
                "https://host.test/?opaque=private-type".into(),
            )),
        },
    ];
    for error in cases {
        let expected = error.clone().into_redacted();
        for (exact_fold, sketch) in [(false, false), (true, false), (false, true)] {
            let folds_records = exact_fold || sketch;
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let capture = RunCapture::new(
                clock.clone(),
                0,
                MetricsConfig {
                    storage_mode: if sketch {
                        aiperf_core::model::metrics::MetricsStorageMode::Sketch {
                            compression: 100.0,
                        }
                    } else {
                        aiperf_core::model::metrics::MetricsStorageMode::Exact
                    },
                    ..Default::default()
                },
                false,
                !folds_records,
                false,
                exact_fold,
            );
            let (request, _, _) = facts();
            capture
                .record_http_exchange(
                    request.uuid,
                    bytes::Bytes::from_static(b"private request payload"),
                    RequestRecord {
                        error: Some(error.clone()),
                        ..RequestRecord::started(0)
                    },
                )
                .unwrap();
            let captured = if folds_records {
                let mut ingest = RecordIngest::minimal(10, 20, MetricsPhase::Profiling);
                ingest.errored = true;
                capture
                    .fold_record(
                        ingest,
                        request.uuid,
                        "corr-error",
                        MetricsPhase::Profiling,
                        Some(0),
                        None,
                        None,
                        None,
                        0,
                        None,
                        Some(0),
                    )
                    .unwrap();
                let (accumulator, captured) = capture.take_streamed();
                let entry = accumulator
                    .error_summary()
                    .get(&(
                        expected.code,
                        expected.report_type().to_owned(),
                        expected.message.clone(),
                    ))
                    .expect("folded error summary must retain transport details");
                assert_eq!(entry.count, 1);
                captured
            } else {
                register_identity(
                    &capture,
                    "corr-error",
                    ReplayTerminalStatus::Failed,
                    &request,
                );
                let worker = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
                worker.on_arrival(request.uuid, request.arrival_ns, 4, 8);
                worker.on_terminal(request.uuid, ReplayTerminalStatus::Failed);
                capture.record_live(
                    request.uuid,
                    worker.snapshot_record(request.uuid, 0).unwrap(),
                );
                let credit = IssuedCredit::new(
                    0,
                    request.arrival_ns,
                    request.uuid,
                    "conversation".into(),
                    "corr-error".into(),
                    "request".into(),
                    0,
                    1,
                    4,
                    Some(4),
                    8,
                    None,
                    None,
                    0,
                    None,
                    None,
                    TurnAccounting::Session,
                );
                let live = capture.snapshot_live(&credit).unwrap();
                assert_eq!(live.ingest.error_details.as_ref(), Some(&expected));
                assert!(live.raw.is_none());
                assert_eq!(
                    capture.error_details.borrow().get(&request.uuid),
                    Some(&expected),
                    "live output must not consume final diagnostic custody"
                );
                let issued = [(request.uuid, request.arrival_ns)].into_iter().collect();
                capture
                    .finish(&issued, worker.finish_with_records().records)
                    .unwrap()
            };
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].ingest.error_details.as_ref(), Some(&expected));
            assert!(captured[0].raw.is_none(), "error detail is not raw capture");
            assert!(capture.raw_exchanges.borrow().is_empty());
            assert!(
                capture.error_details.borrow().is_empty(),
                "settled diagnostics must be drained"
            );
            let grouped = group_record_errors(&captured);
            assert_eq!(grouped.len(), 1);
            assert_eq!(grouped[0].code, expected.code);
            assert_eq!(grouped[0].error_type, expected.report_type());
            assert_eq!(grouped[0].message, expected.message);
            assert_eq!(grouped[0].count, 1);
            assert_eq!(grouped[0].projection_parts.len(), 1);
            assert_eq!(
                grouped[0].projection_parts[0].condition,
                expected.response_observation.map(
                    aiperf_core::model::report::report_output::ErrorProjectionCondition::Parser
                )
            );
        }
    }
}

/// `record_http_exchange` classifies context-overflow from the transport's real
/// error text UNCONDITIONALLY (raw-artifact retention off), and `finish` joins
/// that classification onto the record's `RecordIngest` by uuid. Covers the
/// classified-true, classified-false, and no-exchange-recorded (success) cases
/// in one pass through `finish` -- the general (non-agentx-gated) pipeline this
/// task wires context_overflow_count through.
#[test]
fn context_overflow_is_classified_from_captured_error_and_joined_at_finish() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    // raw_enabled = false: proves classification does not depend on raw retention.
    let capture = RunCapture::new(
        clock.clone(),
        0,
        MetricsConfig::default(),
        false,
        false,
        false,
        false,
    );
    let (overflow, plain_error, success) = facts();
    register_identity(
        &capture,
        "corr-overflow",
        ReplayTerminalStatus::Completed,
        &overflow,
    );
    register_identity(
        &capture,
        "corr-plain-error",
        ReplayTerminalStatus::Completed,
        &plain_error,
    );
    register_identity(
        &capture,
        "corr-success",
        ReplayTerminalStatus::Completed,
        &success,
    );

    capture
        .record_http_exchange(
            overflow.uuid,
            bytes::Bytes::new(),
            aiperf_core::model::exchange::measure::RequestRecord {
                error: Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
                    400,
                    "Error: This model's maximum context length is 4096 tokens.",
                )),
                ..aiperf_core::model::exchange::measure::RequestRecord::started(0)
            },
        )
        .unwrap();
    capture
        .record_http_exchange(
            plain_error.uuid,
            bytes::Bytes::new(),
            aiperf_core::model::exchange::measure::RequestRecord {
                error: Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
                    503,
                    "Service temporarily unavailable.",
                )),
                ..aiperf_core::model::exchange::measure::RequestRecord::started(0)
            },
        )
        .unwrap();
    // `success` never calls record_http_exchange, matching a request whose
    // worker completed without a captured exchange (e.g. no raw artifact and
    // no error) -- context_overflow must default to false, not panic.

    let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    drive_worker_request(&worker, &overflow);
    drive_worker_request(&worker, &plain_error);
    drive_worker_request(&worker, &success);
    let drained = worker.finish_with_records().records;

    let issued: HashMap<Uuid, i64> = [(overflow.uuid, 1), (plain_error.uuid, 2), (success.uuid, 3)]
        .into_iter()
        .collect();
    let captured = capture.finish(&issued, drained).unwrap();

    let by_uuid: HashMap<Uuid, bool> = captured
        .iter()
        .map(|record| (record.uuid, record.ingest.context_overflow))
        .collect();
    assert!(by_uuid[&overflow.uuid]);
    assert!(!by_uuid[&plain_error.uuid]);
    assert!(!by_uuid[&success.uuid]);
}

/// A capture built through the production policy seam with the scenario gate.
fn skip_path_capture(clock: Rc<dyn Clock>, exact_fold: bool, drops: bool) -> RunCapture {
    RunCapture::from_policy(
        clock,
        0,
        MetricsConfig::default(),
        RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: exact_fold,
            drops_agentic_overflow_records: drops,
        },
        crate::kernel::distributed_hooks::issuance_authority_from_env(),
        HashMap::new(),
    )
}

fn overflow_error() -> aiperf_core::model::exchange::measure::RequestRecord {
    aiperf_core::model::exchange::measure::RequestRecord {
        error: Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
            400,
            "Error: This model's maximum context length is 4096 tokens.",
        )),
        ..aiperf_core::model::exchange::measure::RequestRecord::started(0)
    }
}

/// Under an AGENTIC_REPLAY scenario (Python `_drop_agentic_overflow_records`),
/// the retained path flags a classified context-overflow record
/// `context_overflow_skip`, and the accumulator keeps it out of every metric
/// while counting it on the skip-path side channel. Without the scenario gate
/// the same record stays a normal metric-path overflow.
#[test]
fn agentic_replay_context_overflow_takes_the_skip_path_at_finish() {
    for drops in [true, false] {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let capture = skip_path_capture(clock.clone(), false, drops);
        let (overflow, plain_error, success) = facts();
        for (corr, facts) in [
            ("corr-overflow", &overflow),
            ("corr-plain-error", &plain_error),
            ("corr-success", &success),
        ] {
            register_identity(&capture, corr, ReplayTerminalStatus::Completed, facts);
        }
        capture
            .record_http_exchange(overflow.uuid, bytes::Bytes::new(), overflow_error())
            .unwrap();
        let worker = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        drive_worker_request(&worker, &overflow);
        drive_worker_request(&worker, &plain_error);
        drive_worker_request(&worker, &success);
        let drained = worker.finish_with_records().records;
        let issued: HashMap<Uuid, i64> =
            [(overflow.uuid, 1), (plain_error.uuid, 2), (success.uuid, 3)]
                .into_iter()
                .collect();
        let captured = capture.finish(&issued, drained).unwrap();

        let skip: HashMap<Uuid, bool> = captured
            .iter()
            .map(|record| (record.uuid, record.ingest.context_overflow_skip))
            .collect();
        assert_eq!(skip[&overflow.uuid], drops);
        assert!(!skip[&plain_error.uuid]);
        assert!(!skip[&success.uuid]);

        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
        for record in &captured {
            accumulator.process_record(&record.ingest);
        }
        let summary = accumulator.summarize();
        let request_count = summary
            .finite_value(aiperf_core::model::report::metric_tag::MetricTagId::RequestCount)
            .unwrap_or(0.0);
        if drops {
            assert_eq!(summary.skipped_context_overflow_count(), 1);
            assert_eq!(request_count, 2.0, "the skipped record is in no metric");
            assert_eq!(
                summary
                    .finite_value(
                        aiperf_core::model::report::metric_tag::MetricTagId::ContextOverflowCount
                    )
                    .unwrap_or(0.0),
                0.0
            );
        } else {
            assert_eq!(summary.skipped_context_overflow_count(), 0);
            assert_eq!(request_count, 3.0);
        }
    }
}

/// The fold-and-drop path counts a skipped context-overflow record on the
/// accumulator's side channel and retains nothing for the artifact lane or
/// the error grouping, even though the record errored.
#[test]
fn agentic_replay_context_overflow_takes_the_skip_path_on_fold() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let capture = skip_path_capture(clock, true, true);
    let overflow = Uuid::from_u128(0xF1);
    let plain = Uuid::from_u128(0xF2);
    capture
        .record_http_exchange(overflow, bytes::Bytes::new(), overflow_error())
        .unwrap();
    for (index, uuid) in [overflow, plain].into_iter().enumerate() {
        let mut ingest = RecordIngest::minimal(10, 20, MetricsPhase::Profiling);
        ingest.errored = true;
        capture
            .fold_record(
                ingest,
                uuid,
                "corr",
                MetricsPhase::Profiling,
                Some(0),
                None,
                None,
                None,
                index as u64,
                None,
                Some(index),
            )
            .unwrap();
    }
    let (accumulator, errored) = capture.take_streamed();
    assert_eq!(errored.len(), 1, "only the non-overflow error is retained");
    assert_eq!(errored[0].uuid, plain);
    let summary = accumulator.export_results(&ExportContext::phase(MetricsPhase::Profiling));
    assert_eq!(summary.skipped_context_overflow_count(), 1);
    assert_eq!(
        summary
            .finite_value(aiperf_core::model::report::metric_tag::MetricTagId::ErrorRequestCount)
            .unwrap_or(0.0),
        1.0
    );
    assert_eq!(
        accumulator
            .error_summary()
            .values()
            .map(|entry| entry.count)
            .sum::<usize>(),
        1
    );
}

/// `session_num` must stay unique across the merged artifact set when
/// several `workers > 1` OS threads each build their own `RunCapture` — the
/// real shape `execute_scheduled_pipeline` builds per thread
/// (`rust/crates/engine/src/phase/execute/sharding.rs`), each with its own
/// dense-local-`0..N` credit sequence but sharing the run's
/// [`IssuanceAuthority`] over its own residue class, exactly as
/// `global_dispatch_index` already tiles collision-free across shards.
/// `session_num` must not come straight from the per-shard credit id: both
/// shards' first request would then stamp `session_num = 0`.
#[test]
fn run_capture_session_num_is_unique_across_worker_threads() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let workers = 2u32;
    let policy = RunCapturePolicy {
        is_raw_enabled: false,
        needs_live_record: false,
        needs_adaptive_record: false,
        is_exact_fold: false,
        drops_agentic_overflow_records: false,
    };
    let build_shard = |thread_id: usize| -> RunCapture {
        let partition =
            crate::kernel::worker_group_origin::two_level_partition(0, 1, thread_id, workers)
                .unwrap();
        let issuance: Rc<dyn IssuanceAuthority> = Rc::new(
            aiperf_core::model::distributed::issuance::DistributedAutonomousIssuer::new(partition),
        );
        RunCapture::from_policy(
            clock.clone(),
            0,
            MetricsConfig::default(),
            policy,
            issuance,
            HashMap::new(),
        )
    };
    let capture0 = build_shard(0);
    let capture1 = build_shard(1);

    let (a, b, c) = facts();
    let d = RequestFacts {
        uuid: Uuid::from_u128(0xD),
        arrival_ns: 4_000_000,
        token_times_ns: &[9_000_000],
        prompt_tokens: 3,
        completion_tokens: 1,
        start_ns: 5_000_000,
        end_ns: 10_000_000,
    };

    // Shard 0 dispatches A, C (its own local credits 0, 1); shard 1 dispatches
    // B, D (its own local credits 0, 1) — mirroring two worker threads each
    // numbering their own `CreditCounter` from zero.
    register_identity(&capture0, "corr-a", ReplayTerminalStatus::Completed, &a);
    register_identity(&capture0, "corr-c", ReplayTerminalStatus::Completed, &c);
    register_identity(&capture1, "corr-b", ReplayTerminalStatus::Completed, &b);
    register_identity(&capture1, "corr-d", ReplayTerminalStatus::Completed, &d);

    let worker0 = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    drive_worker_request(&worker0, &a);
    drive_worker_request(&worker0, &c);
    let worker1 = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    drive_worker_request(&worker1, &b);
    drive_worker_request(&worker1, &d);

    let issued0: HashMap<Uuid, i64> = [(a.uuid, 111), (c.uuid, 333)].into_iter().collect();
    let issued1: HashMap<Uuid, i64> = [(b.uuid, 222), (d.uuid, 444)].into_iter().collect();
    let captured0 = capture0
        .finish(&issued0, worker0.finish_with_records().records)
        .unwrap();
    let captured1 = capture1
        .finish(&issued1, worker1.finish_with_records().records)
        .unwrap();

    let mut session_nums: Vec<u64> = captured0
        .iter()
        .chain(captured1.iter())
        .map(|r| r.ingest.session_num)
        .collect();
    session_nums.sort_unstable();
    let mut unique = session_nums.clone();
    unique.dedup();
    assert_eq!(
        unique.len(),
        session_nums.len(),
        "session_num collided across worker threads in the merged artifact set: {session_nums:?}"
    );
}
