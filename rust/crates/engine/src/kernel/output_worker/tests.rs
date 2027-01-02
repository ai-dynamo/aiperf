// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic thread, ownership, coverage and failure controls for ordinary output.

use std::future::Future;
use std::path::Path;
use std::task::Poll;

use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::captured::{CapturedHttpExchange, CapturedModelOutput};
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use aiperf_results::records::selected_outputs::{FragmentPresence, SelectedOutputsScratch};
use aiperf_results::records::writers::{OutputsArtifact, RecordArtifact};

use super::*;
use crate::kernel::output_worker::RecordLanePaths;

fn native_lane(
    paths: RecordLanePaths,
    metrics: &MetricsConfig,
) -> anyhow::Result<RecordArtifactLane> {
    RecordArtifactLane::new(
        paths.records,
        paths.raw,
        paths.records_csv,
        paths.records_parquet,
        paths.outputs,
        paths.include_trace,
        aiperf_core::model::metrics::RecordMetricPolicy::of(metrics),
        ProfileArtifactContract::Native,
    )?
    .ok_or_else(|| anyhow::anyhow!("test native lane has no enabled artifacts"))
}

fn native(
    handle: &OutputWorkerHandle,
    paths: RecordLanePaths,
    metrics: MetricsConfig,
) -> anyhow::Result<OutputProducer> {
    let lane = native_lane(paths, &metrics)?;
    Ok(handle.adopt_native(lane, metrics)?)
}

fn captured(id: u128, phase: Phase) -> CapturedRecord {
    let mut ingest = RecordIngest::minimal(1_000_000, 10_000_000 - id as i64, phase);
    ingest.session_num = id as u64;
    ingest.first_token_ns = Some(2_000_000);
    ingest.tokens.input = Some(8);
    ingest.tokens.output = Some(3);
    ingest.tokens.requested_output = Some(3);
    CapturedRecord {
        uuid: uuid::Uuid::from_u128(id),
        x_correlation_id: format!("capture-{id}"),
        output: CapturedModelOutput::from_parts("reasonvisible", Some("reason")),
        raw: None,
        ingest,
    }
}

#[tokio::test(flavor = "current_thread")]
async fn processor_writers_share_selected_authority_without_stopping_each_other() {
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let handle = worker.handle();
    let first = handle.inline_writer();
    let second = handle.inline_writer();
    let target = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let mut owners = Vec::new();
    for (index, local) in [&first, &second].into_iter().enumerate() {
        let selected = local
            .adopt_selected(spool(), MetricsConfig::default(), None)
            .unwrap();
        owners.push(selected.owner);
        let mut record = captured(index as u128 + 1, Phase::Profiling);
        record.output.retain_selected_response_text("reasonvisible");
        selected.submit_selected(&mut record).unwrap();
        let source = selected.close().unwrap().drain().await.unwrap();
        // A worker may seal while another worker or the coordinator still owns
        // a selected drain. Only run shutdown requires that census to be zero.
        local.finish_inline_writer().unwrap();
        target.absorb_selected(source).await.unwrap();
    }
    assert_ne!(owners[0], owners[1]);
    assert_ne!(owners[0], target.owner);
    let source = target.close().unwrap().drain().await.unwrap();
    let root = tempfile::tempdir().unwrap();
    let prepared = Arc::new(PreparedResultsRoot::prepare(root.path()).unwrap());
    handle
        .publish_selected(source, prepared, "outputs.json".into())
        .await
        .unwrap();
    assert!(root.path().join("outputs.json").exists());
    worker.shutdown().await.unwrap();
}

fn row_values(record: &CapturedRecord) -> RecordMetricValues {
    aiperf_results::metrics::MetricsAccumulator::with_config(MetricsConfig::default())
        .process_record_and_project_values(&record.ingest)
        .expect("fixture has projected record values")
}

fn spool() -> SelectedOutputsSpool {
    SelectedOutputsSpool::new(
        SelectedOutputsScratch::new(
            tempfile::tempfile().unwrap(),
            tempfile::tempfile().unwrap(),
            tempfile::tempfile().unwrap(),
        )
        .unwrap(),
        FragmentPresence::Present,
    )
}

fn paths(root: &Path) -> RecordLanePaths {
    RecordLanePaths {
        records: Some(RecordArtifact {
            path: root.join("records.jsonl"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        raw: Some(RecordArtifact {
            path: root.join("raw.jsonl"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        records_csv: Some(root.join("records.csv")),
        outputs: Some(OutputsArtifact {
            path: root.join("outputs.json"),
            wall_clock: OutputsWallClock::Virtual,
        }),
        ..Default::default()
    }
}

async fn gate(
    handle: &OutputWorkerHandle,
) -> (std::thread::ThreadId, std::sync::mpsc::Sender<bool>) {
    let (entered, wait) = oneshot::channel();
    let (release, receiver) = std::sync::mpsc::channel();
    assert!(
        handle
            .sender
            .send(Command::Gate {
                entered,
                release: receiver
            })
            .is_ok()
    );
    (wait.await.unwrap(), release)
}

async fn poll_pending<F: Future>(future: std::pin::Pin<&mut F>) {
    let mut future = future;
    std::future::poll_fn(|cx| match future.as_mut().poll(cx) {
        Poll::Pending => Poll::Ready(()),
        Poll::Ready(_) => panic!("gated output operation unexpectedly completed"),
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn native_cancellation_before_commit_authorization_preserves_previous_outputs() {
    let root = tempfile::tempdir().unwrap();
    let final_path = root.path().join("outputs.json");
    std::fs::write(&final_path, b"previous complete document").unwrap();
    let worker = OutputWorker::start().unwrap();
    let native = native(
        &worker.handle(),
        paths(root.path()),
        MetricsConfig::default(),
    )
    .unwrap();
    native.submit(captured(1, Phase::Profiling), None).unwrap();
    let (entered, release) = native_publication_gate_for_test(
        &worker.handle.shared,
        NativePublicationTestPoint::BeforeAuthorize,
    );
    let pending = native.close().unwrap();
    entered.await.unwrap();
    drop(pending);
    release.send(()).unwrap();
    assert!(worker.shutdown().await.is_err());
    assert_eq!(
        std::fs::read(final_path).unwrap(),
        b"previous complete document"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn native_cancellation_after_commit_authorization_preserves_committed_fact() {
    let root = tempfile::tempdir().unwrap();
    let final_path = root.path().join("outputs.json");
    std::fs::write(&final_path, b"previous complete document").unwrap();
    let worker = OutputWorker::start().unwrap();
    let native = native(
        &worker.handle(),
        paths(root.path()),
        MetricsConfig::default(),
    )
    .unwrap();
    native.submit(captured(1, Phase::Profiling), None).unwrap();
    let (entered, release) = native_publication_gate_for_test(
        &worker.handle.shared,
        NativePublicationTestPoint::AfterAuthorize,
    );
    let pending = native.close().unwrap();
    entered.await.unwrap();
    drop(pending);
    release.send(()).unwrap();
    assert!(worker.shutdown().await.is_err());
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(final_path).unwrap()).unwrap();
    assert_eq!(document["schema_version"], "1.1");
    assert_eq!(document["data"][0]["session_num"], 1);
}

#[test]
fn only_owned_output_facts_cross_threads() {
    fn assert_send<T: Send + 'static>() {}
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send::<CapturedRecord>();
    assert_send::<QueuedRecord>();
    assert_send::<ChargedRecord>();
    assert_send::<Box<RejectedRecord>>();
    assert_send::<Box<OutputDrainError>>();
    assert_send::<Box<SelectedPublicationError>>();
    assert_send::<SelectedOutputsSpool>();
    assert_send::<StoppedSelectedOutput>();
    assert_send::<RecordLanePaths>();
    assert_send::<RecordArtifactLane>();
    assert_send::<aiperf_results::records::per_record_parquet::StreamingPerRecordParquetWriter>();
    assert_send::<Command>();
    assert_send::<PendingOutputDrain>();
    assert_send::<OutputWorkerHandle>();
    assert_send::<OutputWorker>();
    assert_send::<crate::kernel::selected_outputs::SelectedOutputsWorkerInput>();
    assert_send_sync::<aiperf_core::fsio::results_root::PreparedResultsRoot>();
}

#[test]
fn projected_payload_charge_counts_compact_owned_entries() {
    assert_eq!(record_values_payload_bytes(None), 0);
    assert_eq!(record_values_payload_bytes(Some(&Vec::new())), 0);
    use aiperf_core::model::metrics::value::MetricValue;
    use aiperf_core::model::report::metric_tag::MetricTagId;

    let values = vec![
        (MetricTagId::RequestLatency, MetricValue::Finite(7.0)),
        (MetricTagId::InterChunkLatency, MetricValue::Absent),
        (MetricTagId::ReplaySendScheduleOffset, MetricValue::PosInf),
    ];
    assert_eq!(
        record_values_payload_bytes(Some(&values)),
        values.len() * std::mem::size_of::<(MetricTagId, MetricValue)>()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn native_queue_distinguishes_absent_empty_and_nonempty_record_values() {
    for mode in 0..3 {
        let worker = OutputWorker::start().unwrap();
        let handle = worker.handle();
        let root = tempfile::tempdir().unwrap();
        let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
        assert!(native.has_records_writer());
        let (_, release) = gate(&handle).await;
        let record = captured(1, Phase::Profiling);
        let values = match mode {
            0 => None,
            1 => Some(Vec::new()),
            _ => Some(row_values(&record)),
        };
        let charge = record
            .retained_payload_bytes()
            .saturating_add(record_values_payload_bytes(values.as_ref()));
        native.submit(record, values).unwrap();
        assert_eq!(handle.backlog().retained_payload_bytes, charge);
        assert_eq!(handle.backlog().pending_records, 1);
        let pending = native.close().unwrap();
        release.send(false).unwrap();
        let receipt = pending.drain().await.unwrap().receipt;
        let emitted = u64::from(mode != 1);
        assert_eq!(receipt.accepted_records, 1);
        assert_eq!(receipt.processed_records, 1);
        assert_eq!(receipt.native_rows.records, emitted);
        assert_eq!(receipt.native_rows.records_filtered, 1 - emitted);
        assert_eq!(receipt.native_rows.csv, 1);
        assert_eq!(receipt.native_rows.raw, 1);
        assert_eq!(receipt.native_rows.outputs, 1);
        assert!(receipt.is_flushed);
        assert_eq!(
            std::fs::read_to_string(root.path().join("records.jsonl"))
                .unwrap()
                .lines()
                .count() as u64,
            emitted
        );
        worker.shutdown().await.unwrap();
        assert_eq!(handle.backlog().pending_records, 0);
        assert_eq!(handle.backlog().retained_payload_bytes, 0);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn every_native_rejection_recovers_record_values_without_false_acceptance() {
    for mode in [
        "wrong-kind",
        "closed",
        "failed",
        "stopping",
        "sequence-overflow",
        "record-charge-overflow",
        "byte-charge-overflow",
        "send-error",
    ] {
        let worker = OutputWorker::start().unwrap();
        let handle = worker.handle();
        let root = tempfile::tempdir().unwrap();
        let producer = if mode == "wrong-kind" {
            handle
                .adopt_selected(spool(), MetricsConfig::default(), None)
                .unwrap()
        } else {
            native(&handle, paths(root.path()), MetricsConfig::default()).unwrap()
        };
        let (_, release) = gate(&handle).await;
        let original_sender = producer.state.borrow().sender.clone();
        let digest = *producer.state.borrow().identities.finalize().as_bytes();
        match mode {
            "wrong-kind" => assert!(!producer.has_records_writer()),
            "closed" => producer.state.borrow_mut().sender = None,
            "failed" => handle
                .shared
                .fail(OutputFailure::new(None, "fixture", "failed owner")),
            "stopping" => handle.shared.is_stopping.store(true, Ordering::Release),
            "sequence-overflow" => producer.state.borrow_mut().accepted = u64::MAX,
            "record-charge-overflow" => handle
                .shared
                .pending_records
                .store(usize::MAX, Ordering::Relaxed),
            "byte-charge-overflow" => handle
                .shared
                .pending_bytes
                .store(usize::MAX, Ordering::Relaxed),
            "send-error" => {
                let (sender, receiver) = mpsc::unbounded_channel();
                drop(receiver);
                producer.state.borrow_mut().sender = Some(sender);
            }
            _ => panic!("unexpected test case"),
        }
        let record = captured(1, Phase::Profiling);
        let values = row_values(&record);
        let rejected = producer.submit(record, Some(values.clone())).unwrap_err();
        assert_eq!(rejected.captured.uuid, uuid::Uuid::from_u128(1), "{mode}");
        assert_eq!(
            rejected.captured.output.response_text.as_deref(),
            Some("reasonvisible")
        );
        assert_eq!(rejected.record_values.as_ref(), Some(&values), "{mode}");
        assert_eq!(
            producer.state.borrow().accepted,
            if mode == "sequence-overflow" {
                u64::MAX
            } else {
                0
            },
            "{mode}"
        );
        assert_eq!(
            *producer.state.borrow().identities.finalize().as_bytes(),
            digest
        );
        assert_eq!(handle.backlog().accepted_record_commands, 0, "{mode}");
        assert_eq!(handle.backlog().processed_record_commands, 0, "{mode}");
        assert_eq!(
            handle.backlog().pending_records,
            if mode == "record-charge-overflow" {
                usize::MAX
            } else {
                0
            },
            "{mode}"
        );
        assert_eq!(
            handle.backlog().retained_payload_bytes,
            if mode == "byte-charge-overflow" {
                usize::MAX
            } else {
                0
            },
            "{mode}"
        );
        drop(rejected);
        // Restore only synthetic admission fixtures; real fatal failure stays latched.
        producer.state.borrow_mut().sender = original_sender;
        producer.state.borrow_mut().accepted = 0;
        handle.shared.pending_records.store(0, Ordering::Relaxed);
        handle.shared.pending_bytes.store(0, Ordering::Relaxed);
        handle.shared.is_stopping.store(false, Ordering::Release);
        let failed = handle.shared.has_failed.load(Ordering::Acquire);
        let pending = producer.close().unwrap();
        release.send(false).unwrap();
        let result = pending.drain().await;
        if failed {
            assert!(result.is_err());
            assert!(worker.shutdown().await.is_err());
        } else {
            let receipt = result.unwrap().receipt;
            assert_eq!(receipt.accepted_records, 0);
            assert_eq!(receipt.processed_records, 0);
            worker.shutdown().await.unwrap();
        }
        assert_eq!(handle.backlog().pending_records, 0);
        assert_eq!(handle.backlog().retained_payload_bytes, 0);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn projected_values_and_capture_backlog_reclaim_on_actual_drain_and_panic() {
    for should_panic in [false, true] {
        let worker = OutputWorker::start().unwrap();
        let handle = worker.handle();
        let root = tempfile::tempdir().unwrap();
        let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
        let (_, release) = gate(&handle).await;
        let mut record = captured(1, Phase::Profiling);
        record.output.response_text = Some("x".repeat(BACKLOG_WARN_BYTES));
        let values = row_values(&record);
        let expected = record
            .retained_payload_bytes()
            .saturating_add(record_values_payload_bytes(Some(&values)));
        native.submit(record, Some(values)).unwrap();
        assert_eq!(handle.backlog().retained_payload_bytes, expected);
        assert_eq!(handle.backlog().high_water_payload_bytes, expected);
        assert!(handle.shared.has_warned.load(Ordering::Relaxed));
        let pending = native.close().unwrap();
        release.send(should_panic).unwrap();
        if should_panic {
            assert!(pending.drain().await.is_err());
            assert!(worker.shutdown().await.is_err());
        } else {
            let receipt = pending.drain().await.unwrap().receipt;
            assert_eq!(receipt.processed_records, 1);
            assert_eq!(receipt.native_rows.records, 1);
            assert!(receipt.is_flushed);
            worker.shutdown().await.unwrap();
        }
        assert_eq!(handle.backlog().pending_records, 0);
        assert_eq!(handle.backlog().retained_payload_bytes, 0);
        assert_eq!(handle.backlog().high_water_payload_bytes, expected);
        assert!(!handle.shared.has_warned.load(Ordering::Relaxed));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn one_writer_preserves_lane_fifo_and_selected_text_custody_while_stalled() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let expected = tempfile::tempdir().unwrap();
    let metrics = MetricsConfig::default();
    let native = native(&handle, paths(root.path()), metrics.clone()).unwrap();
    let selected = handle
        .adopt_selected(spool(), metrics.clone(), None)
        .unwrap();
    let (writer_thread, release) = gate(&handle).await;
    assert_ne!(writer_thread, std::thread::current().id());
    let mut native_records = Vec::new();
    for id in [3, 1, 2] {
        let phase = if id == 3 {
            Phase::Warmup
        } else {
            Phase::Profiling
        };
        let mut record = captured(id, phase);
        record.output.retain_selected_response_text("reasonvisible");
        let before = record.retained_payload_bytes();
        let accepted = selected.submit_selected(&mut record).unwrap();
        assert_eq!(accepted.uuid, record.uuid);
        assert_eq!(
            before - record.retained_payload_bytes(),
            "reasonvisible".len()
        );
        native_records.push(record.clone());
        native.submit(record, None).unwrap();
    }
    let pending = handle.backlog();
    assert_eq!(pending.accepted_record_commands, 6);
    assert_eq!(pending.processed_record_commands, 0);
    assert_eq!(pending.pending_records, 6);
    assert!(pending.retained_payload_bytes > 0);
    assert_eq!(pending.high_water_records, 6);
    let native_drain = native.close().unwrap();
    let selected_drain = selected.close().unwrap();
    tokio::task::yield_now().await;
    assert_eq!(handle.backlog().pending_records, 6);
    release.send(false).unwrap();
    let native_done = native_drain.drain().await.expect("native drain");
    let selected_done = selected_drain.drain().await.expect("selected drain");
    assert_eq!(native_done.receipt.accepted_records, 3);
    assert_eq!(native_done.receipt.processed_records, 3);
    assert_eq!(native_done.receipt.native_rows.records, 3);
    assert_eq!(native_done.receipt.native_rows.raw, 3);
    assert_eq!(native_done.receipt.native_rows.csv, 3);
    assert_eq!(native_done.receipt.native_rows.records_filtered, 0);
    assert_eq!(native_done.receipt.native_rows.csv_filtered, 0);
    assert_eq!(native_done.receipt.native_rows.outputs, 3);
    assert!(native_done.receipt.is_flushed);
    assert_eq!(selected_done.receipt.selected_rows, 2);
    assert_eq!(selected_done.receipt.selected_filtered, 1);
    assert!(!selected_done.receipt.is_flushed);
    let mut selected_bytes = Vec::new();
    selected_done
        .selected
        .unwrap()
        .render_for_test(&mut selected_bytes)
        .unwrap();
    let selected_json: serde_json::Value = serde_json::from_slice(&selected_bytes).unwrap();
    assert_eq!(selected_json["data"].as_array().unwrap().len(), 2);
    assert_eq!(selected_json["data"][0]["session_num"], 1);
    assert_eq!(selected_json["data"][0]["response_text"], "reasonvisible");

    // Compare every byte to the synchronous lane over the same arrival sequence.
    let p = paths(expected.path());
    let lane = RecordArtifactLane::new(
        p.records,
        p.raw,
        p.records_csv,
        p.records_parquet,
        p.outputs,
        p.include_trace,
        aiperf_core::model::metrics::RecordMetricPolicy::of(&metrics),
        ProfileArtifactContract::Native,
    )
    .unwrap()
    .unwrap();
    for record in &native_records {
        lane.write(record, &metrics).unwrap();
    }
    lane.finish().unwrap();
    for file in ["records.jsonl", "raw.jsonl", "records.csv", "outputs.json"] {
        let actual = std::fs::read(root.path().join(file)).unwrap();
        assert!(
            !actual.is_empty(),
            "{file} parity must exercise emitted bytes"
        );
        assert_eq!(
            actual,
            std::fs::read(expected.path().join(file)).unwrap(),
            "{file}"
        );
    }
    assert_eq!(
        std::fs::read_to_string(root.path().join("records.jsonl"))
            .unwrap()
            .lines()
            .count(),
        3
    );
    assert_eq!(
        std::fs::read_to_string(root.path().join("records.csv"))
            .unwrap()
            .lines()
            .count(),
        4
    );
    assert_eq!(handle.backlog().pending_records, 0);
    assert_eq!(handle.backlog().retained_payload_bytes, 0);
    let final_backlog = worker.shutdown().await.unwrap();
    assert_eq!(
        final_backlog.accepted_record_commands,
        native_done.receipt.accepted_records + selected_done.receipt.accepted_records
    );
    assert_eq!(
        final_backlog.processed_record_commands,
        native_done.receipt.processed_records + selected_done.receipt.processed_records
    );
}

#[tokio::test(flavor = "current_thread")]
async fn close_revokes_clones_and_empty_native_finish_preserves_files() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
    let clone = native.clone();
    let drain = native.close().unwrap();
    let rejected = clone
        .submit(captured(1, Phase::Profiling), None)
        .unwrap_err();
    assert_eq!(rejected.captured.uuid, uuid::Uuid::from_u128(1));
    let recovered = rejected.captured;
    assert_eq!(
        recovered.output.response_text.as_deref(),
        Some("reasonvisible")
    );
    assert_eq!(rejected.failure.stage, "submission");
    assert_eq!(handle.backlog().accepted_record_commands, 0);
    assert_eq!(handle.backlog().processed_record_commands, 0);
    assert!(clone.close().is_err());
    let done = drain.drain().await.expect("empty native drain");
    assert_eq!(done.receipt.accepted_records, 0);
    assert!(done.receipt.is_flushed);
    assert_eq!(
        std::fs::read(root.path().join("records.jsonl")).unwrap(),
        b""
    );
    assert_eq!(std::fs::read(root.path().join("raw.jsonl")).unwrap(), b"");
    assert!(!root.path().join("records.csv").exists());
    let output: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.path().join("outputs.json")).unwrap()).unwrap();
    assert_eq!(output["data"], serde_json::json!([]));
    assert_eq!(output["warmup"], serde_json::json!([]));
    worker.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn setup_failure_is_reported_before_a_producer_can_be_enabled() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let parent = root.path().join("not-a-directory");
    std::fs::write(&parent, b"foreign bytes").unwrap();
    assert!(native(&handle, paths(&parent), MetricsConfig::default()).is_err());
    assert_eq!(std::fs::read(&parent).unwrap(), b"foreign bytes");
    assert_eq!(handle.backlog().pending_records, 0);
    worker.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn selected_write_failure_notifies_and_preserves_incomplete_coverage() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let mut failures = handle.failures();
    let selected = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    // A completed visible response without original selected text is forbidden.
    let mut record = captured(1, Phase::Profiling);
    let accepted = selected.submit_selected(&mut record).unwrap();
    failures.changed().await.unwrap();
    let failure = failures.borrow().clone().unwrap();
    assert_eq!(failure.record, Some(accepted));
    assert_eq!(failure.stage, "write");
    assert!(
        selected
            .submit(captured(2, Phase::Profiling), None)
            .is_err()
    );
    let error = selected
        .close()
        .unwrap()
        .drain()
        .await
        .err()
        .expect("failed selected drain");
    let receipt = error.receipt.unwrap();
    assert_eq!(receipt.accepted_records, 1);
    assert_eq!(receipt.processed_records, 0);
    assert!(!receipt.is_flushed);
    assert!(worker.shutdown().await.is_err());
    assert_eq!(handle.backlog().pending_records, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn abort_after_enqueue_drains_without_a_publishable_selected_spool() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let selected = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let (_, release) = gate(&handle).await;
    let mut record = captured(1, Phase::Profiling);
    record.output.retain_selected_response_text("reasonvisible");
    selected.submit_selected(&mut record).unwrap();
    selected.abort();
    let drain = selected.close().unwrap();
    release.send(false).unwrap();
    let error = drain.drain().await.err().expect("revoked drain");
    assert_eq!(error.receipt.unwrap().processed_records, 0);
    assert!(worker.shutdown().await.is_err());
    assert_eq!(handle.backlog().retained_payload_bytes, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn abort_after_buffering_still_withholds_selected_spool() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let selected = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let mut record = captured(1, Phase::Profiling);
    record.output.retain_selected_response_text("reasonvisible");
    selected.submit_selected(&mut record).unwrap();
    let (_, release) = gate(&handle).await; // FIFO proves the selected append returned.
    selected.abort();
    let drain = selected.close().unwrap();
    release.send(false).unwrap();
    let error = drain.drain().await.err().expect("revoked buffered drain");
    assert_eq!(error.receipt.unwrap().processed_records, 1);
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn post_drain_transfer_retains_run_revocation_before_serialization() {
    for is_aborted in [false, true] {
        let worker = OutputWorker::start().unwrap();
        let handle = worker.handle();
        let producer = handle
            .adopt_selected(spool(), MetricsConfig::default(), None)
            .unwrap();
        let mut record = captured(1, Phase::Profiling);
        record.output.retain_selected_response_text("reasonvisible");
        producer.submit_selected(&mut record).unwrap();
        let stopped = producer
            .close()
            .unwrap()
            .drain()
            .await
            .expect("selected drain")
            .selected
            .unwrap();
        assert!(stopped.has_fragment().unwrap());
        let (_, release) = gate(&handle).await;
        let (complete, wait) = oneshot::channel();
        // The capability crosses another ownership boundary after successful
        // drain, while the actual writer is gated before the prepublication work.
        assert!(
            handle
                .sender
                .send(Command::RenderSelected {
                    selected: Box::new(stopped),
                    complete
                })
                .is_ok()
        );
        if is_aborted {
            producer.abort();
        }
        release.send(false).unwrap();
        let rendered = wait.await.unwrap();
        if is_aborted {
            assert_eq!(rendered.unwrap_err().stage, "revocation");
            assert!(worker.shutdown().await.is_err());
        } else {
            let document: serde_json::Value = serde_json::from_slice(&rendered.unwrap()).unwrap();
            assert_eq!(document["data"][0]["response_text"], "reasonvisible");
            worker.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn unpolled_publication_future_cannot_discard_drained_selected_custody() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let selected = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let mut record = captured(1, Phase::Profiling);
    record.output.retain_selected_response_text("reasonvisible");
    selected.submit_selected(&mut record).unwrap();
    let source = selected.close().unwrap().drain().await.unwrap();
    let root = tempfile::tempdir().unwrap();
    let prepared = Arc::new(PreparedResultsRoot::prepare(root.path()).unwrap());
    let future = handle.publish_selected(source, prepared, "outputs.json".into());
    drop(future); // Deliberately never polled: an async-body guard cannot catch this.
    assert_eq!(handle.shared.failure().stage, "custody");
    assert_eq!(
        handle.publication_status(),
        SelectedPublicationStatus::Revoked
    );
    assert!(!root.path().join("outputs.json").exists());
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn unpolled_intake_future_cannot_discard_drained_selected_custody() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let target = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let selected = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let mut record = captured(1, Phase::Profiling);
    record.output.retain_selected_response_text("reasonvisible");
    selected.submit_selected(&mut record).unwrap();
    let source = selected.close().unwrap().drain().await.unwrap();
    let future = target.absorb_selected(source);
    drop(future);
    assert_eq!(handle.shared.failure().stage, "custody");
    assert!(target.close().unwrap().drain().await.is_err());
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn shutdown_rejects_still_held_nonempty_selected_capability() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let selected = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let mut record = captured(1, Phase::Profiling);
    record.output.retain_selected_response_text("reasonvisible");
    selected.submit_selected(&mut record).unwrap();
    let source = selected.close().unwrap().drain().await.unwrap();
    assert!(source.selected.as_ref().unwrap().has_fragment().unwrap());
    let error = worker.shutdown().await.unwrap_err();
    assert_eq!(error.stage, "shutdown");
    assert!(error.message.contains("stopped selected capabilities"));
    drop(source);
    assert_eq!(handle.shared.pending_selected.load(Ordering::Acquire), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn adoption_does_not_wait_for_in_memory_installation() {
    for kind in [OutputKind::Native, OutputKind::Selected] {
        let worker = OutputWorker::start().unwrap();
        let handle = worker.handle();
        let root = tempfile::tempdir().unwrap();
        let (_, release) = gate(&handle).await;
        let producer = match kind {
            OutputKind::Native => {
                native(&handle, paths(root.path()), MetricsConfig::default()).unwrap()
            }
            OutputKind::Selected => handle
                .adopt_selected(spool(), MetricsConfig::default(), None)
                .unwrap(),
        };
        let mut record = captured(1, Phase::Profiling);
        if kind == OutputKind::Selected {
            record.output.retain_selected_response_text("reasonvisible");
            producer.submit_selected(&mut record).unwrap();
        } else {
            producer.submit(record, None).unwrap();
        }
        let pending = producer.close().unwrap();
        assert_eq!(handle.backlog().pending_records, 1);
        release.send(false).unwrap();
        let done = pending.drain().await.expect("FIFO-installed output drain");
        assert_eq!(done.receipt.processed_records, 1);
        if kind == OutputKind::Selected {
            let selected = done.selected.unwrap();
            assert!(selected.has_fragment().unwrap());
            let mut bytes = Vec::new();
            selected.render_for_test(&mut bytes).unwrap();
            assert!(!bytes.is_empty());
        } else {
            assert!(done.receipt.is_flushed);
        }
        worker.shutdown().await.unwrap();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn panic_does_not_mint_a_successful_drain_and_reclaims_queued_payloads() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
    let mut failures = handle.failures();
    let (_, release) = gate(&handle).await;
    native.submit(captured(1, Phase::Profiling), None).unwrap();
    native.submit(captured(2, Phase::Profiling), None).unwrap();
    let drain = native.close().unwrap();
    release.send(true).unwrap();
    assert!(drain.drain().await.is_err());
    failures.changed().await.unwrap();
    assert_eq!(failures.borrow().as_ref().unwrap().stage, "panic");
    assert!(worker.shutdown().await.is_err());
    assert_eq!(handle.backlog().pending_records, 0);
    assert_eq!(handle.backlog().retained_payload_bytes, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_an_adopted_producer_before_its_first_row_is_not_success() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let (_, release) = gate(&handle).await;
    let producer = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
    drop(producer);
    release.send(false).unwrap();
    assert!(worker.shutdown().await.is_err());
    assert_eq!(handle.backlog().pending_records, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn dropping_a_pending_drain_is_an_explicit_incomplete_run() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
    let (_, release) = gate(&handle).await;
    native.submit(captured(1, Phase::Profiling), None).unwrap();
    let mut drain = Box::pin(native.close().unwrap().drain());
    poll_pending(drain.as_mut()).await;
    drop(drain);
    release.send(false).unwrap();
    assert!(worker.shutdown().await.is_err());
    assert_eq!(handle.backlog().pending_records, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn backlog_diagnostic_hysteresis_is_not_an_admission_limit() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let first = PayloadCharge::new(handle.shared.clone(), BACKLOG_WARN_BYTES).unwrap();
    assert!(handle.shared.has_warned.load(Ordering::Relaxed));
    let second = PayloadCharge::new(handle.shared.clone(), BACKLOG_WARN_BYTES).unwrap();
    assert_eq!(
        handle.backlog().retained_payload_bytes,
        2 * BACKLOG_WARN_BYTES
    );
    drop(first);
    assert!(handle.shared.has_warned.load(Ordering::Relaxed));
    drop(second);
    assert!(!handle.shared.has_warned.load(Ordering::Relaxed));
    assert_eq!(
        handle.backlog().high_water_payload_bytes,
        2 * BACKLOG_WARN_BYTES
    );
    worker.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn native_error_after_a_prefix_drains_all_accepted_identities_without_success() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
    let (_, release) = gate(&handle).await;
    let submit = |record: CapturedRecord| {
        let values = row_values(&record);
        native.submit(record, Some(values))
    };
    submit(captured(1, Phase::Profiling)).unwrap();
    let mut invalid = captured(2, Phase::Profiling);
    invalid.raw = Some(CapturedHttpExchange {
        request_payload: bytes::Bytes::from_static(b"invalid JSON"),
        record: RequestRecord::default(),
    });
    let failing = submit(invalid).unwrap();
    submit(captured(3, Phase::Profiling)).unwrap();
    let drain = native.close().unwrap();
    release.send(false).unwrap();
    let error = drain.drain().await.err().expect("failed native drain");
    assert_eq!(error.failure.record, Some(failing));
    let receipt = error.receipt.unwrap();
    assert_eq!(receipt.accepted_records, 3);
    assert_eq!(receipt.processed_records, 1);
    assert_eq!(receipt.native_rows.records, 2);
    assert_eq!(receipt.native_rows.raw, 1);
    assert!(!receipt.is_flushed);
    assert!(worker.shutdown().await.is_err());
    assert_eq!(
        handle.backlog().accepted_record_commands,
        receipt.accepted_records
    );
    assert_eq!(
        handle.backlog().processed_record_commands,
        receipt.processed_records
    );
    assert_eq!(handle.backlog().retained_payload_bytes, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn later_csv_failure_retains_completed_jsonl_and_raw_prefix_receipts() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let blocked = root.path().join("blocked");
    std::fs::write(&blocked, b"foreign file").unwrap();
    std::fs::write(root.path().join("records.jsonl"), b"prior records\n").unwrap();
    std::fs::write(root.path().join("raw.jsonl"), b"prior raw\n").unwrap();
    let mut destinations = paths(root.path());
    destinations.records_csv = Some(blocked.join("records.csv"));
    let native = native(&handle, destinations, MetricsConfig::default()).unwrap();
    let (_, release) = gate(&handle).await;
    let submit = |record: CapturedRecord| {
        let values = row_values(&record);
        native.submit(record, Some(values))
    };
    let first = submit(captured(1, Phase::Profiling)).unwrap();
    submit(captured(2, Phase::Profiling)).unwrap();
    let pending = native.close().unwrap();
    release.send(false).unwrap();
    let error = pending.drain().await.err().unwrap();
    assert_eq!(error.failure.record, Some(first));
    assert!(
        error
            .failure
            .message
            .contains("records CSV export directory")
    );
    let receipt = error.receipt.unwrap();
    assert_eq!(receipt.accepted_records, 2);
    assert_eq!(receipt.processed_records, 0);
    assert_eq!(receipt.native_rows.records, 1);
    assert_eq!(receipt.native_rows.raw, 1);
    assert_eq!(receipt.native_rows.csv, 0);
    assert_eq!(receipt.native_rows.outputs, 0);
    assert!(!receipt.is_flushed);
    assert!(worker.shutdown().await.is_err());
    assert_eq!(
        handle.backlog().accepted_record_commands,
        receipt.accepted_records
    );
    assert_eq!(
        handle.backlog().processed_record_commands,
        receipt.processed_records
    );
    // The receipts keep the completed JSONL and raw prefix, but a failed drain
    // publishes no partial generation: each complete prior generation stays.
    assert_eq!(
        std::fs::read(root.path().join("records.jsonl")).unwrap(),
        b"prior records\n"
    );
    assert_eq!(
        std::fs::read(root.path().join("raw.jsonl")).unwrap(),
        b"prior raw\n"
    );
    assert_eq!(std::fs::read(&blocked).unwrap(), b"foreign file");
    assert_eq!(handle.backlog().pending_records, 0);
}

/// A real finish-time failure: the row stays buffered in the private stage
/// until finish, and publishing that stage onto a directory fails, so the
/// receipt must never claim a flush.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn real_native_finish_error_never_returns_a_flushed_receipt() {
    let root = tempfile::tempdir().unwrap();
    let blocked = root.path().join("records.jsonl");
    std::fs::create_dir(&blocked).unwrap();
    let mut bytes = Vec::new();
    assert!(
        aiperf_results::records::writers::write_record_jsonl_row(
            &mut bytes,
            &captured(1, Phase::Profiling),
            &MetricsConfig::default(),
            false,
            &OutputsWallClock::Virtual
        )
        .unwrap()
    );
    assert!(!bytes.is_empty());
    assert!(
        bytes.len() < std::io::BufWriter::new(std::io::sink()).capacity(),
        "the positive row must remain buffered until finish"
    );
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let native = native(
        &handle,
        RecordLanePaths {
            records: Some(RecordArtifact {
                path: blocked.clone(),
                wall_clock: OutputsWallClock::Virtual,
            }),
            ..Default::default()
        },
        MetricsConfig::default(),
    )
    .unwrap();
    native.submit(captured(1, Phase::Profiling), None).unwrap();
    let error = native
        .close()
        .unwrap()
        .drain()
        .await
        .err()
        .expect("native flush failure");
    assert_eq!(error.failure.stage, "finish");
    let receipt = error.receipt.unwrap();
    assert_eq!(receipt.accepted_records, 1);
    assert_eq!(receipt.processed_records, 1);
    assert_eq!(receipt.native_rows.records, 1);
    assert!(!receipt.is_flushed);
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn metric_empty_native_rows_are_filtered_not_successfully_written() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
    let mut empty = captured(1, Phase::Profiling);
    empty.ingest = RecordIngest::minimal(1_000_000, 10_000_000, Phase::Profiling);
    native.submit(empty, None).unwrap();
    let done = native.close().unwrap().drain().await.unwrap();
    assert_eq!(done.receipt.accepted_records, 1);
    assert_eq!(done.receipt.processed_records, 1);
    assert_eq!(done.receipt.native_rows.records, 0);
    assert_eq!(done.receipt.native_rows.records_filtered, 1);
    assert_eq!(done.receipt.native_rows.csv, 0);
    assert_eq!(done.receipt.native_rows.csv_filtered, 1);
    assert_eq!(done.receipt.native_rows.raw, 1);
    assert_eq!(done.receipt.native_rows.outputs, 1);
    assert!(done.receipt.is_flushed);
    assert_eq!(handle.backlog().accepted_record_commands, 1);
    assert_eq!(handle.backlog().processed_record_commands, 1);
    assert!(
        std::fs::read(root.path().join("records.jsonl"))
            .unwrap()
            .is_empty()
    );
    assert!(!root.path().join("records.csv").exists());
    assert!(
        !std::fs::read(root.path().join("raw.jsonl"))
            .unwrap()
            .is_empty()
    );
    worker.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn enabled_native_filters_are_not_missing_records() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let native = native(&handle, paths(root.path()), MetricsConfig::default()).unwrap();
    let mut record = captured(1, Phase::Profiling);
    record.ingest.context_overflow_skip = true;
    native.submit(record, None).unwrap();
    let done = native
        .close()
        .unwrap()
        .drain()
        .await
        .expect("filtered native drain");
    assert_eq!(done.receipt.processed_records, 1);
    assert_eq!(done.receipt.native_rows.records, 0);
    assert_eq!(done.receipt.native_rows.records_filtered, 1);
    assert_eq!(done.receipt.native_rows.csv_filtered, 1);
    assert_eq!(done.receipt.native_rows.raw, 1);
    assert_eq!(done.receipt.native_rows.outputs, 1);
    assert!(!root.path().join("records.csv").exists());
    worker.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn empty_selected_worker_returns_a_stopped_absent_fragment() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let selected = handle
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    let done = selected
        .close()
        .unwrap()
        .drain()
        .await
        .expect("empty selected drain");
    assert_eq!(done.receipt.accepted_records, 0);
    assert!(!done.selected.unwrap().has_fragment().unwrap());
    worker.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn owned_lane_transfers_before_local_adoption_and_drop_is_not_success() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let metrics = MetricsConfig::default();
    let lane = native_lane(paths(root.path()), &metrics).unwrap();
    let (returned, wait) = oneshot::channel();
    std::thread::spawn(move || {
        let producer = handle.adopt_native(lane, metrics).unwrap();
        producer
            .submit(captured(1, Phase::Profiling), None)
            .unwrap();
        assert!(returned.send(producer.close().unwrap()).is_ok());
    });
    let done = wait
        .await
        .unwrap()
        .drain()
        .await
        .expect("transferred drain");
    assert_eq!(done.receipt.processed_records, 1);
    worker.shutdown().await.unwrap();

    let worker = OutputWorker::start().unwrap();
    let ready = worker
        .handle()
        .adopt_selected(spool(), MetricsConfig::default(), None)
        .unwrap();
    drop(ready);
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn parquet_rows_finish_with_footer_and_empty_owner_creates_no_file() {
    let worker = OutputWorker::start().unwrap();
    let handle = worker.handle();
    let root = tempfile::tempdir().unwrap();
    let make_paths = |name: &str| RecordLanePaths {
        records_parquet: Some(RecordArtifact {
            path: root.path().join(name),
            wall_clock: OutputsWallClock::Virtual,
        }),
        ..Default::default()
    };
    let full = native(
        &handle,
        make_paths("full.parquet"),
        MetricsConfig::default(),
    )
    .unwrap();
    full.submit(captured(1, Phase::Profiling), None).unwrap();
    let done = full.close().unwrap().drain().await.expect("parquet drain");
    assert_eq!(done.receipt.native_rows.parquet, 1);
    assert!(done.receipt.is_flushed);
    let bytes = std::fs::read(root.path().join("full.parquet")).unwrap();
    assert!(bytes.ends_with(b"PAR1"));
    let empty = native(
        &handle,
        make_paths("empty.parquet"),
        MetricsConfig::default(),
    )
    .unwrap();
    empty
        .close()
        .unwrap()
        .drain()
        .await
        .expect("empty parquet drain");
    assert!(!root.path().join("empty.parquet").exists());
    worker.shutdown().await.unwrap();
}

#[test]
fn strict_simulation_empty_owner_drains_and_shuts_down_without_external_wakes() {
    let outcome =
        aiperf_core::clock::drive_sim(Rc::new(aiperf_core::clock::SimClock::new()), |_| async {
            let worker = OutputWorker::start_for_clock(true).unwrap();
            let selected = worker
                .handle()
                .adopt_selected(spool(), MetricsConfig::default(), None)
                .unwrap();
            let mut pending = selected.close().unwrap();
            // Close only transfers: its actual processor-stop work is still queued.
            assert!(matches!(
                pending.wait.as_mut().unwrap().try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            let done = pending.drain().await.unwrap();
            assert_eq!(done.receipt.accepted_records, 0);
            assert!(!done.selected.unwrap().has_fragment().unwrap());
            worker.shutdown().await.unwrap();
        });
    assert!(!outcome.deadlocked);
}

#[test]
fn strict_simulation_native_close_flushes_without_external_wakes() {
    let root = tempfile::tempdir().unwrap();
    let outcome =
        aiperf_core::clock::drive_sim(Rc::new(aiperf_core::clock::SimClock::new()), |_| async {
            let worker = OutputWorker::start_for_clock(true).unwrap();
            let producer = native(
                &worker.handle(),
                paths(root.path()),
                MetricsConfig::default(),
            )
            .unwrap();
            producer
                .submit(captured(1, Phase::Profiling), None)
                .unwrap();
            let done = producer.close().unwrap().drain().await.unwrap();
            assert!(done.receipt.is_flushed);
            assert_eq!(done.receipt.native_rows.records, 1);
            worker.shutdown().await.unwrap();
        });
    assert!(!outcome.deadlocked);
    assert!(
        !std::fs::read(root.path().join("records.jsonl"))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn strict_simulation_write_error_resolves_drain_and_shutdown_without_external_wakes() {
    let outcome =
        aiperf_core::clock::drive_sim(Rc::new(aiperf_core::clock::SimClock::new()), |_| async {
            let worker = OutputWorker::start_for_clock(true).unwrap();
            let selected = worker
                .handle()
                .adopt_selected(spool(), MetricsConfig::default(), None)
                .unwrap();
            // Profiling selected rows require the authorized flat text, deliberately absent.
            selected
                .submit_selected(&mut captured(1, Phase::Profiling))
                .unwrap();
            let error = selected.close().unwrap().drain().await.err().unwrap();
            assert_eq!(error.failure.stage, "write");
            assert_eq!(error.receipt.unwrap().processed_records, 0);
            assert!(worker.shutdown().await.is_err());
        });
    assert!(!outcome.deadlocked);
}

#[test]
fn retained_error_messages_count_without_raw_and_per_owned_raw_copy() {
    use aiperf_core::model::exchange::measure::ErrorDetails;
    let mut record = captured(1, Phase::Profiling);
    record.output = CapturedModelOutput::default();
    let message = "redacted endpoint error body";
    let error = ErrorDetails::http(503, message);
    record.ingest.error_details = Some(error.clone());
    assert!(record.raw.is_none());
    assert_eq!(record.retained_payload_bytes(), message.len());
    let cleanup = "retained cleanup diagnostic";
    record.raw = Some(CapturedHttpExchange {
        request_payload: bytes::Bytes::new(),
        record: RequestRecord {
            error: Some(error),
            cleanup_error: Some(ErrorDetails::other(cleanup)),
            ..Default::default()
        },
    });
    assert!(record.raw.as_ref().unwrap().record.responses.is_empty());
    assert_eq!(
        record.retained_payload_bytes(),
        2 * message.len() + cleanup.len()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn stalled_error_only_body_charges_warning_high_water_and_reclaims_on_drain_or_panic() {
    use aiperf_core::model::exchange::measure::ErrorDetails;
    for should_panic in [false, true] {
        let worker = OutputWorker::start().unwrap();
        let handle = worker.handle();
        let root = tempfile::tempdir().unwrap();
        let raw_path = root.path().join("raw.jsonl");
        let producer = native(
            &handle,
            RecordLanePaths {
                raw: Some(RecordArtifact {
                    path: raw_path.clone(),
                    wall_clock: OutputsWallClock::Virtual,
                }),
                ..Default::default()
            },
            MetricsConfig::default(),
        )
        .unwrap();
        let (_, release) = gate(&handle).await;
        let mut record = captured(1, Phase::Profiling);
        record.output = CapturedModelOutput::default();
        record.raw = Some(CapturedHttpExchange {
            request_payload: bytes::Bytes::from_static(b"{}"),
            record: RequestRecord {
                status: Some(503),
                error: Some(ErrorDetails::http(503, "x".repeat(BACKLOG_WARN_BYTES))),
                ..Default::default()
            },
        });
        assert!(record.ingest.error_details.is_none());
        assert!(record.raw.as_ref().unwrap().record.responses.is_empty());
        let expected = BACKLOG_WARN_BYTES + 2;
        assert_eq!(record.retained_payload_bytes(), expected);
        producer.submit(record, None).unwrap();
        assert_eq!(handle.backlog().pending_records, 1);
        assert_eq!(handle.backlog().retained_payload_bytes, expected);
        assert_eq!(handle.backlog().high_water_payload_bytes, expected);
        assert!(handle.shared.has_warned.load(Ordering::Relaxed));
        let pending = producer.close().unwrap();
        release.send(should_panic).unwrap();
        if should_panic {
            assert!(pending.drain().await.is_err());
            assert!(worker.shutdown().await.is_err());
        } else {
            let done = pending.drain().await.unwrap();
            assert_eq!(done.receipt.processed_records, 1);
            assert_eq!(done.receipt.native_rows.raw, 1);
            assert!(done.receipt.is_flushed);
            worker.shutdown().await.unwrap();
            assert!(std::fs::metadata(raw_path).unwrap().len() > BACKLOG_WARN_BYTES as u64);
        }
        assert_eq!(handle.backlog().pending_records, 0);
        assert_eq!(handle.backlog().retained_payload_bytes, 0);
        assert_eq!(handle.backlog().high_water_payload_bytes, expected);
        assert_eq!(handle.backlog().accepted_record_commands, 1);
        assert_eq!(
            handle.backlog().processed_record_commands,
            u64::from(!should_panic)
        );
        assert!(!handle.shared.has_warned.load(Ordering::Relaxed));
    }
}

#[test]
fn retained_payload_bytes_include_selected_flat_and_raw_bodies_not_rss() {
    let mut record = captured(1, Phase::Profiling);
    // `response_text` is the full join; `reasoning_text` is the extra copy.
    assert_eq!(
        record.retained_payload_bytes(),
        "reasonvisible".len() + "reason".len()
    );
    record.output.retain_selected_response_text("reasonvisible");
    record.raw = Some(CapturedHttpExchange {
        request_payload: bytes::Bytes::from_static(b"request"),
        record: RequestRecord {
            responses: vec![
                Response::Sse(SseMessage::parse("data: frame", 0)),
                Response::Text(TextResponse {
                    perf_ns: 0,
                    text: "body".into(),
                    body: bytes::Bytes::from_static(b"body"),
                    content_type: None,
                }),
            ],
            ..Default::default()
        },
    });
    assert_eq!(
        record.retained_payload_bytes(),
        2 * "reasonvisible".len() + "reason".len() + 7 + 5 + 4 + 4
    );
}
