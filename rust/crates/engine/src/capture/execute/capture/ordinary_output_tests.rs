// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduled capture enrollment, native FIFO and failure-custody controls.

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
use anyhow::Result;
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::MetricsStorageMode,
    aiperf_core::model::metrics::Phase, aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_core::model::metrics::captured::CapturedRecord,
    aiperf_results::records::OutputsArtifact, aiperf_results::records::OutputsWallClock,
    aiperf_results::records::RecordArtifact, aiperf_results::records::RecordArtifactLane,
    aiperf_results::records::write_outputs_json,
};

use crate::capture::execute::capture::RunCapture;
use crate::kernel::output_worker::RecordLanePaths;
use aiperf_core::clock::SimClock;
use {
    crate::capture::execute::capture_service::CaptureService,
    crate::capture::execute::capture_service::CaptureServiceRequest,
    crate::capture::execute::capture_service::RunCapturePolicy,
};
use {
    crate::kernel::output_worker::OutputWorker, crate::kernel::output_worker::OutputWorkerHandle,
};

use crate::capture::execute::capture_service::test_executor::InertExecutor;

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

fn request(root: &Path, output: Option<OutputWorkerHandle>) -> CaptureServiceRequest {
    CaptureServiceRequest {
        request_checkpoint: None,
        clock: Rc::new(SimClock::new()),
        origin_ns: 0,
        metrics_config: MetricsConfig::default(),
        policy: RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: true,
            drops_agentic_overflow_records: false,
        },
        issuance: Rc::new(aiperf_core::model::distributed::DirectIssuanceAuthority::new()),
        phase_ordinal_bases: HashMap::new(),
        lane_paths: paths(root),
        output_worker: output,
        selected_outputs: None,
        profile_contract: ProfileArtifactContract::Native,
        execution_backend: Rc::new(InertExecutor),
        model: "test-model".into(),
        worker_label: None,
        prefix_cache_lookup: None,
    }
}

fn captured(session: u64) -> CapturedRecord {
    let mut ingest = RecordIngest::minimal(1_000_000, 10_000_000, Phase::Profiling);
    ingest.session_num = session;
    ingest.first_token_ns = Some(2_000_000);
    ingest.tokens.input = Some(8);
    ingest.tokens.output = Some(3);
    ingest.tokens.requested_output = Some(3);
    CapturedRecord {
        uuid: uuid::Uuid::from_u128(u128::from(session)),
        x_correlation_id: format!("capture-{session}"),
        output: CapturedModelOutput::from_parts("reasonvisible", Some("reason")),
        raw: None,
        ingest,
    }
}

fn fold(capture: &RunCapture, record: &CapturedRecord) -> Result<()> {
    capture
        .outputs
        .borrow_mut()
        .insert(record.uuid, record.output.clone());
    capture.fold_record(
        record.ingest.clone(),
        record.uuid,
        &record.x_correlation_id,
        Phase::Profiling,
        None,
        None,
        None,
        None,
        record.ingest.session_num,
        None,
        None,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn scheduled_exact_fold_stalled_writer_preserves_progress_fifo_and_actual_finish() {
    let directory = tempfile::tempdir().unwrap();
    let synchronous = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let handle = output.handle();
    let prepared = CaptureService::build(request(directory.path(), Some(handle.clone()))).unwrap();
    let producer = prepared.capture.record_lane.as_ref().unwrap().clone();
    // Setup stages privately at the actual constructor, before traffic or
    // writer gating; the public name stays untouched until finish commits a
    // complete generation.
    assert!(!directory.path().join("records.jsonl").exists());
    let (writer_thread, release) = handle.gate_for_test().await.unwrap();
    assert_ne!(writer_thread, std::thread::current().id());
    let records = [captured(2), captured(1)];
    for record in &records {
        fold(&prepared.capture, record).unwrap();
    }
    assert_eq!(handle.backlog().pending_records, 2);
    assert!(prepared.capture.outputs.borrow().is_empty());
    assert!(
        tokio::spawn(async { true }).await.unwrap(),
        "reactor sentinel progresses while writer is stopped"
    );
    let mut finish = Box::pin(prepared.capture.finish_record_lane());
    assert!(futures::poll!(finish.as_mut()).is_pending());
    assert!(
        producer.submit(captured(3), None).is_err(),
        "close revokes every producer clone"
    );
    release.send(false).unwrap();
    let receipt = finish.await.unwrap().unwrap();
    assert!(receipt.is_flushed);
    assert_eq!(receipt.accepted_records, 2);
    assert_eq!(receipt.processed_records, 2);
    assert_eq!(receipt.native_rows.records, 2);
    assert_eq!(receipt.native_rows.outputs, 2);
    assert_eq!(output.shutdown().await.unwrap().pending_records, 0);

    let expected_paths = paths(synchronous.path());
    let expected = RecordArtifactLane::new(
        expected_paths.records,
        expected_paths.raw,
        expected_paths.records_csv,
        expected_paths.records_parquet,
        expected_paths.outputs,
        false,
        aiperf_core::model::metrics::RecordMetricPolicy::default(),
        ProfileArtifactContract::Native,
    )
    .unwrap()
    .unwrap();
    for record in &records {
        expected.write(record, &MetricsConfig::default()).unwrap();
    }
    expected.finish().unwrap();
    for leaf in ["records.jsonl", "raw.jsonl", "records.csv", "outputs.json"] {
        assert_eq!(
            std::fs::read(directory.path().join(leaf)).unwrap(),
            std::fs::read(synchronous.path().join(leaf)).unwrap(),
            "queued native FIFO must preserve the synchronous lane bytes: {leaf}"
        );
    }
    // Both native paths use the same bounded coordinate/arrival sort, including
    // when the queued lane observed session 2 before session 1.
    write_outputs_json(
        &synchronous.path().join("retained.json"),
        &records,
        &MetricsConfig::default(),
        &OutputsWallClock::Virtual,
    )
    .unwrap();
    assert_eq!(
        std::fs::read(directory.path().join("outputs.json")).unwrap(),
        std::fs::read(synchronous.path().join("retained.json")).unwrap()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn scheduled_native_rejection_preserves_error_capture_and_reports_no_false_acceptance() {
    let directory = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let prepared = CaptureService::build(request(directory.path(), Some(output.handle()))).unwrap();
    let pending = prepared.capture.close_record_lane().unwrap().unwrap();
    let mut record = captured(1);
    record.ingest.errored = true;
    assert!(fold(&prepared.capture, &record).is_err());
    assert_eq!(prepared.capture.streaming_errored.borrow().len(), 1);
    assert_eq!(
        prepared.capture.streaming_errored.borrow()[0].uuid,
        record.uuid
    );
    let receipt = pending.drain().await.unwrap().receipt;
    assert_eq!(receipt.accepted_records, 0);
    assert_eq!(receipt.processed_records, 0);
    output.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn scheduled_fold_without_jsonl_keeps_row_projection_capability_disabled() {
    let directory = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let handle = output.handle();
    let mut setup = request(directory.path(), Some(handle.clone()));
    setup.lane_paths.records = None;
    let prepared = CaptureService::build(setup).unwrap();
    assert!(
        !prepared
            .capture
            .record_lane
            .as_ref()
            .unwrap()
            .has_records_writer()
    );
    fold(&prepared.capture, &captured(1)).unwrap();
    let receipt = prepared
        .capture
        .finish_record_lane()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(receipt.accepted_records, 1);
    assert_eq!(receipt.processed_records, 1);
    assert_eq!(receipt.native_rows.records, 0);
    assert_eq!(receipt.native_rows.records_filtered, 0);
    assert_eq!(receipt.native_rows.csv, 1);
    assert_eq!(receipt.native_rows.raw, 1);
    assert_eq!(receipt.native_rows.outputs, 1);
    assert!(receipt.is_flushed);
    assert!(!directory.path().join("records.jsonl").exists());
    output.shutdown().await.unwrap();
    assert_eq!(handle.backlog().pending_records, 0);
    assert_eq!(handle.backlog().retained_payload_bytes, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn scheduled_accepted_native_failure_retains_concrete_drain_failure_and_revokes_run() {
    let directory = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let handle = output.handle();
    let prepared = CaptureService::build(request(directory.path(), Some(handle.clone()))).unwrap();
    let (_, release) = handle.gate_for_test().await.unwrap();
    let mut failures = handle.failures();
    fold(&prepared.capture, &captured(1)).unwrap();
    let pending = prepared.capture.close_record_lane().unwrap().unwrap();
    release.send(true).unwrap();
    let error = pending.drain().await.err().unwrap();
    assert!(!error.failure.stage.is_empty());
    // Unwinding can disconnect the receipt before catch_unwind publishes the
    // supervised panic. Observe that distinct notification rather than racing it.
    if failures.borrow().is_none() {
        failures.changed().await.unwrap();
    }
    assert_eq!(failures.borrow().as_ref().unwrap().stage, "panic");
    assert!(output.shutdown().await.is_err());
}

#[test]
fn retained_and_sketch_never_enroll_a_native_hot_lane() {
    let directory = tempfile::tempdir().unwrap();
    for sketch in [false, true] {
        let mut request = request(directory.path(), None);
        if sketch {
            request.metrics_config.storage_mode = MetricsStorageMode::Sketch { compression: 100.0 };
        } else {
            request.policy.is_exact_fold = false;
        }
        let prepared = CaptureService::build(request).unwrap();
        assert!(prepared.capture.record_lane.is_none());
        assert!(!directory.path().join("records.jsonl").exists());
        assert!(!directory.path().join("outputs.json").exists());
    }
}
