// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual rooted wrapper, guarded intake, cancellation and virtual-clock proof.

use super::*;
use crate::kernel::output_worker::OutputWorker;
use aiperf_core::fsio::results_root::PublicationTestPoint;
use aiperf_core::model::metrics::captured::CapturedModelOutput;
use aiperf_core::model::metrics::{Phase, RecordIngest};

fn artifacts() -> ArtifactSpec {
    ArtifactSpec {
        profile_contract: Some(ProfileArtifactContract::AgentX1_0_12),
        outputs_path: Some("outputs.json".into()),
        ..Default::default()
    }
}

fn prepare(root: &std::path::Path, output: OutputWorkerHandle) -> Rc<SelectedOutputCapture> {
    SelectedOutputCapture::prepare(
        Some(Arc::new(PreparedResultsRoot::prepare(root).unwrap())),
        &artifacts(),
        Some(OutputsWallClock::Virtual),
        MetricsConfig::default(),
        true,
        FragmentPresence::Present,
        output,
    )
    .unwrap()
    .unwrap()
}

fn record(id: u128) -> CapturedRecord {
    let mut output = CapturedModelOutput::from_parts("visible", None);
    output.retain_selected_response_text("visible");
    CapturedRecord {
        uuid: uuid::Uuid::from_u128(id),
        x_correlation_id: format!("record-{id}"),
        output,
        raw: None,
        ingest: RecordIngest::minimal(0, 10, Phase::Profiling),
    }
}

#[test]
fn strict_simulation_intake_and_rooted_publication_need_no_external_wake() {
    let root = tempfile::tempdir().unwrap();
    let outcome =
        aiperf_core::clock::drive_sim(Rc::new(aiperf_core::clock::SimClock::new()), |_| async {
            let worker = OutputWorker::start_for_clock(true).unwrap();
            let selected = prepare(root.path(), worker.handle());
            let child = selected.worker_input().prepare_processor().unwrap();
            let mut captured = record(1);
            let before = captured.retained_payload_bytes();
            child.submit(&mut captured).unwrap();
            assert_eq!(before - captured.retained_payload_bytes(), "visible".len());
            let source = child.close_shard().unwrap().drain().await.unwrap();
            let intake = selected.absorb_shard(source).await.unwrap();
            assert_eq!(intake.processed_records, 1);
            let published = selected.finish().await.unwrap().unwrap();
            assert_eq!(published.coverage.absorbed, vec![intake]);
            assert_eq!(published.status, SelectedPublicationStatus::Published);
            assert_eq!(published.has_directory_sync, cfg!(unix));
            assert_eq!(selected.publication_receipt(), Some(published));
            let document: serde_json::Value =
                serde_json::from_slice(&std::fs::read(root.path().join("outputs.json")).unwrap())
                    .unwrap();
            assert!(document.to_string().contains("visible"));
            worker.shutdown().await.unwrap();
        });
    assert!(!outcome.deadlocked);
}

#[test]
fn strict_simulation_empty_selected_skips_publication() {
    let root = tempfile::tempdir().unwrap();
    let outcome =
        aiperf_core::clock::drive_sim(Rc::new(aiperf_core::clock::SimClock::new()), |_| async {
            let worker = OutputWorker::start_for_clock(true).unwrap();
            let selected = prepare(root.path(), worker.handle());
            assert!(selected.finish().await.unwrap().is_none());
            assert_eq!(
                selected.publication_status(),
                SelectedPublicationStatus::Skipped
            );
            assert!(!root.path().join("outputs.json").exists());
            worker.shutdown().await.unwrap();
        });
    assert!(!outcome.deadlocked);
}

#[tokio::test(flavor = "current_thread")]
async fn abort_before_commit_prevents_installation() {
    let root = tempfile::tempdir().unwrap();
    let worker = OutputWorker::start().unwrap();
    let selected = prepare(root.path(), worker.handle());
    selected.submit(&mut record(1)).unwrap();
    let (entered, release) = selected
        .output
        .publication_gate_for_test(PublicationTestPoint::BeforeCommit);
    let finish = selected.finish();
    tokio::pin!(finish);
    tokio::select! {
        gate = entered => gate.unwrap(),
        result = &mut finish => panic!("publication did not reach gate: {result:?}"),
    }
    assert_eq!(selected.abort(), PublicationAbort::Revoked);
    release.send(()).unwrap();
    assert!(finish.await.is_err());
    assert_eq!(
        selected.publication_status(),
        SelectedPublicationStatus::Revoked
    );
    assert!(selected.publication_receipt().is_none());
    assert!(!root.path().join("outputs.json").exists());
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn abort_after_commit_retains_actual_publication_despite_run_failure() {
    let root = tempfile::tempdir().unwrap();
    let worker = OutputWorker::start().unwrap();
    let selected = prepare(root.path(), worker.handle());
    selected.submit(&mut record(1)).unwrap();
    let (entered, release) = selected
        .output
        .publication_gate_for_test(PublicationTestPoint::AfterCommit);
    let finish = selected.finish();
    tokio::pin!(finish);
    tokio::select! {
        gate = entered => gate.unwrap(),
        result = &mut finish => panic!("publication did not reach gate: {result:?}"),
    }
    assert_eq!(selected.abort(), PublicationAbort::CommitAlreadyStarted);
    release.send(()).unwrap();
    let error = finish.await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("committed artifact receipt retained")
    );
    let receipt = selected.publication_receipt().unwrap();
    assert_eq!(receipt.status, SelectedPublicationStatus::Published);
    assert!(receipt.path.exists());
    assert_eq!(
        selected.publication_status(),
        SelectedPublicationStatus::Published
    );
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn canceled_finish_waiter_does_not_erase_late_publication_receipt() {
    let root = tempfile::tempdir().unwrap();
    let worker = OutputWorker::start().unwrap();
    let selected = prepare(root.path(), worker.handle());
    selected.submit(&mut record(1)).unwrap();
    let (entered, release) = selected
        .output
        .publication_gate_for_test(PublicationTestPoint::AfterCommit);
    let mut finish = Box::pin(selected.finish());
    tokio::select! {
        gate = entered => gate.unwrap(),
        result = &mut finish => panic!("publication did not reach gate: {result:?}"),
    }
    drop(finish);
    release.send(()).unwrap();
    assert!(worker.shutdown().await.is_err());
    assert_eq!(
        selected.publication_status(),
        SelectedPublicationStatus::Published
    );
    let receipt = selected.publication_receipt().unwrap();
    assert!(receipt.path.exists());
}

#[tokio::test(flavor = "current_thread")]
async fn unpolled_wrapper_intake_retains_the_stopped_capability_guard() {
    let root = tempfile::tempdir().unwrap();
    let worker = OutputWorker::start().unwrap();
    let selected = prepare(root.path(), worker.handle());
    let child = selected.worker_input().prepare_processor().unwrap();
    child.submit(&mut record(1)).unwrap();
    let source = child.close_shard().unwrap().drain().await.unwrap();
    let future = selected.absorb_shard(source);
    drop(future);
    assert_eq!(
        selected.publication_status(),
        SelectedPublicationStatus::Revoked
    );
    assert!(selected.close_shard().unwrap().drain().await.is_err());
    assert!(worker.shutdown().await.is_err());
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn forged_coverage_cannot_be_absorbed() {
    let root = tempfile::tempdir().unwrap();
    let outcome =
        aiperf_core::clock::drive_sim(Rc::new(aiperf_core::clock::SimClock::new()), |_| async {
            let worker = OutputWorker::start_for_clock(true).unwrap();
            let selected = prepare(root.path(), worker.handle());
            let child = selected.worker_input().prepare_processor().unwrap();
            child.submit(&mut record(1)).unwrap();
            let mut source = child.close_shard().unwrap().drain().await.unwrap();
            source.receipt.identity_digest[0] ^= 1;
            let error = selected.absorb_shard(source).await.unwrap_err();
            assert!(error.to_string().contains("receipt mismatch"));
            assert_eq!(
                selected.output.failures().borrow().as_ref().unwrap().stage,
                "coverage"
            );
            assert!(selected.close_shard().unwrap().drain().await.is_err());
            assert!(worker.shutdown().await.is_err());
            assert!(!root.path().join("outputs.json").exists());
        });
    assert!(!outcome.deadlocked);
}

#[test]
fn output_census_rejects_missing_excess_duplicate_and_unflushed_owners() {
    use crate::kernel::output_worker::OutputReceipt;
    let receipt = OutputReceipt {
        owner: 1,
        accepted_records: 2,
        processed_records: 2,
        is_flushed: true,
        ..Default::default()
    };
    assert!(validate_output_census(1, 1, true, std::slice::from_ref(&receipt), true).is_ok());
    for count in [0, 2] {
        assert!(validate_output_census(1, count, true, &[], false).is_err());
    }
    assert!(validate_output_census(1, 0, false, &[], true).is_err());
    assert!(
        validate_output_census(2, 0, false, &[receipt.clone(), receipt.clone()], true).is_err()
    );
    let unfinished = OutputReceipt {
        is_flushed: false,
        ..receipt.clone()
    };
    assert!(validate_output_census(1, 0, false, &[unfinished], true).is_err());
    let incomplete = OutputReceipt {
        processed_records: 1,
        ..receipt
    };
    assert!(validate_output_census(1, 0, false, &[incomplete], true).is_err());
}
