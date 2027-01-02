// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use crate::kernel::output_worker::OutputWorker;
use aiperf_core::model::metrics::Phase as MetricsPhase;

fn recipe(output: OutputWorkerHandle) -> WorkerCaptureRecipe {
    WorkerCaptureRecipe {
        anchor: RealClockAnchor::now(),
        origin_ns: 0,
        metrics_config: MetricsConfig::default(),
        policy: RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: true,
            drops_agentic_overflow_records: false,
        },
        lane_paths: crate::kernel::output_worker::RecordLanePaths::default(),
        output,
        selected: None,
        profile_contract:
            aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        worker_label: Arc::from("processor-0"),
        prefix_cache_lookup: None,
        live: None,
        accuracy_associations: None,
        forwarded: None,
    }
}

#[test]
fn retained_transfer_uses_the_ready_report_ingest_estimator() {
    let mut ingest = RecordIngest::minimal(0, 1, MetricsPhase::Profiling);
    ingest.correlation_id = "retained-turn".into();
    ingest.worker_id = Some("worker-3".into());
    ingest.gaps_ns = vec![1, 2, 3];
    let expected = aiperf_core::request_execution::measure::record_ingest_retained_bytes(&ingest);
    let input = ProcessorInput::Retained(vec![(Uuid::nil(), ingest)]);
    assert_eq!(input.retained_payload_bytes(), expected);
}

#[tokio::test(flavor = "current_thread")]
async fn processor_set_seals_all_owners_and_joins_after_a_failed_partition() {
    for fails in [false, true] {
        let worker = OutputWorker::start_for_clock(true).unwrap();
        let handle = worker.handle();
        let mut processors = ProcessorSet::spawn(
            (0..2)
                .map(|index| {
                    (
                        format!("aiperf-test-{index}-records"),
                        recipe(handle.clone()),
                    )
                })
                .collect(),
        )
        .unwrap();
        let destinations = processors.destinations();
        assert_eq!(destinations.len(), 2);
        if fails {
            // Fold-mode processors reject retained transfer. The second owner
            // must nevertheless seal and close rather than being abandoned.
            destinations[0].transfer_records(Vec::new()).unwrap();
        }
        let outcome = processors.seal().await;
        assert_eq!(outcome.is_err(), fails);
        if let Ok(outcomes) = outcome {
            assert_eq!(outcomes.len(), 2);
        }
        assert!(processors.seal().await.is_err());
        assert_eq!(processors.join().is_err(), fails);
        assert!(
            destinations
                .iter()
                .all(|destination| destination.transfer_records(Vec::new()).is_err())
        );
        assert_eq!(worker.shutdown().await.is_err(), fails);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn processor_set_reconciles_run_high_water_after_every_sibling_seals() {
    let output = OutputWorker::start_for_clock(true).unwrap();
    let mut processors = ProcessorSet::spawn(
        (0..2)
            .map(|index| {
                (
                    format!("aiperf-test-high-water-{index}-records"),
                    recipe(output.handle()),
                )
            })
            .collect(),
    )
    .unwrap();
    let (release, gate) = oneshot::channel();
    processors.senders[1]
        .send(ProcessorInput::BeforeSealForTest(gate))
        .ok()
        .unwrap();
    let sealed = processors.begin_seal().unwrap();
    // Exercise defensive reconciliation with a synthetic late charge, not
    // a supported admission after seal. The first owner has sampled zero.
    processors.threads.remove(0).thread.join().unwrap().unwrap();
    let sender = &processors.senders[1];
    let charge = backlog::PayloadCharge::new(
        sender.backlog.clone(),
        sender.total.clone(),
        &sender.name,
        4096,
    )
    .unwrap();
    drop(charge);
    release.send(()).unwrap();
    let outcomes = sealed.await.unwrap();
    assert_eq!(outcomes.len(), 2);
    assert_eq!(outcomes[0].payload_high_water_bytes, 0);
    assert_eq!(outcomes[1].payload_high_water_bytes, 4096);
    assert!(
        outcomes
            .iter()
            .all(|outcome| outcome.run_payload_high_water_bytes == 4096)
    );
    processors.join().unwrap();
    output.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn residual_artifacts_use_existing_owner_without_refolding_or_worker_attribution() {
    let root = tempfile::tempdir().unwrap();
    let output = OutputWorker::start_for_clock(true).unwrap();
    let mut inputs = recipe(output.handle());
    let path = root.path().join("records.jsonl");
    inputs.lane_paths.records = Some(aiperf_results::records::RecordArtifact {
        path: path.clone(),
        wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
    });
    let mut owner =
        ProcessorSet::spawn(vec![("aiperf-test-residual-records".into(), inputs)]).unwrap();
    let mut ingest = RecordIngest::minimal(0, 1, MetricsPhase::Profiling);
    ingest.errored = true;
    ingest.synthesized_pre_transport = true;
    ingest.request_index = Some(19);
    let uuid = Uuid::from_u128(100);
    owner
        .residual_outputs(vec![CapturedRecord {
            uuid,
            x_correlation_id: "residual".into(),
            ingest,
            output: Default::default(),
            raw: None,
        }])
        .unwrap();
    let result = owner.seal().await.unwrap().remove(0);
    assert!(result.payload_high_water_bytes >= std::mem::size_of::<CapturedRecord>());
    assert_eq!(
        result.run_payload_high_water_bytes,
        result.payload_high_water_bytes
    );
    let receipt = result.native.unwrap();
    assert_eq!(receipt.accepted_records, 1);
    assert_eq!(receipt.processed_records, 1);
    assert_eq!(receipt.native_rows.records, 1);
    assert!(receipt.is_flushed);
    let crate::capture::execute::capture_service::processors::ShardRecords::Folded {
        accumulator,
        errored,
    } = result.records
    else {
        panic!("exact-fold processor returned retained records");
    };
    assert_eq!(accumulator.ingested_count(), 0);
    assert!(errored.is_empty());
    owner.join().unwrap();
    output.shutdown().await.unwrap();
    let rows = std::fs::read_to_string(path).unwrap();
    assert_eq!(rows.lines().count(), 1);
    assert!(rows.contains(&uuid.to_string()));
    assert!(!rows.contains("processor-0"));
}

#[tokio::test(flavor = "current_thread")]
async fn processor_inline_writer_io_failure_prevents_successful_seal() {
    let root = tempfile::tempdir().unwrap();
    let output = OutputWorker::start_for_clock(true).unwrap();
    let handle = output.handle();
    let failures = handle.failures();
    let mut inputs = recipe(handle);
    let path = root.path().join("records.jsonl");
    inputs.lane_paths.records = Some(aiperf_results::records::RecordArtifact {
        path: path.clone(),
        wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
    });
    let mut owner = ProcessorSet::spawn(vec![("aiperf-test-io-records".into(), inputs)]).unwrap();
    owner.senders[0]
        .send(ProcessorInput::FailNextWriteForTest)
        .ok()
        .unwrap();
    let uuid = Uuid::from_u128(101);
    let mut ingest = RecordIngest::minimal(0, 1, MetricsPhase::Profiling);
    ingest.errored = true;
    ingest.synthesized_pre_transport = true;
    owner
        .residual_outputs(vec![CapturedRecord {
            uuid,
            x_correlation_id: "io-failure".into(),
            ingest,
            output: Default::default(),
            raw: None,
        }])
        .unwrap();
    let error = owner.seal().await.err().unwrap();
    assert!(format!("{error:#}").contains("injected output writer IO failure"));
    let failure = failures.borrow().clone().unwrap();
    assert_eq!(failure.stage, "write");
    assert_eq!(
        failure.origin_thread.as_deref(),
        Some("aiperf-test-io-records")
    );
    assert!(failure.to_string().contains("aiperf-test-io-records"));
    assert_eq!(failure.record.unwrap().uuid, uuid);
    assert!(owner.join().is_err());
    let shutdown = output.shutdown().await.unwrap_err();
    assert_eq!(shutdown.to_string(), failure.to_string());
    assert!(
        !path.exists(),
        "a failed seal must not publish a partial records generation"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn processor_set_failed_seal_settles_successful_selected_sibling() {
    let root = tempfile::tempdir().unwrap();
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let handle = worker.handle();
    let selected = SelectedOutputCapture::prepare(
        Some(Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap(),
        )),
        &aiperf_core::protocol::protocol_dto::ArtifactSpec {
            profile_contract: Some(
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12,
            ),
            outputs_path: Some("outputs.json".into()),
            ..Default::default()
        },
        Some(aiperf_results::records::OutputsWallClock::Virtual),
        MetricsConfig::default(),
        true,
        aiperf_results::records::selected_outputs::FragmentPresence::Present,
        handle.clone(),
    )
    .unwrap()
    .unwrap();
    let mut sibling = recipe(handle);
    sibling.selected = Some(selected.worker_input());
    let mut processors = ProcessorSet::spawn(vec![
        ("aiperf-test-0-records".into(), recipe(worker.handle())),
        ("aiperf-test-1-records".into(), sibling),
    ])
    .unwrap();
    processors.destinations()[0]
        .transfer_records(Vec::new())
        .unwrap();
    let error = match processors.seal().await {
        Err(error) => error,
        Ok(_) => panic!("invalid retained transfer was accepted"),
    };
    assert!(
        error
            .to_string()
            .contains("invalid retained observer transfer")
    );
    assert!(processors.join().is_err());
    // The coordinator's own owner still has to settle after sibling failure.
    let _ = selected.close_shard().unwrap().drain().await;
    assert_eq!(worker.handle().pending_selected_for_test(), 0);
    assert!(!root.path().join("outputs.json").exists());
    assert!(worker.shutdown().await.is_err());
}

#[test]
fn processor_set_rolls_back_partial_startup_without_detaching_threads() {
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let handle = worker.handle();
    let parent = tempfile::NamedTempFile::new().unwrap();
    let started_label: Arc<str> = Arc::from("started-processor");
    let failed_label: Arc<str> = Arc::from("failed-processor");
    let mut valid = recipe(handle.clone());
    valid.worker_label = started_label.clone();
    let mut invalid = recipe(handle.clone());
    invalid.worker_label = failed_label.clone();
    invalid.lane_paths.outputs = Some(aiperf_results::records::OutputsArtifact {
        path: parent.path().join("outputs.json"),
        wall_clock: aiperf_results::records::OutputsWallClock::Virtual,
    });
    use {
        crate::kernel::thread_inventory::ThreadEvent,
        crate::kernel::thread_inventory::ThreadInventory,
        crate::kernel::thread_inventory::ThreadRole,
    };
    let inventory = ThreadInventory::default();
    let result = inventory.observe(|| {
        ProcessorSet::spawn(vec![
            ("aiperf-test-0-records".into(), valid),
            ("aiperf-test-1-records".into(), invalid),
        ])
    });
    let error = result.err().unwrap();
    assert!(format!("{error:#}").contains("aiperf-test-1-records"));
    assert!(handle.failures().borrow().is_some());
    // Labels are retained by the thread-local captures until teardown.
    assert_eq!(Arc::strong_count(&started_label), 1);
    assert_eq!(Arc::strong_count(&failed_label), 1);
    let events = inventory.events();
    let started = events
        .iter()
        .filter_map(|event| match event {
            ThreadEvent::Started(ThreadRole::RecordProcessor, id) => Some(*id),
            _ => None,
        })
        .collect::<std::collections::HashSet<_>>();
    let joined = events
        .iter()
        .filter_map(|event| match event {
            ThreadEvent::Joined(id) => Some(*id),
            _ => None,
        })
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(started.len(), 2, "{events:?}");
    assert_eq!(started, joined, "{events:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn processor_requires_explicit_seal_and_reports_unexpected_eof() {
    for seal in [false, true] {
        let worker = OutputWorker::start_for_clock(true).unwrap();
        let handle = worker.handle();
        let processor =
            RecordProcessorThread::spawn("aiperf-test-0-records".into(), recipe(handle.clone()))
                .unwrap();
        if seal {
            let (reply, wait) = oneshot::channel();
            processor
                .sender
                .send(ProcessorInput::Seal(reply))
                .ok()
                .unwrap();
            let result = wait.await.unwrap().unwrap();
            assert!(result.native.is_none());
            assert!(result.selected.is_none());
            assert!(matches!(
                result.records,
                crate::capture::execute::capture_service::processors::ShardRecords::Folded { .. }
            ));
        }
        drop(processor.sender);
        let result = processor.thread.join().unwrap();
        assert_eq!(result.is_ok(), seal);
        assert_eq!(handle.failures().borrow().is_none(), seal);
        assert_eq!(worker.shutdown().await.is_ok(), seal);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn lost_processor_intake_fails_queued_reports_without_redelivery() {
    let (sender, receiver) = ProcessorSender::test_channel();
    let (accepted, acknowledgement) = oneshot::channel();
    sender
        .send(ProcessorInput::Report(RequestReportDelivery {
            uuid: Uuid::nil(),
            result: Err(RequestReportError::InvalidLifecycle),
            accepted,
        }))
        .ok()
        .unwrap();
    drop(ProcessorIntake(receiver));
    assert_eq!(
        acknowledgement.await.unwrap(),
        Err(RequestReportError::TaskPanicked)
    );
    assert_eq!(sender.backlog.bytes(), 0);
    assert!(sender.send(ProcessorInput::Abort).is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn processor_panic_revokes_selected_spools_and_settles_the_owner_census() {
    let root = tempfile::tempdir().unwrap();
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let handle = worker.handle();
    let selected = SelectedOutputCapture::prepare(
        Some(Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(root.path()).unwrap(),
        )),
        &aiperf_core::protocol::protocol_dto::ArtifactSpec {
            profile_contract: Some(
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12,
            ),
            outputs_path: Some("outputs.json".into()),
            ..Default::default()
        },
        Some(aiperf_results::records::OutputsWallClock::Virtual),
        MetricsConfig::default(),
        true,
        aiperf_results::records::selected_outputs::FragmentPresence::Present,
        handle.clone(),
    )
    .unwrap()
    .unwrap();
    let mut input = recipe(handle.clone());
    input.selected = Some(selected.worker_input());
    let processor =
        RecordProcessorThread::spawn("aiperf-selected-panic-records".into(), input).unwrap();
    processor
        .sender
        .send(ProcessorInput::PanicForTest)
        .ok()
        .unwrap();
    assert!(processor.thread.join().unwrap().is_err());
    assert!(selected.close_shard().unwrap().drain().await.is_err());
    assert_eq!(handle.pending_selected_for_test(), 0);
    assert!(!root.path().join("outputs.json").exists());
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn processor_panic_names_its_owner_and_releases_payload_without_a_seal() {
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let handle = worker.handle();
    let processor =
        RecordProcessorThread::spawn("aiperf-panic-7-records".into(), recipe(handle.clone()))
            .unwrap();
    let backlog = processor.sender.backlog.clone();
    let total = processor.sender.total.clone();
    processor
        .sender
        .send(ProcessorInput::PanicForTest)
        .ok()
        .unwrap();
    let record = RecordIngest::minimal(0, 1, aiperf_core::model::metrics::Phase::Profiling);
    // Either accepted behind the panic or rejected after receiver loss;
    // both paths must release the admission charge after the thread joins.
    let _ = processor
        .sender
        .send(ProcessorInput::Retained(vec![(Uuid::nil(), record)]));
    let error = processor.thread.join().unwrap().unwrap_err();
    assert!(format!("{error:#}").contains("record processor thread panicked"));
    assert!(format!("{error:#}").contains("aiperf-panic-7-records"));
    assert_eq!(backlog.bytes(), 0);
    assert_eq!(total.bytes(), 0);
    let failure = handle.failures().borrow().clone().unwrap();
    assert!(failure.to_string().contains("aiperf-panic-7-records"));
    assert!(
        failure
            .to_string()
            .contains("record processor thread panicked")
    );
    let (reply, _wait) = oneshot::channel();
    assert!(processor.sender.send(ProcessorInput::Seal(reply)).is_err());
    handle.fail_processor("later failure cannot replace the panic");
    assert_eq!(handle.failures().borrow().as_ref(), Some(&failure));
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn lost_sealed_outcome_is_a_run_failure() {
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let handle = worker.handle();
    let processor =
        RecordProcessorThread::spawn("aiperf-test-0-records".into(), recipe(handle.clone()))
            .unwrap();
    let (reply, wait) = oneshot::channel();
    drop(wait);
    processor
        .sender
        .send(ProcessorInput::Seal(reply))
        .ok()
        .unwrap();
    drop(processor.sender);
    let error = processor.thread.join().unwrap().unwrap_err();
    assert!(format!("{error:#}").contains("sealed outcome owner closed"));
    assert!(handle.failures().borrow().is_some());
    assert!(worker.shutdown().await.is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn recipe_constructs_local_owners_and_closes_without_stopping_run_writer() {
    fn assert_send<T: Send>() {}
    assert_send::<WorkerCaptureRecipe>();
    let worker = OutputWorker::start_for_clock(true).unwrap();
    let handle = worker.handle();
    let recipe = WorkerCaptureRecipe {
        anchor: RealClockAnchor::now(),
        origin_ns: 0,
        metrics_config: MetricsConfig::default(),
        policy: RunCapturePolicy {
            is_raw_enabled: false,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: true,
            drops_agentic_overflow_records: false,
        },
        lane_paths: crate::kernel::output_worker::RecordLanePaths::default(),
        output: handle.clone(),
        selected: None,
        profile_contract:
            aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
        worker_label: Arc::from("processor-0"),
        prefix_cache_lookup: None,
        live: None,
        accuracy_associations: None,
        forwarded: None,
    };
    let thread = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async move {
            let owner = recipe.build().unwrap();
            assert!(owner.capture.folds_records());
            let (native, selected) = owner.close().await.unwrap();
            assert!(native.is_none());
            assert!(selected.is_none());
            assert!(owner.close().await.is_err());
        });
    });
    thread.join().unwrap();
    assert!(handle.failures().borrow().is_none());
    worker.shutdown().await.unwrap();
}
