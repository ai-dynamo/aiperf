// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Final lightweight metadata joins after independent operation/report delivery.

use super::*;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::measure::observe::CompletionError;
use aiperf_core::model::exchange::measure::observe::ModelResponseMetadata;
use aiperf_core::model::metrics::RecordIngest;
use uuid::Uuid;

fn fixture(uuid: Uuid) -> (AccuracyRecordProcessor, IssuedCredit, TurnDispatchOutcome) {
    let correlation = format!("authored-{uuid}");
    let processor = AccuracyRecordProcessor::new(
        vec![ProblemAssociation {
            problem_id: ProblemId::new("repeated-problem").unwrap(),
            correlation_id: CorrelationId::new(correlation.clone()),
            task: TaskId::new("math"),
        }]
        .into(),
    );
    let credit = IssuedCredit::new(
        0,
        1000,
        uuid,
        "problem".into(),
        "session".into(),
        correlation,
        0,
        1,
        8,
        Some(8),
        1,
        None,
        None,
        0,
        None,
        None,
        TurnAccounting::Session,
    );
    let outcome = TurnDispatchOutcome {
        completion_error: CompletionError::Absent,
        start_ns: 1010,
        end_ns: 1100,
        last_content_ns: Some(1040),
        terminal: ReplayTerminalStatus::Completed,
        response_text: "reasoninganswer".into(),
        model_response: ModelResponseMetadata {
            content: Some("answer".into()),
            reasoning: Some("reasoning".into()),
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: Some(0),
        completion_tokens: None,
        http: Default::default(),
    };
    (processor, credit, outcome)
}

fn metadata(index: usize) -> RecordIngest {
    let mut ingest = RecordIngest::minimal(0, 0, Phase::Profiling);
    ingest.session_num = 99;
    ingest.global_dispatch_index = Some(index);
    ingest.worker_id = Some(format!("rust-{index}"));
    ingest.conversation_id = (index != 0).then(String::new);
    ingest
}

#[tokio::test(flavor = "current_thread")]
async fn sealed_processor_metadata_joins_on_the_operation_owner() {
    let uuid = Uuid::from_u128(501);
    let (operation, credit, outcome) = fixture(uuid);
    let (records, _, _) = fixture(uuid);
    let ingest = metadata(17);
    records.stage_request_metadata(uuid, &ingest).unwrap();
    let sealed = records.take_request_metadata();
    assert!(records.take_request_metadata().is_empty());
    operation.adopt_request_metadata(sealed.clone()).unwrap();
    // Rejection leaves both the existing owner and the whole incoming partition intact.
    let another_uuid = Uuid::from_u128(502);
    let mut overlap = sealed;
    overlap.insert(
        another_uuid,
        AccuracyRequestMetadata::from_ingest(&metadata(18)),
    );
    assert!(operation.adopt_request_metadata(overlap).is_err());
    assert!(
        !operation
            .pending_metadata
            .borrow()
            .contains_key(&another_uuid)
    );
    operation.process(&credit, &outcome).await.unwrap();
    let captures = operation.take_captures().unwrap();
    assert_eq!(captures.len(), 1);
    assert_eq!(
        captures[0].metadata,
        Some(AccuracyRequestMetadata::from_ingest(&ingest))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn sketch_metadata_joins_in_both_orders_for_single_and_independent_shards() {
    for shard_count in [1, 2] {
        for report_first in [false, true] {
            let mut merged = Vec::new();
            for shard in 0..shard_count {
                let uuid = Uuid::from_u128(100 + shard as u128);
                let (processor, credit, outcome) = fixture(uuid);
                let ingest = metadata(shard);
                if report_first {
                    processor.stage_request_metadata(uuid, &ingest).unwrap();
                }
                processor.process(&credit, &outcome).await.unwrap();
                assert!(processor.captures.borrow()[0].metadata.is_none());
                if !report_first {
                    processor.stage_request_metadata(uuid, &ingest).unwrap();
                }
                let mut captures = processor.take_captures().unwrap();
                assert_eq!(captures.len(), 1);
                assert_eq!(captures[0].correlation_id.as_str(), uuid.to_string());
                assert_eq!(captures[0].response_text, "answer");
                assert_eq!(captures[0].model_thinking.as_deref(), Some("reasoning"));
                assert_eq!(
                    captures[0].metadata,
                    Some(AccuracyRequestMetadata::from_ingest(&ingest))
                );
                assert_eq!(
                    captures[0].metadata.as_ref().unwrap().session_num,
                    shard as u64
                );
                assert_eq!(
                    captures[0]
                        .metadata
                        .as_ref()
                        .unwrap()
                        .response_end_monotonic_ns,
                    0
                );
                assert_eq!(
                    captures[0].metadata.as_ref().unwrap().conversation_id,
                    if shard == 0 {
                        None
                    } else {
                        Some(String::new())
                    }
                );
                // Sketch retains no successful full records to repair the join.
                join_accuracy_request_metadata(&mut captures, &[]).unwrap();
                assert!(processor.pending_metadata.borrow().is_empty());
                assert!(processor.take_captures().unwrap().is_empty());
                merged.extend(captures);
            }
            let captures = validate_captures(merged).unwrap();
            assert_eq!(captures.len(), shard_count);
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn duplicate_metadata_is_rejected_without_replacing_original_in_either_order() {
    for report_first in [false, true] {
        let uuid = Uuid::from_u128(1);
        let (processor, credit, outcome) = fixture(uuid);
        let original = metadata(0);
        if !report_first {
            processor.process(&credit, &outcome).await.unwrap();
        }
        processor.stage_request_metadata(uuid, &original).unwrap();
        assert!(
            processor
                .stage_request_metadata(uuid, &metadata(1))
                .is_err()
        );
        if report_first {
            processor.process(&credit, &outcome).await.unwrap();
        }
        let captures = processor.take_captures().unwrap();
        assert_eq!(
            captures[0].metadata,
            Some(AccuracyRequestMetadata::from_ingest(&original))
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn duplicate_response_and_invalid_uuid_fail_before_destructive_drain() {
    let uuid = Uuid::from_u128(1);
    let (processor, credit, outcome) = fixture(uuid);
    processor
        .stage_request_metadata(uuid, &metadata(0))
        .unwrap();
    processor.process(&credit, &outcome).await.unwrap();
    processor.process(&credit, &outcome).await.unwrap();
    assert!(
        processor
            .take_captures()
            .unwrap_err()
            .to_string()
            .contains("duplicate captured")
    );
    assert_eq!(processor.captures.borrow().len(), 2);
    assert_eq!(processor.pending_metadata.borrow().len(), 1);

    let (processor, credit, outcome) = fixture(uuid);
    processor.process(&credit, &outcome).await.unwrap();
    processor.captures.borrow_mut()[0].correlation_id = CorrelationId::new("not-a-uuid");
    assert!(
        processor
            .take_captures()
            .unwrap_err()
            .to_string()
            .contains("invalid accuracy request UUID")
    );
    assert_eq!(processor.captures.borrow().len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn stale_metadata_cannot_attach_by_problem_id_or_vector_position() {
    let uuid = Uuid::from_u128(1);
    let (processor, credit, outcome) = fixture(uuid);
    processor.process(&credit, &outcome).await.unwrap();
    processor
        .stage_request_metadata(Uuid::from_u128(2), &metadata(0))
        .unwrap();
    assert!(
        processor
            .take_captures()
            .unwrap_err()
            .to_string()
            .contains("has no captured response")
    );
    assert_eq!(processor.captures.borrow().len(), 1);
    assert_eq!(processor.pending_metadata.borrow().len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn missing_or_warmup_metadata_stays_absent_and_terminal_status_is_not_rewritten() {
    for terminal in [
        ReplayTerminalStatus::Completed,
        ReplayTerminalStatus::Failed,
        ReplayTerminalStatus::Canceled,
    ] {
        for warmup in [false, true] {
            let uuid = Uuid::from_u128(1);
            let (processor, credit, mut outcome) = fixture(uuid);
            outcome.terminal = terminal;
            if warmup {
                let mut ingest = metadata(0);
                ingest.phase = Phase::Warmup;
                processor.stage_request_metadata(uuid, &ingest).unwrap();
            }
            processor.process(&credit, &outcome).await.unwrap();
            let mut captures = processor.take_captures().unwrap();
            assert_eq!(captures[0].terminal, terminal);
            assert!(captures[0].metadata.is_none());
            assert!(
                join_accuracy_request_metadata(&mut captures, &[])
                    .unwrap_err()
                    .to_string()
                    .contains("no finalized metadata")
            );
        }
    }
}
