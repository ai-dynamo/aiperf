// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::fixture::*;
use super::*;
use aiperf_core::tokenizers::TiktokenTokenizer;

#[test]
fn static_accuracy_controller_corpus_names_problem_indices() {
    let dataset = AccuracyDataset::from_evaluator_problems(
        "fixture-model",
        vec![
            problem("opaque-1", "first fixture"),
            problem("opaque-2", "second fixture"),
        ],
        &TiktokenTokenizer::builtin(),
    )
    .unwrap();
    let facts = dataset.distributed_corpus_facts();
    assert_eq!(facts.sampleable_capacity, 2);
    assert_eq!(facts.sampling_strategy, "sequential");
    assert_eq!(facts.turns_by_draw_position, Some(vec![1, 1]));
    assert!(facts.fixed_schedules.is_empty());
    assert_eq!(
        dataset.dataset().conversations()[1].session_id.as_str(),
        "opaque-2"
    );
}

#[test]
fn accuracy_epoch_projection_rebases_nonzero_origins_and_rejects_missing_or_invalid_authority() {
    let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 900, 3).unwrap();
    let aiperf_results::records::OutputsWallClock::Anchored(run_origin_anchor) =
        aiperf_results::records::OutputsWallClock::at_run_origin(&anchor, 1200).unwrap()
    else {
        panic!("real anchor must remain anchored");
    };
    let mut metadata = AccuracyRequestMetadata {
        session_num: 2,
        conversation_id: None,
        worker_id: "rust-0".into(),
        response_end_monotonic_ns: 75,
    };
    assert_eq!(
        metadata
            .epoch_timestamp_ns(Some(&run_origin_anchor))
            .unwrap(),
        1_700_000_000_000_000_375
    );
    assert!(
        metadata
            .epoch_timestamp_ns(None)
            .unwrap_err()
            .to_string()
            .contains("run UTC anchor")
    );
    assert!(
        metadata
            .epoch_timestamp_ns(Some(&UtcMonotonicAnchor::new(i64::MAX, 0, 0).unwrap()))
            .is_err()
    );
    metadata.response_end_monotonic_ns = -1;
    assert!(
        metadata
            .epoch_timestamp_ns(Some(&UtcMonotonicAnchor::new(0, 0, 0).unwrap()))
            .is_err()
    );
}

#[tokio::test]
async fn accuracy_uses_raw_response_end_for_capture_window_and_epoch_export() {
    const UTC_ORIGIN: i64 = 1_700_000_000_000_000_000;
    let uuid = uuid::Uuid::from_u128(1);
    let processor = AccuracyRecordProcessor::new(
        vec![ProblemAssociation {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            correlation_id: CorrelationId::new("fixture-request"),
            task: TaskId::new("math"),
        }]
        .into(),
    );
    let credit = IssuedCredit::new(
        0,
        1000,
        uuid,
        "fixture-problem".into(),
        "runtime-session".into(),
        "fixture-request".into(),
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
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
    );
    // Content ends at raw tick 1040, trailing usage/DONE at 1070, and
    // transport closure at 1100. The ingest clock is rebased by 1000.
    let mut ingest = aiperf_core::model::metrics::RecordIngest::minimal(10, 100, Phase::Profiling);
    ingest.last_content_ns = Some(40);
    ingest.http.last_response_ns = Some(60);
    processor.stage_request_metadata(uuid, &ingest).unwrap();
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
        start_ns: 1010,
        end_ns: 1100,
        last_content_ns: Some(1040),
        terminal: ReplayTerminalStatus::Completed,
        response_text: "(B)".into(),
        model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
            content: Some("(B)".into()),
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: Some(8),
        completion_tokens: Some(1),
        http: ingest.http,
    };
    processor.process(&credit, &outcome).await.unwrap();
    let mut captures = processor.take_captures().unwrap();
    assert_eq!(captures.len(), 1);
    assert_eq!(
        captures[0].end_ns, 1070,
        "capture must use the response end"
    );
    let finalized = [aiperf_core::model::metrics::captured::CapturedRecord {
        uuid,
        x_correlation_id: credit.x_correlation_id.clone(),
        output: Default::default(),
        raw: None,
        ingest,
    }];
    join_accuracy_request_metadata(&mut captures, &finalized).unwrap();
    let anchor = UtcMonotonicAnchor::new(UTC_ORIGIN, 0, 0).unwrap();
    let mut evaluator = evaluator(false);
    evaluator.has_native_export = true;
    let tasks = BTreeSet::from([TaskId::new("math")]);
    let evaluation = grade_accuracy_captures(
        captures,
        &mut evaluator,
        &loaded(),
        &AccumulatorSummary::new(),
        false,
        &tasks,
        AccuracyFinalizeContext {
            run_origin_anchor: Some(&anchor),
            allows_empty_partition: false,
        },
    )
    .await
    .unwrap();
    assert_eq!(evaluation.records.len(), 1);
    assert_eq!(evaluation.records[0].end_ns, 1070);
    let relative = run_relative_accuracy_records(&evaluation.records, 1000).unwrap();
    let mut accumulator = AccuracyAccumulator::new();
    accumulator
        .process_record(relative.into_iter().next().unwrap())
        .unwrap();
    assert_eq!(accumulator.query_time_range(0, 70), vec![false]);
    assert_eq!(accumulator.query_time_range(70, 71), vec![true]);
    assert_eq!(accumulator.query_time_range(80, 101), vec![false]);
    let exported = evaluation.export_records.unwrap();
    assert_eq!(exported.len(), 1);
    assert_eq!(exported[0].timestamp_ns, UTC_ORIGIN + 70);
}

#[tokio::test]
async fn capture_omits_empty_reasoning_from_model_thinking() {
    let uuid = uuid::Uuid::from_u128(2);
    let processor = AccuracyRecordProcessor::new(
        vec![ProblemAssociation {
            problem_id: ProblemId::new("opaque-1").unwrap(),
            correlation_id: CorrelationId::new("fixture-request"),
            task: TaskId::new("math"),
        }]
        .into(),
    );
    let credit = IssuedCredit::new(
        0,
        0,
        uuid,
        "fixture-problem".into(),
        "runtime-session".into(),
        "fixture-request".into(),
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
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
    );
    let ingest = aiperf_core::model::metrics::RecordIngest::minimal(0, 10, Phase::Profiling);
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
        start_ns: 0,
        end_ns: 10,
        last_content_ns: Some(10),
        terminal: ReplayTerminalStatus::Completed,
        response_text: "(B)".into(),
        model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
            content: Some("(B)".into()),
            reasoning: Some(String::new()),
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: Some(8),
        completion_tokens: Some(1),
        http: ingest.http,
    };
    processor.process(&credit, &outcome).await.unwrap();
    let captures = processor.take_captures().unwrap();
    assert_eq!(captures.len(), 1);
    assert_eq!(captures[0].model_output, "(B)");
    assert_eq!(
        captures[0].model_thinking, None,
        "an empty reasoning channel must omit model_thinking rather than export an empty string"
    );
}

#[test]
fn clock_admission_requires_authority_only_for_real_native_export() {
    let mut evaluator = evaluator(false);
    assert!(validate_accuracy_export_clock(Some(&evaluator), false, None).is_ok());
    evaluator.has_native_export = true;
    let error = validate_accuracy_export_clock(Some(&evaluator), false, None).unwrap_err();
    assert!(error.to_string().contains("run UTC anchor before dispatch"));
    let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap();
    assert!(validate_accuracy_export_clock(Some(&evaluator), false, Some(&anchor)).is_ok());
    assert!(validate_accuracy_export_clock(None, true, None).is_ok());
    assert!(validate_accuracy_export_clock(None, false, None).is_ok());
    assert!(validate_accuracy_export_clock(Some(&evaluator), true, None).is_ok());
    assert!(
        evaluator.responses.is_empty(),
        "admission never invokes grading"
    );
}

#[test]
fn distributed_accuracy_normalizes_nonzero_origin_without_changing_local_records() {
    let record = AccuracyRecord {
        correlation_id: CorrelationId::new("request"),
        task: TaskId::new("math"),
        phase: Phase::Profiling,
        start_ns: 1010,
        end_ns: 1030,
        result: aiperf_core::model::metrics::accuracy::GradingResult {
            correct: true,
            unparsed: false,
            confidence: Some(1.0),
            extracted: None,
            ground_truth: None,
            reasoning: None,
        },
    };
    let relative = run_relative_accuracy_records(std::slice::from_ref(&record), 1000).unwrap();
    assert_eq!((relative[0].start_ns, relative[0].end_ns), (10, 30));
    assert_eq!((record.start_ns, record.end_ns), (1010, 1030));
    let barrier = run_relative_accuracy_records(std::slice::from_ref(&record), -1000).unwrap();
    assert_eq!((barrier[0].start_ns, barrier[0].end_ns), (2010, 2030));
    assert!(run_relative_accuracy_records(&[record], i64::MIN).is_err());
}

#[tokio::test]
async fn idle_accuracy_worker_group_preserves_empty_native_export_custody() {
    let mut evaluator = evaluator(false);
    evaluator.has_native_export = true;
    let tasks = [TaskId::new("math")].into();
    let evaluation = grade_accuracy_captures(
        Vec::new(),
        &mut evaluator,
        &loaded(),
        &AccumulatorSummary::new(),
        false,
        &tasks,
        AccuracyFinalizeContext {
            run_origin_anchor: None,
            allows_empty_partition: true,
        },
    )
    .await
    .unwrap();
    assert_eq!(evaluation.accuracy.summary.overall.n, 0);
    assert_eq!(evaluation.export_records, Some(Vec::new()));
    assert!(evaluator.responses.is_empty());
    assert!(
        grade_accuracy_captures(
            Vec::new(),
            &mut evaluator,
            &loaded(),
            &AccumulatorSummary::new(),
            false,
            &tasks,
            AccuracyFinalizeContext {
                run_origin_anchor: None,
                allows_empty_partition: false
            },
        )
        .await
        .is_err()
    );
}

fn export_captures(count: usize) -> Vec<CapturedResponse> {
    (0..count)
        .map(|index| CapturedResponse {
            sequence: index as u64,
            problem_id: ProblemId::new("opaque-1").unwrap(),
            correlation_id: CorrelationId::new(format!("request-{index}")),
            task: TaskId::new("math"),
            start_ns: 0,
            end_ns: 10,
            terminal: ReplayTerminalStatus::Completed,
            response_text: "(B)".to_owned(),
            model_output: "(B)".to_owned(),
            model_thinking: None,
            metadata: Some(AccuracyRequestMetadata {
                session_num: index as u64,
                conversation_id: None,
                worker_id: "fixture".to_owned(),
                response_end_monotonic_ns: 10,
            }),
        })
        .collect()
}

#[tokio::test]
async fn code_execution_refusal_survives_grading_and_jsonl_without_private_diagnostics() {
    use aiperf_core::model::metrics::NativeReport;
    use aiperf_core::model::report::export_config::ExportConfig;
    use aiperf_results::accuracy::graders::{
        CodeExecutionGrader, CodeExecutionOutcome, CodeExecutionRefusal, CodeExecutionRequest,
        CodeExecutor,
    };
    use aiperf_results::accuracy::{Grader, GraderError};
    use aiperf_results::export::accuracy_jsonl::AccuracyJsonlExporter;
    use aiperf_results::report::model::exporter::Exporter;
    use std::rc::Rc;

    const RESPONSE: &str = "```python\nprint(0)\n```";
    const PRIVATE_ANSWER: &str = "WITHHELD-LCB-ANSWER-724ec195";
    // Even a diagnostic containing the refusal wording must not set the flag:
    // only the typed marker distinguishes refusal from an ordinary failed run.
    const PRIVATE_DIAGNOSTIC: &str =
        "unsupported prediction type or encoding: PRIVATE-LCB-DIAGNOSTIC-05e38cb2";

    struct FixtureExecutor(Option<CodeExecutionRefusal>);

    #[async_trait::async_trait(?Send)]
    impl CodeExecutor for FixtureExecutor {
        fn check_available(&self) -> Result<(), GraderError> {
            Ok(())
        }

        async fn execute(
            &self,
            request: &CodeExecutionRequest,
        ) -> Result<CodeExecutionOutcome, GraderError> {
            assert_eq!(request.code, "print(0)");
            assert_eq!(request.fn_name, None);
            assert_eq!(request.cases.len(), 1);
            assert_eq!(request.cases[0].output, json!(PRIVATE_ANSWER));
            Ok(CodeExecutionOutcome {
                passed: false,
                failed_case: Some(0),
                diagnostic: Some(format!("{PRIVATE_DIAGNOSTIC}; expected={PRIVATE_ANSWER}")),
                refusal: self.0,
            })
        }
    }

    let ground_truth = json!({
        "private_test_cases": [{"input": "", "output": PRIVATE_ANSWER}]
    })
    .to_string();
    let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap();
    let tasks = [TaskId::new("math")].into();
    for refusal in [Some(CodeExecutionRefusal::UnsupportedPrediction), None] {
        let is_refusal = refusal.is_some();
        let expected_explanation = if is_refusal {
            "LCB grader failed: unsupported prediction type or encoding"
        } else {
            "lighteval codegen_metrics pass@1=0.000 (snippet length=8)"
        };
        let expected_actual = if is_refusal { RESPONSE } else { "print(0)" };
        let result = CodeExecutionGrader::new(Rc::new(FixtureExecutor(refusal)))
            .grade(RESPONSE, &ground_truth)
            .await
            .unwrap();
        assert!(!result.correct);
        assert_eq!(result.unparsed, is_refusal);
        assert_eq!(result.confidence, Some(0.0));
        assert_eq!(result.reasoning.as_deref(), Some(expected_explanation));
        assert_eq!(result.extracted.as_deref(), Some(expected_actual));
        assert_eq!(result.ground_truth.as_deref(), Some("<lcb test cases>"));

        let mut evaluator = evaluator(false);
        evaluator.has_native_export = true;
        evaluator.grading_result_override = Some(result);
        let mut captures = export_captures(1);
        captures[0].response_text = RESPONSE.to_owned();
        captures[0].model_output = RESPONSE.to_owned();
        let evaluation = grade_accuracy_captures(
            captures,
            &mut evaluator,
            &loaded(),
            &AccumulatorSummary::new(),
            false,
            &tasks,
            AccuracyFinalizeContext {
                run_origin_anchor: Some(&anchor),
                allows_empty_partition: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(evaluator.responses.len(), 1);
        assert_eq!(evaluator.responses[0].response, RESPONSE);
        assert_eq!(evaluation.records.len(), 1);
        let strict = &evaluation.records[0].result;
        assert!(!strict.correct);
        assert_eq!(strict.unparsed, is_refusal);
        assert_eq!(strict.confidence, Some(0.0));
        assert_eq!(strict.reasoning.as_deref(), Some(expected_explanation));
        assert_eq!(strict.extracted.as_deref(), Some(expected_actual));
        assert_eq!(evaluation.accuracy.summary.overall.n, 1);
        assert_eq!(evaluation.accuracy.summary.overall.correct_count, 0);
        assert_eq!(evaluation.export_records.as_ref().unwrap().len(), 1);

        let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
        report.accuracy = Some(evaluation.accuracy);
        report.accuracy_export_records = evaluation.export_records;
        let mut config = ExportConfig::default();
        config.accuracy_jsonl.enabled = true;
        let dir = tempfile::tempdir().unwrap();
        AccuracyJsonlExporter
            .export(&report, dir.path(), &config)
            .unwrap();
        let artifact = std::fs::read_to_string(dir.path().join("accuracy_export.jsonl")).unwrap();
        assert!(artifact.ends_with('\n'));
        assert_eq!(artifact.lines().count(), 1);
        let row: serde_json::Value = serde_json::from_str(artifact.trim_end()).unwrap();
        assert_eq!(
            row,
            json!({
                "session_num": 0,
                "x_request_id": "request-0",
                "worker_id": "fixture",
                "benchmark_phase": "profiling",
                "timestamp_ns": 1_700_000_000_000_000_010_i64,
                "task": "math",
                "grader_name": "fixture",
                "grader_engine": "native",
                "passed": false,
                "unparsed": is_refusal,
                "confidence": 0.0,
                "expected": "<lcb test cases>",
                "actual": expected_actual,
                "explanation": expected_explanation,
                "model_output": RESPONSE,
            })
        );
        assert!(!artifact.contains(PRIVATE_DIAGNOSTIC));
        assert!(!artifact.contains(PRIVATE_ANSWER));
        if !is_refusal {
            assert_eq!(
                artifact,
                concat!(
                    r#"{"session_num":0,"x_request_id":"request-0","worker_id":"fixture","benchmark_phase":"profiling","timestamp_ns":1700000000000000010,"task":"math","grader_name":"fixture","grader_engine":"native","passed":false,"unparsed":false,"confidence":0.0,"expected":"<lcb test cases>","actual":"print(0)","explanation":"lighteval codegen_metrics pass@1=0.000 (snippet length=8)","model_output":"```python\nprint(0)\n```"}"#,
                    "\n"
                ),
                "ordinary failed executions must keep their byte-exact JSONL row"
            );
        }
    }
}

#[tokio::test]
async fn entirely_raised_accuracy_worker_group_preserves_native_export_custody() {
    let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap();
    let tasks = [TaskId::new("math")].into();
    for raises_all in [true, false] {
        let mut evaluator = evaluator(false);
        evaluator.has_native_export = true;
        evaluator.raises_all = raises_all;
        let evaluation = grade_accuracy_captures(
            export_captures(GRADE_BATCH_SIZE + 1),
            &mut evaluator,
            &loaded(),
            &AccumulatorSummary::new(),
            false,
            &tasks,
            AccuracyFinalizeContext {
                run_origin_anchor: Some(&anchor),
                allows_empty_partition: true,
            },
        )
        .await
        .unwrap();
        let expected_count = if raises_all { 0 } else { GRADE_BATCH_SIZE + 1 };
        assert_eq!(evaluation.records.len(), expected_count);
        assert_eq!(
            evaluation.export_records.as_ref().unwrap().len(),
            expected_count
        );
        let partition = aiperf_core::model::metrics::accuracy::AccuracyPartition {
            records: evaluation.records,
            export_records: evaluation.export_records,
            tasks: tasks.clone(),
            evaluator: evaluation.evaluator_report,
            run_origin_utc_ns: Some(1_700_000_000_000_000_000),
        };
        let bytes = serde_json::to_vec(&partition).unwrap();
        let decoded: aiperf_core::model::metrics::accuracy::AccuracyPartition =
            serde_json::from_slice(&bytes).unwrap();
        assert!(
            decoded.export_records.is_some(),
            "wire custody survives all raised items"
        );
        assert_eq!(decoded.records.len(), expected_count);
    }
}

#[tokio::test]
async fn accuracy_native_export_custody_requires_every_batch_even_when_all_raise() {
    let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap();
    let tasks = [TaskId::new("math")].into();
    for raises_all in [true, false] {
        for omitted_batch in [0, 1] {
            let mut evaluator = evaluator(false);
            evaluator.has_native_export = true;
            evaluator.raises_all = raises_all;
            evaluator.omitted_export_batch = Some(omitted_batch);
            let error = grade_accuracy_captures(
                export_captures(GRADE_BATCH_SIZE + 1),
                &mut evaluator,
                &loaded(),
                &AccumulatorSummary::new(),
                false,
                &tasks,
                AccuracyFinalizeContext {
                    run_origin_anchor: Some(&anchor),
                    allows_empty_partition: true,
                },
            )
            .await
            .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("native export custody changed between batches")
            );
        }
    }
}

#[test]
fn zero_profiling_captures_remain_a_pipeline_error() {
    let error = validate_captures(Vec::new()).unwrap_err();
    assert_eq!(
        error.to_string(),
        "accuracy record pipeline captured no profiling responses"
    );
    println!("NATIVE_ZERO_CAPTURE: {error}");
}

#[test]
fn accuracy_request_metadata_joins_uuid_and_rejects_missing_or_conflicting_custody() {
    let first = uuid::Uuid::from_u128(1);
    let second = uuid::Uuid::from_u128(2);
    let capture = |uuid: uuid::Uuid| CapturedResponse {
        sequence: 0,
        problem_id: ProblemId::new("repeated-problem").unwrap(),
        correlation_id: CorrelationId::new(uuid.to_string()),
        task: TaskId::new("task"),
        start_ns: 999,
        end_ns: 1000,
        terminal: ReplayTerminalStatus::Completed,
        response_text: "A".to_string(),
        model_output: "A".to_string(),
        model_thinking: None,
        metadata: None,
    };
    let record = |uuid, session_num, end_ns| {
        let mut ingest =
            aiperf_core::model::metrics::RecordIngest::minimal(1, end_ns, Phase::Profiling);
        ingest.session_num = session_num;
        ingest.conversation_id = Some("repeated-problem".to_string());
        ingest.worker_id = Some(format!("rust-{session_num}"));
        aiperf_core::model::metrics::captured::CapturedRecord {
            uuid,
            x_correlation_id: "not-the-join-key".to_string(),
            output: Default::default(),
            raw: None,
            ingest,
        }
    };
    let records = [record(second, 8, 20), record(first, 7, 10)];
    let mut captures = [capture(first), capture(second)];
    join_accuracy_request_metadata(&mut captures, &records).unwrap();
    assert_eq!(captures[0].metadata.as_ref().unwrap().session_num, 7);
    assert_eq!(captures[1].metadata.as_ref().unwrap().session_num, 8);
    assert_eq!(
        captures[0]
            .metadata
            .as_ref()
            .unwrap()
            .response_end_monotonic_ns,
        10
    );
    assert_eq!(captures[1].metadata.as_ref().unwrap().worker_id, "rust-8");
    assert!(join_accuracy_request_metadata(&mut [capture(first)], &[]).is_err());
    assert!(
        join_accuracy_request_metadata(
            &mut [capture(first)],
            &[records[0].clone(), records[0].clone()]
        )
        .is_err()
    );

    let processor = AccuracyRecordProcessor::new(Arc::from([]));
    processor
        .stage_request_metadata(first, &records[1].ingest)
        .unwrap();
    assert!(
        processor
            .stage_request_metadata(first, &records[1].ingest)
            .is_err()
    );
    let mut sketch = capture(first);
    sketch.metadata = processor.pending_metadata.borrow_mut().remove(&first);
    assert!(processor.pending_metadata.borrow().is_empty());
    join_accuracy_request_metadata(std::slice::from_mut(&mut sketch), &[]).unwrap();
    let wrong = [record(first, 99, 10)];
    assert!(join_accuracy_request_metadata(std::slice::from_mut(&mut sketch), &wrong).is_err());
}

#[test]
fn accuracy_row_omits_undeclared_sampling_pins_from_the_wire() {
    let mut unpinned = problem("p-none", "prompt");
    unpinned.generation.temperature = None;
    unpinned.generation.top_p = None;
    unpinned.generation.stop = Vec::new();
    let row = evaluator_problem_row(0, unpinned).expect("row");
    let extra = &row.value["extra_body"];
    // The oracle's accuracy wire omits both keys; an absent key lets the
    // server default apply.
    assert!(
        extra.get("temperature").is_none() && extra.get("top_p").is_none(),
        "undeclared sampling pins must be absent from the wire: {extra}"
    );
    assert!(extra.get("stop").is_none(), "empty stop stays omitted");

    let mut pinned = problem("p-some", "prompt");
    pinned.generation.temperature = Some(0.25);
    pinned.generation.top_p = Some(0.9);
    let row = evaluator_problem_row(0, pinned).expect("row");
    let extra = &row.value["extra_body"];
    assert_eq!(extra["temperature"], json!(0.25));
    assert_eq!(extra["top_p"], json!(0.9));
    assert_eq!(extra["stop"], json!(["Question:"]));

    let mut invalid = problem("p-bad", "prompt");
    invalid.generation.temperature = Some(-1.0);
    evaluator_problem_row(0, invalid).expect_err("negative temperature fails closed");
}

/// The default `[{"role":"user","content":prompt}]` array is exactly what the
/// accuracy composer renders from the interned prompt text, so the row must not
/// carry a redundant `raw_messages` wire for it. Carrying the wire forces every
/// resident lowering pass onto the `Value` path.
#[test]
fn accuracy_row_omits_the_redundant_default_message_wire() {
    let row = evaluator_problem_row(0, problem("p-default", "prompt")).expect("row");
    assert!(
        row.value.get("raw_messages").is_none(),
        "the default single user turn must render from the interned prompt text"
    );
    assert_eq!(row.value["prompt"], json!("prompt"));
    assert_eq!(row.value["metadata"]["generation_size"], json!(16));
}

/// Every shape whose authored messages say something the flat prompt does not
/// keeps its wire. A suite that needs the wire and loses it is a silent
/// correctness bug, so each case is asserted explicitly.
#[test]
fn accuracy_row_keeps_the_wire_when_the_messages_are_load_bearing() {
    let user = |content: &str| EvaluatorMessage {
        role: "user".to_string(),
        content: json!(content),
    };

    // MMLU with `n_shots > 0`: each demonstration pair is its own turn.
    let mut few_shot = problem("p-few-shot", "prompt");
    few_shot.messages = vec![user("shot question"), user("prompt")];
    let row = evaluator_problem_row(0, few_shot).expect("row");
    assert_eq!(
        row.value["raw_messages"],
        json!([{"role": "user", "content": "shot question"}, {"role": "user", "content": "prompt"}]),
        "a multi-turn history must keep its wire"
    );

    // A system turn injected by `RegisteredBenchmark::load_problems` (the
    // benchmark default or a configured `--accuracy-system-prompt`).
    let mut system = problem("p-system", "prompt");
    system.messages = vec![
        EvaluatorMessage {
            role: "system".to_string(),
            content: json!("be brief"),
        },
        user("prompt"),
    ];
    let row = evaluator_problem_row(0, system).expect("row");
    assert_eq!(
        row.value["raw_messages"],
        json!([{"role": "system", "content": "be brief"}, {"role": "user", "content": "prompt"}]),
        "a system turn must keep its wire"
    );

    // A lone user turn whose content differs from the flat prompt.
    let mut divergent = problem("p-divergent", "flat prompt");
    divergent.messages = vec![user("different content")];
    let row = evaluator_problem_row(0, divergent).expect("row");
    assert_eq!(
        row.value["raw_messages"],
        json!([{"role": "user", "content": "different content"}]),
        "a content string that differs from the flat prompt must keep its wire"
    );

    // Structured (non-string) content.
    let mut structured = problem("p-structured", "prompt");
    structured.messages = vec![EvaluatorMessage {
        role: "user".to_string(),
        content: json!([{"type": "text", "text": "prompt"}]),
    }];
    let row = evaluator_problem_row(0, structured).expect("row");
    assert_eq!(
        row.value["raw_messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "prompt"}]}]),
        "structured content must keep its wire"
    );

    // A non-user role on the lone turn.
    let mut assistant = problem("p-assistant", "prompt");
    assistant.messages = vec![EvaluatorMessage {
        role: "assistant".to_string(),
        content: json!("prompt"),
    }];
    let row = evaluator_problem_row(0, assistant).expect("row");
    assert_eq!(
        row.value["raw_messages"],
        json!([{"role": "assistant", "content": "prompt"}]),
        "a non-user role must keep its wire"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn verbose_diagnostics_omit_private_grader_fields_without_changing_results() {
    use std::io::Write;
    use std::sync::Mutex;
    use tracing::instrument::WithSubscriber;

    struct LogWriter(Arc<Mutex<Vec<u8>>>);

    impl Write for LogWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let reasoning_canary = "PRIVATE-GRADER-REASONING-9e0a1f43";
    let extracted_canary = "PRIVATE-GRADER-EXTRACTED-f73c426d";
    let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).unwrap();
    let tasks = [TaskId::new("math")].into();
    for has_native_export in [false, true] {
        let mut evaluator = evaluator(false);
        evaluator.has_native_export = has_native_export;
        evaluator.private_grade_fields =
            Some((reasoning_canary.to_owned(), extracted_canary.to_owned()));
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let writer = bytes.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .without_time()
            .with_writer(move || LogWriter(writer.clone()))
            .finish();
        let evaluation = grade_accuracy_captures(
            export_captures(1),
            &mut evaluator,
            &loaded(),
            &AccumulatorSummary::new(),
            true,
            &tasks,
            AccuracyFinalizeContext {
                run_origin_anchor: Some(&anchor),
                allows_empty_partition: false,
            },
        )
        .with_subscriber(subscriber)
        .await
        .unwrap();
        let logs = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        // The captured event is the parity record for this surface; `--nocapture`
        // prints the exact line the verbose flag emits.
        println!("{logs}");
        assert!(
            logs.contains("native accuracy grade"),
            "verbose event must be captured"
        );
        // Both pin sets are scoped to the event line itself: an unrelated future
        // event in the same TRACE stream must neither satisfy nor trip them.
        let event_line = logs
            .lines()
            .find(|line| line.contains("native accuracy grade"))
            .expect("verbose event line must be captured");
        // The verbose payload is the verdict, confidence, problem/sequence
        // identity and a bounded model-response preview — no grader-authored
        // `reason`/`extracted`, and no oracle-style `session=` field. Pin
        // the positive set too: a silently narrowed event would otherwise pass
        // the canary checks below.
        for field in [
            "sequence=0",
            "problem_id=\"opaque-1\"",
            "correct=true",
            "unparsed=false",
            "confidence=",
            "response_len=3",
            "response_preview=\"(B)\"",
        ] {
            assert!(
                event_line.contains(field),
                "verbose event is missing documented field {field}:\n{event_line}"
            );
        }
        for absent in ["reason=", "extracted=", "session="] {
            assert!(
                !event_line.contains(absent),
                "verbose event must not carry {absent}:\n{event_line}"
            );
        }
        assert!(
            !logs.contains(reasoning_canary),
            "grader reasoning leaked into diagnostics"
        );
        assert!(
            !logs.contains(extracted_canary),
            "grader extraction leaked into diagnostics"
        );
        let result = &evaluation.records[0].result;
        assert!(result.correct);
        assert!(!result.unparsed);
        assert_eq!(result.confidence, Some(1.0));
        assert_eq!(result.reasoning.as_deref(), Some(reasoning_canary));
        assert_eq!(result.extracted.as_deref(), Some(extracted_canary));
        assert_eq!(evaluation.accuracy.summary.overall.correct_count, 1);
        if has_native_export {
            let row = &evaluation.export_records.as_ref().unwrap()[0];
            assert_eq!(row.explanation, reasoning_canary);
            assert_eq!(row.actual, extracted_canary);
            assert!(row.passed);
        } else {
            assert!(evaluation.export_records.is_none());
        }
    }
}

#[tokio::test]
async fn load_requires_immutable_dataset_identity_before_dispatch() {
    let mut evaluator = evaluator(false);
    evaluator.loaded.dataset.revision = None;
    let error =
        load_evaluator_problems(&mut evaluator, "mmlu-pro", &EvaluatorLoadConfig::default())
            .await
            .unwrap_err();
    assert!(error.to_string().contains("immutable dataset revision"));
    assert!(evaluator.responses.is_empty());
}

/// One minimal, valid row set per native benchmark.
///
/// Each entry is the upstream shape the suite's loader requires, so the test
/// exercises the real prompt/message construction rather than a hand-built
/// `EvaluatorProblem`.
fn suite_rows(
    benchmark: &str,
) -> Vec<(
    aiperf_workloads::accuracy::benchmarks::DatasetSplit,
    Vec<serde_json::Value>,
)> {
    use aiperf_workloads::accuracy::benchmarks::DatasetSplit;
    match benchmark {
        "gsm8k" => vec![(
            DatasetSplit::Test,
            vec![json!({"question": "What is 2+2?", "answer": "Simple math.\n#### 4"})],
        )],
        "aime24" | "aime25" => vec![(
            DatasetSplit::Train,
            vec![json!({"problem": "1+1?", "answer": "2"})],
        )],
        "math-500" => vec![(
            DatasetSplit::Test,
            vec![json!({"problem": "1+1?", "solution": "2", "subject": "algebra"})],
        )],
        "mmlu-pro" => {
            let shot = |index: u64| {
                json!({
                    "question_id": index,
                    "question": format!("Shot {index}?"),
                    "options": ["one", "two", "three", "four"],
                    "answer": "A",
                    "answer_index": 0,
                    "cot_content": "A: Let's think step by step. The answer is (A)",
                    "category": "computer science",
                    "src": "fixture",
                })
            };
            vec![
                (
                    DatasetSplit::Validation,
                    (0..5).map(shot).collect::<Vec<_>>(),
                ),
                (
                    DatasetSplit::Test,
                    vec![json!({
                        "question_id": 99,
                        "question": "Test?",
                        "options": ["one", "two", "three", "four"],
                        "answer": "A",
                        "answer_index": 0,
                        "cot_content": "unused",
                        "category": "computer_science",
                        "src": "fixture",
                    })],
                ),
            ]
        }
        "mmlu" => {
            let row = |question: &str| {
                json!({
                    "_subject": "astronomy",
                    "question": question,
                    "choices": ["zero", "one", "two", "three"],
                    "answer": 0,
                })
            };
            vec![
                (DatasetSplit::Dev, vec![row("shot astronomy")]),
                (DatasetSplit::Test, vec![row("test astronomy")]),
            ]
        }
        "aime" => vec![(
            DatasetSplit::Train,
            vec![json!({"Problem": "1+1?", "Solution": "Add.", "Answer": "2"})],
        )],
        "hellaswag" => {
            let row = |context: &str, label: usize| {
                json!({
                    "activity_label": "cooking",
                    "ctx": context,
                    "endings": ["a", "b", "c", "d"],
                    "label": label,
                })
            };
            vec![
                (DatasetSplit::Train, vec![row("shot context", 0)]),
                (DatasetSplit::Validation, vec![row("test context", 1)]),
            ]
        }
        "bigbench" => vec![(
            DatasetSplit::Test,
            vec![json!({
                "_task": "boolean_expressions",
                "input": "True and False is",
                "target": "False",
                "_cot_prompt": "Evaluate expressions.\n\nQ: one\nA: Let's reason. 1",
                "_shot_prompt": "Evaluate expressions.\n\nQ: one\nA: 1",
            })],
        )],
        "gpqa-diamond" => vec![(
            DatasetSplit::Train,
            vec![json!({
                "Question": "Which?",
                "Correct Answer": "right",
                "Incorrect Answer 1": "wrong one",
                "Incorrect Answer 2": "wrong two",
                "Incorrect Answer 3": "wrong three",
            })],
        )],
        "lcb-codegeneration" => vec![(
            DatasetSplit::Test,
            vec![json!({"question_content": "Solve it", "starter_code": "class Solution:"})],
        )],
        other => panic!("no fixture for benchmark {other}"),
    }
}

/// The tuned load config each suite needs to produce at least one problem.
fn suite_config(benchmark: &str) -> aiperf_workloads::accuracy::benchmarks::BenchmarkConfig {
    use aiperf_workloads::accuracy::benchmarks::BenchmarkConfig;
    let tasks = match benchmark {
        "mmlu" => vec!["astronomy".to_string()],
        "bigbench" => vec!["boolean_expressions".to_string()],
        "mmlu-pro" => vec!["computer_science".to_string()],
        _ => Vec::new(),
    };
    BenchmarkConfig {
        tasks,
        // One MMLU shot exercises the multi-turn few-shot shape that must keep
        // its wire; every other suite's fixture is a single row, and the
        // remaining multi-turn/system shapes are covered by the row-builder
        // unit test.
        n_shots: usize::from(benchmark == "mmlu"),
        enable_cot: false,
        max_problems: None,
        max_tokens: None,
    }
}

/// Compose accuracy rows into a lowered dataset ready for materialization.
fn compose_lowered(
    rows: Vec<RawRow>,
    tokenizer: &dyn TextTokenizer,
    endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
) -> Dataset {
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
    let compose_config = ComposeConfig::new("model", RngRoot::new(Some(0)));
    let mut session_ids = SessionIdGenerator::new("session");
    let conversations = AccuracyComposer
        .compose(
            rows,
            &compose_config,
            tokenizer,
            &mut segments,
            &mut programs,
            &mut session_ids,
        )
        .expect("compose accuracy rows");
    let mut dataset = Dataset::new(
        conversations,
        Arc::new(segments.freeze().expect("freeze segments")),
        programs.finish(),
        "sequential",
        ConversationContextMode::MessageArrayWithResponses,
    )
    .expect("dataset");
    dataset
        .lower_programs(endpoint, "model")
        .expect("lower programs");
    dataset
}

/// The exact chat request body each composed conversation dispatches.
fn materialized_bodies(
    dataset: Arc<Dataset>,
    endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
) -> Vec<Vec<u8>> {
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::model::exchange::endpoint::Overrides;
    use aiperf_workloads::dataset::request::{ConversationSession, EndpointRequestMaterializer};

    dataset
        .conversations()
        .iter()
        .map(|conversation| {
            let mut session =
                ConversationSession::new(dataset.clone(), conversation.session_id.clone())
                    .expect("session");
            session.seek_to(0).expect("seek");
            let request = session
                .materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint,
                    "model",
                    CreditPhase::Profiling,
                    &Overrides::new(),
                    None,
                )
                .expect("materialize");
            request.body.to_wire().expect("body wire").to_vec()
        })
        .collect()
}

/// Every native benchmark composes byte-identical request bodies whether its
/// evaluator row carries the authored `raw_messages` wire or the composer
/// renders the default body from the interned prompt text.
///
/// The wire is dropped only for the default `[{"role":"user","content":prompt}]`
/// turn; every other shape keeps it. This pins both halves at once: the
/// per-suite omission decision, and byte-exact output for all eleven suites.
#[test]
fn accuracy_suites_compose_byte_identical_bodies_with_and_without_the_wire() {
    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
    use aiperf_core::registry::registry_id::RegistryId;

    let tokenizer = TiktokenTokenizer::builtin();
    let endpoint = EndpointRegistry::builtin()
        .expect("registry")
        .prepare(
            &RegistryId::new("chat").expect("chat id"),
            RawEndpointConfig::default(),
        )
        .expect("chat endpoint");
    let registry = super::registry::AccuracyRegistry::builtin();

    let mut covered = Vec::new();
    for benchmark in [
        "gsm8k",
        "aime24",
        "aime25",
        "math-500",
        "mmlu",
        "mmlu-pro",
        "aime",
        "hellaswag",
        "bigbench",
        "gpqa-diamond",
        "lcb-codegeneration",
    ] {
        let registered = registry.benchmark(benchmark).expect("registered benchmark");
        let source = aiperf_workloads::accuracy::benchmarks::InMemoryDatasetSource::from_splits(
            suite_rows(benchmark),
        );
        let problems = registered
            .load_problems(&source, &suite_config(benchmark), None)
            .expect("load problems");
        assert!(
            !problems.is_empty(),
            "{benchmark}: the fixture must produce at least one problem"
        );

        let mut text_rows = Vec::new();
        let mut wire_rows = Vec::new();
        let mut omitted = 0usize;
        for (index, problem) in problems.into_iter().enumerate() {
            let (problem, _truth) =
                super::native::to_wire(problem).expect("convert problem to the evaluator wire");
            let default_turn = is_default_user_turn(&problem.prompt, &problem.messages);
            let row = evaluator_problem_row(index, problem.clone()).expect("row");
            assert_eq!(
                row.value.get("raw_messages").is_some(),
                !default_turn,
                "{benchmark}: wire presence must follow the default-turn predicate"
            );
            if default_turn {
                omitted += 1;
            }

            // A row that always carries the authored message array.
            let mut wire_row = row.clone();
            wire_row.value["raw_messages"] =
                serde_json::to_value(&problem.messages).expect("serialize messages");
            text_rows.push(row);
            wire_rows.push(wire_row);
        }

        let text = materialized_bodies(
            Arc::new(compose_lowered(text_rows, &tokenizer, endpoint.as_ref())),
            endpoint.as_ref(),
        );
        let wire = materialized_bodies(
            Arc::new(compose_lowered(wire_rows, &tokenizer, endpoint.as_ref())),
            endpoint.as_ref(),
        );
        assert_eq!(
            text, wire,
            "{benchmark}: composed request bodies must be byte-identical with and without the wire"
        );
        covered.push((benchmark, omitted, text.len()));
    }

    // The four bare-prompt suites plus mmlu-pro, hellaswag, bigbench, gpqa and
    // lcb use one user turn, so their wire is redundant. MMLU and
    // `aime` (system prompt + few-shot) keep it.
    let omitted = |name: &str| {
        covered
            .iter()
            .find(|(benchmark, _, _)| *benchmark == name)
            .map(|(_, omitted, _)| *omitted)
            .expect("benchmark covered")
    };
    for bare in [
        "gsm8k",
        "aime24",
        "aime25",
        "math-500",
        "mmlu-pro",
        "hellaswag",
        "bigbench",
        "gpqa-diamond",
        "lcb-codegeneration",
    ] {
        assert!(
            omitted(bare) > 0,
            "{bare}: the default wire must be omitted"
        );
    }
    assert_eq!(omitted("mmlu"), 0, "mmlu keeps its few-shot wire");
    assert_eq!(
        omitted("aime"),
        0,
        "the aime suite injects a system turn, so it keeps its wire"
    );
}

/// The `responses` dialect renders the default accuracy turn through
/// `render_turn_message(.., PartShape::Responses)`, which adds
/// `"type":"message"` where the authored wire had none. Both shapes are
/// accepted by the Responses API and every text-composed dataset already
/// emits the `type:"message"` shape, so the request is semantically equal;
/// the bytes differ by exactly that field.
///
/// This is the dialect scope the chat-only byte-identity test above does not
/// cover: for `responses` the claim is semantic equality, not byte identity.
#[test]
fn responses_default_body_adds_type_message_without_changing_the_message() {
    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
    use aiperf_core::registry::registry_id::RegistryId;

    let tokenizer = TiktokenTokenizer::builtin();
    let endpoint = EndpointRegistry::builtin()
        .expect("registry")
        .prepare(
            &RegistryId::new("responses").expect("responses id"),
            RawEndpointConfig::default(),
        )
        .expect("responses endpoint");

    let registered = super::registry::AccuracyRegistry::builtin()
        .benchmark("gsm8k")
        .expect("registered benchmark");
    let source = aiperf_workloads::accuracy::benchmarks::InMemoryDatasetSource::from_splits(
        suite_rows("gsm8k"),
    );
    let problems = registered
        .load_problems(&source, &suite_config("gsm8k"), None)
        .expect("load problems");
    let (problem, _truth) =
        super::native::to_wire(problems.into_iter().next().expect("one problem"))
            .expect("convert problem to the evaluator wire");
    assert!(
        is_default_user_turn(&problem.prompt, &problem.messages),
        "the fixture must exercise the default user turn"
    );

    let row = evaluator_problem_row(0, problem.clone()).expect("row");
    let mut wire_row = row.clone();
    wire_row.value["raw_messages"] =
        serde_json::to_value(&problem.messages).expect("serialize messages");

    let text = materialized_bodies(
        Arc::new(compose_lowered(vec![row], &tokenizer, endpoint.as_ref())),
        endpoint.as_ref(),
    );
    let wire = materialized_bodies(
        Arc::new(compose_lowered(
            vec![wire_row],
            &tokenizer,
            endpoint.as_ref(),
        )),
        endpoint.as_ref(),
    );
    assert_eq!(text.len(), 1, "one problem composes one request body");
    assert_eq!(wire.len(), 1, "one problem composes one request body");

    let text_body: serde_json::Value = serde_json::from_slice(&text[0]).expect("text body json");
    let wire_body: serde_json::Value = serde_json::from_slice(&wire[0]).expect("wire body json");
    // The only delta is the `type` discriminator the Responses renderer adds to
    // the current message.
    let mut text_without_type = text_body.clone();
    text_without_type["input"][0]
        .as_object_mut()
        .expect("message object")
        .remove("type");
    assert_eq!(
        text_without_type, wire_body,
        "the responses default turn must differ from the authored wire only by `type`"
    );
    assert_eq!(text_body["input"][0]["type"], json!("message"));
    assert!(wire_body["input"][0].get("type").is_none());
    assert_eq!(text_body["input"][0]["role"], wire_body["input"][0]["role"]);
    assert_eq!(
        text_body["input"][0]["content"],
        wire_body["input"][0]["content"]
    );
}
