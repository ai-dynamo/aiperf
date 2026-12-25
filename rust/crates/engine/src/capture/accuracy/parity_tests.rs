// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle-gold parity tests for the accuracy record processor.
//!
//! `tests/gold/accuracy_record_processor_parity.json` is produced by a
//! parity dumper running the pinned oracle's
//! `AccuracyRecordProcessor` (ai-dynamo/aiperf `62510dc2b2d86a2d7a07be1a4eacdefb03369f89`)
//! over the fixture
//! requests embedded in the gold, graded by the oracle's own `exact_match`
//! plugin resolved through its real registry.
//!
//! The native pipeline splits the oracle's per-record processor into capture
//! at request terminal ([`AccuracyRecordProcessor`]) and grading at finalize
//! ([`grade_accuracy_captures`]). These tests rebuild each fixture's parsed
//! channel shape at the native capture boundary and compare the finalized
//! per-record export row against the oracle's `AccuracyRecordsData` field by
//! field:
//!
//! - problem mapping: the oracle maps `session_num % len(ground_truths)` over
//!   the filtered graded-conversation list; these tests prove the native
//!   capture/finalize pipeline preserves that per-request assignment across the
//!   multi-pass wrap (sessions 3..5 revisit problems 0..2) given the production
//!   sequential assignment, which they inject from the fixture. The production
//!   cycling itself is pinned end-to-end by
//!   `e2e::test_accuracy_native::native_accuracy_repeated_problems_emit_per_response_csv`
//!   (8 requests over a 4-problem dataset through the public CLI, asserting the
//!   per-request dispatch sequence AND the grading gold/returned answer for
//!   each ordinal across both passes — counts alone cannot distinguish cycling
//!   from a stalled sampler) and by the inline dispatch fixtures in
//!   `super::tests` (e.g. `zero_dispatched_tasks_remain_visible_in_the_report`);
//! - channel extraction: `model_output`/`model_thinking` match the oracle for
//!   content-only, reasoning+content, text, and multi-chunk shapes;
//! - grading input: where content is absent or present but empty, the native
//!   engine must grade the same reasoning-channel fallback as the oracle;
//! - error paths: the oracle's disabled/unconfigured/grader-raised behavior
//!   is locked from the gold, and the native analogs (unknown association,
//!   non-profiling refusal, raised-item population removal) are asserted
//!   against the same fixtures.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use aiperf_core::model::metrics::RecordIngest;
use async_trait::async_trait;
use serde::Deserialize;
use {
    aiperf_results::accuracy::EvaluatorDatasetIdentity, aiperf_results::accuracy::EvaluatorGrade,
    aiperf_results::accuracy::EvaluatorGradeBatch, aiperf_results::accuracy::EvaluatorGradeRaised,
    aiperf_results::accuracy::EvaluatorIdentity, aiperf_results::accuracy::EvaluatorProblemPage,
    aiperf_results::accuracy::EvaluatorWorkerError, aiperf_results::accuracy::Grader,
};
use {
    aiperf_results::accuracy::worker::NativeGradeExport,
    aiperf_results::accuracy::worker::NativeGradeExportItem,
};

use super::*;
use crate::capture::accuracy::registry::AccuracyRegistry;

const T0_NS: i64 = 1_700_000_000_000_000_000;
const WORKER_ID: &str = "worker_a1b2c3d4";

#[derive(Debug, Deserialize)]
struct Gold {
    grader_name: String,
    ground_truths: Vec<String>,
    tasks: Vec<Option<String>>,
    worker_id: String,
    t0_ns: i64,
    requests: Vec<GoldRequest>,
    rows: Vec<GoldRow>,
    verbose_log: Vec<String>,
    errors: BTreeMap<String, GoldError>,
}

#[derive(Debug, Deserialize)]
struct GoldRequest {
    id: String,
    session_num: u64,
    conversation_id: String,
    x_request_id: String,
    parts: Vec<GoldPart>,
    #[serde(default)]
    oracle_only: bool,
}

#[derive(Debug, Deserialize)]
struct GoldPart {
    kind: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GoldRow {
    id: String,
    row: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct GoldError {
    #[serde(rename = "type")]
    error_type: String,
    message: String,
    #[serde(default)]
    input_shape: String,
}

fn gold() -> Gold {
    serde_json::from_str(include_str!(
        "../../../tests/capture/gold/accuracy_record_processor_parity.json"
    ))
    .expect("parse accuracy record processor gold")
}

/// Rebuild the native parsed-channel shape for one fixture request.
///
/// The native parsers deliver one accumulated content/reasoning pair per
/// request; the oracle processor joins per-chunk parts. Present-but-empty
/// content stays present (the s4 edge), matching how the native capture keys
/// the grading-text selection on `Option` presence.
fn native_channels(request: &GoldRequest) -> (String, Option<String>, Option<String>) {
    let mut response_text = String::new();
    let mut contents: Vec<&str> = Vec::new();
    let mut reasonings: Vec<&str> = Vec::new();
    for part in &request.parts {
        match part.kind.as_str() {
            "reasoning" => {
                if let Some(content) = &part.content {
                    contents.push(content);
                }
                if let Some(reasoning) = &part.reasoning {
                    reasonings.push(reasoning);
                }
            }
            "text" => response_text.push_str(part.text.as_deref().unwrap_or("")),
            // Data-less envelopes (usage-only/terminal frames) never reach the
            // parsed channel pair on the native side.
            "none" => {}
            other => panic!("fixture {other} has no native channel analog"),
        }
    }
    let content = (!contents.is_empty()).then(|| contents.concat());
    let reasoning = (!reasonings.is_empty()).then(|| reasonings.concat());
    (response_text, content, reasoning)
}

/// The native problems the fixture dataset cycles over. The oracle's graded
/// conversations carry tasks `["math", null, "science"]`; native problems
/// always have a resolved task label, so the oracle's `None` task maps to the
/// resolved `"general"` label here.
const NATIVE_PROBLEMS: [(&str, &str, &str); 3] = [
    ("problem-0", "math", "A"),
    ("problem-1", "general", "B"),
    ("problem-2", "science", "C"),
];

fn associations() -> Arc<[ProblemAssociation]> {
    NATIVE_PROBLEMS
        .iter()
        .map(|&(id, task, _)| ProblemAssociation {
            problem_id: ProblemId::new(id).unwrap(),
            correlation_id: CorrelationId::new(id),
            task: TaskId::new(task),
        })
        .collect::<Vec<_>>()
        .into()
}

/// Grades captures with the real native `exact-match` grader, standing in for
/// the canonical evaluator the way the oracle gold used the real Python
/// `exact_match` plugin.
struct GoldReplayEvaluator {
    identity: EvaluatorIdentity,
    loaded: EvaluatorLoadResult,
    grader: Rc<dyn Grader>,
    raise_on: Option<String>,
    native_export: Option<NativeGradeExport>,
}

impl GoldReplayEvaluator {
    fn new(raise_on: Option<String>) -> Self {
        Self {
            identity: fixture_identity(),
            loaded: fixture_loaded(),
            grader: AccuracyRegistry::builtin()
                .grader("exact-match")
                .expect("exact-match is a builtin native grader"),
            raise_on,
            native_export: None,
        }
    }

    fn problem(problem_id: &ProblemId) -> (&'static str, &'static str, &'static str) {
        NATIVE_PROBLEMS
            .iter()
            .copied()
            .find(|&(id, _, _)| id == problem_id.as_str())
            .unwrap_or_else(|| panic!("fixture graded unknown problem {problem_id:?}"))
    }
}

#[async_trait(?Send)]
impl AccuracyEvaluator for GoldReplayEvaluator {
    fn supports_native_grade_export(&self) -> bool {
        true
    }

    fn identity(&self) -> &EvaluatorIdentity {
        &self.identity
    }

    async fn load(
        &mut self,
        _benchmark: &str,
        _config: &EvaluatorLoadConfig,
    ) -> Result<EvaluatorLoadResult, EvaluatorWorkerError> {
        Ok(self.loaded.clone())
    }

    async fn next_problems(
        &mut self,
        offset: usize,
        _limit: usize,
    ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError> {
        Ok(EvaluatorProblemPage {
            items: Vec::new(),
            next_offset: offset,
            done: true,
        })
    }

    async fn grade_batch(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        let mut grades = Vec::new();
        let mut raised = Vec::new();
        let mut export_items = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let (_, task, ground_truth) = Self::problem(&item.problem_id);
            if self.raise_on.as_deref() == Some(item.problem_id.as_str()) {
                raised.push(EvaluatorGradeRaised {
                    index,
                    problem_id: item.problem_id.clone(),
                    task: task.to_string(),
                    exception_type: "FixtureGraderExplosion".to_string(),
                });
                continue;
            }
            let result = self
                .grader
                .grade(&item.response, ground_truth)
                .await
                .map_err(|error| EvaluatorWorkerError::Remote {
                    kind: "FixtureGraderError".to_string(),
                    message: error.to_string(),
                    retryable: false,
                })?;
            grades.push(EvaluatorGrade {
                problem_id: item.problem_id.clone(),
                task: task.to_string(),
                correct: result.correct,
                unparsed: result.unparsed,
                confidence: result.confidence.expect("exact-match confidence"),
                reasoning: result.reasoning.clone().expect("exact-match reasoning"),
                extracted_answer: result.extracted.clone(),
            });
            export_items.push(NativeGradeExportItem {
                problem_id: item.problem_id.clone(),
                task: task.to_string(),
                result,
                grader_elapsed_ms: None,
            });
        }
        self.native_export = Some(NativeGradeExport {
            grader_name: self.grader.export_name(),
            items: export_items,
        });
        Ok(EvaluatorGradeBatch {
            items: grades,
            raised,
        })
    }

    fn take_native_grade_export(&mut self) -> Option<NativeGradeExport> {
        self.native_export.take()
    }

    fn grader_engine_report(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::GraderEngineReportInfo> {
        Some(
            aiperf_core::model::report::report_output::GraderEngineReportInfo {
                engine: "native".to_owned(),
                python_pool: None,
                native: Some(
                    aiperf_core::model::report::report_output::NativeEngineIdentityInfo {
                        crate_version: "parity-fixture".to_owned(),
                        disclosure:
                            aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE
                                .to_owned(),
                    },
                ),
                grader_routes: BTreeMap::new(),
            },
        )
    }

    async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError> {
        Ok(())
    }
}

fn fixture_identity() -> EvaluatorIdentity {
    EvaluatorIdentity {
        protocol: 1,
        worker_version: "parity-fixture".to_string(),
        python_version: "none".to_string(),
        python_executable: "/none".to_string(),
        packages: BTreeMap::new(),
        worker_source_sha256: "native".to_string(),
        dependency_lock_sha256: None,
        container_digest: None,
        capabilities: vec!["grade_batch".to_string()],
    }
}

fn fixture_loaded() -> EvaluatorLoadResult {
    EvaluatorLoadResult {
        benchmark: "hellaswag".to_string(),
        problem_count: 3,
        dataset: EvaluatorDatasetIdentity {
            provider: "parity-fixture".to_string(),
            benchmark: None,
            repository: None,
            subset: None,
            revision: Some("parity-revision".to_string()),
            evaluation_splits: vec!["test".to_string()],
            task_version: None,
        },
        grader: "exact_match".to_string(),
    }
}

/// Capture one fixture request through the native record processor, returning
/// the finalized-record ingest needed for the metadata join.
async fn capture_request(
    processor: &AccuracyRecordProcessor,
    request: &GoldRequest,
    sequence: u64,
) -> aiperf_core::model::metrics::captured::CapturedRecord {
    let end_offset = (request.session_num as i64 + 1) * 10_000;
    let uuid = uuid::Uuid::parse_str(&request.x_request_id).expect("fixture uuid");
    let problem_id = NATIVE_PROBLEMS[(request.session_num as usize) % NATIVE_PROBLEMS.len()].0;
    let (response_text, content, reasoning) = native_channels(request);
    let credit = IssuedCredit::new(
        sequence,
        0,
        uuid,
        request.conversation_id.clone(),
        format!("xcorr-{sequence}"),
        problem_id.to_string(),
        0,
        1,
        8,
        Some(8),
        16,
        None,
        None,
        0,
        None,
        None,
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
    );
    let mut ingest = RecordIngest::minimal(0, end_offset, Phase::Profiling);
    ingest.session_num = request.session_num;
    ingest.conversation_id = Some(request.conversation_id.clone());
    ingest.worker_id = Some(WORKER_ID.to_string());
    ingest.http.last_response_ns = Some(end_offset);
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
        start_ns: 0,
        end_ns: end_offset,
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Completed,
        response_text,
        model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
            content,
            reasoning,
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: Some(8),
        completion_tokens: Some(1),
        http: ingest.http,
    };
    processor
        .process(&credit, &outcome)
        .await
        .expect("capture must succeed");
    aiperf_core::model::metrics::captured::CapturedRecord {
        uuid,
        x_correlation_id: "parity".to_string(),
        output: Default::default(),
        raw: None,
        ingest,
    }
}

fn gold_row<'a>(gold: &'a Gold, id: &str) -> &'a serde_json::Value {
    &gold
        .rows
        .iter()
        .find(|row| row.id == id)
        .unwrap_or_else(|| panic!("gold row {id}"))
        .row
}

fn compared_requests(gold: &Gold) -> Vec<&GoldRequest> {
    gold.requests
        .iter()
        .filter(|request| !request.oracle_only)
        .collect()
}

fn task_universe() -> BTreeSet<TaskId> {
    NATIVE_PROBLEMS
        .iter()
        .map(|&(_, task, _)| TaskId::new(task))
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn oracle_gold_rows_match_native_capture_and_export() {
    let gold = gold();
    assert_eq!(gold.t0_ns, T0_NS);
    assert_eq!(gold.worker_id, WORKER_ID);
    // The oracle resolved exact_match from hellaswag's default_grader metadata
    // and derived ground truths/tasks from the graded conversations only,
    // keeping the None task slot index-aligned.
    assert_eq!(gold.grader_name, "exact_match");
    assert_eq!(gold.ground_truths, ["A", "B", "C"]);
    assert_eq!(
        gold.tasks,
        [Some("math".to_string()), None, Some("science".to_string())]
    );

    let processor = AccuracyRecordProcessor::new(associations());
    let requests = compared_requests(&gold);
    assert_eq!(requests.len(), 7);
    let mut records = Vec::new();
    for (sequence, request) in requests.iter().copied().enumerate() {
        records.push(capture_request(&processor, request, sequence as u64).await);
    }
    let mut captures = processor.take_captures().unwrap();
    assert_eq!(captures.len(), 7);
    join_accuracy_request_metadata(&mut captures, &records).unwrap();

    let anchor = UtcMonotonicAnchor::new(T0_NS, 0, 0).unwrap();
    let mut evaluator = GoldReplayEvaluator::new(None);
    let evaluation = grade_accuracy_captures(
        captures,
        &mut evaluator,
        &fixture_loaded(),
        &AccumulatorSummary::new(),
        false,
        &task_universe(),
        AccuracyFinalizeContext {
            run_origin_anchor: Some(&anchor),
            allows_empty_partition: false,
        },
    )
    .await
    .unwrap();
    let rows = evaluation.export_records.expect("native export custody");
    assert_eq!(rows.len(), 7);
    assert_eq!(evaluation.records.len(), 7);
    let mut reasoning_fallback_mismatches = Vec::new();

    for (sequence, (request, row)) in requests.iter().zip(rows.iter()).enumerate() {
        let row_json = serde_json::to_value(row).unwrap();
        let oracle = gold_row(&gold, &request.id);
        let context = || format!("fixture {}", request.id);
        // Identity and carrier fields are byte-equal with the oracle row.
        assert_eq!(
            row_json["session_num"],
            oracle["session_num"],
            "{}",
            context()
        );
        assert_eq!(row_json["conversation_id"], oracle["conversation_id"]);
        assert_eq!(row_json["x_request_id"], oracle["x_request_id"]);
        assert_eq!(row_json["worker_id"], oracle["worker_id"]);
        assert_eq!(row_json["benchmark_phase"], oracle["benchmark_phase"]);
        assert_eq!(row_json["timestamp_ns"], oracle["timestamp_ns"]);
        assert_eq!(row_json["grader_name"], oracle["grader_name"]);
        assert_eq!(
            row_json["model_output"],
            oracle["model_output"],
            "model_output {}",
            context()
        );
        assert_eq!(
            row_json.get("model_thinking"),
            oracle
                .get("model_thinking")
                .filter(|value| !value.is_null()),
            "model_thinking {}",
            context()
        );

        // The oracle passes a missing task label through as null; the native
        // side always carries the benchmark's resolved task label.
        if oracle["task"].is_null() {
            assert_eq!(row_json["task"], "general", "task {}", context());
        } else {
            assert_eq!(row_json["task"], oracle["task"], "task {}", context());
        }

        let result = &evaluation.records[sequence].result;
        let reasoning_fallback = matches!(
            request.id.as_str(),
            "s2-reasoning-only" | "s4-empty-content-with-reasoning"
        );
        if reasoning_fallback {
            assert_eq!(oracle["passed"], true, "oracle fallback {}", context());
            // Check both fallback shapes before failing so one run reports the
            // reasoning-only and present-empty-content comparisons together.
            for field in [
                "passed",
                "unparsed",
                "confidence",
                "expected",
                "actual",
                "explanation",
            ] {
                if row_json[field] != oracle[field] {
                    reasoning_fallback_mismatches.push(format!(
                        "{} {field}: native={} oracle={}",
                        context(),
                        row_json[field],
                        oracle[field]
                    ));
                }
            }
        } else {
            // Graded fields are byte-equal with the oracle, including the
            // grader-authored explanation string.
            assert_eq!(row_json["passed"], oracle["passed"], "{}", context());
            assert_eq!(row_json["unparsed"], oracle["unparsed"], "{}", context());
            assert_eq!(
                row_json["confidence"],
                oracle["confidence"],
                "{}",
                context()
            );
            assert_eq!(row_json["expected"], oracle["expected"], "{}", context());
            assert_eq!(row_json["actual"], oracle["actual"], "{}", context());
            assert_eq!(
                row_json["explanation"],
                oracle["explanation"],
                "explanation {}",
                context()
            );
        }
        // The export row always agrees with the native record pipeline.
        assert_eq!(row_json["passed"], result.correct, "{}", context());
        assert_eq!(row_json["unparsed"], result.unparsed, "{}", context());
        assert_eq!(
            row_json["actual"].as_str(),
            result.extracted.as_deref(),
            "{}",
            context()
        );
    }
    assert!(
        reasoning_fallback_mismatches.is_empty(),
        "reasoning-only and present-empty-content must use the oracle's reasoning fallback: {reasoning_fallback_mismatches:#?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn oracle_error_paths_are_locked_and_have_native_analogs() {
    let gold = gold();
    // Construction refuses a disabled accuracy config. The two gold cases are
    // the oracle constructor's two DISTINCT disabled branches: accuracy absent
    // (`acc_cfg is None`) and present-but-disabled (`not acc_cfg.enabled`).
    let shapes: Vec<&str> = ["disabled_none", "disabled_flag"]
        .iter()
        .map(|key| gold.errors[*key].input_shape.as_str())
        .collect();
    assert_eq!(
        shapes,
        ["accuracy_none", "accuracy_present_enabled_false"],
        "the disabled gold cases must exercise distinct oracle branches"
    );
    for key in ["disabled_none", "disabled_flag"] {
        let error = &gold.errors[key];
        assert_eq!(error.error_type, "PostProcessorDisabled");
        assert_eq!(
            error.message,
            "Accuracy record processor is disabled: accuracy mode is not enabled"
        );
    }
    // Grading before on_dataset_configured refuses.
    let unconfigured = &gold.errors["unconfigured"];
    assert_eq!(unconfigured.error_type, "RuntimeError");
    assert_eq!(
        unconfigured.message,
        "AccuracyRecordProcessor: dataset not configured; on_dataset_configured \
         must be called before process_record"
    );
    // A grader exception propagates out of process_record uncaught; the
    // oracle's record processor service then drops that record.
    let raised = &gold.errors["grader_raised"];
    assert_eq!(raised.error_type, "ValueError");
    assert_eq!(raised.message, "fixture grader explosion");

    // Native analog of the oracle's missing-configuration failure: a terminal
    // request with no frozen association refuses at capture.
    let processor = AccuracyRecordProcessor::new(associations());
    let request = &gold.requests[0];
    let (response_text, content, reasoning) = native_channels(request);
    let credit = IssuedCredit::new(
        0,
        0,
        uuid::Uuid::parse_str("00000000-0000-0000-0000-0000000000ff").unwrap(),
        request.conversation_id.clone(),
        "xcorr-unknown".to_string(),
        "problem-unknown".to_string(),
        0,
        1,
        8,
        Some(8),
        16,
        None,
        None,
        0,
        None,
        None,
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
    );
    let mut ingest = RecordIngest::minimal(0, 10_000, Phase::Profiling);
    ingest.http.last_response_ns = Some(10_000);
    let outcome = TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
        start_ns: 0,
        end_ns: 10_000,
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Completed,
        response_text,
        model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
            content,
            reasoning,
            ..Default::default()
        },
        chat_capture: None,
        prompt_tokens: Some(8),
        completion_tokens: Some(1),
        http: ingest.http,
    };
    let error = processor
        .process(&credit, &outcome)
        .await
        .expect_err("unknown association must refuse");
    assert!(
        error
            .to_string()
            .contains("terminal request has no accuracy association"),
        "{error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn grader_exception_removes_only_that_record_like_the_oracle_drop() {
    let gold = gold();
    let processor = AccuracyRecordProcessor::new(associations());
    let requests = compared_requests(&gold);
    let mut records = Vec::new();
    for (sequence, request) in requests.iter().copied().enumerate() {
        records.push(capture_request(&processor, request, sequence as u64).await);
    }
    let mut captures = processor.take_captures().unwrap();
    join_accuracy_request_metadata(&mut captures, &records).unwrap();

    let anchor = UtcMonotonicAnchor::new(T0_NS, 0, 0).unwrap();
    // problem-1 raises: the oracle's service drops such records from the
    // accuracy population; the native pipeline must remove exactly the raised
    // records and keep grading the rest.
    let mut evaluator = GoldReplayEvaluator::new(Some("problem-1".to_string()));
    let evaluation = grade_accuracy_captures(
        captures,
        &mut evaluator,
        &fixture_loaded(),
        &AccumulatorSummary::new(),
        false,
        &task_universe(),
        AccuracyFinalizeContext {
            run_origin_anchor: Some(&anchor),
            allows_empty_partition: false,
        },
    )
    .await
    .unwrap();
    let rows = evaluation.export_records.expect("native export custody");
    assert_eq!(rows.len(), 4, "raised records leave the population");
    assert_eq!(evaluation.records.len(), 4);
    let kept: Vec<u64> = rows.iter().map(|row| row.session_num).collect();
    assert_eq!(kept, [0, 2, 3, 5], "sessions 1, 4, 7 mapped to problem-1");
    assert_eq!(evaluation.accuracy.summary.overall.n, 4);
}

#[test]
fn non_profiling_records_are_refused_at_the_metadata_join() {
    // The oracle grades warmup records too (gold row s8-warmup-phase carries
    // benchmark_phase "warmup"); the native export is profiling-only and
    // refuses a warmup record fail-closed.
    let gold = gold();
    let warmup = gold_row(&gold, "s8-warmup-phase");
    assert_eq!(warmup["benchmark_phase"], "warmup");
    assert_eq!(warmup["passed"], true);

    let mut captures = vec![CapturedResponse {
        sequence: 0,
        problem_id: ProblemId::new("problem-0").unwrap(),
        correlation_id: CorrelationId::new("00000000-0000-0000-0000-0000000000b0"),
        task: TaskId::new("math"),
        start_ns: 0,
        end_ns: 10_000,
        terminal: ReplayTerminalStatus::Completed,
        response_text: "A".to_string(),
        model_output: "A".to_string(),
        model_thinking: None,
        metadata: None,
    }];
    let ingest = RecordIngest::minimal(0, 10_000, Phase::Warmup);
    let records = [aiperf_core::model::metrics::captured::CapturedRecord {
        uuid: uuid::Uuid::parse_str("00000000-0000-0000-0000-0000000000b0").unwrap(),
        x_correlation_id: "parity".to_string(),
        output: Default::default(),
        raw: None,
        ingest,
    }];
    let error = join_accuracy_request_metadata(&mut captures, &records)
        .expect_err("warmup record must refuse");
    assert!(
        error
            .to_string()
            .contains("accuracy request is not profiling"),
        "{error}"
    );
}

#[test]
fn oracle_verbose_log_carries_private_fields_native_omits() {
    // The oracle's --accuracy-verbose line embeds the grader's reasoning and
    // extracted answer. The native verbose event deliberately omits both,
    // pinned by verbose_diagnostics_omit_private_grader_fields_without_changing_results.
    let gold = gold();
    assert_eq!(gold.verbose_log.len(), 1);
    let line = &gold.verbose_log[0];
    assert!(line.contains("[accuracy] session=0"), "{line}");
    assert!(line.contains("reason="), "{line}");
    assert!(line.contains("extracted="), "{line}");
}
