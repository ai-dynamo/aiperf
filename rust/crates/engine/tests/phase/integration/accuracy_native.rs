// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original HTTP accuracy dispatch, native capture and strict evaluator proofs.

use aiperf_engine::capture::accuracy::fixture;
#[path = "../support/native_single_turn.rs"]
mod native_single_turn;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport, RunOutcome};
use aiperf_core::model::report::accuracy_output::TaskId;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::report_output::ReportRunInfo;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_results::accuracy::{
    AccuracyEvaluation, AccuracyEvaluator, EvaluatorLoadConfig, EvaluatorLoadResult,
    accuracy_report_errors, report::AccuracyRunReport,
};
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    PreparedTurnEndpointResolver, prepare_resident_dataset,
};
use aiperf_workloads::scheduling::scheduled::ScheduledRunReport;
use axum::{
    Json, Router,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use fixture::*;
use native_single_turn::run_single_turn_dataset_online;
use serde_json::Value;
use std::{collections::BTreeSet, rc::Rc};
use {
    aiperf_engine::capture::accuracy::AccuracyDataset,
    aiperf_engine::capture::accuracy::AccuracyRecordProcessor,
    aiperf_engine::capture::accuracy::load_evaluator_problems,
};
use {
    aiperf_engine::capture::accuracy::integration_support::FinalizeContext,
    aiperf_engine::capture::accuracy::integration_support::grade_captures_for_probe,
};

/// Build reports for strict-wire evaluator fixtures, which have no native export.
/// Production finalization joins authoritative request metadata before grading.
///
/// Evaluator/protocol failures return an infrastructure error and produce no
/// score. Inference terminal failures remain explicit report errors, while the
/// worker still owns the score for whatever partial or empty text was captured.
#[cfg(test)]
async fn grade_and_finalize_accuracy_report(
    model: &str,
    scheduled: ScheduledRunReport,
    dataset: &AccuracyDataset,
    processor: &AccuracyRecordProcessor,
    evaluator: &mut dyn AccuracyEvaluator,
    loaded: &EvaluatorLoadResult,
) -> anyhow::Result<AccuracyRunReport> {
    let evaluation = grade_accuracy_responses(
        processor,
        evaluator,
        loaded,
        &scheduled.native_metrics,
        &dataset.task_universe_for_probe(),
    )
    .await?;
    let mut native_report = NativeReport::from_outcome(
        &scheduled.native_metrics,
        &RunOutcome {
            run: ReportRunInfo {
                mode: Some("accuracy".to_string()),
                model: Some(model.to_string()),
                ..ReportRunInfo::default()
            },
            accuracy: Some(evaluation.accuracy.clone()),
            accuracy_records: evaluation.records.clone(),
            evaluator: Some(evaluation.evaluator_report.clone()),
            errors: accuracy_report_errors(&evaluation.failures),
            ..RunOutcome::default()
        },
    );
    native_report.accuracy_export_records = evaluation.export_records;
    Ok(AccuracyRunReport {
        benchmark: loaded.benchmark.clone(),
        model: model.to_string(),
        evaluator: evaluation.evaluator,
        evaluator_load: evaluation.evaluator_load,
        performance: scheduled.performance,
        accuracy: evaluation.accuracy,
        native_report,
        records: evaluation.records,
        failures: evaluation.failures,
    })
}

/// Grade strict-wire fixture responses without claiming native export custody.
///
/// The processor records one row per issued request rather than one row per
/// dataset problem. Sequential cycling uses modulo conversation selection while retaining a
/// unique request correlation ID for every native accuracy record.
///
/// `task_universe` is the full loaded pool's resolved task set
/// ([`AccuracyDataset::task_universe_for_probe`]); it zero-fills per-task report rows for
/// tasks the dispatched prefix never reached.
#[cfg(test)]
async fn grade_accuracy_responses(
    processor: &AccuracyRecordProcessor,
    evaluator: &mut dyn AccuracyEvaluator,
    loaded: &EvaluatorLoadResult,
    native_summary: &AccumulatorSummary,
    task_universe: &BTreeSet<TaskId>,
) -> anyhow::Result<AccuracyEvaluation> {
    grade_captures_for_probe(
        processor.take_captures_for_probe()?,
        evaluator,
        loaded,
        native_summary,
        false,
        task_universe,
        FinalizeContext {
            run_origin_anchor: None,
            allows_empty_partition: false,
        },
    )
    .await
}

async fn accuracy_chat(Json(body): Json<Value>) -> impl IntoResponse {
    let prompt = body["messages"][0]["content"].as_str().unwrap_or_default();
    let answer = if prompt.contains("first fixture") {
        "The answer is (B)"
    } else {
        "The answer is (A)"
    };
    let body = format!(
        "data: {{\"object\":\"chat.completion.chunk\",\"choices\":[{{\"delta\":{{\"content\":{answer:?}}},\"finish_reason\":null}}]}}\n\n\
         data: {{\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":4}}}}\n\n\
         data: [DONE]\n\n"
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

async fn spawn_accuracy_mock() -> String {
    let app = Router::new().route("/v1/chat/completions", post(accuracy_chat));
    spawn_mock_app(app).await
}

async fn accuracy_chat_with_failure(Json(body): Json<Value>) -> Response {
    let prompt = body["messages"][0]["content"].as_str().unwrap_or_default();
    if prompt.contains("second fixture") {
        return (StatusCode::BAD_GATEWAY, "fixture upstream failure").into_response();
    }
    accuracy_chat(Json(body)).await.into_response()
}

async fn spawn_accuracy_failure_mock() -> String {
    let app = Router::new().route("/v1/chat/completions", post(accuracy_chat_with_failure));
    spawn_mock_app(app).await
}

async fn spawn_mock_app(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{address}")
}

async fn dispatch_fixture(
    evaluator: &mut FixtureEvaluator,
) -> (
    AccuracyDataset,
    Rc<AccuracyRecordProcessor>,
    ScheduledRunReport,
) {
    let base_url = spawn_accuracy_mock().await;
    dispatch_fixture_at(evaluator, base_url).await
}

async fn dispatch_fixture_at(
    evaluator: &mut FixtureEvaluator,
    base_url: String,
) -> (
    AccuracyDataset,
    Rc<AccuracyRecordProcessor>,
    ScheduledRunReport,
) {
    let (load, problems) =
        load_evaluator_problems(evaluator, "mmlu-pro", &EvaluatorLoadConfig::default())
            .await
            .unwrap();
    assert_eq!(load, loaded());
    let tokenizer = TiktokenTokenizer::builtin();
    let dataset =
        AccuracyDataset::from_evaluator_problems("fixture-model", problems, &tokenizer).unwrap();
    assert_eq!(
        dataset.dataset().metadata().conversations[0].turns[0].input_tokens,
        Some(tokenizer.count("first fixture").unwrap() as u64)
    );
    let processor = Rc::new(dataset.record_processor());
    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let table = Rc::new(table);
    let reference = aiperf_core::model::exchange::credit::PreparedEndpointReference {
        key,
        endpoint_id: endpoint_id.clone(),
    };
    let resolver: Rc<dyn PreparedTurnEndpointResolver> =
        Rc::new(PreparedEndpointTableResolver::single(table.clone(), reference).unwrap());
    let resident = prepare_resident_dataset(
        dataset.dataset().as_ref().clone(),
        resolver.as_ref(),
        "fixture-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let source: Box<dyn ConversationSource> = Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            "fixture-model",
            16,
            resolver,
        )
        .unwrap(),
    );
    let processors: Vec<Rc<dyn TurnRecordProcessor>> = vec![processor.clone()];
    let scheduled = run_single_turn_dataset_online(
        base_url,
        "fixture-model".to_string(),
        source,
        2,
        false,
        processors,
        table,
    )
    .await
    .unwrap();
    (dataset, processor, scheduled)
}

#[tokio::test]
async fn rust_dispatches_and_external_evaluator_grades_in_batch() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let mut evaluator = evaluator(false);
            let (dataset, processor, mut scheduled) = dispatch_fixture(&mut evaluator).await;
            // ConfiguredDispatcher measures on its report owner, not a
            // scheduler-side collector. Assert the actual native rows.
            assert_eq!(
                scheduled
                    .native_metrics
                    .finite_value(MetricTagId::RequestCount),
                Some(2.0)
            );
            scheduled
                .native_metrics
                .insert_finite(MetricTagId::TotalGpuEnergy, 3_600_000.0);
            let report = grade_and_finalize_accuracy_report(
                "fixture-model",
                scheduled,
                &dataset,
                processor.as_ref(),
                &mut evaluator,
                &loaded(),
            )
            .await
            .unwrap();
            assert_eq!(report.accuracy.summary.overall.n, 2);
            assert_eq!(report.accuracy.summary.overall.correct_count, 1);
            assert_eq!(report.accuracy.summary.overall.accuracy, Some(0.5));
            assert_eq!(report.accuracy.correct_answers_per_kwh, Some(1.0));
            assert_eq!(evaluator.responses.len(), 2);
            assert!(report.failures.is_empty());
            let native = serde_json::to_value(&report.native_report).unwrap();
            assert_eq!(native["evaluator"]["worker_version"], "fixture-worker");
            assert_eq!(native["accuracy"]["correct_answers_per_kwh"], 1.0);
            assert_eq!(
                native["evaluator"]["dataset"]["revision"],
                "fixture-revision"
            );
            assert!(
                native["accuracy_records"][0]["result"]
                    .get("ground_truth")
                    .is_none()
            );
        })
        .await;
}

#[tokio::test]
async fn evaluator_failure_is_infrastructure_error_not_wrong_answer() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let mut evaluator = evaluator(true);
            let (dataset, processor, scheduled) = dispatch_fixture(&mut evaluator).await;
            let error = grade_and_finalize_accuracy_report(
                "fixture-model",
                scheduled,
                &dataset,
                processor.as_ref(),
                &mut evaluator,
                &loaded(),
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("grade_batch failed"));
        })
        .await;
}

#[tokio::test]
async fn evaluator_scores_failed_transport_text_instead_of_rust() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let mut evaluator = evaluator(false);
            let base_url = spawn_accuracy_failure_mock().await;
            let (dataset, processor, scheduled) =
                dispatch_fixture_at(&mut evaluator, base_url).await;
            let report = grade_and_finalize_accuracy_report(
                "fixture-model",
                scheduled,
                &dataset,
                processor.as_ref(),
                &mut evaluator,
                &loaded(),
            )
            .await
            .unwrap();
            assert_eq!(evaluator.responses.len(), 2);
            assert_eq!(report.failures.len(), 1);
            assert_eq!(report.records.len(), 2);
            assert_eq!(
                report.records[1].result.reasoning.as_deref(),
                Some("fixture canonical grade")
            );
            assert!(!report.records[1].result.correct);
        })
        .await;
}

/// ai-dynamo/aiperf#1204: when the dispatched prefix covers only
/// some of the composed dataset's tasks (a small request count against a
/// category-blocked benchmark such as MMLU-Pro), the report must still list
/// every task the benchmark loaded — the undispatched ones as explicit
/// zero-count rows — instead of silently dropping them.
#[tokio::test]
async fn zero_dispatched_tasks_remain_visible_in_the_report() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let mut evaluator = evaluator(false);
            evaluator
                .problems
                .push(problem_task("opaque-3", "third fixture", "physics"));
            evaluator.loaded.problem_count = 3;
            let (load, problems) = load_evaluator_problems(
                &mut evaluator,
                "mmlu-pro",
                &EvaluatorLoadConfig::default(),
            )
            .await
            .unwrap();
            assert_eq!(problems.len(), 3);
            let tokenizer = TiktokenTokenizer::builtin();
            // The dispatched run sees only the sequential prefix (the two
            // math problems); the graded dataset retains the full pool.
            let dispatch_dataset = AccuracyDataset::from_evaluator_problems(
                "fixture-model",
                problems[..2].to_vec(),
                &tokenizer,
            )
            .unwrap();
            let full_dataset =
                AccuracyDataset::from_evaluator_problems("fixture-model", problems, &tokenizer)
                    .unwrap();
            let processor = Rc::new(dispatch_dataset.record_processor());
            let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
            let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &endpoint_id,
                    aiperf_core::endpoints::RawEndpointConfig {
                        streaming: true,
                        use_server_token_count: true,
                        ..aiperf_core::endpoints::RawEndpointConfig::default()
                    },
                )
                .unwrap();
            let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
            let key = table.push(endpoint).unwrap();
            let table = Rc::new(table);
            let reference = aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key,
                endpoint_id: endpoint_id.clone(),
            };
            let resolver: Rc<dyn PreparedTurnEndpointResolver> =
                Rc::new(PreparedEndpointTableResolver::single(table.clone(), reference).unwrap());
            let resident = prepare_resident_dataset(
                dispatch_dataset.dataset().as_ref().clone(),
                resolver.as_ref(),
                "fixture-model",
                &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
            )
            .unwrap();
            let source: Box<dyn ConversationSource> = Box::new(
                NativeDatasetConversationSource::sequential_with_prepared_resolver(
                    aiperf_workloads::dataset::ResidentDatasetView::full(resident),
                    "fixture-model",
                    16,
                    resolver,
                )
                .unwrap(),
            );
            let base_url = spawn_accuracy_mock().await;
            let processors: Vec<Rc<dyn TurnRecordProcessor>> = vec![processor.clone()];
            let scheduled = run_single_turn_dataset_online(
                base_url,
                "fixture-model".to_string(),
                source,
                2,
                false,
                processors,
                table,
            )
            .await
            .unwrap();
            let report = grade_and_finalize_accuracy_report(
                "fixture-model",
                scheduled,
                &full_dataset,
                processor.as_ref(),
                &mut evaluator,
                &load,
            )
            .await
            .unwrap();
            assert_eq!(report.accuracy.summary.overall.n, 2);
            assert_eq!(report.accuracy.summary.overall.correct_count, 1);
            let per_task = &report.accuracy.summary.per_task;
            assert_eq!(
                per_task.keys().map(TaskId::as_str).collect::<Vec<_>>(),
                ["math", "physics"],
                "every loaded task stays visible, dispatched or not"
            );
            assert_eq!(per_task[&TaskId::new("math")].n, 2);
            let physics = &per_task[&TaskId::new("physics")];
            assert_eq!(physics.n, 0);
            assert_eq!(physics.correct_count, 0);
            assert_eq!(physics.unparsed_count, 0);
            assert_eq!(physics.accuracy, None);
            assert_eq!(physics.unparsed_rate, None);
            // The zero row must not leak into the overall rollup or the
            // per-record surface.
            assert_eq!(report.records.len(), 2);
            assert!(
                report
                    .records
                    .iter()
                    .all(|record| record.task.as_str() == "math")
            );
        })
        .await;
}
