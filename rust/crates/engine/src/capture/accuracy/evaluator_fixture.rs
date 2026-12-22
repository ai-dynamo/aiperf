// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original strict evaluator fixture shared by pure and native controls.

use aiperf_core::model::metrics::accuracy::GradingResult;
use aiperf_results::accuracy::{
    AccuracyEvaluator, EvaluatorDatasetIdentity, EvaluatorGenerationConfig, EvaluatorGrade,
    EvaluatorGradeBatch, EvaluatorGradeItem, EvaluatorIdentity, EvaluatorLoadConfig,
    EvaluatorLoadResult, EvaluatorMessage, EvaluatorProblem, EvaluatorProblemPage,
    EvaluatorWorkerError, ProblemId, grading_result,
};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::BTreeMap;
const GRADE_BATCH_SIZE: usize = 128;

pub fn identity() -> EvaluatorIdentity {
    EvaluatorIdentity {
        protocol: 1,
        worker_version: "fixture-worker".to_string(),
        python_version: "3.fixture".to_string(),
        python_executable: "/fixture/python".to_string(),
        packages: BTreeMap::from([("lighteval".to_string(), Some("fixture".to_string()))]),
        worker_source_sha256: "fixture-source".to_string(),
        dependency_lock_sha256: Some("fixture-lock".to_string()),
        container_digest: Some("sha256:fixture".to_string()),
        capabilities: vec!["grade_batch".to_string()],
    }
}

pub fn loaded() -> EvaluatorLoadResult {
    EvaluatorLoadResult {
        benchmark: "mmlu-pro".to_string(),
        problem_count: 2,
        dataset: EvaluatorDatasetIdentity {
            provider: "lighteval".to_string(),
            benchmark: None,
            repository: Some("TIGER-Lab/MMLU-Pro".to_string()),
            subset: Some("default".to_string()),
            revision: Some("fixture-revision".to_string()),
            evaluation_splits: vec!["test".to_string()],
            task_version: Some(1),
        },
        grader: "lighteval task metrics".to_string(),
    }
}

pub fn problem(id: &str, prompt: &str) -> EvaluatorProblem {
    problem_task(id, prompt, "math")
}

pub fn problem_task(id: &str, prompt: &str, task: &str) -> EvaluatorProblem {
    EvaluatorProblem {
        problem_id: ProblemId::new(id).unwrap(),
        task: task.to_string(),
        prompt: prompt.to_string(),
        messages: vec![EvaluatorMessage {
            role: "user".to_string(),
            content: Value::String(prompt.to_string()),
        }],
        generation: EvaluatorGenerationConfig {
            max_tokens: 16,
            temperature: Some(0.0),
            top_p: Some(1.0),
            stop: vec!["Question:".to_string()],
        },
    }
}

pub fn evaluator(fail_grading: bool) -> FixtureEvaluator {
    FixtureEvaluator {
        identity: identity(),
        loaded: loaded(),
        problems: vec![
            problem("opaque-1", "first fixture"),
            problem("opaque-2", "second fixture"),
        ],
        responses: Vec::new(),
        fail_grading,
        has_native_export: false,
        raises_all: false,
        omitted_export_batch: None,
        native_export: None,
        private_grade_fields: None,
        grading_result_override: None,
    }
}

pub struct FixtureEvaluator {
    pub identity: EvaluatorIdentity,
    pub loaded: EvaluatorLoadResult,
    pub problems: Vec<EvaluatorProblem>,
    pub responses: Vec<EvaluatorGradeItem>,
    pub fail_grading: bool,
    pub has_native_export: bool,
    pub raises_all: bool,
    pub omitted_export_batch: Option<usize>,
    pub native_export: Option<aiperf_results::accuracy::worker::NativeGradeExport>,
    pub private_grade_fields: Option<(String, String)>,
    /// Preserve a real grader result through both strict and full-export custody.
    pub grading_result_override: Option<GradingResult>,
}

#[async_trait(?Send)]
impl AccuracyEvaluator for FixtureEvaluator {
    fn supports_native_grade_export(&self) -> bool {
        self.has_native_export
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
        limit: usize,
    ) -> Result<EvaluatorProblemPage, EvaluatorWorkerError> {
        let end = offset.saturating_add(limit).min(self.problems.len());
        Ok(EvaluatorProblemPage {
            items: self.problems[offset..end].to_vec(),
            next_offset: end,
            done: end == self.problems.len(),
        })
    }

    async fn grade_batch(
        &mut self,
        items: &[EvaluatorGradeItem],
    ) -> Result<EvaluatorGradeBatch, EvaluatorWorkerError> {
        if self.fail_grading {
            return Err(EvaluatorWorkerError::Remote {
                kind: "FixtureFailure".to_string(),
                message: "grading failed".to_string(),
                retryable: false,
            });
        }
        let batch_index = self.responses.len() / GRADE_BATCH_SIZE;
        self.responses.extend_from_slice(items);
        let result = EvaluatorGradeBatch {
            items: items
                .iter()
                .map(|item| {
                    let expected = "(B)";
                    // Mirror the real evaluator: the graded task is the one
                    // the problem was loaded with, not a constant. A miss is
                    // a fixture bug and must fail loudly, not grade as math.
                    let task = self
                        .problems
                        .iter()
                        .find(|problem| problem.problem_id == item.problem_id)
                        .unwrap_or_else(|| {
                            panic!(
                                "fixture grade for unknown problem_id {:?}",
                                item.problem_id.as_str()
                            )
                        })
                        .task
                        .clone();
                    if let Some(result) = &self.grading_result_override {
                        return EvaluatorGrade {
                            problem_id: item.problem_id.clone(),
                            task,
                            correct: result.correct,
                            unparsed: result.unparsed,
                            confidence: result.confidence.expect("fixture grade confidence"),
                            reasoning: result.reasoning.clone().expect("fixture grade explanation"),
                            extracted_answer: result.extracted.clone(),
                        };
                    }
                    EvaluatorGrade {
                        problem_id: item.problem_id.clone(),
                        task,
                        correct: item.response.contains(expected),
                        unparsed: false,
                        confidence: if item.response.contains(expected) {
                            1.0
                        } else {
                            0.0
                        },
                        reasoning: self.private_grade_fields.as_ref().map_or_else(
                            || "fixture canonical grade".to_string(),
                            |(reasoning, _)| reasoning.clone(),
                        ),
                        extracted_answer: Some(self.private_grade_fields.as_ref().map_or_else(
                            || item.response.clone(),
                            |(_, extracted)| extracted.clone(),
                        )),
                    }
                })
                .collect(),
            raised: Vec::new(),
        };
        let result = if self.raises_all {
            EvaluatorGradeBatch {
                items: Vec::new(),
                raised: result
                    .items
                    .into_iter()
                    .enumerate()
                    .map(
                        |(index, grade)| aiperf_results::accuracy::EvaluatorGradeRaised {
                            index,
                            problem_id: grade.problem_id,
                            task: grade.task,
                            exception_type: "FixtureRaised".to_owned(),
                        },
                    )
                    .collect(),
            }
        } else {
            result
        };
        if self.has_native_export && self.omitted_export_batch != Some(batch_index) {
            self.native_export = Some(aiperf_results::accuracy::worker::NativeGradeExport {
                grader_name: "fixture",
                items: result
                    .items
                    .iter()
                    .map(|grade| {
                        let result = self.grading_result_override.clone().unwrap_or_else(|| {
                            let mut result = grading_result(grade.clone());
                            result.ground_truth = Some("(B)".to_owned());
                            result
                        });
                        aiperf_results::accuracy::worker::NativeGradeExportItem {
                            problem_id: grade.problem_id.clone(),
                            task: grade.task.clone(),
                            result,
                            grader_elapsed_ms: None,
                        }
                    })
                    .collect(),
            });
        }
        Ok(result)
    }

    fn take_native_grade_export(
        &mut self,
    ) -> Option<aiperf_results::accuracy::worker::NativeGradeExport> {
        self.native_export.take()
    }

    fn grader_engine_report(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::GraderEngineReportInfo> {
        self.has_native_export.then(|| {
            aiperf_core::model::report::report_output::GraderEngineReportInfo {
                engine: "native".to_owned(),
                python_pool: None,
                native: Some(
                    aiperf_core::model::report::report_output::NativeEngineIdentityInfo {
                        crate_version: "fixture".to_owned(),
                        disclosure:
                            aiperf_core::model::report::report_output::NATIVE_ENGINE_DISCLOSURE
                                .to_owned(),
                    },
                ),
                grader_routes: BTreeMap::new(),
            }
        })
    }

    async fn shutdown(&mut self) -> Result<(), EvaluatorWorkerError> {
        Ok(())
    }
}
