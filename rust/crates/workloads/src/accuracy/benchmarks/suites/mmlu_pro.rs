// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MMLU-Pro benchmark loader and official CoT prompt construction.
//!
//! Source parity references:
//! - official `TIGER-AI-Lab/MMLU-Pro`: `preprocess`,
//!   `format_cot_example`, and `generate_cot_prompt`;
//! - official `cot_prompt_lib/initial_prompt.txt` for the instruction;
//! - inherited AIPerf for the
//!   transport-neutral `BenchmarkProblem`/preformatted-message shape.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::report::accuracy_output::{CorrelationId, TaskId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::accuracy::benchmarks::{
    AccuracyBenchmark, AccuracyError, BenchmarkConfig, BenchmarkProblem, DatasetSource,
    DatasetSplit, GenerationConfig,
};

/// Official local evaluator generation cap.
pub const MMLU_PRO_DEFAULT_MAX_TOKENS: usize = 4_000;
const CHOICES: &[u8] = b"ABCDEFGHIJ";

/// The 14 official MMLU-Pro categories.
pub const MMLU_PRO_CATEGORIES: &[&str] = &[
    "biology",
    "business",
    "chemistry",
    "computer science",
    "economics",
    "engineering",
    "health",
    "history",
    "law",
    "math",
    "other",
    "philosophy",
    "physics",
    "psychology",
];

/// One row in the official MMLU-Pro dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmluProQuestion {
    /// Stable dataset id.
    pub question_id: u64,
    /// Question text.
    pub question: String,
    /// Up to ten answer choices; official preprocessing removes `N/A` sentinels.
    pub options: Vec<String>,
    /// Correct letter.
    pub answer: String,
    /// Correct option index.
    pub answer_index: usize,
    /// Reference chain-of-thought used only for validation/few-shot examples.
    pub cot_content: String,
    /// One of the 14 categories.
    pub category: String,
    /// Original dataset/source label.
    pub src: String,
}

/// Native MMLU-Pro benchmark implementation.
#[derive(Debug, Clone, Copy, Default)]
pub struct MmluProBenchmark;

impl AccuracyBenchmark for MmluProBenchmark {
    fn name(&self) -> &'static str {
        "mmlu-pro"
    }

    fn load_problems(
        &self,
        source: &dyn DatasetSource,
        config: &BenchmarkConfig,
    ) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
        let validation = parse_questions(source.load_rows(DatasetSplit::Validation)?)?;
        let test = parse_questions(source.load_rows(DatasetSplit::Test)?)?;
        let selected = resolve_tasks(&config.tasks)?;

        let mut validation_by_category = BTreeMap::<String, Vec<MmluProQuestion>>::new();
        for question in validation {
            validation_by_category
                .entry(normalize_task(&question.category))
                .or_default()
                .push(question);
        }

        let mut problems = Vec::new();
        for question in test {
            let category = normalize_task(&question.category);
            if !selected.contains(&category) {
                continue;
            }
            let shots = validation_by_category
                .get(&category)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let prompt = format_prompt(
                &question,
                &shots[..shots.len().min(config.n_shots)],
                config.enable_cot,
            );
            // Python tasks each row as the RAW category (row["category"]), not a
            // normalized/prefixed form.
            let task = question.category.clone();
            let id = format!("mmlu-pro:{}", question.question_id);
            let mut metadata = BTreeMap::new();
            metadata.insert("question_id".to_string(), json!(question.question_id));
            metadata.insert("category".to_string(), json!(category));
            metadata.insert("source".to_string(), json!(question.src));
            metadata.insert("answer_index".to_string(), json!(question.answer_index));
            metadata.insert("option_count".to_string(), json!(question.options.len()));
            problems.push(BenchmarkProblem {
                correlation_id: CorrelationId::new(id.clone()),
                id,
                task: TaskId::new(task),
                prompt: prompt.clone(),
                messages: vec![OpenAiChatMessage::user(prompt)],
                ground_truth: question.answer,
                generation: GenerationConfig {
                    max_tokens: config.max_tokens.unwrap_or(MMLU_PRO_DEFAULT_MAX_TOKENS),
                    // No sampling pins: the oracle's accuracy wire omits them.
                    temperature: None,
                    top_p: None,
                    stop: Vec::new(),
                },
                metadata,
            });
            if config
                .max_problems
                .is_some_and(|limit| problems.len() >= limit)
            {
                break;
            }
        }
        if problems.is_empty() {
            return Err(AccuracyError::EmptySelection(format!(
                "benchmark=mmlu-pro tasks={:?}",
                config.tasks
            )));
        }
        Ok(problems)
    }
}

fn parse_questions(rows: Vec<Value>) -> Result<Vec<MmluProQuestion>, AccuracyError> {
    rows.into_iter()
        .map(|row| {
            let question_id = row.get("question_id").and_then(Value::as_u64);
            let mut question = serde_json::from_value::<MmluProQuestion>(row).map_err(|error| {
                AccuracyError::InvalidRow {
                    question_id,
                    message: error.to_string(),
                }
            })?;
            question.options.retain(|option| option != "N/A");
            validate_question(&question)?;
            Ok(question)
        })
        .collect()
}

fn validate_question(question: &MmluProQuestion) -> Result<(), AccuracyError> {
    let invalid = |message: String| AccuracyError::InvalidRow {
        question_id: Some(question.question_id),
        message,
    };
    if question.question.trim().is_empty() {
        return Err(invalid("question is empty".to_string()));
    }
    if question.options.len() < 2 || question.options.len() > CHOICES.len() {
        return Err(invalid(format!(
            "expected 2..=10 non-N/A options, found {}",
            question.options.len()
        )));
    }
    if question
        .options
        .iter()
        .any(|option| option.trim().is_empty())
    {
        return Err(invalid("an option is empty".to_string()));
    }
    if question.answer_index >= question.options.len() {
        return Err(invalid(format!(
            "answer_index {} is outside {} options",
            question.answer_index,
            question.options.len()
        )));
    }
    let expected = char::from(CHOICES[question.answer_index]).to_string();
    if question.answer != expected {
        return Err(invalid(format!(
            "answer {:?} disagrees with answer_index {} ({expected})",
            question.answer, question.answer_index
        )));
    }
    let category = normalize_task(&question.category);
    if !MMLU_PRO_CATEGORIES.contains(&category.as_str()) {
        return Err(invalid(format!("unknown category {:?}", question.category)));
    }
    Ok(())
}

fn resolve_tasks(tasks: &[String]) -> Result<BTreeSet<String>, AccuracyError> {
    if tasks.is_empty() || tasks.iter().any(|task| task.eq_ignore_ascii_case("all")) {
        return Ok(MMLU_PRO_CATEGORIES
            .iter()
            .map(|category| (*category).to_string())
            .collect());
    }
    let mut selected = BTreeSet::new();
    for task in tasks {
        let task = normalize_task(task);
        if !MMLU_PRO_CATEGORIES.contains(&task.as_str()) {
            return Err(AccuracyError::UnknownTask {
                task,
                available: MMLU_PRO_CATEGORIES
                    .iter()
                    .map(|value| (*value).to_string())
                    .collect(),
            });
        }
        selected.insert(task);
    }
    Ok(selected)
}

fn normalize_task(task: &str) -> String {
    task.trim()
        .to_ascii_lowercase()
        .replace(['_', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Renders the MMLU-Pro flat prompt byte-for-byte with the Python AIPerf
/// loader's `_build_prompt`, NOT the TIGER-Lab
/// `initial_prompt.txt` shape. The instruction uses the RAW category.
fn format_prompt(
    question: &MmluProQuestion,
    few_shots: &[MmluProQuestion],
    enable_cot: bool,
) -> String {
    let category = &question.category;
    let mut prompt = if enable_cot {
        format!(
            "The following are multiple choice questions (with answers) about \
             {category}. Think step by step and then output the answer in the \
             format of \"The answer is (X)\" at the end.\n\n"
        )
    } else {
        format!("The following are multiple choice questions (with answers) about {category}.\n\n")
    };
    for example in few_shots {
        // CoT few-shots carry the reference reasoning; non-CoT few-shots show
        // only the bare gold letter.
        let answer = if enable_cot {
            example.cot_content.clone()
        } else {
            example.answer.clone()
        };
        prompt.push_str(&format_example(
            &example.question,
            &example.options,
            &answer,
        ));
    }
    if enable_cot {
        prompt.push_str(&format_example(&question.question, &question.options, ""));
    } else {
        // Bare `Answer:` trailer with no CoT primer.
        prompt.push_str(&format!("Question: {}\nOptions: ", question.question));
        for (index, option) in question.options.iter().enumerate() {
            prompt.push_str(&format!("{}. {}\n", char::from(CHOICES[index]), option));
        }
        prompt.push_str("Answer: \n\n");
    }
    prompt
}

/// Ports `_format_example`: empty cot_content becomes the
/// step-by-step primer, an `"A: "` prefix is stripped, and options render as
/// `Question: <q>\nOptions: A. <opt>\n...\nAnswer: <cot>\n\n`.
fn format_example(question_text: &str, options: &[String], cot_content: &str) -> String {
    let cot = if cot_content.is_empty() {
        "Let's think step by step.".to_string()
    } else if let Some(stripped) = cot_content.strip_prefix("A: ") {
        stripped.to_string()
    } else {
        cot_content.to_string()
    };
    let mut example = format!("Question: {question_text}\nOptions: ");
    for (index, option) in options.iter().enumerate() {
        example.push_str(&format!("{}. {}\n", char::from(CHOICES[index]), option));
    }
    example.push_str(&format!("Answer: {cot}\n\n"));
    example
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::accuracy::benchmarks::{
        AccuracyBenchmark, BenchmarkConfig, InMemoryDatasetSource, MmluProBenchmark,
    };

    fn row(id: u64, category: &str, answer_index: usize, cot: &str) -> serde_json::Value {
        json!({
            "question_id": id,
            "question": format!("Question {id}?"),
            "options": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"],
            "answer": char::from(b'A' + answer_index as u8).to_string(),
            "answer_index": answer_index,
            "cot_content": cot,
            "category": category,
            "src": "fixture"
        })
    }

    #[test]
    fn builds_official_five_shot_cot_prompt_and_typed_problem() {
        let validation = (0..5)
            .map(|index| {
                row(
                    index,
                    "computer science",
                    index as usize,
                    &format!(
                        "A: Let's think step by step. rationale {index}. The answer is ({})",
                        char::from(b'A' + index as u8)
                    ),
                )
            })
            .collect();
        let source = InMemoryDatasetSource::new(
            validation,
            vec![row(99, "computer_science", 9, "unused test rationale")],
        );
        let problems = MmluProBenchmark
            .load_problems(
                &source,
                &BenchmarkConfig {
                    tasks: vec!["computer_science".to_string()],
                    n_shots: 5,
                    enable_cot: true,
                    max_problems: None,
                    max_tokens: None,
                },
            )
            .unwrap();
        assert_eq!(problems.len(), 1);
        let problem = &problems[0];
        assert_eq!(problem.id, "mmlu-pro:99");
        assert_eq!(problem.correlation_id.as_str(), "mmlu-pro:99");
        assert_eq!(problem.task.as_str(), "computer_science");
        assert_eq!(problem.ground_truth, "J");
        assert_eq!(problem.generation.max_tokens, 4_000);
        assert!(problem.generation.stop.is_empty());
        let prompt = &problem.messages[0].content;
        // origin/main gold format: RAW category, "output the answer in the
        // format of ..." instruction, and "Question: ...Options: " spacing.
        assert!(prompt.starts_with(
            "The following are multiple choice questions (with answers) about \
             computer_science. Think step by step and then output the answer in \
             the format of \"The answer is (X)\" at the end.\n\n"
        ));
        assert_eq!(prompt.matches("Question: ").count(), 6);
        // The scored (test) question renders with an empty cot -> primer.
        assert!(prompt.ends_with("Answer: Let's think step by step.\n\n"));
        assert!(!prompt.contains("A: Let's think step by step."));
    }

    #[test]
    fn removes_na_sentinels_and_rejects_answer_index_disagreement() {
        let mut valid = row(1, "math", 1, "A: rationale");
        valid["options"] = json!(["one", "two", "N/A"]);
        let source = InMemoryDatasetSource::new(vec![], vec![valid]);
        let problems = MmluProBenchmark
            .load_problems(
                &source,
                &BenchmarkConfig {
                    tasks: vec![],
                    n_shots: 0,
                    enable_cot: false,
                    max_problems: None,
                    max_tokens: Some(7),
                },
            )
            .unwrap();
        assert_eq!(problems[0].metadata["option_count"], json!(2));
        assert_eq!(problems[0].generation.max_tokens, 7);

        let bad = row(2, "math", 1, "x");
        let mut bad = bad;
        bad["answer"] = json!("A");
        let source = InMemoryDatasetSource::new(vec![], vec![bad]);
        let error = MmluProBenchmark
            .load_problems(
                &source,
                &BenchmarkConfig {
                    tasks: vec![],
                    n_shots: 0,
                    enable_cot: false,
                    max_problems: None,
                    max_tokens: None,
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("disagrees with answer_index"));
    }
}
