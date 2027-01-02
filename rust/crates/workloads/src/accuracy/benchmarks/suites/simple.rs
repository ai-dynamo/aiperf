// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-shot lighteval-style benchmark ports with bare user prompts.
//!
//! Ported from inherited AIPerf's accuracy benchmarks:
//! the aime24, aime25, math_500, and gsm8k benchmarks.

use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use serde_json::json;

use super::common::{
    finish_selection, generation, item_id, metadata, optional_string, problem, required_string,
    scalar_string,
};
use crate::accuracy::benchmarks::{
    AccuracyBenchmark, AccuracyError, BenchmarkConfig, BenchmarkProblem, DatasetSource,
    DatasetSplit,
};

const REASONING_MAX_TOKENS: usize = 32_768;

/// Lighteval-aligned AIME 2024 (`HuggingFaceH4/aime_2024`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Aime24Benchmark;

/// Lighteval-aligned AIME 2025 (`yentinglin/aime_2025`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Aime25Benchmark;

/// Lighteval-aligned MATH-500 (`HuggingFaceH4/MATH-500`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Math500Benchmark;

/// Lighteval-aligned GSM8K (`openai/gsm8k`, subset `main`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Gsm8kBenchmark;

fn load_aime_year(
    benchmark: &str,
    task: &str,
    source: &dyn DatasetSource,
    config: &BenchmarkConfig,
) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
    let rows = source.load_rows(DatasetSplit::Train)?;
    let mut problems = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let prompt = required_string(row, "problem", index)?;
        let ground_truth = scalar_string(row, "answer", index)?;
        problems.push(problem(
            benchmark,
            item_id(row, index, &["id", "problem_id"]),
            task,
            prompt.clone(),
            vec![OpenAiChatMessage::user(prompt)],
            ground_truth,
            generation(
                config.max_tokens.unwrap_or(REASONING_MAX_TOKENS),
                Vec::new(),
            ),
            metadata([("generation_size", json!(REASONING_MAX_TOKENS))]),
        ));
    }
    finish_selection(benchmark, config, problems)
}

impl AccuracyBenchmark for Aime24Benchmark {
    fn name(&self) -> &'static str {
        "aime24"
    }

    fn load_problems(
        &self,
        source: &dyn DatasetSource,
        config: &BenchmarkConfig,
    ) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
        load_aime_year(self.name(), "aime24", source, config)
    }
}

impl AccuracyBenchmark for Aime25Benchmark {
    fn name(&self) -> &'static str {
        "aime25"
    }

    fn load_problems(
        &self,
        source: &dyn DatasetSource,
        config: &BenchmarkConfig,
    ) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
        load_aime_year(self.name(), "aime25", source, config)
    }
}

impl AccuracyBenchmark for Math500Benchmark {
    fn name(&self) -> &'static str {
        "math-500"
    }

    fn load_problems(
        &self,
        source: &dyn DatasetSource,
        config: &BenchmarkConfig,
    ) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
        let rows = source.load_rows(DatasetSplit::Test)?;
        let mut problems = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let prompt = required_string(row, "problem", index)?;
            let solution = optional_string(row, "solution");
            let subject = optional_string(row, "subject");
            let task = if subject.is_empty() {
                "math_500".to_string()
            } else {
                subject
            };
            problems.push(problem(
                self.name(),
                item_id(row, index, &["unique_id", "id", "problem_id"]),
                // Match the canonical Python loader, which uses the RAW subject
                // (or "math_500" when absent) as the task — not a normalized form.
                task,
                prompt.clone(),
                vec![OpenAiChatMessage::user(prompt)],
                solution,
                generation(
                    config.max_tokens.unwrap_or(REASONING_MAX_TOKENS),
                    Vec::new(),
                ),
                metadata([
                    ("subject", row.get("subject").cloned().unwrap_or(json!(""))),
                    ("level", row.get("level").cloned().unwrap_or_default()),
                    ("generation_size", json!(REASONING_MAX_TOKENS)),
                ]),
            ));
        }
        finish_selection(self.name(), config, problems)
    }
}

impl AccuracyBenchmark for Gsm8kBenchmark {
    fn name(&self) -> &'static str {
        "gsm8k"
    }

    fn load_problems(
        &self,
        source: &dyn DatasetSource,
        config: &BenchmarkConfig,
    ) -> Result<Vec<BenchmarkProblem>, AccuracyError> {
        let rows = source.load_rows(DatasetSplit::Test)?;
        let mut problems = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let question = required_string(row, "question", index)?;
            let prompt = format!("Question: {question}\nAnswer:");
            problems.push(problem(
                self.name(),
                item_id(row, index, &["id", "question_id"]),
                "gsm8k",
                prompt.clone(),
                vec![OpenAiChatMessage::user(prompt)],
                required_string(row, "answer", index)?,
                generation(
                    config.max_tokens.unwrap_or(256),
                    // No stop sequences. The Python oracle (pinned 62510dc2b)
                    // cites lighteval's `gsm8k_leaderboard`
                    // `stop_sequence` only in its module docstring and never
                    // puts one on the wire — the gsm8k benchmark sets only
                    // `metadata["generation_size"]`, and the oracle loader
                    // emits `stop` solely from that metadata. The native wire
                    // matches the oracle: stop-less, so server-side length
                    // governs truncation.
                    Vec::new(),
                ),
                metadata([("generation_size", json!(256))]),
            ));
        }
        finish_selection(self.name(), config, problems)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::accuracy::benchmarks::{
        AccuracyBenchmark, BenchmarkConfig, Gsm8kBenchmark, InMemoryDatasetSource,
    };

    fn gsm8k_row(question: &str, answer: &str) -> serde_json::Value {
        json!({"question": question, "answer": answer})
    }

    /// The gsm8k problem carries no stop sequences, matching the Python
    /// oracle's wire: the gsm8k benchmark never sets
    /// `metadata["stop_sequence"]`, so the oracle loader sends no `stop`
    /// (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn gsm8k_problem_carries_no_stop_sequences() {
        let source = InMemoryDatasetSource::new(
            Vec::new(),
            vec![gsm8k_row("What is 2+2?", "Simple math.\n#### 4")],
        );
        let problems = Gsm8kBenchmark
            .load_problems(
                &source,
                &BenchmarkConfig {
                    tasks: Vec::new(),
                    n_shots: 0,
                    enable_cot: false,
                    max_problems: None,
                    max_tokens: None,
                },
            )
            .unwrap();
        assert_eq!(problems.len(), 1);
        let problem = &problems[0];
        assert!(
            problem.generation.stop.is_empty(),
            "gsm8k sends no stop sequences (oracle parity)"
        );
        assert_eq!(problem.generation.max_tokens, 256);
        assert_eq!(problem.metadata["generation_size"], json!(256));
        assert_eq!(problem.prompt, "Question: What is 2+2?\nAnswer:");
    }
}
