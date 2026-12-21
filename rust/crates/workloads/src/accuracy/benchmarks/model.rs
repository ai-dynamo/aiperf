// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral accuracy benchmark models.

use std::collections::BTreeMap;

use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::report::accuracy_output::{CorrelationId, TaskId};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A benchmark dataset split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DatasetSplit {
    /// Training examples, used by benchmarks whose upstream evaluation split is train.
    Train,
    /// Development/few-shot examples.
    Dev,
    /// Few-shot/development examples.
    Validation,
    /// Scored examples.
    Test,
}

impl DatasetSplit {
    /// Stable split name used by files and remote dataset APIs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Dev => "dev",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

/// Generation settings required by an accuracy problem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationConfig {
    /// Maximum generated tokens.
    pub max_tokens: usize,
    /// Sampling temperature. `None` omits the field from the request payload
    /// so the server's default applies, matching the oracle's accuracy wire
    /// shape, which never sends it.
    pub temperature: Option<f64>,
    /// Top-p nucleus-sampling probability. `None` omits it like
    /// `temperature`.
    pub top_p: Option<f64>,
    /// Stop strings.
    pub stop: Vec<String>,
}

/// One fully materialized benchmark problem.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkProblem {
    /// Stable benchmark item id, used for logs and per-record export.
    pub id: String,
    /// Stable correlation id carried from workload construction through grading.
    pub correlation_id: CorrelationId,
    /// Task/category used for per-task rollups.
    pub task: TaskId,
    /// Flat prompt for completions endpoints and token accounting: the
    /// oracle `BenchmarkProblem.prompt`, with few-shot examples inline (for
    /// chat-style benchmarks like MMLU this is NOT recoverable from
    /// `messages`, which split few-shot pairs into separate turns).
    pub prompt: String,
    /// Preformatted chat messages placed on the wire.
    pub messages: Vec<OpenAiChatMessage>,
    /// Expected answer accepted by the grader.
    pub ground_truth: String,
    /// Generation settings for this problem.
    pub generation: GenerationConfig,
    /// Benchmark-specific metadata retained for per-record export.
    pub metadata: BTreeMap<String, Value>,
}
