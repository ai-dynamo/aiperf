// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure accuracy analysis output types shared by exporter plugin crates.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Per-request correlation id.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CorrelationId(String);

impl CorrelationId {
    /// Builds a correlation id.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the id as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for CorrelationId {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for CorrelationId {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

/// Accuracy task id, for example `mmlu_pro.chemistry`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TaskId(String);

impl TaskId {
    /// Builds a task id.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the id as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TaskId {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for TaskId {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

/// Oracle-shaped per-record accuracy artifact, separate from the native report wire.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct AccuracyExportRecord {
    /// Authoritative run-global dispatch ordinal.
    pub session_num: u64,
    /// Conversation identity; absent values are omitted, not serialized as null.
    pub conversation_id: Option<String>,
    /// Actual request identity, independent of repeated dataset problem IDs.
    pub x_request_id: Option<String>,
    /// Executing worker attribution from finalized ingest.
    pub worker_id: String,
    /// Request phase; only profiling rows are emitted by the accuracy sink.
    pub benchmark_phase: String,
    /// Finalized request end as Unix-epoch nanoseconds, not grading time.
    pub timestamp_ns: i64,
    /// Resolved benchmark task.
    pub task: Option<String>,
    /// Resolved oracle plugin registry identifier.
    pub grader_name: String,
    /// The grading engine that produced this row (`python` or `native`).
    pub grader_engine: String,
    /// Per-item oracle grading wall time in milliseconds from the grade/v1
    /// wire. Present on `python`-engine rows; absent on
    /// `native` rows, which have no per-item oracle timing — the omission
    /// keeps native rows byte-identical to rows without the timing field.
    #[serde(default)]
    pub grader_elapsed_ms: Option<f64>,
    /// Grader correctness decision, unchanged by export channel fallback.
    pub passed: bool,
    /// Grader parsing/fallback flag.
    pub unparsed: bool,
    /// Finite confidence in the closed unit interval.
    pub confidence: f64,
    /// Grader-returned normalized gold; not a secrecy boundary.
    pub expected: String,
    /// Grader-returned extracted answer; empty strings remain empty.
    pub actual: String,
    /// Grader explanation, including any gold disclosed by that grader.
    pub explanation: String,
    /// Visible output with the oracle's reasoning-only export fallback.
    pub model_output: String,
    /// Independently preserved reasoning channel, including present empty text.
    pub model_thinking: Option<String>,
}

// Artifact JSON omits absent fields; positional binary custody must emit every slot.
impl serde::Serialize for AccuracyExportRecord {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(serde::ser::Error::custom(
                "invalid accuracy export confidence",
            ));
        }
        let human = serializer.is_human_readable();
        let omitted = usize::from(self.conversation_id.is_none())
            + usize::from(self.x_request_id.is_none())
            + usize::from(self.task.is_none())
            + usize::from(self.grader_elapsed_ms.is_none())
            + usize::from(self.model_thinking.is_none());
        let mut state = serializer.serialize_struct(
            "AccuracyExportRecord",
            if human { 18 - omitted } else { 18 },
        )?;
        state.serialize_field("session_num", &self.session_num)?;
        if !human || self.conversation_id.is_some() {
            state.serialize_field("conversation_id", &self.conversation_id)?;
        }
        if !human || self.x_request_id.is_some() {
            state.serialize_field("x_request_id", &self.x_request_id)?;
        }
        state.serialize_field("worker_id", &self.worker_id)?;
        state.serialize_field("benchmark_phase", &self.benchmark_phase)?;
        state.serialize_field("timestamp_ns", &self.timestamp_ns)?;
        if !human || self.task.is_some() {
            state.serialize_field("task", &self.task)?;
        }
        state.serialize_field("grader_name", &self.grader_name)?;
        state.serialize_field("grader_engine", &self.grader_engine)?;
        if !human || self.grader_elapsed_ms.is_some() {
            state.serialize_field("grader_elapsed_ms", &self.grader_elapsed_ms)?;
        }
        state.serialize_field("passed", &self.passed)?;
        state.serialize_field("unparsed", &self.unparsed)?;
        state.serialize_field("confidence", &self.confidence)?;
        state.serialize_field("expected", &self.expected)?;
        state.serialize_field("actual", &self.actual)?;
        state.serialize_field("explanation", &self.explanation)?;
        state.serialize_field("model_output", &self.model_output)?;
        if !human || self.model_thinking.is_some() {
            state.serialize_field("model_thinking", &self.model_thinking)?;
        }
        state.end()
    }
}

/// Wilson confidence interval for a binomial rate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceInterval {
    /// Lower bound.
    pub low: f64,
    /// Upper bound.
    pub high: f64,
}

/// The two-sided 95% normal critical value, `Φ⁻¹(1 − 0.05/2)`.
const Z_95: f64 = 1.959_963_984_540_054;

/// Wilson score interval for a binomial rate at two-sided 95%.
///
/// Unlike the Wald interval it stays inside `[0, 1]`. A zero `n` has no
/// interval and yields `{0.0, 0.0}`; a caller with a stricter eligibility rule
/// (for example requiring at least two trials) applies it itself.
#[must_use]
pub fn wilson_interval(successes: u64, n: u64) -> ConfidenceInterval {
    if n == 0 {
        return ConfidenceInterval {
            low: 0.0,
            high: 0.0,
        };
    }
    let n = n as f64;
    let phat = successes as f64 / n;
    let z_squared = Z_95 * Z_95;
    let denominator = 1.0 + z_squared / n;
    let center = phat + z_squared / (2.0 * n);
    let margin = Z_95 * ((phat * (1.0 - phat) + z_squared / (4.0 * n)) / n).sqrt();
    ConfidenceInterval {
        low: ((center - margin) / denominator).clamp(0.0, 1.0),
        high: ((center + margin) / denominator).clamp(0.0, 1.0),
    }
}

/// Rollup for one task or the overall population.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AccuracyRollup {
    /// Number of records in the rollup.
    pub n: usize,
    /// Number of correct records.
    pub correct_count: usize,
    /// Number of unparsed records.
    pub unparsed_count: usize,
    /// Correct fraction.
    pub accuracy: Option<f64>,
    /// Unparsed fraction.
    pub unparsed_rate: Option<f64>,
    /// Mean confidence over present confidence values.
    pub mean_confidence: Option<f64>,
    /// Wilson score interval for accuracy.
    pub ci: Option<ConfidenceInterval>,
}

/// Accuracy summary over an export context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccuracySummary {
    /// Overall rollup.
    pub overall: AccuracyRollup,
    /// Per-task rollups keyed by task id.
    pub per_task: BTreeMap<TaskId, AccuracyRollup>,
}

impl AccuracySummary {
    /// Number of summarized records.
    pub fn n(&self) -> usize {
        self.overall.n
    }

    /// Number of correct summarized records.
    pub fn correct_count(&self) -> usize {
        self.overall.correct_count
    }
}

/// Accuracy joined to throughput/goodput.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccuracyAtLoad {
    /// Overall accuracy for the same context.
    pub accuracy: Option<f64>,
    /// Goodput when present.
    pub goodput: Option<f64>,
    /// Request throughput when present.
    pub request_throughput: Option<f64>,
    /// Correct answers per second using goodput if available, otherwise request throughput.
    pub correct_answers_per_second: Option<f64>,
}

/// Accuracy analyzer output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccuracyAnalysis {
    /// Base accuracy summary.
    pub summary: AccuracySummary,
    /// Optional quality-at-load join.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accuracy_at_load: Option<AccuracyAtLoad>,
    /// Optional correct answers per kilowatt-hour.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correct_answers_per_kwh: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `wilson_interval` is the single owner of the interval, so its values are
    /// pinned here. The computation is deterministic IEEE 754 arithmetic, so the
    /// interior case is pinned exactly rather than within a tolerance.
    #[test]
    fn wilson_interval_pins_its_structural_values() {
        assert_eq!(
            wilson_interval(0, 0),
            ConfidenceInterval {
                low: 0.0,
                high: 0.0
            }
        );
        // No successes: the lower clamp holds exactly.
        assert_eq!(wilson_interval(0, 10).low, 0.0);
        // Every trial succeeded: rounding lands the upper bound one ulp short of
        // 1.0, so the clamp never fires. It stays inside [0, 1] regardless.
        let all_correct = wilson_interval(10, 10).high;
        assert!(
            all_correct <= 1.0 && all_correct > 1.0 - 1e-12,
            "{all_correct:?}"
        );

        // An interior rate stays strictly inside [0, 1] and brackets the point
        // estimate.
        let interval = wilson_interval(7, 10);
        assert!(interval.low < 0.7 && 0.7 < interval.high, "{interval:?}");
        assert_eq!(interval.low, 0.396_778_147_461_145_3, "{interval:?}");
        assert_eq!(interval.high, 0.892_208_732_593_698_8, "{interval:?}");
    }
}
