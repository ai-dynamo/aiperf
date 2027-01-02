// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared request and agent-identity contracts.
//!
//! These mirror the reference agent load generator's contracts because their
//! serialized form reaches byte-exact surfaces (`trees.jsonl` rows and the
//! `x-codex-turn-metadata` header value). Field names and their order are part
//! of the parity contract, not an internal choice.

use serde::{Deserialize, Serialize};

/// The agent identity a planned request carries.
///
/// `compaction` is a free-form JSON object because its key order is compared
/// byte-exactly inside `trees.jsonl`; the planner builds it with sorted keys,
/// as the oracle serializes it.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct AgentContext {
    /// The planned session this request belongs to.
    pub session_id: String,
    /// The spawning session, for a subagent request.
    #[serde(default)]
    pub parent_session_id: Option<String>,
    /// Compaction metadata for a compaction attempt.
    #[serde(default)]
    pub compaction: Option<serde_json::Value>,
    /// What triggered this request, for example a new user prompt.
    #[serde(default)]
    pub input_trigger: Option<String>,
}

/// One planned model request.
#[derive(Debug, Clone, Serialize)]
pub struct TraceRequest {
    /// The request's ordinal within its tree.
    pub ordinal: usize,
    /// The oracle's stable request identity, `generated-{seed:016x}-t{tree}-n{node}`.
    pub source_request_id: String,
    /// Planned input length in tokens.
    pub input_tokens: usize,
    /// Planned output budget in tokens.
    pub output_tokens: u32,
    /// The block size the input hashes are quantized to.
    pub trace_block_size: usize,
    /// One label per input block, in order.
    pub input_sequence_hashes: Vec<u64>,
    /// The agent identity, when the request belongs to a session.
    pub agent_context: Option<AgentContext>,
}

/// A five-number summary of a sample.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Percentiles {
    /// Smallest sample.
    pub min: f64,
    /// Median.
    pub p50: f64,
    /// 95th percentile.
    pub p95: f64,
    /// 99th percentile.
    pub p99: f64,
    /// Largest sample.
    pub max: f64,
}

/// Summarizes `values` with the oracle's nearest-rank percentile rule.
///
/// The rule is the oracle's, not a statistical convention: the rank is
/// `ceil(n * q)` and the sample is `values[rank - 1]`, so the summary is
/// byte-comparable with the oracle's.
#[must_use]
pub fn percentiles(mut values: Vec<f64>) -> Percentiles {
    if values.is_empty() {
        return Percentiles::default();
    }
    values.sort_by(f64::total_cmp);
    let max = values.last().copied().unwrap_or_default();
    Percentiles {
        min: values[0],
        p50: nearest_rank(&values, 0.50),
        p95: nearest_rank(&values, 0.95),
        p99: nearest_rank(&values, 0.99),
        max,
    }
}

/// The oracle's nearest-rank sample of ascending, non-empty `sorted`: rank
/// `ceil(n * quantile)`, clamped to `1..=n`, read at `rank - 1`.
pub(crate) fn nearest_rank(sorted: &[f64], quantile: f64) -> f64 {
    let rank = (sorted.len() as f64 * quantile).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[index]
}
