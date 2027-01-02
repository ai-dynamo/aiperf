// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native readers for flat Agentic Mooncake and Applied Compute agentic traces.
//!
//! These readers retain geometry and completion dependencies, not AISim types
//! or linear conversations. The graph input composition owns executable lowering.

use crate::dataset::loader::{DatasetSource, RowOrigin, jsonl_rows_releasing};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;

const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;

/// Default source-wide full-block token-expansion budget, before tail truncation.
/// Explicit dataset options may raise it for a trusted larger corpus.
pub const DEFAULT_MAX_EXPANDED_TOKENS: usize = 64 * 1024 * 1024;

/// One recorded request, before graph and prompt-program compilation.
#[derive(Debug, Clone)]
pub struct AgenticRequest {
    /// Authored request ID, or a deterministic expanded-turn ID.
    pub id: String,
    /// Authored session ID, or the format's deterministic session label.
    pub session: String,
    /// Complete cumulative input length, including prior assistant/tool tokens.
    pub input_tokens: usize,
    /// Output token budget, including a legal zero-token recorded response.
    pub output_tokens: usize,
    /// Ordered full-width cache-block labels; a partial tail is truncated later.
    pub hashes: Vec<u64>,
    /// Requests whose completion gates this request (AND fan-in).
    pub wait_for: Vec<String>,
    /// Think time after each prerequisite completes, in milliseconds.
    pub delay_ms: f64,
    /// Root release offset, in milliseconds. Dependent timestamps do not gate.
    pub not_before_ms: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MooncakeRow {
    request_id: String,
    session_id: String,
    input_length: usize,
    output_length: usize,
    hash_ids: Vec<u64>,
    timestamp: f64,
    #[serde(default)]
    wait_for: Vec<String>,
    #[serde(default)]
    tool_wait_ms: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AppliedRow {
    num_turns: usize,
    input_prompt_length: usize,
    assistant_response_length: Vec<usize>,
    tool_call_output_length: Vec<usize>,
    tool_call_latency: Vec<f64>,
    final_assistant_response_length: usize,
}

fn source_rows(source: &DatasetSource) -> Result<Vec<crate::dataset::loader::RawRow>> {
    // Hold the no-follow file handle while bounded-reading. Inline inputs follow
    // the same reader after their already-authored JSON text has been bounded.
    let owned;
    let source = match source {
        DatasetSource::Path(path) => {
            let bytes =
                aiperf_core::fsio::artifact_file::read_no_follow_bounded(path, MAX_SOURCE_BYTES)
                    .context("reading bounded agentic dataset")?;
            owned = DatasetSource::Bytes(bytes.into());
            &owned
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            ensure!(
                bytes.len() as u64 <= MAX_SOURCE_BYTES,
                "agentic dataset exceeds 64 MiB source limit"
            );
            source
        }
        DatasetSource::Inline(value) => {
            ensure!(
                serde_json::to_vec(value)?.len() as u64 <= MAX_SOURCE_BYTES,
                "agentic dataset exceeds 64 MiB source limit"
            );
            source
        }
        _ => anyhow::bail!("agentic dataset reader requires local or inline JSONL"),
    };
    Ok(jsonl_rows_releasing(source)?)
}

/// Load the flat JSONL Agentic Mooncake shape (not its header/versioned variant).
/// A source's block width is external to its rows and must be positive.
pub fn load_agentic_mooncake(
    source: &DatasetSource,
    block_size: usize,
    max_expanded_tokens: usize,
) -> Result<Vec<AgenticRequest>> {
    ensure!(
        block_size > 0 && max_expanded_tokens > 0,
        "agentic block_size and max_expanded_tokens must be positive"
    );
    let mut expanded_tokens = 0;
    let mut requests = Vec::new();
    for (index, row) in source_rows(source)?.into_iter().enumerate() {
        let row: MooncakeRow = serde_json::from_value(row.value).with_context(|| {
            format!(
                "agentic_mooncake record {}: unsupported or invalid flat row",
                index + 1
            )
        })?;
        ensure!(
            !row.request_id.is_empty() && !row.session_id.is_empty(),
            "agentic_mooncake record {}: request/session IDs must be nonempty",
            index + 1
        );
        ensure!(
            row.input_length > 0,
            "agentic_mooncake record {}: input_length must be positive",
            index + 1
        );
        ensure!(
            row.hash_ids.len() == row.input_length.div_ceil(block_size),
            "agentic_mooncake record {}: hash_ids must cover exactly ceil(input_length/block_size) blocks",
            index + 1
        );
        ensure!(
            row.wait_for.iter().all(|id| !id.is_empty()),
            "agentic_mooncake record {}: wait_for IDs must be nonempty",
            index + 1
        );
        check_expansion(
            row.input_length,
            row.output_length,
            block_size,
            max_expanded_tokens,
            &mut expanded_tokens,
        )
        .with_context(|| format!("agentic_mooncake record {}", index + 1))?;
        checked_ms(row.tool_wait_ms)
            .with_context(|| format!("agentic_mooncake record {} tool_wait_ms", index + 1))?;
        checked_ms(row.timestamp)
            .with_context(|| format!("agentic_mooncake record {} timestamp", index + 1))?;
        requests.push(AgenticRequest {
            id: row.request_id,
            session: row.session_id,
            input_tokens: row.input_length,
            output_tokens: row.output_length,
            hashes: row.hash_ids,
            not_before_ms: if row.wait_for.is_empty() {
                row.timestamp
            } else {
                0.0
            },
            wait_for: row.wait_for,
            delay_ms: row.tool_wait_ms,
        });
    }
    ensure!(
        !requests.is_empty(),
        "agentic_mooncake dataset contains no requests"
    );
    Ok(requests)
}

/// Expand each Applied Compute row into its assistant/tool turns and final call.
/// Latencies are seconds on input; graph-facing delays are milliseconds.
/// Generated block labels are source-wide unique and append-only per session.
pub fn load_applied_compute_agentic(
    source: &DatasetSource,
    block_size: usize,
    max_expanded_tokens: usize,
) -> Result<Vec<AgenticRequest>> {
    ensure!(
        block_size > 0 && max_expanded_tokens > 0,
        "agentic block_size and max_expanded_tokens must be positive"
    );
    let mut expanded_tokens = 0;
    let mut requests = Vec::new();
    let mut next_hash = 0_u64;
    for (index, raw) in source_rows(source)?.into_iter().enumerate() {
        let ordinal = match raw.origin {
            RowOrigin::FileLine { line, .. } => line,
            RowOrigin::Inline { index } => index + 1,
            _ => index + 1,
        };
        let row: AppliedRow = serde_json::from_value(raw.value).with_context(|| {
            format!("applied_compute_agentic record {ordinal}: unsupported or invalid row")
        })?;
        ensure!(
            row.input_prompt_length > 0,
            "applied_compute_agentic record {ordinal}: input_prompt_length must be positive"
        );
        ensure!(
            row.assistant_response_length.len() == row.num_turns
                && row.tool_call_output_length.len() == row.num_turns
                && row.tool_call_latency.len() == row.num_turns,
            "applied_compute_agentic record {ordinal}: arrays must each have num_turns entries"
        );
        let session = format!("applied_compute_agentic_session_{ordinal}");
        let mut input = row.input_prompt_length;
        let mut hashes = Vec::new();
        for turn in 0..=row.num_turns {
            let output = if turn < row.num_turns {
                row.assistant_response_length[turn]
            } else {
                row.final_assistant_response_length
            };
            check_expansion(
                input,
                output,
                block_size,
                max_expanded_tokens,
                &mut expanded_tokens,
            )
            .with_context(|| format!("applied_compute_agentic record {ordinal}, turn {turn}"))?;
            while hashes.len() < input.div_ceil(block_size) {
                hashes.push(next_hash);
                next_hash = next_hash
                    .checked_add(1)
                    .context("synthetic hash identity overflow")?;
            }
            let delay_ms = if turn == 0 {
                0.0
            } else {
                row.tool_call_latency[turn - 1] * 1000.0
            };
            checked_ms(delay_ms).with_context(|| {
                format!("applied_compute_agentic record {ordinal}, turn {turn} tool_call_latency")
            })?;
            requests.push(AgenticRequest {
                id: format!("{session}:turn:{turn}"),
                session: session.clone(),
                input_tokens: input,
                output_tokens: output,
                hashes: hashes.clone(),
                wait_for: if turn == 0 {
                    Vec::new()
                } else {
                    vec![format!("{session}:turn:{}", turn - 1)]
                },
                delay_ms,
                not_before_ms: 0.0,
            });
            if turn < row.num_turns {
                input = input
                    .checked_add(output)
                    .and_then(|n| n.checked_add(row.tool_call_output_length[turn]))
                    .context("applied_compute_agentic cumulative input length overflow")?;
            }
        }
    }
    ensure!(
        !requests.is_empty(),
        "applied_compute_agentic dataset contains no requests"
    );
    Ok(requests)
}

fn check_expansion(
    input: usize,
    output: usize,
    block_size: usize,
    limit: usize,
    used: &mut usize,
) -> Result<()> {
    ensure!(
        u32::try_from(output).is_ok(),
        "output length exceeds the hosted u32 token contract"
    );
    let expanded = input
        .div_ceil(block_size)
        .checked_mul(block_size)
        .context("agentic full-block expansion overflow")?;
    let total = used
        .checked_add(expanded)
        .context("agentic cumulative expansion overflow")?;
    ensure!(
        total <= limit,
        "agentic full-block token expansion exceeds max_expanded_tokens={limit}; explicitly raise options.max_expanded_tokens only for a trusted corpus with sufficient memory"
    );
    *used = total;
    Ok(())
}

/// Bound conversion to graph microseconds and the signed nanosecond clock.
fn checked_ms(value: f64) -> Result<()> {
    ensure!(
        value.is_finite() && value >= 0.0 && value * 1_000_000.0 < i64::MAX as f64,
        "agentic timestamp/delay must be finite, non-negative and representable in nanoseconds"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn applied_zero_turns_and_cumulative_prefixes() {
        let source = DatasetSource::Inline(json!([
            {"num_turns":0,"input_prompt_length":3,"assistant_response_length":[],"tool_call_output_length":[],"tool_call_latency":[],"final_assistant_response_length":2},
            {"num_turns":2,"input_prompt_length":4,"assistant_response_length":[1,2],"tool_call_output_length":[2,3],"tool_call_latency":[0.003,0.004],"final_assistant_response_length":0}
        ]));
        let nodes = load_applied_compute_agentic(&source, 4, DEFAULT_MAX_EXPANDED_TOKENS).unwrap();
        assert_eq!(
            nodes
                .iter()
                .map(|n| (n.input_tokens, n.output_tokens, n.delay_ms))
                .collect::<Vec<_>>(),
            vec![(3, 2, 0.0), (4, 1, 0.0), (7, 2, 3.0), (12, 0, 4.0)]
        );
        assert_eq!(nodes[2].hashes[..1], nodes[1].hashes);
        assert_eq!(nodes[3].hashes[..2], nodes[2].hashes);
        assert_ne!(nodes[0].hashes[0], nodes[1].hashes[0]);
    }

    #[test]
    fn tiny_rows_cannot_amplify_into_unbounded_prompt_allocations() {
        let enormous = DatasetSource::Inline(
            json!([{"num_turns":0,"input_prompt_length":1_000_000_000_000_000_u64,"assistant_response_length":[],"tool_call_output_length":[],"tool_call_latency":[],"final_assistant_response_length":1}]),
        );
        assert!(load_applied_compute_agentic(&enormous, 512, DEFAULT_MAX_EXPANDED_TOKENS).is_err());
        let row = json!({"request_id":"r","session_id":"s","input_length":4,"output_length":1,"hash_ids":[42],"timestamp":0});
        let source = DatasetSource::Inline(json!([row.clone()]));
        assert!(
            load_agentic_mooncake(&source, 512, 511).is_err(),
            "charge full block capacity, not just a four-token tail"
        );
        assert!(load_agentic_mooncake(&source, 512, 512).is_ok());
        let mut too_much_output = row;
        too_much_output["output_length"] = json!(u64::from(u32::MAX) + 1);
        assert!(
            load_agentic_mooncake(&DatasetSource::Inline(json!([too_much_output])), 4, 512)
                .is_err()
        );
    }

    #[test]
    fn invalid_shapes_do_not_silently_drop_semantics() {
        let base = json!({"request_id":"r","session_id":"s","input_length":4,"output_length":1,"hash_ids":[u64::MAX],"timestamp":0});
        for (field, value) in [
            ("tool_wait_ms", json!(-1)),
            ("input_length", json!(0)),
            ("hash_ids", json!([])),
            ("timestamp", json!(1e20)),
            ("dependencies", json!([])),
        ] {
            let mut row = base.clone();
            row[field] = value;
            assert!(
                load_agentic_mooncake(
                    &DatasetSource::Inline(json!([row])),
                    4,
                    DEFAULT_MAX_EXPANDED_TOKENS
                )
                .is_err(),
                "{field}"
            );
        }
        assert_eq!(
            load_agentic_mooncake(
                &DatasetSource::Inline(json!([base])),
                4,
                DEFAULT_MAX_EXPANDED_TOKENS
            )
            .unwrap()[0]
                .hashes,
            vec![u64::MAX]
        );
        let bad = json!({"num_turns":1,"input_prompt_length":4,"assistant_response_length":[],"tool_call_output_length":[2],"tool_call_latency":[0.003],"final_assistant_response_length":1});
        assert!(
            load_applied_compute_agentic(
                &DatasetSource::Inline(json!([bad])),
                4,
                DEFAULT_MAX_EXPANDED_TOKENS
            )
            .is_err()
        );
    }
}
