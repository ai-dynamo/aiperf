// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! JSONL reporting trace loader.
//!
//! Mirrors `aiperf.dataset.agentic_code_gen.reporting.trace` from the upstream
//! Python implementation. The JSONL rows store per-turn `input_length` as the
//! incremental tokens added during that turn (Mooncake-friendly); cumulative ISL
//! must be reconstructed.

use std::path::Path;

use serde::Deserialize;

/// One parsed row from `dataset.jsonl`, in the shape consumed by reports.
///
/// Upstream reference: `ParsedTurn` in `aiperf.dataset.agentic_code_gen.reporting.trace`.
#[derive(Clone, Debug, Deserialize)]
pub struct ParsedTurn {
    pub session_id: String,
    pub input_length: i64,
    pub output_length: i64,
    #[serde(default)]
    pub hash_ids: Vec<i64>,
    /// Per-turn pre-turn delay (turn 0 holds timestamp here).
    #[serde(default)]
    pub delay: Option<f64>,
    #[serde(default)]
    pub timestamp: Option<f64>,
    #[serde(default)]
    pub group_id: Option<i64>,
    #[serde(default)]
    pub is_restart: bool,
}

impl ParsedTurn {
    /// Resolve the pre-turn delay used by latency & session-duration metrics.
    pub fn delay_ms(&self) -> f64 {
        self.delay.or(self.timestamp).unwrap_or(0.0)
    }
}

/// Read every non-empty row of a JSONL file.
pub fn iter_jsonl_rows(path: &Path) -> anyhow::Result<Vec<serde_json::Value>> {
    let bytes = std::fs::read(path)
        .map_err(|e| anyhow::anyhow!("failed to read {}: {e}", path.display()))?;
    let mut rows = Vec::new();
    for (line_no, line) in bytes.split(|b| *b == b'\n').enumerate() {
        let line = line.trim_ascii();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_slice(line)
            .map_err(|e| anyhow::anyhow!("jsonl parse at line {}: {e}", line_no + 1))?;
        rows.push(v);
    }
    Ok(rows)
}

/// Parse `dataset.jsonl` into the parsed-turn shape consumed by reports.
pub fn load_jsonl(path: &Path) -> anyhow::Result<Vec<ParsedTurn>> {
    let rows = iter_jsonl_rows(path)?;
    let mut turns = Vec::with_capacity(rows.len());
    for row in rows {
        let turn: ParsedTurn = serde_json::from_value(row)?;
        turns.push(turn);
    }
    Ok(turns)
}

/// Group turns by `session_id` while preserving input order.
pub fn group_sessions(turns: Vec<ParsedTurn>) -> Vec<(String, Vec<ParsedTurn>)> {
    let mut keys: Vec<String> = Vec::new();
    let mut buckets: std::collections::HashMap<String, Vec<ParsedTurn>> =
        std::collections::HashMap::new();
    for turn in turns {
        let entry = buckets.entry(turn.session_id.clone());
        if let std::collections::hash_map::Entry::Vacant(_) = entry {
            keys.push(turn.session_id.clone());
        }
        entry.or_default().push(turn);
    }
    keys.into_iter()
        .filter_map(|k| buckets.remove_entry(&k))
        .collect()
}
