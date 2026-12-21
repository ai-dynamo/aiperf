// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SPEED-Bench pinned-resolver cache-hit reference for interleaved A/B.
//!
//! Reference and production loaders alternate in one process, distributing
//! machine drift across both legs. The reference reads cache JSONL, rejects
//! unresolved rows, and validates the pinned manifest by formatting one
//! `question_id|category|turn_count\n` string per row.
//!
//! Manifest constants match `resolve.rs`; drift causes baseline validation
//! to fail rather than produce a misleading measurement.

use std::path::Path;

use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::loader::{DatasetSource, RawRow, jsonl_rows};
use serde_json::Value;

/// Sentinel marking a row whose prompt text was not redistributed.
const TURNS_PLACEHOLDER: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH";

/// Pinned per-config manifest, copied from `resolve.rs`.
const MANIFESTS: &[(&str, usize, &str)] = &[
    (
        "qualitative",
        880,
        "560eda9229c2b1f975cbc48afe6862e0e1ac5cdadcf1e7d64a96626f68d7abe2",
    ),
    (
        "throughput_1k",
        1536,
        "54c73823fce219cb7cb3c2d86e793e55a7c87332a3cb9184dbc2ef3044f54f37",
    ),
    (
        "throughput_2k",
        1536,
        "7c1ebe48cc0d2ee1f69941b3cdd355acf845167bd92990e76c92d67ab4d8f5fc",
    ),
    (
        "throughput_8k",
        1536,
        "0b0339eef7031bf90cec9f25ecf7315b03eeb261cf245a49ca7804c6e833978e",
    ),
    (
        "throughput_16k",
        1536,
        "2811a14d8655bfbe24f50c59ec2210158b868b6b11ac40bca08ddf5e0a35a627",
    ),
    (
        "throughput_32k",
        1536,
        "41e0191d9ca3fed50f1d67d3d720bd5e6d94e2f6c02f6fcdf98760a1cff77c0d",
    ),
    (
        "throughput_100k",
        384,
        "1f57abf875898bbd70fa9037518bc4d8fdb770e555d8c17f867cc665c380c15b",
    ),
];

/// Load a pinned config's cache through the reference cache-hit algorithm.
pub fn load_baseline(config: &str, cache_path: &Path) -> Result<Vec<RawRow>> {
    let rows = jsonl_rows(&DatasetSource::Path(cache_path.to_path_buf()))?;
    reject_unresolved_rows(config, rows.iter().map(|row| &row.value), rows.len(), None)?;
    validate_manifest_rows(
        config,
        rows.iter().map(|row| &row.value),
        rows.len(),
        cache_path,
    )?;
    Ok(rows)
}

/// Whether any message still holds unresolved placeholder text.
fn has_placeholder_message(messages: &[Value]) -> bool {
    messages.iter().any(|message| {
        message
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|content| content.starts_with(TURNS_PLACEHOLDER))
    })
}

/// Fail if any row still holds placeholder text.
fn reject_unresolved_rows<'a>(
    config: &str,
    rows: impl Iterator<Item = &'a Value>,
    total: usize,
    delete_on_failure: Option<&Path>,
) -> Result<()> {
    let unresolved = rows
        .filter(|row| {
            row.get("messages")
                .and_then(Value::as_array)
                .is_some_and(|messages| has_placeholder_message(messages))
        })
        .count();
    if unresolved == 0 {
        return Ok(());
    }
    if let Some(path) = delete_on_failure {
        let _ = std::fs::remove_file(path);
    }
    Err(DatasetError::Validation(format!(
        "SPEED-Bench '{config}': {unresolved} of {total} rows were left unresolved by the prepare \
         step, which reports success even when a source is unreachable. AIPerf will not \
         benchmark placeholder text. Re-run to retry; if it persists, one of the source \
         datasets is unavailable."
    )))
}

/// Reference skeleton digest with one `format!` string per row.
fn skeleton_digest_rows<'a>(
    rows: impl Iterator<Item = &'a Value>,
    total: usize,
) -> (usize, String) {
    let mut hasher = blake3::Hasher::new();
    for row in rows {
        let question_id = row.get("question_id").and_then(Value::as_str).unwrap_or("");
        let category = row.get("category").and_then(Value::as_str).unwrap_or("");
        let turns = row
            .get("messages")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        hasher.update(format!("{question_id}|{category}|{turns}\n").as_bytes());
    }
    (total, hasher.finalize().to_hex().to_string())
}

/// Validate rows against the pinned manifest for `config`.
fn validate_manifest_rows<'a>(
    config: &str,
    rows: impl Iterator<Item = &'a Value>,
    total: usize,
    path: &Path,
) -> Result<()> {
    let Some(&(_, expected_rows, expected_digest)) =
        MANIFESTS.iter().find(|(name, ..)| *name == config)
    else {
        let known: Vec<&str> = MANIFESTS.iter().map(|(name, ..)| *name).collect();
        return Err(DatasetError::Validation(format!(
            "SPEED-Bench config {config} is not one of the pinned configs ({}); refusing to \
             trust a pre-staged cache for an unknown config. Delete {} and re-run.",
            known.join(", "),
            path.display()
        )));
    };
    let (rows_found, digest) = skeleton_digest_rows(rows, total);
    if rows_found == expected_rows && digest == expected_digest {
        return Ok(());
    }
    Err(DatasetError::Validation(format!(
        "SPEED-Bench '{config}' cache failed validation against the pinned manifest: expected \
         {expected_rows} rows with skeleton digest {expected_digest}, found {rows_found} rows \
         with skeleton digest {digest}."
    )))
}
