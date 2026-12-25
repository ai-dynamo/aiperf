// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared JSON/JSONL artifact-reading core for the CLI e2e and dry-run suite
//! harnesses.
//!
//! These are test-assertion helpers, not application code: a missing or
//! malformed artifact almost always means the product failed to write what
//! the test expected, and silently substituting `Value::Null` hides exactly
//! that bug behind a downstream assertion that may still pass. The policy
//! here is fail-closed — panic naming the offending path — with one explicit
//! exception ([`read_json_if_present`]) for the rare artifact whose absence
//! is itself part of what a test asserts.

use std::path::Path;

/// Read and parse `path` as one JSON value.
///
/// Panics naming `path` on a missing file or invalid JSON.
pub fn read_json_required(path: &Path) -> serde_json::Value {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("read artifact {}: {e}", path.display()));
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("parse artifact {} as JSON: {e}", path.display()))
}

/// Read and parse `path` as one JSON value, or `None` if `path` does not exist.
///
/// A file that exists but fails to parse still panics — this only covers the
/// legitimate "this artifact is not written for this scenario" case, not a
/// malformed one.
pub fn read_json_if_present(path: &Path) -> Option<serde_json::Value> {
    match std::fs::read(path) {
        Ok(bytes) => Some(
            serde_json::from_slice(&bytes)
                .unwrap_or_else(|e| panic!("parse artifact {} as JSON: {e}", path.display())),
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => panic!("read artifact {}: {e}", path.display()),
    }
}

/// Read `path` as a stream of JSON values.
///
/// Values may each span multiple lines (a captured record can be
/// pretty-printed); this walks the byte stream rather than splitting on
/// newlines so that both compact and multiline records parse identically.
/// Panics naming `path` on a missing file or any value that fails to parse.
pub fn read_jsonl_required(path: &Path) -> Vec<serde_json::Value> {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("read artifact {}: {e}", path.display()));
    serde_json::Deserializer::from_slice(&bytes)
        .into_iter::<serde_json::Value>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_else(|e| panic!("parse JSON stream in {}: {e}", path.display()))
}
