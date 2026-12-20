// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared parsing helpers for imported agent-recording adapters.

use std::path::Path;

use chrono::{DateTime, FixedOffset};
use serde_json::{Map, Value};

use super::ImportedAgentError;

/// Parse a timestamp field from a record, returning `None` if absent or null.
///
/// # Errors
///
/// Returns an error if the field is present but invalid (not RFC-3339 parseable or wrong type).
pub(super) fn parse_timestamp(
    record: &Map<String, Value>,
    path: &Path,
    line: usize,
    source: &'static str,
    label: &'static str,
) -> Result<Option<DateTime<FixedOffset>>, ImportedAgentError> {
    match record.get("timestamp") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => DateTime::parse_from_rfc3339(value)
            .map(Some)
            .map_err(|_| error(path, line, source, label, "invalid timestamp")),
        Some(_) => Err(error(path, line, source, label, "invalid timestamp")),
    }
}

/// Validate an identifier value: present, a string, non-empty, at most 256 bytes, and
/// restricted to an ASCII charset (alphanumeric plus `. _ : # -`).
///
/// Shared by every adapter's `required_identifier`/`validated_identifier_value` helper so
/// the charset and length rule stays in one place across import sources.
///
/// # Errors
///
/// Returns an error if the value is missing, not a string, empty, too long, or contains a
/// byte outside the permitted charset.
pub(super) fn validated_identifier(
    value: Option<&Value>,
    path: &Path,
    line: usize,
    source: &'static str,
    label: &'static str,
    detail: &'static str,
) -> Result<String, ImportedAgentError> {
    let value = value.and_then(Value::as_str).unwrap_or_default();
    if value.is_empty()
        || value.len() > 256
        || !value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'#' | b'-')
        })
    {
        return Err(error(path, line, source, label, detail));
    }
    Ok(value.to_owned())
}

/// Create an `ImportedAgentError` with the given source and record details.
pub(super) fn error(
    path: &Path,
    line: usize,
    source: &'static str,
    field: &'static str,
    message: &'static str,
) -> ImportedAgentError {
    ImportedAgentError::new(path, line, source, field, message)
}
