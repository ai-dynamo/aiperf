// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SPEED-Bench shared constants and guidance helpers.
//!
//! SPEED-Bench (`nvidia/SPEED-Bench`) publishes placeholder text in place of
//! prompts whose source datasets do not permit redistribution. The placeholder
//! sentinel and the source-acquisition guidance shared by the loader and composer live
//! here so every ingestion path emits identical diagnostics. The selector-name
//! tables live in `aiperf_core::config::model::speed_bench` beside the catalog that
//! registers them. The pinned resolver lives in [`resolve`], the per-source
//! prompt reconstruction in [`prepare`], and the CPython text-emulation
//! helpers those share in [`pytext`].

pub(crate) mod prepare;
pub(crate) mod pytext;
pub(crate) mod resolve;

use crate::dataset::error::Result;
use crate::dataset::loader::file::read_plain_file;
use crate::dataset::loader::{
    RawRow, RowOrigin, SpeedBenchMessage, SpeedBenchRow, TypedRowPayload, is_blank_text,
    trim_jsonl_line, universal_jsonl_lines,
};
use aiperf_core::config::model::speed_bench::PUBLIC_DATASET_NAMES;
use bytes::Bytes;
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use std::path::Path;

use crate::dataset::public_formats::support::{BorrowedStr, ValidatedIgnored, generic_row};

/// Sentinel marking a row whose prompt text was not redistributed.
///
/// The published dataset appends per-row detail after the sentinel, so
/// unresolved rows are detected by prefix, never by equality: an equality
/// check misses 144 of the 494 placeholder rows in the pinned qualitative
/// split.
pub(crate) const TURNS_PLACEHOLDER: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH";

/// Access page for the one gated source dataset.
pub(crate) const HLE_ACCESS_URL: &str = "https://huggingface.co/datasets/cais/hle";

/// Tutorial documenting resolution, caching, and pre-staging.
pub(crate) const SPEED_BENCH_DOCS_URL: &str =
    "https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/speed-bench.md";

/// The exact category predicate shared by resolution, sizing, and composition.
pub(crate) fn matches_category(requested: Option<&str>, actual: Option<&[u8]>) -> bool {
    requested.is_none_or(|requested| actual == Some(requested.as_bytes()))
}

/// Whether any message still holds unresolved placeholder text.
///
/// Prefix match, mirroring upstream `SpeedBenchRow.has_placeholder_turn`:
/// the sentinel is a prefix of the published content, which
/// carries per-row detail after it.
pub(crate) fn has_placeholder_message(messages: &[Value]) -> bool {
    messages.iter().any(|message| {
        message
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|content| content.starts_with(TURNS_PLACEHOLDER))
    })
}

/// Typed-channel counterpart of [`has_placeholder_message`].
///
/// Same prefix rule over the same authored text, compared as bytes: the decode
/// reached these bytes through a `str`, so they are already valid UTF-8, and
/// `prepare_typed_row`'s `typed_text` validates them again before tokenizing.
/// Re-validating the whole message here would add a second full-string pass on
/// every row for no new information.
pub(crate) fn has_placeholder_message_typed(messages: &[SpeedBenchMessage]) -> bool {
    messages
        .iter()
        .any(|message| message.content.starts_with(TURNS_PLACEHOLDER.as_bytes()))
}

/// Label identifying the source for diagnostics, preferring a real path.
pub(crate) fn source_label(rows: &[RawRow]) -> String {
    rows.iter()
        .find_map(|row| match &row.origin {
            RowOrigin::FileLine { path, .. } => Some(path.display().to_string()),
            RowOrigin::JsonPointer {
                path: Some(path), ..
            } => Some(path.display().to_string()),
            RowOrigin::ParquetRow { path, .. } => Some(path.display().to_string()),
            _ => None,
        })
        .unwrap_or_else(|| "SPEED-Bench input".to_string())
}

/// File stem of the backing JSONL split, when the rows came from a file.
fn split_file_stem(rows: &[RawRow]) -> Option<String> {
    rows.iter().find_map(|row| {
        let path = match &row.origin {
            // `FileLine` holds a shared `Arc<Path>` and `JsonPointer` an owned
            // `PathBuf`; deref both to one `&Path` so the arms agree.
            RowOrigin::FileLine { path, .. } => Some(path.as_ref()),
            RowOrigin::JsonPointer { path, .. } => path.as_deref(),
            _ => None,
        };
        path.and_then(|path| path.file_stem())
            .map(|stem| stem.to_string_lossy().into_owned())
    })
}

/// Name the registered `--public-dataset` entry replacing a placeholder file.
///
/// The split named by the file stem is authoritative rather than the category
/// filter, which is unset for the aggregate entries; category names do not
/// compose uniformly across splits (qualitative registers `speed_bench_coding`
/// while throughput registers `speed_bench_throughput_1k_low_entropy`), so a
/// composed name is only used when the registry actually holds it.
pub(crate) fn suggested_public_dataset(rows: &[RawRow], category: Option<&str>) -> &'static str {
    let split_name = split_file_stem(rows).map(|stem| format!("speed_bench_{stem}"));
    let mut candidates: Vec<String> = Vec::new();
    if let Some(category) = category {
        if let Some(split_name) = &split_name {
            candidates.push(format!("{split_name}_{category}"));
        }
        candidates.push(format!("speed_bench_{category}"));
    }
    if let Some(split_name) = split_name {
        candidates.push(split_name);
    }
    candidates.push("speed_bench_qualitative".to_string());
    candidates
        .iter()
        .find_map(|candidate| {
            PUBLIC_DATASET_NAMES
                .iter()
                .copied()
                .find(|name| *name == candidate)
        })
        .unwrap_or("speed_bench_qualitative")
}

/// Read one local SPEED-Bench JSONL corpus into typed rows.
///
/// Framing, blank-line handling, and the per-row error text match
/// [`crate::dataset::loader::rows_from_owned_bytes`]; the difference is that a
/// row decodes straight into [`SpeedBenchRow`] instead of into a
/// `serde_json::Value` tree the composer would read three columns out of and
/// then drop. Message text is retained as zero-copy slices of the one corpus
/// buffer, so a conforming row costs no string allocation and no copy.
///
/// A row the fixed shape cannot represent is decoded generically instead, so
/// the composer reports exactly the diagnostic it always did for that row.
pub(crate) fn load_speed_bench_jsonl(path: &Path) -> Result<Vec<RawRow>> {
    let bytes = Bytes::from(read_plain_file(path)?);
    let mut rows = Vec::new();
    // One shared handle for every row: a per-row `to_path_buf` allocates a
    // `PathBuf` per line, which is the regression this path exists to avoid.
    let shared_path: std::sync::Arc<Path> = std::sync::Arc::from(path);
    for (line_index, line) in universal_jsonl_lines(&bytes).enumerate() {
        let line = trim_jsonl_line(line);
        if line.is_empty() {
            continue;
        }
        let origin = RowOrigin::FileLine {
            path: std::sync::Arc::clone(&shared_path),
            line: line_index + 1,
        };
        rows.push(match decode_speed_bench_row(&bytes, line) {
            Some(row) => RawRow {
                source_scope: None,
                value: Value::Null,
                wire: None,
                session_id: None,
                group_key: None,
                typed: Some(TypedRowPayload::SpeedBench(Box::new(row))),
                origin,
            },
            None => generic_row(line, origin)?,
        });
    }
    Ok(rows)
}

/// The authored columns of one SPEED-Bench row, borrowed from the line.
///
/// `Cow` rather than `&str`: a JSON string carrying escapes cannot be borrowed,
/// and rejecting those rows would silently send every prompt with a newline
/// back to the `Value` path.
struct SpeedBenchRaw<'a> {
    question_id: std::borrow::Cow<'a, str>,
    category: std::borrow::Cow<'a, str>,
    messages: Vec<SpeedBenchMessageRaw<'a>>,
}

impl<'de> Deserialize<'de> for SpeedBenchRaw<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct RawVisitor;

        impl<'de> Visitor<'de> for RawVisitor {
            type Value = SpeedBenchRaw<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a SPEED-Bench row")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut question_id: Option<std::borrow::Cow<'de, str>> = None;
                let mut category: Option<std::borrow::Cow<'de, str>> = None;
                let mut messages: Option<Vec<SpeedBenchMessageRaw<'de>>> = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.0.as_ref() {
                        "question_id" => {
                            if question_id.is_some() {
                                return Err(de::Error::duplicate_field("question_id"));
                            }
                            question_id = Some(map.next_value::<BorrowedStr<'de>>()?.0);
                        }
                        "category" => {
                            if category.is_some() {
                                return Err(de::Error::duplicate_field("category"));
                            }
                            category = Some(map.next_value::<BorrowedStr<'de>>()?.0);
                        }
                        "messages" => {
                            if messages.is_some() {
                                return Err(de::Error::duplicate_field("messages"));
                            }
                            messages = Some(map.next_value()?);
                        }
                        // A member the composer never reads still has to be
                        // validated exactly as the whole-row `Value` decode
                        // validated it.
                        _ => {
                            map.next_value::<ValidatedIgnored>()?;
                        }
                    }
                }
                Ok(SpeedBenchRaw {
                    question_id: question_id.unwrap_or_default(),
                    category: category.unwrap_or_default(),
                    messages: messages.unwrap_or_default(),
                })
            }
        }

        deserializer.deserialize_struct(
            "SpeedBenchRaw",
            &["question_id", "category", "messages"],
            RawVisitor,
        )
    }
}

/// One authored message object's two columns.
struct SpeedBenchMessageRaw<'a> {
    role: std::borrow::Cow<'a, str>,
    content: std::borrow::Cow<'a, str>,
}

impl<'de> Deserialize<'de> for SpeedBenchMessageRaw<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct MessageVisitor;

        impl<'de> Visitor<'de> for MessageVisitor {
            type Value = SpeedBenchMessageRaw<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a SPEED-Bench message")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut role: Option<std::borrow::Cow<'de, str>> = None;
                let mut content: Option<std::borrow::Cow<'de, str>> = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.0.as_ref() {
                        "role" => {
                            if role.is_some() {
                                return Err(de::Error::duplicate_field("role"));
                            }
                            role = Some(map.next_value::<BorrowedStr<'de>>()?.0);
                        }
                        "content" => {
                            if content.is_some() {
                                return Err(de::Error::duplicate_field("content"));
                            }
                            content = Some(map.next_value::<BorrowedStr<'de>>()?.0);
                        }
                        _ => {
                            map.next_value::<ValidatedIgnored>()?;
                        }
                    }
                }
                Ok(SpeedBenchMessageRaw {
                    role: role.unwrap_or_default(),
                    content: content.unwrap_or_default(),
                })
            }
        }

        deserializer.deserialize_struct(
            "SpeedBenchMessageRaw",
            &["role", "content"],
            MessageVisitor,
        )
    }
}

/// Decode one authored line into the fixed SPEED-Bench shape.
///
/// Returns `None` — leaving the row on the generic `Value` path — for anything
/// [`crate::dataset::loader::is_speed_bench_row`] rejects, for any member whose
/// JSON type is not the one the shape requires, and for a row that repeats a
/// member (the derived decode rejects a duplicate field, and the generic path
/// keeps its last-wins value, so the fallback preserves that outcome). The
/// predicates here are that function's, applied to the typed fields instead of
/// to a `Value` tree.
fn decode_speed_bench_row(bytes: &Bytes, line: &[u8]) -> Option<SpeedBenchRow> {
    let raw: SpeedBenchRaw<'_> = serde_json::from_slice(line).ok()?;
    if raw.question_id.chars().count() != 32 || raw.category.is_empty() {
        return None;
    }
    if raw.messages.is_empty() {
        return None;
    }
    let mut messages = Vec::with_capacity(raw.messages.len());
    for message in raw.messages {
        if is_blank_text(&message.role) || is_blank_text(&message.content) {
            return None;
        }
        messages.push(SpeedBenchMessage {
            role: borrowed_bytes(bytes, message.role),
            content: borrowed_bytes(bytes, message.content),
        });
    }
    Some(SpeedBenchRow {
        question_id: borrowed_bytes(bytes, raw.question_id),
        category: borrowed_bytes(bytes, raw.category),
        messages,
    })
}

/// Retain `text` as a slice of `bytes`, copying only when it was unescaped into
/// a fresh buffer.
fn borrowed_bytes(bytes: &Bytes, text: std::borrow::Cow<'_, str>) -> Bytes {
    match text {
        std::borrow::Cow::Borrowed(text) => bytes.slice_ref(text.as_bytes()),
        std::borrow::Cow::Owned(text) => Bytes::from(text.into_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn category_matching_is_exact_and_aggregate_is_unfiltered() {
        assert!(matches_category(None, None));
        assert!(matches_category(None, Some(b"coding")));
        assert!(matches_category(Some("coding"), Some(b"coding")));
        assert!(!matches_category(Some("coding"), Some(b"Coding")));
        assert!(!matches_category(Some("coding"), None));
    }

    #[test]
    fn placeholder_detection_is_prefix_based() {
        let messages = vec![serde_json::json!({
            "role": "user",
            "content": format!("{TURNS_PLACEHOLDER}\n\nrow detail")
        })];
        assert!(has_placeholder_message(&messages));
        let ready = vec![serde_json::json!({"role": "user", "content": "ready"})];
        assert!(!has_placeholder_message(&ready));
    }

    /// A member the typed shape drops is still validated exactly as the
    /// whole-row `Value` decode validated it. `IgnoredAny` skips `duration`
    /// lexically and accepts the row; the `Value` reader and this loader must
    /// reject it.
    #[test]
    fn typed_speed_bench_rows_keep_the_value_readers_validation() {
        let line = br#"{"question_id":"0123456789abcdef0123456789abcdef","category":"coding","messages":[{"role":"user","content":"hi"}],"duration":1e400}"#;
        assert!(serde_json::from_slice::<Value>(line).is_err());
        assert!(decode_speed_bench_row(&Bytes::from_static(line), line).is_none());

        let deep = format!(
            r#"{{"question_id":"0123456789abcdef0123456789abcdef","category":"coding","messages":[{{"role":"user","content":"hi"}}],"meta":{}}}"#,
            "[".repeat(200) + &"]".repeat(200)
        );
        assert!(serde_json::from_str::<Value>(&deep).is_err());
        let deep_bytes = Bytes::from(deep.into_bytes());
        assert!(decode_speed_bench_row(&deep_bytes, deep_bytes.as_ref()).is_none());
    }

    /// The load rejects the row end-to-end: it falls back to the generic
    /// `Value` path, which reports the reader's own error.
    #[test]
    fn speed_bench_load_rejects_an_out_of_range_dropped_member() {
        let directory = tempfile::tempdir().expect("temporary fixture directory");
        let path = directory.path().join("speed_bench.jsonl");
        std::fs::write(
            &path,
            br#"{"question_id":"0123456789abcdef0123456789abcdef","category":"coding","messages":[{"role":"user","content":"hi"}],"duration":1e400}"#,
        )
        .expect("write fixture");
        let error = load_speed_bench_jsonl(&path).expect_err("an out-of-range member must reject");
        assert!(error.to_string().contains("number out of range"), "{error}");
    }
}
