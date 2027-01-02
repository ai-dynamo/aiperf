// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selection, streaming and screenshot-window processing for `h_cua_perf`.
//!
//! The published-trace processor, a byte-exact port of the oracle's `h_cua_perf` processing (ai-dynamo/aiperf#1449, commit `a8e3dc7c`, pinned oracle `30e1005d6`), supports screenshot windows, `uuid_cache`,
//! `disable_structured_output` and the `assistant_responses: "recorded"` (ai-dynamo/aiperf#1482, commit `9747baed`)
//! stamp. Non-contiguous sessions and sessions shorter than the manifest
//! plan are accepted silently under the reference `groupby`/`islice`
//! semantics. Bisection and rounding follow CPython: `round` is half-to-even,
//! and `statistics.mean` over integers rounds the exact rational once to
//! binary64.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::loader::BorrowedKey;
use crate::dataset::public_formats::support::ValidatedIgnored;
use aiperf_core::cpython_compat::repr::float_str;
use bytes::Bytes;
use serde::Deserialize;
use serde::de::{MapAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

pub(crate) const IMAGE_PLACEHOLDER: &str = "[Image omitted by context cleaning]";
/// Marker the agent leaves in place of a screenshot it dropped from its
/// context, with the exact surrounding whitespace the publisher writes.
pub(crate) const IMAGE_OMITTED_TEXT: &str = "\n\n[Image omitted by context cleaning]\n\n\n\n";

/// Observations carry the screenshots: user messages for GUI agents, tool
/// results for tool-calling ones (oracle `SCREENSHOT_ROLES`).
const SCREENSHOT_ROLES: [&str; 2] = ["user", "tool"];

/// Oracle `_BISECTION_STEPS`.
const BISECTION_STEPS: u32 = 32;

/// The filter keys accepted by `--dataset-filter`, in declaration order (the
/// oracle's `supported_filter_keys()`, used verbatim in error messages).
pub(crate) const SUPPORTED_FILTER_KEYS: &str = "n_screenshots, min_trace_length, \
    max_trace_length, avg_trace_length, uuid_cache, disable_structured_output";

/// Extra-body keys that request guided decoding: the OpenAI API's and vLLM's
/// (oracle `STRUCTURED_OUTPUT_KEYS`).
const STRUCTURED_OUTPUT_KEYS: [&str; 2] = ["response_format", "structured_outputs"];

/// `--dataset-filter` values accepted by `h_cua_perf` (the oracle's
/// `HCuaPerfFilters`). Names and defaults match the options of the
/// dataset's trace processor; its
/// `--num-traces`/`--seed` sampling is replaced by `--num-dataset-entries`
/// (first N eligible trajectories).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HCuaPerfFilters {
    /// Screenshots each request keeps: its own plus the preceding ones of the
    /// trajectory, restored from the records that carry them; older ones stay
    /// as the agent's placeholder text. `None` leaves the published single
    /// screenshot per request.
    pub(crate) n_screenshots: Option<u64>,
    /// Drop trajectories with fewer requests; also the floor of every
    /// truncation.
    pub(crate) min_trace_length: u64,
    /// Truncate trajectories to their first N requests.
    pub(crate) max_trace_length: Option<u64>,
    /// Target mean requests per trajectory, reached by truncating every
    /// trajectory by the same factor.
    pub(crate) avg_trace_length: Option<f64>,
    /// Send each screenshot in full once per trajectory; later requests
    /// reference it by uuid only, for servers that cache media by uuid.
    pub(crate) uuid_cache: bool,
    /// Drop the recorded response format from the extra body; `tool_choice`
    /// is kept.
    pub(crate) disable_structured_output: bool,
}

impl Default for HCuaPerfFilters {
    fn default() -> Self {
        Self {
            n_screenshots: None,
            min_trace_length: 1,
            max_trace_length: None,
            avg_trace_length: None,
            uuid_cache: false,
            disable_structured_output: false,
        }
    }
}

/// One rejected filter input, rendered as the `{e}` of the oracle's
/// `Invalid h_cua_perf dataset filters: {e}; supported keys: ...` (pydantic's
/// wording is not replicated; the rejection and the key list are the
/// contract).
fn invalid_filters(detail: impl Into<String>) -> DatasetError {
    DatasetError::Validation(format!(
        "Invalid h_cua_perf dataset filters: {}; supported keys: {SUPPORTED_FILTER_KEYS}",
        detail.into()
    ))
}

/// CPython numeric literals accept single underscores between digits
/// (`int("1_000") == 1000`, `float("1_5") == 15.0`), and pydantic's string
/// coercion inherits that (probed against the oracle's pydantic 2.13.4).
/// Strip them; an underscore anywhere else (leading, trailing, doubled) is a
/// Python syntax error, so reject.
fn strip_numeric_underscores(text: &str) -> Option<String> {
    if !text.contains('_') {
        return Some(text.to_owned());
    }
    let chars: Vec<char> = text.chars().collect();
    let mut cleaned = String::with_capacity(text.len());
    for (index, ch) in chars.iter().enumerate() {
        if *ch == '_' {
            let digit_before = index > 0 && chars[index - 1].is_ascii_digit();
            let digit_after = index + 1 < chars.len() && chars[index + 1].is_ascii_digit();
            if !(digit_before && digit_after) {
                return None;
            }
            continue;
        }
        cleaned.push(*ch);
    }
    Some(cleaned)
}

/// pydantic's str→int coercion accepts a decimal point only with an
/// all-zero fraction ("2.0" → 2); exponent spellings ("2e0", "1E2") and a
/// bare trailing dot ("2.") are rejected (probed against the oracle's
/// pydantic 2.13.4).
fn parse_python_int_string(text: &str) -> Option<u64> {
    if let Ok(value) = text.parse::<u64>() {
        return Some(value);
    }
    let (int_part, fraction) = text.split_once('.')?;
    if int_part.is_empty() || !int_part.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if fraction.is_empty() || !fraction.bytes().all(|byte| byte == b'0') {
        return None;
    }
    int_part.parse::<u64>().ok()
}

/// Coerce one filter value the way the oracle's pydantic model does (probed
/// against pydantic 2.13.4): a string trims, allows PEP 515 underscores, then
/// parses as an integer or a decimal with an all-zero fraction ("2.0" → 2;
/// "2.5", "2e0", "1E2" and "2." are rejected); a JSON number must be
/// integral and non-negative. Bools are rejected: the oracle's
/// string-typed filter bag never carries one.
fn uint_filter(options: &Map<String, Value>, key: &str) -> Result<Option<u64>> {
    let Some(value) = options.get(key) else {
        return Ok(None);
    };
    let integral = |v: f64| {
        (v.is_finite() && v.fract() == 0.0 && v >= 0.0 && v <= u64::MAX as f64).then_some(v as u64)
    };
    let parsed = match value {
        Value::String(text) => {
            strip_numeric_underscores(text.trim()).and_then(|text| parse_python_int_string(&text))
        }
        Value::Number(number) => number
            .as_u64()
            .or_else(|| number.as_f64().and_then(integral)),
        _ => None,
    };
    match parsed {
        Some(v) if v >= 1 => Ok(Some(v)),
        _ => Err(invalid_filters(format!(
            "{key}: input should be a valid integer >= 1, got {value}"
        ))),
    }
}

/// Coerce the one float filter: a string trims, allows PEP 515 underscores,
/// and parses as a float; a JSON number is taken as-is; the result must be
/// `> 0` (pydantic `gt=0`; NaN and zero fail, `inf` passes like the oracle).
fn float_filter(options: &Map<String, Value>, key: &str) -> Result<Option<f64>> {
    let Some(value) = options.get(key) else {
        return Ok(None);
    };
    let parsed = match value {
        Value::String(text) => {
            strip_numeric_underscores(text.trim()).and_then(|text| text.parse::<f64>().ok())
        }
        Value::Number(number) => number.as_f64(),
        _ => None,
    };
    match parsed {
        Some(v) if v > 0.0 => Ok(Some(v)),
        _ => Err(invalid_filters(format!(
            "{key}: input should be a valid number > 0, got {value}"
        ))),
    }
}

/// Coerce one bool filter the way the oracle's pydantic model does (probed
/// against pydantic 2.13.4): the filter bag is string-typed (`dict[str,
/// str]`), so only a string is accepted — a JSON bool or number fails closed
/// there with "Input should be a valid string" — and it must be one of
/// pydantic's lax-bool spellings `true/false/1/0/yes/no/on/off/t/f/y/n`,
/// case-insensitively and WITHOUT trimming; every other spelling is rejected
/// with the oracle's "unable to interpret input" wording. The CLI strips
/// `key=value` whitespace before this runs; Config-v2 strings are not
/// stripped, matching the oracle.
fn bool_filter(options: &Map<String, Value>, key: &str) -> Result<bool> {
    let Some(value) = options.get(key) else {
        return Ok(false);
    };
    let parsed = match value {
        Value::String(text) => match text.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" | "t" | "y" => Some(true),
            "false" | "0" | "no" | "off" | "f" | "n" => Some(false),
            _ => None,
        },
        _ => None,
    };
    parsed.ok_or_else(|| {
        invalid_filters(format!(
            "{key}: input should be a valid boolean, unable to interpret input, got {value}"
        ))
    })
}

impl HCuaPerfFilters {
    /// Parse and validate the filter bag, rejecting unknown keys with the
    /// supported-key list (the oracle's `extra="forbid"`).
    pub(crate) fn parse(options: &Map<String, Value>) -> Result<Self> {
        let filters = Self {
            n_screenshots: uint_filter(options, "n_screenshots")?,
            min_trace_length: uint_filter(options, "min_trace_length")?.unwrap_or(1),
            max_trace_length: uint_filter(options, "max_trace_length")?,
            avg_trace_length: float_filter(options, "avg_trace_length")?,
            uuid_cache: bool_filter(options, "uuid_cache")?,
            disable_structured_output: bool_filter(options, "disable_structured_output")?,
        };
        for key in options.keys() {
            if !matches!(
                key.as_str(),
                "n_screenshots"
                    | "min_trace_length"
                    | "max_trace_length"
                    | "avg_trace_length"
                    | "uuid_cache"
                    | "disable_structured_output"
            ) {
                return Err(invalid_filters(format!("unknown filter key {key:?}")));
            }
        }
        if let (Some(max), min) = (filters.max_trace_length, filters.min_trace_length)
            && max < min
        {
            return Err(invalid_filters(format!(
                "max_trace_length={max} is below min_trace_length={min}"
            )));
        }
        Ok(filters)
    }

    /// Whether the filters leave every selected record's content untouched.
    ///
    /// The length filters only choose which trajectories and prefixes are
    /// selected, so they never rewrite a record. When this is `true` the
    /// selected rows are handed to the Mooncake loader as their authored
    /// bytes; otherwise they are decoded, reshaped, and re-serialized.
    fn is_identity(&self) -> bool {
        self.n_screenshots.is_none() && !self.uuid_cache && !self.disable_structured_output
    }
}

/// CPython `round()` on a float: round-half-to-even of the exact binary64
/// value. `fraction` computations are exact here (Sterbenz), so the tie case
/// is precisely `value == floor + 0.5`.
fn python_round(value: f64) -> i64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 {
        floor as i64
    } else if fraction > 0.5 {
        floor as i64 + 1
    } else {
        let base = floor as i64;
        if base % 2 == 0 { base } else { base + 1 }
    }
}

/// `statistics.mean` over an integer list: the exact rational sum/len, rounded
/// once to binary64. For sums below 2^53 (every realistic corpus) the f64
/// division of the exact integer sum is that same correctly rounded value.
fn mean(lengths: &[u64]) -> f64 {
    let sum: u128 = lengths.iter().map(|&n| u128::from(n)).sum();
    sum as f64 / lengths.len() as f64
}

/// `max(floor, round(factor * length))` for every length (oracle `_scaled`).
fn scaled(lengths: &[u64], factor: f64, floor: u64) -> Vec<u64> {
    lengths
        .iter()
        .map(|&length| {
            let rounded = python_round(factor * length as f64);
            rounded.max(floor as i64) as u64
        })
        .collect()
}

/// Comma-grouped integer formatting for the oracle's `{count:,}` messages.
pub(crate) fn comma_grouped(mut value: u64) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push((b'0' + (value % 10) as u8) as char);
        value /= 10;
        if value == 0 {
            break;
        }
        if digits.len() % 4 == 3 {
            digits.push(',');
        }
    }
    digits.iter().rev().collect()
}

/// Scale every length by the smallest common factor, never below `floor`,
/// whose mean reaches `avg` (oracle `fit_lengths`).
fn fit_lengths(lengths: &[u64], avg: f64, floor: u64) -> Vec<u64> {
    if mean(lengths) <= avg {
        tracing::warn!(
            "Mean trajectory length {:.1} is already below {}; nothing truncated",
            mean(lengths),
            float_str(avg)
        );
        return lengths.to_vec();
    }
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for _ in 0..BISECTION_STEPS {
        let mid = (low + high) / 2.0;
        if mean(&scaled(lengths, mid, floor)) < avg {
            low = mid;
        } else {
            high = mid;
        }
    }
    scaled(lengths, high, floor)
}

/// Requests to keep per selected trajectory, in file order (oracle
/// `select_trace_lengths`).
///
/// `turns` is the manifest's `session_turns` map in document order. Filtered
/// on `min_trace_length`, capped at `max_trace_length`, cut to the first
/// `first_n` eligible trajectories, then fitted to `avg_trace_length`.
pub(crate) fn select_trace_lengths(
    filters: &HCuaPerfFilters,
    turns: &[(String, u64)],
    first_n: Option<usize>,
) -> Result<Vec<(String, u64)>> {
    let mut selected: Vec<(String, u64)> = turns
        .iter()
        .filter(|(_, n)| *n >= filters.min_trace_length)
        .map(|(session_id, n)| {
            (
                session_id.clone(),
                filters.max_trace_length.map_or(*n, |max| (*n).min(max)),
            )
        })
        .collect();
    if let Some(first_n) = first_n {
        selected.truncate(first_n);
    }
    if selected.is_empty() {
        return Err(DatasetError::Validation(format!(
            "No trajectory has {}+ requests",
            filters.min_trace_length
        )));
    }
    if let Some(avg) = filters.avg_trace_length {
        let lengths: Vec<u64> = selected.iter().map(|(_, n)| *n).collect();
        let fitted = fit_lengths(&lengths, avg, filters.min_trace_length);
        selected = selected
            .into_iter()
            .zip(fitted)
            .map(|((session_id, _), n)| (session_id, n))
            .collect();
    }
    Ok(selected)
}

/// The parsed manifest: `session_turns` in document order plus the optional
/// integrity/sizing fields.
#[derive(Debug)]
pub(crate) struct Manifest {
    pub(crate) session_turns: Vec<(String, u64)>,
    pub(crate) sha256: Option<Map<String, Value>>,
    pub(crate) size_mb: Option<f64>,
    pub(crate) num_turns: Option<u64>,
}

/// Largest accepted manifest (the published one is ~25 KiB).
const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

/// Read and parse the manifest with a bounded read.
///
/// `session_turns` keeps the document's key order regardless of serde_json's
/// `preserve_order` feature state: the selection's first-N and the plan's
/// iteration order are the file order, and a feature-unified binary must not
/// change which trajectories a run replays.
pub(crate) fn read_manifest(path: &Path) -> Result<Manifest> {
    let file = std::fs::File::open(path).map_err(DatasetError::Io)?;
    // Name the bound rather than surfacing a JSON truncation error. The
    // metadata pre-check gives the named error for regular files; the
    // bounded read below is what enforces it (a FIFO reports size 0), so
    // the two checks share one message.
    let oversized = || {
        DatasetError::Validation(format!(
            "manifest {} exceeds the {MAX_MANIFEST_BYTES}-byte bound",
            path.display()
        ))
    };
    let size = file.metadata().map_err(DatasetError::Io)?.len();
    if size > MAX_MANIFEST_BYTES {
        return Err(oversized());
    }
    let mut buffer = Vec::new();
    std::io::Read::read_to_end(
        &mut std::io::BufReader::new(std::io::Read::take(file, MAX_MANIFEST_BYTES + 1)),
        &mut buffer,
    )
    .map_err(DatasetError::Io)?;
    if buffer.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(oversized());
    }
    read_manifest_bytes(&buffer)
}

fn read_manifest_bytes(bytes: &[u8]) -> Result<Manifest> {
    let document: Document = serde_json::from_slice(bytes)
        .map_err(|error| DatasetError::Validation(format!("invalid manifest JSON: {error}")))?;
    Ok(Manifest {
        session_turns: document
            .session_turns
            .ok_or_else(|| DatasetError::Validation("'session_turns'".to_owned()))?
            .0,
        sha256: document.sha256,
        size_mb: document.size_mb,
        num_turns: document.num_turns,
    })
}

#[derive(serde::Deserialize)]
struct Document {
    session_turns: Option<SessionTurns>,
    #[serde(default)]
    sha256: Option<Map<String, Value>>,
    #[serde(default)]
    size_mb: Option<f64>,
    #[serde(default)]
    num_turns: Option<u64>,
}

/// Ordered string→count map. A duplicate key keeps its first position and
/// updates the value, matching Python's `dict` after `orjson.loads`.
struct SessionTurns(Vec<(String, u64)>);

impl<'de> serde::Deserialize<'de> for SessionTurns {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = SessionTurns;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a session_id -> request-count object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut turns: Vec<(String, u64)> = Vec::new();
                while let Some((key, value)) = access.next_entry::<String, u64>()? {
                    match turns.iter_mut().find(|entry| entry.0 == key) {
                        Some(entry) => entry.1 = value,
                        None => turns.push((key, value)),
                    }
                }
                Ok(SessionTurns(turns))
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

/// One in-flight session group of the streaming reader.
struct SessionGroup {
    keep: Option<u64>,
    /// Records emitted for this group so far.
    emitted: u64,
    /// Records held back for a reshaping filter. Empty when the filters are
    /// the identity, where each record is stamped and appended as it is read.
    buffered: Vec<BufferedRecord>,
}

/// One buffered trace record: its authored bytes with the trailing newline
/// trimmed. Only a reshaping filter buffers, and that path stamps every row
/// after reshaping, so the record's authored stamp state is not retained.
struct BufferedRecord {
    line: Bytes,
}

/// The selected prefix of every planned trajectory, ready for the Mooncake
/// loader.
pub(crate) struct SelectedTrace {
    /// Stamped records, newline-separated, in file order.
    pub(crate) lines: Vec<u8>,
    /// Emitted record count.
    pub(crate) records: usize,
    /// Distinct session ids among the emitted records.
    pub(crate) sessions: usize,
}

/// The two top-level facts the streaming reader reads from one trace record.
///
/// Everything else — above all the `messages` array, which is the bulk of a
/// row — is dropped through [`ValidatedIgnored`], so the scan validates the
/// whole line under the same number-range and recursion rules a whole-line
/// `Value` decode applies, without materializing a tree. The row itself is
/// retained as its authored bytes and handed to the Mooncake loader unchanged.
struct RecordHeader<'a> {
    session_id: Option<&'a RawValue>,
    /// Whether the record authored an `assistant_responses` member, whatever
    /// its value. The member itself is validated and discarded.
    stamped: bool,
}

impl<'de> Deserialize<'de> for RecordHeader<'de> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = RecordHeader<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a trace record object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut session_id = None;
                let mut stamped = false;
                // A duplicate key keeps its last value, matching the `Value`
                // path's `orjson`/`serde_json` map semantics.
                while let Some(key) = access.next_key::<BorrowedKey<'de>>()? {
                    match key.as_str() {
                        "session_id" => session_id = Some(access.next_value::<&'de RawValue>()?),
                        "assistant_responses" => {
                            access.next_value::<ValidatedIgnored>()?;
                            stamped = true;
                        }
                        _ => {
                            access.next_value::<ValidatedIgnored>()?;
                        }
                    }
                }
                Ok(RecordHeader {
                    session_id,
                    stamped,
                })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// One record's selection inputs.
struct RecordInfo {
    session_id: String,
    stamped: bool,
}

/// Read the fields the streaming reader needs from one record.
///
/// A line whose header cannot be read without owning a string — an escaped
/// key or value, or a document that is not an object — takes the `Value` path,
/// which is the reader's generic path for those shapes.
/// That keeps the acceptance rules and the error text identical for those
/// shapes while the common case never builds a tree.
fn record_info(line: &[u8]) -> Result<RecordInfo> {
    if let Ok(header) = serde_json::from_slice::<RecordHeader<'_>>(line) {
        // `serde_json::from_str::<&str>` only accepts *borrowed* input; an
        // escaped `session_id` (a user-authored local corpus may use one)
        // arrives as a transient string and fails here. Fall through to the
        // `Value` path rather than rejecting the row, so the acceptance rules
        // stay identical to the pre-scan reader.
        if let Some(session_id) = header
            .session_id
            .and_then(|raw| serde_json::from_str::<&str>(raw.get()).ok())
        {
            return Ok(RecordInfo {
                session_id: session_id.to_owned(),
                stamped: header.stamped,
            });
        }
    }
    let value: Value = serde_json::from_slice(line)
        .map_err(|error| DatasetError::Validation(format!("invalid trace record: {error}")))?;
    Ok(RecordInfo {
        session_id: value
            .get("session_id")
            .and_then(Value::as_str)
            .ok_or_else(|| DatasetError::Validation("'session_id'".to_owned()))?
            .to_owned(),
        stamped: value.get("assistant_responses").is_some(),
    })
}

/// The `assistant_responses` stamp a record without the key receives (the
/// oracle's `setdefault`).
const RECORDED_STAMP: &[u8] = br#""assistant_responses":"recorded""#;

/// Append one record to `out` with the `assistant_responses` stamp applied.
///
/// The stamp is spliced into the authored bytes rather than re-serialized: a
/// `Map` insert under `preserve_order` appends the key after every authored
/// one, so writing it immediately before the object's closing brace places it
/// exactly where the previous `Value` round trip placed it. The rest of the
/// line stays as authored — for the published trace, which is compact JSONL,
/// that is the same byte sequence the round trip produced; for a hand-written
/// build it preserves the author's spacing instead of normalizing it.
fn stamp_recorded(line: &[u8], stamped: bool, out: &mut Vec<u8>) {
    let body = line.trim_ascii_end();
    if stamped {
        out.extend_from_slice(body);
        return;
    }
    // The reader only emits records carrying a string `session_id`, so the
    // document is an object with at least one key and ends in `}`.
    debug_assert!(body.ends_with(b"}"), "a selected record is a JSON object");
    let split = body.len().saturating_sub(1);
    let (head, tail) = body.split_at(split);
    out.extend_from_slice(head);
    if !head.trim_ascii_end().ends_with(b"{") {
        out.push(b',');
    }
    out.extend_from_slice(RECORDED_STAMP);
    out.extend_from_slice(tail);
}

/// Stream the (zstd-compressed) trace, yielding the planned prefix of every
/// selected trajectory, reshaped, in file order (oracle
/// `iter_selected_records` over `open_dataset` lines).
///
/// The plan comes from the manifest and the file is verified against the
/// manifest's sha256 before this runs, so the plan is trusted. Trajectories
/// are contiguous in the source, so each is consumed as a group and iteration
/// stops after the last planned one; the rest of the file is never read. A
/// group shorter than its plan is accepted silently (the oracle's `islice`
/// semantics); a session reappearing non-contiguously has its later span
/// skipped, because the plan entry was popped at the first span.
///
/// Rows are carried as their authored bytes. Only a reshaping filter needs a
/// record tree, and only then does [`finish_group`] build one.
pub(crate) fn read_selected_trace(
    path: &Path,
    plan: &[(String, u64)],
    filters: &HCuaPerfFilters,
) -> Result<SelectedTrace> {
    let file = std::fs::File::open(path).map_err(DatasetError::Io)?;
    let mut reader: Box<dyn BufRead> = if path.extension().and_then(|e| e.to_str()) == Some("zst") {
        // zstd's read Decoder is multi-frame by default, matching the
        // oracle's `zstandard.open(path, "rt")`.
        let decoder = zstd::Decoder::new(BufReader::new(file))
            .map_err(|error| DatasetError::Validation(format!("opening zstd stream: {error}")))?;
        Box::new(BufReader::new(decoder))
    } else {
        Box::new(BufReader::new(file))
    };
    read_selected_stream(&mut reader, plan, filters)
}

/// Read one line with universal-newline framing (`\n`, `\r\n`, or a lone
/// `\r`), replacing the terminator with nothing.
///
/// The oracle opens the trace in text mode — `open(path, encoding="utf-8")`
/// or `zstandard.open(path, "rt")` — where Python's universal-newline
/// translation turns every `\r`, `\r\n` and `\n` into `\n` before the file is
/// iterated. `BufRead::read_line` frames on LF only, so a CR-separated build
/// would hand two JSON objects to [`record_info`] as one buffer and fail as an
/// invalid record. Returns the number of bytes consumed from `reader` (0 at
/// EOF) and appends the line's content to `out`.
fn read_universal_line(reader: &mut dyn BufRead, out: &mut Vec<u8>) -> std::io::Result<usize> {
    out.clear();
    let mut consumed = 0usize;
    loop {
        // Decide the split from the current buffer, then re-borrow to copy the
        // content, so `consume` is not called while the buffer is borrowed.
        let (take, terminator, needs_lookahead) = {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                return Ok(consumed);
            }
            match available
                .iter()
                .position(|byte| *byte == b'\n' || *byte == b'\r')
            {
                None => (available.len(), 0usize, false),
                Some(index) if available[index] == b'\n' => (index, 1usize, false),
                Some(index) => {
                    // A `\r` ends the line; a following `\n` belongs to the
                    // same terminator. When the `\r` is the last buffered byte
                    // the next read decides between `\r\n` and a lone `\r`.
                    let next = available.get(index + 1).copied();
                    let terminator = if next == Some(b'\n') { 2 } else { 1 };
                    (index, terminator, next.is_none())
                }
            }
        };
        let available = reader.fill_buf()?;
        out.extend_from_slice(&available[..take]);
        if needs_lookahead {
            reader.consume(take + 1);
            consumed += take + 1;
            if reader.fill_buf()?.first() == Some(&b'\n') {
                reader.consume(1);
                consumed += 1;
            }
            return Ok(consumed);
        }
        reader.consume(take + terminator);
        consumed += take + terminator;
        if terminator > 0 {
            return Ok(consumed);
        }
    }
}

/// The selection loop over any buffered reader; split from the file/zstd
/// opening so tests can measure exactly how much of the stream is consumed.
fn read_selected_stream(
    reader: &mut dyn BufRead,
    plan: &[(String, u64)],
    filters: &HCuaPerfFilters,
) -> Result<SelectedTrace> {
    let mut remaining: HashMap<&str, u64> =
        plan.iter().map(|(sid, n)| (sid.as_str(), *n)).collect();
    let mut selected = SelectedTrace {
        lines: Vec::new(),
        records: 0,
        sessions: 0,
    };
    let mut current: Option<(String, SessionGroup)> = None;

    let mut line = Vec::new();
    'lines: loop {
        let read = read_universal_line(reader, &mut line).map_err(DatasetError::Io)?;
        let record = if read == 0 {
            None
        } else if std::str::from_utf8(&line)
            .map_err(|error| {
                DatasetError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, error))
            })?
            .trim()
            .is_empty()
        {
            continue;
        } else {
            Some((line.as_slice(), record_info(&line)?))
        };
        // A session boundary (or EOF) closes the in-flight group; a group
        // closed short of its plan is flushed as-is.
        let boundary = match (&current, &record) {
            (Some((sid, _)), Some((_, info))) => sid.as_str() != info.session_id.as_str(),
            (Some(_), None) => true,
            (None, _) => false,
        };
        if boundary && let Some((_, group)) = current.take() {
            finish_group(group, filters, &mut selected)?;
        }
        let Some((line_bytes, info)) = record else {
            break;
        };
        // A boundary closed the previous group above, so an open group here is
        // the current session's.
        let group = match current {
            Some((_, ref mut group)) => group,
            None => {
                if remaining.is_empty() {
                    // The plan is complete: the oracle's `if not remaining:
                    // return` stops without consuming the next session.
                    break 'lines;
                }
                let keep = remaining.remove(info.session_id.as_str());
                &mut current
                    .insert((
                        info.session_id,
                        SessionGroup {
                            keep,
                            emitted: 0,
                            buffered: Vec::new(),
                        },
                    ))
                    .1
            }
        };
        let Some(keep) = group.keep else {
            continue;
        };
        if group.emitted >= keep {
            continue;
        }
        group.emitted += 1;
        if filters.is_identity() {
            // No reshaping filter: stamp and append the authored bytes now,
            // so the selected corpus is held once instead of once per row
            // plus once in the output buffer.
            stamp_recorded(line_bytes, info.stamped, &mut selected.lines);
            selected.lines.push(b'\n');
        } else {
            group.buffered.push(BufferedRecord {
                line: Bytes::copy_from_slice(line_bytes),
            });
        }
        if group.emitted == keep {
            // `islice(group, keep)` complete: yield without reading the rest
            // of the session, and stop entirely when the plan is done.
            if let Some((_, group)) = current.take() {
                finish_group(group, filters, &mut selected)?;
            }
            if remaining.is_empty() {
                break 'lines;
            }
        }
    }
    Ok(selected)
}

/// Close one planned group: account it, and emit its buffered rows when a
/// reshaping filter held them back.
///
/// Every emitted record carries `assistant_responses: "recorded"` when it does
/// not already (the oracle's `setdefault` in `iter_selected_records` —
/// Mooncake takes a row without it for a possibly incremental one and warns;
/// recorded is already the default, so replay semantics do not change). The
/// identity path stamps as it reads; the reshaping path stamps after
/// [`reshape_trajectory`], and a malformed record (no `messages` array) fails
/// the load like the oracle's KeyError propagating out of
/// `apply_screenshot_window`.
///
/// The identity path has already appended its records, so this only counts
/// them. A group closed short of its plan is emitted as-is.
fn finish_group(
    group: SessionGroup,
    filters: &HCuaPerfFilters,
    out: &mut SelectedTrace,
) -> Result<()> {
    if group.emitted == 0 {
        return Ok(());
    }
    // Only the first span of a session in the plan carries `keep`, so every
    // emitted group is a distinct session.
    out.sessions += 1;
    out.records += group.emitted as usize;
    if filters.is_identity() {
        return Ok(());
    }
    // A reshaping filter needs the record tree. The reshaped rows are
    // re-serialized, which is the byte sequence the Mooncake loader consumes.
    let mut records: Vec<Value> = group
        .buffered
        .iter()
        .map(|record| serde_json::from_slice(&record.line))
        .collect::<std::result::Result<_, _>>()
        .map_err(|error| DatasetError::Validation(format!("invalid trace record: {error}")))?;
    reshape_trajectory(&mut records, filters)?;
    for record in &mut records {
        if let Some(map) = record.as_object_mut() {
            map.entry("assistant_responses".to_owned())
                .or_insert_with(|| Value::String("recorded".to_owned()));
        }
    }
    for record in &records {
        serde_json::to_writer(&mut out.lines, record).map_err(|error| {
            DatasetError::Validation(format!("serializing trace record: {error}"))
        })?;
        out.lines.push(b'\n');
    }
    Ok(())
}

/// Apply the request-shaping filters to one trajectory's records, in place,
/// in the oracle's `reshape_trajectory` order: the screenshot window, then
/// the uuid cache, then the structured-output strip.
fn reshape_trajectory(records: &mut [Value], filters: &HCuaPerfFilters) -> Result<()> {
    if let Some(n) = filters.n_screenshots {
        apply_screenshot_window(records, n as usize)?;
    }
    if filters.uuid_cache {
        reference_repeated_screenshots(records)?;
    }
    if filters.disable_structured_output {
        for record in records.iter_mut() {
            drop_structured_output(record);
        }
    }
    Ok(())
}

/// Keep a screenshot's data in the first request carrying it; later requests
/// of the same trajectory send its uuid only (oracle
/// `reference_repeated_screenshots`). The walk covers every message whose
/// `content` is a list, of any role. A repeated part keeps every key and gets
/// `image_url: null` in place — byte-identical to the oracle's
/// `{**part, "image_url": None}` (position kept when the key exists, appended
/// when not): the oracle replaces the part because its window pass shares one
/// part object across records, while this port's window clones parts, so the
/// in-place insert cannot leak across records. The seen set reproduces the
/// oracle's Python set semantics through [`UuidKey`].
fn reference_repeated_screenshots(records: &mut [Value]) -> Result<()> {
    let mut seen: HashSet<UuidKey> = HashSet::new();
    for record in records.iter_mut() {
        let messages = messages_of_mut(record)?;
        for message in messages.iter_mut() {
            let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            for part in content.iter_mut() {
                let uuid = if is_image(part) {
                    part.get("uuid").filter(|uuid| !uuid.is_null())
                } else {
                    None
                };
                let Some(uuid) = uuid else { continue };
                let key = uuid_key(uuid)?;
                if seen.contains(&key) {
                    part["image_url"] = Value::Null;
                } else {
                    seen.insert(key);
                }
            }
        }
    }
    Ok(())
}

/// A screenshot `uuid` normalized to the oracle's Python set semantics: a
/// Python set accepts any hashable and compares the numeric tower by exact
/// value, so `7` dedups with `7.0` and `True` with `1` (`hash(True) ==
/// hash(1)`). serde_json's own `Value` hashing uses Rust equality (7 ≠ 7.0),
/// hence this wrapper. An integral float folds to its exact integer when
/// representable; a non-integral float keys by its bits. A JSON null uuid
/// never reaches the set (the oracle's `if image_uuid is None: continue`);
/// an array/object uuid is unhashable and the oracle's `uuid in seen`
/// raises `TypeError: unhashable type`, escaping `load_dataset`'s
/// `except (KeyError, ValueError, ZstdError)` arm — the load fails, so the
/// port rejects it the same way.
#[derive(PartialEq, Eq, Hash)]
enum UuidKey {
    Text(String),
    Int(i128),
    Float(u64),
}

fn uuid_key(uuid: &Value) -> Result<UuidKey> {
    match uuid {
        Value::String(text) => Ok(UuidKey::Text(text.clone())),
        Value::Bool(b) => Ok(UuidKey::Int(i128::from(*b as u8))),
        Value::Number(number) => {
            if let Some(n) = number.as_u64() {
                return Ok(UuidKey::Int(i128::from(n)));
            }
            if let Some(n) = number.as_i64() {
                return Ok(UuidKey::Int(i128::from(n)));
            }
            let f = number.as_f64().ok_or_else(|| {
                DatasetError::Validation(format!("h_cua_perf: unsupported numeric uuid {number}"))
            })?;
            // Fold integral floats to their exact integer; the range keeps
            // the `as i128` cast exact: -2^127 is i128::MIN itself (exactly
            // representable), and every integral float strictly below 2^127
            // is at most 2^127 - 2^74 (the f64 spacing just below 2^127),
            // inside i128::MAX.
            const TWO_POW_127: f64 = 170141183460469231731687303715884105728.0;
            if f.is_finite() && f.fract() == 0.0 && (-TWO_POW_127..TWO_POW_127).contains(&f) {
                return Ok(UuidKey::Int(f as i128));
            }
            Ok(UuidKey::Float(f.to_bits()))
        }
        other => Err(DatasetError::Validation(format!(
            "unhashable h_cua_perf screenshot uuid (Python AIPerf raises \
             TypeError: unhashable type): {other}"
        ))),
    }
}

/// Remove the guided-decoding keys from a record's extra body, and the body
/// once empty (oracle `drop_structured_output`). `tool_choice` and every
/// other key are kept. The pops are `shift_remove`, not `Map::remove`: under
/// `preserve_order` the latter is `swap_remove`, which would reorder the
/// surviving `extra` keys on the wire where Python's `dict.pop` keeps their
/// order. An `extra` that was already empty is deleted too; a non-object
/// `extra` is untouched.
fn drop_structured_output(record: &mut Value) {
    let empty = match record.get_mut("extra").and_then(Value::as_object_mut) {
        Some(extra) => {
            for key in STRUCTURED_OUTPUT_KEYS {
                extra.shift_remove(key);
            }
            extra.is_empty()
        }
        None => return,
    };
    if empty && let Some(map) = record.as_object_mut() {
        map.shift_remove("extra");
    }
}

/// Resize the screenshot window of every record of one trajectory, in place,
/// to its last `n_screenshots` slots (oracle `apply_screenshot_window`).
fn apply_screenshot_window(records: &mut [Value], n_screenshots: usize) -> Result<()> {
    let mut slots_per_record = Vec::with_capacity(records.len());
    for record in records.iter() {
        slots_per_record.push(screenshot_slots(messages_of(record)?));
    }
    for (start, stop) in history_segments(records, &slots_per_record) {
        window_segment(
            &mut records[start..stop],
            &slots_per_record[start..stop],
            n_screenshots,
        )?;
    }
    Ok(())
}

fn messages_of(record: &Value) -> Result<&Vec<Value>> {
    record
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| DatasetError::Validation("'messages'".to_owned()))
}

fn message_count(record: &Value) -> Result<usize> {
    Ok(messages_of(record)?.len())
}

/// Spans of records whose slot indexes refer to the same observations
/// (oracle `_history_segments`).
///
/// Message and slot counts only grow while a trajectory's history is
/// append-only, so a drop in either means the history was reset: the agent
/// compacted its context, or an auxiliary model was invoked under the same
/// session id. Slot indexes restart there, so windowing across the boundary
/// would restore a screenshot from before the reset into a slot that now
/// stands for a different observation.
fn history_segments(
    records: &[Value],
    slots_per_record: &[Vec<(usize, usize)>],
) -> Vec<(usize, usize)> {
    let mut segments = Vec::new();
    let mut start = 0;
    for idx in 1..records.len() {
        let slot_shrink = slots_per_record[idx].len() < slots_per_record[idx - 1].len();
        let message_shrink = match (
            message_count(&records[idx]),
            message_count(&records[idx - 1]),
        ) {
            (Ok(current), Ok(previous)) => current < previous,
            _ => false,
        };
        if slot_shrink || message_shrink {
            segments.push((start, idx));
            start = idx;
        }
    }
    segments.push((start, records.len()));
    segments
}

/// Window one segment (oracle `_window_segment`): collect each slot's first
/// image across the whole segment, then drop images older than the window and
/// restore placeholders inside it.
fn window_segment(
    records: &mut [Value],
    slots_per_record: &[Vec<(usize, usize)>],
    n_screenshots: usize,
) -> Result<()> {
    let mut images_by_slot: HashMap<usize, Value> = HashMap::new();
    for (record, slots) in records.iter().zip(slots_per_record) {
        let messages = messages_of(record)?;
        for (slot_idx, &(message_idx, part_idx)) in slots.iter().enumerate() {
            if let Some(part) = content_part(messages, message_idx, part_idx)
                && is_image(part)
            {
                images_by_slot
                    .entry(slot_idx)
                    .or_insert_with(|| part.clone());
            }
        }
    }
    for (record, slots) in records.iter_mut().zip(slots_per_record) {
        let first_kept = slots.len().saturating_sub(n_screenshots);
        for (slot_idx, &(message_idx, part_idx)) in slots.iter().enumerate() {
            // Reads hit the live, possibly already spliced content exactly
            // like the oracle's (parts, part_idx) references; an index shifted
            // out of range by an earlier splice is skipped where the oracle
            // would crash (unreachable on the published record shape).
            let image_now = part_snapshot(record, message_idx, part_idx).map(|p| is_image(&p));
            match image_now {
                Some(true) if slot_idx < first_kept => {
                    let messages = messages_of_mut(record)?;
                    let content = messages[message_idx]
                        .get_mut("content")
                        .and_then(Value::as_array_mut)
                        .ok_or_else(|| DatasetError::Validation("'content'".to_owned()))?;
                    drop_screenshot(content, part_idx);
                }
                Some(false) if slot_idx >= first_kept => {
                    if let Some(image) = images_by_slot.get(&slot_idx) {
                        let messages = messages_of_mut(record)?;
                        let content = messages[message_idx]
                            .get_mut("content")
                            .and_then(Value::as_array_mut)
                            .ok_or_else(|| DatasetError::Validation("'content'".to_owned()))?;
                        restore_screenshot(content, part_idx, image);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn content_part(messages: &[Value], message_idx: usize, part_idx: usize) -> Option<&Value> {
    messages
        .get(message_idx)?
        .get("content")?
        .as_array()?
        .get(part_idx)
}

/// Clone the live part for the window pass's is-image read; the mutation
/// paths then re-borrow the record mutably.
fn part_snapshot(record: &Value, message_idx: usize, part_idx: usize) -> Option<Value> {
    messages_of(record)
        .ok()?
        .get(message_idx)?
        .get("content")?
        .as_array()?
        .get(part_idx)
        .cloned()
}

fn messages_of_mut(record: &mut Value) -> Result<&mut Vec<Value>> {
    record
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| DatasetError::Validation("'messages'".to_owned()))
}

/// A slot is a screenshot part, or the placeholder standing for a dropped
/// one, in any observation message (oracle `screenshot_slots`). Slots are
/// `(message index, part index)` into the record's `messages` array.
fn screenshot_slots(messages: &[Value]) -> Vec<(usize, usize)> {
    let mut slots = Vec::new();
    for (message_idx, message) in messages.iter().enumerate() {
        let is_observation = message
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| SCREENSHOT_ROLES.contains(&role));
        if !is_observation {
            continue;
        }
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (part_idx, part) in content.iter().enumerate() {
            if is_image(part)
                || part
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.contains(IMAGE_PLACEHOLDER))
            {
                slots.push((message_idx, part_idx));
            }
        }
    }
    slots
}

fn is_image(part: &Value) -> bool {
    part.get("type").and_then(Value::as_str) == Some("image_url")
}

/// Replace a screenshot by the placeholder, merged into the text parts
/// surrounding it (oracle `drop_screenshot`).
fn drop_screenshot(parts: &mut Vec<Value>, part_idx: usize) {
    let before = text_part(parts, part_idx.wrapping_sub(1), part_idx != 0);
    let after = text_part(parts, part_idx + 1, true);
    let start = if before.is_none() {
        part_idx
    } else {
        part_idx - 1
    };
    let end = if after.is_none() {
        part_idx + 1
    } else {
        part_idx + 2
    };
    let merged = format!(
        "{}{}{}",
        before.unwrap_or_default(),
        IMAGE_OMITTED_TEXT,
        after.unwrap_or_default()
    );
    parts.splice(
        start..end.min(parts.len()),
        [serde_json::json!({"type": "text", "text": merged})],
    );
}

/// Split a placeholder text part back into text, screenshot and text (oracle
/// `_restore_screenshot`). Empty sides are dropped: the placeholder often
/// begins or ends its text part, and a zero-length text part is a malformed
/// content part on the wire.
fn restore_screenshot(parts: &mut Vec<Value>, part_idx: usize, image: &Value) {
    let Some(text) = parts
        .get(part_idx)
        .and_then(|part| part.get("text"))
        .and_then(Value::as_str)
    else {
        return;
    };
    let marker = if text.contains(IMAGE_OMITTED_TEXT) {
        IMAGE_OMITTED_TEXT
    } else {
        IMAGE_PLACEHOLDER
    };
    let (before, after) = text.split_once(marker).unwrap_or((text, ""));
    let mut replacement = Vec::with_capacity(3);
    if !before.is_empty() {
        replacement.push(serde_json::json!({"type": "text", "text": before}));
    }
    replacement.push(image.clone());
    if !after.is_empty() {
        replacement.push(serde_json::json!({"type": "text", "text": after}));
    }
    parts.splice(part_idx..part_idx + 1, replacement);
}

/// The text of a `type: "text"` part at `index`, when in range.
fn text_part(parts: &[Value], index: usize, in_range: bool) -> Option<String> {
    if !in_range {
        return None;
    }
    let part = parts.get(index)?;
    if part.get("type").and_then(Value::as_str) != Some("text") {
        return None;
    }
    part.get("text").and_then(Value::as_str).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::fixtures::{image, record, trajectory};
    use super::*;
    use serde_json::json;

    fn image_slots(record: &Value) -> Vec<usize> {
        let messages = record["messages"].as_array().unwrap();
        screenshot_slots(messages)
            .iter()
            .enumerate()
            .filter(|(_, slot)| is_image(&messages[slot.0]["content"][slot.1]))
            .map(|(idx, _)| idx)
            .collect()
    }

    fn turns() -> Vec<(String, u64)> {
        vec![
            ("traj-a".into(), 3),
            ("traj-b".into(), 1),
            ("traj-c".into(), 2),
            ("traj-d".into(), 4),
        ]
    }

    // ---- select_trace_lengths reference vectors (goldens captured from the Python oracle at a8e3dc7c, goldens/selection.json) ----

    #[test]
    fn defaults_keep_everything_in_file_order() {
        assert_eq!(
            select_trace_lengths(&HCuaPerfFilters::default(), &turns(), None).unwrap(),
            turns()
        );
    }

    #[test]
    fn min_length_drops_short_trajectories() {
        let plan = select_trace_lengths(
            &HCuaPerfFilters {
                min_trace_length: 2,
                ..Default::default()
            },
            &turns(),
            None,
        )
        .unwrap();
        assert_eq!(
            plan,
            vec![
                ("traj-a".to_owned(), 3),
                ("traj-c".to_owned(), 2),
                ("traj-d".to_owned(), 4)
            ]
        );
    }

    #[test]
    fn max_length_truncates() {
        let plan = select_trace_lengths(
            &HCuaPerfFilters {
                max_trace_length: Some(2),
                ..Default::default()
            },
            &turns(),
            None,
        )
        .unwrap();
        assert_eq!(
            plan,
            vec![
                ("traj-a".to_owned(), 2),
                ("traj-b".to_owned(), 1),
                ("traj-c".to_owned(), 2),
                ("traj-d".to_owned(), 2)
            ]
        );
    }

    #[test]
    fn first_n_applies_after_eligibility() {
        let plan = select_trace_lengths(
            &HCuaPerfFilters {
                min_trace_length: 2,
                ..Default::default()
            },
            &turns(),
            Some(2),
        )
        .unwrap();
        assert_eq!(
            plan,
            vec![("traj-a".to_owned(), 3), ("traj-c".to_owned(), 2)]
        );
    }

    #[test]
    fn nothing_eligible_raises() {
        let error = select_trace_lengths(
            &HCuaPerfFilters {
                min_trace_length: 10,
                ..Default::default()
            },
            &turns(),
            None,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("No trajectory has 10+"),
            "{error}"
        );
    }

    #[test]
    fn avg_length_scales_every_trajectory_by_one_factor() {
        // Oracle golden: [3, 1, 2, 4] scaled by 0.75 rounds to [2, 1, 2, 3]
        // (mean 2.0); any smaller factor rounds 2 -> 1 and drops the mean
        // below 2.
        let plan = select_trace_lengths(
            &HCuaPerfFilters {
                avg_trace_length: Some(2.0),
                ..Default::default()
            },
            &turns(),
            None,
        )
        .unwrap();
        assert_eq!(
            plan,
            vec![
                ("traj-a".to_owned(), 2),
                ("traj-b".to_owned(), 1),
                ("traj-c".to_owned(), 2),
                ("traj-d".to_owned(), 3)
            ]
        );
    }

    // ---- fit_lengths (oracle TestFitLengths + tie-sensitive goldens) ----

    #[test]
    fn mean_already_below_target_is_untouched() {
        assert_eq!(fit_lengths(&[1, 2, 3], 5.0, 1), vec![1, 2, 3]);
    }

    #[test]
    fn floor_is_never_crossed() {
        assert_eq!(fit_lengths(&[10, 10, 10], 1.0, 3), vec![3, 3, 3]);
    }

    #[test]
    fn bisection_and_rounding_match_the_oracle() {
        // Goldens captured from the Python oracle at a8e3dc7c. For [8, 2] at average 3, bisection reaches the exact 4.5 tie at
        // factor 9/16. The complete bisection and CPython half-to-even rounding
        // produce the reference result [5, 1].
        assert_eq!(fit_lengths(&[8, 2], 3.0, 1), vec![5, 1]);
        assert_eq!(fit_lengths(&[100, 200], 7.0, 1), vec![5, 9]);
        assert_eq!(fit_lengths(&[5], 1.5, 1), vec![2]);
        assert_eq!(fit_lengths(&[5, 5, 5], 2.0, 1), vec![2, 2, 2]);
        // statistics.mean([1, 2, 2]) == 5/3 as binary64: the guard is `<=`,
        // so the exact-boundary average leaves the lengths untouched.
        assert_eq!(fit_lengths(&[1, 2, 2], 5.0 / 3.0, 1), vec![1, 2, 2]);
    }

    #[test]
    fn python_round_is_half_to_even() {
        assert_eq!(python_round(0.5), 0);
        assert_eq!(python_round(1.5), 2);
        assert_eq!(python_round(2.5), 2);
        assert_eq!(python_round(3.5), 4);
        assert_eq!(python_round(4.5), 4);
        assert_eq!(python_round(0.49999999999999994), 0);
        assert_eq!(python_round(0.5000000000000001), 1);
        assert_eq!(python_round(2.675 * 100.0 / 100.0), 3);
    }

    // ---- iter_selected_records / streaming reader (oracle
    // TestIterSelectedRecords) ----

    fn write_trace(dir: &Path, records: &[Value]) -> std::path::PathBuf {
        let path = dir.join("trace.jsonl");
        let mut bytes = Vec::new();
        for record in records {
            bytes.extend_from_slice(serde_json::to_string(record).unwrap().as_bytes());
            bytes.push(b'\n');
        }
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// Decode a selected trace's records for assertions.
    fn selected_values(selected: &SelectedTrace) -> Vec<Value> {
        selected
            .lines
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect()
    }

    #[test]
    fn identity_filters_forward_the_authored_record_bytes() {
        // With no reshaping filter the reader must hand the Mooncake loader
        // the authored record bytes with only the `assistant_responses` stamp
        // appended. A `Value` round trip would normalize the spacing below, so
        // this pins the byte path rather than merely its JSON meaning.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        let authored = "{ \"session_id\" : \"traj-a\", \"messages\": [ \
                        {\"role\":\"user\",\"content\":\"hi\"} ], \"output_length\": 10 }";
        std::fs::write(&path, format!("{authored}\n")).unwrap();
        let plan = vec![("traj-a".to_owned(), 1)];
        let out = read_selected_trace(&path, &plan, &HCuaPerfFilters::default()).unwrap();
        assert_eq!(
            String::from_utf8(out.lines).unwrap(),
            format!(
                "{},\"assistant_responses\":\"recorded\"}}\n",
                authored.trim_end_matches('}')
            )
        );
        assert_eq!((out.records, out.sessions), (1, 1));
    }

    #[test]
    fn escaped_session_id_loads_through_the_value_path() {
        // A `session_id` carrying a JSON escape cannot be borrowed, so the
        // header scan's `&str` read fails; the reader must fall back to the
        // `Value` path instead of rejecting the row. The published corpus is
        // SHA-pinned with plain ids, but `--input-file` accepts a
        // user-authored manifest and trace, where an escaped id is valid.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        // The id is written as a JSON unicode escape for '-'. The backslash is
        // built from its byte value so this source file carries no escape
        // sequence of its own.
        let line = format!(
            r#"{{"session_id":"traj{}u002da","messages":[{{"role":"user","content":"hi"}}]}}"#,
            char::from(0x5c)
        );
        std::fs::write(&path, format!("{line}\n")).unwrap();
        let plan = vec![("traj-a".to_owned(), 1)];
        let out = read_selected_trace(&path, &plan, &HCuaPerfFilters::default()).unwrap();
        let values = selected_values(&out);
        assert_eq!(values.len(), 1);
        assert_eq!(values[0]["session_id"], json!("traj-a"));
        assert_eq!((out.records, out.sessions), (1, 1));
    }

    #[test]
    fn yields_planned_prefixes_in_file_order() {
        let dir = tempfile::tempdir().unwrap();
        let records: Vec<Value> = turns()
            .iter()
            .flat_map(|(sid, n)| trajectory(sid, *n))
            .collect();
        let path = write_trace(dir.path(), &records);
        let plan = vec![("traj-a".to_owned(), 2), ("traj-c".to_owned(), 2)];
        let out = selected_values(
            &read_selected_trace(&path, &plan, &HCuaPerfFilters::default()).unwrap(),
        );
        let pairs: Vec<(&str, u64)> = out
            .iter()
            .map(|r| {
                (
                    r["session_id"].as_str().unwrap(),
                    r["output_length"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            pairs,
            [
                ("traj-a", 10),
                ("traj-a", 11),
                ("traj-c", 10),
                ("traj-c", 11)
            ]
        );
    }

    #[test]
    fn stops_reading_after_the_last_planned_trajectory() {
        // Oracle `test_stops_reading_after_the_last_planned_trajectory`: the
        // consumed record sequence must be exactly traj-a x3 then traj-b x1 —
        // traj-c/traj-d are never touched. Counting consumes on the
        // `BufRead` boundary measures the exact bytes the loop pulled
        // regardless of its internal buffering.
        struct Counting<R> {
            inner: R,
            consumed: usize,
        }
        impl<R: std::io::Read> std::io::Read for Counting<R> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.inner.read(buf)
            }
        }
        impl<R: BufRead> BufRead for Counting<R> {
            fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
                self.inner.fill_buf()
            }
            fn consume(&mut self, amount: usize) {
                self.consumed += amount;
                self.inner.consume(amount);
            }
        }

        let records: Vec<Value> = turns()
            .iter()
            .flat_map(|(sid, n)| trajectory(sid, *n))
            .collect();
        let mut bytes = Vec::new();
        let mut record_offsets = Vec::new();
        for record in &records {
            record_offsets.push(bytes.len());
            bytes.extend_from_slice(serde_json::to_string(record).unwrap().as_bytes());
            bytes.push(b'\n');
        }
        // traj-a has 3 records, then traj-b's first record starts at
        // record_offsets[3]; the reader must stop exactly at the end of that
        // line (traj-b has 1 record, so the file's next line is never read).
        let want_consumed = record_offsets[4];
        let mut reader = Counting {
            inner: BufReader::new(std::io::Cursor::new(bytes)),
            consumed: 0,
        };
        let plan = vec![("traj-a".to_owned(), 3), ("traj-b".to_owned(), 1)];
        let out = read_selected_stream(&mut reader, &plan, &HCuaPerfFilters::default()).unwrap();
        let values = selected_values(&out);
        let sessions: Vec<&str> = values
            .iter()
            .map(|r| r["session_id"].as_str().unwrap())
            .collect();
        assert_eq!(sessions, ["traj-a", "traj-a", "traj-a", "traj-b"]);
        assert_eq!(reader.consumed, want_consumed);
    }

    #[test]
    fn every_universal_newline_frames_a_record() {
        // The oracle iterates a text-mode file, so `\n`, `\r\n` and a lone
        // `\r` all delimit records. Framing on LF only would merge a
        // CR-separated pair into one buffer and reject it as invalid JSON.
        let records = trajectory("traj-a", 2);
        let plan = vec![("traj-a".to_owned(), 2)];
        for separator in ["\n", "\r\n", "\r"] {
            let mut bytes = Vec::new();
            for record in &records {
                bytes.extend_from_slice(serde_json::to_string(record).unwrap().as_bytes());
                bytes.extend_from_slice(separator.as_bytes());
            }
            let mut reader = BufReader::new(std::io::Cursor::new(bytes));
            let out = read_selected_stream(&mut reader, &plan, &HCuaPerfFilters::default())
                .unwrap_or_else(|error| panic!("{separator:?} framing: {error}"));
            assert_eq!(out.records, 2, "{separator:?} framing");
            let values = selected_values(&out);
            let sessions: Vec<&str> = values
                .iter()
                .map(|record| record["session_id"].as_str().unwrap())
                .collect();
            assert_eq!(sessions, ["traj-a", "traj-a"], "{separator:?} framing");
        }
    }

    #[test]
    fn short_group_is_accepted_silently() {
        // The manifest plans 5 but the file carries 2: the oracle's islice
        // yields the short group without an error.
        let dir = tempfile::tempdir().unwrap();
        let records = trajectory("traj-a", 2);
        let path = write_trace(dir.path(), &records);
        let plan = vec![("traj-a".to_owned(), 5)];
        let out = read_selected_trace(&path, &plan, &HCuaPerfFilters::default()).unwrap();
        assert_eq!(out.records, 2);
    }

    #[test]
    fn noncontiguous_reappearance_is_skipped() {
        // A session id returning after another session is a fresh group whose
        // plan entry was already popped; its later span is skipped.
        let dir = tempfile::tempdir().unwrap();
        let mut records = trajectory("traj-a", 2);
        records.extend(trajectory("traj-b", 1));
        records.extend(trajectory("traj-a", 2));
        let path = write_trace(dir.path(), &records);
        let plan = vec![("traj-a".to_owned(), 2), ("traj-b".to_owned(), 1)];
        let out = read_selected_trace(&path, &plan, &HCuaPerfFilters::default()).unwrap();
        let values = selected_values(&out);
        let steps: Vec<u64> = values
            .iter()
            .map(|r| r["output_length"].as_u64().unwrap())
            .collect();
        assert_eq!(steps, [10, 11, 10]);
    }

    #[test]
    fn marks_every_row_recorded_for_mooncake() {
        // Oracle `test_marks_every_row_recorded_for_mooncake`: every selected
        // row carries `assistant_responses: "recorded"` so Mooncake's
        // implicit-delta heuristic never fires on windowed h_cua_perf rows.
        let dir = tempfile::tempdir().unwrap();
        let records: Vec<Value> = turns()
            .iter()
            .flat_map(|(sid, n)| trajectory(sid, *n))
            .collect();
        let path = write_trace(dir.path(), &records);
        let plan = vec![("traj-a".to_owned(), 2)];
        let out = read_selected_trace(&path, &plan, &HCuaPerfFilters::default()).unwrap();
        let values = selected_values(&out);
        let stamped: Vec<&str> = values
            .iter()
            .map(|r| r["assistant_responses"].as_str().unwrap())
            .collect();
        assert_eq!(stamped, ["recorded", "recorded"]);
    }

    #[test]
    fn an_authored_assistant_responses_is_kept() {
        // The stamp is a setdefault: a row that already carries the key —
        // even an explicit null — is yielded untouched.
        let dir = tempfile::tempdir().unwrap();
        let mut live = trajectory("traj-a", 1);
        live[0]["assistant_responses"] = json!("live");
        let mut null = trajectory("traj-b", 1);
        null[0]["assistant_responses"] = Value::Null;
        let records = [live, null].concat();
        let path = write_trace(dir.path(), &records);
        let plan = vec![("traj-a".to_owned(), 1), ("traj-b".to_owned(), 1)];
        let out = read_selected_trace(&path, &plan, &HCuaPerfFilters::default()).unwrap();
        let values = selected_values(&out);
        assert_eq!(values[0]["assistant_responses"], json!("live"));
        assert_eq!(values[1]["assistant_responses"], Value::Null);
    }

    // ---- Screenshot-window reference vectors (goldens captured from the Python oracle at a8e3dc7c, goldens/window.json) ----

    #[test]
    fn slots_span_user_and_tool_observations() {
        let rec = record("traj", 2, None, None);
        let messages = rec["messages"].as_array().unwrap();
        let roles: Vec<&str> = screenshot_slots(messages)
            .iter()
            .map(|&(m, _)| messages[m]["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "tool", "tool"]);
    }

    #[test]
    fn window_of_one_is_a_no_op_on_the_source() {
        let mut records = vec![
            record("traj", 0, None, None),
            record("traj", 1, None, None),
            record("traj", 2, None, None),
        ];
        let untouched = records.clone();
        apply_screenshot_window(&mut records, 1).unwrap();
        assert_eq!(records, untouched);
    }

    #[test]
    fn wider_window_restores_earlier_screenshots() {
        let mut records = vec![
            record("traj", 0, None, None),
            record("traj", 1, None, None),
            record("traj", 2, None, None),
        ];
        apply_screenshot_window(&mut records, 2).unwrap();
        let slots: Vec<Vec<usize>> = records.iter().map(image_slots).collect();
        assert_eq!(slots, [vec![0], vec![0, 1], vec![1, 2]]);
        let messages = records[2]["messages"].as_array().unwrap();
        let slot = screenshot_slots(messages)[1];
        let part = &messages[slot.0]["content"][slot.1];
        assert_eq!(*part, image("traj", 1));
        assert_eq!(
            messages[slot.0]["content"][slot.1 - 1],
            json!({"type": "text", "text": "obs 1 before"})
        );
        assert_eq!(
            messages[slot.0]["content"][slot.1 + 1],
            json!({"type": "text", "text": "obs 1 after"})
        );
    }

    #[test]
    fn window_does_not_restore_across_a_history_reset() {
        let mut records = vec![
            record("traj", 0, None, None),
            record("traj", 1, None, None),
            record("traj", 2, None, None),
        ];
        records.extend([
            record("traj-reset", 0, None, None),
            record("traj-reset", 1, None, None),
        ]);
        apply_screenshot_window(&mut records, 3).unwrap();
        let slots: Vec<Vec<usize>> = records.iter().map(image_slots).collect();
        assert_eq!(
            slots,
            [vec![0], vec![0, 1], vec![0, 1, 2], vec![0], vec![0, 1]]
        );
        let messages = records[4]["messages"].as_array().unwrap();
        let slot = screenshot_slots(messages)[0];
        assert_eq!(messages[slot.0]["content"][slot.1], image("traj-reset", 0));
    }

    #[test]
    fn restored_screenshot_leaves_no_empty_text_parts() {
        let system = json!({"role": "system", "content": "sys"});
        let placeholder = json!({"type": "text", "text": IMAGE_OMITTED_TEXT});
        let mut records = vec![
            json!({"messages": [system.clone(), {"role": "user", "content": [image("traj", 0)]}]}),
            json!({"messages": [
                system,
                {"role": "user", "content": [placeholder]},
                {"role": "user", "content": [image("traj", 1)]},
            ]}),
        ];
        apply_screenshot_window(&mut records, 2).unwrap();
        assert_eq!(
            records[1]["messages"][1]["content"],
            json!([image("traj", 0)])
        );
    }

    #[test]
    fn narrower_window_drops_screenshots() {
        let mut records = vec![record("traj", 2, Some(&[0, 1, 2]), None)];
        apply_screenshot_window(&mut records, 1).unwrap();
        assert_eq!(image_slots(&records[0]), vec![2]);
        let first_user = &records[0]["messages"][1]["content"];
        assert_eq!(
            *first_user,
            json!([{
                "type": "text",
                "text": format!("obs 0 before{IMAGE_OMITTED_TEXT}obs 0 after"),
            }])
        );
    }

    #[test]
    fn drop_screenshot_merges_neighbouring_text() {
        let mut parts = vec![
            json!({"type": "text", "text": "a"}),
            image("traj", 0),
            json!({"type": "text", "text": "b"}),
        ];
        drop_screenshot(&mut parts, 1);
        assert_eq!(
            parts,
            vec![json!({"type": "text", "text": format!("a{IMAGE_OMITTED_TEXT}b")})]
        );
        assert!(
            parts[0]["text"]
                .as_str()
                .unwrap()
                .contains(IMAGE_PLACEHOLDER)
        );

        let mut parts = vec![image("traj", 0)];
        drop_screenshot(&mut parts, 0);
        assert_eq!(
            parts,
            vec![json!({"type": "text", "text": IMAGE_OMITTED_TEXT})]
        );
    }

    // ---- Request shaping ----

    /// Oracle `_references`: `(slot, carries its data)` of every image part
    /// still in the record, in slot order. The carries-data probe uses `get`
    /// rather than indexing: `part["image_url"]` is Null for a MISSING key
    /// too, and a reference must carry the key with a null value.
    fn references(record: &Value) -> Vec<(usize, bool)> {
        let messages = record["messages"].as_array().unwrap();
        screenshot_slots(messages)
            .iter()
            .enumerate()
            .filter(|(_, slot)| is_image(&messages[slot.0]["content"][slot.1]))
            .map(|(slot_idx, slot)| {
                (
                    slot_idx,
                    matches!(
                        messages[slot.0]["content"][slot.1].get("image_url"),
                        Some(value) if !value.is_null()
                    ),
                )
            })
            .collect()
    }

    #[test]
    fn uuid_cache_sends_each_screenshot_in_full_once_per_trajectory() {
        // Oracle
        // `test_uuid_cache_sends_each_screenshot_in_full_once_per_trajectory`,
        // including the cross-trajectory case: the
        // fixture's uuid namespace is per-slot (`{slot:016x}`), so traj-b's
        // first screenshot reuses traj-a slot 0's uuid and must still go out
        // in full — the seen set resets per trajectory.
        let dir = tempfile::tempdir().unwrap();
        let records: Vec<Value> = turns()
            .iter()
            .flat_map(|(sid, n)| trajectory(sid, *n))
            .collect();
        let path = write_trace(dir.path(), &records);
        let filters = HCuaPerfFilters {
            n_screenshots: Some(2),
            uuid_cache: true,
            ..Default::default()
        };
        let plan = vec![("traj-a".to_owned(), 3), ("traj-b".to_owned(), 1)];
        let out = selected_values(&read_selected_trace(&path, &plan, &filters).unwrap());
        let seen: Vec<Vec<(usize, bool)>> = out.iter().map(references).collect();
        assert_eq!(
            seen,
            [
                vec![(0, true)],
                vec![(0, false), (1, true)],
                vec![(1, false), (2, true)],
                vec![(0, true)],
            ]
        );
        // The reference keeps every key of the part with `image_url` null.
        let messages = out[1]["messages"].as_array().unwrap();
        let (m, p) = screenshot_slots(messages)[0];
        assert_eq!(
            messages[m]["content"][p],
            json!({
                "type": "image_url",
                "image_url": null,
                "uuid": image("traj-a", 0)["uuid"],
            })
        );
    }

    #[test]
    fn uuid_cache_dedups_regardless_of_role_and_without_a_window() {
        // The oracle walks every message whose content is a list, of any
        // role — not only the observation roles — and the knob applies even
        // without n_screenshots.
        let repeated = || {
            json!({
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,x"},
                "uuid": "0000000000000000",
            })
        };
        let mut records = vec![
            json!({"session_id": "s", "messages": [
                {"role": "assistant", "content": [repeated()]},
            ]}),
            json!({"session_id": "s", "messages": [
                {"role": "assistant", "content": [repeated()]},
            ]}),
        ];
        reference_repeated_screenshots(&mut records).unwrap();
        assert_eq!(
            records[0]["messages"][0]["content"][0]["image_url"],
            json!({"url": "data:image/png;base64,x"})
        );
        assert_eq!(
            records[1]["messages"][0]["content"][0],
            json!({
                "type": "image_url",
                "image_url": null,
                "uuid": "0000000000000000",
            })
        );
    }

    #[test]
    fn uuid_cache_leaves_parts_without_a_uuid_untouched() {
        // No uuid key, and an explicit null uuid, are never replaced and
        // never enter the seen set (the oracle's `if image_uuid is None`).
        let bare = json!({"type": "image_url", "image_url": {"url": "data:1"}});
        let null_uuid = json!({"type": "image_url", "image_url": {"url": "data:2"}, "uuid": null});
        let mut records = vec![json!({"session_id": "s", "messages": [
            {"role": "user", "content": [bare.clone(), null_uuid.clone()]},
        ]})];
        records.push(json!({"session_id": "s", "messages": [
            {"role": "user", "content": [bare.clone(), null_uuid.clone()]},
        ]}));
        reference_repeated_screenshots(&mut records).unwrap();
        for record in &records {
            assert_eq!(record["messages"][0]["content"][0], bare);
            assert_eq!(record["messages"][0]["content"][1], null_uuid);
        }
    }

    #[test]
    fn uuid_cache_dedups_across_the_python_numeric_tower() {
        // The oracle's Python set compares the numeric tower by exact value
        // (7 == 7.0) and folds bools into it (True == 1, hash(True) ==
        // hash(1)): each repeat is sent as its uuid with image_url null.
        // serde_json's own Value hashing would treat 7 and 7.0 as distinct,
        // so the seen set keys on the normalized UuidKey.
        let with_uuid = |uuid: Value| {
            json!({
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,x"},
                "uuid": uuid,
            })
        };
        let mut records = vec![
            json!({"session_id": "s", "messages": [{"role": "user", "content": [with_uuid(json!(7))]}]}),
            json!({"session_id": "s", "messages": [{"role": "user", "content": [with_uuid(json!(7.0))]}]}),
            json!({"session_id": "s", "messages": [{"role": "user", "content": [with_uuid(json!(true))]}]}),
            json!({"session_id": "s", "messages": [{"role": "user", "content": [with_uuid(json!(1))]}]}),
            json!({"session_id": "s", "messages": [{"role": "user", "content": [with_uuid(json!(8))]}]}),
        ];
        reference_repeated_screenshots(&mut records).unwrap();
        let carries_data: Vec<bool> = records
            .iter()
            .map(|r| !r["messages"][0]["content"][0]["image_url"].is_null())
            .collect();
        assert_eq!(carries_data, [true, false, true, false, true]);
        // The reference keeps the part's own uuid value untouched.
        assert_eq!(records[1]["messages"][0]["content"][0]["uuid"], json!(7.0));
        assert_eq!(records[3]["messages"][0]["content"][0]["uuid"], json!(1));
        // Distinct towers never merge: a string "7" is not the number 7.
        let mut records = vec![
            json!({"session_id": "s", "messages": [{"role": "user", "content": [with_uuid(json!("7"))]}]}),
            json!({"session_id": "s", "messages": [{"role": "user", "content": [with_uuid(json!(7))]}]}),
        ];
        reference_repeated_screenshots(&mut records).unwrap();
        assert!(!records[1]["messages"][0]["content"][0]["image_url"].is_null());
    }

    #[test]
    fn uuid_cache_rejects_an_unhashable_uuid_like_the_oracle() {
        // A list/dict uuid makes the oracle's `uuid in seen` raise TypeError
        // (unhashable type), which escapes load_dataset's
        // `except (KeyError, ValueError, ZstdError)` arm: the load fails.
        for bad in [json!(["x"]), json!({"x": 1})] {
            let mut records = vec![json!({"session_id": "s", "messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:x"}, "uuid": bad},
                ]},
            ]})];
            let error = reference_repeated_screenshots(&mut records).unwrap_err();
            assert!(
                error.to_string().contains("unhashable"),
                "the oracle's TypeError shape: {error}"
            );
        }
    }

    #[test]
    fn disable_structured_output_keeps_tool_choice() {
        // Oracle `test_disable_structured_output_keeps_tool_choice`.
        let mut record = json!({
            "extra": {
                "tool_choice": "auto",
                "response_format": {"type": "json_object"},
                "structured_outputs": {"json": {"type": "object"}},
            }
        });
        drop_structured_output(&mut record);
        assert_eq!(record, json!({"extra": {"tool_choice": "auto"}}));
    }

    #[test]
    fn disable_structured_output_preserves_the_surviving_key_order() {
        // Python's dict.pop keeps the remaining keys' order; `shift_remove`
        // matches it where `Map::remove` (`swap_remove` under preserve_order)
        // would move the last key into each popped slot. The serialized wire
        // order is the observable: a, b, c — not a, c, b.
        let mut record = json!({
            "extra": {
                "a": 1,
                "response_format": {"type": "json_object"},
                "b": 2,
                "structured_outputs": {"json": {"type": "object"}},
                "c": 3,
            }
        });
        drop_structured_output(&mut record);
        let wire = serde_json::to_string(&record["extra"]).unwrap();
        assert_eq!(wire, r#"{"a":1,"b":2,"c":3}"#);
    }

    #[test]
    fn disable_structured_output_deletes_an_emptied_extra() {
        // Once the pops leave no keys the whole body goes, including an
        // `extra` that was already empty; a non-object `extra` is untouched.
        let mut only =
            json!({"session_id": "s", "extra": {"response_format": {"type": "json_object"}}});
        drop_structured_output(&mut only);
        assert_eq!(only, json!({"session_id": "s"}));

        let mut already_empty = json!({"session_id": "s", "extra": {}});
        drop_structured_output(&mut already_empty);
        assert_eq!(already_empty, json!({"session_id": "s"}));

        let mut scalar = json!({"session_id": "s", "extra": "weird"});
        drop_structured_output(&mut scalar);
        assert_eq!(scalar, json!({"session_id": "s", "extra": "weird"}));

        let mut absent = json!({"session_id": "s"});
        drop_structured_output(&mut absent);
        assert_eq!(absent, json!({"session_id": "s"}));
    }

    #[test]
    fn reshape_runs_window_then_uuid_cache_then_structured_output_strip() {
        // The oracle's order matters: the window restores an earlier
        // screenshot into the record (slot 0 in record 1 below), and only the
        // dedup that runs after it can turn that restored occurrence into a
        // uuid reference.
        let mut records = vec![record("traj", 0, None, None), record("traj", 1, None, None)];
        for record in &mut records {
            record["extra"] = json!({
                "response_format": {"type": "json_object"},
                "tool_choice": "auto",
            });
        }
        let filters = HCuaPerfFilters {
            n_screenshots: Some(2),
            uuid_cache: true,
            disable_structured_output: true,
            ..Default::default()
        };
        reshape_trajectory(&mut records, &filters).unwrap();
        let seen: Vec<Vec<(usize, bool)>> = records.iter().map(references).collect();
        assert_eq!(seen, [vec![(0, true)], vec![(0, false), (1, true)]]);
        for record in &records {
            assert_eq!(record["extra"], json!({"tool_choice": "auto"}));
        }
    }

    // ---- filters (oracle TestFilters) ----

    #[test]
    fn string_values_from_the_cli_are_coerced() {
        let options: Map<String, Value> = serde_json::from_value(json!({
            "n_screenshots": "3",
            "avg_trace_length": "20",
        }))
        .unwrap();
        let filters = HCuaPerfFilters::parse(&options).unwrap();
        assert_eq!(filters.n_screenshots, Some(3));
        assert_eq!(filters.avg_trace_length, Some(20.0));
    }

    #[test]
    fn max_length_below_min_length_is_rejected() {
        let options: Map<String, Value> = serde_json::from_value(json!({
            "min_trace_length": "3",
            "max_trace_length": "2",
            "avg_trace_length": "1",
        }))
        .unwrap();
        let error = HCuaPerfFilters::parse(&options).unwrap_err();
        assert!(
            error.to_string().contains("below min_trace_length"),
            "{error}"
        );
    }

    #[test]
    fn unknown_keys_are_rejected_listing_supported_keys() {
        let options: Map<String, Value> =
            serde_json::from_value(json!({"screenshots": "3"})).unwrap();
        let error = HCuaPerfFilters::parse(&options).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("supported keys: n_screenshots, min_trace_length, max_trace_length, avg_trace_length, uuid_cache, disable_structured_output"),
            "{message}"
        );
        assert!(message.contains("screenshots"), "{message}");
    }

    #[test]
    fn defaults_match_trace_processor() {
        assert_eq!(HCuaPerfFilters::default().min_trace_length, 1);
    }

    #[test]
    fn invalid_filter_values_are_rejected() {
        for (key, value) in [
            ("n_screenshots", json!("0")),
            ("n_screenshots", json!("x")),
            ("n_screenshots", json!("2.5")), // non-integral (oracle rejects)
            ("n_screenshots", json!(2.5)),
            ("n_screenshots", json!("2e0")), // exponent spelling (oracle rejects)
            ("n_screenshots", json!("1E2")),
            ("n_screenshots", json!("2.")),     // bare trailing dot
            ("n_screenshots", json!("1__000")), // doubled underscore: Python syntax error
            ("n_screenshots", json!("_1")),     // leading underscore
            ("n_screenshots", json!(true)),     // bools never coerce (fail-closed)
            ("min_trace_length", json!(0)),
            ("avg_trace_length", json!("-2")),
            ("avg_trace_length", json!("not a number")),
            ("avg_trace_length", json!(true)),
        ] {
            let options: Map<String, Value> =
                serde_json::from_value(json!({ key: value })).unwrap();
            assert!(
                HCuaPerfFilters::parse(&options).is_err(),
                "{key} = {value} must fail"
            );
        }
    }

    /// Pydantic 2.13.4-compatible lax string coercion trims whitespace,
    /// accepts PEP 515 underscores and permits integral float spellings
    /// ("2.0" → 2). JSON numbers must be integral (pinned ai-dynamo/aiperf @ a8e3dc7c).
    #[test]
    fn filter_coercion_matches_the_oracle() {
        let options: Map<String, Value> = serde_json::from_value(json!({
            "n_screenshots": "2.0",
            "min_trace_length": " 3 ",
            "max_trace_length": "1_000",
            "avg_trace_length": "1_5",
        }))
        .unwrap();
        let filters = HCuaPerfFilters::parse(&options).unwrap();
        assert_eq!(filters.n_screenshots, Some(2));
        assert_eq!(filters.min_trace_length, 3);
        assert_eq!(filters.max_trace_length, Some(1000));
        assert_eq!(filters.avg_trace_length, Some(15.0));

        let options: Map<String, Value> =
            serde_json::from_value(json!({"n_screenshots": 2.0})).unwrap();
        assert_eq!(
            HCuaPerfFilters::parse(&options).unwrap().n_screenshots,
            Some(2),
            "an integral JSON float coerces (pydantic number path)"
        );
    }

    /// The string-typed filter bag accepts these pydantic-compatible
    /// boolean spellings case-insensitively, without trimming (ai-dynamo/aiperf @ b05ecc0b).
    #[test]
    fn bool_filters_accept_the_oracles_lax_spellings() {
        for (spelling, expected) in [
            ("true", true),
            ("false", false),
            ("1", true),
            ("0", false),
            ("yes", true),
            ("no", false),
            ("on", true),
            ("off", false),
            ("t", true),
            ("f", false),
            ("y", true),
            ("n", false),
            ("tRue", true),
            ("oN", true),
            ("yEs", true),
            ("FALSE", false),
            ("OFF", false),
        ] {
            let options: Map<String, Value> =
                serde_json::from_value(json!({ "uuid_cache": spelling })).unwrap();
            let filters = HCuaPerfFilters::parse(&options).unwrap();
            assert_eq!(filters.uuid_cache, expected, "uuid_cache={spelling:?}");
        }
    }

    #[test]
    fn bool_filters_reject_every_other_spelling() {
        // The oracle's "unable to interpret input" rejects: no trimming, no
        // zero-padded or underscored numerals, no signs, no floats.
        for spelling in [
            "", " true", "true ", "true\n", "01", "00", "1_0", "+1", "-1", "0.0", "1.", "0.5",
            ".1", "2", "1.0", "tru",
        ] {
            let options: Map<String, Value> =
                serde_json::from_value(json!({ "disable_structured_output": spelling })).unwrap();
            let error = HCuaPerfFilters::parse(&options).unwrap_err();
            assert!(
                error.to_string().contains(
                    "disable_structured_output: input should be a valid boolean, \
                     unable to interpret input"
                ),
                "disable_structured_output={spelling:?} must fail: {error}"
            );
        }
        // The string-typed bag (`dict[str, str]`) rejects JSON bools and
        // numbers outright, for both bool keys.
        for (key, value) in [
            ("uuid_cache", json!(true)),
            ("uuid_cache", json!(1)),
            ("disable_structured_output", json!(false)),
            ("disable_structured_output", json!(0)),
        ] {
            let options: Map<String, Value> =
                serde_json::from_value(json!({ key: value })).unwrap();
            assert!(
                HCuaPerfFilters::parse(&options).is_err(),
                "{key} = {value} must fail"
            );
        }
    }

    #[test]
    fn bool_filters_default_to_false() {
        let filters = HCuaPerfFilters::parse(&Map::new()).unwrap();
        assert!(!filters.uuid_cache);
        assert!(!filters.disable_structured_output);
    }

    #[test]
    fn comma_grouping_matches_python() {
        assert_eq!(comma_grouped(0), "0");
        assert_eq!(comma_grouped(12), "12");
        assert_eq!(comma_grouped(1234), "1,234");
        assert_eq!(comma_grouped(18224), "18,224");
        assert_eq!(comma_grouped(1234567), "1,234,567");
    }

    // ---- manifest ----

    #[test]
    fn manifest_preserves_document_order() {
        let manifest = read_manifest_bytes(
            br#"{"session_turns": {"b": 1, "a": 3, "c": 2}, "sha256": {"h_cua.jsonl.zst": "abc"}, "size_mb": 2.5, "num_turns": 6}"#,
        )
        .unwrap();
        assert_eq!(
            manifest.session_turns,
            vec![
                ("b".to_owned(), 1),
                ("a".to_owned(), 3),
                ("c".to_owned(), 2)
            ]
        );
        assert_eq!(manifest.num_turns, Some(6));
    }

    #[test]
    fn manifest_without_session_turns_is_rejected() {
        let error = read_manifest_bytes(br#"{"num_traces": 3}"#).unwrap_err();
        assert!(error.to_string().contains("session_turns"), "{error}");
    }

    #[test]
    fn manifest_duplicate_session_keeps_first_position_with_last_value() {
        let manifest =
            read_manifest_bytes(br#"{"session_turns": {"a": 1, "b": 2, "a": 5}}"#).unwrap();
        assert_eq!(
            manifest.session_turns,
            vec![("a".to_owned(), 5), ("b".to_owned(), 2)]
        );
    }

    /// The header scan accepts escaped member names directly.
    ///
    /// `BorrowedKey` owns escaped keys such as `session_id` and borrows
    /// unescaped keys, without requiring a `Value` fallback.
    #[test]
    fn record_header_accepts_escaped_member_names() {
        let line = br#"{"session_\u0069d":"traj-a","assistant_responses":"recorded"}"#;
        let header: RecordHeader<'_> =
            serde_json::from_slice(line).expect("an escaped key must not fail the scan");
        assert_eq!(header.session_id.map(|raw| raw.get()), Some(r#""traj-a""#));
        assert!(header.stamped, "the escaped member is still recognized");

        let info = record_info(line).expect("the record scans");
        assert_eq!(info.session_id, "traj-a");
        assert!(info.stamped);

        let plain: BorrowedKey<'_> =
            serde_json::from_str(r#""session_id""#).expect("a plain key decodes");
        assert!(plain.is_borrowed(), "an unescaped key must still borrow");
        let escaped: BorrowedKey<'_> =
            serde_json::from_str(r#""session_\u0069d""#).expect("an escaped key decodes");
        assert!(!escaped.is_borrowed(), "an escaped key must be owned");
        assert_eq!(escaped.as_str(), "session_id");
    }

    /// A record member the header scan does not read is still validated exactly
    /// as the whole-line `Value` decode validated it.
    ///
    /// `IgnoredAny` and a `&RawValue` capture both skip a number's range and a
    /// value's nesting depth lexically, so without this check the fast header
    /// scan selects a record the `Value` reader rejects.
    #[test]
    fn record_header_keeps_the_value_readers_validation() {
        let mut lines: Vec<Vec<u8>> = vec![
            br#"{"session_id":"s","messages":[1e400]}"#.to_vec(),
            br#"{"session_id":"s","assistant_responses":1e400}"#.to_vec(),
        ];
        lines.push(
            format!(
                r#"{{"session_id":"s","messages":{}}}"#,
                "[".repeat(200) + &"]".repeat(200)
            )
            .into_bytes(),
        );
        for line in lines {
            let text = String::from_utf8_lossy(&line);
            assert!(
                serde_json::from_slice::<Value>(&line).is_err(),
                "the Value reader must reject {text}"
            );
            assert!(
                record_info(&line).is_err(),
                "the header scan must reject {text}"
            );
        }
    }

    /// Validating the dropped members must not retain or copy the payload: the
    /// record stays on its authored bytes.
    #[cfg(not(windows))]
    #[test]
    fn record_header_validation_retains_no_tree() {
        use aiperf_core::host_probe::allocation_probe::AllocationProbe;

        // A disabled probe reports zero on both legs; skip rather than fail.
        if std::env::var_os("AIPERF_BENCH_DISABLE_ALLOC_PROBE").is_some_and(|value| {
            matches!(
                value
                    .to_str()
                    .map(str::trim)
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("1" | "true" | "yes" | "on")
            )
        }) {
            eprintln!("skipped: AIPERF_BENCH_DISABLE_ALLOC_PROBE disables the probe");
            return;
        }

        // ~400 KiB of unread payload: a retaining decode would allocate at
        // least that much. The scan keeps only the owned `session_id`.
        let mut line = br#"{"session_id":"s","messages":["#.to_vec();
        for _ in 0..20_000 {
            line.extend_from_slice(br#""payload","#);
        }
        line.extend_from_slice(br#""end"]}"#);

        let probe = AllocationProbe::start();
        let info = record_info(&line).expect("a valid record scans");
        let sample = probe.finish();
        assert_eq!(info.session_id, "s");
        assert!(
            sample.allocated_bytes < 4096,
            "the header scan retained the payload: {} bytes in {} allocations",
            sample.allocated_bytes,
            sample.allocation_count
        );
    }

    #[test]
    fn oversized_manifest_is_rejected_by_the_bound() {
        // One byte past the bound: the read must stop at the cap and report
        // the bound, never a JSON parse error from truncated content.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("h_cua.meta.json");
        let mut file = std::fs::File::create(&path).unwrap();
        std::io::Write::write_all(&mut file, b"{\"session_turns\": \"").unwrap();
        std::io::Write::write_all(&mut file, &vec![b' '; MAX_MANIFEST_BYTES as usize]).unwrap();
        drop(file);
        let error = read_manifest(&path).unwrap_err();
        assert!(
            error.to_string().contains("byte bound"),
            "the bound names itself: {error}"
        );
    }
}

/// The oracle test corpus, shared by the processing and loader tests.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::IMAGE_OMITTED_TEXT;
    use serde_json::{Value, json};

    pub(crate) fn image(session: &str, slot: u64) -> Value {
        json!({
            "type": "image_url",
            "image_url": {"url": format!("data:image/png;base64,{session}-{slot}")},
            "uuid": format!("{slot:016x}"),
        })
    }

    fn observation(session: &str, slot: u64, with_image: bool) -> Value {
        if with_image {
            json!([
                {"type": "text", "text": format!("obs {slot} before")},
                image(session, slot),
                {"type": "text", "text": format!("obs {slot} after")},
            ])
        } else {
            json!([{
                "type": "text",
                "text": format!("obs {slot} before{IMAGE_OMITTED_TEXT}obs {slot} after"),
            }])
        }
    }

    /// Request at `step` with observation slots 0..step; the source keeps only
    /// the latest screenshot. `delay` is the recorded wait in milliseconds.
    pub(crate) fn record(
        session: &str,
        step: u64,
        image_slots: Option<&[u64]>,
        delay: Option<u64>,
    ) -> Value {
        let default = [step];
        let slots = image_slots.unwrap_or(&default);
        let mut messages = vec![
            json!({"role": "system", "content": "You are a computer-use agent."}),
            json!({
                "role": "user",
                "content": observation(session, 0, slots.contains(&0)),
            }),
        ];
        for slot in 1..=step {
            messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": format!("call_{slot}"),
                    "type": "function",
                    "function": {"name": "shell", "arguments": "{\"cmd\": \"ls\"}"},
                }],
            }));
            messages.push(json!({
                "role": "tool",
                "tool_call_id": format!("call_{slot}"),
                "content": observation(session, slot, slots.contains(&slot)),
            }));
        }
        let mut out = json!({
            "session_id": session,
            "messages": messages,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run a shell command",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                },
            }],
            "output_length": 10 + step,
            "extra": {"tool_choice": "auto"},
        });
        if let Some(delay) = delay {
            out["delay"] = json!(delay);
        }
        out
    }

    /// Requests of one trajectory; the first carries no delay, the rest the
    /// agent's think time.
    pub(crate) fn trajectory(session: &str, steps: u64) -> Vec<Value> {
        (0..steps)
            .map(|step| record(session, step, None, (step > 0).then_some(2000)))
            .collect()
    }
}
