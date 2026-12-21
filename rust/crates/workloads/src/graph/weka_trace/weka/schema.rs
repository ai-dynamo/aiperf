// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict recursive WEKA trace schema and Pydantic-compatible scalar coercions.

use std::collections::HashSet;
use std::fmt;

use num_bigint::BigInt;
use serde::de::{MapAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::graph::recorded_trace::RecordedTraceError;
use crate::graph::recorded_trace::scalar;

use crate::graph::weka_trace::load_stats;

/// A modeled hash key that appeared more than once.
#[derive(Clone, Copy)]
enum DuplicateKey {
    HashIds,
    Requests,
}

impl DuplicateKey {
    fn name(self) -> &'static str {
        match self {
            Self::HashIds => "hash_ids",
            Self::Requests => "requests",
        }
    }
}

/// One WEKA entry captured in a single pass over the document text.
///
/// Every field is captured as a [`Value`] for the Pydantic-compatible coercion
/// path, except two that a `Value` tree cannot carry exactly:
///
/// * `hash_ids` stays the untouched JSON array token, because WEKA cache-block
///   ids can exceed `u64::MAX` and `Value` would round them through `f64`. One
///   token per request — rather than one [`RawValue`] per hash id — keeps the
///   per-id heap copy out of the load path; [`parse_raw_hashes`] splits it.
///   The token is **borrowed** from the document rather than boxed: a
///   `Box<RawValue>` capture copies the whole array text, and a hash array is
///   99.3% of the pinned `cc-traces-weka-062126` corpus, so boxing it would add
///   a corpus-sized allocation and copy to every load.
/// * `requests` is captured recursively so nested subagent entries keep their
///   own raw hash tokens.
///
/// Both keys are also present in `fields` as [`Value::Null`] placeholders so the
/// strict unknown-field check still sees the authored key set.
struct RawEntry<'de> {
    fields: Map<String, Value>,
    hashes: Option<&'de RawValue>,
    requests: Option<Vec<RawEntry<'de>>>,
    /// First `hash_ids`/`requests` key that repeated, in document order.
    ///
    /// A repeated modeled field is rejected as `invalid hash structure`. The
    /// capture keeps the last value (so the entry still decodes) and records
    /// the repetition here; [`parse_trace`] turns it into that diagnostic
    /// before any schema check runs, preserving the diagnostic's prefix and
    /// its precedence.
    ///
    /// The text is prefix-identical to base, not byte-identical: base's message
    /// came from a derived serde decode, which appends ` at line L column C`.
    /// This reconstruction has no position to report, so the suffix is absent.
    first_duplicate: Option<DuplicateKey>,
    /// Whether `requests` repeated. The trace root models only `requests`, so
    /// a repeated root `hash_ids` stays an unknown-field error as before.
    duplicate_requests: bool,
}

impl<'de> serde::Deserialize<'de> for RawEntry<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct EntryVisitor;

        impl<'de> Visitor<'de> for EntryVisitor {
            type Value = RawEntry<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a WEKA trace or request object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<RawEntry<'de>, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut fields = Map::new();
                let mut hashes = None;
                let mut requests = None;
                let mut first_duplicate = None;
                let mut duplicate_requests = false;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "hash_ids" => {
                            if hashes.is_some() && first_duplicate.is_none() {
                                first_duplicate = Some(DuplicateKey::HashIds);
                            }
                            hashes = Some(map.next_value::<&RawValue>()?);
                            fields.insert(key, Value::Null);
                        }
                        "requests" => {
                            if requests.is_some() {
                                if first_duplicate.is_none() {
                                    first_duplicate = Some(DuplicateKey::Requests);
                                }
                                duplicate_requests = true;
                            }
                            requests = Some(map.next_value::<Vec<RawEntry<'de>>>()?);
                            fields.insert(key, Value::Null);
                        }
                        _ => {
                            fields.insert(key, map.next_value::<Value>()?);
                        }
                    }
                }
                Ok(RawEntry {
                    fields,
                    hashes,
                    requests,
                    first_duplicate,
                    duplicate_requests,
                })
            }
        }

        deserializer.deserialize_map(EntryVisitor)
    }
}

/// Schema location of one entry, rendered only when an error is reported so the
/// success path never allocates a label.
#[derive(Clone, Copy)]
struct EntryLabel<'a> {
    base: &'a str,
    index: usize,
}

impl EntryLabel<'_> {
    /// `requests[3]`
    fn entry(self) -> String {
        format!("{}[{}]", self.base, self.index)
    }

    /// `requests[3].t`
    fn field(self, field: &str) -> String {
        format!("{}[{}].{}", self.base, self.index, field)
    }
}

/// Fields a trace object may carry.
const TRACE_KEYS: &[&str] = &[
    "id",
    "models",
    "block_size",
    "hash_id_scope",
    "tool_tokens",
    "system_tokens",
    "requests",
    "totals",
];

/// Fields a non-streaming leaf request may carry.
const LEAF_KEYS: &[&str] = &[
    "t",
    "type",
    "model",
    "in",
    "out",
    "input_length",
    "output_length",
    "hash_ids",
    "input_types",
    "output_types",
    "stop",
    "api_time",
    "think_time",
];

/// Fields a streaming leaf request may carry.
const LEAF_STREAMING_KEYS: &[&str] = &[
    "t",
    "type",
    "model",
    "in",
    "out",
    "input_length",
    "output_length",
    "hash_ids",
    "input_types",
    "output_types",
    "stop",
    "api_time",
    "think_time",
    "ttft",
];

/// Fields a subagent marker may carry.
const SUBAGENT_KEYS: &[&str] = &[
    "t",
    "type",
    "agent_id",
    "subagent_type",
    "duration_ms",
    "total_tokens",
    "tool_use_count",
    "status",
    "requests",
    "models",
    "tool_tokens",
    "system_tokens",
];

#[derive(Debug)]
pub(crate) struct WekaTrace {
    pub id: String,
    pub block_size: usize,
    pub global_hash_scope: bool,
    pub requests: Vec<WekaEntry>,
}

#[derive(Debug)]
pub(crate) enum WekaEntry {
    Leaf(WekaLeaf),
    Subagent(WekaSubagent),
}

#[derive(Debug)]
pub(crate) struct WekaLeaf {
    pub start_seconds: f64,
    pub model: String,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub hashes: Vec<i128>,
    pub duration_seconds: f64,
    pub streaming: bool,
    pub ttft_seconds: Option<f64>,
    pub think_time_seconds: Option<f64>,
}

#[derive(Debug)]
pub(crate) struct WekaSubagent {
    /// Spawn marker timestamp in root-trace seconds. The corpus-wide nested
    /// timestamp basis policy interprets the nested request timestamps against
    /// this value before flattening.
    pub t: f64,
    pub agent_id: String,
    pub status: String,
    pub requests: Vec<WekaEntry>,
}

/// Recognize the oracle's schema-only WEKA shape, independently of replay constraints.
#[must_use]
pub fn can_detect(value: &Value) -> bool {
    detect_trace(value).is_some()
}

#[cfg(test)]
mod detection_tests {
    use super::*;

    #[test]
    fn graph_autodetection_weka_integer_strings_match_oracle_grammar() {
        let mut row = serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]});
        for text in [
            "1", "+1", "-1", "01", " 1 ", " 1 ", "1_0", "1_0.0", "1.00", "+1.0", "-0.0", "1_0.00",
            "0_0", "+0_1",
        ] {
            row["tool_tokens"] = Value::String(text.into());
            assert!(can_detect(&row), "{text:?}");
        }
        for text in [
            ".0",
            "1.",
            "+.0",
            "1_0.",
            "1__0",
            "_1",
            "1_",
            "1.0_0",
            "1_0.0_0",
            "1.01",
            "1e2",
            "1.0e2",
            "١",
            "１",
            "1\u{001c}",
        ] {
            row["tool_tokens"] = Value::String(text.into());
            assert!(!can_detect(&row), "{text:?}");
        }
    }

    #[test]
    fn graph_autodetection_weka_is_schema_only() {
        let base = serde_json::json!({"id":"", "models":[], "block_size":"64", "hash_id_scope":"local", "requests":[]});
        assert!(can_detect(&base));
        for (key, value) in [
            ("hash_id_scope", serde_json::json!("global")),
            ("block_size", serde_json::json!(0)),
            ("unknown", Value::Null),
            ("models", Value::Null),
        ] {
            let mut invalid = base.clone();
            invalid[key] = value;
            assert!(!can_detect(&invalid), "{key}");
        }
        let mut leaf = base.clone();
        leaf["requests"] = serde_json::json!([{"t":"-1.5", "type":"n", "model":"m", "in":-1, "out":true, "hash_ids":[-1]}]);
        assert!(can_detect(&leaf));
        leaf["requests"][0]["t"] = serde_json::json!("1_000");
        leaf["requests"][0]["api_time"] = serde_json::json!("1e1_0");
        leaf["requests"][0]["in"] = serde_json::json!("1_000");
        assert!(can_detect(&leaf));
        leaf["requests"][0]["t"] = serde_json::json!("1__0");
        assert!(!can_detect(&leaf));
        leaf["requests"][0]["t"] = serde_json::json!("1_000");
        leaf["requests"][0]["ttft"] = Value::Null;
        assert!(!can_detect(&leaf));
    }
}

fn detect_trace(value: &Value) -> Option<()> {
    let object = value.as_object()?;
    detect_keys(
        object,
        &[
            "id",
            "models",
            "block_size",
            "hash_id_scope",
            "tool_tokens",
            "system_tokens",
            "requests",
            "totals",
            "_aiperf_weka_timestamp_resolution",
        ],
    )?;
    object.get("id")?.as_str()?;
    string_list(object.get("models")?, || "models".to_string()).ok()?;
    if detect_integer(object.get("block_size")?)? <= BigInt::from(0) {
        return None;
    }
    if object.get("hash_id_scope")?.as_str()? != "local" {
        return None;
    }
    for key in ["tool_tokens", "system_tokens"] {
        if let Some(value) = object.get(key) {
            detect_integer(value)?;
        }
    }
    if object
        .get("totals")
        .is_some_and(|value| !value.is_null() && !value.is_object())
    {
        return None;
    }
    if let Some(value) = object
        .get("_aiperf_weka_timestamp_resolution")
        .filter(|value| !value.is_null())
    {
        let metadata = value.as_object()?;
        detect_keys(
            metadata,
            &[
                "basis",
                "reason",
                "trace_count",
                "subagent_count",
                "inner_request_count",
                "clamped_request_count",
                "heuristic_evidence_count",
                "first_relative_evidence",
                "warning",
            ],
        )?;
        if !matches!(metadata.get("basis")?.as_str()?, "absolute" | "relative")
            || !matches!(
                metadata.get("reason")?.as_str()?,
                "auto_heuristic" | "not_applicable" | "ambiguous_but_equivalent" | "configured"
            )
        {
            return None;
        }
        for key in [
            "trace_count",
            "subagent_count",
            "inner_request_count",
            "clamped_request_count",
        ] {
            if detect_integer(metadata.get(key)?)? < BigInt::from(0) {
                return None;
            }
        }
        if let Some(value) = metadata.get("heuristic_evidence_count")
            && detect_integer(value)? < BigInt::from(0)
        {
            return None;
        }
        for key in ["first_relative_evidence", "warning"] {
            if let Some(value) = metadata.get(key).filter(|value| !value.is_null()) {
                value.as_str()?;
            }
        }
    }
    for request in object.get("requests")?.as_array()? {
        detect_request(request, true)?;
    }
    Some(())
}

fn detect_keys(object: &Map<String, Value>, allowed: &[&str]) -> Option<()> {
    object
        .keys()
        .all(|key| allowed.contains(&key.as_str()))
        .then_some(())
}

fn detect_request(value: &Value, allow_subagent: bool) -> Option<()> {
    let object = value.as_object()?;
    let kind = object.get("type")?.as_str()?;
    if kind == "subagent" && allow_subagent {
        detect_keys(
            object,
            &[
                "t",
                "type",
                "agent_id",
                "subagent_type",
                "duration_ms",
                "total_tokens",
                "tool_use_count",
                "status",
                "requests",
                "models",
                "tool_tokens",
                "system_tokens",
            ],
        )?;
        detect_number(object.get("t")?)?;
        for key in ["agent_id", "subagent_type", "status"] {
            object.get(key)?.as_str()?;
        }
        string_list(object.get("models")?, || "models".to_string()).ok()?;
        for key in ["duration_ms", "total_tokens", "tool_use_count"] {
            if let Some(value) = object.get(key).filter(|value| !value.is_null()) {
                detect_integer(value)?;
            }
        }
        for key in ["tool_tokens", "system_tokens"] {
            if let Some(value) = object.get(key) {
                detect_integer(value)?;
            }
        }
        for request in object.get("requests")?.as_array()? {
            detect_request(request, false)?;
        }
        return Some(());
    }
    if !matches!(kind, "n" | "s") {
        return None;
    }
    let mut allowed = vec![
        "t",
        "type",
        "model",
        "in",
        "input_length",
        "out",
        "output_length",
        "hash_ids",
        "input_types",
        "output_types",
        "stop",
        "api_time",
        "think_time",
    ];
    if kind == "s" {
        allowed.push("ttft");
    }
    detect_keys(object, &allowed)?;
    detect_number(object.get("t")?)?;
    object.get("model")?.as_str()?;
    for (alias, name) in [("in", "input_length"), ("out", "output_length")] {
        detect_integer(aliased_required(object, alias, name, || "request".to_string()).ok()?)?;
    }
    if let Some(value) = object.get("hash_ids") {
        for hash in value.as_array()? {
            detect_integer(hash)?;
        }
    }
    for key in ["input_types", "output_types"] {
        if let Some(value) = object.get(key) {
            string_list(value, || key.to_string()).ok()?;
        }
    }
    if let Some(value) = object.get("stop") {
        value.as_str()?;
    }
    for key in ["api_time", "think_time", "ttft"] {
        if let Some(value) = object.get(key).filter(|value| !value.is_null()) {
            detect_number(value)?;
        }
    }
    Some(())
}

fn numeric_probe_value(value: &Value) -> Option<std::borrow::Cow<'_, Value>> {
    let Some(text) = value.as_str() else {
        return Some(std::borrow::Cow::Borrowed(value));
    };
    if !text.contains('_') {
        return Some(std::borrow::Cow::Borrowed(value));
    }
    let bytes = text.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b'_'
            && (index == 0
                || index + 1 == bytes.len()
                || !bytes[index - 1].is_ascii_digit()
                || !bytes[index + 1].is_ascii_digit())
        {
            return None;
        }
    }
    Some(std::borrow::Cow::Owned(Value::String(
        text.replace('_', ""),
    )))
}

fn detect_integer(value: &Value) -> Option<BigInt> {
    let Some(text) = value.as_str() else {
        return scalar::integer(value);
    };
    let text = text.trim();
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    let whole = match digits.split_once('.') {
        Some((whole, fraction))
            if !fraction.is_empty() && fraction.bytes().all(|byte| byte == b'0') =>
        {
            whole
        }
        Some(_) => return None,
        None => digits,
    };
    if whole.is_empty()
        || !whole
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'_')
    {
        return None;
    }
    let normalized = numeric_probe_value(&Value::String(whole.to_owned()))?.into_owned();
    let mut integer: BigInt = normalized.as_str()?.parse().ok()?;
    if text.starts_with('-') {
        integer = -integer;
    }
    Some(integer)
}

fn detect_number(value: &Value) -> Option<()> {
    scalar::float(numeric_probe_value(value)?.as_ref()).map(drop)
}

#[cfg(test)]
pub(crate) fn parse_trace(raw: &RawValue) -> Result<WekaTrace, RecordedTraceError> {
    parse_trace_with_diagnostics_policy(raw, false)
}

pub(crate) fn parse_trace_with_diagnostics_policy(
    raw: &RawValue,
    suppress_preparation_timing: bool,
) -> Result<WekaTrace, RecordedTraceError> {
    if !suppress_preparation_timing {
        load_stats::count(load_stats::Count::Traces, 1);
    }
    // One pass over the document text produces both the coercion-side `Value`
    // fields and the untouched hash tokens; a second full parse of the same
    // bytes only to recover hash ids is pure duplicate work.
    let deserialize_timer =
        load_stats::Timer::new(load_stats::Phase::Deserialize, suppress_preparation_timing);
    let entry: RawEntry<'_> = serde_json::from_str(raw.get()).map_err(|error| {
        // The hash skeleton is decoded before the `Value`, so well-formed JSON
        // with a non-object root or entry fails as `invalid hash structure`.
        // Keep that diagnostic instead of reporting valid JSON as invalid.
        if serde_json::from_str::<Value>(raw.get()).is_ok() {
            validate_hash_structure(raw).err().unwrap_or_else(|| {
                RecordedTraceError(format!("WEKA trace: invalid hash structure: {error}"))
            })
        } else {
            RecordedTraceError(format!("WEKA trace: invalid JSON: {error}"))
        }
    })?;
    drop(deserialize_timer);
    // A repeated modeled key fails with `invalid hash structure` before any
    // schema check. Keep that text and precedence; the capture itself stays
    // last-wins so the `Value` side still matches a last-wins `Value` decode for tolerated duplicates.
    let structure_timer = load_stats::Timer::new(
        load_stats::Phase::HashStructure,
        suppress_preparation_timing,
    );
    if has_invalid_hash_container(&entry, true) {
        validate_hash_structure(raw)?;
    }
    reject_duplicate_hash_fields(&entry, true)?;
    drop(structure_timer);
    let RawEntry {
        fields: object,
        requests: raw_requests,
        ..
    } = entry;
    reject_unknown(&object, TRACE_KEYS, || "WEKA trace".to_string())?;
    let id = required_string(&object, "id", || "WEKA trace".to_string())?;
    validate_scope_id(&id, "trace id")?;
    string_list(
        required(&object, "models", || "WEKA trace".to_string())?,
        || "models".to_string(),
    )?;
    let block_size = positive_usize(
        required(&object, "block_size", || "WEKA trace".to_string())?,
        || "block_size".to_string(),
    )?;
    let global_hash_scope =
        match required_string(&object, "hash_id_scope", || "WEKA trace".to_string())?.as_str() {
            "local" => false,
            "global" => true,
            other => {
                return Err(RecordedTraceError(format!(
                    "WEKA hash_id_scope must be \"local\" or \"global\", got {other:?}"
                )));
            }
        };
    optional_nonnegative(&object, "tool_tokens")?;
    optional_nonnegative(&object, "system_tokens")?;
    if let Some(totals) = object.get("totals")
        && !totals.is_null()
        && !totals.is_object()
    {
        return Err(RecordedTraceError(
            "WEKA totals must be an object or null".into(),
        ));
    }
    let raw_requests = raw_requests
        .ok_or_else(|| RecordedTraceError("WEKA trace is missing \"requests\"".into()))?;
    let entries_timer =
        load_stats::Timer::new(load_stats::Phase::Entries, suppress_preparation_timing);
    let requests = entry_list(raw_requests, "requests", suppress_preparation_timing)?;
    drop(entries_timer);
    if requests.is_empty() {
        return Err(RecordedTraceError(
            "WEKA trace requests cannot be empty".into(),
        ));
    }
    let scopes_timer = load_stats::Timer::new(
        load_stats::Phase::ScopeValidate,
        suppress_preparation_timing,
    );
    let mut scopes = HashSet::new();
    scopes.insert(id.clone());
    validate_subagent_scopes(&requests, &mut scopes)?;
    drop(scopes_timer);
    Ok(WekaTrace {
        id,
        block_size,
        global_hash_scope,
        requests,
    })
}

/// Raw tokens are already valid JSON, so an opening bracket proves list shape.
/// The root does not model `hash_ids`; only request entries validate that key.
fn has_invalid_hash_container(entry: &RawEntry<'_>, is_root: bool) -> bool {
    (!is_root
        && entry
            .hashes
            .as_ref()
            .is_some_and(|hashes| !hashes.get().starts_with('[')))
        || entry.requests.as_ref().is_some_and(|requests| {
            requests
                .iter()
                .any(|request| has_invalid_hash_container(request, false))
        })
}

/// Recover the original structural diagnostic, including its document position
/// and ordering against other malformed modeled fields, only on the error path.
#[cold]
fn validate_hash_structure(raw: &RawValue) -> Result<(), RecordedTraceError> {
    #[derive(serde::Deserialize)]
    struct HashEntry {
        #[serde(default, rename = "hash_ids")]
        _hash_ids: Vec<Box<RawValue>>,
        #[serde(default, rename = "requests")]
        _requests: Vec<HashEntry>,
    }

    #[derive(serde::Deserialize)]
    struct HashTrace {
        #[serde(default, rename = "requests")]
        _requests: Vec<HashEntry>,
    }

    serde_json::from_str::<HashTrace>(raw.get())
        .map(drop)
        .map_err(|error| RecordedTraceError(format!("WEKA trace: invalid hash structure: {error}")))
}

/// Reject a repeated `hash_ids`/`requests` key with base's derived-struct
/// diagnostic.
///
/// The trace root models only `requests`; a repeated root `hash_ids` is an
/// unknown field, reported by [`reject_unknown`].
fn reject_duplicate_hash_fields(
    entry: &RawEntry<'_>,
    is_root: bool,
) -> Result<(), RecordedTraceError> {
    let duplicate = if is_root {
        entry.duplicate_requests.then_some(DuplicateKey::Requests)
    } else {
        entry.first_duplicate
    };
    if let Some(field) = duplicate {
        return Err(RecordedTraceError(format!(
            "WEKA trace: invalid hash structure: duplicate field `{}`",
            field.name()
        )));
    }
    if let Some(requests) = &entry.requests {
        for request in requests {
            reject_duplicate_hash_fields(request, false)?;
        }
    }
    Ok(())
}

fn entry_list(
    entries: Vec<RawEntry<'_>>,
    label: &str,
    suppress_preparation_timing: bool,
) -> Result<Vec<WekaEntry>, RecordedTraceError> {
    entries
        .into_iter()
        .enumerate()
        .map(|(index, entry)| parse_entry(entry, label, index, suppress_preparation_timing))
        .collect()
}

fn parse_entry(
    entry: RawEntry<'_>,
    label: &str,
    index: usize,
    suppress_preparation_timing: bool,
) -> Result<WekaEntry, RecordedTraceError> {
    let at = EntryLabel { base: label, index };
    let RawEntry {
        fields: object,
        hashes,
        requests,
        ..
    } = entry;
    if !suppress_preparation_timing {
        load_stats::count(load_stats::Count::Entries, 1);
    }
    match required_str(&object, "type", || at.entry())? {
        "n" => {
            if !suppress_preparation_timing {
                load_stats::count(load_stats::Count::Leaves, 1);
            }
            parse_leaf(object, at, false, hashes, suppress_preparation_timing).map(WekaEntry::Leaf)
        }
        "s" => {
            if !suppress_preparation_timing {
                load_stats::count(load_stats::Count::Leaves, 1);
            }
            parse_leaf(object, at, true, hashes, suppress_preparation_timing).map(WekaEntry::Leaf)
        }
        "subagent" => {
            if !suppress_preparation_timing {
                load_stats::count(load_stats::Count::Subagents, 1);
            }
            parse_subagent(object, at, requests, suppress_preparation_timing)
                .map(WekaEntry::Subagent)
        }
        other => Err(RecordedTraceError(format!(
            "WEKA {}.type must be n, s, or subagent, got {other:?}",
            at.entry()
        ))),
    }
}

fn parse_leaf(
    object: Map<String, Value>,
    at: EntryLabel<'_>,
    streaming: bool,
    hashes: Option<&RawValue>,
    suppress_preparation_timing: bool,
) -> Result<WekaLeaf, RecordedTraceError> {
    let allowed = if streaming {
        LEAF_STREAMING_KEYS
    } else {
        LEAF_KEYS
    };
    reject_unknown(&object, allowed, || at.entry())?;
    let input = aliased_required(&object, "in", "input_length", || at.entry())?;
    let output = aliased_required(&object, "out", "output_length", || at.entry())?;
    let hashes = parse_raw_hashes(hashes, at, suppress_preparation_timing)?;
    string_list_default(&object, "input_types", || at.entry())?;
    string_list_default(&object, "output_types", || at.entry())?;
    if let Some(stop) = object.get("stop") {
        scalar_string(stop, || at.field("stop"))?;
    }
    let think_time_seconds =
        optional_finite_nonnegative(&object, "think_time", || at.field("think_time"))?;
    let duration_seconds =
        optional_finite_nonnegative(&object, "api_time", || at.field("api_time"))?.unwrap_or(0.0);
    let ttft_seconds = if streaming {
        optional_finite_nonnegative(&object, "ttft", || at.field("ttft"))?
    } else {
        None
    };
    Ok(WekaLeaf {
        start_seconds: finite_nonnegative(required(&object, "t", || at.entry())?, || {
            at.field("t")
        })?,
        model: required_string(&object, "model", || at.entry())?,
        input_tokens: nonnegative_usize(input, || at.field("in"))?,
        output_tokens: nonnegative_usize(output, || at.field("out"))?,
        hashes,
        duration_seconds,
        streaming,
        ttft_seconds,
        think_time_seconds,
    })
}

fn parse_subagent(
    object: Map<String, Value>,
    at: EntryLabel<'_>,
    requests: Option<Vec<RawEntry<'_>>>,
    suppress_preparation_timing: bool,
) -> Result<WekaSubagent, RecordedTraceError> {
    reject_unknown(&object, SUBAGENT_KEYS, || at.entry())?;
    let t = finite_nonnegative(required(&object, "t", || at.entry())?, || at.field("t"))?;
    required_str(&object, "subagent_type", || at.entry())?;
    required_str(&object, "status", || at.entry())?;
    string_list(required(&object, "models", || at.entry())?, || {
        at.field("models")
    })?;
    for field in ["duration_ms", "total_tokens", "tool_use_count"] {
        optional_nullable_nonnegative(&object, field)?;
    }
    for field in ["tool_tokens", "system_tokens"] {
        optional_nonnegative(&object, field)?;
    }
    let requests = requests.ok_or_else(|| {
        RecordedTraceError(format!("WEKA {} is missing \"requests\"", at.entry()))
    })?;
    let nested_label = format!("{}.requests", at.entry());
    let requests = entry_list(requests, &nested_label, suppress_preparation_timing)?;
    Ok(WekaSubagent {
        t,
        agent_id: required_string(&object, "agent_id", || at.entry())?,
        status: required_string(&object, "status", || at.entry())?,
        requests,
    })
}

fn validate_subagent_scopes(
    entries: &[WekaEntry],
    scopes: &mut HashSet<String>,
) -> Result<(), RecordedTraceError> {
    for entry in entries {
        let WekaEntry::Subagent(subagent) = entry else {
            continue;
        };
        validate_scope_id(&subagent.agent_id, "subagent agent_id")?;
        if !scopes.insert(subagent.agent_id.clone()) {
            return Err(RecordedTraceError(format!(
                "WEKA scope id {:?} is duplicated or collides with the trace id",
                subagent.agent_id
            )));
        }
        validate_subagent_scopes(&subagent.requests, scopes)?;
    }
    Ok(())
}

fn validate_scope_id(value: &str, label: &str) -> Result<(), RecordedTraceError> {
    if value.is_empty() || value.contains(':') {
        return Err(RecordedTraceError(format!(
            "WEKA {label} must be non-empty and cannot contain ':'"
        )));
    }
    Ok(())
}

fn reject_unknown(
    object: &Map<String, Value>,
    allowed: &[&str],
    label: impl Fn() -> String,
) -> Result<(), RecordedTraceError> {
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(RecordedTraceError(format!(
            "WEKA {} contains unknown field {key:?}",
            label()
        )));
    }
    Ok(())
}

fn required<'a>(
    object: &'a Map<String, Value>,
    field: &str,
    label: impl Fn() -> String,
) -> Result<&'a Value, RecordedTraceError> {
    object
        .get(field)
        .ok_or_else(|| RecordedTraceError(format!("WEKA {} is missing {field:?}", label())))
}

fn required_string(
    object: &Map<String, Value>,
    field: &str,
    label: impl Fn() -> String,
) -> Result<String, RecordedTraceError> {
    // Base passed the bare location to `required` (so a missing field reads
    // `WEKA requests[0] is missing "model"`) and the `{label}.{field}` form to
    // the scalar check (so a wrong type reads `WEKA requests[0].model ...`).
    scalar_string(required(object, field, &label)?, || {
        format!("{}.{}", label(), field)
    })
}

/// Borrow a required string field that is only inspected, never retained.
fn required_str<'a>(
    object: &'a Map<String, Value>,
    field: &str,
    label: impl Fn() -> String,
) -> Result<&'a str, RecordedTraceError> {
    required(object, field, &label)?
        .as_str()
        .ok_or_else(|| RecordedTraceError(format!("WEKA {}.{} must be a string", label(), field)))
}

fn scalar_string(value: &Value, label: impl Fn() -> String) -> Result<String, RecordedTraceError> {
    value
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| RecordedTraceError(format!("WEKA {} must be a string", label())))
}

fn aliased_required<'a>(
    object: &'a Map<String, Value>,
    alias: &str,
    name: &str,
    label: impl Fn() -> String,
) -> Result<&'a Value, RecordedTraceError> {
    match (object.get(alias), object.get(name)) {
        (Some(value), None) | (None, Some(value)) => Ok(value),
        (Some(_), Some(_)) => Err(RecordedTraceError(format!(
            "WEKA {} cannot provide both {alias:?} and {name:?}",
            label()
        ))),
        (None, None) => Err(RecordedTraceError(format!(
            "WEKA {} is missing {alias:?}",
            label()
        ))),
    }
}

fn string_list(value: &Value, label: impl Fn() -> String) -> Result<(), RecordedTraceError> {
    let values = value
        .as_array()
        .ok_or_else(|| RecordedTraceError(format!("WEKA {} must be a list", label())))?;
    if values.iter().any(|value| !value.is_string()) {
        return Err(RecordedTraceError(format!(
            "WEKA {} entries must be strings",
            label()
        )));
    }
    Ok(())
}

fn string_list_default(
    object: &Map<String, Value>,
    field: &str,
    label: impl Fn() -> String,
) -> Result<(), RecordedTraceError> {
    object
        .get(field)
        .map(|value| string_list(value, || format!("{}.{}", label(), field)))
        .transpose()
        .map(drop)
}

/// Coerce a leaf's raw `hash_ids` array token into non-negative `i128`s straight
/// from the untouched JSON text, so ids beyond `u64::MAX` keep every digit.
///
/// The whole array arrives as one token rather than one token per id, so the
/// load path does not heap-copy every hash id. Valid WEKA arrays hold only JSON
/// numbers, so splitting on depth-zero commas reproduces the per-token coercion
/// exactly; anything else (nested containers, strings) fails the same coercion.
fn parse_raw_hashes(
    raw: Option<&RawValue>,
    at: EntryLabel<'_>,
    suppress_preparation_timing: bool,
) -> Result<Vec<i128>, RecordedTraceError> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let text = raw.get().trim();
    let inner = text
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .ok_or_else(|| {
            RecordedTraceError(format!("WEKA {}.hash_ids must be a list", at.entry()))
        })?;
    let mut hashes = Vec::new();
    if inner.trim().is_empty() {
        return Ok(hashes);
    }
    if !suppress_preparation_timing {
        load_stats::count(load_stats::Count::HashArrays, 1);
        load_stats::count(
            load_stats::Count::HashTextBytes,
            u64::try_from(inner.len()).unwrap_or(u64::MAX),
        );
    }
    // One comma per element in a valid hash array, so this sizing pass replaces
    // the whole doubling sequence the push loop would otherwise allocate.
    let reserve_timer =
        load_stats::Timer::new(load_stats::Phase::HashReserve, suppress_preparation_timing);
    hashes.reserve(inner.bytes().filter(|byte| *byte == b',').count() + 1);
    drop(reserve_timer);
    let split_timer =
        load_stats::Timer::new(load_stats::Phase::HashSplit, suppress_preparation_timing);
    let mut depth = 0_i32;
    let mut token_start = 0_usize;
    let mut index = 0_usize;
    for (position, byte) in inner.bytes().enumerate() {
        match byte {
            b'[' | b'{' => depth += 1,
            b']' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                push_hash(&inner[token_start..position], index, at, &mut hashes)?;
                index += 1;
                token_start = position + 1;
            }
            _ => {}
        }
    }
    push_hash(&inner[token_start..], index, at, &mut hashes)?;
    drop(split_timer);
    if !suppress_preparation_timing {
        load_stats::count(
            load_stats::Count::HashIds,
            u64::try_from(hashes.len()).unwrap_or(u64::MAX),
        );
    }
    Ok(hashes)
}

fn push_hash(
    token: &str,
    index: usize,
    at: EntryLabel<'_>,
    hashes: &mut Vec<i128>,
) -> Result<(), RecordedTraceError> {
    // `hash_i128_from_raw_text` trims the token itself, so trimming here would
    // scan every block id's token twice.
    let integer = scalar::hash_i128_from_raw_text(token).ok_or_else(|| {
        RecordedTraceError(format!(
            "WEKA {}.hash_ids[{index}] must be an integer",
            at.entry()
        ))
    })?;
    if integer < 0 {
        return Err(RecordedTraceError(format!(
            "WEKA {}.hash_ids[{index}] must be non-negative",
            at.entry()
        )));
    }
    hashes.push(integer);
    Ok(())
}

fn bigint(value: &Value, label: impl Fn() -> String) -> Result<BigInt, RecordedTraceError> {
    scalar::integer(value)
        .ok_or_else(|| RecordedTraceError(format!("WEKA {} must be an integer", label())))
}

fn positive_usize(value: &Value, label: impl Fn() -> String) -> Result<usize, RecordedTraceError> {
    let parsed = nonnegative_usize(value, &label)?;
    if parsed == 0 {
        return Err(RecordedTraceError(format!(
            "WEKA {} must be positive",
            label()
        )));
    }
    Ok(parsed)
}

fn nonnegative_usize(
    value: &Value,
    label: impl Fn() -> String,
) -> Result<usize, RecordedTraceError> {
    bigint(value, &label)?
        .try_into()
        .map_err(|_| RecordedTraceError(format!("WEKA {} is outside usize range", label())))
}

fn optional_nonnegative(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<usize>, RecordedTraceError> {
    object
        .get(field)
        .map(|value| nonnegative_usize(value, || field.to_string()))
        .transpose()
}

fn optional_nullable_nonnegative(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<usize>, RecordedTraceError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => nonnegative_usize(value, || field.to_string()).map(Some),
    }
}

fn finite_nonnegative(
    value: &Value,
    label: impl Fn() -> String,
) -> Result<f64, RecordedTraceError> {
    let parsed = scalar::float(value)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(|| {
            RecordedTraceError(format!("WEKA {} must be finite and non-negative", label()))
        })?;
    Ok(parsed)
}

fn optional_finite_nonnegative(
    object: &Map<String, Value>,
    field: &str,
    label: impl Fn() -> String,
) -> Result<Option<f64>, RecordedTraceError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => finite_nonnegative(value, label).map(Some),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Re-serialize a `json!`-built `Value` into a raw token for `parse_trace`.
    /// Only safe for fixtures whose hashes already fit through `Value` decoding.
    fn raw(value: &Value) -> Box<RawValue> {
        serde_json::value::to_raw_value(value).unwrap()
    }

    #[test]
    fn schema_accepts_python_integer_coercions_nullable_subagent_stats_and_wide_hashes() {
        // RawValue preserves every digit of hashes larger than u64::MAX.
        let raw = RawValue::from_string(
            r#"{
                "id":"trace","models":["m"],"block_size":"16.0",
                "hash_id_scope":"global","requests":[{
                    "t":false,"type":"subagent","agent_id":"child",
                    "subagent_type":"Explore","duration_ms":null,
                    "total_tokens":null,"tool_use_count":null,
                    "status":"async_launched","requests":[{
                        "t":"0.5","type":"s","model":"m","input_length":"16.0",
                        "output_length":true,
                        "hash_ids":[184467440737095516170],"ttft":"0.25"
                    }],"models":["m"]
                }]
            }"#
            .to_string(),
        )
        .unwrap();
        let trace = parse_trace(&raw).unwrap();
        assert_eq!(trace.block_size, 16);
        let WekaEntry::Subagent(subagent) = &trace.requests[0] else {
            panic!("subagent")
        };
        assert_eq!(subagent.status, "async_launched");
        let WekaEntry::Leaf(leaf) = &subagent.requests[0] else {
            panic!("leaf")
        };
        assert_eq!(leaf.input_tokens, 16);
        assert_eq!(leaf.output_tokens, 1);
        assert_eq!(leaf.start_seconds, 0.5);
        assert_eq!(leaf.ttft_seconds, Some(0.25));
        assert_eq!(
            leaf.hashes,
            ["184467440737095516170".parse::<i128>().unwrap()]
        );
    }

    #[test]
    fn schema_rejects_unknown_fields_alias_conflicts_and_scope_collisions() {
        let base = json!({
            "id": "trace", "models": ["m"], "block_size": 16,
            "hash_id_scope": "local", "requests": [{
                "t": 0, "type": "n", "model": "m", "in": 16,
                "out": 1, "hash_ids": [1]
            }]
        });
        let mut unknown = base.clone();
        unknown["foreign"] = json!(true);
        assert!(
            parse_trace(&raw(&unknown))
                .unwrap_err()
                .to_string()
                .contains("unknown field")
        );

        let mut aliases = base.clone();
        aliases["requests"][0]["input_length"] = json!(16);
        assert!(
            parse_trace(&raw(&aliases))
                .unwrap_err()
                .to_string()
                .contains("cannot provide both")
        );

        let mut collision = base;
        collision["requests"] = json!([{
            "t": 0, "type": "subagent", "agent_id": "trace",
            "subagent_type": "x", "status": "completed", "requests": [], "models": []
        }]);
        assert!(
            parse_trace(&raw(&collision))
                .unwrap_err()
                .to_string()
                .contains("collides")
        );
    }

    #[test]
    fn nullable_and_nonnullable_optional_integer_fields_remain_distinct() {
        let accepted = json!({
            "id": "trace", "models": ["m"], "block_size": 16,
            "hash_id_scope": "local", "requests": [{
                "t": 0, "type": "subagent", "agent_id": "child",
                "subagent_type": "x", "status": "async_launched",
                "duration_ms": null, "total_tokens": null, "tool_use_count": null,
                "requests": [{"t":0,"type":"n","model":"m","in":1,"out":1}],
                "models": []
            }]
        });
        parse_trace(&raw(&accepted)).unwrap();
        let mut rejected = accepted;
        rejected["requests"][0]["tool_tokens"] = Value::Null;
        assert!(parse_trace(&raw(&rejected)).is_err());
    }

    #[test]
    fn duplicate_hash_keys_reject_with_the_base_structural_diagnostic() {
        // A repeated modeled field is rejected before any schema check. A last-wins
        // `hash_ids` would change the lineage used for flattening.
        for (line, field) in [
            (
                r#"{"id":"trace","models":["m"],"block_size":16,"hash_id_scope":"local","requests":[],"requests":[]}"#,
                "requests",
            ),
            (
                r#"{"id":"trace","models":["m"],"block_size":16,"hash_id_scope":"local","requests":[{"t":0,"type":"n","model":"m","in":1,"out":1,"hash_ids":[1],"hash_ids":[2]}]}"#,
                "hash_ids",
            ),
            (
                r#"{"id":"trace","models":["m"],"block_size":16,"hash_id_scope":"local","requests":[{"t":0,"type":"subagent","agent_id":"child","subagent_type":"x","status":"completed","models":[],"requests":[],"requests":[]}]}"#,
                "requests",
            ),
        ] {
            let raw = RawValue::from_string(line.to_string()).unwrap();
            let error = parse_trace(&raw).unwrap_err().to_string();
            // Prefix-identical to base, not byte-identical: base's message came
            // from a derived serde decode and carried an ` at line L column C`
            // suffix that this reconstruction has no position to produce.
            assert!(
                error.starts_with(&format!(
                    "WEKA trace: invalid hash structure: duplicate field `{field}`"
                )),
                "{error}"
            );
        }
    }

    #[test]
    fn duplicate_root_hash_ids_stays_an_unknown_field() {
        // The trace root's hash skeleton models only `requests`, so a repeated
        // root `hash_ids` keeps the unknown-field diagnostic base produced.
        let raw = RawValue::from_string(
            r#"{"id":"trace","models":["m"],"block_size":16,"hash_id_scope":"local","hash_ids":[1],"hash_ids":[2],"requests":[{"t":0,"type":"n","model":"m","in":1,"out":1}]}"#
                .to_string(),
        )
        .unwrap();
        let error = parse_trace(&raw).unwrap_err().to_string();
        assert!(
            error.contains(r#"contains unknown field "hash_ids""#),
            "{error}"
        );
    }

    #[test]
    fn invalid_hash_container_precedes_unknown_top_level_field() {
        for hashes in [json!(null), json!({}), json!("hash"), json!(1)] {
            let trace = json!({
                "id": "trace", "models": ["m"], "block_size": 16,
                "hash_id_scope": "local", "foreign": true, "requests": [{
                    "t": 0, "type": "n", "model": "m", "in": 16,
                    "out": 1, "hash_ids": hashes
                }]
            });
            let error = parse_trace(&raw(&trace)).unwrap_err().to_string();
            assert!(
                error.starts_with("WEKA trace: invalid hash structure:"),
                "{error}"
            );
            assert!(!error.contains("unknown field"), "{error}");
            assert!(error.contains("expected a sequence"), "{error}");
            assert!(error.contains(" at line 1 column "), "{error}");

            let mut nested = trace;
            let leaf = nested["requests"][0].take();
            nested["requests"] = json!([{"requests": [leaf]}]);
            let error = parse_trace(&raw(&nested)).unwrap_err().to_string();
            assert!(
                error.starts_with("WEKA trace: invalid hash structure:"),
                "{error}"
            );
            assert!(!error.contains("unknown field"), "{error}");
        }
    }

    #[test]
    fn missing_and_wrong_type_diagnostics_keep_the_base_location_labels() {
        let missing_type = json!({
            "id": "trace", "models": ["m"], "block_size": 16,
            "hash_id_scope": "local", "requests": [{"t": 0, "model": "m", "in": 1, "out": 1}]
        });
        let error = parse_trace(&raw(&missing_type)).unwrap_err().to_string();
        assert!(
            error.contains(r#"requests[0] is missing "type""#),
            "{error}"
        );

        let wrong_type = json!({
            "id": "trace", "models": ["m"], "block_size": 16,
            "hash_id_scope": "local", "requests": [{"t": 0, "type": 7, "model": "m", "in": 1, "out": 1}]
        });
        let error = parse_trace(&raw(&wrong_type)).unwrap_err().to_string();
        assert!(
            error.contains("requests[0].type must be a string"),
            "{error}"
        );

        let missing_model = json!({
            "id": "trace", "models": ["m"], "block_size": 16,
            "hash_id_scope": "local", "requests": [{"t": 0, "type": "n", "in": 1, "out": 1}]
        });
        let error = parse_trace(&raw(&missing_model)).unwrap_err().to_string();
        assert!(
            error.contains(r#"requests[0] is missing "model""#),
            "{error}"
        );

        let wrong_id = json!({
            "id": 7, "models": ["m"], "block_size": 16,
            "hash_id_scope": "local", "requests": []
        });
        let error = parse_trace(&raw(&wrong_id)).unwrap_err().to_string();
        assert!(error.contains("WEKA trace.id must be a string"), "{error}");
    }

    /// Pin the depth budget the wire-only Hugging Face routes rely on.
    ///
    /// `parse_trace` decodes each document with a standalone
    /// `serde_json::from_str::<RawEntry>`, which starts serde_json's 128-level
    /// budget fresh. `check_recursion` decrements `remaining_depth` before it
    /// tests for zero (serde_json 1.0.151 `de.rs:1372-1378`), so at most 127
    /// nested containers are accepted and the 128th is refused. The Hugging
    /// Face Viewer envelope (`{"rows":[{"row":…}]}`) spent three levels before
    /// the row, capping it at 124; the wire-only routes now accept the 125–127
    /// band and still refuse 128 or more.
    #[test]
    fn standalone_raw_entry_decode_accepts_127_nested_containers_and_refuses_128() {
        // `containers` total: the entry object plus `containers - 1` arrays
        // under one unknown member, which `RawEntry` decodes as a `Value`.
        fn entry(containers: usize) -> String {
            assert!(containers >= 2);
            format!(
                r#"{{"id":"trace","models":[],"nested":{}}}"#,
                "[".repeat(containers - 1) + &"]".repeat(containers - 1)
            )
        }

        for accepted in [2, 124, 125, 126, 127] {
            assert!(
                serde_json::from_str::<RawEntry<'_>>(&entry(accepted)).is_ok(),
                "a standalone decode must accept {accepted} nested containers"
            );
        }
        println!("from_str::<RawEntry>: accepted 127 nested containers");
        for refused in [128, 129] {
            assert!(
                serde_json::from_str::<RawEntry<'_>>(&entry(refused)).is_err(),
                "a standalone decode must refuse {refused} nested containers"
            );
        }
        println!("from_str::<RawEntry>: refused 128 nested containers");
    }
}
