// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serde DTOs for recorded-agent replay input.

use std::borrow::Cow;
use std::fmt;

use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, value::RawValue};

pub(crate) use aiperf_core::model::graph::driver::ReplayTaskIdentity;

/// Strict replay-manifest defaults shared by every selected task.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayDefaults {
    /// Reference runner configuration profile.
    pub config: String,
    /// Maximum agent steps.
    pub step_limit: u64,
    /// Maximum agent cost.
    pub cost_limit: f64,
    /// Task environment class.
    pub environment_class: String,
    /// Docker network policy.
    pub docker_network: String,
    /// Per-inference timeout in seconds.
    pub per_inference_timeout: f64,
    /// Fallback generation cap for recordings without completion usage.
    pub fallback_max_output_tokens: u64,
    /// Resolved sampling temperature.
    pub temperature: f64,
    /// Resolved nucleus sampling probability.
    pub top_p: f64,
    /// Resolved top-k sampling cap.
    pub top_k: u64,
    /// Resolved min-p sampling probability.
    pub min_p: f64,
    /// Whether reference stream timing is enabled.
    pub stream_for_timing: bool,
    /// Whether raw OpenAI stream timing is enabled.
    pub raw_openai_stream_for_replay_timing: bool,
    /// Whether recorded generation caps are replayed.
    pub replay_max_tokens_from_recording: bool,
    /// Extra generation-cap margin.
    pub replay_max_tokens_margin: u64,
    /// Exact extra request-body object wire.
    pub extra_request_body: Box<RawValue>,
    /// Whether profiling requests isolate cross-run cache state.
    pub cross_run_cache_isolation: bool,
    /// Whether a trace-local warmup is enabled.
    pub warmup: bool,
    /// Reference metric boundary.
    pub measurement_scope: String,
}

/// Source-corpus totals pinned by a replay manifest.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExpectedCorpusShape {
    /// Sum of source model-call input tokens.
    pub total_isl: u64,
    /// Sum of each trace's initial and positive input-token growth.
    pub isl_delta: u64,
    /// Largest source model-call input length.
    pub peak_isl: u64,
    /// Sum of source model-call output tokens.
    pub total_osl: u64,
    /// Successful source model-call count.
    pub model_calls: u64,
    /// Completed source tool-command count.
    pub tool_calls: u64,
    /// Sum of completed source tool-command durations in milliseconds.
    pub tool_duration_ms: f64,
    /// Largest completed source tool-command duration in milliseconds.
    pub max_tool_call_duration_ms: f64,
    /// Source tool-command timeout count.
    pub timed_out_tool_calls: u64,
}

/// Strictly modeled task entry in a replay manifest.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestTask {
    #[serde(flatten)]
    pub identity: ReplayTaskIdentity,
    pub recording: String,
}

/// Recorded-agent manifest with preserved descriptive provenance.
#[derive(Clone, Debug, Deserialize)]
pub struct RecordedAgentReplayManifest {
    /// Human-readable workload name.
    pub name: String,
    /// Required replay mode.
    pub mode: String,
    /// Defaults used by every recorded task.
    pub defaults: ReplayDefaults,
    /// Expected source-corpus totals.
    pub aggregate: ExpectedCorpusShape,
    /// Ordered replay tasks.
    #[serde(rename = "tasks")]
    pub tasks: Vec<ManifestTask>,
    /// Attribution retained verbatim for run provenance.
    pub attribution: Map<String, Value>,
    /// Unknown descriptive manifest fields retained for provenance.
    #[serde(flatten)]
    pub provenance: Map<String, Value>,
}

/// Recording metadata relevant to replay identity and environment selection.
#[derive(Clone, Debug, Deserialize, Default)]
pub struct RecordedAgentMetadata {
    /// Preferred upstream task identity.
    #[serde(default)]
    pub instance_id: Option<String>,
    /// Fallback upstream task identity.
    #[serde(default)]
    pub task_id: Option<String>,
    /// Source benchmark name.
    #[serde(default)]
    pub benchmark: Option<String>,
    /// Recorded model name.
    #[serde(default)]
    pub model_name: Option<String>,
    /// Preferred SWE image.
    #[serde(default)]
    pub docker_image: Option<String>,
    /// Source manifest identifier.
    #[serde(default)]
    pub manifest: Option<String>,
    /// Upstream instance metadata retained without reshaping.
    #[serde(default)]
    pub instance: Option<Value>,
}

/// Replay-relevant envelope for one Mini-SWE-Agent recording.
#[derive(Clone, Debug, Deserialize)]
pub struct RecordedAgentRecording {
    /// Optional writer/curation marker, which does not govern replay admission.
    #[serde(default)]
    pub format: Option<Value>,
    /// Source task metadata.
    #[serde(default)]
    pub metadata: RecordedAgentMetadata,
    /// Ordered source events.
    pub events: Vec<RecordedAgentEvent>,
}

/// One recorded shell command tied to the source assistant tool-call identifier.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RecordedToolCommand {
    /// Shell command selected by the source assistant.
    pub command: String,
    /// Source OpenAI-compatible tool-call identifier, when the action used native tool calling.
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// One source event.
#[derive(Clone, Debug, Deserialize)]
pub struct RecordedAgentEvent {
    /// Source event identifier.
    pub id: u64,
    /// Source event type.
    #[serde(rename = "type")]
    pub event_type: String,
    /// Source event end time in seconds.
    pub timestamp: f64,
    /// Optional source duration in integer nanoseconds.
    #[serde(default)]
    pub duration_ns: Option<u64>,
    /// Optional source step.
    #[serde(default)]
    pub step: Option<u64>,
    /// Recorded request used by a model-call event.
    #[serde(default)]
    pub provider_request: Option<RecordedProviderRequest>,
    /// Exact recorded assistant message wire, including source tool-call identifiers.
    #[serde(default)]
    pub response_message: Option<Box<RawValue>>,
    /// Recorded tool action.
    #[serde(default)]
    pub action: Option<Value>,
    /// Recorded terminal error.
    #[serde(default)]
    pub error: Option<Value>,
}

/// Replay-safe recorded model request fields.
#[derive(Clone, Debug, Deserialize)]
pub struct RecordedProviderRequest {
    /// Exact source message array.
    #[serde(default)]
    pub messages: Option<Vec<Box<RawValue>>>,
    /// Exact source tool array.
    #[serde(default)]
    pub tools: Option<Box<RawValue>>,
    /// Recorded tool-selection control, preserved for capability-aware lowering.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Recorded parallel tool-call control, preserved for capability-aware lowering.
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    /// Optional recorded model override.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional recorded sampling temperature.
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Optional recorded sampling top-p.
    #[serde(default)]
    pub top_p: Option<f64>,
    /// Optional recorded generation cap.
    #[serde(default)]
    pub max_tokens: Option<u64>,
}

pub(super) fn normalize_recorded_assistant_response(
    response: &RawValue,
) -> Result<(Value, Vec<u8>), String> {
    let mut value: Value = serde_json::from_str(response.get())
        .map_err(|error| format!("is invalid JSON: {error}"))?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| "must be an assistant message".to_string())?;
    match object.get("role") {
        Some(Value::String(role)) if role == "assistant" => {
            return Ok((value, response.get().as_bytes().to_vec()));
        }
        Some(_) => return Err("must be an assistant message".into()),
        None => {
            object.insert("role".into(), Value::String("assistant".into()));
        }
    }
    let wire =
        serde_json::to_vec(&value).map_err(|error| format!("could not be normalized: {error}"))?;
    Ok((value, wire))
}

/// Top-level `role` member of one recorded provider message.
///
/// Lowering needs the role to build the prompt segment for every retained
/// message, so reading it must not materialize a value tree for the message
/// body.
pub(super) enum RecordedMessageRole<'a> {
    /// The message carries no `role` member.
    Absent,
    /// The message carries a string `role`.
    Text(Cow<'a, str>),
    /// The message carries a `role` member that is not a string.
    NonText,
}

/// Validate the JSON properties that a lexical skip does not check.
///
/// `RawValue` capture and `IgnoredAny` skip a value lexically: they never
/// validate a `\u` surrogate pair, range-check a number, or count nesting
/// depth. A message is forwarded upstream on its exact recorded bytes, so an
/// invalid escape, an out-of-range number, or an over-deep value inside a
/// member this probe does not read would otherwise be accepted and forwarded as
/// if it were valid JSON. This scans the exact bytes without allocating, so the
/// load path's allocation count is unchanged.
fn validate_message_json(text: &str) -> Result<(), String> {
    // serde_json rejects the 128th nested container; match that boundary.
    const MAX_DEPTH: usize = 128;
    let bytes = text.as_bytes();
    let mut index = 0_usize;
    let mut depth = 0_usize;
    while index < bytes.len() {
        match bytes[index] {
            b'"' => index = validate_string(bytes, index + 1)?,
            b'[' | b'{' => {
                depth += 1;
                if depth >= MAX_DEPTH {
                    return Err("recursion limit exceeded".into());
                }
                index += 1;
            }
            b']' | b'}' => {
                depth = depth.saturating_sub(1);
                index += 1;
            }
            b'-' | b'0'..=b'9' => {
                let start = index;
                index += 1;
                while index < bytes.len()
                    && matches!(bytes[index], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
                {
                    index += 1;
                }
                validate_number(&text[start..index])?;
            }
            _ => index += 1,
        }
    }
    Ok(())
}

/// Scan one string body starting just past its opening quote and return the
/// index past its closing quote, rejecting an invalid escape or lone surrogate.
fn validate_string(bytes: &[u8], mut index: usize) -> Result<usize, String> {
    while index < bytes.len() {
        match bytes[index] {
            b'"' => return Ok(index + 1),
            b'\\' => {
                index += 1;
                match bytes.get(index) {
                    Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => index += 1,
                    Some(b'u') => {
                        let (unit, next) = read_hex4(bytes, index + 1)?;
                        index = next;
                        if (0xD800..=0xDBFF).contains(&unit) {
                            // A high surrogate must be followed by a low one.
                            if bytes.get(index) != Some(&b'\\')
                                || bytes.get(index + 1) != Some(&b'u')
                            {
                                return Err("lone leading surrogate in hex escape".into());
                            }
                            let (low, next) = read_hex4(bytes, index + 2)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("lone leading surrogate in hex escape".into());
                            }
                            index = next;
                        } else if (0xDC00..=0xDFFF).contains(&unit) {
                            return Err("lone trailing surrogate in hex escape".into());
                        }
                    }
                    _ => return Err("invalid escape".into()),
                }
            }
            _ => index += 1,
        }
    }
    Err("unterminated string".into())
}

/// Read one four-digit hexadecimal escape unit.
fn read_hex4(bytes: &[u8], start: usize) -> Result<(u16, usize), String> {
    let mut value = 0_u16;
    for offset in 0..4 {
        let byte = *bytes
            .get(start + offset)
            .ok_or_else(|| "unterminated unicode escape".to_string())?;
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => return Err("invalid unicode escape".into()),
        };
        value = (value << 4) | u16::from(digit);
    }
    Ok((value, start + 4))
}

/// Reject a number lexeme outside `serde_json`'s accepted range.
fn validate_number(lexeme: &str) -> Result<(), String> {
    let is_integer = !(lexeme.contains('.') || lexeme.contains('e') || lexeme.contains('E'));
    if is_integer && (lexeme.parse::<u64>().is_ok() || lexeme.parse::<i64>().is_ok()) {
        return Ok(());
    }
    match lexeme.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(()),
        _ => Err(format!("number out of range: {lexeme}")),
    }
}

/// Read only the top-level `role` of one recorded message.
///
/// `Ok(None)` means the message is not a JSON object; `Err` means it is not
/// valid JSON. Both cases are rejected by the lowering caller with the same
/// diagnostics a value-tree parse produced.
pub(super) fn recorded_message_role(
    message: &RawValue,
) -> Result<Option<RecordedMessageRole<'_>>, String> {
    let text = message.get();
    validate_message_json(text)?;
    serde_json::from_str::<MessageRoleProbe>(text)
        .map(|probe| probe.0)
        .map_err(|error| error.to_string())
}

/// Deserialization wrapper that distinguishes a non-object from an object.
struct MessageRoleProbe<'a>(Option<RecordedMessageRole<'a>>);

impl<'de> Deserialize<'de> for MessageRoleProbe<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct RoleVisitor;

        impl<'de> Visitor<'de> for RoleVisitor {
            type Value = MessageRoleProbe<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut role = RecordedMessageRole::Absent;
                while let Some(is_role) = map.next_key_seed(RoleKey)? {
                    if is_role {
                        role = map.next_value::<RoleValue>()?.0;
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(MessageRoleProbe(Some(role)))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(MessageRoleProbe(None))
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(MessageRoleProbe(None))
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(MessageRoleProbe(None))
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(MessageRoleProbe(None))
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(MessageRoleProbe(None))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(MessageRoleProbe(None))
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while sequence.next_element::<IgnoredAny>()?.is_some() {}
                Ok(MessageRoleProbe(None))
            }
        }

        deserializer.deserialize_any(RoleVisitor)
    }
}

/// Map-key seed that recognizes the `role` member without allocating a key.
struct RoleKey;

impl<'de> DeserializeSeed<'de> for RoleKey {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct KeyVisitor;

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = bool;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a message member name")
            }

            fn visit_str<E>(self, key: &str) -> Result<Self::Value, E> {
                Ok(key == "role")
            }

            fn visit_borrowed_str<E>(self, key: &'de str) -> Result<Self::Value, E> {
                Ok(key == "role")
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

/// `role` member value: a string is retained, every other shape is `NonText`.
struct RoleValue<'a>(RecordedMessageRole<'a>);

impl<'de> Deserialize<'de> for RoleValue<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ValueVisitor;

        impl<'de> Visitor<'de> for ValueVisitor {
            type Value = RoleValue<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a message role")
            }

            fn visit_str<E>(self, role: &str) -> Result<Self::Value, E> {
                Ok(RoleValue(RecordedMessageRole::Text(Cow::Owned(
                    role.to_owned(),
                ))))
            }

            fn visit_borrowed_str<E>(self, role: &'de str) -> Result<Self::Value, E> {
                Ok(RoleValue(RecordedMessageRole::Text(Cow::Borrowed(role))))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(RoleValue(RecordedMessageRole::NonText))
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(RoleValue(RecordedMessageRole::NonText))
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(RoleValue(RecordedMessageRole::NonText))
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(RoleValue(RecordedMessageRole::NonText))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RoleValue(RecordedMessageRole::NonText))
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while sequence.next_element::<IgnoredAny>()?.is_some() {}
                Ok(RoleValue(RecordedMessageRole::NonText))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(RoleValue(RecordedMessageRole::NonText))
            }
        }

        deserializer.deserialize_any(ValueVisitor)
    }
}

/// Normalize one recorded assistant message to its retained wire bytes.
///
/// A response that already names the `assistant` role keeps its exact recorded
/// bytes, so the common case never builds a value tree. Only a response with
/// no `role` member takes the normalizing path that inserts one.
///
/// The common case lends the authored slice: the only consumer interns these
/// bytes, and interning copies them into the segment arena, so an intermediate
/// owned buffer would be a second copy of every response wire.
pub(super) fn normalized_assistant_response_wire(
    response: &RawValue,
) -> Result<Cow<'_, [u8]>, String> {
    match recorded_message_role(response).map_err(|error| format!("is invalid JSON: {error}"))? {
        Some(RecordedMessageRole::Text(role)) => {
            let role: &str = &role;
            if role == "assistant" {
                Ok(Cow::Borrowed(response.get().as_bytes()))
            } else {
                Err("must be an assistant message".into())
            }
        }
        Some(RecordedMessageRole::NonText) => Err("must be an assistant message".into()),
        Some(RecordedMessageRole::Absent) => {
            normalize_recorded_assistant_response(response).map(|(_, wire)| Cow::Owned(wire))
        }
        None => Err("must be an assistant message".into()),
    }
}

/// Recorded token usage retained for one assistant response.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RecordedUsage {
    /// Recorded prompt token count, absent when the source reported none.
    pub(super) prompt_tokens: Option<u64>,
    /// Recorded completion token count, absent when the source reported none.
    pub(super) completion_tokens: Option<u64>,
}

/// Read `/extra/response/usage` counters without materializing a value tree.
///
/// The walk reproduces `Value::pointer` exactly: every intermediate must be a
/// JSON object, so an array or scalar at any level leaves the counters absent;
/// duplicate object keys take the last value, as `serde_json::Value` parsing
/// does; and a counter counts only when it is a non-negative integer. Absent or
/// unreachable counters stay absent rather than becoming a fabricated zero.
pub(super) fn recorded_response_usage(response: &RawValue) -> RecordedUsage {
    // A document the `Value` reader rejected yields no counters, exactly as the
    // pointer walk over a failed parse did. The walk below drops unread members
    // with `IgnoredAny`, which skips numbers and nesting without the range and
    // recursion limits, so validate the exact bytes first.
    if validate_message_json(response.get()).is_err() {
        return RecordedUsage::default();
    }
    serde_json::from_str::<UsageProbe>(response.get())
        .map(|probe| probe.0)
        .unwrap_or_default()
}

/// `/extra/response/usage` read without materializing a value tree.
struct UsageProbe(RecordedUsage);

impl<'de> Deserialize<'de> for UsageProbe {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        UsageStep(&["extra", "response", "usage"])
            .deserialize(deserializer)
            .map(UsageProbe)
    }
}

/// One step of the `/extra/response/usage` walk.
///
/// An empty path means this value is the counters object. Every non-empty step
/// accepts only a JSON object and replaces the previous result with the value
/// of the last matching member, so a duplicate key behaves as it did under
/// `serde_json::Value` parsing.
struct UsageStep(&'static [&'static str]);

impl<'de> DeserializeSeed<'de> for UsageStep {
    type Value = RecordedUsage;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(UsageStepVisitor(self.0))
    }
}

/// Visitor for one [`UsageStep`]; every non-object shape is "no value found".
struct UsageStepVisitor(&'static [&'static str]);

impl<'de> Visitor<'de> for UsageStepVisitor {
    type Value = RecordedUsage;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a recorded response member")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let Some((member, rest)) = self.0.split_first() else {
            return read_usage_counters(map);
        };
        let mut usage = RecordedUsage::default();
        while let Some(is_member) = map.next_key_seed(MemberKey(member))? {
            if is_member {
                usage = map.next_value_seed(UsageStep(rest))?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(usage)
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while sequence.next_element::<IgnoredAny>()?.is_some() {}
        Ok(RecordedUsage::default())
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(RecordedUsage::default())
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(RecordedUsage::default())
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(RecordedUsage::default())
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(RecordedUsage::default())
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(RecordedUsage::default())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(RecordedUsage::default())
    }
}

/// Map-key seed that recognizes one member name without allocating a key.
struct MemberKey(&'static str);

impl<'de> DeserializeSeed<'de> for MemberKey {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct KeyVisitor(&'static str);

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = bool;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a recorded response member name")
            }

            fn visit_str<E>(self, key: &str) -> Result<Self::Value, E> {
                Ok(key == self.0)
            }
        }

        deserializer.deserialize_str(KeyVisitor(self.0))
    }
}

/// Read the counters object, keeping the last value of a duplicated key.
fn read_usage_counters<'de, A>(mut map: A) -> Result<RecordedUsage, A::Error>
where
    A: MapAccess<'de>,
{
    let mut usage = RecordedUsage::default();
    while let Some(counter) = map.next_key_seed(CounterKeySeed)? {
        match counter {
            CounterKey::Prompt => usage.prompt_tokens = map.next_value::<TolerantCount>()?.0,
            CounterKey::Completion => {
                usage.completion_tokens = map.next_value::<TolerantCount>()?.0;
            }
            CounterKey::Other => {
                map.next_value::<IgnoredAny>()?;
            }
        }
    }
    Ok(usage)
}

/// One recorded usage counter name.
enum CounterKey {
    Prompt,
    Completion,
    Other,
}

/// Map-key seed that classifies a counter name without allocating a key.
struct CounterKeySeed;

impl<'de> DeserializeSeed<'de> for CounterKeySeed {
    type Value = CounterKey;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct KeyVisitor;

        impl<'de> Visitor<'de> for KeyVisitor {
            type Value = CounterKey;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a recorded usage counter name")
            }

            fn visit_str<E>(self, key: &str) -> Result<Self::Value, E> {
                Ok(match key {
                    "prompt_tokens" => CounterKey::Prompt,
                    "completion_tokens" => CounterKey::Completion,
                    _ => CounterKey::Other,
                })
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

/// An unsigned integer counter, or absent for every other JSON shape.
#[derive(Default)]
struct TolerantCount(Option<u64>);

impl<'de> Deserialize<'de> for TolerantCount {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct CountVisitor;

        impl<'de> Visitor<'de> for CountVisitor {
            type Value = TolerantCount;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an unsigned integer token count")
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
                Ok(TolerantCount(Some(value)))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
                Ok(TolerantCount(u64::try_from(value).ok()))
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(TolerantCount(None))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(TolerantCount(None))
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(TolerantCount(None))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(TolerantCount(None))
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while sequence.next_element::<IgnoredAny>()?.is_some() {}
                Ok(TolerantCount(None))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(TolerantCount(None))
            }
        }

        deserializer.deserialize_any(CountVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Capture a message the way the recording decoder does: on its exact
    /// bytes, without validating members the role probe does not read.
    fn captured(text: &str) -> Box<RawValue> {
        serde_json::from_str(text).expect("the recording decoder captures raw message bytes")
    }

    /// The common path lends the authored slice, so the retained wire must be
    /// the recorded bytes exactly — not a re-serialized equivalent.
    #[test]
    fn normalized_assistant_response_wire_keeps_the_authored_bytes() {
        let authored = r#"{"role":"assistant","content":"exact","n":42}"#;
        let message = captured(authored);
        let wire = normalized_assistant_response_wire(&message).expect("assistant message");
        assert_eq!(&*wire, authored.as_bytes());
    }

    /// The role-less path owns a normalized wire, and the inserted role is the
    /// only change to the recorded bytes.
    #[test]
    fn normalized_assistant_response_wire_owns_the_inserted_role_bytes() {
        let message = captured(r#"{"content":"exact"}"#);
        let wire = normalized_assistant_response_wire(&message).expect("role-less message");
        assert_eq!(wire.as_ref(), br#"{"content":"exact","role":"assistant"}"#);
    }

    #[test]
    fn role_probe_rejects_a_lone_surrogate_in_an_ignored_member() {
        let message = captured(r#"{"role":"user","content":"\ud800"}"#);
        assert!(recorded_message_role(&message).is_err());
    }

    #[test]
    fn role_probe_rejects_an_out_of_range_number_in_an_ignored_member() {
        let message = captured(r#"{"role":"user","meta":1e400}"#);
        assert!(recorded_message_role(&message).is_err());
    }

    #[test]
    fn role_probe_rejects_nesting_past_the_json_depth_limit() {
        let deep = format!(
            r#"{{"role":"user","deep":{}{}}}"#,
            "[".repeat(200),
            "]".repeat(200)
        );
        let message = captured(&deep);
        assert!(recorded_message_role(&message).is_err());
    }

    #[test]
    fn role_probe_still_reads_a_valid_message() {
        // The validating scan must not reject ordinary escapes, a valid
        // surrogate pair, or in-range numbers.
        let message =
            captured(r#"{"role":"user","content":"line\nbreak \"quoted\" 😀","n":42,"f":1.5}"#);
        assert!(matches!(
            recorded_message_role(&message),
            Ok(Some(RecordedMessageRole::Text(role))) if role == "user"
        ));
    }

    #[test]
    fn validating_scan_accepts_a_surrogate_pair() {
        // Built at runtime so this source carries no `\u` escape of its own.
        let pair = format!("{}ud83d{}ude00", '\\', '\\');
        let message = format!(r#"{{"role":"user","content":"{pair}"}}"#);
        assert!(validate_message_json(&message).is_ok());
    }
}
