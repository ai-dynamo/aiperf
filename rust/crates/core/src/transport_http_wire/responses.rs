// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Responses HTTP continuation wire lowering.

use bytes::{Buf, Bytes};
use serde_json::Value;
use std::fmt;

use crate::model::exchange::endpoint::CurrentTurnBoundary;

/// Errors while reducing a full Responses request to a continuation request.
#[derive(Debug)]
pub enum ResponsesContinuationError {
    /// The body was not a JSON object with an `input` array.
    MissingInput,
    /// The full history did not include the assistant item that delimits new input.
    MissingAssistantItem,
    /// No new user input remained after the assistant item.
    MissingNewInput,
    /// The body could not be parsed or reserialized as JSON.
    Json(serde_json::Error),
}

impl fmt::Display for ResponsesContinuationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingInput => {
                formatter.write_str("Responses continuation request must contain an input array")
            }
            Self::MissingAssistantItem => formatter
                .write_str("Responses continuation request must contain an assistant input item"),
            Self::MissingNewInput => formatter.write_str(
                "Responses continuation request must retain new input after the assistant item",
            ),
            Self::Json(error) => write!(
                formatter,
                "Responses continuation request JSON error: {error}"
            ),
        }
    }
}

impl std::error::Error for ResponsesContinuationError {}

impl From<serde_json::Error> for ResponsesContinuationError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

/// A reduced continuation request plus the system-prompt bookkeeping its
/// dispatch must commit.
#[derive(Debug)]
pub struct ResponsesContinuation {
    /// The continuation request body.
    pub body: Bytes,
    /// Whether the served history now holds the verbatim system prompt as an
    /// input item, so a later turn chained onto it must not resend it.
    pub system_prompt_in_stored_history: bool,
}

/// Check whether a body can contain an authored continuation identity without
/// materializing retained body slices. Escaped keys also require the JSON probe.
/// A positive result is conservative: a needle can occur inside unrelated data.
pub fn may_have_authored_previous_response_id(mut body: impl Buf) -> bool {
    const ID: &[u8] = b"previous_response_id";
    const RETAINED: usize = ID.len() - 1;
    let contains_needle = |bytes: &[u8]| {
        memchr::memmem::find(bytes, ID).is_some() || memchr::memmem::find(bytes, b"\\u").is_some()
    };
    // Only a needle spanning chunks needs a copy, bounded independently of the
    // payload size. Retain enough bytes even when a key spans many tiny chunks.
    let mut overlap = [0_u8; RETAINED * 2];
    let mut retained = 0;
    while body.has_remaining() {
        let chunk = body.chunk();
        if contains_needle(chunk) {
            return true;
        }
        let prefix = chunk.len().min(RETAINED);
        overlap[retained..retained + prefix].copy_from_slice(&chunk[..prefix]);
        let combined = retained + prefix;
        if contains_needle(&overlap[..combined]) {
            return true;
        }
        if chunk.len() >= RETAINED {
            overlap[..RETAINED].copy_from_slice(&chunk[chunk.len() - RETAINED..]);
            retained = RETAINED;
        } else {
            let start = combined.saturating_sub(RETAINED);
            overlap.copy_within(start..combined, 0);
            retained = combined - start;
        }
        body.advance(chunk.len());
    }
    false
}

/// Probe only the top-level authored continuation identity of a headless turn.
///
/// Callers must prefer a live automatic head, including over authored null
/// (native seed-and-progress). Null, empty, and non-string
/// authored values select no chain and stay on the wire for the provider.
/// Unrelated values are skipped without constructing a JSON DOM, even when
/// they contain Unicode escapes. Escaped keys and last-key-wins semantics match
/// the full request parser.
pub fn authored_previous_response_id(body: &[u8]) -> Option<String> {
    use serde::de::{IgnoredAny, MapAccess, Visitor};

    // Neither a literal nor an escaped spelling can occur without a needle.
    if !may_have_authored_previous_response_id(body) {
        return None;
    }

    #[derive(serde::Deserialize)]
    #[serde(field_identifier)]
    enum Field {
        #[serde(rename = "previous_response_id")]
        Identity,
        #[serde(other)]
        Other,
    }

    struct Identity;
    impl<'de> Visitor<'de> for Identity {
        type Value = Option<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a Responses request object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut identity = None;
            while let Some(field) = map.next_key::<Field>()? {
                match field {
                    Field::Identity => {
                        identity = match map.next_value::<Value>()? {
                            Value::String(id) if !id.is_empty() => Some(id),
                            _ => None,
                        };
                    }
                    Field::Other => {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
            }
            Ok(identity)
        }
    }

    let mut deserializer = serde_json::Deserializer::from_slice(body);
    let identity = serde::Deserializer::deserialize_map(&mut deserializer, Identity).ok()?;
    deserializer.end().ok()?;
    identity
}

/// Replace a full Responses history with only its current turn's items and
/// attach the completed predecessor response id.
///
/// `current_turn_boundary` records how many trailing items of `input` belong to
/// the current (last authored) turn, plus the endpoint-assembled details the
/// rewrite must undo. The oracle renders `build_messages([turns[-1]])`, so every
/// authored item of the current row survives — including an assistant item that
/// the server's previous live response is not interchangeable with. When the
/// endpoint recorded no boundary (a raw authored body, or a dialect that has no
/// message-array turn structure), the rewrite falls back to the last
/// assistant-shaped element, which is the only boundary such a body carries.
///
/// `system_prompt_in_stored_history` says whether the chain this request
/// continues already holds the verbatim system prompt as an input item. When
/// it does, top-level `instructions` is dropped: `instructions` is not carried
/// across `previous_response_id` but stored input items are, so sending it
/// again would double the prompt. When it does not, the prompt must travel
/// again, and it merges into the newest turn's authored leading `role: system`
/// item when there is one — the same de-dup the endpoint applies to a
/// non-chained request, where the oracle renders only the newest turn.
///
/// The caller resolves live-head versus headless-authored identity before this
/// rewrite and retains continuation state outside serialized run contracts.
pub fn with_previous_response_id(
    body: &[u8],
    previous_response_id: &str,
    system_prompt_in_stored_history: bool,
    current_turn_boundary: Option<&CurrentTurnBoundary>,
) -> Result<ResponsesContinuation, ResponsesContinuationError> {
    let mut payload: Value = serde_json::from_slice(body)?;
    let object = payload
        .as_object_mut()
        .ok_or(ResponsesContinuationError::MissingInput)?;
    if current_turn_boundary.is_some_and(|boundary| boundary.verbatim_input) {
        // Authored extras replace `input` after the synthesized array, so there
        // is no synthesized boundary to reduce. Preserve array and scalar forms
        // verbatim and attach only the continuation identity.
        object.insert(
            "previous_response_id".to_string(),
            Value::String(previous_response_id.to_string()),
        );
        return Ok(ResponsesContinuation {
            body: Bytes::from(serde_json::to_vec(&payload)?),
            system_prompt_in_stored_history,
        });
    }
    let input = object
        .get_mut("input")
        .and_then(Value::as_array_mut)
        .ok_or(ResponsesContinuationError::MissingInput)?;
    let start = match current_turn_boundary {
        // A recorded boundary is authoritative even when it retains the whole
        // array: the authored current row is then the whole array and nothing
        // is prior. The boundary records a tail count, so it is unaffected by
        // how many items a captured reply splice expanded to.
        Some(boundary) => input.len().saturating_sub(boundary.tail),
        None => input
            .iter()
            .rposition(is_assistant_turn_boundary)
            .map(|index| index + 1)
            .ok_or(ResponsesContinuationError::MissingAssistantItem)?,
    };
    input.drain(..start);
    if let Some(boundary) = current_turn_boundary {
        apply_current_turn_boundary(input, boundary, system_prompt_in_stored_history)?;
    }
    if input.is_empty() {
        return Err(ResponsesContinuationError::MissingNewInput);
    }
    let system_prompt_in_stored_history = apply_system_prompt_carrier(
        object,
        system_prompt_in_stored_history,
        current_turn_boundary,
    );
    object.insert(
        "previous_response_id".to_string(),
        Value::String(previous_response_id.to_string()),
    );
    Ok(ResponsesContinuation {
        body: Bytes::from(serde_json::to_vec(&payload)?),
        system_prompt_in_stored_history,
    })
}

/// Undo the endpoint's merge of the verbatim prompt into the current turn's
/// leading item, and drop the user-context item it placed after it.
///
/// Both are only recorded when the current turn is the whole array, so the
/// merged item is `input[0]` and the context item, when present, is `input[1]`.
/// The oracle decides the merge from the chain state: when the chained history
/// already holds the prompt it applies no merge prefix, so the authored item
/// ships unmerged. When it does not, the endpoint's merged item already carries
/// the prompt and ships as-is. Either way the context item is dropped, because
/// the oracle omits `context_items` when chaining.
///
/// Both continuation owners call this after draining prior turns, so the rule
/// lives here once.
pub fn apply_current_turn_boundary(
    input: &mut Vec<Value>,
    boundary: &CurrentTurnBoundary,
    system_prompt_in_stored_history: bool,
) -> Result<(), serde_json::Error> {
    if system_prompt_in_stored_history
        && let Some(authored) = boundary.unmerged_leading_item.as_ref()
        && let Some(slot) = input.first_mut()
    {
        *slot = serde_json::from_slice(authored)?;
    }
    if boundary.user_context_item && input.len() > 1 {
        input.remove(1);
    }
    Ok(())
}

/// Apply the Responses system-prompt carrier rule to a continuation object
/// whose history has already been reduced to the new input.
///
/// `system_prompt_in_stored_history` says whether the chain this request
/// continues already holds the verbatim system prompt as an input item. When
/// it does, top-level `instructions` is dropped: `instructions` is not carried
/// across `previous_response_id` but stored input items are, so sending it
/// again would double the prompt. When it does not, the prompt must travel
/// again, and it merges into the newest turn's authored leading `role: system`
/// item when there is one — the same de-dup the endpoint applies to a
/// non-chained request, where the oracle renders only the newest turn.
///
/// Returns whether the served history now holds the prompt as an input item,
/// so a later chained turn must not resend it.
///
/// Both transports that lower a Responses continuation own the same decision:
/// the HTTP body and the WebSocket `response.create` event carry the same
/// `input`/`instructions` fields, so the rule lives here once.
pub fn apply_system_prompt_carrier(
    object: &mut serde_json::Map<String, Value>,
    system_prompt_in_stored_history: bool,
    current_turn_boundary: Option<&CurrentTurnBoundary>,
) -> bool {
    if !system_prompt_in_stored_history
        && !object.contains_key("instructions")
        && let Some(prompt) = current_turn_boundary
            .filter(|boundary| boundary.unmerged_leading_item.is_none())
            .and_then(|boundary| boundary.historical_system_prompt.as_ref())
            .and_then(|prompt| std::str::from_utf8(prompt).ok())
    {
        object.insert("instructions".into(), Value::String(prompt.to_owned()));
    }
    // Read before borrowing `input` mutably out of the same object.
    let instructions = match object.get("instructions") {
        Some(Value::String(system)) => Some(system.clone()),
        _ => None,
    };
    let merged = !system_prompt_in_stored_history
        && instructions.as_deref().is_some_and(|system| {
            object
                .get_mut("input")
                .and_then(Value::as_array_mut)
                .is_some_and(|input| merge_into_leading_system_item(input, system))
        });
    // The endpoint — or a compiled per-turn program — may already have merged
    // the prompt into an input item before this lowering ran. That item is in
    // the served history just the same, so a later chained turn must not resend
    // the prompt as `instructions`.
    let already_merged = instructions.is_none()
        && object
            .get("input")
            .and_then(Value::as_array)
            .and_then(|input| input.first())
            .and_then(|item| item.get("role"))
            .and_then(Value::as_str)
            == Some("system");
    if system_prompt_in_stored_history || merged {
        object.remove("instructions");
    }
    system_prompt_in_stored_history || merged || already_merged
}

/// Whether a rendered Responses request body carries the verbatim system
/// prompt as an input item rather than as top-level `instructions`.
///
/// The oracle records `stored_history_has_system_prompt` from the built
/// payload: a prompt sent as `instructions` is not stored, while a prompt
/// merged into an authored leading `role: system` input item is. A body whose
/// endpoint or compiled program already merged the prompt therefore records it
/// without the transport having performed the merge.
///
/// The `system` byte pre-check keeps the JSON parse off bodies that cannot
/// qualify. The `instructions` test is read from the parsed value rather than
/// from a `"instructions":` byte needle: an explicit `null` (an `extra` that
/// clears the field) carries no prompt in the envelope, and a byte needle
/// would mistake it for one.
pub fn system_prompt_shipped_as_item(body: &[u8]) -> bool {
    fn contains(body: &[u8], needle: &[u8]) -> bool {
        body.windows(needle.len()).any(|window| window == needle)
    }
    if !contains(body, br#""system""#) {
        return false;
    }
    serde_json::from_slice::<Value>(body)
        .ok()
        .is_some_and(|value| {
            let envelope_carries_prompt = value
                .get("instructions")
                .is_some_and(|instructions| !instructions.is_null());
            !envelope_carries_prompt
                && value
                    .get("input")
                    .and_then(Value::as_array)
                    .and_then(|input| input.first())
                    .and_then(|item| item.get("role"))
                    .and_then(Value::as_str)
                    == Some("system")
        })
}

/// Merge the verbatim prompt into the newest turn's authored leading `system`
/// item. Returns whether such an item was present.
fn merge_into_leading_system_item(input: &mut [Value], system: &str) -> bool {
    let Some(first) = input
        .first_mut()
        .filter(|item| item.get("role").and_then(Value::as_str) == Some("system"))
        .and_then(Value::as_object_mut)
    else {
        return false;
    };
    prepend_system_into_object(first, system);
    true
}

/// Prepend the verbatim prompt to an authored `system` input item, preserving
/// its content shape and the item's field order. Mirrors
/// `BaseEndpoint._prepend_system_text` for the Responses part shape
/// (`input_text`).
fn prepend_system_into_object(item: &mut serde_json::Map<String, Value>, system: &str) {
    const SEP: &str = "\n\n";
    use serde_json::map::Entry;
    // The part branches append the join separator to the leading part so a
    // part-concatenating server reads the same text as the string branch, and a
    // single dict is treated as a one-part list (oracle `_prepend_system_text`).
    let leading_part = serde_json::json!({"type":"input_text","text":format!("{system}{SEP}")});
    match item.entry("content") {
        Entry::Occupied(mut entry) => {
            let slot = entry.get_mut();
            *slot = match std::mem::replace(slot, Value::Null) {
                Value::String(text) if text.is_empty() => Value::String(system.to_string()),
                Value::String(text) => Value::String(format!("{system}{SEP}{text}")),
                Value::Array(mut parts) => {
                    parts.insert(0, leading_part);
                    Value::Array(parts)
                }
                Value::Object(part) => Value::Array(vec![leading_part, Value::Object(part)]),
                _ => Value::String(system.to_string()),
            };
        }
        Entry::Vacant(entry) => {
            entry.insert(Value::String(system.to_string()));
        }
    }
}

fn is_assistant_turn_boundary(item: &Value) -> bool {
    item.get("role").and_then(Value::as_str) == Some("assistant")
        || matches!(
            item.get("type").and_then(Value::as_str),
            Some("function_call") | Some("custom_tool_call")
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_keeps_only_new_input_after_the_last_assistant_item() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"role":"assistant","content":"answer"},{"role":"user","content":"two"}]}"#,
        );

        let continued = with_previous_response_id(&body, "resp-1", false, None).unwrap();

        assert_eq!(
            serde_json::from_slice::<Value>(&continued.body).unwrap(),
            serde_json::json!({
                "input": [{"role":"user","content":"two"}],
                "previous_response_id": "resp-1",
            })
        );
    }

    /// A recorded row is one authored turn, so its whole `input`
    /// array belongs to the current turn. The oracle renders
    /// `build_messages([turns[-1]])`, so an authored assistant item inside the
    /// row survives chaining — the server's previous live response is not
    /// interchangeable with it. Draining to the last assistant-shaped element
    /// would keep only the trailing user item.
    #[test]
    fn continuation_keeps_the_whole_authored_current_turn() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"system","content":"s"},{"role":"user","content":"one"},{"role":"assistant","content":"authored"},{"role":"user","content":"two"}]}"#,
        );

        let continued =
            with_previous_response_id(&body, "resp-1", false, Some(&CurrentTurnBoundary::new(4)))
                .unwrap();

        assert_eq!(
            serde_json::from_slice::<Value>(&continued.body).unwrap(),
            serde_json::json!({
                "input": [
                    {"role":"system","content":"s"},
                    {"role":"user","content":"one"},
                    {"role":"assistant","content":"authored"},
                    {"role":"user","content":"two"},
                ],
                "previous_response_id": "resp-1",
            })
        );
    }

    /// A recorded boundary is authoritative for a multi-turn conversation too:
    /// prior turns are represented by the continuation id, and only the current
    /// turn's items ship.
    #[test]
    fn continuation_drains_prior_turns_at_the_recorded_boundary() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"role":"assistant","content":"a"},{"role":"user","content":"two"},{"role":"assistant","content":"b"},{"role":"user","content":"three"}]}"#,
        );

        let continued =
            with_previous_response_id(&body, "resp-1", false, Some(&CurrentTurnBoundary::new(1)))
                .unwrap();

        assert_eq!(
            serde_json::from_slice::<Value>(&continued.body).unwrap(),
            serde_json::json!({
                "input": [{"role":"user","content":"three"}],
                "previous_response_id": "resp-1",
            })
        );
    }

    /// Authored extras replace `input` after synthesis. Continuation must not
    /// drain that replacement or require it to be an array.
    #[test]
    fn authored_input_replacement_is_verbatim_on_continuation() {
        for authored in [
            serde_json::json!([{"role":"user","content":"A"},{"role":"user","content":"B"}]),
            serde_json::json!("authored-scalar"),
        ] {
            let body = serde_json::to_vec(&serde_json::json!({
                "input": authored,
                "model": "mock-model",
                "stream": false,
            }))
            .unwrap();
            let boundary = CurrentTurnBoundary {
                verbatim_input: true,
                ..CurrentTurnBoundary::default()
            };
            let continued = with_previous_response_id(&body, "resp-1", false, Some(&boundary))
                .expect("authored replacement remains a valid continuation");
            let continued: Value = serde_json::from_slice(&continued.body).unwrap();
            assert_eq!(continued["input"], authored);
            assert_eq!(continued["previous_response_id"], "resp-1");
        }
    }

    /// When the endpoint merged the verbatim prompt into the current
    /// turn's leading system item and the chained history already holds that
    /// prompt, the continuation ships the authored item unmerged. Keeping the
    /// merged item would store the prompt twice. The user-context item the
    /// endpoint placed after it is dropped in both cases, because the oracle
    /// omits `context_items` when chaining.
    #[test]
    fn continuation_undoes_the_endpoint_merge_when_the_prompt_is_stored() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"system","content":"PREFIX\n\nS"},{"role":"user","content":"CTX"},{"role":"user","content":"one"},{"role":"assistant","content":"A"},{"role":"user","content":"two"}]}"#,
        );
        let boundary = CurrentTurnBoundary {
            tail: 5,
            unmerged_leading_item: Some(Bytes::from_static(br#"{"role":"system","content":"S"}"#)),
            user_context_item: true,
            historical_system_prompt: None,
            verbatim_input: false,
        };

        let stored = with_previous_response_id(&body, "resp-1", true, Some(&boundary)).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&stored.body).unwrap(),
            serde_json::json!({
                "input": [
                    {"role":"system","content":"S"},
                    {"role":"user","content":"one"},
                    {"role":"assistant","content":"A"},
                    {"role":"user","content":"two"},
                ],
                "previous_response_id": "resp-1",
            })
        );

        // The chain does not hold the prompt yet, so the endpoint's merged item
        // already carries it and ships as-is; only the context item is dropped.
        let unstored = with_previous_response_id(&body, "resp-1", false, Some(&boundary)).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&unstored.body).unwrap(),
            serde_json::json!({
                "input": [
                    {"role":"system","content":"PREFIX\n\nS"},
                    {"role":"user","content":"one"},
                    {"role":"assistant","content":"A"},
                    {"role":"user","content":"two"},
                ],
                "previous_response_id": "resp-1",
            })
        );
    }

    /// An authored
    /// `previous_response_id` in the payload is REPLACED by the continuation
    /// id — the native seed-and-progress rule. The oracle applies extras LAST,
    /// so the authored value wins there.
    #[test]
    fn authored_previous_response_id_is_replaced_by_the_continuation_id() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"role":"assistant","content":"a"},{"role":"user","content":"two"}],"previous_response_id":"resp_authored"}"#,
        );

        let continued = with_previous_response_id(&body, "resp-1", false, None).unwrap();

        let value: Value = serde_json::from_slice(&continued.body).unwrap();
        assert_eq!(value["previous_response_id"], "resp-1");
    }

    #[test]
    fn authored_identity_probe_reads_only_the_top_level_key() {
        for body in [
            br#"{"input":[{"role":"user","content":"hi\u0001"}]}"#.as_slice(),
            br#"{"input":{"previous_response_id":"nested"}}"#,
            br#"{"previous_response_id":null}"#,
            br#"{"previous_response_id":""}"#,
            br#"{"previous_response_id":42}"#,
            br#"{"previous_response_id":{"nested":["value"]}}"#,
            br#"{"previous_response_id":"resp","previous_response_id":null}"#,
            br#"{"previous_response_id":"resp"} trailing"#,
            br#"{"previous_response_id":"resp","input":[}"#,
        ] {
            assert_eq!(authored_previous_response_id(body), None, "{body:?}");
        }
        for body in [
            br#"{"previous_response_id":"resp-authored"}"#.as_slice(),
            br#"{"previous\u005fresponse_id":"resp-authored"}"#,
            br#"{"previous_response_id":null,"previous_response_id":"resp-authored"}"#,
            br#"{"input":[{"content":"unrelated\u0001"}],"previous_response_id":"resp-authored"}"#,
        ] {
            assert_eq!(
                authored_previous_response_id(body).as_deref(),
                Some("resp-authored"),
                "{body:?}"
            );
        }
    }

    /// A live head wins over an authored null, so the
    /// turn still chains and reduces; without a head, null selects no chain
    /// and the body ships with its full history.
    #[test]
    fn null_authored_identity_breaks_the_chain_only_without_a_live_head() {
        let body = br#"{"input":[{"role":"system","content":"PREFIX"},{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"user","content":"new"}],"previous_response_id":null}"#;
        let continued =
            with_previous_response_id(body, "resp-live", true, Some(&CurrentTurnBoundary::new(1)))
                .unwrap();
        let continued_body: Value = serde_json::from_slice(&continued.body).unwrap();
        assert_eq!(continued_body["previous_response_id"], "resp-live");
        assert_eq!(
            continued_body["input"],
            serde_json::json!([{"role":"user","content":"new"}])
        );
        assert!(continued.system_prompt_in_stored_history);

        assert_eq!(authored_previous_response_id(body), None);
    }

    /// A headless authored chain cannot rely on the served history holding the
    /// prompt, so the prompt removed with the earlier item is restored as
    /// `instructions`; a head whose stored history holds it needs none.
    #[test]
    fn headless_authored_identity_restores_prompt_removed_with_historical_item() {
        let body = br#"{"input":[{"role":"system","content":"PREFIX\n\nPOLICY"},{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"user","content":"new"}],"previous_response_id":"resp-authored"}"#;
        let mut boundary = CurrentTurnBoundary::new(1);
        boundary.historical_system_prompt = Some("PREFIX".into());
        let changed =
            with_previous_response_id(body, "resp-authored", false, Some(&boundary)).unwrap();
        let changed: Value = serde_json::from_slice(&changed.body).unwrap();
        assert_eq!(changed["instructions"], "PREFIX");
        assert_eq!(
            changed["input"],
            serde_json::json!([{"role":"user","content":"new"}])
        );
        let same = with_previous_response_id(body, "resp-authored", true, Some(&boundary)).unwrap();
        assert!(
            serde_json::from_slice::<Value>(&same.body)
                .unwrap()
                .get("instructions")
                .is_none()
        );
    }

    #[test]
    fn continuation_rejects_a_history_without_an_assistant_item() {
        let body = Bytes::from_static(br#"{"input":[{"role":"user","content":"one"}]}"#);

        assert!(matches!(
            with_previous_response_id(&body, "resp-1", false, None),
            Err(ResponsesContinuationError::MissingAssistantItem)
        ));
    }

    #[test]
    fn continuation_keeps_tool_output_after_a_function_call_item() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"type":"function_call","call_id":"call-1","name":"lookup","arguments":"{}"},{"type":"function_call_output","call_id":"call-1","output":"result"},{"role":"user","content":"two"}]}"#,
        );

        let continued = with_previous_response_id(&body, "resp-1", false, None).unwrap();

        assert_eq!(
            serde_json::from_slice::<Value>(&continued.body).unwrap(),
            serde_json::json!({
                "input": [
                    {"type":"function_call_output","call_id":"call-1","output":"result"},
                    {"role":"user","content":"two"},
                ],
                "previous_response_id": "resp-1",
            })
        );
    }

    /// The oracle's chained branch renders only the newest turn, so a leading
    /// `system` item authored there takes the verbatim prompt and `instructions`
    /// is dropped — the same de-dup the endpoint applies to a full history.
    #[test]
    fn continuation_merges_instructions_into_the_newest_turn_leading_system_item() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"role":"assistant","content":"a"},{"role":"system","content":"authored"},{"role":"user","content":"two"}],"instructions":"prefix"}"#,
        );

        let continued = with_previous_response_id(&body, "resp-1", false, None).unwrap();

        assert_eq!(
            serde_json::from_slice::<Value>(&continued.body).unwrap(),
            serde_json::json!({
                "input": [
                    {"role":"system","content":"prefix\n\nauthored"},
                    {"role":"user","content":"two"},
                ],
                "previous_response_id": "resp-1",
            })
        );
        assert!(continued.system_prompt_in_stored_history);
    }

    /// `instructions` is not carried across `previous_response_id`, but stored
    /// input items are, so a prompt the chain already holds must not be resent.
    #[test]
    fn continuation_suppresses_instructions_already_in_stored_history() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"role":"assistant","content":"a"},{"role":"user","content":"two"}],"instructions":"prefix"}"#,
        );

        let continued = with_previous_response_id(&body, "resp-1", true, None).unwrap();

        let value: Value = serde_json::from_slice(&continued.body).unwrap();
        assert!(value.get("instructions").is_none(), "{value}");
        assert_eq!(
            value["input"],
            serde_json::json!([{"role":"user","content":"two"}])
        );
        assert!(continued.system_prompt_in_stored_history);
    }

    /// No authored leading system item: the prompt stays in `instructions` and
    /// the stored history does not hold it, so a later turn must send it again.
    #[test]
    fn continuation_keeps_instructions_without_a_leading_system_item() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"role":"assistant","content":"a"},{"role":"user","content":"two"}],"instructions":"prefix"}"#,
        );

        let continued = with_previous_response_id(&body, "resp-1", false, None).unwrap();

        let value: Value = serde_json::from_slice(&continued.body).unwrap();
        assert_eq!(value["instructions"], "prefix");
        assert!(!continued.system_prompt_in_stored_history);
    }

    /// The endpoint (or a compiled per-turn program) may already have merged the
    /// prompt into the newest turn's `system` item. That item is in the served
    /// history, so the flag must be recorded even though this lowering had
    /// nothing of its own to merge.
    #[test]
    fn continuation_records_a_prompt_the_endpoint_already_merged() {
        let body = Bytes::from_static(
            br#"{"input":[{"role":"user","content":"one"},{"role":"assistant","content":"a"},{"role":"system","content":"prefix\n\nauthored"},{"role":"user","content":"two"}]}"#,
        );

        let continued = with_previous_response_id(&body, "resp-1", false, None).unwrap();

        assert!(continued.system_prompt_in_stored_history);
        let value: Value = serde_json::from_slice(&continued.body).unwrap();
        assert_eq!(value["input"][0]["content"], "prefix\n\nauthored");
    }

    /// The byte pre-check must not be fooled by authored content: a merged
    /// leading `system` item whose part text is literally `instructions` still
    /// carries the prompt as an input item.
    #[test]
    fn shipped_as_item_ignores_authored_part_text() {
        let merged = Bytes::from_static(
            br#"{"model":"m","input":[{"role":"system","content":[{"type":"input_text","text":"prefix\n\n"},{"type":"input_text","text":"instructions"}]},{"role":"user","content":"q"}]}"#,
        );
        assert!(system_prompt_shipped_as_item(&merged));

        let instructed = Bytes::from_static(
            br#"{"model":"m","input":[{"role":"user","content":"q"}],"instructions":"prefix"}"#,
        );
        assert!(!system_prompt_shipped_as_item(&instructed));

        let user_first = Bytes::from_static(
            br#"{"model":"m","input":[{"role":"user","content":"q"},{"role":"system","content":"later"}]}"#,
        );
        assert!(!system_prompt_shipped_as_item(&user_first));

        // An explicit `null` instructions field carries no prompt in the
        // envelope, so the merged item is the only carrier.
        let nulled = Bytes::from_static(
            br#"{"model":"m","input":[{"role":"system","content":"prefix\n\nauthored"}],"instructions":null}"#,
        );
        assert!(system_prompt_shipped_as_item(&nulled));
    }
}
