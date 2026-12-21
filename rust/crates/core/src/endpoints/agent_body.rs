// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire-native agent-body lowering.
//!
//! The agent runtime assembles every model call's body as
//! `{"messages":[…],<override tail>}` from pre-serialized message wires
//! (`build_message_body_from_wire_parts`). A non-chat dialect must lower that
//! canonical envelope to the provider's shape. The value-based lowering
//! ([`Endpoint::format_agent_payload`]) parses the whole assembled body — the
//! entire conversation history — into a `serde_json::Value` and re-serializes
//! it on every call, so a session's lowering cost is quadratic in its
//! accumulated history.
//!
//! [`format_agent_body_from_wire_parts`] performs the same lowering from the
//! message wires and the override tail directly: the history is parsed once
//! into typed messages and never materialized as a `Value`. Its output is
//! byte-identical to
//! `serde_json::to_vec(&endpoint.format_agent_payload(<assembled body>))`,
//! which the module's tests assert over a representative corpus.

use bytes::Bytes;
use serde_json::Value;

use crate::endpoints::models::{EndpointError, EndpointResult};
use crate::endpoints::{MessagesEndpoint, ResponsesEndpoint};

/// Parse the pre-serialized override tail — an object's inner bytes, as spliced
/// by `build_message_body_from_wire_parts` — into a `Value::Object` carrying
/// exactly the key order the value-based path sees after it removes the
/// `messages` key from the assembled body.
///
/// The placeholder `messages` entry is empty, so no history is parsed, but the
/// removal runs through the same `serde_json` map operation the value path uses
/// (`Map::remove`, which under `preserve_order` is a `swap_remove`), so both
/// paths agree on the resulting key order whatever that operation does.
pub(crate) fn parse_override_tail(override_inner: &[u8]) -> EndpointResult<Value> {
    let mut wire = Vec::with_capacity(override_inner.len() + 16);
    wire.extend_from_slice(b"{\"messages\":[]");
    if !override_inner.is_empty() {
        wire.push(b',');
        wire.extend_from_slice(override_inner);
    }
    wire.push(b'}');
    let mut value: Value = serde_json::from_slice(&wire)?;
    if let Some(object) = value.as_object_mut() {
        object.remove("messages");
    }
    Ok(value)
}

/// Parse each pre-serialized message wire into the canonical typed message.
///
/// Equivalent to `serde_json::from_value::<Vec<ChatMessage>>` over the array
/// the assembled body would have parsed into, without building that array.
pub(crate) fn parse_message_wires(
    messages: &[Bytes],
) -> EndpointResult<Vec<crate::model::exchange::wire::ChatMessage>> {
    messages
        .iter()
        .map(|wire| serde_json::from_slice(wire).map_err(Into::into))
        .collect()
}

/// Lower an agent request assembled from pre-serialized message wires plus the
/// pre-serialized override tail into `endpoint_id`'s dialect, returning the
/// serialized body bytes.
///
/// `endpoint_id` is the prepared endpoint's dialect id; `chat` keeps its
/// byte-native path and is not handled here. `uses_codex_instructions` selects
/// the Responses backend's system-message contract.
pub fn format_agent_body_from_wire_parts(
    endpoint_id: &str,
    uses_codex_instructions: bool,
    messages: &[Bytes],
    override_inner: &[u8],
) -> EndpointResult<Bytes> {
    let body = match endpoint_id {
        "responses" => ResponsesEndpoint.format_agent_payload_from_wire(
            messages,
            override_inner,
            uses_codex_instructions,
        )?,
        "messages" => MessagesEndpoint.format_agent_payload_from_wire(messages, override_inner)?,
        _ => {
            return Err(EndpointError::InvalidRequest(
                "unsupported agent dialect".into(),
            ));
        }
    };
    Ok(Bytes::from(serde_json::to_vec(&body)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpoints::contract::Endpoint;
    use crate::segment_store::materialize::build_message_body_from_wire_parts;
    use serde_json::json;

    /// The reference lowering: assemble the body, parse it whole, lower the
    /// `Value`, and re-serialize. This is the byte-for-byte reference.
    fn value_path_body(
        endpoint_id: &str,
        uses_codex_instructions: bool,
        messages: &[Bytes],
        override_inner: &[u8],
    ) -> Bytes {
        let assembled = build_message_body_from_wire_parts(messages, override_inner);
        let value: Value = serde_json::from_slice(&assembled).expect("assembled body is JSON");
        let lowered = match endpoint_id {
            "responses" => ResponsesEndpoint
                .format_agent_payload_for_backend(value, uses_codex_instructions)
                .expect("responses lowering"),
            "messages" => MessagesEndpoint
                .format_agent_payload(value)
                .expect("messages lowering"),
            other => panic!("unexpected endpoint {other}"),
        };
        Bytes::from(serde_json::to_vec(&lowered).expect("lowered body serializes"))
    }

    fn wire(message: &Value) -> Bytes {
        Bytes::from(serde_json::to_vec(message).expect("message serializes"))
    }

    /// One representative canonical history plus the session envelope tail.
    fn corpus() -> Vec<(Vec<Value>, Value)> {
        vec![
            // Plain user turn, minimal envelope.
            (
                vec![json!({"role": "user", "content": "hello"})],
                json!({"model": "m", "stream": true}),
            ),
            // System + developer + user + assistant + tool result + tool call.
            (
                vec![
                    json!({"role": "system", "content": "be terse"}),
                    json!({"role": "developer", "content": "second system"}),
                    json!({"role": "user", "content": "run it"}),
                    json!({
                        "role": "assistant",
                        "content": "on it",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "run", "arguments": "{\"a\":1}"}
                        }]
                    }),
                    json!({"role": "tool", "tool_call_id": "call_1", "content": "{\"ok\":true}"}),
                    json!({"role": "assistant", "content": "done"}),
                ],
                json!({
                    "model": "m",
                    "stream": true,
                    "stream_options": {"include_usage": true},
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "run",
                            "description": "run a thing",
                            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}
                        }
                    }]
                }),
            ),
            // Consecutive same-role turns (exercises the Messages merge), empty
            // content, unicode, and an explicit max_completion_tokens cap.
            (
                vec![
                    json!({"role": "user", "content": ""}),
                    json!({"role": "user", "content": "π — naïve ✓"}),
                    json!({"role": "assistant", "content": ""}),
                    json!({"role": "assistant", "content": "reply"}),
                ],
                json!({"model": "m2", "max_completion_tokens": 7, "store": true}),
            ),
            // Empty envelope tail.
            (vec![json!({"role": "user", "content": "x"})], json!({})),
        ]
    }

    #[test]
    fn wire_lowering_is_byte_identical_to_the_value_path() {
        for (messages, tail) in corpus() {
            let wires: Vec<Bytes> = messages.iter().map(wire).collect();
            let serialized_tail = serde_json::to_vec(&tail).expect("tail serializes");
            let override_inner = &serialized_tail[1..serialized_tail.len() - 1];
            for endpoint_id in ["responses", "messages"] {
                for uses_codex in [false, true] {
                    if endpoint_id == "messages" && uses_codex {
                        continue;
                    }
                    let expected = value_path_body(endpoint_id, uses_codex, &wires, override_inner);
                    let actual = format_agent_body_from_wire_parts(
                        endpoint_id,
                        uses_codex,
                        &wires,
                        override_inner,
                    )
                    .expect("wire lowering");
                    assert_eq!(
                        actual, expected,
                        "endpoint={endpoint_id} codex={uses_codex} messages={messages:?} tail={tail}"
                    );
                }
            }
        }
    }

    #[test]
    fn unsupported_dialect_is_rejected() {
        assert!(matches!(
            format_agent_body_from_wire_parts("chat", false, &[], b""),
            Err(EndpointError::InvalidRequest(_))
        ));
    }
}
