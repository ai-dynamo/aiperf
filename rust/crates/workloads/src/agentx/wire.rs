// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire-request formatting for the AgentX trajectory path: turns the reconstructed
//! chat prefix ([`crate::agentx::synth::ChatMessage`]) into the OpenAI
//! `/v1/chat/completions` request body an inference server receives.
//!
//! This is the bridge from reconstruction to transport — the exact bytes the
//! online engine would send at each turn's dispatch instant. Held separate from
//! the transport so the wire shape is unit-testable without a live client.

use serde_json::{Map, Value, json};

use crate::agentx::synth::ChatMessage;

/// Options controlling the chat request body.
#[derive(Debug, Clone)]
pub struct ChatRequestOptions {
    /// Streaming (`stream: true`), as the AgentX scenario requires.
    pub streaming: bool,
    /// Inject `ignore_eos: true` into the body (scenario `require_ignore_eos`).
    pub ignore_eos: bool,
    /// A cache-bust marker prepended to the first message content (or appended,
    /// per its own leading/trailing whitespace).
    pub cache_bust_marker: Option<String>,
    /// Place the marker on the first user turn instead of the first message.
    pub cache_bust_first_user_turn: bool,
    /// Arbitrary passthrough keys from `endpoint.extra`, merged into the
    /// payload, matching the oracle's `format_payload`. Merged before `extra_body`,
    /// so an `extra_body` key of the same name wins, matching Python's
    /// `payload.update(endpoint.extra)` then `payload.update(extra_body)`.
    pub extra: Option<Map<String, Value>>,
    /// Arbitrary passthrough keys from the dispatching turn's `extra_body`,
    /// merged into the payload last (so it wins over `extra` and the
    /// built-in keys, matching Python's final `payload.update(extra_body)`).
    pub extra_body: Option<Map<String, Value>>,
    /// The dispatching turn's `raw_tools`, emitted verbatim under `"tools"`
    /// when present (Python only sets the key when `raw_tools is not None`).
    pub tools: Option<Value>,
    /// Whether the endpoint's `use_server_token_count` is set. Combined with
    /// `streaming`, forces `stream_options.include_usage = true` while
    /// preserving any author-supplied `stream_options` keys.
    pub use_server_token_count: bool,
    /// Whether the endpoint uses the `max_tokens` field name instead
    /// of `max_completion_tokens`. Defaults to `true` to preserve this
    /// module's established `max_tokens` wire shape.
    pub use_legacy_max_tokens: bool,
}

impl Default for ChatRequestOptions {
    fn default() -> Self {
        Self {
            streaming: false,
            ignore_eos: false,
            cache_bust_marker: None,
            cache_bust_first_user_turn: false,
            extra: None,
            extra_body: None,
            tools: None,
            use_server_token_count: false,
            use_legacy_max_tokens: true,
        }
    }
}

fn message_json(m: &ChatMessage) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), json!(m.role));
    obj.insert("content".into(), json!(m.content.as_ref()));
    if let Some(tc) = &m.tool_calls {
        obj.insert(
            "tool_calls".into(),
            Value::Array(
                tc.iter()
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "type": "function",
                            "function": { "name": c.name, "arguments": c.arguments },
                        })
                    })
                    .collect(),
            ),
        );
    }
    if let Some(id) = &m.tool_call_id {
        obj.insert("tool_call_id".into(), json!(id));
    }
    Value::Object(obj)
}

/// Build just the accumulated `messages` array value (role/content objects),
/// applying the cache-bust marker with the same placement rule as
/// [`chat_request_body`]: `first_user_turn` selects the first user-role
/// message (oracle `_inject_marker_at_first_user`), otherwise a leading
/// system-role message with a user fallback.
///
/// This is the reference construction the source compiler's hot path is
/// measured against: [`write_singleton_message_array`] must stay byte-identical
/// to it, which its tests pin. Production lowering writes the singleton
/// directly, so the only remaining caller is that equivalence test.
#[cfg(test)]
pub(crate) fn chat_messages_array(
    messages: &[ChatMessage],
    cache_bust_marker: Option<&str>,
    first_user_turn: bool,
) -> Value {
    if cache_bust_marker.is_none() {
        return Value::Array(messages.iter().map(message_json).collect());
    }
    let mut msgs: Vec<ChatMessage> = messages.to_vec();
    apply_cache_bust(&mut msgs, cache_bust_marker, first_user_turn);
    Value::Array(msgs.iter().map(message_json).collect())
}

/// Append one message as a singleton `messages` array directly to `out`.
///
/// Byte-identical to `serde_json::to_vec(&chat_messages_array(&[message], None,
/// false))`, but without materialising the intermediate `serde_json::Value`
/// tree — the per-message object, its four key strings, and the full copy of
/// the message content that `json!` makes. The source compiler interns exactly
/// one such singleton per authored message, so this is its hot path.
///
/// The emitted key order is the insertion order of [`message_json`], which is
/// the order `serde_json` serializes because this workspace builds it with the
/// `preserve_order` feature. `singleton_writer_matches_value_serialization`
/// pins that equivalence against the `Value` path itself.
pub(crate) fn write_singleton_message_array(
    out: &mut Vec<u8>,
    message: &ChatMessage,
) -> serde_json::Result<()> {
    out.push(b'[');
    out.push(b'{');
    out.extend_from_slice(b"\"role\":");
    serde_json::to_writer(&mut *out, message.role.as_str())?;
    out.extend_from_slice(b",\"content\":");
    serde_json::to_writer(&mut *out, &*message.content)?;
    if let Some(tool_calls) = &message.tool_calls {
        out.extend_from_slice(b",\"tool_calls\":[");
        for (index, call) in tool_calls.iter().enumerate() {
            if index > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"id\":");
            serde_json::to_writer(&mut *out, call.id.as_str())?;
            out.extend_from_slice(b",\"type\":\"function\",\"function\":{\"name\":");
            serde_json::to_writer(&mut *out, call.name.as_str())?;
            out.extend_from_slice(b",\"arguments\":");
            serde_json::to_writer(&mut *out, call.arguments.as_str())?;
            out.extend_from_slice(b"}}");
        }
        out.push(b']');
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        out.extend_from_slice(b",\"tool_call_id\":");
        serde_json::to_writer(&mut *out, tool_call_id.as_str())?;
    }
    out.extend_from_slice(b"}]");
    Ok(())
}

/// Build the OpenAI `/v1/chat/completions` request body for one dispatched turn.
///
/// `messages` is the full accumulated chat prefix for this turn (the endpoint
/// concatenates deltas at request time; here the caller passes the resolved
/// prefix). `max_tokens` is the recorded output cap; `model` the mapped name.
pub fn chat_request_body(
    model: &str,
    messages: &[ChatMessage],
    max_tokens: i64,
    opts: &ChatRequestOptions,
) -> Value {
    // Apply the cache-bust marker to the first message if requested. Only the
    // marked turn needs a private copy of the message list; every other turn
    // serializes the caller's prefix in place.
    let patched: Vec<ChatMessage>;
    let messages: &[ChatMessage] = match opts.cache_bust_marker.as_deref() {
        None => messages,
        Some(marker) => {
            patched = {
                let mut owned = messages.to_vec();
                apply_cache_bust(&mut owned, Some(marker), opts.cache_bust_first_user_turn);
                owned
            };
            &patched
        }
    };

    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    body.insert(
        "messages".into(),
        Value::Array(messages.iter().map(message_json).collect()),
    );
    body.insert("stream".into(), json!(opts.streaming));

    // `tools` is only present when the dispatching turn carries raw_tools
    // (`if raw_tools is not None: payload["tools"] = raw_tools`).
    if let Some(tools) = &opts.tools {
        body.insert("tools".into(), tools.clone());
    }

    // Python picks the token-limit field name from `endpoint.use_legacy_max_tokens`;
    // `use_legacy_max_tokens` defaults true here to preserve this module's
    // established `max_tokens` wire shape.
    let token_field = if opts.use_legacy_max_tokens {
        "max_tokens"
    } else {
        "max_completion_tokens"
    };
    body.insert(token_field.into(), json!(max_tokens.max(1)));

    if opts.ignore_eos {
        body.insert("ignore_eos".into(), json!(true));
    }

    // Arbitrary passthrough dicts, merged in the same order as the oracle's
    // `format_payload`: endpoint.extra, then turn.extra_body
    // (later merge wins on key collision, matching `dict.update` semantics).
    if let Some(extra) = &opts.extra {
        for (k, v) in extra {
            body.insert(k.clone(), v.clone());
        }
    }
    if let Some(extra_body) = &opts.extra_body {
        for (k, v) in extra_body {
            body.insert(k.clone(), v.clone());
        }
    }

    if opts.streaming && opts.use_server_token_count {
        ensure_include_usage(&mut body);
    }

    Value::Object(body)
}

/// Force `stream_options.include_usage = true` while preserving any
/// author-supplied `stream_options` keys (and any explicit `include_usage`
/// already set), matching the oracle's `_ensure_include_usage`.
fn ensure_include_usage(body: &mut Map<String, Value>) {
    match body.get_mut("stream_options") {
        None => {
            body.insert("stream_options".into(), json!({ "include_usage": true }));
        }
        Some(Value::Object(stream_options)) => {
            stream_options
                .entry("include_usage")
                .or_insert_with(|| json!(true));
        }
        Some(_) => {}
    }
}

fn apply_cache_bust(messages: &mut [ChatMessage], marker: Option<&str>, first_user_turn: bool) {
    let Some(marker) = marker else { return };
    let target = if first_user_turn {
        messages.iter_mut().find(|message| message.role == "user")
    } else {
        // The oracle's `_find_first_system_message` recognizes only a leading
        // system dict in each delta, not an arbitrary later system-role item.
        let idx = messages
            .first()
            .is_some_and(|message| message.role == "system")
            .then_some(0)
            .or_else(|| messages.iter().position(|message| message.role == "user"));
        idx.map(|i| &mut messages[i])
    };
    let Some(target) = target else { return };
    if marker.starts_with('\n') {
        target.content = format!("{}{marker}", target.content).into();
    } else {
        target.content = format!("{marker}{}", target.content).into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn array_tool_fixture() -> Vec<ChatMessage> {
        vec![
            ChatMessage::plain("system", "sys"),
            ChatMessage {
                role: "assistant".into(),
                content: "say \"hi\"\n\\\t雪".into(),
                authored_tokens: Some(91),
                tool_calls: Some(vec![crate::agentx::synth::ToolCall {
                    id: "call-0".into(),
                    name: "tool".into(),
                    arguments: r#"{"n":1}"#.into(),
                }]),
                tool_call_id: Some("linked".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: "".into(),
                authored_tokens: Some(0),
                tool_calls: Some(Vec::new()),
                tool_call_id: Some(String::new()),
            },
        ]
    }

    #[test]
    fn no_marker_array_preserves_literal_bytes_and_tool_field_order() {
        // Independent wire literal: never derive expected bytes from the helper.
        let expected = r#"[{"role":"system","content":"sys"},{"role":"assistant","content":"say \"hi\"\n\\\t雪","tool_calls":[{"id":"call-0","type":"function","function":{"name":"tool","arguments":"{\"n\":1}"}}],"tool_call_id":"linked"},{"role":"tool","content":"","tool_calls":[],"tool_call_id":""}]"#;
        let messages = array_tool_fixture();
        let original = messages.clone();
        for first_user_turn in [false, true] {
            assert_eq!(
                serde_json::to_vec(&chat_messages_array(&messages, None, first_user_turn)).unwrap(),
                expected.as_bytes(),
            );
            assert_eq!(
                serde_json::to_vec(&chat_messages_array(&[], None, first_user_turn)).unwrap(),
                b"[]",
            );
        }
        assert_eq!(messages, original);
    }

    #[test]
    fn messages_array_matches_original_clone_algorithm_for_marker_matrix() {
        fn original_array(
            messages: &[ChatMessage],
            marker: Option<&str>,
            first_user_turn: bool,
        ) -> Value {
            // Freeze the pre-optimization algorithm, independent of the new branch.
            let mut cloned = messages.to_vec();
            apply_cache_bust(&mut cloned, marker, first_user_turn);
            Value::Array(cloned.iter().map(message_json).collect())
        }

        let fixtures = [
            Vec::new(),
            vec![
                ChatMessage::plain("system", "sys"),
                ChatMessage::plain("user", "first"),
                ChatMessage::plain("user", "second"),
            ],
            vec![ChatMessage::plain("user", "first")],
            vec![
                ChatMessage::plain("assistant", "recorded"),
                ChatMessage::plain("system", "nonleading"),
                ChatMessage::plain("user", "fallback"),
            ],
            vec![ChatMessage::plain("assistant", "no carrier")],
            array_tool_fixture(),
        ];
        for (fixture_index, messages) in fixtures.iter().enumerate() {
            let original = messages.clone();
            for marker in [
                None,
                Some(""),
                Some("[rid:x]\n\n"),
                Some("\n\n[rid:x]"),
                Some("[warmup]\n\n"),
            ] {
                for first_user_turn in [false, true] {
                    let expected =
                        serde_json::to_vec(&original_array(messages, marker, first_user_turn))
                            .unwrap();
                    let actual =
                        serde_json::to_vec(&chat_messages_array(messages, marker, first_user_turn))
                            .unwrap();
                    assert_eq!(
                        actual, expected,
                        "fixture={fixture_index}, marker={marker:?}, first_user={first_user_turn}",
                    );
                }
            }
            assert_eq!(*messages, original);
        }
    }

    #[test]
    fn singleton_writer_matches_value_serialization() {
        // The direct writer is only admissible if it emits the exact bytes the
        // `Value` path emits, including key order and string escaping.
        let mut fixtures = array_tool_fixture();
        fixtures.extend([
            ChatMessage::plain("system", "sys"),
            ChatMessage::plain("user", ""),
            ChatMessage {
                role: "assistant".into(),
                content: "say \"hi\"\n\\\t雪\u{1}\u{7f}".into(),
                authored_tokens: Some(91),
                tool_calls: Some(vec![
                    crate::agentx::synth::ToolCall {
                        id: "call-0".into(),
                        name: "tool".into(),
                        arguments: r#"{"n":1}"#.into(),
                    },
                    crate::agentx::synth::ToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: String::new(),
                    },
                ]),
                tool_call_id: Some("linked".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: "".into(),
                authored_tokens: Some(0),
                tool_calls: Some(Vec::new()),
                tool_call_id: Some(String::new()),
            },
        ]);
        for message in fixtures {
            let expected = serde_json::to_vec(&chat_messages_array(
                std::slice::from_ref(&message),
                None,
                false,
            ))
            .unwrap();
            let mut actual = Vec::new();
            write_singleton_message_array(&mut actual, &message).unwrap();
            assert_eq!(
                actual, expected,
                "role={:?} content={:?}",
                message.role, message.content
            );
        }
    }

    #[test]
    fn builds_streaming_ignore_eos_body() {
        let msgs = vec![
            ChatMessage::plain("system", "sys"),
            ChatMessage::plain("user", "hello"),
        ];
        let body = chat_request_body(
            "my-model",
            &msgs,
            128,
            &ChatRequestOptions {
                streaming: true,
                ignore_eos: true,
                cache_bust_marker: None,
                cache_bust_first_user_turn: false,
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["model"], json!("my-model"));
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["ignore_eos"], json!(true));
        assert_eq!(body["max_tokens"], json!(128));
        assert_eq!(body["messages"][1]["content"], json!("hello"));
    }

    #[test]
    fn prefix_cache_bust_marker_prepended() {
        let msgs = vec![ChatMessage::plain("user", "hi")];
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                streaming: false,
                ignore_eos: false,
                cache_bust_marker: Some("[rid:abc]\n\n".into()),
                cache_bust_first_user_turn: false,
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["messages"][0]["content"], json!("[rid:abc]\n\nhi"));
        // max_tokens floors at 1.
        let z = chat_request_body("m", &msgs, 0, &ChatRequestOptions::default());
        assert_eq!(z["max_tokens"], json!(1));
    }

    #[test]
    fn first_user_turn_cache_bust_skips_system_message() {
        let msgs = vec![
            ChatMessage::plain("system", "sys"),
            ChatMessage::plain("user", "hi"),
        ];
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                cache_bust_marker: Some("[warmup]\n\n".into()),
                cache_bust_first_user_turn: true,
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["messages"][0]["content"], json!("sys"));
        assert_eq!(body["messages"][1]["content"], json!("[warmup]\n\nhi"));
    }

    #[test]
    fn passthrough_tools_extra_and_extra_body_merge_in_order() {
        let msgs = vec![ChatMessage::plain("user", "hi")];
        let mut extra = Map::new();
        extra.insert("vendor_knob".into(), json!("from_extra"));
        extra.insert("only_in_extra".into(), json!(1));
        let mut extra_body = Map::new();
        extra_body.insert("vendor_knob".into(), json!("from_extra_body"));
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                tools: Some(json!([{ "type": "function", "function": { "name": "f" } }])),
                extra: Some(extra),
                extra_body: Some(extra_body),
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["tools"][0]["function"]["name"], json!("f"));
        assert_eq!(body["only_in_extra"], json!(1));
        // extra_body is merged after extra, so it wins on key collision.
        assert_eq!(body["vendor_knob"], json!("from_extra_body"));
    }

    #[test]
    fn no_tools_key_when_raw_tools_absent() {
        let msgs = vec![ChatMessage::plain("user", "hi")];
        let body = chat_request_body("m", &msgs, 4, &ChatRequestOptions::default());
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn use_legacy_max_tokens_false_emits_max_completion_tokens() {
        let msgs = vec![ChatMessage::plain("user", "hi")];
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                use_legacy_max_tokens: false,
                ..ChatRequestOptions::default()
            },
        );
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["max_completion_tokens"], json!(4));
    }

    #[test]
    fn streaming_and_server_token_count_forces_include_usage() {
        let msgs = vec![ChatMessage::plain("user", "hi")];
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                streaming: true,
                use_server_token_count: true,
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["stream_options"]["include_usage"], json!(true));

        // Not streaming: no stream_options key at all.
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                streaming: false,
                use_server_token_count: true,
                ..ChatRequestOptions::default()
            },
        );
        assert!(body.get("stream_options").is_none());
    }

    #[test]
    fn include_usage_preserves_author_supplied_stream_options() {
        let msgs = vec![ChatMessage::plain("user", "hi")];
        let mut extra = Map::new();
        extra.insert("stream_options".into(), json!({ "extra_flag": true }));
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                streaming: true,
                use_server_token_count: true,
                extra: Some(extra),
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["stream_options"]["extra_flag"], json!(true));
        assert_eq!(body["stream_options"]["include_usage"], json!(true));
    }

    #[test]
    fn system_target_ignores_nonleading_system_and_uses_first_user() {
        // `_find_first_system_message` checks raw_messages[0], so a later
        // system-role dict does not outrank the first-user fallback.
        let msgs = vec![
            ChatMessage::plain("user", "context"),
            ChatMessage::plain("system", "sys"),
            ChatMessage::plain("user", "hi"),
        ];
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                cache_bust_marker: Some("[rid]\n\n".into()),
                cache_bust_first_user_turn: false,
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["messages"][0]["content"], json!("[rid]\n\ncontext"));
        assert_eq!(body["messages"][1]["content"], json!("sys"));
        assert_eq!(body["messages"][2]["content"], json!("hi"));
    }

    #[test]
    fn system_target_cache_bust_falls_back_to_first_user_when_no_system() {
        // No system-role message present at all: falls back to the first
        // user turn (oracle `_apply_system_target_cache_bust` tier 3).
        let msgs = vec![
            ChatMessage::plain("user", "hi"),
            ChatMessage::plain("assistant", "yo"),
        ];
        let body = chat_request_body(
            "m",
            &msgs,
            4,
            &ChatRequestOptions {
                cache_bust_marker: Some("[rid]\n\n".into()),
                cache_bust_first_user_turn: false,
                ..ChatRequestOptions::default()
            },
        );
        assert_eq!(body["messages"][0]["content"], json!("[rid]\n\nhi"));
    }
}
