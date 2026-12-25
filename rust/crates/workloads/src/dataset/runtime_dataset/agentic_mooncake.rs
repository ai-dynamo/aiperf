// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical AgenticReplay source programs for raw-content Mooncake sessions.

use std::sync::Arc;

use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem};
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
use serde_json::{Map, Value};

use super::Dataset;
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::{Conversation, ConversationContextMode, Turn};
use crate::dataset::program_bindings::{
    MessagePatchScope, MessageTextPatch, MessageTextTarget, MessageWindow, SessionTextValue,
    TextEdge, session_value_key,
};
use crate::dataset::request::OUTPUT_TOKEN_FIELDS;

impl Dataset {
    /// Convert raw Mooncake messages or payload rows into portable AgenticReplay
    /// source programs. Hash/token-synthesis rows are deliberately excluded: this
    /// path preserves authored message content instead of reconstructing tokens.
    pub fn into_agentic_mooncake(self, target: CacheBustTarget, ignore_eos: bool) -> Result<Self> {
        let mut store = LayeredSegmentBuilder::over(Arc::clone(&self.segments))?;
        let mut programs = ProgramBuilder::new();
        let layout = marker_layout(target, &mut store)?;
        let default_context_mode = self.metadata.default_context_mode;
        let mut compiled = Vec::with_capacity(self.conversations.len());
        for conversation in self.conversations.iter().cloned() {
            if conversation.has_live_delta_rows
                || conversation.system.is_some()
                || conversation.user_context.is_some()
            {
                return Err(invalid(
                    "scheduled Mooncake agentic_replay does not support live assistant responses or conversation system/user context",
                ));
            }
            let context_mode = conversation.context_mode.unwrap_or(default_context_mode);
            compiled.push(compile_conversation(
                conversation,
                context_mode,
                target,
                layout,
                ignore_eos,
                &mut store,
                &mut programs,
            )?);
        }
        let published = store.finish_with_programs(programs)?;
        Dataset::new(
            compiled,
            published.store,
            published.programs,
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
    }
}

fn compile_conversation(
    conversation: Conversation,
    context_mode: ConversationContextMode,
    target: CacheBustTarget,
    layout: Option<MessageTextPatch>,
    ignore_eos: bool,
    store: &mut LayeredSegmentBuilder,
    programs: &mut ProgramBuilder,
) -> Result<Conversation> {
    let session_id = conversation.session_id.clone();
    let mut output = Conversation::new(session_id);
    output.system = conversation.system;
    output.user_context = conversation.user_context;
    output.context_mode = Some(context_mode);
    output.has_live_delta_rows = conversation.has_live_delta_rows;
    output.accuracy = conversation.accuracy;
    let mut prefix = None;
    let mut window = None;
    let mut patch = None;
    let mut previous_full: Option<Vec<Value>> = None;
    let mut previous_timestamp = None;
    let mut previous_api_time = None;
    let mut has_messages = false;
    for (turn_index, mut turn) in conversation.turns.into_iter().enumerate() {
        normalize_turn_timing(&mut turn, previous_timestamp, previous_api_time, turn_index)?;
        previous_timestamp = turn.timestamp_ms;
        previous_api_time = turn
            .recorded_outcome
            .and_then(|outcome| outcome.duration_e2e_ms);

        let (messages, mut payload_extra) = source_messages(&turn, &*store)?;
        if let Some(extra) = payload_extra.as_mut()
            && let Some(cap) = take_recorded_output_cap(extra)?
        {
            turn.max_tokens = Some(cap);
        }
        let full_prefix = matches!(
            context_mode,
            ConversationContextMode::MessageArrayWithResponses
                | ConversationContextMode::MessageArrayWithoutResponses
        );
        let retained = if full_prefix {
            previous_full.as_deref().unwrap_or(&[])
        } else {
            &[]
        };
        let turn_tokens = turn.input_tokens.unwrap_or(0);
        let retained_tokens = prefix
            .map(|root| programs.arena().node(root).map(|node| node.counts.tokens))
            .transpose()?
            .unwrap_or(0);
        if full_prefix
            && ((!retained.is_empty() && !messages.starts_with(retained))
                || turn_tokens < retained_tokens)
        {
            // Message divergence and shrinking payload extras both start a new
            // self-contained window. A negative delta has no program-count
            // representation, but the complete new window has exact counts.
            prefix = None;
            window = None;
            patch = None;
            has_messages = false;
        }
        let fragments = if full_prefix && prefix.is_some() && messages.starts_with(retained) {
            retained.len()
        } else {
            0
        };
        let carrier_index = if patch.is_none() && layout.is_some() {
            if !target.marks_first_user_turn()
                && !has_messages
                && messages
                    .first()
                    .and_then(|message| message.get("role"))
                    .and_then(Value::as_str)
                    == Some("system")
            {
                Some(0)
            } else {
                messages
                    .iter()
                    .position(|message| message.get("role").and_then(Value::as_str) == Some("user"))
            }
        } else {
            None
        };
        let prior_tokens = prefix
            .map(|root| programs.arena().node(root).map(|node| node.counts.tokens))
            .transpose()?
            .unwrap_or(0);
        let incremental_tokens = if full_prefix {
            turn_tokens.checked_sub(prior_tokens).ok_or_else(|| {
                invalid("full-prefix Mooncake payload token count moved backwards across a retained message prefix")
            })?
        } else {
            turn_tokens
        };
        let fragment_count = messages.len().saturating_sub(fragments);
        let mut carrier_node = None;
        for (index, message) in messages.iter().enumerate().skip(fragments) {
            let handle = store.intern_raw(serde_json::to_vec(&vec![message])?)?;
            let count = if index + 1 == messages.len() {
                incremental_tokens
            } else {
                0
            };
            prefix =
                Some(programs.node(prefix, &[PromptItem::Transcript(handle)], count, 0, store)?);
            if carrier_index == Some(index) {
                carrier_node = prefix;
            }
        }
        if fragment_count == 0 && (prefix.is_none() || incremental_tokens > 0) {
            // Payload extras can grow while the message prefix stays unchanged.
            // An empty transcript preserves that body while carrying the whole-
            // payload token increment. Shrinking payloads restart the window above.
            let handle = store.intern_raw(b"[]")?;
            prefix = Some(programs.node(
                prefix,
                &[PromptItem::Transcript(handle)],
                incremental_tokens,
                0,
                store,
            )?);
        }
        let root = prefix.ok_or_else(|| invalid("Mooncake source authored no message node"))?;
        if window.is_none() {
            window = Some(MessageWindow {
                root,
                first_turn: turn_index,
            });
        }
        if let (Some(layout), Some(node)) = (layout, carrier_node) {
            patch = Some(MessageTextPatch {
                target: MessageTextTarget {
                    node,
                    item: 0,
                    message: 0,
                },
                ..layout
            });
        }
        turn.message_program = Some(root);
        turn.message_window = window;
        turn.message_patch = patch;
        turn.input_tokens = Some(programs.arena().node(root)?.counts.tokens);
        turn.extra_body = merge_extra_body(&turn, payload_extra, ignore_eos, store)?;
        turn.raw_messages = None;
        turn.body.clear();
        turn.content.clear();
        turn.reset_context = false;
        turn.body_is_lowered = false;
        turn.lowered_from_text = false;
        output.turns.push(turn);
        has_messages |= !messages.is_empty();
        if full_prefix {
            previous_full = Some(messages);
        }
    }
    Ok(output)
}

fn normalize_turn_timing(
    turn: &mut Turn,
    previous_timestamp: Option<f64>,
    previous_api_time: Option<f64>,
    turn_index: usize,
) -> Result<()> {
    if turn
        .timestamp_ms
        .into_iter()
        .chain(turn.delay_ms)
        .chain(previous_api_time)
        .any(|value| !value.is_finite())
    {
        return Err(invalid("Mooncake replay timing must be finite"));
    }
    let timestamp = turn.timestamp_ms.unwrap_or_else(|| {
        previous_timestamp.unwrap_or(0.0)
            + previous_api_time.unwrap_or(0.0)
            + turn.delay_ms.unwrap_or(0.0)
    });
    let delay = match (turn.delay_ms, previous_timestamp) {
        (Some(delay), _) => Some(delay),
        (None, Some(previous)) if turn_index > 0 => {
            Some(timestamp - previous - previous_api_time.unwrap_or(0.0))
        }
        (None, _) => None,
    };
    if !timestamp.is_finite() || delay.is_some_and(|value| !value.is_finite()) {
        return Err(invalid("Mooncake replay timing must be finite"));
    }
    turn.timestamp_ms = Some(timestamp);
    turn.delay_ms = delay;
    Ok(())
}

type SourceMessages = (Vec<Value>, Option<Map<String, Value>>);

fn source_messages(turn: &Turn, store: &dyn SegmentStore) -> Result<SourceMessages> {
    if let Some(handle) = turn.raw_messages {
        return Ok((decode_json(store, handle)?, None));
    }
    for handle in &turn.body {
        let node = store.required_node(*handle)?;
        if node.kind() != aiperf_core::segment_store::ContentKind::Raw {
            continue;
        }
        let mut payload: Map<String, Value> = decode_json(store, *handle)?;
        let messages = payload
            .remove("messages")
            .and_then(|messages| messages.as_array().cloned())
            .ok_or_else(|| invalid("Mooncake payload must contain a messages array"))?;
        return Ok((messages, Some(payload)));
    }
    Err(invalid(
        "scheduled AgenticReplay requires raw-content Mooncake messages or payload rows; hash/token synthesis and generated-text rows are unsupported",
    ))
}

fn take_recorded_output_cap(extra: &mut Map<String, Value>) -> Result<Option<u32>> {
    let mut cap = None;
    for field in OUTPUT_TOKEN_FIELDS {
        let Some(value) = extra.remove(field) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        let parsed = value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                DatasetError::Validation(format!("Mooncake payload {field} must be a positive u32"))
            })?;
        if cap.is_none() {
            cap = Some(parsed);
        }
    }
    Ok(cap)
}

fn decode_json<T: serde::de::DeserializeOwned>(
    store: &dyn SegmentStore,
    handle: aiperf_core::model::exchange::endpoint::Handle,
) -> Result<T> {
    Ok(serde_json::from_slice(store.bytes(store.view(handle)?)?)?)
}

fn merge_extra_body(
    turn: &Turn,
    payload_extra: Option<Map<String, Value>>,
    ignore_eos: bool,
    store: &mut LayeredSegmentBuilder,
) -> Result<Option<aiperf_core::model::exchange::endpoint::Handle>> {
    if payload_extra.is_none() && !ignore_eos {
        return Ok(turn.extra_body);
    }
    let mut merged = payload_extra.unwrap_or_default();
    if let Some(handle) = turn.extra_body {
        let extra: Map<String, Value> = decode_json(&*store, handle)?;
        merged.extend(extra);
    }
    if ignore_eos {
        merged.insert("ignore_eos".into(), Value::Bool(true));
    }
    if merged.is_empty() {
        return Ok(None);
    }
    Ok(Some(store.intern_raw(serde_json::to_vec(&merged)?)?))
}

fn marker_layout(
    target: CacheBustTarget,
    store: &mut LayeredSegmentBuilder,
) -> Result<Option<MessageTextPatch>> {
    if target == CacheBustTarget::None {
        return Ok(None);
    }
    let isolation = matches!(
        target,
        CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
    );
    let suffix = matches!(
        target,
        CacheBustTarget::SystemSuffix | CacheBustTarget::FirstTurnSuffix
    );
    let (before, after) = if isolation {
        ("[warmup]\n\n", None)
    } else if suffix {
        ("\n\n[rid:", Some("]"))
    } else {
        ("[rid:", Some("]\n\n"))
    };
    let before = Some(store.intern_raw(serde_json::to_vec(before)?)?);
    let after = if let Some(text) = after {
        Some(store.intern_raw(serde_json::to_vec(text)?)?)
    } else {
        None
    };
    Ok(Some(MessageTextPatch {
        target: MessageTextTarget {
            node: ProgramId::EMPTY,
            item: 0,
            message: 0,
        },
        edge: if suffix {
            TextEdge::Suffix
        } else {
            TextEdge::Prefix
        },
        before,
        after,
        value: if isolation {
            None
        } else {
            Some(SessionTextValue {
                key: session_value_key(0)?,
                width: 12,
            })
        },
        scope: if isolation {
            MessagePatchScope::WarmupOnly
        } else {
            MessagePatchScope::All
        },
    }))
}

fn invalid(message: &str) -> DatasetError {
    DatasetError::Validation(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_prefix_counts_current_row_not_cumulative_history() {
        let mut store = LayeredSegmentBuilder::new();
        let first = store
            .intern_raw(
                serde_json::to_vec(&serde_json::json!([
                    {"role": "user", "content": "Hello"}
                ]))
                .unwrap(),
            )
            .unwrap();
        let second = store
            .intern_raw(
                serde_json::to_vec(&serde_json::json!([
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                    {"role": "user", "content": "Continue"}
                ]))
                .unwrap(),
            )
            .unwrap();
        let published = store.finish_with_programs(ProgramBuilder::new()).unwrap();
        let mut conversation = Conversation::new("session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.turns = vec![
            Turn {
                raw_messages: Some(first),
                input_tokens: Some(10),
                timestamp_ms: Some(0.0),
                ..Turn::default()
            },
            Turn {
                raw_messages: Some(second),
                input_tokens: Some(30),
                delay_ms: Some(1000.0),
                ..Turn::default()
            },
        ];
        let dataset = Dataset::new(
            vec![conversation],
            published.store,
            published.programs,
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap()
        .into_agentic_mooncake(CacheBustTarget::None, false)
        .unwrap();
        let root = dataset.conversations()[0].turns[1].message_program.unwrap();
        assert_eq!(dataset.programs().node(root).unwrap().counts.tokens, 30);
        assert_eq!(dataset.conversations()[0].turns[1].input_tokens, Some(30));
    }

    fn payload_dataset_with_changed_extras(
        first_tokens: u64,
        second_tokens: u64,
        first_tools: Value,
        second_tools: Value,
        cap_field: Option<&str>,
    ) -> Result<Dataset> {
        let mut store = LayeredSegmentBuilder::new();
        let mut first = serde_json::json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": first_tools
        });
        let mut second = serde_json::json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": second_tools
        });
        if let Some(field) = cap_field {
            first[field] = Value::from(7);
            second[field] = Value::from(7);
        }
        let first = store.intern_raw(serde_json::to_vec(&first)?)?;
        let second = store.intern_raw(serde_json::to_vec(&second)?)?;
        let published = store.finish_with_programs(ProgramBuilder::new())?;
        let mut conversation = Conversation::new("payload-session");
        conversation.context_mode = Some(ConversationContextMode::MessageArrayWithResponses);
        conversation.turns = vec![
            Turn {
                body: vec![first].into(),
                input_tokens: Some(first_tokens),
                timestamp_ms: Some(0.0),
                ..Turn::default()
            },
            Turn {
                body: vec![second].into(),
                input_tokens: Some(second_tokens),
                delay_ms: Some(1000.0),
                ..Turn::default()
            },
        ];
        Dataset::new(
            vec![conversation],
            published.store,
            published.programs,
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )?
        .into_agentic_mooncake(CacheBustTarget::None, false)
    }

    #[test]
    fn unchanged_messages_with_growing_payload_extras_keep_the_token_increment() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }]);
        let dataset =
            payload_dataset_with_changed_extras(10, 18, serde_json::json!([]), tools, None)
                .unwrap();
        let turns = &dataset.conversations()[0].turns;
        let root = turns[1].message_program.unwrap();
        assert_eq!(dataset.programs().node(root).unwrap().counts.tokens, 18);
        assert_eq!(turns[1].input_tokens, Some(18));
        assert!(turns[1].extra_body.is_some());
    }

    #[test]
    fn unchanged_messages_with_shrinking_payload_extras_restart_the_window() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }]);
        let dataset =
            payload_dataset_with_changed_extras(18, 10, tools, serde_json::json!([]), None)
                .unwrap();
        let turns = &dataset.conversations()[0].turns;
        let first_root = turns[0].message_program.unwrap();
        let root = turns[1].message_program.unwrap();
        assert_ne!(root, first_root);
        assert_eq!(turns[1].message_window.unwrap().root, root);
        assert_eq!(dataset.programs().node(root).unwrap().prefix, None);
        assert_eq!(dataset.programs().node(root).unwrap().counts.tokens, 10);
        assert_eq!(turns[1].input_tokens, Some(10));
        let [PromptItem::Transcript(handle)] = dataset.programs().own_items(root).unwrap() else {
            panic!("restarted window must contain the complete message fragment")
        };
        let messages: Value = decode_json(dataset.segments().as_ref(), *handle).unwrap();
        assert_eq!(
            messages,
            serde_json::json!([{"role": "user", "content": "Hello"}])
        );
        let extra: Map<String, Value> =
            decode_json(dataset.segments().as_ref(), turns[1].extra_body.unwrap()).unwrap();
        assert_eq!(extra.len(), 1);
        assert_eq!(extra.get("tools"), Some(&serde_json::json!([])));
    }

    #[test]
    fn recorded_payload_output_caps_use_typed_turn_fields() {
        for field in OUTPUT_TOKEN_FIELDS {
            let dataset = payload_dataset_with_changed_extras(
                18,
                10,
                serde_json::json!([]),
                serde_json::json!([]),
                Some(field),
            )
            .unwrap();
            for turn in &dataset.conversations()[0].turns {
                assert_eq!(turn.max_tokens, Some(7), "{field}");
                let extra: Map<String, Value> =
                    decode_json(dataset.segments().as_ref(), turn.extra_body.unwrap()).unwrap();
                for cap_field in OUTPUT_TOKEN_FIELDS {
                    assert!(!extra.contains_key(cap_field), "{field}");
                }
            }
        }
    }
}
