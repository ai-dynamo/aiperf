// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complete recorded source windows, shared by preparation and live projection.

use aiperf_core::segment_store::program::{ProgramArena, ProgramId, PromptItem};
use aiperf_core::segment_store::{ContentKind, SegmentStore};
use serde_json::Value;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::Turn;

/// Resolve the complete source chain, never just the consuming node's delta.
/// Source programs describe authored requests and contain no live reply splices.
pub(super) fn source_messages(
    store: &dyn SegmentStore,
    arena: &ProgramArena,
    mut cursor: ProgramId,
) -> Result<Vec<Value>> {
    let mut nodes = Vec::new();
    while cursor != ProgramId::EMPTY {
        nodes.push(cursor);
        cursor = arena.node(cursor)?.prefix.unwrap_or(ProgramId::EMPTY);
    }
    let mut messages = Vec::new();
    for node in nodes.into_iter().rev() {
        for item in arena.own_items(node)? {
            let PromptItem::Transcript(handle) = item else {
                return Err(invalid(
                    "source message fragment is not an authored transcript",
                ));
            };
            if store.required_node(*handle)?.kind() != ContentKind::Raw {
                return Err(invalid(
                    "source message fragment is not a raw message array",
                ));
            }
            let own: Vec<Value> = serde_json::from_slice(store.bytes(store.view(*handle)?)?)?;
            if !own.iter().all(Value::is_object) {
                return Err(invalid(
                    "source message fragment contains a non-object message",
                ));
            }
            messages.extend(own);
        }
    }
    Ok(messages)
}

/// The position of `target` within the messages [`source_messages`] resolves
/// for `root`: the messages of every earlier chain node and item, plus the
/// target's own ordinal.
pub(super) fn message_position(
    store: &dyn SegmentStore,
    arena: &ProgramArena,
    mut cursor: ProgramId,
    target: crate::dataset::program_bindings::MessageTextTarget,
) -> Result<usize> {
    let mut nodes = Vec::new();
    while cursor != ProgramId::EMPTY {
        nodes.push(cursor);
        cursor = arena.node(cursor)?.prefix.unwrap_or(ProgramId::EMPTY);
    }
    let mut position = 0_usize;
    for node in nodes.into_iter().rev() {
        for (index, item) in arena.own_items(node)?.iter().enumerate() {
            let PromptItem::Transcript(handle) = item else {
                return Err(invalid(
                    "source message fragment is not an authored transcript",
                ));
            };
            let own: Vec<&serde_json::value::RawValue> =
                serde_json::from_slice(store.bytes(store.view(*handle)?)?)?;
            if node == target.node && index == target.item as usize {
                let message = target.message as usize;
                if message >= own.len() {
                    return Err(invalid("message patch target is past its item"));
                }
                return position
                    .checked_add(message)
                    .ok_or_else(|| invalid("message patch position overflows"));
            }
            position = position
                .checked_add(own.len())
                .ok_or_else(|| invalid("message patch position overflows"))?;
        }
    }
    Err(invalid(
        "message patch target is outside its recorded source window",
    ))
}

/// Validate the declared window before claiming that its source is complete.
pub(super) fn validate_window(arena: &ProgramArena, turn: &Turn) -> Result<()> {
    let root = turn
        .message_program
        .ok_or_else(|| invalid("recorded window has no source program"))?;
    let window = turn
        .message_window
        .ok_or_else(|| invalid("recorded source program has no logical window"))?;
    if root == ProgramId::EMPTY || window.root == ProgramId::EMPTY {
        return Err(invalid(
            "recorded source program has no explicit window root",
        ));
    }
    if turn.input_tokens != Some(arena.node(root)?.counts.tokens) {
        return Err(invalid(
            "recorded source token count does not describe its complete window",
        ));
    }
    let mut cursor = Some(root);
    while let Some(node) = cursor {
        if node == window.root {
            return Ok(());
        }
        cursor = arena.node(node)?.prefix;
    }
    Err(invalid(
        "recorded source program does not contain its logical window root",
    ))
}

fn invalid(message: &str) -> DatasetError {
    DatasetError::Validation(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::program_bindings::MessageWindow;
    use crate::dataset::request::resolve_full_turn_for_preparation;
    use aiperf_core::segment_store::{LayeredSegmentBuilder, program::ProgramBuilder};
    use serde_json::json;

    #[test]
    fn recorded_window_preparation_resolves_prefix_and_replacements() {
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut roots = Vec::new();
        for (parent, role, text) in [
            (None, "user", "first"),
            (Some(0), "assistant", "recorded reply"),
            (Some(1), "user", "second"),
            (None, "user", "replacement"),
        ] {
            let handle = store
                .intern_raw(serde_json::to_vec(&json!([{"role":role,"content":text}])).unwrap())
                .unwrap();
            roots.push(
                programs
                    .node(
                        parent.map(|index| roots[index]),
                        &[PromptItem::Transcript(handle)],
                        1,
                        0,
                        &store,
                    )
                    .unwrap(),
            );
        }
        let published = store.finish_with_programs(programs).unwrap();
        for (index, first, expected) in [
            (0, 0, vec!["first"]),
            (2, 0, vec!["first", "recorded reply", "second"]),
            (3, 3, vec!["replacement"]),
        ] {
            let turn = Turn {
                message_program: Some(roots[index]),
                message_window: Some(MessageWindow {
                    root: roots[first],
                    first_turn: first,
                }),
                input_tokens: Some(published.programs.node(roots[index]).unwrap().counts.tokens),
                max_tokens: Some(7),
                ..Default::default()
            };
            let conversation = crate::dataset::model::Conversation {
                turns: vec![turn],
                ..crate::dataset::model::Conversation::new("test")
            };
            let resolved = resolve_full_turn_for_preparation(
                published.store.as_ref(),
                &published.programs,
                &conversation,
                0,
                crate::dataset::model::ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap();
            let messages = resolved.raw_messages.unwrap();
            assert_eq!(
                messages
                    .iter()
                    .map(|m| m["content"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                expected
            );
            assert!(resolved.lowered.is_none());
            assert_eq!(resolved.max_tokens, Some(7));
        }
        let incomplete = Turn {
            message_program: Some(roots[3]),
            message_window: Some(MessageWindow {
                root: roots[0],
                first_turn: 0,
            }),
            input_tokens: Some(1),
            ..Default::default()
        };
        let conversation = crate::dataset::model::Conversation {
            turns: vec![incomplete],
            ..crate::dataset::model::Conversation::new("test")
        };
        assert!(matches!(
            resolve_full_turn_for_preparation(
                published.store.as_ref(),
                &published.programs,
                &conversation,
                0,
                crate::dataset::model::ConversationContextMode::DeltasWithoutResponses,
            ),
            Err(DatasetError::Validation(reason)) if reason.contains("logical window root")
        ));
    }

    #[test]
    fn preparation_inherits_latest_delta_tools_for_an_omitted_successor() {
        let mut store = LayeredSegmentBuilder::new();
        let programs = ProgramBuilder::new();
        let tools = json!([{"type":"function","function":{"name":"read_file"}}]);
        let handle = store
            .intern_raw(serde_json::to_vec(&tools).unwrap())
            .unwrap();
        let conversation = crate::dataset::model::Conversation {
            context_mode: Some(crate::dataset::model::ConversationContextMode::DeltasWithResponses),
            turns: vec![
                Turn {
                    tools: Some(handle),
                    ..Default::default()
                },
                Turn::default(),
            ],
            ..crate::dataset::model::Conversation::new("D")
        };
        let inherited = resolve_full_turn_for_preparation(
            &store,
            programs.arena(),
            &conversation,
            1,
            crate::dataset::model::ConversationContextMode::DeltasWithResponses,
        )
        .unwrap();
        assert_eq!(inherited.raw_tools, Some(tools.as_array().unwrap().clone()));
        let first = resolve_full_turn_for_preparation(
            &store,
            programs.arena(),
            &conversation,
            0,
            crate::dataset::model::ConversationContextMode::DeltasWithResponses,
        )
        .unwrap();
        assert_eq!(first.raw_tools, Some(tools.as_array().unwrap().clone()));
    }

    #[test]
    fn recorded_window_preparation_refuses_unresolved_dynamic_content() {
        use aiperf_core::segment_store::program::SpliceKey;
        let store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let root = programs
            .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
            .unwrap();
        let turn = Turn {
            message_program: Some(root),
            message_window: Some(MessageWindow {
                root,
                first_turn: 0,
            }),
            input_tokens: Some(0),
            ..Default::default()
        };
        let conversation = crate::dataset::model::Conversation {
            turns: vec![turn],
            ..crate::dataset::model::Conversation::new("test")
        };
        assert!(matches!(
            resolve_full_turn_for_preparation(
                &store,
                programs.arena(),
                &conversation,
                0,
                crate::dataset::model::ConversationContextMode::DeltasWithoutResponses,
            ),
            Err(DatasetError::Validation(reason)) if reason.contains("authored transcript")
        ));
    }

    /// A patch target names a chain node, an item within it and a message
    /// within that item; its position counts every earlier node's and item's
    /// messages, so it stays correct deep in a multi-node, multi-item window.
    #[test]
    fn message_position_counts_earlier_nodes_items_and_messages() {
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut fragment = |messages: serde_json::Value| {
            PromptItem::Transcript(
                store
                    .intern_raw(serde_json::to_vec(&messages).unwrap())
                    .unwrap(),
            )
        };
        let first = [fragment(json!([
            {"role":"system","content":"s"},
            {"role":"user","content":"u0"}
        ]))];
        let second = [
            fragment(json!([{"role":"assistant","content":"a0"}])),
            fragment(json!([
                {"role":"user","content":"u1"},
                {"role":"assistant","content":"a1"},
                {"role":"user","content":"u2"}
            ])),
        ];
        let root = programs.node(None, &first, 1, 0, &store).unwrap();
        let tip = programs.node(Some(root), &second, 1, 0, &store).unwrap();
        let published = store.finish_with_programs(programs).unwrap();
        let position = |node, item, message| {
            message_position(
                published.store.as_ref(),
                &published.programs,
                tip,
                crate::dataset::program_bindings::MessageTextTarget {
                    node,
                    item,
                    message,
                },
            )
        };
        assert_eq!(position(root, 0, 1).unwrap(), 1);
        assert_eq!(position(tip, 0, 0).unwrap(), 2);
        assert_eq!(position(tip, 1, 2).unwrap(), 5);
        let messages = source_messages(published.store.as_ref(), &published.programs, tip).unwrap();
        assert_eq!(messages[5]["content"], "u2");
        // A target outside the window, or past its item, is refused.
        let past = position(tip, 1, 3).unwrap_err().to_string();
        assert!(past.contains("past its item"), "{past}");
        assert!(position(tip, 2, 0).is_err());
    }
}
