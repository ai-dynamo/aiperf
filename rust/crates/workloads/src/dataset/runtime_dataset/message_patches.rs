// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Intrinsic patch layouts for immutable recorded-window prefixes.

use std::collections::{BTreeMap, HashMap, HashSet};

use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::program::{ProgramArena, ProgramId, PromptItem, SpliceKey};
use aiperf_core::segment_store::{ContentKind, SegmentStore};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::Conversation;
use crate::dataset::program_bindings::{MessageTextPatch, SessionTextValue};

pub(super) mod wire;

#[cfg(test)]
mod tests;

#[derive(Debug, Default)]
pub(super) struct Declarations {
    pub(super) patches: BTreeMap<ProgramId, MessageTextPatch>,
    pub(super) values: BTreeMap<(usize, SpliceKey), SessionTextValue>,
}

pub(super) fn validate(
    conversations: &[Conversation],
    programs: &ProgramArena,
    store: &dyn SegmentStore,
) -> Result<Declarations> {
    let mut declarations = Declarations::default();
    let mut literals = HashSet::new();
    let mut shapes = HashMap::new();
    for conversation in conversations {
        for turn in &conversation.turns {
            let Some(patch) = turn.message_patch else {
                continue;
            };
            if turn.message_program.is_none() {
                return Err(invalid("message patches require a recorded source program"));
            }
            if let Some(value) = patch.value {
                value.validate_policy()?;
            }
            for handle in [patch.before, patch.after].into_iter().flatten() {
                if literals.insert(handle) {
                    if store.required_node(handle)?.kind() != ContentKind::Raw {
                        return Err(invalid(
                            "message patch literals must be JSON-string segments",
                        ));
                    }
                    let _: String = serde_json::from_slice(store.bytes(store.view(handle)?)?)?;
                }
            }
            if let Some(existing) = declarations.patches.get(&patch.target.node) {
                if *existing != patch {
                    return Err(invalid(
                        "shared source nodes require one intrinsic patch layout",
                    ));
                }
                continue;
            }
            validate_target(patch, programs, store, &mut shapes)?;
            declarations.patches.insert(patch.target.node, patch);
        }
    }

    let mut owners = HashMap::from([(ProgramId::EMPTY, None)]);
    for (position, conversation) in conversations.iter().enumerate() {
        for turn in &conversation.turns {
            let Some(root) = turn.message_program else {
                continue;
            };
            let expected = owner(root, programs, &declarations.patches, &mut owners)?;
            if turn.message_patch != expected {
                return Err(invalid(
                    "recorded window patch does not match its shared source prefix",
                ));
            }
            if let Some(value) = expected.and_then(|patch| patch.value)
                && let Some(existing) = declarations.values.insert((position, value.key), value)
                && existing != value
            {
                return Err(invalid(
                    "one session-value key cannot have conflicting text policies",
                ));
            }
        }
    }
    Ok(declarations)
}

fn validate_target(
    patch: MessageTextPatch,
    programs: &ProgramArena,
    store: &dyn SegmentStore,
    shapes: &mut HashMap<Handle, Vec<bool>>,
) -> Result<()> {
    let item = programs
        .own_items(patch.target.node)?
        .get(patch.target.item as usize)
        .ok_or_else(|| invalid("message patch item is outside its source node"))?;
    let PromptItem::Transcript(handle) = item else {
        return Err(invalid(
            "message patch carrier must be an authored transcript fragment",
        ));
    };
    if !shapes.contains_key(handle) {
        if store.required_node(*handle)?.kind() != ContentKind::Raw {
            return Err(invalid(
                "message patch carrier must contain a raw message array",
            ));
        }
        let messages: Vec<serde_json::Value> =
            serde_json::from_slice(store.bytes(store.view(*handle)?)?)?;
        shapes.insert(
            *handle,
            messages.iter().map(wire::has_patch_carrier).collect(),
        );
    }
    if !shapes
        .get(handle)
        .and_then(|messages| messages.get(patch.target.message as usize))
        .copied()
        .unwrap_or(false)
    {
        return Err(invalid(
            "message patch target must have string content or a parts array",
        ));
    }
    Ok(())
}

fn owner(
    root: ProgramId,
    programs: &ProgramArena,
    patches: &BTreeMap<ProgramId, MessageTextPatch>,
    owners: &mut HashMap<ProgramId, Option<MessageTextPatch>>,
) -> Result<Option<MessageTextPatch>> {
    let mut pending = Vec::new();
    let mut cursor = root;
    while !owners.contains_key(&cursor) {
        pending.push(cursor);
        cursor = programs.node(cursor)?.prefix.unwrap_or(ProgramId::EMPTY);
    }
    for id in pending.into_iter().rev() {
        let parent = programs.node(id)?.prefix.unwrap_or(ProgramId::EMPTY);
        let inherited = *owners
            .get(&parent)
            .ok_or_else(|| invalid("source patch prefix is missing"))?;
        let own = patches.get(&id).copied();
        if inherited.is_some() && own.is_some() {
            return Err(invalid(
                "one recorded window cannot contain multiple intrinsic patch carriers",
            ));
        }
        owners.insert(id, own.or(inherited));
    }
    owners
        .get(&root)
        .copied()
        .ok_or_else(|| invalid("source patch root is missing"))
}

fn invalid(message: &str) -> DatasetError {
    DatasetError::Validation(message.into())
}
