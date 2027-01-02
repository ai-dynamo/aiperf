// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable history selection and authored accounting, independent of endpoint bytes.

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::segment_store::SegmentStore;
use smallvec::SmallVec;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::{Conversation, ConversationContextMode};
use crate::dataset::request::{inherit_reset_attrs, resolve_turn_for_preparation, split_snapshot};

#[derive(Clone, Copy)]
pub(crate) struct SelectionEntry {
    pub(crate) first: usize,
    pub(crate) cumulative: bool,
    pub(crate) split_snapshot: bool,
    pub(crate) capture_replies: bool,
    pub(crate) inherit_attrs: bool,
    tool_tokens: u64,
}

pub(crate) struct ConversationSelection {
    /// Per-turn selection, inline for the single-turn conversation that
    /// dominates row-oriented loads; a heap allocation only for a multi-turn
    /// conversation.
    entries: SmallVec<[SelectionEntry; 1]>,
    /// Cumulative token prefix, inline for one turn (the leading zero plus that
    /// turn's count).
    token_prefix: SmallVec<[u128; 2]>,
    /// Turns whose authored count is absent, inline for one turn.
    missing_tokens: SmallVec<[usize; 1]>,
    host_tokens: u64,
    snapshot_offsets: [Vec<Option<usize>>; 2],
}

impl ConversationSelection {
    pub(crate) fn compile(
        conversation: &Conversation,
        mode: ConversationContextMode,
        store: &dyn SegmentStore,
    ) -> Result<Self> {
        let cumulative = matches!(
            mode,
            ConversationContextMode::DeltasWithResponses
                | ConversationContextMode::DeltasWithoutResponses
        );
        let split = mode == ConversationContextMode::MessageArrayWithoutResponses;
        let capture = matches!(
            mode,
            ConversationContextMode::DeltasWithoutResponses
                | ConversationContextMode::MessageArrayWithoutResponses
        );
        let mut entries = SmallVec::with_capacity(conversation.turns.len());
        let mut token_prefix = SmallVec::with_capacity(conversation.turns.len() + 1);
        let mut missing_tokens = SmallVec::new();
        token_prefix.push(0_u128);
        let mut first = 0;
        let mut tools = 0;
        for (index, turn) in conversation.turns.iter().enumerate() {
            if cumulative && turn.reset_context {
                first = index;
            }
            if turn.tools.is_some() {
                tools = turn.tool_tokens;
            }
            entries.push(SelectionEntry {
                first: if cumulative {
                    first
                } else if split {
                    0
                } else {
                    index
                },
                cumulative,
                split_snapshot: split,
                capture_replies: capture,
                inherit_attrs: cumulative,
                tool_tokens: if cumulative {
                    tools
                } else if turn.tools.is_some() {
                    turn.tool_tokens
                } else {
                    0
                },
            });
            if turn.input_tokens.is_none() {
                missing_tokens.push(index);
            }
            // A usize-bounded number of u64 turn counts fits in u128. Keeping the
            // untruncated prefix makes an overflow in a retired root irrelevant.
            token_prefix
                .push(token_prefix[index] + u128::from(turn.input_tokens.unwrap_or_default()));
        }
        let mut host_tokens = 0_u64;
        for handle in [conversation.system, conversation.user_context]
            .into_iter()
            .flatten()
        {
            if let Some(count) = store.required_node(handle)?.token_count() {
                host_tokens = add(host_tokens, count as u64)?;
            }
        }
        let snapshot_offsets = if split {
            [
                snapshot_offsets(conversation, store, false),
                snapshot_offsets(conversation, store, true),
            ]
        } else {
            [Vec::new(), Vec::new()]
        };
        Ok(Self {
            entries,
            token_prefix,
            missing_tokens,
            host_tokens,
            snapshot_offsets,
        })
    }

    pub(crate) fn entry(&self, current: usize) -> Result<SelectionEntry> {
        self.entries
            .get(current)
            .copied()
            .ok_or_else(|| DatasetError::Validation("lowered context selection is missing".into()))
    }

    pub(crate) fn snapshot_offset(&self, current: usize, spliced: bool) -> Option<usize> {
        self.snapshot_offsets[usize::from(spliced)]
            .get(current)
            .copied()
            .flatten()
    }

    pub(crate) fn tokens(&self, first: usize, current: usize) -> Result<u64> {
        let entry = self.entry(current)?;
        let start = if entry.cumulative { first } else { current };
        if start > current {
            return Err(DatasetError::Validation(
                "selected context root follows its request".into(),
            ));
        }
        let missing = self.missing_tokens.partition_point(|index| *index < start);
        let first_missing = self
            .missing_tokens
            .get(missing)
            .copied()
            .filter(|index| *index <= current);
        let end = first_missing.unwrap_or(current + 1);
        let authored = self.token_prefix[end] - self.token_prefix[start];
        let count = u64::try_from(authored).map_err(|_| {
            DatasetError::Validation("request input token count overflowed u64".into())
        })?;
        if first_missing.is_some() {
            return Err(DatasetError::Validation(
                if entry.cumulative {
                    "delta context turn is missing a composed input token count"
                } else {
                    "message-array turn is missing a composed input token count"
                }
                .into(),
            ));
        }
        add(add(count, entry.tool_tokens)?, self.host_tokens)
    }

    pub(crate) fn static_turns(
        &self,
        store: &dyn SegmentStore,
        conversation: &Conversation,
        current: usize,
        spliced: bool,
    ) -> Result<Option<Vec<EndpointTurn>>> {
        let entry = self.entry(current)?;
        if entry.capture_replies && current != 0 {
            return Ok(None);
        }
        let mut turns = Vec::new();
        for (offset, turn) in conversation.turns[entry.first..=current].iter().enumerate() {
            let resolved = resolve_turn_for_preparation(store, turn, spliced)?;
            if entry.split_snapshot {
                let mut pieces = split_snapshot(resolved);
                if entry.first + offset == current {
                    // Mark the current turn's authored extension so the
                    // Responses formatter covers every item of it in the
                    // current-turn tail, not only the last piece.
                    for piece in &mut pieces {
                        piece.split_piece = true;
                    }
                }
                turns.extend(pieces);
            } else {
                turns.push(resolved);
            }
        }
        if entry.inherit_attrs
            && let Some(first) = turns.first_mut()
        {
            inherit_reset_attrs(store, conversation, entry.first, first)?;
        }
        Ok(Some(turns))
    }

    pub(crate) fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.small_vector("dataset.context_selection.entries", &self.entries);
        tracker.small_vector("dataset.context_selection.token_prefix", &self.token_prefix);
        tracker.small_vector(
            "dataset.context_selection.missing_tokens",
            &self.missing_tokens,
        );
        for offsets in &self.snapshot_offsets {
            tracker.vector("dataset.context_selection.snapshot_offsets", offsets);
        }
    }
}

fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| DatasetError::Validation("request input token count overflowed u64".into()))
}

fn snapshot_offsets(
    conversation: &Conversation,
    store: &dyn SegmentStore,
    spliced: bool,
) -> Vec<Option<usize>> {
    let mut previous = Vec::<EndpointTurn>::new();
    let mut valid = true;
    conversation
        .turns
        .iter()
        .map(|turn| {
            let Ok(resolved) = resolve_turn_for_preparation(store, turn, spliced) else {
                valid = false;
                return None;
            };
            let snapshot = split_snapshot(resolved);
            if !valid || !snapshot.starts_with(&previous) {
                valid = false;
                return None;
            }
            let offset = previous.len();
            previous = snapshot;
            Some(offset)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::model::Turn;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use bytes::Bytes;

    #[test]
    fn selected_root_excludes_missing_history_but_keeps_full_history_tools() {
        let mut store = LayeredSegmentBuilder::new();
        let host = store.intern_text("system", b"host", 2).unwrap();
        let tools = store.intern_raw(b"[]").unwrap();
        let store = store.freeze().unwrap();
        let mut conversation = Conversation::new("selected");
        conversation.system = Some(host);
        conversation.turns = vec![
            Turn {
                input_tokens: Some(10),
                tools: Some(tools),
                tool_tokens: 7,
                ..Turn::default()
            },
            Turn {
                input_tokens: None,
                ..Turn::default()
            },
            Turn {
                input_tokens: Some(3),
                reset_context: true,
                ..Turn::default()
            },
            Turn {
                input_tokens: Some(5),
                ..Turn::default()
            },
        ];
        let selection = ConversationSelection::compile(
            &conversation,
            ConversationContextMode::DeltasWithoutResponses,
            &store,
        )
        .unwrap();
        assert_eq!(selection.tokens(0, 0).unwrap(), 19);
        assert!(
            selection
                .tokens(0, 1)
                .unwrap_err()
                .to_string()
                .contains("missing a composed input token count")
        );
        assert_eq!(selection.entry(2).unwrap().first, 2);
        assert_eq!(selection.tokens(2, 2).unwrap(), 12);
        assert_eq!(selection.tokens(2, 3).unwrap(), 17);
    }

    #[test]
    fn overflow_in_an_unselected_root_does_not_poison_the_selected_root() {
        let store = LayeredSegmentBuilder::new().freeze().unwrap();
        let mut conversation = Conversation::new("overflow");
        conversation.turns = vec![
            Turn {
                input_tokens: Some(u64::MAX),
                ..Turn::default()
            },
            Turn {
                input_tokens: Some(1),
                ..Turn::default()
            },
            Turn {
                input_tokens: Some(4),
                reset_context: true,
                ..Turn::default()
            },
        ];
        let selection = ConversationSelection::compile(
            &conversation,
            ConversationContextMode::DeltasWithResponses,
            &store,
        )
        .unwrap();
        assert!(
            selection
                .tokens(0, 1)
                .unwrap_err()
                .to_string()
                .contains("overflowed u64")
        );
        assert_eq!(selection.tokens(2, 2).unwrap(), 4);
    }

    #[test]
    fn snapshot_extension_offsets_are_lowered_once_and_divergence_is_deferred() {
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("snapshots");
        for messages in [
            serde_json::json!([{"role":"user","content":"a"}]),
            serde_json::json!([{"role":"user","content":"a"},{"role":"user","content":"b"}]),
            serde_json::json!([{"role":"user","content":"replacement"}]),
        ] {
            conversation.turns.push(Turn {
                raw_messages: Some(
                    store
                        .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                        .unwrap(),
                ),
                input_tokens: Some(1),
                ..Turn::default()
            });
        }
        let store = store.freeze().unwrap();
        let selection = ConversationSelection::compile(
            &conversation,
            ConversationContextMode::MessageArrayWithoutResponses,
            &store,
        )
        .unwrap();
        for spliced in [false, true] {
            assert_eq!(selection.snapshot_offset(0, spliced), Some(0));
            assert_eq!(selection.snapshot_offset(1, spliced), Some(1));
            assert_eq!(selection.snapshot_offset(2, spliced), None);
        }
        let recorded = ConversationSelection::compile(
            &conversation,
            ConversationContextMode::MessageArrayWithResponses,
            &store,
        )
        .unwrap();
        assert_eq!(recorded.entry(2).unwrap().first, 2);
        assert!(!recorded.entry(2).unwrap().capture_replies);
        assert_eq!(recorded.tokens(2, 2).unwrap(), 1);
    }
}
