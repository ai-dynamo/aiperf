// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Context lineage selection and branch-local live reply bindings.

use std::collections::HashSet;
use std::sync::Arc;

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use smallvec::SmallVec;

use crate::dataset::model::{Conversation, ConversationContextMode};

use crate::dataset::runtime_dataset::request_programs::{ContextLineage, RequestPrograms};

use super::{CapturedReply, ConversationContextSnapshot, ConversationSession};

/// Compiled identity when available; unprepared requests have no program identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ContextRoot {
    Compiled(ContextLineage),
    Authored(usize),
}

impl ContextRoot {
    pub(super) fn first_turn(self) -> usize {
        match self {
            Self::Compiled(lineage) => lineage.first_turn(),
            Self::Authored(first) => first,
        }
    }
}

/// Immutable lineage boundaries selected before request execution.
#[derive(Clone)]
pub(crate) struct ContextRoots {
    /// Window start turns, inline for the single-window conversation that
    /// dominates row-oriented loads.
    starts: SmallVec<[usize; 1]>,
    /// Compiled lineage per window, inline for one window.
    compiled: SmallVec<[Option<ContextLineage>; 1]>,
    has_replacements: bool,
}

impl ContextRoots {
    pub(crate) fn compile(
        conversation: &Conversation,
        mode: ConversationContextMode,
        programs: Option<&RequestPrograms>,
        position: usize,
    ) -> Self {
        let mut starts = SmallVec::new();
        starts.push(0_usize);
        if matches!(
            mode,
            ConversationContextMode::DeltasWithResponses
                | ConversationContextMode::DeltasWithoutResponses
        ) {
            starts.extend(
                conversation
                    .turns
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter_map(|(index, turn)| turn.reset_context.then_some(index)),
            );
        }
        let mut compiled = SmallVec::new();
        compiled.resize(starts.len(), None);
        if let Some(programs) = programs {
            for turn in 0..conversation.turns.len() {
                if let Some(lineage) = programs
                    .profile(position, turn)
                    .and_then(|entry| entry.lineage())
                {
                    match starts.binary_search(&lineage.first_turn()) {
                        Ok(index) => compiled[index] = Some(lineage),
                        Err(index) => {
                            // Snapshot replacements have no authored reset marker.
                            // Keep their roots for envelope and uncompiled tails.
                            starts.insert(index, lineage.first_turn());
                            compiled.insert(index, Some(lineage));
                        }
                    }
                }
            }
        }
        Self {
            starts,
            compiled,
            has_replacements: conversation.turns.iter().any(|turn| turn.reset_context),
        }
    }

    pub(super) fn has_replacements(&self) -> bool {
        self.has_replacements
    }

    pub(super) fn select(&self, turn: usize, lineage: Option<ContextLineage>) -> ContextRoot {
        if let Some(lineage) = lineage {
            return ContextRoot::Compiled(lineage);
        }
        let index = self.starts.partition_point(|start| *start <= turn) - 1;
        self.compiled[index].map_or(
            ContextRoot::Authored(self.starts[index]),
            ContextRoot::Compiled,
        )
    }
}

impl MemoryFootprintSource for ContextRoots {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.small_vector("dataset.context_roots.starts", &self.starts);
        tracker.small_vector("dataset.context_roots.compiled_lineages", &self.compiled);
    }
}

/// Live values belong to an authored context window, never to a mutable global
/// history. `root` also records the compiled endpoint representation that owns
/// the retained wires, and is deliberately not re-bound when another
/// representation covers the same window. Already-rendered bodies retain their
/// own wire owners when another root is selected.
#[derive(Clone)]
pub(super) struct ReplyContext {
    pub(super) root: ContextRoot,
    pub(super) replies: Vec<CapturedReply>,
    pub(super) emitted_call_ids: HashSet<String>,
    pub(super) reply_images: Option<u32>,
}

impl ReplyContext {
    /// Authored reply-window identity: the window's first authored turn, which
    /// is independent of the compiled representation selected for a dispatch.
    pub(super) fn window_start(&self) -> usize {
        self.root.first_turn()
    }

    /// Replace the live owner only at an authored window boundary, or when the
    /// session selects its first request. A representation change within one
    /// authored window keeps captured replies, while the retained `root` makes
    /// program admission fall back conservatively on the representation mismatch.
    pub(super) fn select_window(owner: &mut Arc<Self>, root: ContextRoot, is_initial: bool) {
        if is_initial || owner.window_start() != root.first_turn() {
            *owner = Arc::new(Self::new(root));
        }
    }

    pub(super) fn new(root: ContextRoot) -> Self {
        Self {
            root,
            replies: Vec::new(),
            emitted_call_ids: HashSet::new(),
            reply_images: Some(0),
        }
    }
}

impl MemoryFootprintSource for ConversationSession {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.view.record_memory(tracker);
        self.conversation_id.record_memory(tracker);
        tracker.vector("dataset.session.prior_results", &self.prior_result_turn);
        tracker.vector("dataset.session.result_bindings", &self.result_bindings);
        tracker.vector("dataset.session.live_turn_slots", &self.live_turns);
        tracker.vector("dataset.session.live_attribute_slots", &self.live_attrs);
        if self.live_turns.iter().any(|slot| slot.get().is_some())
            || self.live_attrs.iter().any(|slot| slot.get().is_some())
        {
            tracker.unknown("dataset.session.live_memo_payloads");
        }
        tracker.unknown("dataset.session.program_cursor_and_store_pin");
        if !tracker.enter_shared(&self.reply_context) {
            return;
        }
        let context = self.reply_context.as_ref();
        tracker.inline_value("dataset.session.reply_context", context);
        tracker.vector("dataset.session.captured_replies", &context.replies);
        tracker.table(
            "dataset.session.emitted_ids",
            context.emitted_call_ids.len(),
            context.emitted_call_ids.capacity(),
            size_of::<String>(),
        );
        for id in &context.emitted_call_ids {
            tracker.string("dataset.session.emitted_id_strings", id);
        }
        for reply in &context.replies {
            tracker.vector("dataset.session.live_calls", &reply.live_calls);
            for call in &reply.live_calls {
                tracker.string("dataset.session.live_call_ids", &call.id);
                if let Some(name) = &call.name {
                    tracker.string("dataset.session.live_call_names", name);
                }
            }
            tracker.vector("dataset.session.live_id_slots", &reply.live_id_wires);
            for wire in &reply.live_id_wires {
                tracker.shared_bytes("dataset.session.live_id_wires", wire);
            }
            if let Some(wire) = &reply.token_wire {
                tracker.shared_bytes("dataset.session.token_wires", wire);
            }
            if let Some(wires) = &reply.turn.lowered {
                tracker.small_vector("dataset.session.reply_wire_slots", wires);
                for wire in wires {
                    tracker.shared_bytes("dataset.session.reply_wires", wire);
                }
            }
            // EndpointTurn may also retain token arrays, media, JSON and metadata.
            // Their owning visitor is not yet available; never imply a full total.
            tracker.unknown("dataset.session.endpoint_reply_payloads");
        }
    }
}

impl MemoryFootprintSource for ConversationContextSnapshot {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.session.record_memory(tracker);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
    use aiperf_core::model::exchange::credit::CreditPhase;
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use bytes::Bytes;

    use super::*;
    use crate::dataset::Dataset;
    use crate::dataset::model::{SessionId, Turn};

    #[test]
    fn sessions_and_reordered_views_borrow_the_same_authored_roots() {
        let mut store = LayeredSegmentBuilder::new();
        let messages = store
            .intern_raw(Bytes::from_static(
                br#"[{"role":"user","content":"replacement"}]"#,
            ))
            .unwrap();
        let mut first = Conversation::new("first");
        first.turns.push(Turn::default());
        let mut second = Conversation::new("second");
        second.turns = vec![
            Turn::default(),
            Turn {
                raw_messages: Some(messages),
                reset_context: true,
                ..Turn::default()
            },
        ];
        let dataset = Arc::new(
            Dataset::new(
                vec![first, second],
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithResponses,
            )
            .unwrap(),
        );
        let full = crate::dataset::ResidentDatasetView::full(dataset.clone());
        let reordered = full.derive(Arc::from([1_usize, 0])).unwrap();
        let mut a = ConversationSession::from_view(full, SessionId::from("second")).unwrap();
        let b = ConversationSession::from_view(reordered, SessionId::from("second")).unwrap();
        let cloned =
            ConversationSession::new(Arc::new(dataset.as_ref().clone()), "second".into()).unwrap();
        assert!(std::ptr::eq(a.context_roots(), b.context_roots()));
        assert!(std::ptr::eq(a.context_roots(), cloned.context_roots()));
        assert_eq!(a.context_roots().select(1, None), ContextRoot::Authored(1));
        a.advance_to(0).unwrap();
        a.advance_to(1).unwrap();
        let pinned = a.pin_context().unwrap();
        assert!(std::ptr::eq(
            a.context_roots(),
            pinned.session.context_roots()
        ));
        assert_eq!(a.reply_context.root, ContextRoot::Authored(1));
        assert_eq!(b.reply_context.root, ContextRoot::Authored(0));
        assert!(b.current_turn.is_none());
    }

    #[test]
    fn envelope_tail_selects_its_compiled_snapshot_replacement_root() {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut builder = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("snapshot-root");
        for (index, messages) in [
            serde_json::json!([{"role": "user", "content": "old"}]),
            serde_json::json!([{"role": "user", "content": "replacement"}]),
            serde_json::json!([
                {"role": "user", "content": "replacement"},
                {"role": "user", "content": "tail"}
            ]),
        ]
        .into_iter()
        .enumerate()
        {
            conversation.turns.push(Turn {
                raw_messages: Some(
                    builder
                        .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                        .unwrap(),
                ),
                input_tokens: (index < 2).then_some(index as u64 + 1),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(builder.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let dataset = Arc::new(dataset);
        let mut session =
            ConversationSession::new(dataset.clone(), SessionId::from("snapshot-root")).unwrap();
        let independent =
            ConversationSession::new(dataset, SessionId::from("snapshot-root")).unwrap();
        assert!(std::ptr::eq(
            session.context_roots(),
            independent.context_roots()
        ));
        let programs = session.view.request_programs().unwrap();
        let first_request = programs.profile(0, 0).unwrap().clone();
        let first = first_request.lineage().unwrap();
        let replacement = programs.profile(0, 1).unwrap().lineage().unwrap();
        assert_ne!(first.root(), replacement.root());
        assert_eq!(replacement.first_turn(), 1);
        assert!(programs.profile(0, 2).unwrap().lineage().is_none());
        session.advance_to(0).unwrap();
        assert_eq!(session.reply_context.root, ContextRoot::Compiled(first));
        session.advance_to(1).unwrap();
        assert_eq!(
            session.reply_context.root,
            ContextRoot::Compiled(replacement)
        );
        for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
            assert!(!session.program_replies_match(&first_request, endpoint.as_ref(), phase));
        }
        session.advance_to(2).unwrap();
        assert_eq!(
            session.reply_context.root,
            ContextRoot::Compiled(replacement)
        );
        assert_eq!(
            session.pin_context().unwrap().session.reply_context.root,
            ContextRoot::Compiled(replacement)
        );
    }
}
