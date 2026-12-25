// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linear context rules compiled into shared prompt prefixes before dispatch.

use aiperf_core::segment_store::error::{SegmentError, SegmentResult};
use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem, SpliceKey};
use aiperf_core::segment_store::segment::SegmentStore;

use crate::dataset::model::ConversationContextMode;
use crate::dataset::runtime_dataset::request_programs::ContextLineage;

/// One dialect-compiled authored turn and its request-level static accounting.
/// Counts follow composition semantics, not token vectors on compiled wires.
pub struct CompiledTurn<'a> {
    /// Dialect-compiled message wires or patched wire templates, in authored order.
    pub wires: &'a [PromptItem],
    /// Whether this turn begins a fresh delta context window. Consumed only at
    /// this lowering boundary: it selects a new `ContextLineage` root for the
    /// window and is not propagated as a runtime flag.
    pub reset: bool,
    /// Composed static token total for this request, excluding live replies.
    pub tokens: u64,
    /// Static image total for this request, excluding live replies.
    pub images: u32,
}

/// Lower a conversation without storing a flattened history at each turn.
/// Reply keys are the authored turn ordinals within this conversation.
#[cfg(any(test, feature = "test-util"))]
pub fn lower_context(
    builder: &mut ProgramBuilder,
    store: &dyn SegmentStore,
    root: ProgramId,
    mode: ConversationContextMode,
    turns: &[CompiledTurn<'_>],
) -> SegmentResult<Vec<ProgramId>> {
    let mut compiler = ContextCompiler::new(builder, root, mode)?;
    turns
        .iter()
        .map(|turn| compiler.push(builder, store, turn))
        .collect()
}

/// Preparation cursor retaining only the previous snapshot and shared node ids.
/// Compilers may drop each formatter's temporary wire array immediately after push.
pub(crate) struct ContextCompiler {
    mode: ConversationContextMode,
    root: ProgramId,
    history: ProgramId,
    index: usize,
    previous_snapshot: Vec<PromptItem>,
    snapshot_nodes: Vec<ProgramId>,
    /// The current context window's lineage; assigned once when the window's
    /// root turn is pushed and shared by every continuation of the branch.
    lineage: ContextLineage,
}

impl ContextCompiler {
    pub(crate) fn new(
        builder: &ProgramBuilder,
        root: ProgramId,
        mode: ConversationContextMode,
    ) -> SegmentResult<Self> {
        let counts = builder.arena().node(root)?.counts;
        if counts.tokens != 0 || counts.images != 0 {
            return Err(SegmentError::Validation(
                "linear root accounting must be included in each request total".into(),
            ));
        }
        Ok(Self {
            mode,
            root,
            history: root,
            index: 0,
            previous_snapshot: Vec::new(),
            snapshot_nodes: Vec::new(),
            // The first successful push (index 0) assigns the request root.
            // This construction value is not a dispatched context lineage.
            lineage: ContextLineage::new(root, 0),
        })
    }

    /// The lineage assigned to the window of the most recently pushed turn.
    /// Read only after a successful `push`; discard the compiler after an error.
    pub(crate) fn lineage(&self) -> ContextLineage {
        self.lineage
    }

    pub(crate) fn push(
        &mut self,
        builder: &mut ProgramBuilder,
        store: &dyn SegmentStore,
        turn: &CompiledTurn<'_>,
    ) -> SegmentResult<ProgramId> {
        let is_delta = matches!(
            self.mode,
            ConversationContextMode::DeltasWithoutResponses
                | ConversationContextMode::DeltasWithResponses
        );
        let mut history = if turn.reset && is_delta {
            self.root
        } else {
            self.history
        };
        let mut starts_window = self.index == 0 || (turn.reset && is_delta);
        let wire_program = match self.mode {
            ConversationContextMode::DeltasWithoutResponses
            | ConversationContextMode::DeltasWithResponses => {
                if self.index != 0
                    && !turn.reset
                    && self.mode == ConversationContextMode::DeltasWithoutResponses
                {
                    history = append_reply(builder, store, history, self.index - 1)?;
                }
                append_wires(builder, store, history, turn.wires)?
            }
            ConversationContextMode::MessageArrayWithoutResponses => {
                if !extends(store, &self.previous_snapshot, turn.wires)? {
                    return Err(SegmentError::Validation(format!(
                        "turn {} is not a prefix-extending message-array snapshot",
                        self.index
                    )));
                }
                if self.index != 0 {
                    history = append_reply(builder, store, history, self.index - 1)?;
                }
                append_wires(
                    builder,
                    store,
                    history,
                    &turn.wires[self.previous_snapshot.len()..],
                )?
            }
            ConversationContextMode::MessageArrayWithResponses => {
                // Shortening and divergence reuse only the exact matching prefix.
                let mut common = 0;
                while common < self.previous_snapshot.len().min(turn.wires.len())
                    && same_wire(store, &self.previous_snapshot[common], &turn.wires[common])?
                {
                    common += 1;
                }
                // A snapshot that does not extend the previous one replaces the
                // window's tail: the compiled program no longer contains the
                // prior window's content, so it must not keep its lineage.
                starts_window = starts_window || common < self.previous_snapshot.len();
                self.snapshot_nodes.truncate(common);
                let mut prefix = self.snapshot_nodes.last().copied().unwrap_or(self.root);
                for wire in &turn.wires[common..] {
                    prefix = builder.node(Some(prefix), std::slice::from_ref(wire), 0, 0, store)?;
                    self.snapshot_nodes.push(prefix);
                }
                prefix
            }
        };
        // Counts belong to the request leaf and can decrease after replacement.
        let request = builder.node(Some(wire_program), &[], turn.tokens, turn.images, store)?;
        if starts_window {
            // A branch/replacement window roots its lineage in its own compiled
            // request identity; its reply splice namespace starts here, so no
            // earlier replies are addressable through the new root.
            self.lineage = ContextLineage::new(request, self.index);
        }
        self.history = wire_program;
        if !is_delta {
            self.previous_snapshot.clear();
            self.previous_snapshot.extend_from_slice(turn.wires);
        }
        self.index += 1;
        Ok(request)
    }
}

fn append_wires(
    builder: &mut ProgramBuilder,
    store: &dyn SegmentStore,
    mut prefix: ProgramId,
    wires: &[PromptItem],
) -> SegmentResult<ProgramId> {
    for wire in wires {
        prefix = builder.node(Some(prefix), std::slice::from_ref(wire), 0, 0, store)?;
    }
    Ok(prefix)
}

fn append_reply(
    builder: &mut ProgramBuilder,
    store: &dyn SegmentStore,
    prefix: ProgramId,
    index: usize,
) -> SegmentResult<ProgramId> {
    let key = u32::try_from(index)
        .map_err(|_| SegmentError::Validation("too many linear reply slots".into()))?;
    if key >= crate::dataset::program_bindings::SOURCE_ORDINAL_LIMIT {
        return Err(SegmentError::Validation(
            "too many linear reply slots".into(),
        ));
    }
    builder.node(
        Some(prefix),
        &[PromptItem::Splice(SpliceKey(key))],
        0,
        0,
        store,
    )
}

fn extends(
    store: &dyn SegmentStore,
    previous: &[PromptItem],
    current: &[PromptItem],
) -> SegmentResult<bool> {
    if previous.len() > current.len() {
        return Ok(false);
    }
    for (left, right) in previous.iter().zip(current) {
        if !same_wire(store, left, right)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn same_wire(
    store: &dyn SegmentStore,
    left: &PromptItem,
    right: &PromptItem,
) -> SegmentResult<bool> {
    match (left, right) {
        (PromptItem::Seg(left), PromptItem::Seg(right))
        | (PromptItem::TokenIds(left), PromptItem::TokenIds(right)) => {
            Ok(left.bytes(store)? == right.bytes(store)?)
        }
        (
            PromptItem::Patched {
                wire: left,
                holes: left_holes,
                from: left_source,
            },
            PromptItem::Patched {
                wire: right,
                holes: right_holes,
                from: right_source,
            },
        ) => Ok(left_source == right_source
            && left_holes == right_holes
            && left.bytes(store)? == right.bytes(store)?),
        (PromptItem::Splice(left), PromptItem::Splice(right)) => Ok(left == right),
        _ => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use aiperf_core::segment_store::program::emission::ProgramEmission;
    use aiperf_core::segment_store::program::{ByteView, Hole, PromptCounts, SpliceSource};
    use bytes::Bytes;

    struct Replies(Vec<Vec<Bytes>>);
    impl SpliceSource for Replies {
        fn wires(&self, key: SpliceKey) -> &[Bytes] {
            &self.0[key.0 as usize]
        }
        fn counts(&self, _: SpliceKey) -> PromptCounts {
            PromptCounts {
                tokens: 7,
                images: 1,
                ..PromptCounts::default()
            }
        }
        fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
            &[]
        }
    }

    #[test]
    fn all_context_modes_compile_reply_order_and_static_totals() {
        let mut store = LayeredSegmentBuilder::new();
        let a = store
            .intern_raw(Bytes::from_static(br#"{"content":"a"}"#))
            .unwrap();
        let b = store
            .intern_raw(Bytes::from_static(br#"{"content":"b"}"#))
            .unwrap();
        let a = ByteView::new(&store, a).unwrap();
        let b = ByteView::new(&store, b).unwrap();
        let replies = Replies(vec![vec![Bytes::from_static(br#"{"content":"r"}"#)]]);
        for mode in [
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            let first = [PromptItem::Seg(a)];
            let second = if matches!(
                mode,
                ConversationContextMode::MessageArrayWithResponses
                    | ConversationContextMode::MessageArrayWithoutResponses
            ) {
                vec![PromptItem::Seg(a), PromptItem::Seg(b)]
            } else {
                vec![PromptItem::Seg(b)]
            };
            let turns = [
                CompiledTurn {
                    wires: &first,
                    reset: false,
                    tokens: 10,
                    images: 0,
                },
                CompiledTurn {
                    wires: &second,
                    reset: false,
                    tokens: 20,
                    images: 0,
                },
            ];
            let mut builder = ProgramBuilder::new();
            let ids = lower_context(&mut builder, &store, ProgramId::EMPTY, mode, &turns).unwrap();
            let arena = builder.finish();
            let mut cursor = arena.cursor();
            let mut emission = ProgramEmission::new(&arena, ids[1], &store, &replies, &mut cursor);
            let has_reply = matches!(
                mode,
                ConversationContextMode::DeltasWithoutResponses
                    | ConversationContextMode::MessageArrayWithoutResponses
            );
            assert_eq!(
                emission.counts().unwrap().tokens,
                if has_reply { 27 } else { 20 }
            );
            assert_eq!(emission.counts().unwrap().images, u32::from(has_reply));
            let expected = if has_reply {
                br#"[{"content":"a"},{"content":"r"},{"content":"b"}]"#.as_slice()
            } else {
                br#"[{"content":"a"},{"content":"b"}]"#.as_slice()
            };
            assert_eq!(emission.materialize().unwrap().as_ref(), expected);
            assert_eq!(arena.item_count(), if has_reply { 3 } else { 2 });
        }
    }

    #[test]
    fn resets_drop_prior_replies_and_allow_decreasing_static_counts() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = store.intern_raw(Bytes::from_static(b"{}")).unwrap();
        let wires = [PromptItem::Seg(ByteView::new(&store, handle).unwrap())];
        let turns = [
            CompiledTurn {
                wires: &wires,
                reset: false,
                tokens: 100,
                images: 4,
            },
            CompiledTurn {
                wires: &wires,
                reset: true,
                tokens: 2,
                images: 0,
            },
        ];
        let mut builder = ProgramBuilder::new();
        let ids = lower_context(
            &mut builder,
            &store,
            ProgramId::EMPTY,
            ConversationContextMode::DeltasWithoutResponses,
            &turns,
        )
        .unwrap();
        let arena = builder.finish();
        let mut cursor = arena.cursor();
        let replies = Replies(vec![]);
        let mut emission = ProgramEmission::new(&arena, ids[1], &store, &replies, &mut cursor);
        assert_eq!(emission.counts().unwrap().tokens, 2);
        assert_eq!(emission.counts().unwrap().images, 0);
        assert_eq!(emission.materialize().unwrap().as_ref(), b"[{}]");
    }

    #[test]
    fn window_roots_assign_lineage_once_and_continuations_share_it() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = store.intern_raw(Bytes::from_static(b"{}")).unwrap();
        let wires = [PromptItem::Seg(ByteView::new(&store, handle).unwrap())];
        let mut builder = ProgramBuilder::new();
        let mut compiler = ContextCompiler::new(
            &builder,
            ProgramId::EMPTY,
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        let push = |compiler: &mut ContextCompiler, builder: &mut ProgramBuilder, reset: bool| {
            let id = compiler
                .push(
                    builder,
                    &store,
                    &CompiledTurn {
                        wires: &wires,
                        reset,
                        tokens: 1,
                        images: 0,
                    },
                )
                .unwrap();
            (id, compiler.lineage())
        };
        let (first_id, first) = push(&mut compiler, &mut builder, false);
        assert_eq!(first, ContextLineage::new(first_id, 0));
        let (branch_id, branch) = push(&mut compiler, &mut builder, true);
        assert_eq!(branch, ContextLineage::new(branch_id, 1));
        // Structurally identical windows may hash-cons to the same root
        // ProgramId; the namespace still differs by first_turn.
        assert_eq!(branch_id, first_id);
        assert_ne!(branch, first);
        let (_, shared) = push(&mut compiler, &mut builder, false);
        assert_eq!(shared, branch);
    }

    #[test]
    fn divergent_snapshot_replacement_selects_new_lineage_root() {
        let mut store = LayeredSegmentBuilder::new();
        let mut intern = |content: &[u8]| {
            let handle = store.intern_raw(Bytes::from(content.to_vec())).unwrap();
            ByteView::new(&store, handle).unwrap()
        };
        let a = intern(br#"{"content":"a"}"#);
        let b = intern(br#"{"content":"b"}"#);
        let x = intern(br#"{"content":"x"}"#);
        let y = intern(br#"{"content":"y"}"#);
        let mut builder = ProgramBuilder::new();
        let mut compiler = ContextCompiler::new(
            &builder,
            ProgramId::EMPTY,
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let mut push = |compiler: &mut ContextCompiler, wires: &[PromptItem]| {
            let id = compiler
                .push(
                    &mut builder,
                    &store,
                    &CompiledTurn {
                        wires,
                        reset: false,
                        tokens: 1,
                        images: 0,
                    },
                )
                .unwrap();
            (id, compiler.lineage())
        };
        let (first_id, first) = push(&mut compiler, &[PromptItem::Seg(a)]);
        let (_, extended) = push(&mut compiler, &[PromptItem::Seg(a), PromptItem::Seg(b)]);
        // Prefix-extending snapshots stay in the window.
        assert_eq!(extended, first);
        assert_eq!(first, ContextLineage::new(first_id, 0));
        let (replaced_id, replaced) = push(&mut compiler, &[PromptItem::Seg(x)]);
        // A non-extending snapshot replaces the tail: new root, new namespace.
        assert_eq!(replaced, ContextLineage::new(replaced_id, 2));
        assert_ne!(replaced.root(), first.root());
        let (_, shared) = push(&mut compiler, &[PromptItem::Seg(x), PromptItem::Seg(y)]);
        assert_eq!(shared, replaced);
        // MessageArrayWithoutResponses keeps shared lineage on continuation and
        // retains its existing dispatch error on non-extending snapshots.
        let mut builder = ProgramBuilder::new();
        let mut compiler = ContextCompiler::new(
            &builder,
            ProgramId::EMPTY,
            ConversationContextMode::MessageArrayWithoutResponses,
        )
        .unwrap();
        let mut push = |compiler: &mut ContextCompiler, wires: &[PromptItem]| {
            compiler
                .push(
                    &mut builder,
                    &store,
                    &CompiledTurn {
                        wires,
                        reset: false,
                        tokens: 1,
                        images: 0,
                    },
                )
                .map(|id| (id, compiler.lineage()))
        };
        let (_, first) = push(&mut compiler, &[PromptItem::Seg(a)]).unwrap();
        let (_, extended) = push(&mut compiler, &[PromptItem::Seg(a), PromptItem::Seg(b)]).unwrap();
        assert_eq!(extended, first);
        assert_eq!(extended.first_turn(), 0);
        assert!(push(&mut compiler, &[PromptItem::Seg(x)]).is_err());
    }

    #[test]
    fn delta_context_keeps_patched_templates_and_reply_sources_distinct() {
        struct Sources {
            replies: [Bytes; 1],
            ids: [Bytes; 1],
        }
        impl SpliceSource for Sources {
            fn wires(&self, key: SpliceKey) -> &[Bytes] {
                if key.0 == 0 { &self.replies } else { &[] }
            }
            fn counts(&self, key: SpliceKey) -> PromptCounts {
                PromptCounts {
                    tokens: if key.0 == 0 { 7 } else { 0 },
                    ..PromptCounts::default()
                }
            }
            fn hole_values(&self, key: SpliceKey) -> &[Bytes] {
                if key.0 == 1 { &self.ids } else { &[] }
            }
        }
        let mut store = LayeredSegmentBuilder::new();
        let first = store
            .intern_raw(Bytes::from_static(br#"{"id":"first"}"#))
            .unwrap();
        let result = store
            .intern_raw(Bytes::from_static(br#"{"id":"old"}"#))
            .unwrap();
        let first = [PromptItem::Seg(ByteView::new(&store, first).unwrap())];
        let result = [PromptItem::Patched {
            wire: ByteView::new(&store, result).unwrap(),
            holes: vec![Hole {
                range: 7..10,
                value: 0,
            }]
            .into_boxed_slice(),
            from: SpliceKey(1),
        }];
        let mut builder = ProgramBuilder::new();
        let ids = lower_context(
            &mut builder,
            &store,
            ProgramId::EMPTY,
            ConversationContextMode::DeltasWithoutResponses,
            &[
                CompiledTurn {
                    wires: &first,
                    reset: false,
                    tokens: 1,
                    images: 0,
                },
                CompiledTurn {
                    wires: &result,
                    reset: false,
                    tokens: 4,
                    images: 0,
                },
            ],
        )
        .unwrap();
        let arena = builder.finish();
        let source = Sources {
            replies: [Bytes::from_static(br#"{"id":"reply"}"#)],
            ids: [Bytes::from_static(b"new-long")],
        };
        let mut cursor = arena.cursor();
        let mut emission = ProgramEmission::new(&arena, ids[1], &store, &source, &mut cursor);
        assert_eq!(emission.counts().unwrap().tokens, 11);
        assert_eq!(
            emission.materialize().unwrap().as_ref(),
            br#"[{"id":"first"},{"id":"reply"},{"id":"new-long"}]"#
        );
        assert_eq!(arena.item_count(), 3);
    }

    #[test]
    fn snapshot_prefix_sharing_is_linear_and_divergence_is_checked() {
        let mut store = LayeredSegmentBuilder::new();
        let views: Vec<_> = (0..100)
            .map(|index| {
                let handle = store
                    .intern_raw(Bytes::from(format!("{{\"n\":{index}}}")))
                    .unwrap();
                PromptItem::Seg(ByteView::new(&store, handle).unwrap())
            })
            .collect();
        let turns: Vec<_> = (1..=100)
            .map(|len| CompiledTurn {
                wires: &views[..len],
                reset: false,
                tokens: len as u64,
                images: 0,
            })
            .collect();
        let mut builder = ProgramBuilder::new();
        lower_context(
            &mut builder,
            &store,
            ProgramId::EMPTY,
            ConversationContextMode::MessageArrayWithResponses,
            &turns,
        )
        .unwrap();
        assert_eq!(builder.arena().item_count(), 100);
        assert_eq!(builder.arena().len(), 200);
        let divergent = [
            CompiledTurn {
                wires: &views[..2],
                reset: false,
                tokens: 2,
                images: 0,
            },
            CompiledTurn {
                wires: &views[1..2],
                reset: false,
                tokens: 1,
                images: 0,
            },
        ];
        assert!(
            lower_context(
                &mut builder,
                &store,
                ProgramId::EMPTY,
                ConversationContextMode::MessageArrayWithoutResponses,
                &divergent
            )
            .is_err()
        );
    }
}
