// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bind recorded source windows without expanding or walking complete histories.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::registry::{MessageProgramPolicy, PreparedBodyCompilation};
use aiperf_core::endpoints::{PreparedEndpoint, PreparedRequest};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::segment_store::body_plan::{BodyPlan, FieldValue};
use aiperf_core::segment_store::program::{
    ProgramArena, ProgramBuilder, ProgramId, PromptItem, RequestPlan,
};
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};

use super::message_patches::wire::{CarrierSource, Compiler};
use super::request_programs::{CompileContext, ContextLineage, intern_message_wire};
use super::{Dataset, resolve_precompute_turn};
use crate::dataset::dataset_timing::{ArenaCounts, DatasetLoadTimingRecorder};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::ConversationContextMode;
use crate::dataset::program_bindings::{MessagePatchScope, MessageTextPatch};
use aiperf_core::segment_store::layered::FreezePhaseObserver;

#[derive(Clone, Copy)]
struct BoundNode {
    wire: ProgramId,
    profile: ProgramId,
    warmup: ProgramId,
    images: u32,
}

struct SourceBinding<'a> {
    arena: &'a ProgramArena,
    patches: &'a BTreeMap<ProgramId, MessageTextPatch>,
    endpoint: &'a dyn PreparedEndpoint,
    model: &'a str,
}

/// Reject authored message replacements before source compilation reaches an
/// internal envelope or independent-message invariant.
fn reject_authored_message_override(
    endpoint: &dyn PreparedEndpoint,
    turn: Option<&EndpointTurn>,
) -> Result<()> {
    let authored_field = if turn.is_some_and(|turn| {
        turn.extra_body
            .as_ref()
            .is_some_and(|extra| extra.contains_key("messages"))
    }) {
        Some("extra_body.messages")
    } else if endpoint
        .config()
        .as_raw()
        .extra
        .as_ref()
        .is_some_and(|extra| extra.contains_key("messages"))
    {
        Some("--extra-inputs messages")
    } else {
        None
    };
    if let Some(field) = authored_field {
        return Err(invalid(&format!(
            "recorded source programs do not support authored {field}: \
             the replacement prevents independent Chat message compilation"
        )));
    }
    Ok(())
}

impl Dataset {
    pub(super) fn compile_message_programs(
        &mut self,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
        binding: Option<&str>,
        context: &mut CompileContext,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<()> {
        let has_sources = self.conversations.iter().any(|conversation| {
            conversation
                .turns
                .iter()
                .any(|turn| turn.message_program.is_some() && turn.endpoint.as_deref() == binding)
        });
        if !has_sources {
            return Ok(());
        }
        if endpoint.message_program_policy() != Some(MessageProgramPolicy::Chat) {
            return Err(invalid(
                "recorded source programs require independently compiled Chat messages",
            ));
        }
        reject_authored_message_override(endpoint, None)?;
        let mut store = LayeredSegmentBuilder::over(Arc::clone(&self.segments))?;
        context.builder.new_layer(store.write_layer())?;
        let mut nodes = HashMap::from([(
            ProgramId::EMPTY,
            BoundNode {
                wire: ProgramId::EMPTY,
                profile: ProgramId::EMPTY,
                warmup: ProgramId::EMPTY,
                images: 0,
            },
        )]);
        let source_binding = SourceBinding {
            arena: &self.programs,
            patches: &self.message_bindings.patches,
            endpoint,
            model,
        };
        let mut patches = Compiler::default();
        for (position, conversation) in self.conversations.iter().enumerate() {
            let inherit_attrs =
                self.context_mode(conversation) == ConversationContextMode::DeltasWithResponses;
            let mut tools = None;
            let mut tool_tokens = 0_u64;
            let mut system = None;
            for (index, turn) in conversation.turns.iter().enumerate() {
                let Some(source) = turn.message_program else {
                    continue;
                };
                if conversation.dag.is_some() {
                    return Err(invalid(
                        "source message programs cannot use dataset DAG execution",
                    ));
                }
                let window = turn
                    .message_window
                    .ok_or_else(|| invalid("source message program has no logical window"))?;
                let first = window.first_turn;
                let mut resolved = resolve_precompute_turn(&store, turn, true)?;
                if let Some(authored) = resolved.raw_tools.as_ref() {
                    tools = Some(authored.clone());
                    tool_tokens = turn.tool_tokens;
                } else if !inherit_attrs {
                    tools = None;
                    tool_tokens = 0;
                }
                if let Some(authored) = resolved.raw_system.as_ref() {
                    system = Some(authored.clone());
                } else if !inherit_attrs {
                    system = None;
                }
                resolved.raw_tools = tools.clone();
                resolved.raw_system = system.clone();
                if turn.endpoint.as_deref() != binding {
                    continue;
                }
                reject_authored_message_override(endpoint, Some(&resolved))?;
                let node = translate(
                    source,
                    &source_binding,
                    &mut nodes,
                    &mut context.builder,
                    &mut store,
                    &mut patches,
                )?;
                let window_node = *nodes
                    .get(&window.root)
                    .ok_or_else(|| invalid("logical source window was not bound"))?;
                // Envelope construction consumes only this turn's parameters.
                // Its prompt is reserved; the translated root supplies all messages.
                resolved.raw_messages = Some(Vec::new());
                let turns = [resolved];
                let request = PreparedRequest::new(
                    model,
                    &turns,
                    None,
                    None,
                    CreditPhase::Profiling,
                    None,
                    None,
                    Some(conversation.session_id.as_str()),
                );
                let envelope = endpoint
                    .format_program_envelope(&request)?
                    .ok_or_else(|| invalid("source-program endpoint did not reserve its prompt"))?;
                let field = prompt_field(&envelope)?;
                let tokens = self
                    .programs
                    .node(source)?
                    .counts
                    .tokens
                    .checked_add(tool_tokens)
                    .ok_or_else(|| invalid("source-program token count overflow"))?;
                let counted =
                    context
                        .builder
                        .node(Some(node.wire), &[], tokens, node.images, &store)?;
                let prepared = context.request(
                    (
                        envelope,
                        counted,
                        field,
                        ContextLineage::new(window_node.wire, first),
                    ),
                    // Chat carries no message-array turn boundary.
                    None,
                    (endpoint, model),
                    turn,
                    &store,
                )?;
                context.set_source_authored(position, index, &prepared)?;
                let RequestPlan::Program { spec, .. } = prepared.plan else {
                    return Err(invalid("source request did not retain its prompt program"));
                };
                for (root, window, is_warmup) in [
                    (node.profile, window_node.profile, false),
                    (node.warmup, window_node.warmup, true),
                ] {
                    let program =
                        context
                            .builder
                            .node(Some(root), &[], tokens, node.images, &store)?;
                    let mut variant = prepared.clone();
                    variant.plan = RequestPlan::Program { program, spec };
                    variant.lineage = Some(ContextLineage::new(window, first));
                    if is_warmup {
                        context.warmup[position][index] = Some(variant);
                    } else {
                        context.profile[position][index] = Some(variant);
                    }
                }
            }
        }
        self.segments = {
            let start = timing.map(|timing| timing.mark());
            let observer = timing.map(|timing| timing.freeze_observer("validate_message_freeze"));
            let snapshot = store.freeze_with_programs_observed(
                &mut context.builder,
                observer
                    .as_ref()
                    .map(|observer| observer as &dyn FreezePhaseObserver),
            )?;
            if let (Some(timing), Some(start)) = (timing, start) {
                timing.record_with_arena("freeze_message", start, || ArenaCounts {
                    entries: snapshot.store.len() as u64,
                    program_nodes: snapshot.programs.len() as u64,
                });
            }
            snapshot.store
        };
        Ok(())
    }
}

// Bound speculative decoded values, not the existing prefix-ID traversal.
// One authored node may exceed the byte budget; it is decoded alone, exactly as
// the scalar path did. This is not an RSS or untrusted-input size guarantee.
const OWN_DECODE_BATCH_NODES: usize = 32;
const OWN_DECODE_BATCH_BYTES: usize = 8 * 1024 * 1024;
// Avoid a Rayon join for the common one/two-small-message delta.
const OWN_DECODE_PARALLEL_MIN_BYTES: usize = 64 * 1024;

fn own_decode_parallel(nodes: usize, encoded_bytes: usize) -> bool {
    nodes > 1 && encoded_bytes >= OWN_DECODE_PARALLEL_MIN_BYTES
}

type DecodedOwn = (Vec<serde_json::Value>, Option<usize>);

fn own_decode_bytes(
    source: ProgramId,
    arena: &ProgramArena,
    store: &dyn SegmentStore,
) -> Option<usize> {
    arena
        .own_items(source)
        .ok()?
        .iter()
        .try_fold(0_usize, |total, item| {
            let PromptItem::Transcript(handle) = item else {
                return None;
            };
            total.checked_add(store.bytes(store.view(*handle).ok()?).ok()?.len())
        })
}

fn next_own_decode_batch(
    pending: &mut std::iter::Peekable<impl Iterator<Item = ProgramId>>,
    arena: &ProgramArena,
    store: &dyn SegmentStore,
) -> (Vec<ProgramId>, usize) {
    let mut batch = Vec::new();
    let mut bytes = 0_usize;
    while let Some(&source) = pending.peek() {
        // A sizing failure is not published here: the original ordered decode
        // site still owns every diagnostic. Isolate unknown/oversized nodes.
        let own = own_decode_bytes(source, arena, store).unwrap_or(usize::MAX);
        if !batch.is_empty()
            && (batch.len() == OWN_DECODE_BATCH_NODES
                || own > OWN_DECODE_BATCH_BYTES.saturating_sub(bytes))
        {
            break;
        }
        pending.next();
        batch.push(source);
        bytes = bytes.saturating_add(own);
        if bytes >= OWN_DECODE_BATCH_BYTES {
            break;
        }
    }
    (batch, bytes)
}

fn decode_own(
    source: ProgramId,
    arena: &ProgramArena,
    store: &dyn SegmentStore,
    patch: Option<MessageTextPatch>,
) -> Result<DecodedOwn> {
    let mut target = None;
    let mut messages = Vec::new();
    for (index, item) in arena.own_items(source)?.iter().enumerate() {
        let PromptItem::Transcript(handle) = item else {
            return Err(invalid(
                "source-program fragment is not an authored transcript",
            ));
        };
        let mut own: Vec<serde_json::Value> =
            serde_json::from_slice(store.bytes(store.view(*handle)?)?)?;
        if let Some(patch) = patch.filter(|patch| patch.target.item as usize == index) {
            target = Some(
                messages
                    .len()
                    .checked_add(patch.target.message as usize)
                    .ok_or_else(|| invalid("message patch target ordinal overflow"))?,
            );
        }
        messages.append(&mut own);
    }
    Ok((messages, target))
}

fn decode_own_batch(
    batch: &[ProgramId],
    encoded_bytes: usize,
    binding: &SourceBinding<'_>,
    store: &dyn SegmentStore,
) -> Vec<Result<DecodedOwn>> {
    let decode = |&source: &ProgramId| {
        decode_own(
            source,
            binding.arena,
            store,
            binding.patches.get(&source).copied(),
        )
    };
    if !own_decode_parallel(batch.len(), encoded_bytes) {
        return batch.iter().map(decode).collect();
    }
    use rayon::prelude::*;
    // Indexed Vec<Result<_>>, deliberately NOT Result<Vec<_>>: the original
    // serial binding site publishes the first source/endpoint/patch error.
    batch.par_iter().map(decode).collect()
}

fn translate(
    source: ProgramId,
    binding: &SourceBinding<'_>,
    nodes: &mut HashMap<ProgramId, BoundNode>,
    builder: &mut ProgramBuilder,
    store: &mut LayeredSegmentBuilder,
    patches: &mut Compiler,
) -> Result<BoundNode> {
    let SourceBinding {
        arena,
        endpoint,
        model,
        ..
    } = *binding;
    let mut pending = Vec::new();
    let mut cursor = source;
    while !nodes.contains_key(&cursor) {
        pending.push(cursor);
        cursor = arena.node(cursor)?.prefix.unwrap_or(ProgramId::EMPTY);
    }
    let mut pending = pending.into_iter().rev().peekable();
    while pending.peek().is_some() {
        let (batch, encoded_bytes) = next_own_decode_batch(&mut pending, arena, store);
        let decoded = decode_own_batch(&batch, encoded_bytes, binding, store);
        for (source, decoded) in batch.into_iter().zip(decoded) {
            let source_node = arena.node(source)?;
            let parent_id = source_node.prefix.unwrap_or(ProgramId::EMPTY);
            let parent = *nodes
                .get(&parent_id)
                .ok_or_else(|| invalid("source-program prefix was not bound"))?;
            let patch = binding.patches.get(&source).copied();
            let (messages, target) = decoded?;
            let turns = [EndpointTurn {
                raw_messages: Some(messages),
                ..EndpointTurn::default()
            }];
            let request = PreparedRequest::new(
                model,
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            let compiled = endpoint.compile_body_program(&request)?;
            let own_images = compiled
                .image_count(endpoint)
                .ok_or_else(|| invalid("source-program image evidence is unavailable"))?;
            let PreparedBodyCompilation::Messages { wires, .. } = compiled else {
                return Err(invalid(
                    "source-program endpoint did not compile independent messages",
                ));
            };
            let views = wires
                .iter()
                .enumerate()
                .map(|(position, wire)| intern_message_wire(store, &[], position, wire))
                .collect::<Result<Vec<_>>>()?;
            let items = views
                .iter()
                .copied()
                .map(PromptItem::Seg)
                .collect::<Vec<_>>();
            let patched = if let Some(patch) = patch {
                let target =
                    target.ok_or_else(|| invalid("message patch target fragment is missing"))?;
                let messages = turns[0]
                    .raw_messages
                    .as_deref()
                    .ok_or_else(|| invalid("source message fragment is missing"))?;
                let carrier = patches.prepare(
                    patch,
                    CarrierSource {
                        messages,
                        wires: &wires,
                        views: &views,
                        target,
                    },
                    store,
                )?;
                let mut patched = items.clone();
                *patched
                    .get_mut(target)
                    .ok_or_else(|| invalid("message patch target wire is missing"))? = carrier;
                Some(patched)
            } else {
                None
            };
            let warmup_items = patched.as_deref().unwrap_or(&items);
            let profile_items = if patch.is_some_and(|patch| patch.scope == MessagePatchScope::All)
            {
                warmup_items
            } else {
                &items
            };
            let (wire, profile, warmup) =
                bind_variants(parent, &items, profile_items, warmup_items, builder, store)?;
            let images = parent
                .images
                .checked_add(own_images)
                .ok_or_else(|| invalid("source-program image count overflow"))?;
            nodes.insert(
                source,
                BoundNode {
                    wire,
                    profile,
                    warmup,
                    images,
                },
            );
        }
    }
    nodes
        .get(&source)
        .copied()
        .ok_or_else(|| invalid("source message program was not bound"))
}

fn bind_variants(
    parent: BoundNode,
    items: &[PromptItem],
    profile_items: &[PromptItem],
    warmup_items: &[PromptItem],
    builder: &mut ProgramBuilder,
    store: &dyn SegmentStore,
) -> Result<(ProgramId, ProgramId, ProgramId)> {
    let wire = builder.node(Some(parent.wire), items, 0, 0, store)?;
    // Identical arguments in the same immutable store binding must hash-cons to
    // the same node. Reuse that exact result before another full grammar scan.
    let profile = if parent.profile == parent.wire && profile_items == items {
        wire
    } else {
        builder.node(Some(parent.profile), profile_items, 0, 0, store)?
    };
    let warmup = if parent.warmup == parent.profile && warmup_items == profile_items {
        profile
    } else if parent.warmup == parent.wire && warmup_items == items {
        wire
    } else {
        builder.node(Some(parent.warmup), warmup_items, 0, 0, store)?
    };
    Ok((wire, profile, warmup))
}

fn prompt_field(envelope: &BodyPlan) -> Result<usize> {
    let BodyPlan::Fields(fields) = envelope else {
        return Err(invalid(
            "source-program envelope must contain ordered fields",
        ));
    };
    let mut slots = fields
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, (_, value))| matches!(value, FieldValue::Reserved));
    let field = slots
        .next()
        .map(|(field, _)| field)
        .ok_or_else(|| invalid("source-program envelope has no prompt slot"))?;
    if slots.next().is_some() {
        return Err(invalid("source-program envelope has multiple prompt slots"));
    }
    Ok(field)
}

fn invalid(message: &str) -> DatasetError {
    DatasetError::Validation(message.into())
}

#[cfg(test)]
mod variant_reuse_tests {
    use super::*;
    use aiperf_core::endpoints::ReadinessPolicy;
    use aiperf_core::endpoints::models::{EndpointResult, ExtractedPayload};
    use aiperf_core::model::exchange::endpoint_models::ParsedResponse;
    use aiperf_core::model::exchange::endpoint_models::RequestRecord;
    use aiperf_core::model::exchange::endpoint_models::ServerResponse;
    use aiperf_core::model::exchange::headers::HeaderList;
    use aiperf_core::segment_store::program::{Hole, SpliceKey};

    #[test]
    fn phase_node_reuse_is_exactly_the_three_call_hash_cons_result() {
        let mut content = LayeredSegmentBuilder::new();
        let first = content
            .intern_raw(br#"{"role":"user","content":"plain"}"#)
            .unwrap();
        let marked = content
            .intern_raw(br#"{"role":"user","content":"[warmup] plain"}"#)
            .unwrap();
        let scalar = content
            .intern_raw(br#"{"role":"user","content":"0000"}"#)
            .unwrap();
        let invalid = content.intern_raw(b"{invalid}").unwrap();
        let store = content.freeze().unwrap();
        let plain = PromptItem::Seg(store.view(first).unwrap());
        let marked = PromptItem::Seg(store.view(marked).unwrap());
        let scalar_view = store.view(scalar).unwrap();
        let offset = store
            .bytes(scalar_view)
            .unwrap()
            .windows(4)
            .position(|part| part == b"0000")
            .unwrap() as u32;
        let scalar = PromptItem::Patched {
            wire: scalar_view,
            holes: vec![Hole {
                range: offset..offset + 4,
                value: 0,
            }]
            .into_boxed_slice(),
            from: SpliceKey(7),
        };
        let mut base = ProgramBuilder::new();
        let a = base
            .node(None, std::slice::from_ref(&plain), 0, 0, &store)
            .unwrap();
        let b = base
            .node(None, std::slice::from_ref(&marked), 0, 0, &store)
            .unwrap();
        let items = [plain, marked, scalar];
        for wire_parent in [ProgramId::EMPTY, a, b] {
            for profile_parent in [ProgramId::EMPTY, a, b] {
                for warmup_parent in [ProgramId::EMPTY, a, b] {
                    for profile_item in &items {
                        for warmup_item in &items {
                            let parent = BoundNode {
                                wire: wire_parent,
                                profile: profile_parent,
                                warmup: warmup_parent,
                                images: 0,
                            };
                            let mut expected = base.clone();
                            let expected_ids = (
                                expected
                                    .node(Some(parent.wire), &items[..1], 0, 0, &store)
                                    .unwrap(),
                                expected
                                    .node(
                                        Some(parent.profile),
                                        std::slice::from_ref(profile_item),
                                        0,
                                        0,
                                        &store,
                                    )
                                    .unwrap(),
                                expected
                                    .node(
                                        Some(parent.warmup),
                                        std::slice::from_ref(warmup_item),
                                        0,
                                        0,
                                        &store,
                                    )
                                    .unwrap(),
                            );
                            let mut actual = base.clone();
                            let actual_ids = bind_variants(
                                parent,
                                &items[..1],
                                std::slice::from_ref(profile_item),
                                std::slice::from_ref(warmup_item),
                                &mut actual,
                                &store,
                            )
                            .unwrap();
                            assert_eq!(actual_ids, expected_ids);
                            assert_eq!(
                                actual.arena().ids().collect::<Vec<_>>(),
                                expected.arena().ids().collect::<Vec<_>>()
                            );
                            for id in actual.arena().ids() {
                                assert_eq!(
                                    actual.arena().own_items(id).unwrap(),
                                    expected.arena().own_items(id).unwrap()
                                );
                                assert_eq!(
                                    actual.arena().node(id).unwrap().counts,
                                    expected.arena().node(id).unwrap().counts
                                );
                            }
                            actual.arena().validate(&store).unwrap();
                        }
                    }
                }
            }
        }
        let bad = [PromptItem::Seg(store.view(invalid).unwrap())];
        let parent = BoundNode {
            wire: a,
            profile: a,
            warmup: a,
            images: 0,
        };
        let mut expected = base.clone();
        let old_error = expected
            .node(Some(a), &bad, 0, 0, &store)
            .unwrap_err()
            .to_string();
        let mut actual = base;
        let before = actual.arena().len();
        let new_error = bind_variants(parent, &bad, &bad, &bad, &mut actual, &store)
            .unwrap_err()
            .to_string();
        assert_eq!(new_error, old_error);
        assert_eq!(actual.arena().len(), before);
    }
    fn translate_scalar_reference(
        source: ProgramId,
        binding: &SourceBinding<'_>,
        nodes: &mut HashMap<ProgramId, BoundNode>,
        builder: &mut ProgramBuilder,
        store: &mut LayeredSegmentBuilder,
        patches: &mut Compiler,
    ) -> Result<BoundNode> {
        let SourceBinding {
            arena,
            endpoint,
            model,
            ..
        } = *binding;
        let mut pending = Vec::new();
        let mut cursor = source;
        while !nodes.contains_key(&cursor) {
            pending.push(cursor);
            cursor = arena.node(cursor)?.prefix.unwrap_or(ProgramId::EMPTY);
        }
        for source in pending.into_iter().rev() {
            let source_node = arena.node(source)?;
            let parent_id = source_node.prefix.unwrap_or(ProgramId::EMPTY);
            let parent = *nodes
                .get(&parent_id)
                .ok_or_else(|| invalid("source-program prefix was not bound"))?;
            let patch = binding.patches.get(&source).copied();
            let mut target = None;
            let mut messages = Vec::new();
            for (index, item) in arena.own_items(source)?.iter().enumerate() {
                let PromptItem::Transcript(handle) = item else {
                    return Err(invalid(
                        "source-program fragment is not an authored transcript",
                    ));
                };
                let mut own: Vec<serde_json::Value> =
                    serde_json::from_slice(store.bytes(store.view(*handle)?)?)?;
                if let Some(patch) = patch.filter(|patch| patch.target.item as usize == index) {
                    target = Some(
                        messages
                            .len()
                            .checked_add(patch.target.message as usize)
                            .ok_or_else(|| invalid("message patch target ordinal overflow"))?,
                    );
                }
                messages.append(&mut own);
            }
            let turns = [EndpointTurn {
                raw_messages: Some(messages),
                ..EndpointTurn::default()
            }];
            let request = PreparedRequest::new(
                model,
                &turns,
                None,
                None,
                CreditPhase::Profiling,
                None,
                None,
                None,
            );
            let compiled = endpoint.compile_body_program(&request)?;
            let own_images = compiled
                .image_count(endpoint)
                .ok_or_else(|| invalid("source-program image evidence is unavailable"))?;
            let PreparedBodyCompilation::Messages { wires, .. } = compiled else {
                return Err(invalid(
                    "source-program endpoint did not compile independent messages",
                ));
            };
            let views = wires
                .iter()
                .enumerate()
                .map(|(position, wire)| intern_message_wire(store, &[], position, wire))
                .collect::<Result<Vec<_>>>()?;
            let items = views
                .iter()
                .copied()
                .map(PromptItem::Seg)
                .collect::<Vec<_>>();
            let patched = if let Some(patch) = patch {
                let target =
                    target.ok_or_else(|| invalid("message patch target fragment is missing"))?;
                let messages = turns[0]
                    .raw_messages
                    .as_deref()
                    .ok_or_else(|| invalid("source message fragment is missing"))?;
                let carrier = patches.prepare(
                    patch,
                    CarrierSource {
                        messages,
                        wires: &wires,
                        views: &views,
                        target,
                    },
                    store,
                )?;
                let mut patched = items.clone();
                *patched
                    .get_mut(target)
                    .ok_or_else(|| invalid("message patch target wire is missing"))? = carrier;
                Some(patched)
            } else {
                None
            };
            let warmup_items = patched.as_deref().unwrap_or(&items);
            let profile_items = if patch.is_some_and(|patch| patch.scope == MessagePatchScope::All)
            {
                warmup_items
            } else {
                &items
            };
            let (wire, profile, warmup) =
                bind_variants(parent, &items, profile_items, warmup_items, builder, store)?;
            let images = parent
                .images
                .checked_add(own_images)
                .ok_or_else(|| invalid("source-program image count overflow"))?;
            nodes.insert(
                source,
                BoundNode {
                    wire,
                    profile,
                    warmup,
                    images,
                },
            );
        }
        nodes
            .get(&source)
            .copied()
            .ok_or_else(|| invalid("source message program was not bound"))
    }

    // The scalar reference keeps its own node-by-node translation loop instead
    // of the batch helpers it checks, so the comparison is not the code under
    // test against itself.

    struct SourceFixture {
        store: Arc<dyn SegmentStore>,
        arena: Arc<ProgramArena>,
        roots: Vec<ProgramId>,
        patches: BTreeMap<ProgramId, MessageTextPatch>,
    }

    fn source_fixture(fragments: &[(bool, &[u8])], patched: bool) -> SourceFixture {
        use crate::dataset::program_bindings::{MessageTextTarget, TextEdge};
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut roots = Vec::new();
        for &(transcript, bytes) in fragments {
            let handle = store.intern_raw(bytes).unwrap();
            let item = if transcript {
                PromptItem::Transcript(handle)
            } else {
                PromptItem::Seg(store.view(handle).unwrap())
            };
            roots.push(
                programs
                    .node(roots.last().copied(), &[item], 1, 0, &store)
                    .unwrap(),
            );
        }
        let mut patches = BTreeMap::new();
        if patched {
            let before = store.intern_raw(br#""[warmup]\n\n""#).unwrap();
            patches.insert(
                roots[1],
                MessageTextPatch {
                    target: MessageTextTarget {
                        node: roots[1],
                        item: 0,
                        message: 0,
                    },
                    edge: TextEdge::Prefix,
                    before: Some(before),
                    after: None,
                    value: None,
                    scope: MessagePatchScope::WarmupOnly,
                },
            );
        }
        let published = store.freeze_with_programs(&mut programs).unwrap();
        SourceFixture {
            store: published.store,
            arena: published.programs,
            roots,
            patches,
        }
    }

    fn prepared_chat() -> Box<dyn PreparedEndpoint> {
        aiperf_core::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
                aiperf_core::endpoints::RawEndpointConfig::default(),
            )
            .unwrap()
    }

    type TranslateFn = fn(
        ProgramId,
        &SourceBinding<'_>,
        &mut HashMap<ProgramId, BoundNode>,
        &mut ProgramBuilder,
        &mut LayeredSegmentBuilder,
        &mut Compiler,
    ) -> Result<BoundNode>;

    #[derive(Debug, PartialEq)]
    struct TranslationProof {
        roots: Vec<(ProgramId, ProgramId, ProgramId, u32)>,
        nodes: Vec<(ProgramId, String, Vec<Vec<u8>>)>,
    }

    fn translated(fixture: &SourceFixture, translate_fn: TranslateFn) -> TranslationProof {
        let endpoint = prepared_chat();
        let binding = SourceBinding {
            arena: &fixture.arena,
            patches: &fixture.patches,
            endpoint: endpoint.as_ref(),
            model: "model",
        };
        let mut store = LayeredSegmentBuilder::over(Arc::clone(&fixture.store)).unwrap();
        let mut builder = ProgramBuilder::over(
            Arc::clone(&fixture.arena),
            fixture.store.snapshot_layout().next_layer,
        )
        .unwrap();
        let mut memo = HashMap::from([(
            ProgramId::EMPTY,
            BoundNode {
                wire: ProgramId::EMPTY,
                profile: ProgramId::EMPTY,
                warmup: ProgramId::EMPTY,
                images: 0,
            },
        )]);
        let mut patches = Compiler::default();
        let last = *fixture.roots.last().unwrap();
        let mut roots = Vec::new();
        // Compile the long unseen prefix once, then revisit shared prefixes and
        // the same consumer. No existing BoundNode may be re-created.
        for source in [last, fixture.roots[1], last] {
            let before = memo.len();
            let root = translate_fn(
                source,
                &binding,
                &mut memo,
                &mut builder,
                &mut store,
                &mut patches,
            )
            .unwrap();
            if before > 1 {
                assert_eq!(memo.len(), before);
            }
            roots.push((root.wire, root.profile, root.warmup, root.images));
        }
        let published = store.freeze_with_programs(&mut builder).unwrap();
        published
            .programs
            .validate(published.store.as_ref())
            .unwrap();
        let nodes = published
            .programs
            .ids()
            .map(|id| {
                let items = published.programs.own_items(id).unwrap();
                let bytes = items
                    .iter()
                    .map(|item| match item {
                        PromptItem::Transcript(handle) => published
                            .store
                            .bytes(published.store.view(*handle).unwrap())
                            .unwrap()
                            .to_vec(),
                        PromptItem::Seg(view) | PromptItem::Patched { wire: view, .. } => {
                            published.store.bytes(*view).unwrap().to_vec()
                        }
                        other => panic!("unexpected fixture item {other:?}"),
                    })
                    .collect();
                (
                    id,
                    format!(
                        "{:?} {:?}",
                        published.programs.node(id).unwrap().counts,
                        items
                    ),
                    bytes,
                )
            })
            .collect();
        TranslationProof { roots, nodes }
    }

    #[test]
    fn bounded_own_decode_preserves_scalar_ids_wires_phase_patches_and_shared_memo() {
        let messages = (0..(OWN_DECODE_BATCH_NODES * 2 + 3))
            .map(|index| {
                serde_json::to_vec(&serde_json::json!([
                    {"role":"user","content":format!("turn {index}: Unicode λ, escaped \\\" text")}
                ]))
                .unwrap()
            })
            .collect::<Vec<_>>();
        let fragments = messages
            .iter()
            .map(|bytes| (true, bytes.as_slice()))
            .collect::<Vec<_>>();
        let fixture = source_fixture(&fragments, true);
        let scalar = translated(&fixture, translate_scalar_reference);
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            assert_eq!(pool.install(|| translated(&fixture, translate)), scalar);
        }
    }

    #[derive(Debug)]
    struct RejectEndpoint {
        inner: Box<dyn PreparedEndpoint>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl PreparedEndpoint for RejectEndpoint {
        fn config(&self) -> &aiperf_core::endpoints::EffectiveEndpointConfig {
            self.inner.config()
        }
        fn format_payload(
            &self,
            request: &PreparedRequest<'_>,
        ) -> std::result::Result<BodyPlan, aiperf_core::endpoints::models::EndpointError> {
            self.inner.format_payload(request)
        }
        fn headers(&self) -> &HeaderList {
            self.inner.headers()
        }

        fn readiness_policy(&self, model: &str) -> EndpointResult<ReadinessPolicy> {
            self.inner.readiness_policy(model)
        }

        fn parse_response(
            &self,
            response: &ServerResponse,
        ) -> EndpointResult<Option<ParsedResponse>> {
            self.inner.parse_response(response)
        }

        fn extract_payload_inputs(&self, body: &serde_json::Value) -> ExtractedPayload {
            self.inner.extract_payload_inputs(body)
        }

        fn build_assistant_turn(
            &self,
            record: &RequestRecord,
        ) -> EndpointResult<Option<EndpointTurn>> {
            self.inner.build_assistant_turn(record)
        }

        fn captures_assistant_turn(&self) -> bool {
            self.inner.captures_assistant_turn()
        }

        fn compile_body_program(
            &self,
            _request: &PreparedRequest<'_>,
        ) -> std::result::Result<
            PreparedBodyCompilation,
            aiperf_core::endpoints::models::EndpointError,
        > {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Err(
                aiperf_core::endpoints::models::EndpointError::InvalidRequest(
                    "endpoint sentinel".into(),
                ),
            )
        }
    }

    fn translation_error(
        fixture: &SourceFixture,
        unknown_source: bool,
        translate_fn: TranslateFn,
    ) -> (String, usize) {
        let endpoint = RejectEndpoint {
            inner: prepared_chat(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let binding = SourceBinding {
            arena: &fixture.arena,
            patches: &fixture.patches,
            endpoint: &endpoint,
            model: "model",
        };
        let mut store = LayeredSegmentBuilder::over(Arc::clone(&fixture.store)).unwrap();
        let mut builder = ProgramBuilder::over(
            Arc::clone(&fixture.arena),
            fixture.store.snapshot_layout().next_layer,
        )
        .unwrap();
        let mut memo = HashMap::from([(
            ProgramId::EMPTY,
            BoundNode {
                wire: ProgramId::EMPTY,
                profile: ProgramId::EMPTY,
                warmup: ProgramId::EMPTY,
                images: 0,
            },
        )]);
        let source = if unknown_source {
            serde_json::from_value(serde_json::json!(123456789_u64)).unwrap()
        } else {
            *fixture.roots.last().unwrap()
        };
        let error = translate_fn(
            source,
            &binding,
            &mut memo,
            &mut builder,
            &mut store,
            &mut Compiler::default(),
        )
        .err()
        .expect("fixture must fail")
        .to_string();
        (
            error,
            endpoint.calls.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    #[test]
    fn bounded_own_decode_preserves_source_prefix_json_and_endpoint_error_precedence() {
        let valid = br#"[{"role":"user","content":"ok"}]"#.as_slice();
        let malformed = b"{invalid".as_slice();
        let wrong_item = br#"{"role":"user","content":"not a transcript"}"#.as_slice();
        let large_valid = serde_json::to_vec(&serde_json::json!([
            {"role":"user","content":"x".repeat(OWN_DECODE_PARALLEL_MIN_BYTES)}
        ]))
        .unwrap();
        let large_malformed = format!("{}{{invalid", " ".repeat(OWN_DECODE_PARALLEL_MIN_BYTES));
        for (valid, malformed, expect_parallel) in [
            (valid, malformed, false),
            (large_valid.as_slice(), large_malformed.as_bytes(), true),
        ] {
            for (fragments, unknown_source, expected_calls, needle) in [
                (
                    vec![(true, valid), (true, malformed)],
                    false,
                    1,
                    "endpoint sentinel",
                ),
                (
                    vec![(true, malformed), (true, valid)],
                    false,
                    0,
                    "dataset JSON error",
                ),
                (
                    vec![(false, wrong_item), (true, malformed)],
                    false,
                    0,
                    "source-program fragment is not an authored transcript",
                ),
                (vec![(true, malformed), (true, valid)], true, 0, "program"),
            ] {
                let fixture = source_fixture(&fragments, false);
                if !unknown_source && fragments.iter().all(|(transcript, _)| *transcript) {
                    let mut pending = fixture.roots.iter().copied().peekable();
                    let (batch, encoded_bytes) =
                        next_own_decode_batch(&mut pending, &fixture.arena, fixture.store.as_ref());
                    assert_eq!(
                        own_decode_parallel(batch.len(), encoded_bytes),
                        expect_parallel
                    );
                }
                let scalar =
                    translation_error(&fixture, unknown_source, translate_scalar_reference);
                assert_eq!(scalar.1, expected_calls);
                assert!(scalar.0.contains(needle), "{scalar:?}");
                for workers in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(workers)
                        .build()
                        .unwrap();
                    assert_eq!(
                        pool.install(|| translation_error(&fixture, unknown_source, translate)),
                        scalar,
                    );
                }
            }
        }
    }

    #[test]
    fn bounded_own_decode_batches_enforce_both_limits_and_isolate_oversized_nodes() {
        let small = br#"[{"role":"user","content":"small"}]"#.as_slice();
        let oversized = vec![b' '; OWN_DECODE_BATCH_BYTES + 1];
        let medium = vec![b' '; OWN_DECODE_BATCH_BYTES / 2 + 1];
        let mut fragments = vec![(true, small); OWN_DECODE_BATCH_NODES + 1];
        fragments.push((true, oversized.as_slice()));
        fragments.push((true, small));
        fragments.extend([(true, medium.as_slice()); 2]);
        let fixture = source_fixture(&fragments, false);
        let mut remaining = fixture.roots.iter().copied().peekable();
        let mut batches = Vec::new();
        while remaining.peek().is_some() {
            let (batch, encoded_bytes) =
                next_own_decode_batch(&mut remaining, &fixture.arena, fixture.store.as_ref());
            assert!(!batch.is_empty() && batch.len() <= OWN_DECODE_BATCH_NODES);
            let bytes = batch
                .iter()
                .map(|&source| {
                    own_decode_bytes(source, &fixture.arena, fixture.store.as_ref()).unwrap()
                })
                .sum::<usize>();
            assert_eq!(encoded_bytes, bytes);
            assert!(bytes <= OWN_DECODE_BATCH_BYTES || batch.len() == 1);
            batches.push(batch);
        }
        assert_eq!(
            batches.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![OWN_DECODE_BATCH_NODES, 1, 1, 2, 1]
        );
        assert_eq!(
            batches.into_iter().flatten().collect::<Vec<_>>(),
            fixture.roots
        );
    }

    #[test]
    fn bounded_own_decode_requires_multi_node_encoded_work_before_parallelizing() {
        assert!(!own_decode_parallel(0, OWN_DECODE_PARALLEL_MIN_BYTES));
        assert!(!own_decode_parallel(1, OWN_DECODE_BATCH_BYTES + 1));
        assert!(!own_decode_parallel(2, OWN_DECODE_PARALLEL_MIN_BYTES - 1));
        assert!(own_decode_parallel(2, OWN_DECODE_PARALLEL_MIN_BYTES));
        let tiny = br#"[{"role":"user","content":"tiny"}]"#.to_vec();
        let large = serde_json::to_vec(&serde_json::json!([
            {"role":"user","content":"x".repeat(OWN_DECODE_PARALLEL_MIN_BYTES / 2)}
        ]))
        .unwrap();
        for (bytes, expect_parallel) in [(tiny, false), (large, true)] {
            let fixture = source_fixture(&[(true, bytes.as_slice()); 2], true);
            let mut pending = fixture.roots.iter().copied().peekable();
            let (batch, encoded_bytes) =
                next_own_decode_batch(&mut pending, &fixture.arena, fixture.store.as_ref());
            assert!(pending.next().is_none());
            assert_eq!(batch.len(), 2);
            assert_eq!(encoded_bytes, bytes.len() * 2);
            assert_eq!(
                own_decode_parallel(batch.len(), encoded_bytes),
                expect_parallel
            );
            let scalar = translated(&fixture, translate_scalar_reference);
            for workers in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap();
                assert_eq!(pool.install(|| translated(&fixture, translate)), scalar);
            }
        }
    }
}
