// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lower snapshots while retaining only the current formatter's transient arrays.

use std::sync::Arc;

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{PreparedEndpoint, PreparedRequest};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::{CurrentTurnBoundary, Handle};
use aiperf_core::segment_store::body_plan::BodyPlan;
use aiperf_core::segment_store::program::{ByteView, ProgramId, PromptItem};
use bytes::Bytes;
use smallvec::SmallVec;

use super::request_programs::{AuthoredRequest, CompileContext};
use super::{Dataset, PassCounts, SpanAcc};
use crate::dataset::dataset_timing::{ArenaCounts, DatasetLoadTimingRecorder};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::ConversationContextMode;
use crate::dataset::program_lowering::{CompiledTurn, ContextCompiler};
use crate::dataset::request::{
    raw_body_handle, resolve_prompt, resolve_turn_for_snapshot, split_snapshot, token_ids_handle,
};
use aiperf_core::segment_store::SegmentStore;
use aiperf_core::segment_store::layered::FreezePhaseObserver;

impl Dataset {
    pub(super) fn compile_snapshot_programs(
        &mut self,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
        context: &mut CompileContext,
        binding: Option<&str>,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<()> {
        self.compile_snapshot_programs_batched(
            endpoint,
            model,
            context,
            binding,
            timing,
            snapshot_prepare_parallel(),
        )
    }

    /// [`Self::compile_snapshot_programs`] with the prepare arm chosen by the
    /// caller, so a test can require the two arms to agree.
    fn compile_snapshot_programs_batched(
        &mut self,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
        context: &mut CompileContext,
        binding: Option<&str>,
        timing: Option<&DatasetLoadTimingRecorder>,
        parallel: bool,
    ) -> Result<()> {
        if endpoint.message_program_policy().is_none() {
            return Ok(());
        };
        let eligible = |conversation: &crate::dataset::model::Conversation| {
            matches!(
                self.context_mode(conversation),
                ConversationContextMode::MessageArrayWithResponses
                    | ConversationContextMode::MessageArrayWithoutResponses
            ) && conversation.dag.is_none()
                && !conversation
                    .turns
                    .iter()
                    .any(|turn| turn.message_program.is_some())
                && !conversation.has_live_delta_rows
                && !conversation.turns.is_empty()
                && conversation
                    .turns
                    .iter()
                    .any(|turn| turn.endpoint.as_deref() == binding)
        };
        if !self.conversations.iter().any(&eligible) {
            return Ok(());
        }
        let mut store =
            aiperf_core::segment_store::LayeredSegmentBuilder::over(Arc::clone(&self.segments))?;
        context.builder.new_layer(store.write_layer())?;
        let builder = &mut context.builder;
        let mut completed = Vec::new();
        // Published with the pass so a receipt can prove which prepare arm
        // actually executed, rather than inferring it from the invocation.
        let mut phases = SnapPhases {
            arm: u64::from(parallel),
            ..SnapPhases::default()
        };
        // Every read below goes through this shared borrow; the only mutable
        // state in the pass is the layered store and the program builder, so
        // the prepare half can fan out while the apply half stays ordered.
        let dataset: &Dataset = self;
        let base: &dyn SegmentStore = dataset.segments.as_ref();
        let mut positions = Vec::new();
        for (position, conversation) in dataset.conversations.iter().enumerate() {
            if eligible(conversation) {
                positions.push(position);
            }
        }
        let mut counts = PassCounts::default();
        let mut wires_acc = SpanAcc::new(timing, "rb_snap_wires");
        let mut compiler_new_acc = SpanAcc::new(timing, "rb_snap_compiler_new");
        let mut program_push_acc = SpanAcc::new(timing, "rb_snap_program_push");
        // The media answer is derived inside the endpoint, so this pass cannot
        // bracket it from here. It enables the endpoint's accumulator for the
        // duration of the pass and publishes the result with its own spans.
        aiperf_core::endpoints::body_timing::set_enabled(
            timing.is_some_and(|timing| timing.timing_active()),
        );
        aiperf_core::endpoints::body_timing::reset();
        let mut cursor = 0;
        while cursor < positions.len() {
            // The batch bounds the compiled bodies held at once. Every prepared
            // turn carries the whole conversation prefix, so an unbounded
            // fan-out would retain the corpus's entire wire set in memory.
            let mut batch = Vec::new();
            let mut batch_turns = 0;
            while cursor < positions.len()
                && (batch.is_empty()
                    || (batch_turns < SNAPSHOT_BATCH_TURNS
                        && batch.len() < SNAPSHOT_BATCH_CONVERSATIONS))
            {
                let position = positions[cursor];
                batch.push(position);
                batch_turns += dataset.conversations[position].turns.len();
                cursor += 1;
            }
            let prepare_start = timing.map(|timing| timing.mark());
            // Indexed `Vec<Result<_>>`, deliberately not `Result<Vec<_>>`: the
            // serial apply below publishes the first error in authored order,
            // exactly as the single-threaded loop did.
            let prepared: Vec<Result<PreparedConversation>> = if parallel && batch.len() > 1 {
                use rayon::prelude::*;
                batch
                    .par_iter()
                    .map(|&position| {
                        dataset
                            .prepare_snapshot_conversation(base, endpoint, model, position, timing)
                    })
                    .collect()
            } else {
                batch
                    .iter()
                    .map(|&position| {
                        dataset
                            .prepare_snapshot_conversation(base, endpoint, model, position, timing)
                    })
                    .collect()
            };
            if let (Some(timing), Some(start)) = (timing, prepare_start) {
                phases.prepare += timing.mark().saturating_sub(start);
            }
            for (position, prepared) in batch.iter().copied().zip(prepared) {
                let PreparedConversation {
                    turns: prepared_turns,
                    counts: unit_counts,
                    phases: unit_phases,
                } = prepared?;
                counts.merge(unit_counts);
                phases.merge(unit_phases);
                let mode = dataset.context_mode(&dataset.conversations[position]);
                let dynamic = mode == ConversationContextMode::MessageArrayWithoutResponses;
                compiler_new_acc.start();
                let mut compiler = ContextCompiler::new(builder, ProgramId::EMPTY, mode)?;
                compiler_new_acc.stop();
                // The authored projection for `inputs.json` compiles the same
                // per-turn body the request pass would. When this pass issues
                // the identical `PreparedRequest`, it can publish that
                // projection too and the request pass then skips the
                // conversation instead of recompiling every turn — the same
                // handoff the delta pass makes. Only a static snapshot
                // qualifies: the dynamic mode's request covers the whole
                // snapshot rather than one turn.
                let mut authored_ok = !dynamic && dataset.metadata.needs_authored_input_programs;
                let mut authored_compiler = if authored_ok {
                    Some(ContextCompiler::new(
                        builder,
                        ProgramId::EMPTY,
                        ConversationContextMode::MessageArrayWithResponses,
                    )?)
                } else {
                    None
                };
                // The previous turn's interned prefix, carried so a static
                // snapshot can reuse it instead of re-interning the same bytes
                // every turn.
                let mut previous_views: Vec<PrefixWire> = Vec::new();
                let mut next_views: Vec<PrefixWire> = Vec::new();
                let mut pending = Vec::with_capacity(prepared_turns.len());
                for turn in prepared_turns {
                    // The prepare half resolved this turn with
                    // `skip_lowered_content`; the request pass resolves it
                    // without. The two agree only when this turn carries no
                    // lowered content, so any lowered turn leaves the whole
                    // conversation to that pass.
                    if turn.lowered {
                        authored_ok = false;
                        authored_compiler = None;
                    }
                    if !dynamic && !turn.prefix_holds {
                        counts.wires_prefix_declines += 1;
                    }
                    let prefix_len = turn.prefix_len;
                    let mut views = Vec::with_capacity(turn.wires.len());
                    wires_acc.start();
                    for (wire_position, wire) in turn.wires.iter().enumerate() {
                        // A recorded snapshot's prefix is the previous turn's
                        // wire list, and a raw-node view is content-deduped, so
                        // the view the interner would return is already known.
                        // Reuse it instead of hashing and probing the same
                        // bytes again. The guard declines when the prefix does
                        // not hold, when the previous view came from a
                        // composed-message handle (whose bytes can change
                        // between turns), or when a current-turn handle hashes
                        // to the same value (the interner would prefer that
                        // handle over the raw node).
                        if wire_position < prefix_len
                            && previous_views[wire_position].from_raw
                            && !turn
                                .handle_hashes
                                .contains(&previous_views[wire_position].hash)
                        {
                            let prior = previous_views[wire_position];
                            counts.wires_hits += 1;
                            views.push(PromptItem::Seg(prior.view));
                            if !dynamic {
                                next_views.push(prior);
                            }
                            continue;
                        }
                        let mut candidates = 0_u64;
                        let (view, from_raw) = super::request_programs::intern_message_wire_probed(
                            &mut store,
                            &turn.message_handles,
                            wire_position,
                            wire,
                            &mut candidates,
                        )?;
                        counts.intern_wire += 1;
                        counts.intern_candidates += candidates;
                        counts.wires_misses += 1;
                        views.push(PromptItem::Seg(view));
                        if dynamic {
                            continue;
                        }
                        next_views.push(PrefixWire {
                            view,
                            hash: turn.wire_hashes[wire_position],
                            from_raw,
                        });
                    }
                    wires_acc.stop();
                    program_push_acc.start();
                    let id = compiler.push(
                        builder,
                        &store,
                        &CompiledTurn {
                            wires: &views,
                            reset: false,
                            tokens: turn.tokens,
                            images: turn.image_count,
                        },
                    )?;
                    let lineage = compiler.lineage();
                    // The authored projection is the same per-turn message
                    // array without token counts or media, so it pushes the
                    // wires this pass already built into its own accumulating
                    // program.
                    let authored_id = match authored_compiler.as_mut() {
                        Some(authored) => Some(authored.push(
                            builder,
                            &store,
                            &CompiledTurn {
                                wires: &views,
                                reset: false,
                                tokens: 0,
                                images: 0,
                            },
                        )?),
                        None => None,
                    };
                    program_push_acc.stop();
                    // The endpoint records the current turn's own items as a
                    // tail count. That count is invariant under the compiled
                    // body's accumulating reply splices, so it needs no offset
                    // here.
                    pending.push((
                        turn.envelope,
                        id,
                        authored_id,
                        turn.field,
                        lineage,
                        turn.current_turn_boundary,
                    ));
                    if !dynamic {
                        std::mem::swap(&mut previous_views, &mut next_views);
                        next_views.clear();
                    }
                }
                if !pending.is_empty() {
                    // A partially compiled conversation has no complete
                    // authored projection, so the request pass rebuilds it end
                    // to end.
                    let authored_ok =
                        authored_ok && pending.len() == dataset.conversations[position].turns.len();
                    completed.push((position, pending, authored_ok));
                }
            }
        }
        wires_acc.publish();
        compiler_new_acc.publish();
        program_push_acc.publish();
        counts.publish(timing, "rb_snap");
        phases.publish(timing);
        if completed.is_empty() {
            publish_media_parse(timing);
            return Ok(());
        }
        let mut spec_acc = SpanAcc::new(timing, "rb_snap_spec");
        for (position, pending, authored_ok) in completed {
            let dynamic = dataset.context_mode(&dataset.conversations[position])
                == ConversationContextMode::MessageArrayWithoutResponses;
            for (index, (envelope, id, authored_id, field, lineage, current_turn_boundary)) in
                pending.into_iter().enumerate()
            {
                if dataset.conversations[position].turns[index]
                    .endpoint
                    .as_deref()
                    != binding
                {
                    continue;
                }
                spec_acc.start();
                let mut request = context.request(
                    (envelope, id, field, lineage),
                    current_turn_boundary,
                    (endpoint, model),
                    &dataset.conversations[position].turns[index],
                    &store,
                )?;
                request.reply_count = if dynamic { index } else { 0 };
                if authored_ok
                    && let Some(authored_id) = authored_id
                    && let aiperf_core::segment_store::program::RequestPlan::Program {
                        spec, ..
                    } = request.plan
                {
                    // Same envelope, field, output limit, and binding policy as
                    // the request pass would intern, so the authored
                    // projection's spec is this program's spec too.
                    context.requests[position][index] = Some(AuthoredRequest {
                        plan: aiperf_core::segment_store::program::RequestPlan::Program {
                            program: authored_id,
                            spec,
                        },
                        bindings: request.bindings,
                    });
                }
                context.profile[position][index] = Some(request);
                spec_acc.stop();
            }
        }
        spec_acc.publish();
        self.segments = {
            let start = timing.map(|timing| timing.mark());
            let observer = timing.map(|timing| timing.freeze_observer("validate_snapshot_freeze"));
            let snapshot = store.freeze_with_programs_observed(
                &mut context.builder,
                observer
                    .as_ref()
                    .map(|observer| observer as &dyn FreezePhaseObserver),
            )?;
            if let (Some(timing), Some(start)) = (timing, start) {
                timing.record_with_arena("freeze_snapshot", start, || ArenaCounts {
                    entries: snapshot.store.len() as u64,
                    program_nodes: snapshot.programs.len() as u64,
                });
            }
            snapshot.store
        };
        publish_media_parse(timing);
        Ok(())
    }

    /// Resolve and compile one conversation's snapshots without touching the
    /// layered store or the program builder.
    ///
    /// Everything here reads the frozen base store and the endpoint only, so it
    /// is safe to run on any thread. The caller applies the result in authored
    /// order, which is what keeps program ids, interned handles and the
    /// published profile identical to a single-threaded pass.
    fn prepare_snapshot_conversation(
        &self,
        base: &dyn SegmentStore,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
        position: usize,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<PreparedConversation> {
        let mut counts = PassCounts::default();
        let mut resolve_acc = SpanAcc::new(timing, "rb_snap_resolve");
        let mut prompts_acc = SpanAcc::new(timing, "rb_snap_prompts");
        let mut compile_acc = SpanAcc::new(timing, "rb_snap_compile_body");
        let mut handles_acc = SpanAcc::new(timing, "rb_snap_handles");
        let conversation = &self.conversations[position];
        counts.conversations += 1;
        let mode = self.context_mode(conversation);
        let dynamic = mode == ConversationContextMode::MessageArrayWithoutResponses;
        prompts_acc.start();
        let system = resolve_prompt(base, conversation.system)?.map(Arc::<str>::from);
        let user_context = resolve_prompt(base, conversation.user_context)?;
        let mut context_tokens = 0_u64;
        for handle in [conversation.system, conversation.user_context]
            .into_iter()
            .flatten()
        {
            if let Some(count) = base.required_node(handle)?.token_count() {
                context_tokens = add_tokens(context_tokens, count as u64)?;
            }
        }
        prompts_acc.stop();
        let mut previous = Vec::new();
        // The previous turn's wires, by index into `turns`, so the prefix check
        // borrows them instead of cloning the whole wire list every turn.
        let mut previous_wires_index: Option<usize> = None;
        let mut root_messages = 0;
        // The decoded message prefix carried from one turn to the next. A
        // recorded snapshot stores the whole conversation prefix in every
        // turn, so this is what keeps the pass from decoding it again.
        let mut message_prefix = None;
        let mut turns: Vec<PreparedTurn> = Vec::with_capacity(conversation.turns.len());
        for (index, turn) in conversation.turns.iter().enumerate() {
            let Some(input_tokens) = turn.input_tokens else {
                break;
            };
            if raw_body_handle(turn, base)?.is_some() || token_ids_handle(turn, base)?.is_some() {
                break;
            }
            counts.turns += 1;
            // The byte count is instrumentation: skip its store lookups
            // entirely when the recorder is off.
            if timing.is_some() {
                let (resolve_bytes, resolve_tools) = resolve_input_bytes(base, turn);
                counts.resolve_bytes += resolve_bytes;
                counts.resolve_tools += resolve_tools;
            }
            resolve_acc.start();
            let resolved = resolve_turn_for_snapshot(base, turn, &mut message_prefix)?;
            resolve_acc.stop();
            let lowered = resolved.lowered.is_some();
            let snapshot = if dynamic {
                split_snapshot(resolved)
            } else {
                vec![resolved]
            };
            if dynamic && (!snapshot.starts_with(&previous) || (index != 0 && root_messages == 0)) {
                break;
            }
            let has_reply_tail = dynamic && index != 0 && snapshot.len() == previous.len();
            // Mark this turn's authored extension — the pieces after the
            // previous snapshot prefix — so the Responses formatter covers
            // every item of it in the current-turn tail. The snapshot itself
            // stays unmarked: the next turn compares its prefix against it.
            //
            // The dynamic mode diffs the next snapshot against this one, so it
            // needs an unmarked copy. A recorded snapshot is one turn that
            // nothing else reads and it carries the whole conversation prefix,
            // so it moves into the formatter instead of being duplicated
            // message by message.
            let mut request_turns = snapshot;
            let mut next_previous = None;
            if dynamic {
                next_previous = Some(request_turns.clone());
                for piece in &mut request_turns[previous.len()..] {
                    piece.split_piece = true;
                }
            }
            // An empty authored extension leaves the live reply last. Its
            // wire-only admission guarantees an empty metadata selection.
            if has_reply_tail {
                request_turns.push(EndpointTurn {
                    lowered: Some(SmallVec::new()),
                    ..EndpointTurn::default()
                });
            }
            let request = PreparedRequest::new(
                model,
                &request_turns,
                system.clone(),
                user_context.as_deref(),
                CreditPhase::Profiling,
                None,
                None,
                Some(conversation.session_id.as_str()),
            );
            compile_acc.start();
            let compiled = endpoint.compile_body_program(&request);
            compile_acc.stop();
            let Ok(compiled) = compiled else {
                break;
            };
            compile_acc.start();
            let Some(image_count) = compiled.image_count(endpoint) else {
                compile_acc.stop();
                break;
            };
            compile_acc.stop();
            let aiperf_core::endpoints::registry::PreparedBodyCompilation::Messages {
                envelope,
                field,
                wires,
                current_turn_boundary,
                ..
            } = compiled
            else {
                break;
            };
            // The dynamic mode already required this prefix to hold — it
            // breaks the conversation otherwise. A recorded snapshot is one
            // turn carrying the whole conversation prefix, so the same check
            // answers whether the previous turn's interned views can be
            // reused instead of re-interned.
            let (prefix_holds, prefix_len) = {
                let previous_wires: &[Bytes] =
                    previous_wires_index.map_or(&[], |prior| turns[prior].wires.as_slice());
                let holds = wires.starts_with(previous_wires);
                (
                    holds,
                    if !dynamic && holds {
                        previous_wires.len()
                    } else {
                        0
                    },
                )
            };
            if dynamic && !prefix_holds {
                break;
            }
            if index == 0 {
                root_messages = wires.len();
            }
            handles_acc.start();
            let message_handles = crate::dataset::request::body_message_handles(turn, base)?;
            handles_acc.stop();
            // The current turn's composed messages are the only nodes the
            // interner can return instead of a fresh raw node, and their
            // bytes can change between turns. Hash them once per turn so a
            // prefix position can be proven to fall through to the stable
            // raw-node path in O(1) instead of re-comparing bytes.
            let handle_hashes: SmallVec<[u64; 4]> = if prefix_len == 0 {
                SmallVec::new()
            } else {
                let mut hashes = SmallVec::with_capacity(message_handles.len());
                for &handle in &message_handles {
                    hashes.push(wire_hash(base.bytes(ByteView::new(base, handle)?)?));
                }
                hashes
            };
            // The wire hashes are the same content hashes the serial apply
            // would compute; hashing here moves them into the fan-out.
            let wire_hashes: SmallVec<[u64; 1]> = if dynamic {
                SmallVec::new()
            } else {
                wires.iter().map(|wire| wire_hash(wire)).collect()
            };
            let tool_tokens = if turn.tools.is_some() {
                turn.tool_tokens
            } else {
                0
            };
            let tokens = add_tokens(add_tokens(input_tokens, context_tokens)?, tool_tokens)?;
            turns.push(PreparedTurn {
                envelope,
                field,
                wires,
                current_turn_boundary,
                image_count,
                message_handles,
                handle_hashes,
                wire_hashes,
                tokens,
                prefix_len,
                prefix_holds,
                lowered,
            });
            previous_wires_index = Some(turns.len() - 1);
            if let Some(snapshot) = next_previous {
                previous = snapshot;
            }
        }
        Ok(PreparedConversation {
            turns,
            counts,
            phases: SnapPhases {
                resolve: resolve_acc.total_ns,
                prompts: prompts_acc.total_ns,
                compile_body: compile_acc.total_ns,
                handles: handles_acc.total_ns,
                ..SnapPhases::default()
            },
        })
    }
}

/// One authored turn whose body the endpoint has already compiled.
struct PreparedTurn {
    envelope: BodyPlan,
    field: usize,
    wires: SmallVec<[Bytes; 1]>,
    current_turn_boundary: Option<CurrentTurnBoundary>,
    image_count: u32,
    message_handles: SmallVec<[Handle; 1]>,
    /// Content hashes of this turn's composed message handles, or empty when
    /// the prefix cannot be reused.
    handle_hashes: SmallVec<[u64; 4]>,
    /// Content hashes of [`Self::wires`], or empty in the dynamic mode.
    wire_hashes: SmallVec<[u64; 1]>,
    tokens: u64,
    /// Number of leading wires the previous turn already interned.
    prefix_len: usize,
    /// Whether this turn's wire list extends the previous turn's.
    prefix_holds: bool,
    /// Whether the resolve carried lowered content, which leaves the authored
    /// projection to the request pass.
    lowered: bool,
}

/// The compiled snapshot chain of one conversation, ready to be applied.
struct PreparedConversation {
    turns: Vec<PreparedTurn>,
    counts: PassCounts,
    phases: SnapPhases,
}

/// Conversations prepared together before the serial apply.
///
/// The batch is sized by authored turns so a corpus of one-turn conversations
/// still fills the pool, and capped by conversation count so a corpus of very
/// long conversations cannot grow the prepared set without bound.
const SNAPSHOT_BATCH_TURNS: usize = 256;
const SNAPSHOT_BATCH_CONVERSATIONS: usize = 4096;

/// Measurement control for the batched prepare.
///
/// `AIPERF_SNAPSHOT_PARALLEL=off` (or `0`/`false`/`no`) runs the prepare on the
/// calling thread. It exists so a whole-load A/B can compare the two arms of
/// the same binary; the shipped default is the batched prepare.
///
/// @env type: boolean (off/0/false/no disables; any other value enables)
/// @env default: const
/// @env description: Measurement control for the snapshot-program pass of the dataset load. `off`, `0`, `false` or `no` resolves and compiles each conversation's snapshot bodies on the calling thread instead of in bounded parallel batches. It exists so a whole-load A/B can compare the two arms of one binary; the two arms produce identical programs, interned handles and published profiles, and differ only in wall time. Leave it unset for a benchmark whose numbers are reported.
pub const SNAPSHOT_PARALLEL_ENV: &str = "AIPERF_SNAPSHOT_PARALLEL";
const DEFAULT_SNAPSHOT_PARALLEL: bool = true;

fn snapshot_prepare_parallel() -> bool {
    match aiperf_core::env::read_raw_os(SNAPSHOT_PARALLEL_ENV) {
        None => DEFAULT_SNAPSHOT_PARALLEL,
        Some(value) => {
            let value = value.to_string_lossy();
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "off" | "0" | "false" | "no"
            )
        }
    }
}

/// Per-region accumulators for the snapshot pass, published once at the end.
///
/// The prepare half runs per conversation, possibly on worker threads, so each
/// unit returns its own region totals and the serial half folds them in. A
/// `span()` per turn would take the recorder's mutex once per turn and cost
/// more than the regions it measures; the loop reads `mark()` locally and
/// publishes the sums with `record_accumulated`.
#[derive(Default)]
struct SnapPhases {
    /// Wall time spent in the prepare half, summed across batches.
    prepare: u64,
    resolve: u64,
    prompts: u64,
    compile_body: u64,
    handles: u64,
    /// 1 when the batched prepare arm was selected, 0 when the calling-thread
    /// arm was.
    arm: u64,
}

impl SnapPhases {
    /// Fold one prepared conversation's regions into the pass totals.
    fn merge(&mut self, other: Self) {
        self.resolve += other.resolve;
        self.prompts += other.prompts;
        self.compile_body += other.compile_body;
        self.handles += other.handles;
        // `prepare` is the pass's own wall time; a unit never sets it.
    }

    fn publish(&self, timing: Option<&DatasetLoadTimingRecorder>) {
        let Some(timing) = timing else { return };
        // `prepare` is a true wall total: batches run one after another. The
        // per-unit regions are summed work, not one contiguous interval —
        // under a fan-out several units run at once, so a region's total can
        // exceed the enclosing phase's wall duration. Read those as work done,
        // not as elapsed time.
        for (phase, total) in [
            ("rb_snap_prepare", self.prepare),
            ("rb_snap_resolve", self.resolve),
            ("rb_snap_prompts", self.prompts),
            ("rb_snap_compile_body", self.compile_body),
            ("rb_snap_handles", self.handles),
        ] {
            timing.record_accumulated(phase, total);
        }
        timing.record_counters(&[("rb_snap_prepare_arm", self.arm)]);
    }
}

/// Publish the endpoint-side media-derivation accumulator for this pass.
///
/// The media answer is computed inside the endpoint, so the pass cannot bracket
/// it with a span; the endpoint accumulates it in process-global atomics while
/// this pass has collection enabled.
fn publish_media_parse(timing: Option<&DatasetLoadTimingRecorder>) {
    // The accumulator is global; stop collecting before the next pass so only
    // this pass's media derivation is attributed here.
    aiperf_core::endpoints::body_timing::set_enabled(false);
    let Some(timing) = timing else { return };
    timing.record_accumulated(
        "rb_snap_body_media_parse",
        aiperf_core::endpoints::body_timing::take_media_parse_ns(),
    );
    timing.record_counters(&[(
        "rb_snap_body_media_parse_runs",
        aiperf_core::endpoints::body_timing::take_media_parse_runs(),
    )]);
}

/// One interned prefix wire, carried to the next turn of the same conversation.
///
/// `hash` is the wire's own content hash and `from_raw` says the view came from
/// the stable raw-node path rather than from a composed-message handle. A
/// prefix position is reusable only when both hold and no current-turn handle
/// hashes to the same value.
#[derive(Clone, Copy)]
struct PrefixWire {
    view: ByteView,
    hash: u64,
    from_raw: bool,
}

/// Deterministic content hash of one wire.
///
/// Equal bytes must hash equally; a collision only declines a reuse, so this
/// never needs to be collision-resistant.
fn wire_hash(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

fn add_tokens(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| DatasetError::Validation("linear token count overflow".into()))
}

/// Stored bytes the resolve reads for one turn, and the tools-array share.
///
/// `resolve_precompute_turn` decodes the authored message array (for a recorded
/// snapshot, the whole conversation prefix), the tools array, the vendor system
/// blocks, the extra body and any per-message body handles. Counting the stored
/// byte lengths attributes the span without decoding anything a second time, and
/// the tools subtotal turns the anchor's tools-share estimate into a measurement.
///
/// A handle with no stored byte view (a typed token array) contributes nothing;
/// the resolve reads it through its own typed path.
fn resolve_input_bytes(store: &dyn SegmentStore, turn: &crate::dataset::model::Turn) -> (u64, u64) {
    let mut total = 0_u64;
    for handle in [turn.raw_messages, turn.raw_system, turn.extra_body]
        .into_iter()
        .flatten()
    {
        total += stored_bytes(store, handle);
    }
    let mut tools = 0_u64;
    if let Some(handle) = turn.tools {
        tools = stored_bytes(store, handle);
        total += tools;
    }
    for &handle in &turn.body {
        total += stored_bytes(store, handle);
    }
    (total, tools)
}

/// The stored byte length behind `handle`, or zero when it has no byte view.
///
/// A typed token array is read through its own path and has no stored bytes.
fn stored_bytes(store: &dyn SegmentStore, handle: Handle) -> u64 {
    let Ok(view) = store.view(handle) else {
        return 0;
    };
    store.bytes(view).map_or(0, |bytes| bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    #[cfg(not(windows))]
    use super::super::resolve_precompute_turn;
    use super::*;
    use crate::dataset::model::{Conversation, Turn};
    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::segment_store::LayeredSegmentBuilder;

    /// The batched prepare and the calling-thread prepare must produce the same
    /// pass, not merely the same total.
    ///
    /// Program ids, interned handles and the published profile are assigned in
    /// the serial apply, so a fan-out that changed what was prepared — or the
    /// order it was applied in — would move a plan id or drop a turn. The
    /// dataset spans a batch boundary so the comparison covers more than one
    /// batch.
    #[test]
    fn batched_prepare_matches_the_calling_thread_prepare() {
        const SESSIONS: usize = 40;
        const TURNS: usize = 12;

        fn run(parallel: bool) -> (Vec<String>, usize, usize) {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new("chat").unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            let mut store = LayeredSegmentBuilder::new();
            let mut conversations = Vec::new();
            for session in 0..SESSIONS {
                let mut conversation = Conversation::new(format!("snapshot-batch-{session}"));
                let mut snapshot = Vec::new();
                for index in 0..TURNS {
                    snapshot.push(serde_json::json!({
                        "role": "user",
                        "content": format!("session {session} turn {index}"),
                    }));
                    let handle = store
                        .intern_raw(Bytes::from(serde_json::to_vec(&snapshot).unwrap()))
                        .unwrap();
                    conversation.turns.push(Turn {
                        raw_messages: Some(handle),
                        input_tokens: Some(index as u64 + 1),
                        ..Turn::default()
                    });
                }
                conversations.push(conversation);
            }
            let mut dataset = Dataset::new(
                conversations,
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::MessageArrayWithResponses,
            )
            .unwrap();
            let mut context = CompileContext::new(&dataset).unwrap();
            dataset
                .compile_snapshot_programs_batched(
                    endpoint.as_ref(),
                    "model",
                    &mut context,
                    None,
                    None,
                    parallel,
                )
                .unwrap();
            let plans = context
                .profile
                .iter()
                .flatten()
                .flatten()
                .map(|request| format!("{:?}|{}", request.plan, request.reply_count))
                .collect::<Vec<_>>();
            let segments = dataset.segments.len();
            let arena = context.builder.finish().item_count();
            (plans, segments, arena)
        }

        let serial = run(false);
        let batched = run(true);
        assert_eq!(serial.0.len(), SESSIONS * TURNS);
        assert_eq!(serial, batched);
    }

    #[test]
    fn snapshots_compile_incrementally_into_shared_prefixes() {
        for dialect in ["chat", "messages", "responses"] {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new(dialect).unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            for mode in [
                ConversationContextMode::MessageArrayWithResponses,
                ConversationContextMode::MessageArrayWithoutResponses,
            ] {
                let mut store = LayeredSegmentBuilder::new();
                let mut conversation = Conversation::new("snapshot-program");
                let mut snapshot = Vec::new();
                for index in 0..64 {
                    snapshot
                        .push(serde_json::json!({"role":"user","content":format!("turn {index}")}));
                    let handle = store
                        .intern_raw(Bytes::from(serde_json::to_vec(&snapshot).unwrap()))
                        .unwrap();
                    conversation.turns.push(Turn {
                        raw_messages: Some(handle),
                        input_tokens: Some(index + 1),
                        ..Turn::default()
                    });
                }
                let mut dataset = Dataset::new(
                    vec![conversation],
                    Arc::new(store.freeze().unwrap()),
                    Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                    "sequential",
                    mode,
                )
                .unwrap();
                let mut context = CompileContext::new(&dataset).unwrap();
                dataset
                    .compile_snapshot_programs(endpoint.as_ref(), "model", &mut context, None, None)
                    .unwrap();
                let plans = &context.profile;
                assert!(plans[0].iter().all(Option::is_some));
                let last = plans[0][63].as_ref().unwrap();
                let aiperf_core::segment_store::program::RequestPlan::Program { program, .. } =
                    last.plan
                else {
                    panic!("expected program")
                };
                let arena = context.builder.finish();
                assert_eq!(arena.node(program).unwrap().counts.tokens, 64);
                assert_eq!(
                    last.reply_count,
                    if mode == ConversationContextMode::MessageArrayWithoutResponses {
                        63
                    } else {
                        0
                    }
                );
                // Every continuation shares the window root's lineage
                // (first_turn 0): accumulated live replies stay attached to the
                // same context root across the whole snapshot chain.
                let first = plans[0][0].as_ref().unwrap().lineage().unwrap();
                assert_eq!(last.lineage().unwrap(), first);
                assert_eq!(first.first_turn(), 0);
                let aiperf_core::segment_store::program::RequestPlan::Program {
                    program: root_program,
                    ..
                } = plans[0][0].as_ref().unwrap().plan
                else {
                    panic!("expected program")
                };
                assert_eq!(first.root(), root_program);
                assert_eq!(
                    arena.item_count(),
                    if mode == ConversationContextMode::MessageArrayWithoutResponses {
                        127
                    } else {
                        64
                    }
                );
            }
        }
    }

    /// A recorded snapshot is handed to the formatter, not copied for it.
    ///
    /// Each turn of a recorded snapshot carries the whole conversation prefix,
    /// so copying one before the formatter is a second decode of every message
    /// in the history — the shape that made `resident_bind` the workspace's
    /// largest allocation source.
    ///
    /// The bound is relative to two costs measured in the same run rather than
    /// an absolute allocation count, which moves with the unpinned stable
    /// toolchain: the per-turn floor (the same conversation with one message
    /// per turn) and the cost of cloning the resolved snapshots, which is
    /// the per-message copy a naive compile would make. Processing a message
    /// costs a small multiple of copying it, so a copy — of the whole snapshot
    /// or of only the last one — pushes the compile over the bound.
    #[test]
    #[cfg(not(windows))]
    fn a_recorded_snapshot_is_not_copied_before_the_formatter() {
        const TURNS: usize = 2;
        const MESSAGES: usize = 64;

        fn conversation(turns: usize, messages: usize) -> (LayeredSegmentBuilder, Conversation) {
            let mut store = LayeredSegmentBuilder::new();
            let mut conversation = Conversation::new("recorded-snapshot");
            let mut snapshot = Vec::new();
            for index in 0..turns {
                for message in 0..messages {
                    snapshot.push(serde_json::json!({
                        "role": "user",
                        "content": format!("turn {index} message {message}"),
                    }));
                }
                let handle = store
                    .intern_raw(Bytes::from(serde_json::to_vec(&snapshot).unwrap()))
                    .unwrap();
                conversation.turns.push(Turn {
                    raw_messages: Some(handle),
                    input_tokens: Some(index as u64 + messages as u64),
                    ..Turn::default()
                });
            }
            (store, conversation)
        }

        fn compile(store: LayeredSegmentBuilder, conversation: Conversation) -> u64 {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new("chat").unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            let mut dataset = Dataset::new(
                vec![conversation],
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::MessageArrayWithResponses,
            )
            .unwrap();
            let mut context = CompileContext::new(&dataset).unwrap();
            let probe = aiperf_core::host_probe::allocation_probe::AllocationProbe::start();
            dataset
                .compile_snapshot_programs(endpoint.as_ref(), "model", &mut context, None, None)
                .unwrap();
            probe.finish().allocation_count
        }

        let (store, recorded) = conversation(TURNS, MESSAGES);
        // The copy the formatter must not pay for: clone each resolved snapshot
        // exactly as the removed code did. Measured outside the production path
        // so a reintroduced copy cannot move the reference along with it.
        let mut snapshots = Vec::new();
        for turn in &recorded.turns {
            snapshots.push(vec![resolve_precompute_turn(&store, turn, true).unwrap()]);
        }
        let probe = aiperf_core::host_probe::allocation_probe::AllocationProbe::start();
        for snapshot in &snapshots {
            let _ = snapshot.clone();
        }
        let copy = probe.finish().allocation_count;

        let moved = compile(store, recorded);
        let floor = {
            let (store, flat) = conversation(TURNS, 1);
            compile(store, flat)
        };
        println!(
            "AIPERF_ALLOCATION_SAMPLE {}",
            serde_json::json!({
                "path": "recorded_snapshot_lowering",
                "turns": TURNS,
                "messages": MESSAGES,
                "moved_allocations": moved,
                "floor_allocations": floor,
                "copy_allocations": copy,
            })
        );
        assert!(
            moved < floor + copy * 4,
            "a recorded snapshot must not be copied before the formatter: \
             {moved} allocations is not under the {floor} floor plus four \
             copies ({copy}); a reintroduced copy of the snapshot lands here"
        );
    }
}
