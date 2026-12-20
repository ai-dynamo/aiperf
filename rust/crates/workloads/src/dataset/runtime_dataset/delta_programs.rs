// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile delta chains without formatting or retaining complete authored histories.

use std::collections::HashMap;
use std::sync::Arc;

use aiperf_core::endpoints::registry::MessageProgramPolicy;
use aiperf_core::endpoints::{PreparedEndpoint, PreparedRequest, ShapeLowerer};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::CurrentTurnBoundary;
use aiperf_core::segment_store::body_plan::BodyPlan;
use aiperf_core::segment_store::program::{
    Hole, ProgramArena, ProgramBuilder, ProgramId, PromptItem, RequestPlan, SpliceKey,
};

use super::request_programs::{AuthoredRequest, CompileContext, ContextLineage};
use super::{Dataset, resolve_precompute_turn};
use crate::dataset::dataset_timing::{ArenaCounts, DatasetLoadTimingRecorder};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::ConversationContextMode;
use crate::dataset::program_bindings::{RESULT_SOURCE_TAG, SOURCE_ORDINAL_LIMIT};
use crate::dataset::program_lowering::{CompiledTurn, ContextCompiler};
use crate::dataset::request::live_results;
use crate::dataset::request::{
    is_tool_result_item, raw_body_handle, resolve_prompt, token_ids_handle, turn_has_tool_results,
};
use aiperf_core::segment_store::SegmentStore;
use aiperf_core::segment_store::layered::{
    FreezePhaseObserver, LayeredSegmentStore, OwnedAdoptionSource,
};

/// Conversations below which the delta compile stays on the calling thread.
///
/// One unit is a whole conversation, so the useful parallelism is bounded by the
/// corpus rather than the host. Below this size the fan-out spends more in
/// scheduling, private-store construction and merge than it saves, and small
/// corpora keep the exact serial path.
const DELTA_PARALLEL_MIN_CONVERSATIONS: usize = 256;

/// Most shards one delta compile splits its eligible conversations into.
///
/// The shard count decides the merged store's layer layout, and that layout is
/// published: `PreparedDatasetSnapshot::from_dataset` archives the store, so a
/// host-derived count would make the precache payload differ between machines.
/// This cap is a property of the corpus alone, so every host produces the same
/// layers for the same conversations. It bounds the count; the count itself is
/// derived from the corpus by [`delta_shard_count`], never from the host.
const DELTA_SHARD_TARGET: usize = 128;

/// Conversations one shard must hold before the count grows.
///
/// A flat `min(eligible, 128)` gives a 256-conversation corpus 128 shards of two
/// conversations each, which is all of the per-shard fixed cost and none of the
/// parallelism. Dividing by this keeps the count a function of the corpus alone
/// while giving a small corpus a small number of shards.
const DELTA_CONVERSATIONS_PER_SHARD: usize = 8;

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    /// Test-only override for [`delta_parallel`]: `Some(true)` forces the
    /// fan-out, `Some(false)` forces the serial path, and `None` uses the
    /// corpus-size gate. Lets one fixture prove both paths publish identical
    /// programs without needing 256 conversations.
    #[doc(hidden)]
    pub static DELTA_PARALLEL_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Test-only override for the shard count. The production count is a
    /// function of the corpus, but a four-conversation fixture would still be
    /// one shard, which never exercises cross-shard dedup; this pins it so the
    /// same fixture proves the merge at every shard count.
    #[doc(hidden)]
    pub static DELTA_SHARD_COUNT_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Cancellation state shared by the shard fan-out.
///
/// The serial path stops at the first conversation that fails; the fan-out
/// cannot, because every shard runs independently. A shard may still stop early
/// once a shard **earlier in source order** has failed: the serial path reports
/// the first failing conversation in source order, so a later shard's failure
/// can never be the reported one, and the fold discards that shard's output
/// either way.
///
/// Keeping the *lowest* failing shard index is what preserves the reported
/// error. Shard `i` only stops once a shard `j < i` has failed, so no shard that
/// could hold the first failure in source order ever stops, and the order-
/// preserving fold still returns exactly the error the serial path returns.
/// When the failure is in the last shard nothing is saved, correctly: proving
/// there is no earlier failure is the work that has to be done.
struct ShardCancel {
    first_failed_shard: std::sync::atomic::AtomicUsize,
}

impl ShardCancel {
    /// Sentinel for "no shard has failed".
    const NONE: usize = usize::MAX;

    fn new() -> Self {
        Self {
            first_failed_shard: std::sync::atomic::AtomicUsize::new(Self::NONE),
        }
    }

    /// Record that shard `index` failed, keeping the lowest index seen.
    fn record_failure(&self, index: usize) {
        self.first_failed_shard
            .fetch_min(index, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether shard `index` may stop: an earlier shard has already failed.
    fn cancelled(&self, index: usize) -> bool {
        self.first_failed_shard
            .load(std::sync::atomic::Ordering::Relaxed)
            < index
    }
}

/// Whether the delta compile should fan out over the conversations.
///
/// Deliberately a function of the corpus alone. The parallel path publishes a
/// different (equally exact) layer layout than the serial one, so gating on the
/// host's parallelism would make a prepared-dataset archive depend on the
/// machine that built it.
///
/// That is also why there is no `available_parallelism() > 1` guard, unlike
/// [`super::warmup_parallel`]: on a single-core host a large corpus
/// still takes the fan-out and pays the private-store and merge cost without
/// gaining parallelism. The cost is accepted. Gating on the host *here* would
/// also change the shard count, which reaches the published artifact, so the
/// determinism argument rules out a host-derived shard count rather than a
/// host-derived execution mode: a serial path that wrote the same
/// corpus-derived layer boundaries could be gated on the host without changing
/// emitted bytes. That decoupling is not implemented.
fn delta_parallel(conversations: usize) -> bool {
    #[cfg(any(test, feature = "test-util"))]
    if let Some(forced) = DELTA_PARALLEL_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    conversations >= DELTA_PARALLEL_MIN_CONVERSATIONS
}

/// Contiguous shard count for a corpus of `positions` eligible conversations.
///
/// A function of the corpus alone — never of the host — so the published layer
/// layout is reproducible. See [`DELTA_SHARD_TARGET`] for why that matters.
fn delta_shard_count(positions: usize) -> usize {
    #[cfg(any(test, feature = "test-util"))]
    if let Some(forced) = DELTA_SHARD_COUNT_OVERRIDE.with(std::cell::Cell::get) {
        return forced.clamp(1, positions.max(1));
    }
    (positions / DELTA_CONVERSATIONS_PER_SHARD).clamp(1, DELTA_SHARD_TARGET)
}

impl Dataset {
    pub(super) fn compile_delta_programs(
        &mut self,
        endpoint: &dyn PreparedEndpoint,
        model: &str,
        binding: Option<&str>,
        context: &mut CompileContext,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<()> {
        use rayon::prelude::*;

        // These dialects concatenate independently compiled messages. Chat's
        // first role selects host-context placement; the others use envelope fields.
        let Some(policy) = endpoint.message_program_policy() else {
            return Ok(());
        };
        let eligible = |conversation: &crate::dataset::model::Conversation| {
            matches!(
                self.context_mode(conversation),
                ConversationContextMode::DeltasWithResponses
                    | ConversationContextMode::DeltasWithoutResponses
            ) && conversation.dag.is_none()
                && !conversation
                    .turns
                    .iter()
                    .any(|turn| turn.message_program.is_some())
                && (!conversation.has_live_delta_rows || policy.supports_live_rows())
                && !conversation.turns.is_empty()
                && conversation
                    .turns
                    .iter()
                    .any(|turn| turn.endpoint.as_deref() == binding)
        };
        // A no-work pass must not republish and revalidate every already-bound
        // message wire. Source programs own their phase variants in a separate pass.
        if !self.conversations.iter().any(&eligible) {
            return Ok(());
        }
        let positions: Vec<usize> = self
            .conversations
            .iter()
            .enumerate()
            .filter(|(_, conversation)| eligible(conversation))
            .map(|(position, _)| position)
            .collect();
        let write_layer = self.segments.snapshot_layout().next_layer;
        // Every shard writes over the same base, and `over` repairs a missing
        // dedup index on every layer it holds. Repairing it once here and using
        // the repaired snapshot as the shared base keeps the fan-out from
        // rebuilding an index over the whole corpus on each shard.
        //
        // `published_snapshot` rather than `freeze`: `freeze` seals an empty
        // layer at `write_layer`, which would put every shard's first real
        // content layer at `write_layer + 1` and make the merge adopt and
        // re-publish that empty layer once per shard. The snapshot keeps the
        // base's next layer at `write_layer`, so a shard's content layer and
        // its program layer share the same ordinal and the merged store gains
        // exactly one content layer per non-empty shard.
        let base_store: Arc<dyn SegmentStore> = Arc::new(
            aiperf_core::segment_store::LayeredSegmentBuilder::over(Arc::clone(&self.segments))?
                .published_snapshot(),
        );
        let spec = DeltaShardSpec {
            dataset: self,
            endpoint,
            model,
            binding,
            policy,
            lowerer: ShapeLowerer::for_program_policy(policy),
            timing,
            base_store: Arc::clone(&base_store),
            write_layer,
        };
        let mut store =
            aiperf_core::segment_store::LayeredSegmentBuilder::over(Arc::clone(&base_store))?;
        context.builder.new_layer(store.write_layer())?;
        let (completed, mut counts, spans) = if delta_parallel(positions.len()) {
            // Phase A: every shard compiles against its own content writer and its
            // own program writer over the same immutable base. A conversation's
            // programs reference only its own wires, so nothing one shard interns
            // is visible to another; the merge below re-establishes the single
            // shared owner in source order.
            let shards = spec.compile_shards(&positions)?;
            drop(spec);
            if shards.iter().all(|shard| shard.conversations.is_empty()) {
                return Ok(());
            }
            // Record which delta path ran. The nine `rb_delta_*` span durations
            // published below are aggregate thread-wall time across the shards on this path
            // and wall-clock on the serial one, so a receipt has to say which
            // produced them; the serial branch records the same counters with
            // `rb_delta_parallel = 0`, `rb_delta_serial = 1` and one shard.
            //
            // `record_counters` is additive and this runs once per endpoint
            // binding, so on a multi-binding load these are totals over every
            // pass, matching the nine spans, which accumulate the same way.
            // Recording `rb_delta_serial = 0` here keeps the map self-describing
            // on a load whose passes were all the fan-out.
            if let Some(timing) = timing {
                timing.record_counters(&[
                    ("rb_delta_parallel", 1),
                    ("rb_delta_serial", 0),
                    ("rb_delta_shards", shards.len() as u64),
                ]);
            }
            // Phase B: serial and in shard order. Adoption appends each shard's
            // content layers in source order and the program import hash-conses
            // each shard's nodes in source order. By construction, the merged
            // content owner therefore holds the serial loop's node sequence (the
            // layer layout differs: one content layer per shard instead of one
            // shared layer); the identity test compares ids and canonical hashes,
            // not that sequence directly. The merged program owner holds the same
            // nodes at the same ids.
            //
            // The merge is the serial half of the pass, so a single total for the
            // phase cannot say how much of it is left to attack. This one span
            // brackets it; the two fan-outs inside it (fingerprints, relocation
            // and own accounting) are wall-clock, the rest is serial.
            let merge_start = timing.map(|timing| timing.mark());
            // Only the layers each shard created are adopted. Every shard store is
            // layered over the same immutable base, so adopting it whole would
            // re-walk that base once per shard; the owned form maps base handles
            // and views to themselves, which is exact because the merged store
            // holds the same base.
            let fingerprints = shards
                .par_iter()
                .map(|shard| {
                    shard
                        .store
                        .owned_handles(write_layer)
                        .map(|handle| {
                            let node = shard.store.required_node(handle)?;
                            let bytes =
                                node.bytes.map(|view| shard.store.bytes(view)).transpose()?;
                            Ok(store.content_fingerprint(node.metadata, bytes))
                        })
                        .collect::<Result<Vec<u64>>>()
                })
                .collect::<Vec<_>>();
            let fingerprints = in_shard_order(fingerprints)?;
            let sources = shards
                .iter()
                .zip(&fingerprints)
                .map(|(shard, fingerprints)| OwnedAdoptionSource {
                    store: &shard.store,
                    fingerprints,
                    first_owned_layer: write_layer,
                })
                .collect::<Vec<_>>();
            let relocations = store.adopt_owned_layers(&sources)?;
            drop(sources);
            // The fingerprints are candidate keys only; adoption has consumed
            // every one of them. Holding them to the end of the block would keep
            // a per-node vector alive across the whole serial merge.
            drop(fingerprints);
            #[cfg(debug_assertions)]
            debug_assert_shards_paired_with_their_content(
                &shards,
                &relocations,
                &store,
                write_layer,
            );
            // Relocation rewrites every item view onto the merged store and proves
            // the placement; the per-node own accounting is a pure function of the
            // relocated node and the (read-only) merged store. Those are the only
            // parts of the program merge that read payload bytes, so both leave the
            // serial pass.
            let relocated = shards
                .par_iter()
                .zip(relocations.par_iter())
                .map(|(shard, relocation)| {
                    let arena = shard.programs.relocate(&shard.store, &store, relocation)?;
                    // `own_counts_map` scans every wire against the merged store
                    // and mints the proof from that same store, so the freeze
                    // skips the scan it would otherwise repeat. The scan is the
                    // only way to obtain a proof: the type has no constructor
                    // that would let a caller pair these counts with a store
                    // they were not derived against.
                    let counts = arena.own_counts_map(&store)?;
                    Ok((arena, counts))
                })
                .collect::<Vec<_>>();
            let relocated = in_shard_order(relocated)?;
            // The relocations are consumed by the relocate/own-count fan-out
            // above. `drop(shards)` does not free them, and a relocation holds a
            // handle map plus a view pair per adopted node, so keeping it live
            // across the serial import loop would add that much to the merge's
            // peak for no reader.
            drop(relocations);
            let mut remaps = Vec::with_capacity(relocated.len());
            for (arena, counts) in &relocated {
                let remap = context
                    .builder
                    .import_with_own_counts(arena, &store, Some(counts))?;
                #[cfg(debug_assertions)]
                debug_assert_remap_covers_its_own_arena(remaps.len(), arena, &remap);
                remaps.push(remap);
            }
            drop(relocated);
            let mut completed = Vec::new();
            let mut counts = super::PassCounts::default();
            let mut spans = DeltaSpanNanos::default();
            for (shard, remap) in shards.into_iter().zip(&remaps) {
                counts.merge(shard.counts);
                spans.merge(shard.spans);
                for conversation in shard.conversations {
                    completed.push(into_completed(conversation, Some(remap))?);
                }
            }
            if let (Some(timing), Some(merge_start)) = (timing, merge_start) {
                timing.record_with_arena("rb_delta_merge", merge_start, || ArenaCounts {
                    entries: store.len() as u64,
                    program_nodes: context.builder.arena().len() as u64,
                });
            }
            (completed, counts, spans)
        } else {
            // Small corpora keep the original serial loop, writing straight into
            // the shared content writer and program builder. Nothing is merged, so
            // the pass pays no private-owner or relocation overhead at all.
            let work = spec.compile_into(&mut store, &mut context.builder, &positions, None)?;
            drop(spec);
            if work.conversations.is_empty() {
                return Ok(());
            }
            // The serial path publishes the same nine `rb_delta_*` phases as
            // wall-clock intervals, not aggregate thread-wall time. Record the path so a
            // receipt can tell the two apart; like the fan-out branch these are
            // additive totals over every pass in the load.
            if let Some(timing) = timing {
                timing.record_counters(&[
                    ("rb_delta_parallel", 0),
                    ("rb_delta_serial", 1),
                    ("rb_delta_shards", 1),
                ]);
            }
            let mut completed = Vec::with_capacity(work.conversations.len());
            for conversation in work.conversations {
                completed.push(into_completed(conversation, None)?);
            }
            (completed, work.counts, work.spans)
        };
        spans.publish(timing);
        // The compilation counter is thread-local test evidence; the fan-out
        // compiled on worker threads, so publish the total on this one.
        #[cfg(any(test, feature = "test-util"))]
        for _ in 0..counts.compile_body {
            super::note_body_compilation();
        }
        let mut spec_acc = super::SpanAcc::new(timing, "rb_delta_spec");
        for (position, pending, specs, authored_ok) in completed {
            for (
                index,
                (envelope, id, authored_id, field, lineage, reply_count, current_turn_boundary),
            ) in pending.into_iter().enumerate()
            {
                if self.conversations[position].turns[index]
                    .endpoint
                    .as_deref()
                    != binding
                {
                    continue;
                }
                spec_acc.start();
                counts.spec_intern += 1;
                let mut request = context.request(
                    (envelope, id, field, lineage),
                    current_turn_boundary,
                    (endpoint, model),
                    &self.conversations[position].turns[index],
                    &store,
                )?;
                spec_acc.stop();
                request.reply_first = lineage.first_turn();
                request.reply_count = reply_count;
                request.live_results = specs.clone();
                if authored_ok
                    && let Some(authored_id) = authored_id
                    && let RequestPlan::Program { spec, .. } = request.plan
                {
                    // Same envelope, field, output limit, and binding policy as
                    // the request pass would intern, so the profile request's
                    // spec is the authored projection's spec too.
                    context.requests[position][index] = Some(AuthoredRequest {
                        plan: RequestPlan::Program {
                            program: authored_id,
                            spec,
                        },
                        bindings: request.bindings,
                    });
                }
                context.profile[position][index] = Some(request);
            }
        }
        spec_acc.publish();
        counts.publish(timing, "rb_delta");
        self.segments = {
            let start = timing.map(|timing| timing.mark());
            let observer = timing.map(|timing| timing.freeze_observer("validate_delta_freeze"));
            let snapshot = store.freeze_with_programs_observed(
                &mut context.builder,
                observer
                    .as_ref()
                    .map(|observer| observer as &dyn FreezePhaseObserver),
            )?;
            if let (Some(timing), Some(start)) = (timing, start) {
                timing.record_with_arena("freeze_delta", start, || ArenaCounts {
                    entries: snapshot.store.len() as u64,
                    program_nodes: snapshot.programs.len() as u64,
                });
            }
            snapshot.store
        };
        Ok(())
    }
}

/// One shard's immutable compile inputs.
struct DeltaShardSpec<'a> {
    dataset: &'a Dataset,
    endpoint: &'a dyn PreparedEndpoint,
    model: &'a str,
    binding: Option<&'a str>,
    policy: MessageProgramPolicy,
    lowerer: ShapeLowerer,
    timing: Option<&'a DatasetLoadTimingRecorder>,
    base_store: Arc<dyn SegmentStore>,
    write_layer: u32,
}

/// One turn's compiled program, still addressed in the arena that produced it.
struct DeltaPending {
    envelope: BodyPlan,
    id: ProgramId,
    authored_id: Option<ProgramId>,
    field: usize,
    lineage: ContextLineage,
    reply_count: usize,
    current_turn_boundary: Option<CurrentTurnBoundary>,
}

/// One conversation's completed compile, still addressed in its own arena.
struct DeltaConversation {
    position: usize,
    pending: Vec<DeltaPending>,
    specs: Option<Arc<Vec<Vec<live_results::LiveResultSpec>>>>,
    authored_ok: bool,
}

/// One compile unit's completed work, before any id remap.
struct DeltaWork {
    conversations: Vec<DeltaConversation>,
    counts: super::PassCounts,
    spans: DeltaSpanNanos,
}

/// One shard's private content and program owners plus its completed work.
struct DeltaShard {
    store: LayeredSegmentStore,
    programs: Arc<ProgramArena>,
    conversations: Vec<DeltaConversation>,
    counts: super::PassCounts,
    spans: DeltaSpanNanos,
}

/// One conversation's per-turn entries in the shape the spec loop consumes.
type DeltaCompleted = (
    usize,
    Vec<(
        BodyPlan,
        ProgramId,
        Option<ProgramId>,
        usize,
        ContextLineage,
        usize,
        Option<CurrentTurnBoundary>,
    )>,
    Option<Arc<Vec<Vec<live_results::LiveResultSpec>>>>,
    bool,
);

/// Accumulated wall time of the named regions inside the compile loop.
///
/// The loop runs on several threads, so a unit accumulates locally and the
/// caller publishes one total per phase. A total is aggregate thread-wall time across
/// the fan-out, not one contiguous interval; the enclosing
/// `compile_delta_programs` phase mark is the wall-clock number.
#[derive(Default, Clone, Copy)]
struct DeltaSpanNanos {
    resolve: u64,
    compile: u64,
    wires: u64,
    push: u64,
    probe: u64,
    request_new: u64,
    handles: u64,
    compiler_new: u64,
    prompts: u64,
}

impl DeltaSpanNanos {
    fn merge(&mut self, other: Self) {
        self.resolve += other.resolve;
        self.compile += other.compile;
        self.wires += other.wires;
        self.push += other.push;
        self.probe += other.probe;
        self.request_new += other.request_new;
        self.handles += other.handles;
        self.compiler_new += other.compiler_new;
        self.prompts += other.prompts;
    }

    fn publish(&self, timing: Option<&DatasetLoadTimingRecorder>) {
        let Some(timing) = timing else {
            return;
        };
        for (phase, total_ns) in [
            ("rb_delta_resolve", self.resolve),
            ("rb_delta_compile_body", self.compile),
            ("rb_delta_wires", self.wires),
            ("rb_delta_program_push", self.push),
            ("rb_delta_probe", self.probe),
            ("rb_delta_request_new", self.request_new),
            ("rb_delta_handles", self.handles),
            ("rb_delta_compiler_new", self.compiler_new),
            ("rb_delta_prompts", self.prompts),
        ] {
            timing.record_accumulated(phase, total_ns);
        }
    }
}

/// Collapse per-shard results in shard order.
///
/// Rayon's `collect::<Result<Vec<_>>>` reports whichever shard's error it
/// surfaces first, so the failure message depended on scheduling. The serial
/// path always reported the first error in conversation order; collecting the
/// results in shard order and folding them in that same order restores it.
fn in_shard_order<T>(results: Vec<Result<T>>) -> Result<Vec<T>> {
    results.into_iter().collect()
}

/// Debug-only witness that each shard is paired with its own relocation.
///
/// Every shard numbers its content layers from the same `write_layer` with
/// local indices from zero, so shard-local handles collide across shards and a
/// relocation paired with the wrong shard would still resolve. The mapped node
/// carries the shard's own typed metadata, so a mispairing is caught here
/// instead of publishing another shard's content under this one's identity.
#[cfg(debug_assertions)]
#[expect(
    clippy::expect_used,
    reason = "debug-only witness: a missing node or relocation is the broken pairing it exists to catch"
)]
fn debug_assert_shards_paired_with_their_content(
    shards: &[DeltaShard],
    relocations: &[aiperf_core::segment_store::StoreRelocation],
    merged: &aiperf_core::segment_store::LayeredSegmentBuilder,
    write_layer: u32,
) {
    debug_assert_eq!(shards.len(), relocations.len());
    for (index, (shard, relocation)) in shards.iter().zip(relocations).enumerate() {
        for handle in shard.store.owned_handles(write_layer) {
            let source = shard
                .store
                .required_node(handle)
                .expect("shard content node is readable");
            let mapped = relocation
                .handle(handle)
                .expect("shard relocation covers every owned node");
            let target = merged
                .required_node(mapped)
                .expect("relocated node is readable");
            debug_assert_eq!(
                target.metadata, source.metadata,
                "shard {index} was paired with another shard's relocation"
            );
        }
    }
}

/// Debug-only witness that each shard's remap covers exactly its own arena.
///
/// Program ids are layer/local pairs and every shard writes into the same
/// program layer, so a remap paired with the wrong shard would still resolve
/// every id. Its size and coverage are the shard's own, so a mispairing that
/// changes the node count is caught here.
#[cfg(debug_assertions)]
fn debug_assert_remap_covers_its_own_arena(
    index: usize,
    arena: &ProgramArena,
    remap: &HashMap<ProgramId, ProgramId>,
) {
    debug_assert_eq!(
        remap.len(),
        arena.len() + 1,
        "shard {index} was paired with another shard's program remap"
    );
    for id in arena.ids() {
        debug_assert!(
            remap.contains_key(&id),
            "shard {index}'s remap is missing its own program"
        );
    }
}

/// Resolve one shard-local program id in the merged arena.
fn remap_id(remap: &HashMap<ProgramId, ProgramId>, id: ProgramId) -> Result<ProgramId> {
    remap.get(&id).copied().ok_or_else(|| {
        DatasetError::Validation("delta program is missing from the merged arena".into())
    })
}

/// Move one conversation's entries into the spec loop's shape, remapping its
/// arena-local program ids when the work came from a private shard arena.
fn into_completed(
    conversation: DeltaConversation,
    remap: Option<&HashMap<ProgramId, ProgramId>>,
) -> Result<DeltaCompleted> {
    let mut pending = Vec::with_capacity(conversation.pending.len());
    for entry in conversation.pending {
        let (id, authored_id, lineage) = match remap {
            Some(remap) => (
                remap_id(remap, entry.id)?,
                entry
                    .authored_id
                    .map(|id| remap_id(remap, id))
                    .transpose()?,
                ContextLineage::new(
                    remap_id(remap, entry.lineage.root())?,
                    entry.lineage.first_turn(),
                ),
            ),
            None => (entry.id, entry.authored_id, entry.lineage),
        };
        pending.push((
            entry.envelope,
            id,
            authored_id,
            entry.field,
            lineage,
            entry.reply_count,
            entry.current_turn_boundary,
        ));
    }
    Ok((
        conversation.position,
        pending,
        conversation.specs,
        conversation.authored_ok,
    ))
}

impl DeltaShardSpec<'_> {
    /// Compile every eligible conversation, split into contiguous shards.
    ///
    /// Shards are contiguous runs of the eligible list, so merging them in shard
    /// order reproduces the serial conversation order exactly. The shard count is
    /// a function of the corpus alone (see [`DELTA_SHARD_TARGET`]), so the
    /// published layer layout does not depend on the host.
    fn compile_shards(&self, positions: &[usize]) -> Result<Vec<DeltaShard>> {
        use rayon::prelude::*;
        let shard_count = delta_shard_count(positions.len());
        let ranges: Vec<std::ops::Range<usize>> = (0..shard_count)
            .map(|shard| {
                let start = positions.len() * shard / shard_count;
                let end = positions.len() * (shard + 1) / shard_count;
                start..end
            })
            .filter(|range| !range.is_empty())
            .collect();
        // Shard results are folded in shard order, so a shard can only stop once
        // an earlier one has failed. Without this, a bad wire in the first shard
        // still made every remaining shard compile to completion before the
        // first error in source order was reported; the serial path never
        // compiled past that conversation at all.
        let cancel = ShardCancel::new();
        let shards = ranges
            .par_iter()
            .enumerate()
            .map(|(index, range)| {
                let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::over(
                    Arc::clone(&self.base_store),
                )?;
                // `base_store` is a published snapshot, not a `freeze`, so its
                // next layer is `self.write_layer` and the shard's content writer
                // starts there too. That is what lets the program writer below
                // share the content layer's ordinal: a node's
                // `min_reachable_layer` is the minimum of its program layer and
                // every item's content layer, and the merge re-derives it on
                // import, but keeping the two equal avoids a phantom layer.
                debug_assert_eq!(store.write_layer(), self.write_layer);
                // The private program writer starts empty at the content writer's
                // layer ordinal. Starting from an empty arena rather than a clone of
                // the base arena is what keeps the merge from re-importing the
                // base's nodes: the import walks `source.ids()`, which would
                // otherwise include every program an earlier pass already published.
                let mut builder =
                    ProgramBuilder::over(Arc::new(ProgramArena::default()), self.write_layer)?;
                let work = match self.compile_into(
                    &mut store,
                    &mut builder,
                    &positions[range.clone()],
                    Some((&cancel, index)),
                ) {
                    Ok(work) => work,
                    Err(error) => {
                        cancel.record_failure(index);
                        return Err(error);
                    }
                };
                Ok(DeltaShard {
                    store: store.freeze()?,
                    programs: builder.finish(),
                    conversations: work.conversations,
                    counts: work.counts,
                    spans: work.spans,
                })
            })
            .collect::<Vec<_>>();
        in_shard_order(shards)
    }

    /// Compile one contiguous run of conversations into the given owners.
    ///
    /// `cancel` is the shard's own ordinal paired with the fan-out's shared
    /// cancellation state. A run stops at a conversation boundary once an
    /// earlier shard has failed; the serial path passes `None` and always runs
    /// to the end.
    fn compile_into(
        &self,
        store: &mut aiperf_core::segment_store::LayeredSegmentBuilder,
        builder: &mut ProgramBuilder,
        positions: &[usize],
        cancel: Option<(&ShardCancel, usize)>,
    ) -> Result<DeltaWork> {
        let mut conversations = Vec::new();
        let mut counts = super::PassCounts::default();
        let mut resolve_acc = super::SpanAcc::new(self.timing, "rb_delta_resolve");
        let mut compile_acc = super::SpanAcc::new(self.timing, "rb_delta_compile_body");
        let mut wires_acc = super::SpanAcc::new(self.timing, "rb_delta_wires");
        let mut push_acc = super::SpanAcc::new(self.timing, "rb_delta_program_push");
        // The remainder between the named regions: the per-turn shape probes,
        // the request construction, the message-handle lookup, and the
        // per-conversation compiler. Without these the pass leaves ~19% of its
        // own span unattributed.
        let mut probe_acc = super::SpanAcc::new(self.timing, "rb_delta_probe");
        let mut request_new_acc = super::SpanAcc::new(self.timing, "rb_delta_request_new");
        let mut handles_acc = super::SpanAcc::new(self.timing, "rb_delta_handles");
        let mut compiler_new_acc = super::SpanAcc::new(self.timing, "rb_delta_compiler_new");
        // Prompt resolution is the largest unbracketed term left in this pass:
        // two `resolve_prompt` calls per conversation, outside the turn
        // resolver.
        let mut prompts_acc = super::SpanAcc::new(self.timing, "rb_delta_prompts");
        for &position in positions {
            // An earlier shard has already failed, so this shard's remaining
            // conversations cannot change the reported error and its output is
            // dropped by the order-preserving fold. Stop here rather than
            // compiling the whole shard for nothing.
            if cancel.is_some_and(|(cancel, index)| cancel.cancelled(index)) {
                break;
            }
            let conversation = &self.dataset.conversations[position];
            let mode = self.dataset.context_mode(conversation);
            prompts_acc.start();
            let system = resolve_prompt(store, conversation.system)?.map(Arc::<str>::from);
            let user_context = resolve_prompt(store, conversation.user_context)?;
            prompts_acc.stop();
            let mut context_tokens = 0_u64;
            compiler_new_acc.start();
            for handle in [conversation.system, conversation.user_context]
                .into_iter()
                .flatten()
            {
                if let Some(count) = store.required_node(handle)?.token_count() {
                    context_tokens = add_tokens(context_tokens, count as u64)?;
                }
            }
            let mut compiler = ContextCompiler::new(builder, ProgramId::EMPTY, mode)?;
            compiler_new_acc.stop();
            counts.conversations += 1;
            counts.compiler_new += 1;
            let mut tokens = 0_u64;
            let mut images = 0_u32;
            let mut latest_tools = None;
            let mut latest_system = None;
            let mut latest_tool_tokens = 0;
            // Whether the current lineage root merged the host system prompt
            // into its leading `system` item; see the `host_system` below.
            let mut lineage_root_merged = false;
            // Retain the endpoint's configured-prompt metadata independently of
            // descendant envelope suppression and automatic-chain eligibility.
            let mut lineage_system_prompt = None;
            // Whether Messages moved the lineage root's authored system prefix
            // into the envelope shared by this root and its descendants.
            let mut lineage_root_hoisted = false;
            let mut pending = Vec::with_capacity(conversation.turns.len());
            let mut result_specs = Vec::with_capacity(conversation.turns.len());
            // The authored projection for `inputs.json` compiles the same
            // per-turn body whenever its `PreparedRequest` is identical to
            // this pass's. Track that for every turn: a single mismatch, an
            // early exit, or an inherited tool/system attribute leaves the
            // whole conversation to the request pass, whose program nodes
            // deduplicate against anything built here and discarded.
            let mut authored_ok = self.dataset.metadata.needs_authored_input_programs
                && !conversation.has_live_delta_rows
                && conversation
                    .turns
                    .iter()
                    .all(|turn| turn.endpoint.as_deref() == self.binding)
                && !conversation
                    .turns
                    .iter()
                    .any(|turn| turn.tools.is_some() || turn.raw_system.is_some());
            let mut authored_compiler = if authored_ok {
                Some(ContextCompiler::new(
                    builder,
                    ProgramId::EMPTY,
                    ConversationContextMode::MessageArrayWithResponses,
                )?)
            } else {
                None
            };
            for (index, turn) in conversation.turns.iter().enumerate() {
                // A later uncounted row must not discard already-valid programs.
                // Stop before it: unknown counts remain formatter-time errors,
                // never a zero-token compiled request.
                let Some(input_tokens) = turn.input_tokens else {
                    break;
                };
                probe_acc.start();
                let has_results = turn_has_tool_results(store, turn)?;
                let live_results = has_results
                    && conversation.has_live_delta_rows
                    && self.policy.patches_live_results();
                let patch_results = live_results && index != 0;
                let historical_results = live_results && index == 0;
                let unlowerable = raw_body_handle(turn, store)?.is_some()
                    || token_ids_handle(turn, store)?.is_some()
                    || u32::try_from(index).map_or(true, |index| index >= SOURCE_ORDINAL_LIMIT);
                probe_acc.stop();
                if unlowerable {
                    break;
                }
                counts.turns += 1;
                let root = index == 0 || turn.reset_context;
                resolve_acc.start();
                let mut resolved = resolve_precompute_turn(store, turn, true)?;
                resolve_acc.stop();
                // `skip_lowered_content` only changes the resolved turn when the
                // turn actually carries lowered content; record that before the
                // live-row rewrite below replaces `lowered`.
                let lowered_present = resolved.lowered.is_some();
                let mut live_messages = None;
                if conversation.has_live_delta_rows
                    && let Some(messages) = resolved.raw_messages.take()
                {
                    // Live history uses exact authored message serialization,
                    // rather than the dialect's ordinary replay conversion.
                    if index == 0
                        && messages
                            .first()
                            .and_then(|message| message.get("role"))
                            .and_then(serde_json::Value::as_str)
                            == Some("system")
                    {
                        resolved.role = Some("system".into());
                    }
                    resolved.lowered = Some(
                        messages
                            .iter()
                            .map(|message| serde_json::to_vec(message).map(bytes::Bytes::from))
                            .collect::<serde_json::Result<_>>()?,
                    );
                    live_messages = Some(messages);
                }
                // Historical IDs are not remapped, but malformed IDs must still
                // reach the ordinary dispatch-time validation boundary.
                if historical_results
                    && !live_messages
                        .as_deref()
                        .is_some_and(live_results::historical_ids_valid)
                {
                    break;
                }
                if let Some(tools) = resolved.raw_tools.as_ref() {
                    latest_tools = Some(tools.clone());
                }
                resolved.raw_tools = latest_tools.clone();
                if let Some(system) = resolved.raw_system.as_ref() {
                    latest_system = Some(system.clone());
                }
                resolved.raw_system = latest_system.clone();
                if turn.tools.is_some() {
                    latest_tool_tokens = turn.tool_tokens;
                }
                if root {
                    // An empty authored root could let a later reply decide
                    // first-role folding. Keep that case on ordinary formatting.
                    // Only the emptiness answer is needed here — the wires are
                    // discarded and `compile_body_program` recomputes them — so
                    // ask the shape instead of rendering and encoding them.
                    if let Some(wires) = resolved.lowered.as_ref() {
                        if wires.is_empty() {
                            break;
                        }
                    } else {
                        counts.root_probe_fast += 1;
                        if self.lowerer.lower_turn_is_empty(&resolved) {
                            break;
                        }
                    }
                    tokens = 0;
                    images = 0;
                    lineage_root_merged =
                        system.as_deref().is_some_and(|system| !system.is_empty())
                            && self.policy.merges_host_system_into_leading_item(
                                std::slice::from_ref(&resolved),
                            );
                    lineage_root_hoisted = self.policy.hoists_leading_system_messages()
                        && emitted_turn_starts_with_system(&resolved);
                }
                let turns = [resolved];
                // Messages hoists only the accumulated history's leading system
                // prefix. A per-turn envelope would incorrectly promote a later
                // turn's system messages and remove them from the message array.
                // Descendant envelopes also cannot reconstruct the root's hoisted
                // blocks from their own turns. Keep both shapes on whole-history
                // formatting; a reset root establishes a fresh lineage above.
                if !root
                    && self.policy.hoists_leading_system_messages()
                    && (lineage_root_hoisted || emitted_turn_starts_with_system(&turns[0]))
                {
                    break;
                }
                // A per-turn program is formatted alone, so its carrier decision
                // sees only this turn. When the lineage root did not merge, the
                // request-level carrier is `instructions`, but a non-root turn
                // that leads with a `system` item would merge into it instead —
                // and the next turn's envelope would then add `instructions` on
                // top of the merged item. Leave such a lineage on ordinary
                // formatting, which formats the whole history at once.
                //
                // Only a configured, non-empty prompt can merge; without one the
                // turn keeps its compiled program instead of losing it for every
                // later turn.
                if !root
                    && !lineage_root_merged
                    && system.as_deref().is_some_and(|system| !system.is_empty())
                    && self
                        .policy
                        .merges_host_system_into_leading_item(std::slice::from_ref(&turns[0]))
                {
                    break;
                }
                // Responses carries the verbatim prompt either as top-level
                // `instructions` or merged into the accumulated history's
                // leading `system` item. The decision is request-level, so a
                // non-root turn must follow the lineage root: when the root
                // merged, its compiled wire already carries the prompt and
                // passing it again would duplicate it.
                let host_system = if !root && lineage_root_merged {
                    None
                } else {
                    (root || !self.policy.folds_host_system())
                        .then_some(system.as_ref())
                        .flatten()
                };
                request_new_acc.start();
                // The authored projection always passes the conversation's
                // system and user-context slots, and resolves without
                // `skip_lowered_content`. Reuse is only valid when this turn's
                // dispatch request passes exactly those slots over the same
                // resolved turn.
                if authored_ok {
                    let dispatch_user = root.then_some(user_context.as_deref()).flatten();
                    authored_ok = !lowered_present
                        && host_system == system.as_ref()
                        && dispatch_user == user_context.as_deref();
                    if !authored_ok {
                        authored_compiler = None;
                    }
                }
                let request = PreparedRequest::new(
                    self.model,
                    &turns,
                    host_system.cloned(),
                    root.then_some(user_context.as_deref()).flatten(),
                    CreditPhase::Profiling,
                    None,
                    None,
                    Some(conversation.session_id.as_str()),
                );
                request_new_acc.stop();
                counts.request_new += 1;
                compile_acc.start();
                counts.compile_body += 1;
                let Ok(compiled) = self.endpoint.compile_body_program(&request) else {
                    compile_acc.stop();
                    break;
                };
                compile_acc.stop();
                request_new_acc.start();
                let Some(image_count) = compiled.image_count(self.endpoint) else {
                    request_new_acc.stop();
                    break;
                };
                let aiperf_core::endpoints::registry::PreparedBodyCompilation::Messages {
                    envelope,
                    field,
                    wires,
                    mut current_turn_boundary,
                    ..
                } = compiled
                else {
                    request_new_acc.stop();
                    break;
                };
                if let Some(boundary) = current_turn_boundary.as_mut() {
                    if root {
                        lineage_system_prompt = boundary.historical_system_prompt.clone();
                    } else if boundary.historical_system_prompt.is_none() {
                        // A headless authored continuation can discard the root's
                        // merged system item even for recorded contexts, which do
                        // not retain a live automatic-chain prompt. Keep the root's
                        // shared prompt bytes so that rewrite can restore it.
                        boundary.historical_system_prompt = lineage_system_prompt.clone();
                    }
                }
                let specs = if patch_results {
                    live_messages
                        .as_deref()
                        .map(live_results::compile_specs)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let mut patches = vec![None; wires.len()];
                request_new_acc.stop();
                if patch_results {
                    if u32::try_from(wires.len()).is_err()
                        || wires.iter().any(|wire| u32::try_from(wire.len()).is_err())
                    {
                        break;
                    }
                    let Some(messages) = live_messages
                        .as_deref()
                        .filter(|messages| messages.len() == wires.len())
                    else {
                        break;
                    };
                    let mut ordinal = 0;
                    let mut verified = true;
                    for (position, (message, wire)) in messages.iter().zip(&wires).enumerate() {
                        if let Some(message) = message
                            .as_object()
                            .filter(|message| is_tool_result_item(message))
                        {
                            let Some(span) = live_results::id_span(wire, message) else {
                                verified = false;
                                break;
                            };
                            patches[position] = Some(
                                span.map(|range| Hole {
                                    range: range.start as u32..range.end as u32,
                                    value: ordinal,
                                })
                                .into_iter()
                                .collect::<Vec<_>>(),
                            );
                            ordinal += 1;
                        }
                    }
                    if !verified {
                        break;
                    }
                }
                handles_acc.start();
                let message_handles = crate::dataset::request::body_message_handles(turn, store)?;
                handles_acc.stop();
                counts.body_handles += 1;
                let mut views = Vec::with_capacity(wires.len());
                wires_acc.start();
                for (position, (wire, holes)) in wires.into_iter().zip(patches).enumerate() {
                    counts.intern_wire += 1;
                    let wire = super::request_programs::intern_message_wire_counted(
                        store,
                        &message_handles,
                        position,
                        &wire,
                        &mut counts.intern_candidates,
                    )?;
                    views.push(if let Some(holes) = holes {
                        PromptItem::Patched {
                            wire,
                            holes: holes.into_boxed_slice(),
                            from: SpliceKey(RESULT_SOURCE_TAG | index as u32),
                        }
                    } else {
                        PromptItem::Seg(wire)
                    });
                }
                wires_acc.stop();
                result_specs.push(specs);
                tokens = add_tokens(tokens, input_tokens)?;
                images = images.checked_add(image_count).ok_or_else(|| {
                    DatasetError::Validation("linear image count overflow".into())
                })?;
                let total = add_tokens(add_tokens(tokens, context_tokens)?, latest_tool_tokens)?;
                push_acc.start();
                counts.program_push += 1;
                let id = compiler.push(
                    builder,
                    store,
                    &CompiledTurn {
                        wires: &views,
                        reset: turn.reset_context,
                        tokens: total,
                        images,
                    },
                )?;
                push_acc.stop();
                let lineage = compiler.lineage();
                // The authored projection is the same per-turn message array
                // without reply splices or token counts. `views` carries only
                // `Seg` items here because live-delta conversations are never
                // shared, so it can be pushed unchanged into the authored
                // compiler's accumulating message-array program.
                let authored_id = match authored_compiler.as_mut() {
                    Some(authored) => Some(authored.push(
                        builder,
                        store,
                        &CompiledTurn {
                            wires: &views,
                            reset: false,
                            tokens: 0,
                            images: 0,
                        },
                    )?),
                    None => None,
                };
                // Each turn is formatted alone, so the endpoint records the
                // current turn's own items as a tail count. That count is
                // invariant under the compiled body's accumulating reply
                // splices, so it needs no offset here.
                pending.push(DeltaPending {
                    envelope,
                    id,
                    authored_id,
                    field,
                    lineage,
                    reply_count: if mode == ConversationContextMode::DeltasWithoutResponses {
                        index - lineage.first_turn()
                    } else {
                        0
                    },
                    current_turn_boundary,
                });
            }
            if !pending.is_empty() {
                let specs = result_specs
                    .iter()
                    .any(|specs| !specs.is_empty())
                    .then(|| Arc::new(result_specs));
                // A partially compiled conversation has no complete authored
                // projection, so the request pass rebuilds it end to end.
                let authored_ok = authored_ok && pending.len() == conversation.turns.len();
                conversations.push(DeltaConversation {
                    position,
                    pending,
                    specs,
                    authored_ok,
                });
            }
        }
        let spans = DeltaSpanNanos {
            resolve: resolve_acc.total_ns(),
            compile: compile_acc.total_ns(),
            wires: wires_acc.total_ns(),
            push: push_acc.total_ns(),
            probe: probe_acc.total_ns(),
            request_new: request_new_acc.total_ns(),
            handles: handles_acc.total_ns(),
            compiler_new: compiler_new_acc.total_ns(),
            prompts: prompts_acc.total_ns(),
        };
        Ok(DeltaWork {
            conversations,
            counts,
            spans,
        })
    }
}

fn add_tokens(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| DatasetError::Validation("linear token count overflow".into()))
}

/// Whether one resolved turn's emitted message prefix has a system role.
/// Lowered wires and raw arrays take the same precedence as endpoint rendering.
fn emitted_turn_starts_with_system(turn: &aiperf_core::endpoints::models::Turn) -> bool {
    #[derive(serde::Deserialize)]
    struct RoleProbe<'a> {
        role: Option<&'a str>,
    }

    if let Some(wires) = turn.lowered.as_ref() {
        return wires.first().is_some_and(|wire| {
            serde_json::from_slice::<RoleProbe>(wire)
                .ok()
                .and_then(|probe| probe.role)
                == Some("system")
        });
    }
    if let Some(messages) = turn.raw_messages.as_ref() {
        return messages.first().is_some_and(|message| {
            message.get("role").and_then(serde_json::Value::as_str) == Some("system")
        });
    }
    turn.role.as_deref() == Some("system")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::model::{Conversation, Turn};
    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig, TurnMessageLowerer};
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use bytes::Bytes;

    #[test]
    fn counted_prefix_survives_a_later_unknown_token_count() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::model::exchange::endpoint::Overrides;

        for dialect in ["chat", "messages", "responses"] {
            for mode in [
                ConversationContextMode::DeltasWithResponses,
                ConversationContextMode::DeltasWithoutResponses,
                ConversationContextMode::MessageArrayWithResponses,
                ConversationContextMode::MessageArrayWithoutResponses,
            ] {
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &RegistryId::new(dialect).unwrap(),
                        RawEndpointConfig::default(),
                    )
                    .unwrap();
                let mut store = LayeredSegmentBuilder::new();
                let mut conversation = Conversation::new("partial-program");
                let mut snapshot = Vec::new();
                for (index, input_tokens) in [Some(1), Some(2), None].into_iter().enumerate() {
                    let message =
                        serde_json::json!({"role":"user","content":format!("turn {index}")});
                    snapshot.push(message.clone());
                    let messages = match mode {
                        ConversationContextMode::MessageArrayWithResponses
                        | ConversationContextMode::MessageArrayWithoutResponses => snapshot.clone(),
                        _ => vec![message],
                    };
                    let wire = serde_json::to_vec(&messages).unwrap();
                    conversation.turns.push(Turn {
                        raw_messages: Some(store.intern_raw(Bytes::from(wire)).unwrap()),
                        input_tokens,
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
                let reference = dataset.clone();
                dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                let programs = dataset.request_programs.as_ref().unwrap();
                for index in 0..2 {
                    assert!(programs.profile(0, index).is_some_and(|entry| matches!(
                        entry.plan,
                        aiperf_core::segment_store::program::RequestPlan::Program { .. }
                    )));
                }
                assert!(!programs.profile(0, 2).is_some_and(|entry| matches!(
                    entry.plan,
                    aiperf_core::segment_store::program::RequestPlan::Program { .. }
                )));
                let mut actual =
                    ConversationSession::new(Arc::new(dataset), SessionId::from("partial-program"))
                        .unwrap();
                let mut expected = ConversationSession::new(
                    Arc::new(reference),
                    SessionId::from("partial-program"),
                )
                .unwrap();
                for index in 0..3 {
                    actual.advance_to(index).unwrap();
                    expected.advance_to(index).unwrap();
                    let materialize = |session: &ConversationSession| {
                        session.materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            CreditPhase::Profiling,
                            &Overrides::new(),
                            None,
                        )
                    };
                    match (materialize(&actual), materialize(&expected)) {
                        (Ok(left), Ok(right)) if index < 2 => {
                            assert_eq!(left.body.to_wire().unwrap(), right.body.to_wire().unwrap());
                            assert_eq!(left.input_tokens, right.input_tokens);
                        }
                        (Err(left), Err(right)) if index == 2 => {
                            assert_eq!(left.to_string(), right.to_string());
                            assert!(
                                left.to_string()
                                    .contains("missing a composed input token count")
                            );
                        }
                        (left, right) => {
                            panic!("{dialect} {mode:?} {index}: {left:?} != {right:?}")
                        }
                    }
                    if index < 2 && actual.should_capture_response() {
                        let reply = aiperf_core::endpoints::models::Turn {
                            raw_messages: Some(vec![serde_json::json!({
                                "role":"assistant", "content":"reply",
                            })]),
                            ..Default::default()
                        };
                        actual.capture_response(reply.clone(), 1, Some(0)).unwrap();
                        expected.capture_response(reply, 1, Some(0)).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn reset_window_selects_new_lineage_root_and_continuations_share_it() {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("windowed");
        for index in 0..3 {
            let messages = serde_json::json!([{"role":"user","content":format!("turn {index}")}]);
            let wire = serde_json::to_vec(&messages).unwrap();
            conversation.turns.push(Turn {
                raw_messages: Some(store.intern_raw(Bytes::from(wire)).unwrap()),
                input_tokens: Some(1),
                reset_context: index == 1,
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let programs = dataset.request_programs.as_ref().unwrap();
        let first = programs.profile(0, 0).unwrap().lineage().unwrap();
        let branch = programs.profile(0, 1).unwrap().lineage().unwrap();
        let next = programs.profile(0, 2).unwrap().lineage().unwrap();
        // The branch/replacement turn roots its own window; the continuation
        // shares that lineage, so no earlier reply splices are addressable.
        assert_eq!(first.first_turn(), 0);
        assert_eq!(branch.first_turn(), 1);
        assert_eq!(next, branch);
        assert_ne!(branch.root(), first.root());
        // The lineage root is the window root request's compiled program
        // identity, not a flag or a turn-index alias.
        let aiperf_core::segment_store::program::RequestPlan::Program { program, .. } =
            programs.profile(0, 1).unwrap().plan
        else {
            panic!("expected program")
        };
        assert_eq!(branch.root(), program);
        assert_eq!(programs.profile(0, 1).unwrap().reply_first, 1);
        assert_eq!(programs.profile(0, 1).unwrap().reply_count, 0);
        assert_eq!(programs.profile(0, 2).unwrap().reply_first, 1);
        assert_eq!(programs.profile(0, 2).unwrap().reply_count, 1);
    }

    #[test]
    fn recorded_chat_tool_results_use_programs_without_bypassing_id_validation() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::segment_store::body_plan::RequestBody;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        for captured_id in ["recorded-call", "different-call"] {
            let mut store = LayeredSegmentBuilder::new();
            let mut conversation = Conversation::new("recorded-tool");
            for (index, messages) in [
                serde_json::json!([{"role":"user","content":"start"}]),
                serde_json::json!([{
                    "role":"tool", "tool_call_id":"recorded-call", "content":"result"
                }]),
                serde_json::json!([{"role":"user","content":"new window"}]),
                serde_json::json!([{
                    "role":"tool", "tool_call_id":"recorded-call", "content":"stale result"
                }]),
            ]
            .into_iter()
            .enumerate()
            {
                conversation.turns.push(Turn {
                    raw_messages: Some(
                        store
                            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                            .unwrap(),
                    ),
                    input_tokens: Some(1),
                    reset_context: index == 2,
                    ..Turn::default()
                });
            }
            let mut dataset = Dataset::new(
                vec![conversation],
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap();
            let reference = dataset.clone();
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            // Dispatch must use compiled wires and validation metadata even
            // after the authored message handles are no longer available.
            for turn in &mut Arc::make_mut(&mut dataset.conversations)[0].turns {
                turn.raw_messages = None;
            }
            assert!(
                aiperf_core::host_probe::memory_footprint::MemoryFootprintSource::memory_footprint(
                    &dataset
                )
                .components
                .iter()
                .all(|row| !row.name.starts_with("dataset.body_plan"))
            );
            for index in 0..4 {
                assert!(matches!(
                    dataset
                        .request_programs
                        .as_ref()
                        .unwrap()
                        .profile(0, index)
                        .unwrap()
                        .plan,
                    aiperf_core::segment_store::program::RequestPlan::Program { .. }
                ));
            }
            let mut actual =
                ConversationSession::new(Arc::new(dataset), SessionId::from("recorded-tool"))
                    .unwrap();
            let mut expected =
                ConversationSession::new(Arc::new(reference), SessionId::from("recorded-tool"))
                    .unwrap();
            let materialize = |session: &ConversationSession, phase| {
                session.materialize_prepared(
                    &EndpointRequestMaterializer,
                    endpoint.as_ref(),
                    "model",
                    phase,
                    &Overrides::new(),
                    None,
                )
            };
            actual.advance_to(0).unwrap();
            expected.advance_to(0).unwrap();
            for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                let left = materialize(&actual, phase).unwrap();
                let right = materialize(&expected, phase).unwrap();
                assert!(matches!(&left.body, RequestBody::Views(_)));
                assert_eq!(left.body.to_wire().unwrap(), right.body.to_wire().unwrap());
            }
            let mut reply = aiperf_core::endpoints::models::Turn {
                raw_messages: Some(vec![serde_json::json!({
                    "role":"assistant", "content":null,
                    "tool_calls":[{
                        "id":captured_id, "type":"function",
                        "function":{"name":"tool", "arguments":"{}"}
                    }]
                })]),
                ..Default::default()
            };
            reply.lowered = Some(
                ShapeLowerer::for_descriptor_id("chat")
                    .unwrap()
                    .lower_turn(&reply)
                    .unwrap(),
            );
            actual.capture_response(reply.clone(), 2, Some(0)).unwrap();
            expected.capture_response(reply, 2, Some(0)).unwrap();
            actual.advance_to(1).unwrap();
            expected.advance_to(1).unwrap();
            match (
                materialize(&actual, CreditPhase::Profiling),
                materialize(&expected, CreditPhase::Profiling),
            ) {
                (Ok(left), Ok(right)) if captured_id == "recorded-call" => {
                    assert!(matches!(&left.body, RequestBody::Views(_)));
                    assert_eq!(left.body.to_wire().unwrap(), right.body.to_wire().unwrap());
                    assert_eq!(left.input_tokens, right.input_tokens);
                    assert_eq!(left.image_count, Some(0));
                }
                (Err(left), Err(right)) if captured_id != "recorded-call" => {
                    assert_eq!(left.to_string(), right.to_string());
                    assert!(left.to_string().contains("unknown call_id"));
                }
                (left, right) => panic!("prepared={left:?}, reference={right:?}"),
            }
            actual.advance_to(2).unwrap();
            expected.advance_to(2).unwrap();
            let left = materialize(&actual, CreditPhase::Profiling).unwrap();
            let right = materialize(&expected, CreditPhase::Profiling).unwrap();
            assert!(matches!(&left.body, RequestBody::Views(_)));
            assert_eq!(left.body.to_wire().unwrap(), right.body.to_wire().unwrap());
            assert_eq!(left.input_tokens, right.input_tokens);
            let mut reply = aiperf_core::endpoints::models::Turn {
                raw_messages: Some(vec![serde_json::json!({
                    "role":"assistant", "content":"no calls in the new window"
                })]),
                ..Default::default()
            };
            reply.lowered = Some(
                ShapeLowerer::for_descriptor_id("chat")
                    .unwrap()
                    .lower_turn(&reply)
                    .unwrap(),
            );
            actual.capture_response(reply.clone(), 1, Some(0)).unwrap();
            expected.capture_response(reply, 1, Some(0)).unwrap();
            actual.advance_to(3).unwrap();
            expected.advance_to(3).unwrap();
            let left = materialize(&actual, CreditPhase::Profiling).unwrap_err();
            let right = materialize(&expected, CreditPhase::Profiling).unwrap_err();
            assert_eq!(left.to_string(), right.to_string());
            assert!(left.to_string().contains("emitted: (none)"));
        }
    }

    #[test]
    fn recorded_chat_tool_history_warmup_keeps_authored_id_validation() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::segment_store::body_plan::RequestBody;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        for id in [serde_json::json!("recorded-call"), serde_json::Value::Null] {
            let mut store = LayeredSegmentBuilder::new();
            let messages = serde_json::json!([
                {"role":"user", "content":"historical request"},
                {
                    "role":"assistant", "content":null,
                    "tool_calls":[{
                        "id":"recorded-call", "type":"function",
                        "function":{"name":"tool", "arguments":"{}"}
                    }]
                },
                {"role":"tool", "tool_call_id":id, "content":"historical result"}
            ]);
            let mut conversation = Conversation::new("recorded-primer");
            conversation.turns.push(Turn {
                raw_messages: Some(
                    store
                        .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                        .unwrap(),
                ),
                input_tokens: Some(3),
                ..Turn::default()
            });
            let mut dataset = Dataset::new(
                vec![conversation],
                Arc::new(store.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap();
            let reference = dataset.clone();
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            Arc::make_mut(&mut dataset.conversations)[0].turns[0].raw_messages = None;
            assert!(
                dataset
                    .request_programs
                    .as_ref()
                    .unwrap()
                    .warmup(0, 0)
                    .is_some()
            );
            assert!(
                aiperf_core::host_probe::memory_footprint::MemoryFootprintSource::memory_footprint(
                    &dataset
                )
                .components
                .iter()
                .all(|row| !row.name.starts_with("dataset.body_plan"))
            );
            let mut actual =
                ConversationSession::new(Arc::new(dataset), SessionId::from("recorded-primer"))
                    .unwrap();
            let mut expected =
                ConversationSession::new(Arc::new(reference), SessionId::from("recorded-primer"))
                    .unwrap();
            actual.advance_to(0).unwrap();
            expected.advance_to(0).unwrap();
            for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
                let materialize = |session: &ConversationSession| {
                    session.materialize_prepared(
                        &EndpointRequestMaterializer,
                        endpoint.as_ref(),
                        "model",
                        phase,
                        &Overrides::new(),
                        None,
                    )
                };
                match (materialize(&actual), materialize(&expected)) {
                    (Ok(left), Ok(right)) if id.is_string() => {
                        assert!(matches!(&left.body, RequestBody::Views(_)));
                        assert_eq!(left.body.to_wire().unwrap(), right.body.to_wire().unwrap());
                        assert_eq!(left.input_tokens, right.input_tokens);
                        assert_eq!(left.image_count, Some(0));
                    }
                    (Err(left), Err(right)) if id.is_null() => {
                        assert_eq!(left.to_string(), right.to_string());
                        assert!(left.to_string().contains("missing or invalid tool_call_id"));
                    }
                    (left, right) => panic!("{phase:?}: prepared={left:?}, reference={right:?}"),
                }
            }
        }
    }

    #[test]
    fn delta_compilation_builds_only_own_wires_and_reset_windows() {
        for dialect in ["chat", "messages", "responses"] {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new(dialect).unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            for mode in [
                ConversationContextMode::DeltasWithResponses,
                ConversationContextMode::DeltasWithoutResponses,
            ] {
                let mut store = LayeredSegmentBuilder::new();
                let mut conversation = Conversation::new("delta-program");
                for index in 0..64 {
                    let wire = serde_json::to_vec(
                        &serde_json::json!([{"role":"user","content":format!("turn {index}")}]),
                    )
                    .unwrap();
                    let handle = store.intern_raw(Bytes::from(wire)).unwrap();
                    conversation.turns.push(Turn {
                        raw_messages: Some(handle),
                        input_tokens: Some(1),
                        max_tokens: Some(index + 1),
                        reset_context: index == 32,
                        ..Turn::default()
                    });
                }
                // Pin this pass alone: the same pass also compiles the
                // authored projection when `inputs.json` needs it, and those
                // nodes would otherwise be counted here.
                let mut dataset = Dataset::new(
                    vec![conversation],
                    Arc::new(store.freeze().unwrap()),
                    Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                    "sequential",
                    mode,
                )
                .unwrap()
                .without_authored_input_programs();
                let mut context = CompileContext::new(&dataset).unwrap();
                dataset
                    .compile_delta_programs(endpoint.as_ref(), "model", None, &mut context, None)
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
                assert_eq!(arena.node(program).unwrap().counts.tokens, 32);
                assert_eq!(last.reply_first, 32);
                assert_eq!(
                    last.reply_count,
                    if mode == ConversationContextMode::DeltasWithoutResponses {
                        31
                    } else {
                        0
                    }
                );
                assert_eq!(
                    arena.item_count(),
                    if mode == ConversationContextMode::DeltasWithoutResponses {
                        126
                    } else {
                        64
                    }
                );
            }
        }
    }

    /// Without a configured system prompt nothing can merge into a leading
    /// `system` item, so a non-root Responses turn that authors one must keep
    /// its compiled program instead of falling back to ordinary formatting for
    /// the rest of the lineage.
    #[test]
    fn responses_delta_keeps_programs_for_a_system_leading_turn_without_a_prompt() {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("responses").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("no-prompt-system-leading");
        for messages in [
            serde_json::json!([{"role":"user","content":"turn 0"}]),
            serde_json::json!([
                {"role":"system","content":"authored"},
                {"role":"user","content":"turn 1"}
            ]),
        ] {
            let wire = serde_json::to_vec(&messages).unwrap();
            conversation.turns.push(Turn {
                raw_messages: Some(store.intern_raw(Bytes::from(wire)).unwrap()),
                input_tokens: Some(1),
                ..Turn::default()
            });
        }
        let mut dataset = Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        let programs = dataset.request_programs.as_ref().unwrap();
        for index in 0..2 {
            assert!(
                programs.profile(0, index).is_some_and(|entry| matches!(
                    entry.plan,
                    aiperf_core::segment_store::program::RequestPlan::Program { .. }
                )),
                "turn {index} must keep its compiled program"
            );
        }
    }

    /// A recorded delta descendant can chain onto an authored response without
    /// any live session prompt to inherit after trimming the merged root item.
    #[test]
    fn responses_recorded_delta_boundaries_retain_prompt_for_authored_chains() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::segment_store::program::RequestPlan;
        use aiperf_core::transport_http_wire::responses::{
            authored_previous_response_id, with_previous_response_id,
        };

        for has_prompt in [false, true] {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new("responses").unwrap(),
                    RawEndpointConfig {
                        extra: Some(serde_json::Map::from_iter([(
                            "previous_response_id".into(),
                            serde_json::json!("resp_a"),
                        )])),
                        ..RawEndpointConfig::default()
                    },
                )
                .unwrap();
            let mut store = LayeredSegmentBuilder::new();
            let mut conversation = Conversation::new("recorded-authored-chain");
            if has_prompt {
                conversation.system = Some(store.intern_text("system", "HOSTSYS", 1).unwrap());
            }
            for (index, messages) in [
                serde_json::json!([
                    {"role":"system","content":"root system"},
                    {"role":"user","content":"turn 0"}
                ]),
                serde_json::json!([{"role":"user","content":"turn 1"}]),
                serde_json::json!([
                    {"role":"system","content":"later system"},
                    {"role":"user","content":"turn 2"}
                ]),
                serde_json::json!([{"role":"user","content":"turn 3"}]),
            ]
            .into_iter()
            .enumerate()
            {
                conversation.turns.push(Turn {
                    raw_messages: Some(
                        store
                            .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                            .unwrap(),
                    ),
                    // Switch away from the inherited endpoint ID, then back on
                    // the next row. No live response advances these identities.
                    extra_body: (index == 2).then(|| {
                        store
                            .intern_raw(Bytes::from_static(br#"{"previous_response_id":"resp_b"}"#))
                            .unwrap()
                    }),
                    input_tokens: Some(1),
                    ..Turn::default()
                });
            }
            let mut dataset = Dataset::new(
                vec![conversation],
                Arc::new(store.freeze().unwrap()),
                Arc::new(ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithResponses,
            )
            .unwrap();
            let reference = dataset.clone();
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
            for index in 0..4 {
                let entry = dataset
                    .request_programs
                    .as_ref()
                    .unwrap()
                    .profile(0, index)
                    .unwrap();
                assert!(matches!(entry.plan, RequestPlan::Program { .. }));
                assert_eq!(
                    entry
                        .current_turn_boundary
                        .as_ref()
                        .unwrap()
                        .historical_system_prompt
                        .as_deref(),
                    has_prompt.then_some(b"HOSTSYS".as_slice()),
                    "compiled boundary: has_prompt={has_prompt} turn={index}"
                );
            }
            let mut actual = ConversationSession::new(
                Arc::new(dataset),
                SessionId::from("recorded-authored-chain"),
            )
            .unwrap();
            let mut expected = ConversationSession::new(
                Arc::new(reference),
                SessionId::from("recorded-authored-chain"),
            )
            .unwrap();
            assert!(!actual.should_capture_response());
            for index in 0..4 {
                actual.advance_to(index).unwrap();
                expected.advance_to(index).unwrap();
                let materialize = |session: &ConversationSession| {
                    session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            CreditPhase::Profiling,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap()
                };
                let left = materialize(&actual);
                let right = materialize(&expected);
                let wire = left.body.to_wire().unwrap();
                assert_eq!(wire, right.body.to_wire().unwrap());
                assert_eq!(left.current_turn_boundary, right.current_turn_boundary);
                if index == 0 {
                    continue;
                }
                let id = authored_previous_response_id(&wire).unwrap();
                assert_eq!(id, if index == 2 { "resp_b" } else { "resp_a" });
                for prompt_in_stored_history in [false, true] {
                    let continued = with_previous_response_id(
                        &wire,
                        &id,
                        prompt_in_stored_history,
                        left.current_turn_boundary.as_ref(),
                    )
                    .unwrap();
                    let body: serde_json::Value = serde_json::from_slice(&continued.body).unwrap();
                    assert_eq!(body["previous_response_id"], id);
                    let input = body["input"].as_array().unwrap();
                    assert_eq!(input.len(), if index == 2 { 2 } else { 1 });
                    assert_eq!(input.last().unwrap()["content"], format!("turn {index}"));
                    let expected_prompt_count =
                        usize::from(has_prompt && !prompt_in_stored_history);
                    assert_eq!(
                        std::str::from_utf8(&continued.body)
                            .unwrap()
                            .matches("HOSTSYS")
                            .count(),
                        expected_prompt_count,
                        "has_prompt={has_prompt} turn={index} stored={prompt_in_stored_history}"
                    );
                    if index == 2 {
                        assert_eq!(input[0]["role"], "system");
                        assert!(body.get("instructions").is_none());
                    } else if expected_prompt_count == 1 {
                        assert_eq!(body["instructions"], "HOSTSYS");
                    } else {
                        assert!(body.get("instructions").is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn messages_delta_keeps_non_root_system_in_messages() {
        use crate::dataset::model::SessionId;
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::segment_store::body_plan::RequestBody;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("messages").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        for lowered in [false, true] {
            for has_context in [false, true] {
                let mut store = LayeredSegmentBuilder::new();
                let mut conversation = Conversation::new("later-system");
                if has_context {
                    conversation.user_context = Some(
                        store
                            .intern_text("user", Bytes::from_static(b"ctx"), 1)
                            .unwrap(),
                    );
                }
                conversation.turns.push(Turn {
                    raw_messages: Some(
                        store
                            .intern_raw(Bytes::from_static(
                                br#"[{"role":"user","content":"first"}]"#,
                            ))
                            .unwrap(),
                    ),
                    input_tokens: Some(1),
                    ..Turn::default()
                });
                let later = if lowered {
                    let system = store
                        .intern_message(
                            "system",
                            Bytes::from_static(br#"{"role":"system","content":"later"}"#),
                            &[] as &[u32],
                        )
                        .unwrap();
                    let question = store
                        .intern_message(
                            "user",
                            Bytes::from_static(br#"{"role":"user","content":"question"}"#),
                            &[] as &[u32],
                        )
                        .unwrap();
                    Turn {
                        body: vec![system, question].into_iter().collect(),
                        body_is_lowered: true,
                        input_tokens: Some(1),
                        ..Turn::default()
                    }
                } else {
                    Turn {
                        raw_messages: Some(
                            store
                                .intern_raw(Bytes::from_static(
                                    br#"[{"role":"system","content":"later"},{"role":"user","content":"question"}]"#,
                                ))
                                .unwrap(),
                        ),
                        input_tokens: Some(1),
                        ..Turn::default()
                    }
                };
                conversation.turns.push(later);
                let mut dataset = Dataset::new(
                    vec![conversation],
                    Arc::new(store.freeze().unwrap()),
                    Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                    "sequential",
                    ConversationContextMode::DeltasWithoutResponses,
                )
                .unwrap();
                let reference = dataset.clone();
                dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                let cached_dataset = Arc::new(dataset);
                let mut cached = ConversationSession::new(
                    Arc::clone(&cached_dataset),
                    SessionId::from("later-system"),
                )
                .unwrap();
                let mut live =
                    ConversationSession::new(Arc::new(reference), SessionId::from("later-system"))
                        .unwrap();
                cached.advance_to(0).unwrap();
                live.advance_to(0).unwrap();
                let materialize = |session: &ConversationSession| {
                    session
                        .materialize_prepared(
                            &EndpointRequestMaterializer,
                            endpoint.as_ref(),
                            "model",
                            CreditPhase::Profiling,
                            &Overrides::new(),
                            None,
                        )
                        .unwrap()
                };
                let cached_root = materialize(&cached);
                let live_root = materialize(&live);
                assert!(matches!(&cached_root.body, RequestBody::Views(_)));
                assert_eq!(
                    cached_root.body.to_wire().unwrap(),
                    live_root.body.to_wire().unwrap()
                );
                let mut reply = aiperf_core::endpoints::models::Turn {
                    raw_messages: Some(vec![
                        serde_json::json!({"role":"assistant","content":"answer"}),
                    ]),
                    ..Default::default()
                };
                reply.lowered = Some(
                    ShapeLowerer::for_descriptor_id("messages")
                        .unwrap()
                        .lower_turn(&reply)
                        .unwrap(),
                );
                cached.capture_response(reply.clone(), 1, Some(0)).unwrap();
                live.capture_response(reply, 1, Some(0)).unwrap();
                cached.advance_to(1).unwrap();
                live.advance_to(1).unwrap();
                let cached = materialize(&cached);
                let live = materialize(&live);
                assert_eq!(
                    cached.body.to_wire().unwrap(),
                    live.body.to_wire().unwrap(),
                    "lowered={lowered}, has_context={has_context}"
                );
                if let Some(entry) = cached_dataset
                    .request_programs
                    .as_ref()
                    .unwrap()
                    .profile(0, 1)
                {
                    assert!(!matches!(
                        entry.plan,
                        aiperf_core::segment_store::program::RequestPlan::Program { .. }
                    ));
                }
                let body: serde_json::Value =
                    serde_json::from_slice(&cached.body.to_wire().unwrap()).unwrap();
                let mut expected = Vec::new();
                if has_context {
                    expected.push(serde_json::json!({"role":"user","content":"ctx"}));
                }
                expected.extend([
                    serde_json::json!({"role":"user","content":"first"}),
                    serde_json::json!({"role":"assistant","content":"answer"}),
                    serde_json::json!({"role":"system","content":"later"}),
                    serde_json::json!({"role":"user","content":"question"}),
                ]);
                assert_eq!(body["messages"], serde_json::json!(expected));
                assert!(body.get("system").is_none(), "{body}");
            }
        }
    }

    #[test]
    fn messages_delta_descendants_keep_root_hoisted_system() {
        use crate::dataset::model::{ContentGroup, SessionId};
        use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};
        use aiperf_core::model::exchange::endpoint::Overrides;
        use aiperf_core::segment_store::body_plan::RequestBody;
        use aiperf_core::segment_store::segment::MediaKind;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("messages").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        for shape in ["typed", "raw", "lowered"] {
            for has_context in [false, true] {
                for has_host in [false, true] {
                    let mut store = LayeredSegmentBuilder::new();
                    let mut conversation = Conversation::new("system-root-descendant");
                    if has_context {
                        conversation.user_context = Some(
                            store
                                .intern_text("user", Bytes::from_static(b"ctx"), 1)
                                .unwrap(),
                        );
                    }
                    if has_host {
                        conversation.system = Some(
                            store
                                .intern_text("system", Bytes::from_static(b"host"), 1)
                                .unwrap(),
                        );
                    }
                    let raw_system = store
                        .intern_raw(Bytes::from_static(
                            br#"[{"type":"text","text":"raw top","vendor_extension":{"kept":true}}]"#,
                        ))
                        .unwrap();
                    let authored = match shape {
                        "typed" => serde_json::json!({"type":"text","text":"typed root"}),
                        "raw" => serde_json::json!({"type":"text","text":"raw root"}),
                        "lowered" => serde_json::json!({
                            "type":"text",
                            "text":"lowered root",
                            "cache_control":{"type":"ephemeral"}
                        }),
                        _ => panic!("unexpected test case"),
                    };
                    let mut root = match shape {
                        "typed" => {
                            let text = store
                                .intern_text("system", Bytes::from_static(b"typed root"), 1)
                                .unwrap();
                            Turn {
                                role: Some("system".into()),
                                content: vec![ContentGroup {
                                    kind: MediaKind::Text,
                                    name: "".into(),
                                    handles: vec![text].into_iter().collect(),
                                    uuids: Default::default(),
                                    intentional_empty: false,
                                }]
                                .into_iter()
                                .collect(),
                                input_tokens: Some(1),
                                ..Turn::default()
                            }
                        }
                        "raw" => Turn {
                            raw_messages: Some(
                                store
                                    .intern_raw(Bytes::from_static(
                                        br#"[{"role":"system","content":"raw root"},{"role":"user","content":"root question"}]"#,
                                    ))
                                    .unwrap(),
                            ),
                            input_tokens: Some(1),
                            ..Turn::default()
                        },
                        "lowered" => {
                            let system = store
                                .intern_message(
                                    "system",
                                    Bytes::from_static(
                                        br#"{"role":"system","content":[{"type":"text","text":"lowered root","cache_control":{"type":"ephemeral"}}]}"#,
                                    ),
                                    &[] as &[u32],
                                )
                                .unwrap();
                            let question = store
                                .intern_message(
                                    "user",
                                    Bytes::from_static(
                                        br#"{"role":"user","content":"root question"}"#,
                                    ),
                                    &[] as &[u32],
                                )
                                .unwrap();
                            Turn {
                                body: vec![system, question].into_iter().collect(),
                                body_is_lowered: true,
                                input_tokens: Some(1),
                                ..Turn::default()
                            }
                        }
                        _ => panic!("unexpected test case"),
                    };
                    root.raw_system = Some(raw_system);
                    conversation.turns.push(root);
                    conversation.turns.push(Turn {
                        raw_messages: Some(
                            store
                                .intern_raw(Bytes::from_static(
                                    br#"[{"role":"user","content":"next"}]"#,
                                ))
                                .unwrap(),
                        ),
                        input_tokens: Some(1),
                        ..Turn::default()
                    });
                    let mut dataset = Dataset::new(
                        vec![conversation],
                        Arc::new(store.freeze().unwrap()),
                        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                        "sequential",
                        ConversationContextMode::DeltasWithoutResponses,
                    )
                    .unwrap();
                    let reference = dataset.clone();
                    dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
                    let cached_dataset = Arc::new(dataset);
                    let mut cached = ConversationSession::new(
                        Arc::clone(&cached_dataset),
                        SessionId::from("system-root-descendant"),
                    )
                    .unwrap();
                    let mut live = ConversationSession::new(
                        Arc::new(reference),
                        SessionId::from("system-root-descendant"),
                    )
                    .unwrap();
                    cached.advance_to(0).unwrap();
                    live.advance_to(0).unwrap();
                    let materialize = |session: &ConversationSession| {
                        session
                            .materialize_prepared(
                                &EndpointRequestMaterializer,
                                endpoint.as_ref(),
                                "model",
                                CreditPhase::Profiling,
                                &Overrides::new(),
                                None,
                            )
                            .unwrap()
                    };
                    let cached_root = materialize(&cached);
                    let live_root = materialize(&live);
                    // A typed system-only root retains a message wire only through
                    // user context. Raw and lowered roots carry their own question.
                    let root_compiles = has_context || shape != "typed";
                    if root_compiles {
                        assert!(matches!(&cached_root.body, RequestBody::Views(_)));
                    }
                    assert_eq!(
                        cached_root.body.to_wire().unwrap(),
                        live_root.body.to_wire().unwrap()
                    );
                    let mut reply = aiperf_core::endpoints::models::Turn {
                        raw_messages: Some(vec![
                            serde_json::json!({"role":"assistant","content":"answer"}),
                        ]),
                        ..Default::default()
                    };
                    reply.lowered = Some(
                        ShapeLowerer::for_descriptor_id("messages")
                            .unwrap()
                            .lower_turn(&reply)
                            .unwrap(),
                    );
                    cached.capture_response(reply.clone(), 1, Some(0)).unwrap();
                    live.capture_response(reply, 1, Some(0)).unwrap();
                    cached.advance_to(1).unwrap();
                    live.advance_to(1).unwrap();
                    let cached = materialize(&cached);
                    let live = materialize(&live);
                    assert_eq!(
                        cached.body.to_wire().unwrap(),
                        live.body.to_wire().unwrap(),
                        "shape={shape}, has_context={has_context}, has_host={has_host}"
                    );
                    if root_compiles
                        && let Some(entry) = cached_dataset
                            .request_programs
                            .as_ref()
                            .unwrap()
                            .profile(0, 1)
                    {
                        assert!(!matches!(
                            entry.plan,
                            aiperf_core::segment_store::program::RequestPlan::Program { .. }
                        ));
                    }
                    let body: serde_json::Value =
                        serde_json::from_slice(&cached.body.to_wire().unwrap()).unwrap();
                    let mut messages = Vec::new();
                    if has_context {
                        messages.push(serde_json::json!({"role":"user","content":"ctx"}));
                    }
                    if shape != "typed" {
                        messages.push(serde_json::json!({"role":"user","content":"root question"}));
                    }
                    messages.extend([
                        serde_json::json!({"role":"assistant","content":"answer"}),
                        serde_json::json!({"role":"user","content":"next"}),
                    ]);
                    assert_eq!(body["messages"], serde_json::json!(messages));
                    let mut system = Vec::new();
                    if has_host {
                        system.push(serde_json::json!({"type":"text","text":"host"}));
                    }
                    system.extend([
                        serde_json::json!({
                            "type":"text",
                            "text":"raw top",
                            "vendor_extension":{"kept":true}
                        }),
                        authored,
                    ]);
                    assert_eq!(body["system"], serde_json::json!(system));
                }
            }
        }
    }

    /// The corpus the identity witness runs over.
    ///
    /// Deliberately mixes the shapes that could diverge: identical bodies across
    /// conversations (cross-shard content and program dedup), single-turn and
    /// multi-turn conversations, a reset window, a recorded tool result, a
    /// live-row conversation whose later tool result must be patched, and a
    /// conversation bound to a different endpoint (ineligible, so both paths
    /// skip it).
    fn delta_identity_corpus(store: &mut LayeredSegmentBuilder) -> Vec<Conversation> {
        let bodies: Vec<Vec<serde_json::Value>> = vec![
            // Single turn.
            vec![serde_json::json!([{"role":"user","content":"shared body"}])],
            // Multi turn whose first body duplicates conversation 0.
            vec![
                serde_json::json!([{"role":"user","content":"shared body"}]),
                serde_json::json!([{"role":"assistant","content":"first reply"}]),
                serde_json::json!([{"role":"user","content":"second question"}]),
            ],
            // Single turn with a unique body.
            vec![serde_json::json!([{"role":"user","content":"unique body"}])],
            // Multi turn with a reset window and a recorded tool result.
            vec![
                serde_json::json!([{"role":"user","content":"shared body"}]),
                serde_json::json!([{
                    "role":"tool","tool_call_id":"call-1","content":"result"
                }]),
                serde_json::json!([{"role":"user","content":"after reset"}]),
            ],
        ];
        let mut conversations = Vec::new();
        for (index, turns) in bodies.iter().enumerate() {
            let mut conversation = Conversation::new(format!("conv-{index}"));
            for (turn_index, messages) in turns.iter().enumerate() {
                conversation.turns.push(Turn {
                    raw_messages: Some(
                        store
                            .intern_raw(Bytes::from(serde_json::to_vec(messages).unwrap()))
                            .unwrap(),
                    ),
                    input_tokens: Some(1),
                    max_tokens: Some(turn_index as u32 + 1),
                    reset_context: index == 3 && turn_index == 2,
                    ..Turn::default()
                });
            }
            conversations.push(conversation);
        }
        // A live-row conversation: its later tool result is a `Patched` item, the
        // one item shape the other conversations never build. It carries no
        // reset window — `Dataset::new` refuses that combination.
        let mut live = Conversation::new("live-rows");
        live.has_live_delta_rows = true;
        for messages in [
            serde_json::json!([{"role":"user","content":"shared body"}]),
            serde_json::json!([{
                "role":"tool","tool_call_id":"call-live","content":"live result"
            }]),
            serde_json::json!([{"role":"user","content":"after live result"}]),
        ] {
            live.turns.push(Turn {
                raw_messages: Some(
                    store
                        .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                        .unwrap(),
                ),
                input_tokens: Some(1),
                ..Turn::default()
            });
        }
        conversations.push(live);
        // An ineligible conversation — bound to a different endpoint — must be
        // skipped by both paths.
        let mut other = Conversation::new("other-endpoint");
        other.turns.push(Turn {
            raw_messages: Some(
                store
                    .intern_raw(Bytes::from(
                        serde_json::to_vec(&serde_json::json!([
                            {"role":"user","content":"other endpoint"}
                        ]))
                        .unwrap(),
                    ))
                    .unwrap(),
            ),
            input_tokens: Some(1),
            endpoint: Some("other".into()),
            ..Turn::default()
        });
        conversations.push(other);
        conversations
    }

    /// The parallel delta compile must publish exactly the serial result.
    ///
    /// Identity is compared at every point the merge remaps a `ProgramId` — the
    /// dispatched program, the authored projection, and the lineage root — plus
    /// the canonical structural digest of every compiled program (which hashes
    /// the item chain and the exact wire bytes), the composed counts, the reply
    /// window, the published content node count and the arena item count.
    ///
    /// The shard count is pinned rather than taken from the host, so a
    /// single-core runner still exercises cross-shard dedup and the same fixture
    /// proves the merge at every shard count. A second pass runs over the
    /// programs the first pass published, which is the shape of a multi-pass
    /// load: the import then has to dedup against an earlier pass's arena, not
    /// only against the empty base the first pass starts from.
    #[test]
    fn parallel_delta_compile_publishes_identical_programs() {
        for dialect in ["chat", "messages", "responses"] {
            for mode in [
                ConversationContextMode::DeltasWithResponses,
                ConversationContextMode::DeltasWithoutResponses,
            ] {
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &RegistryId::new(dialect).unwrap(),
                        RawEndpointConfig::default(),
                    )
                    .unwrap();
                let mut store = LayeredSegmentBuilder::new();
                let conversations = delta_identity_corpus(&mut store);
                let segments: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
                let base = Dataset::new(
                    conversations.clone(),
                    Arc::clone(&segments),
                    Arc::new(ProgramArena::default()),
                    "sequential",
                    mode,
                )
                .unwrap();
                for shards in [1usize, 2, 3, conversations.len()] {
                    let (serial, _, _) =
                        compile_delta(base.clone(), endpoint.as_ref(), false, shards);
                    let (parallel, _, _) =
                        compile_delta(base.clone(), endpoint.as_ref(), true, shards);
                    assert_eq!(serial, parallel, "{dialect} {mode:?} shards={shards}");
                }
                // The live-row conversation must actually build the `Patched`
                // shape, or this fixture proves nothing about the one item kind
                // that carries a splice key through the merge. Live rows are
                // compiled for every dialect that supports them and patched only
                // where the endpoint patches live results (`chat`).
                let (_, arena, _) = compile_delta(base.clone(), endpoint.as_ref(), false, 1);
                let patched = arena.ids().any(|id| {
                    arena.own_items(id).is_ok_and(|items| {
                        items
                            .iter()
                            .any(|item| matches!(item, PromptItem::Patched { .. }))
                    })
                });
                assert_eq!(
                    patched,
                    dialect == "chat",
                    "{dialect} {mode:?}: expected a patched live row exactly on the \
                     dialect that patches live results"
                );
                // A second pass over the programs and store the first pass
                // published: the import has to dedup against an earlier pass's
                // arena, not only against the empty base above.
                let (_, published, published_segments) =
                    compile_delta(base.clone(), endpoint.as_ref(), false, 1);
                let rebased = Dataset::new(
                    conversations,
                    published_segments,
                    published,
                    "sequential",
                    mode,
                )
                .unwrap();
                for shards in [1usize, 2, 3] {
                    let (serial, _, _) =
                        compile_delta(rebased.clone(), endpoint.as_ref(), false, shards);
                    let (parallel, _, _) =
                        compile_delta(rebased.clone(), endpoint.as_ref(), true, shards);
                    assert_eq!(
                        serial, parallel,
                        "{dialect} {mode:?} rebased shards={shards}"
                    );
                }
            }
        }
    }

    /// The merge publishes exactly one content layer per non-empty shard.
    ///
    /// The shared base is a published snapshot, so a shard's first content
    /// layer is `write_layer` and the merge adopts exactly that layer. A base
    /// built with `freeze` would be equivalent only because sealing an empty
    /// layer is a no-op; a base that carried an extra published layer would
    /// make the merge adopt and re-publish it once per shard, inflating the
    /// archived snapshot without changing content. This pins the layer count so
    /// that regression cannot pass silently.
    #[test]
    fn parallel_merge_publishes_one_content_layer_per_shard() {
        // Plain user turns are eligible for every dialect, so every shard in
        // the range split is non-empty and the expected count is exact.
        const CONVERSATIONS: usize = 5;
        for dialect in ["chat", "messages", "responses"] {
            let endpoint = EndpointRegistry::builtin()
                .unwrap()
                .prepare(
                    &RegistryId::new(dialect).unwrap(),
                    RawEndpointConfig::default(),
                )
                .unwrap();
            for shards in [1usize, 2, 3, 5] {
                let mut store = LayeredSegmentBuilder::new();
                let conversations = (0..CONVERSATIONS)
                    .map(|index| {
                        let mut conversation = Conversation::new(format!("conv-{index}"));
                        for turn in 0..2 {
                            let messages = serde_json::json!([
                                {"role":"user","content":format!("conv {index} turn {turn}")}
                            ]);
                            conversation.turns.push(Turn {
                                raw_messages: Some(
                                    store
                                        .intern_raw(Bytes::from(
                                            serde_json::to_vec(&messages).unwrap(),
                                        ))
                                        .unwrap(),
                                ),
                                input_tokens: Some(1),
                                ..Turn::default()
                            });
                        }
                        conversation
                    })
                    .collect::<Vec<_>>();
                let segments: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
                let base = Dataset::new(
                    conversations,
                    Arc::clone(&segments),
                    Arc::new(ProgramArena::default()),
                    "sequential",
                    ConversationContextMode::DeltasWithoutResponses,
                )
                .unwrap();
                let write_layer = base.segments.snapshot_layout().next_layer;
                let (_, _, published) = compile_delta(base, endpoint.as_ref(), true, shards);
                assert_eq!(
                    published.snapshot_layout().next_layer - write_layer,
                    u32::try_from(shards).unwrap(),
                    "{dialect} shards={shards}: the merge must publish one content layer per shard"
                );
            }
        }
    }

    /// The shard count and the fan-out gate are functions of the corpus alone.
    ///
    /// Every other test in this module forces `DELTA_PARALLEL_OVERRIDE` or
    /// `DELTA_SHARD_COUNT_OVERRIDE`, and both return before the production
    /// functions run. Reverting `delta_shard_count` to `available_parallelism()`
    /// — the exact regression the pin exists to prevent — would leave every one
    /// of them green. This test calls the production functions with the
    /// overrides unset, so it is the only thing standing between the artifact
    /// determinism property and a silent revert.
    #[test]
    fn shard_count_and_fan_out_gate_are_functions_of_the_corpus() {
        assert_eq!(delta_shard_count(1), 1);
        assert_eq!(delta_shard_count(7), 1);
        assert_eq!(delta_shard_count(255), 31);
        assert_eq!(delta_shard_count(256), 32);
        assert_eq!(delta_shard_count(1_000), 125);
        assert_eq!(delta_shard_count(1_000_000), 128);
        assert!(!delta_parallel(255));
        assert!(delta_parallel(256));
    }

    /// The timing record says which delta path produced its phases.
    ///
    /// Both paths publish the same nine `rb_delta_*` phases, but on the fan-out
    /// each is aggregate thread-wall time across the shards and on the serial
    /// path it is a wall-clock interval. A receipt that cannot tell them apart
    /// reads summed per-thread wall intervals as one contiguous interval, so the
    /// record carries the marker. The counters are additive and a load runs one
    /// pass per endpoint binding, so the test pins both the per-pass values and
    /// the two-pass total on one recorder.
    #[test]
    fn the_timing_record_names_the_delta_path() {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let conversations = delta_identity_corpus(&mut store);
        let segments: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
        let base = Dataset::new(
            conversations,
            segments,
            Arc::new(ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithResponses,
        )
        .unwrap();

        for (parallel, expected_parallel, expected_serial, expected_shards) in
            [(false, 0u64, 1u64, 1u64), (true, 1u64, 0u64, 3u64)]
        {
            DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(Some(parallel)));
            DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(Some(3)));
            let recorder = DatasetLoadTimingRecorder::with_now(|| 0);
            let mut dataset = base.clone();
            let mut context = CompileContext::new(&dataset).unwrap();
            dataset
                .compile_delta_programs(
                    endpoint.as_ref(),
                    "model",
                    None,
                    &mut context,
                    Some(&recorder),
                )
                .unwrap();
            DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(None));
            DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(None));
            let timings = recorder.finish();
            assert_eq!(
                timings.counters.get("rb_delta_parallel").copied(),
                Some(expected_parallel),
                "parallel={parallel}"
            );
            assert_eq!(
                timings.counters.get("rb_delta_serial").copied(),
                Some(expected_serial),
                "parallel={parallel}"
            );
            assert_eq!(
                timings.counters.get("rb_delta_shards").copied(),
                Some(expected_shards),
                "parallel={parallel}"
            );
        }

        // A load runs one delta pass per precomputable endpoint binding on one
        // recorder, and `record_counters` is additive, so a two-pass record
        // carries the sum of both passes rather than either one alone. Pinning
        // that here is what keeps the documented reading rule honest: a mixed
        // record reports one fan-out pass and one serial pass, and no single
        // `rb_delta_parallel` value can be read as "every pass was the fan-out".
        let shared = DatasetLoadTimingRecorder::with_now(|| 0);
        for parallel in [false, true] {
            DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(Some(parallel)));
            DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(Some(3)));
            let mut dataset = base.clone();
            let mut context = CompileContext::new(&dataset).unwrap();
            dataset
                .compile_delta_programs(
                    endpoint.as_ref(),
                    "model",
                    None,
                    &mut context,
                    Some(&shared),
                )
                .unwrap();
            DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(None));
            DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(None));
        }
        let accumulated = shared.finish();
        assert_eq!(
            accumulated.counters.get("rb_delta_parallel").copied(),
            Some(1)
        );
        assert_eq!(
            accumulated.counters.get("rb_delta_serial").copied(),
            Some(1)
        );
        assert_eq!(
            accumulated.counters.get("rb_delta_shards").copied(),
            Some(4)
        );
    }

    /// The production gate and the real corpus-derived shard count, over a
    /// corpus large enough to take the fan-out, with the published authored
    /// bodies compared byte for byte.
    ///
    /// Every other equivalence test forces `DELTA_PARALLEL_OVERRIDE` and
    /// `DELTA_SHARD_COUNT_OVERRIDE`, so none of them runs the production gate.
    /// This one leaves the shard count unset in both legs — the parallel leg
    /// therefore runs the real `256 / 8 = 32` shard split — and compares the
    /// authored `inputs.json` projection the two legs publish, not only the
    /// program identities they resolve to.
    #[test]
    fn production_fan_out_publishes_byte_identical_authored_inputs() {
        use crate::dataset::runtime_dataset::TurnEndpointLookup;
        use aiperf_core::segment_store::program::ProgramCursor;

        struct Single<'a>(&'a dyn PreparedEndpoint);
        impl TurnEndpointLookup for Single<'_> {
            fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
                name.is_none().then_some(self.0)
            }
        }

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();

        let build = || {
            let mut store = LayeredSegmentBuilder::new();
            let conversations = (0..DELTA_PARALLEL_MIN_CONVERSATIONS)
                .map(|index| {
                    let mut conversation = Conversation::new(format!("conv-{index}"));
                    for turn in 0..2 {
                        let messages = serde_json::json!([
                            {"role":"user","content":format!("conv {index} turn {turn}")}
                        ]);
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
                    conversation
                })
                .collect::<Vec<_>>();
            Dataset::new(
                conversations,
                Arc::new(store.freeze().unwrap()),
                Arc::new(ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap()
        };

        let lower = |mut dataset: Dataset, parallel: Option<bool>| {
            DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(parallel));
            dataset
                .lower_programs_with_timing(&Single(endpoint.as_ref()), "model", None, false)
                .unwrap();
            DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(None));
            dataset
        };

        // Serial leg, then the production gate. Only the fan-out switch is
        // forced on the serial leg; the shard count is never overridden, so the
        // parallel leg splits the corpus exactly as a real load would.
        let serial = lower(build(), Some(false));
        let parallel = lower(build(), None);
        assert!(
            delta_parallel(DELTA_PARALLEL_MIN_CONVERSATIONS),
            "the fixture corpus must take the production fan-out"
        );
        assert_eq!(
            delta_shard_count(DELTA_PARALLEL_MIN_CONVERSATIONS),
            32,
            "the production shard count is corpus-derived, not host-derived"
        );

        let serial_programs = serial.request_programs.as_ref().unwrap();
        let parallel_programs = parallel.request_programs.as_ref().unwrap();
        let serial_store = serial.segments();
        let parallel_store = parallel.segments();
        let mut serial_cursor = ProgramCursor::default();
        let mut parallel_cursor = ProgramCursor::default();
        let mut compared = 0usize;
        for position in 0..serial.conversations().len() {
            for turn in 0..serial.conversations()[position].turns.len() {
                let left = serial_programs
                    .materialize(position, turn, serial_store.as_ref(), &mut serial_cursor)
                    .unwrap();
                let right = parallel_programs
                    .materialize(
                        position,
                        turn,
                        parallel_store.as_ref(),
                        &mut parallel_cursor,
                    )
                    .unwrap();
                assert!(
                    left.is_some(),
                    "position {position} turn {turn}: the authored projection must publish a body"
                );
                assert_eq!(
                    left, right,
                    "position {position} turn {turn}: authored inputs.json body changed"
                );
                compared += 1;
            }
        }
        assert_eq!(
            compared,
            DELTA_PARALLEL_MIN_CONVERSATIONS * 2,
            "every authored turn must be compared"
        );
    }

    /// A fan-out snapshot archive round-trips under the production gate.
    ///
    /// The merge is the first path to publish a program-layer run at ordinals
    /// the serial path never produces (one content layer per shard, so the
    /// program layers follow a run of them). The codecs were verified from
    /// source to tolerate that, but nothing archived a fan-out snapshot and read
    /// it back, so "the archive is exact" rested on reading alone. This runs the
    /// production gate — no override, the real 256-conversation fan-out — then
    /// archives, decodes and restores, and requires the restored store to keep
    /// every layer, chunk and node unchanged and every published program to keep
    /// its canonical identity at the same id.
    #[test]
    fn production_fan_out_snapshot_round_trips_through_the_archive() {
        use crate::dataset::snapshot::PreparedDatasetSnapshot;

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();

        let mut store = LayeredSegmentBuilder::new();
        let conversations = (0..DELTA_PARALLEL_MIN_CONVERSATIONS)
            .map(|index| {
                let mut conversation = Conversation::new(format!("conv-{index}"));
                for turn in 0..2 {
                    let messages = serde_json::json!([
                        {"role":"user","content":format!("conv {index} turn {turn}")}
                    ]);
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
                conversation
            })
            .collect::<Vec<_>>();
        let segments: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
        let write_layer = segments.snapshot_layout().next_layer;
        let mut dataset = Dataset::new(
            conversations,
            segments,
            Arc::new(ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();

        // The production gate: neither override is set.
        assert!(delta_parallel(DELTA_PARALLEL_MIN_CONVERSATIONS));
        let mut context = CompileContext::new(&dataset).unwrap();
        dataset
            .compile_delta_programs(endpoint.as_ref(), "model", None, &mut context, None)
            .unwrap();
        let arena = context.builder.finish();
        // Bound explicitly: `finish` moved the builder out of `context`, so the
        // profile is read through its own borrow rather than a whole-context one.
        let profile = &context.profile;
        let programs = (0..dataset.conversations().len())
            .map(|position| {
                (0..dataset.conversations()[position].turns.len())
                    .filter_map(|turn| {
                        let request = profile[position][turn].as_ref()?;
                        let RequestPlan::Program { program, .. } = request.plan else {
                            panic!("expected a compiled program");
                        };
                        Some((position, turn, program))
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let published = Dataset::new(
            dataset.conversations().to_vec(),
            Arc::clone(dataset.segments()),
            arena,
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();

        // The fixture must really publish the fan-out layout: the production
        // shard count for 256 conversations is 32, and every shard is non-empty.
        assert_eq!(
            published.segments().snapshot_layout().next_layer - write_layer,
            32,
            "the production fan-out must publish one content layer per shard"
        );

        let archive = PreparedDatasetSnapshot::from_dataset(&published)
            .unwrap()
            .encode()
            .unwrap();
        let restored = PreparedDatasetSnapshot::decode(&archive)
            .unwrap()
            .restore()
            .unwrap();

        // The archive is exact: the restored store keeps every layer, chunk and
        // node ordinal, and every node keeps its exact metadata and bytes.
        assert_eq!(
            restored.segments().snapshot_layout(),
            published.segments().snapshot_layout(),
            "the restored fan-out store must keep the archived layer and chunk ordinals"
        );
        assert_eq!(
            restored.segments().len(),
            published.segments().len(),
            "the archive must preserve every node"
        );
        for handle in published.segments().handles() {
            let before = published.segments().required_node(handle).unwrap();
            let after = restored.segments().required_node(handle).unwrap();
            assert_eq!(
                after.metadata, before.metadata,
                "node {handle:?} changed kind"
            );
            assert_eq!(
                after
                    .bytes
                    .map(|view| restored.segments().bytes(view))
                    .transpose()
                    .unwrap(),
                before
                    .bytes
                    .map(|view| published.segments().bytes(view))
                    .transpose()
                    .unwrap(),
                "node {handle:?} changed bytes across the archive"
            );
        }

        let mut compared = 0usize;
        for (position, turns) in programs.iter().enumerate() {
            for &(_, turn, program) in turns {
                let before = published
                    .programs()
                    .canonical_id(program, published.segments().as_ref())
                    .unwrap();
                let after = restored
                    .programs()
                    .canonical_id(program, restored.segments().as_ref())
                    .unwrap();
                assert_eq!(
                    before, after,
                    "position {position} turn {turn}: the archived fan-out program changed identity"
                );
                compared += 1;
            }
        }
        assert_eq!(
            compared,
            DELTA_PARALLEL_MIN_CONVERSATIONS * 2,
            "every fan-out program must survive the archive"
        );
    }

    /// An empty corpus takes the same early return on both paths.
    #[test]
    fn parallel_delta_compile_handles_an_empty_corpus() {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let base = Dataset::new(
            Vec::new(),
            Arc::new(LayeredSegmentBuilder::new().freeze().unwrap()),
            Arc::new(ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        let (serial, _, _) = compile_delta(base.clone(), endpoint.as_ref(), false, 1);
        let (parallel, _, _) = compile_delta(base, endpoint.as_ref(), true, 1);
        assert_eq!(serial, parallel);
        assert!(serial.2.is_empty());
    }

    /// A failing program in the middle of the set surfaces the same error, in
    /// the same order, on the fan-out as on the serial path.
    ///
    /// The fan-out compiles shards on rayon workers, so a bare
    /// `collect::<Result<Vec<_>>>` reports whichever shard's error the
    /// scheduler surfaces first. [`in_shard_order`] folds the per-shard results
    /// in shard order instead, and shards are contiguous runs of the eligible
    /// list, so the first failing conversation in source order is the one
    /// reported — exactly what the serial loop produces.
    ///
    /// The fixture pins that with a corpus whose first failure is neither the
    /// first conversation nor in the first shard, and which also carries a
    /// *later* failure whose message differs. The serial path over the full
    /// corpus must equal the serial path over a corpus holding only the first
    /// failure, and must differ from a corpus holding only the later one; the
    /// fan-out must match the serial path at every shard count.
    #[test]
    fn parallel_delta_compile_surfaces_the_first_error_in_source_order() {
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();

        // Six eligible conversations. Conversation 2 (the middle) carries a
        // wire that is not JSON at all; conversation 5 carries a wire that is
        // JSON but not a message array. The two produce different errors, so a
        // fan-out that reports the later one is caught rather than passing on
        // "some error was returned".
        const CONVERSATIONS: usize = 6;
        const FIRST_FAILING: usize = 2;
        const SECOND_FAILING: usize = 5;

        let error_for = |failing: &[usize], parallel: bool, shards: usize| {
            let mut store = LayeredSegmentBuilder::new();
            let conversations = failing_delta_corpus(&mut store, CONVERSATIONS, failing);
            let segments: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
            let base = Dataset::new(
                conversations,
                Arc::clone(&segments),
                Arc::new(ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap();
            compile_delta_error(base, endpoint.as_ref(), parallel, shards)
                .expect_err("a corpus with a malformed wire must fail the delta compile")
                .to_string()
        };

        let serial_both = error_for(&[FIRST_FAILING, SECOND_FAILING], false, 1);
        let serial_first = error_for(&[FIRST_FAILING], false, 1);
        let serial_second = error_for(&[SECOND_FAILING], false, 1);
        assert_eq!(
            serial_both, serial_first,
            "the serial path must report the first failure in source order"
        );
        assert_ne!(
            serial_first, serial_second,
            "the two failures must be distinguishable, or this fixture proves nothing \
             about ordering"
        );

        for shards in [1usize, 2, 3, 6] {
            let parallel_both = error_for(&[FIRST_FAILING, SECOND_FAILING], true, shards);
            assert_eq!(
                serial_both, parallel_both,
                "shards={shards}: the fan-out reported a different error than the serial path"
            );
            assert_eq!(
                error_for(&[FIRST_FAILING], true, shards),
                serial_first,
                "shards={shards}: the fan-out must report the only failure"
            );
            assert_eq!(
                error_for(&[SECOND_FAILING], true, shards),
                serial_second,
                "shards={shards}: the fan-out must report the later failure when it is the only one"
            );
        }
    }

    /// `conversations` eligible conversations, with `failing` positions carrying
    /// a wire the delta compile cannot decode.
    ///
    /// Position 2 (when it fails) gets bytes that are not JSON; every other
    /// failing position gets a JSON scalar, which decodes but is not a message
    /// array. The two error messages differ, so a test can tell which failure a
    /// path reported.
    fn failing_delta_corpus(
        store: &mut LayeredSegmentBuilder,
        conversations: usize,
        failing: &[usize],
    ) -> Vec<Conversation> {
        (0..conversations)
            .map(|index| {
                let wire: &'static [u8] = if failing.contains(&index) {
                    if index == 2 { b"{not json" } else { b"123" }
                } else {
                    br#"[{"role":"user","content":"ok"}]"#
                };
                let mut conversation = Conversation::new(format!("failing-{index}"));
                conversation.turns.push(Turn {
                    raw_messages: Some(store.intern_raw(Bytes::from_static(wire)).unwrap()),
                    input_tokens: Some(1),
                    ..Turn::default()
                });
                conversation
            })
            .collect()
    }

    /// [`compile_delta`]'s forcing, without its `.unwrap()`: returns the pass's
    /// own result so an error can be compared across paths.
    fn compile_delta_error(
        mut dataset: Dataset,
        endpoint: &dyn PreparedEndpoint,
        parallel: bool,
        shards: usize,
    ) -> Result<()> {
        DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(Some(parallel)));
        DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(Some(shards)));
        let mut context = CompileContext::new(&dataset).unwrap();
        let result = dataset.compile_delta_programs(endpoint, "model", None, &mut context, None);
        DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(None));
        DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(None));
        result
    }

    /// One turn's identity at every point the merge remaps a `ProgramId`: the
    /// dispatched program, the authored projection, and the lineage root, then
    /// the canonical digest, composed counts and reply window.
    type DeltaTurnIdentity = (
        ProgramId,
        Option<ProgramId>,
        Option<ProgramId>,
        Vec<u8>,
        u64,
        u32,
        usize,
        usize,
    );

    /// Content node count, arena item count, and every turn's identity, plus the
    /// published program arena and content store a later pass would start from.
    type DeltaIdentity = (usize, usize, Vec<Vec<Option<DeltaTurnIdentity>>>);

    fn compile_delta(
        mut dataset: Dataset,
        endpoint: &dyn PreparedEndpoint,
        parallel: bool,
        shards: usize,
    ) -> (DeltaIdentity, Arc<ProgramArena>, Arc<dyn SegmentStore>) {
        DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(Some(parallel)));
        DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(Some(shards)));
        let mut context = CompileContext::new(&dataset).unwrap();
        dataset
            .compile_delta_programs(endpoint, "model", None, &mut context, None)
            .unwrap();
        DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(None));
        DELTA_SHARD_COUNT_OVERRIDE.with(|forced| forced.set(None));
        let arena = context.builder.finish();
        let store = Arc::clone(&dataset.segments);
        let rows = (0..dataset.conversations.len())
            .map(|position| {
                (0..dataset.conversations[position].turns.len())
                    .map(|turn| {
                        context.profile[position][turn].as_ref().map(|request| {
                            let RequestPlan::Program { program, .. } = request.plan else {
                                panic!("expected a compiled program");
                            };
                            let authored = context.requests[position]
                                .get(turn)
                                .and_then(Option::as_ref)
                                .map(|authored| {
                                    let RequestPlan::Program { program, .. } = authored.plan else {
                                        panic!("expected a compiled authored program");
                                    };
                                    program
                                });
                            let node = arena.node(program).unwrap();
                            (
                                program,
                                authored,
                                request.lineage().map(|lineage| lineage.root()),
                                arena
                                    .canonical_id(program, store.as_ref())
                                    .unwrap()
                                    .as_bytes()
                                    .to_vec(),
                                node.counts.tokens,
                                node.counts.images,
                                request.reply_first,
                                request.reply_count,
                            )
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        ((store.len(), arena.item_count(), rows), arena, store)
    }

    /// Measurement harness: peak RSS of one delta lowering leg.
    ///
    /// Not an assertion — run it to compare the serial and fan-out legs on the
    /// same corpus. Each leg must run in its own process: the kernel `VmHWM`
    /// watermark is process-wide, and the recorder resets it at load start and
    /// reads it at `finish`, so running both ignored tests in one process lets
    /// the first leg's retained RSS contaminate the second. Run them one at a
    /// time:
    ///
    /// `cargo test -p aiperf-workloads --lib dataset::runtime_dataset::delta_programs::tests::measure_delta_peak_serial -- --ignored --exact --nocapture`
    ///
    /// `cargo test -p aiperf-workloads --lib dataset::runtime_dataset::delta_programs::tests::measure_delta_peak_parallel -- --ignored --exact --nocapture`
    #[test]
    #[ignore = "measurement harness, not a correctness assertion"]
    fn measure_delta_peak_serial() {
        measure_delta_peak_rss(Some(false));
    }

    #[test]
    #[ignore = "measurement harness, not a correctness assertion"]
    fn measure_delta_peak_parallel() {
        measure_delta_peak_rss(None);
    }

    fn measure_delta_peak_rss(parallel: Option<bool>) {
        use crate::dataset::dataset_timing::DatasetLoadTimingRecorder;
        use crate::dataset::runtime_dataset::TurnEndpointLookup;

        struct Single<'a>(&'a dyn PreparedEndpoint);
        impl TurnEndpointLookup for Single<'_> {
            fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
                name.is_none().then_some(self.0)
            }
        }

        const CONVERSATIONS: usize = 2048;
        const TURNS: usize = 2;
        let body = "x".repeat(16 * 1024);

        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let conversations = (0..CONVERSATIONS)
            .map(|index| {
                let mut conversation = Conversation::new(format!("conv-{index}"));
                for turn in 0..TURNS {
                    let messages = serde_json::json!([
                        {"role":"user","content":format!("conv {index} turn {turn} {body}")}
                    ]);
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
                conversation
            })
            .collect::<Vec<_>>();
        let mut dataset = Dataset::new(
            conversations,
            Arc::new(store.freeze().unwrap()),
            Arc::new(ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();

        DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(parallel));
        let recorder = DatasetLoadTimingRecorder::real();
        dataset
            .lower_programs_with_timing(&Single(endpoint.as_ref()), "model", Some(&recorder), false)
            .unwrap();
        DELTA_PARALLEL_OVERRIDE.with(|forced| forced.set(None));
        let timings = recorder.finish();
        println!(
            "PEAK leg={} conversations={CONVERSATIONS} rss_hwm={:?} alloc={:?}",
            if parallel == Some(false) {
                "serial"
            } else {
                "parallel"
            },
            timings.peak_memory.process_rss_hwm,
            timings.peak_memory.allocator_outstanding_peak,
        );
    }
}
