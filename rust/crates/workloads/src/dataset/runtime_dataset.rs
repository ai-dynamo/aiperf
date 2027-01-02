// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen shared dataset and cross-record validation.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use aiperf_core::endpoints::{EndpointDescriptor, TokenContextPolicy};
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::endpoint::Handle;

use serde::{Deserialize, Serialize};

use crate::dataset::dataset_timing::{ArenaCounts, DatasetLoadTimingRecorder};
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::{
    Conversation, ConversationBranchMode, ConversationContextMode, ConversationMetadata,
    DispatchTiming, MediaKind, PrerequisiteKind, SessionId, Turn,
};
use crate::dataset::request::{
    raw_body_handle, resolve_prompt, token_ids_handle, turn_has_tool_results,
};
use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{PreparedEndpoint, PreparedRequest};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::segment_store::body_plan::BodyPlan;
use aiperf_core::segment_store::layered::FreezePhaseObserver;
use aiperf_core::segment_store::{ContentKind, ContentMetadata, NodeView, SegmentStore};

mod agentic_mooncake;
mod bound_programs;
mod delta_programs;
mod message_patches;
mod message_programs;
pub(crate) mod request_programs;
pub(crate) mod selection;
mod snapshot_programs;
mod source_programs;

/// Resolve the prepared endpoint that will format one turn's body.
///
/// Programs and envelope evidence compile through each turn's actual binding,
/// including authored overrides rather than an inferred default dialect.
pub trait TurnEndpointLookup {
    /// Binding for an authored per-turn override name, or the run default when
    /// `name` is `None`. `None` means the turn's dialect is unresolvable here.
    fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint>;
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    /// `PreparedEndpoint::compile_body_program` calls made on this thread while
    /// resident lowering runs. Test-only evidence that the delta and request
    /// passes share one compilation instead of compiling the same body twice.
    #[doc(hidden)]
    pub static BODY_COMPILATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Record one endpoint body compilation for the shared-pass test evidence.
#[cfg(any(test, feature = "test-util"))]
pub(crate) fn note_body_compilation() {
    BODY_COMPILATIONS.with(|count| count.set(count.get() + 1));
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    /// Test-only override for [`warmup_parallel`]: `Some(true)` forces the
    /// fan-out, `Some(false)` forces the serial path, and `None` uses the
    /// corpus-size gate. Lets one fixture prove both paths publish the same
    /// programs without needing 256 conversations.
    #[doc(hidden)]
    pub static WARMUP_PARALLEL_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

impl TurnEndpointLookup for dyn PreparedEndpoint + '_ {
    fn endpoint_for(&self, name: Option<&str>) -> Option<&dyn PreparedEndpoint> {
        name.is_none().then_some(self)
    }
}

/// Refusal text for a verbatim system prompt on a dataset that authors its own
/// request payloads.
///
/// Matches the oracle's `DatasetManager._reject_system_prompt_for_raw_payload`
/// message byte-for-byte so a native refusal is indistinguishable from the
/// Python one.
pub const VERBATIM_SYSTEM_PROMPT_RAW_PAYLOAD_ERROR: &str = "--system-prompt/--system-prompt-file is incompatible with a dataset whose turns carry their \
     own raw_payload (raw_payload, inputs_json, and mooncake_trace in payload mode). Those \
     payloads are sent to the server byte-for-byte, bypassing the payload formatting that puts \
     the system message on the wire, so the prompt would be silently dropped. Either author the \
     system message directly into the trace payloads, or use a dataset type that produces \
     structured turns (e.g. single_turn / multi_turn / dag_jsonl).";

/// Whether any turn dispatches a complete authored request body.
///
/// A raw body leads [`Turn::body`] and is dispatched byte-for-byte, bypassing
/// the endpoint formatting that would put a conversation-level system prompt on
/// the wire. The oracle refuses that combination at dataset build; this
/// content-based predicate is what both the composing and archive-restoring
/// paths test, so a mixed source (some payload rows, some structured rows) is
/// caught the same way as an all-payload one.
pub fn any_turn_carries_raw_body(
    conversations: &[Conversation],
    store: &dyn SegmentStore,
) -> Result<bool> {
    for conversation in conversations {
        for turn in &conversation.turns {
            let Some(handle) = turn.body.first() else {
                continue;
            };
            if store.required_node(*handle)?.kind() == ContentKind::Raw {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Accumulates one region's duration across a loop without touching the
/// recorder's mutex.
///
/// [`DatasetLoadTimingRecorder::span`] locks, so a per-conversation or per-turn
/// span over a multi-million-item corpus costs more than the work it
/// attributes. `start`/`stop` read the clock twice and add the difference to a
/// local counter; `publish` emits the total once through
/// [`DatasetLoadTimingRecorder::record_accumulated`].
///
/// A region whose body can `break` or `continue` out must call `stop` before
/// that exit, or the region is undercounted.
pub(super) struct SpanAcc<'a> {
    timing: Option<&'a DatasetLoadTimingRecorder>,
    phase: &'static str,
    total_ns: u64,
    mark: Option<u64>,
}

impl<'a> SpanAcc<'a> {
    pub(super) fn new(timing: Option<&'a DatasetLoadTimingRecorder>, phase: &'static str) -> Self {
        Self {
            timing,
            phase,
            total_ns: 0,
            mark: None,
        }
    }

    /// Open the region.
    pub(super) fn start(&mut self) {
        self.mark = self.timing.map(|timing| timing.mark());
    }

    /// Close the region opened by [`Self::start`].
    pub(super) fn stop(&mut self) {
        if let (Some(timing), Some(mark)) = (self.timing, self.mark.take()) {
            self.total_ns += timing.mark().saturating_sub(mark);
        }
    }

    /// The accumulated total, for a caller that publishes it after merging
    /// several accumulators instead of publishing this one directly.
    pub(super) fn total_ns(&self) -> u64 {
        self.total_ns
    }

    /// Publish the accumulated total as one span.
    pub(super) fn publish(&self) {
        if let Some(timing) = self.timing {
            timing.record_accumulated(self.phase, self.total_ns);
        }
    }
}

/// Conversation count below which the warmup compile stays on the calling
/// thread.
///
/// One unit is a single first-turn body compilation, so the useful parallelism
/// is bounded by the corpus rather than the host. Below this size the fan-out
/// spends more in scheduling than it saves, and small corpora keep the exact
/// serial path.
const WARMUP_PARALLEL_MIN_CONVERSATIONS: usize = 256;

/// Conversations compiled per fan-out chunk.
///
/// A unit carries its serialized first-turn wires until the serial phase
/// interns them, so an unbounded fan-out would hold roughly one corpus of
/// transient bytes. A chunk bounds that while leaving the pool enough units to
/// amortize scheduling.
const WARMUP_FANOUT_CHUNK: usize = 2048;

/// Whether the warmup compile should fan out over the conversations.
fn warmup_parallel(conversations: usize) -> bool {
    #[cfg(any(test, feature = "test-util"))]
    if let Some(forced) = WARMUP_PARALLEL_OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    conversations >= WARMUP_PARALLEL_MIN_CONVERSATIONS
        && std::thread::available_parallelism().map_or(1, usize::from) > 1
}

/// Call counts for one compile pass, accumulated locally and published once.
///
/// A duration says a phase is expensive; a count says whether that cost is
/// linear in the corpus or grows with its square. The same counter read at two
/// corpus sizes answers that: a linear operation scales with the size ratio, a
/// quadratic one with its square. Counting here is a plain integer add, so it
/// costs nothing on the measured path, and the whole set is published in one
/// lock acquisition.
#[derive(Default)]
pub(super) struct PassCounts {
    /// Conversations that entered the pass's compile loop.
    pub(super) conversations: u64,
    /// Turns that reached the per-turn compile.
    pub(super) turns: u64,
    /// `PreparedRequest` constructions.
    pub(super) request_new: u64,
    /// `endpoint.compile_body_program` calls.
    pub(super) compile_body: u64,
    /// `body_message_handles` lookups.
    pub(super) body_handles: u64,
    /// Message wires handed to the interner.
    pub(super) intern_wire: u64,
    /// Candidate handles the interner compared against those wires.
    pub(super) intern_candidates: u64,
    /// `ContextCompiler::push` calls.
    pub(super) program_push: u64,
    /// Request-spec intern calls.
    pub(super) spec_intern: u64,
    /// `ContextCompiler` constructions.
    pub(super) compiler_new: u64,
    /// Lineage-root emptiness probes answered from the turn's shape.
    pub(super) root_probe_fast: u64,
    /// Stored bytes the resolve reads for a turn: the authored message array
    /// (for a recorded snapshot, the whole conversation prefix), the tools
    /// array, the vendor system blocks, the extra body and any per-message
    /// body handles.
    pub(super) resolve_bytes: u64,
    /// The tools-array share of [`Self::resolve_bytes`].
    ///
    /// The resolve decodes the tools array on every turn. Separating its bytes
    /// from the prefix bounds the tools share instead of leaving it inferred.
    pub(super) resolve_tools: u64,
    /// Message wires a snapshot turn's prefix check would reuse instead of
    /// re-interning.
    pub(super) wires_hits: u64,
    /// Message wires a snapshot turn must intern (the extension past the
    /// previous turn's prefix, or every wire when the prefix check declines).
    pub(super) wires_misses: u64,
    /// Snapshot turns whose wire prefix did not extend the previous turn's.
    pub(super) wires_prefix_declines: u64,
}

impl PassCounts {
    /// Fold one parallel unit's counts into this pass total.
    ///
    /// Counts are additive, so a fan-out that accumulates per unit and merges
    /// once reports exactly what the serial loop would have. Every field is
    /// folded: a field left out here is silently reported as zero for exactly
    /// the large corpora the fan-out exists for, which is the size at which a
    /// diagnostic regression matters most.
    pub(super) fn merge(&mut self, unit: Self) {
        self.conversations += unit.conversations;
        self.turns += unit.turns;
        self.request_new += unit.request_new;
        self.compile_body += unit.compile_body;
        self.body_handles += unit.body_handles;
        self.intern_wire += unit.intern_wire;
        self.intern_candidates += unit.intern_candidates;
        self.program_push += unit.program_push;
        self.spec_intern += unit.spec_intern;
        self.compiler_new += unit.compiler_new;
        self.root_probe_fast += unit.root_probe_fast;
        self.resolve_bytes += unit.resolve_bytes;
        self.resolve_tools += unit.resolve_tools;
        self.wires_hits += unit.wires_hits;
        self.wires_misses += unit.wires_misses;
        self.wires_prefix_declines += unit.wires_prefix_declines;
    }

    /// Publish every count under `prefix` (for example `rb_delta`).
    pub(super) fn publish(&self, timing: Option<&DatasetLoadTimingRecorder>, prefix: &'static str) {
        let Some(timing) = timing else {
            return;
        };
        // The recorder keys counters by `&'static str`, so each pass names its
        // own set rather than formatting a key at runtime.
        let names: &[(&'static str, u64)] = match prefix {
            "rb_delta" => &[
                ("rb_delta_conversations", self.conversations),
                ("rb_delta_turns", self.turns),
                ("rb_delta_request_new", self.request_new),
                ("rb_delta_compile_body", self.compile_body),
                ("rb_delta_body_handles", self.body_handles),
                ("rb_delta_intern_wire", self.intern_wire),
                ("rb_delta_intern_candidates", self.intern_candidates),
                ("rb_delta_program_push", self.program_push),
                ("rb_delta_spec_intern", self.spec_intern),
                ("rb_delta_compiler_new", self.compiler_new),
                ("rb_delta_root_probe_fast", self.root_probe_fast),
            ],
            "rb_warmup" => &[
                ("rb_warmup_conversations", self.conversations),
                ("rb_warmup_turns", self.turns),
                ("rb_warmup_request_new", self.request_new),
                ("rb_warmup_compile_body", self.compile_body),
                ("rb_warmup_body_handles", self.body_handles),
                ("rb_warmup_intern_wire", self.intern_wire),
                ("rb_warmup_intern_candidates", self.intern_candidates),
                ("rb_warmup_program_push", self.program_push),
                ("rb_warmup_spec_intern", self.spec_intern),
                ("rb_warmup_compiler_new", self.compiler_new),
            ],
            "rb_request" => &[
                ("rb_request_conversations", self.conversations),
                ("rb_request_turns", self.turns),
                ("rb_request_request_new", self.request_new),
                ("rb_request_compile_body", self.compile_body),
                ("rb_request_body_handles", self.body_handles),
                ("rb_request_intern_wire", self.intern_wire),
                ("rb_request_intern_candidates", self.intern_candidates),
                ("rb_request_program_push", self.program_push),
                ("rb_request_spec_intern", self.spec_intern),
                ("rb_request_compiler_new", self.compiler_new),
            ],
            "rb_snap" => &[
                ("rb_snap_conversations", self.conversations),
                ("rb_snap_turns", self.turns),
                ("rb_snap_resolve_bytes", self.resolve_bytes),
                ("rb_snap_resolve_tools", self.resolve_tools),
                ("rb_snap_intern_wire", self.intern_wire),
                ("rb_snap_intern_candidates", self.intern_candidates),
                ("rb_snap_wires_hits", self.wires_hits),
                ("rb_snap_wires_misses", self.wires_misses),
                ("rb_snap_wires_prefix_declines", self.wires_prefix_declines),
            ],
            _ => &[],
        };
        timing.record_counters(names);
    }
}

/// Media-free structural metadata for one frozen dataset.
#[derive(Debug, Clone)]
pub struct DatasetMetadata {
    /// Conversation projections in authored insertion order.
    pub conversations: Arc<[ConversationMetadata]>,
    /// User-selected sampler implementation name.
    pub sampling_strategy: String,
    /// Whether any turn carries an absolute timestamp or relative delay.
    pub has_timing_data: bool,
    /// Dataset-level context behavior used when a conversation has no override.
    pub default_context_mode: ConversationContextMode,
    /// Endpoint token-context behavior selected while this dataset was composed.
    pub token_context_policy: TokenContextPolicy,
    /// Export-only preparation policy, reapplied when binding restored datasets.
    pub(crate) needs_authored_input_programs: bool,
    /// Total authored turn count.
    pub total_turn_count: usize,
    /// Arithmetic mean turns per conversation, or zero for an empty dataset.
    pub average_turn_count: f64,
}

/// Origin selected by the trusted loader registry, not inferred from serialized media.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetOrigin {
    /// Any dataset not admitted as built-in synthetic media.
    #[default]
    General,
    /// The built-in synthetic loader/composer pair produced this dataset.
    Synthetic,
}

impl DatasetOrigin {
    pub(crate) fn is_general(&self) -> bool {
        *self == Self::General
    }
}

/// Immutable conversations plus their one shared segment store.
pub struct Dataset {
    conversations: Arc<[Conversation]>,
    pub(crate) origin: DatasetOrigin,
    index: HashMap<SessionId, usize>,
    segments: Arc<dyn SegmentStore>,
    programs: Arc<aiperf_core::segment_store::program::ProgramArena>,
    message_bindings: Arc<message_patches::Declarations>,
    metadata: DatasetMetadata,
    /// Sparse authored inference flags, resolved once without walking sessions.
    /// Deferred issuance must know prewarm suppression before a worker builds
    /// the body. Keeping absent flags out of this table costs no per-turn storage
    /// for ordinary corpora and does not change serialized dataset metadata.
    authored_generate: Arc<HashMap<(usize, usize), bool>>,
    /// Provenance label (trace file path, or `<inline records>`) used by the
    /// fixed-schedule empty-window diagnostic; set by the trace build path.
    source_label: Option<String>,
    /// Whether the fixed-schedule empty-window failure uses the oracle's
    /// everything-filtered message at the view seam. Set only for datasets
    /// built by the loaders whose oracle counterparts raise it (mooncake,
    /// bailian — they inherit `BaseTraceDatasetLoader.load_dataset`);
    /// datasets of formats whose oracle loaders override `load_dataset`
    /// (burst_gpt, sagemaker_data_capture, baseten) keep the pre-existing
    /// downstream empty failure, matching the oracle's actual raise set.
    window_filtered_raise: bool,
    request_programs: Option<Arc<request_programs::RequestPrograms>>,
    context_roots: Arc<[crate::dataset::request::context::ContextRoots]>,
    /// Lowered history instructions and authored token accounting. Endpoint
    /// image evidence belongs to compiled programs or their interned envelopes.
    selections: Arc<[selection::ConversationSelection]>,
}

#[cfg(test)]
thread_local! {
    // `Dataset` clones on this thread. Tests assert that lowering does
    // not clone the dataset or its session index.
    static DATASET_CLONE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Reset the per-thread `Dataset` clone counter.
#[cfg(test)]
pub(crate) fn reset_dataset_clone_count() {
    DATASET_CLONE_COUNT.with(|count| count.set(0));
}

/// Clones observed on this thread since [`reset_dataset_clone_count`].
#[cfg(test)]
pub(crate) fn dataset_clone_count() -> usize {
    DATASET_CLONE_COUNT.with(std::cell::Cell::get)
}

impl Clone for Dataset {
    fn clone(&self) -> Self {
        #[cfg(test)]
        DATASET_CLONE_COUNT.with(|count| count.set(count.get() + 1));
        Self {
            conversations: Arc::clone(&self.conversations),
            origin: self.origin,
            index: self.index.clone(),
            segments: Arc::clone(&self.segments),
            programs: Arc::clone(&self.programs),
            message_bindings: Arc::clone(&self.message_bindings),
            metadata: self.metadata.clone(),
            authored_generate: Arc::clone(&self.authored_generate),
            source_label: self.source_label.clone(),
            window_filtered_raise: self.window_filtered_raise,
            request_programs: self.request_programs.clone(),
            context_roots: Arc::clone(&self.context_roots),
            selections: Arc::clone(&self.selections),
        }
    }
}

impl MemoryFootprintSource for Dataset {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.conversations) {
            tracker.boxed("dataset.conversations", self.conversations.as_ref());
            for conversation in self.conversations.iter() {
                conversation.record_memory(tracker);
            }
        }
        if tracker.enter_shared(&self.authored_generate) {
            tracker.hash_map("dataset.authored_generate", self.authored_generate.as_ref());
        }
        tracker.hash_map("dataset.session_index", &self.index);
        for id in self.index.keys() {
            id.record_memory(tracker);
        }
        if tracker.enter_shared(&self.segments) {
            tracker.inline_value("dataset.store_owner", self.segments.as_ref());
            self.segments.record_store_memory(tracker);
        }
        tracker.string(
            "dataset.metadata.sampling_strategy",
            &self.metadata.sampling_strategy,
        );
        if tracker.enter_shared(&self.metadata.conversations) {
            tracker.boxed(
                "dataset.metadata.conversations",
                self.metadata.conversations.as_ref(),
            );
            for conversation in self.metadata.conversations.iter() {
                conversation.record_memory(tracker);
            }
        }
        if let Some(label) = &self.source_label {
            tracker.string("dataset.source_label", label);
        }
        if tracker.enter_shared(&self.programs) {
            tracker.inline_value("dataset.authored_programs.owner", self.programs.as_ref());
            self.programs.record_memory(tracker);
        }
        if tracker.enter_shared(&self.message_bindings) {
            tracker.inline_value(
                "dataset.message_bindings.owner",
                self.message_bindings.as_ref(),
            );
            tracker.btree(
                "dataset.message_bindings.patches",
                &self.message_bindings.patches,
            );
            tracker.btree(
                "dataset.message_bindings.values",
                &self.message_bindings.values,
            );
        }
        if let Some(programs) = &self.request_programs
            && tracker.enter_shared(programs)
        {
            tracker.inline_value("dataset.request_programs.owner", programs.as_ref());
            programs.record_memory(tracker);
        }
        if tracker.enter_shared(&self.context_roots) {
            tracker.boxed("dataset.context_roots", self.context_roots.as_ref());
            for roots in self.context_roots.iter() {
                roots.record_memory(tracker);
            }
        }
        if tracker.enter_shared(&self.selections) {
            tracker.boxed(
                "dataset.context_selection.conversations",
                self.selections.as_ref(),
            );
            for selection in self.selections.iter() {
                selection.record_memory(tracker);
            }
        }
    }
}

impl fmt::Debug for Dataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dataset")
            .field("conversations", &self.conversations.len())
            .field("origin", &self.origin)
            .field("segments", &self.segments.len())
            .field("metadata", &self.metadata)
            .finish()
    }
}

/// Immutable selection of authored conversation positions in one resident dataset.
///
/// A view owns only the resident dataset handle and selection indices. It never
/// clones or reconstructs conversations, metadata, segment layers, or caches.
#[derive(Clone, Debug)]
pub struct ResidentDatasetView {
    dataset: Arc<Dataset>,
    /// Selected positions in this view's own order, which is the order
    /// `selected_positions` and the samplers iterate. Not sorted.
    positions: Arc<[usize]>,
    /// Membership index over `positions`, kept apart from their order.
    membership: PositionMembership,
}

/// Membership index over one view's selected positions.
///
/// `contains_position` sits on the per-request dispatch path: every accessor
/// (`conversation_at`, `metadata_at`, `selection`, `session_text_value`,
/// `has_prepared_request`, `position_for_session`) funnels through it, and a
/// dispatched request calls several of them, so membership must not scan the
/// selected position list. `positions` stays in authored order for iteration;
/// only membership is indexed.
#[derive(Clone, Debug)]
enum PositionMembership {
    /// The view selects exactly `0..len` in authored order — what `full()` and
    /// every whole-dataset view produce, and the common resident case.
    /// Membership is a bound check and costs no extra storage.
    Dense { len: usize },
    /// Sorted, distinct copy of the selected positions for `binary_search`.
    Sparse(Arc<[usize]>),
}

impl PositionMembership {
    /// Index `positions`, which the caller has already validated as distinct.
    fn new(positions: &[usize]) -> Self {
        // Distinct positions equal to their own index are exactly `0..len`.
        if positions
            .iter()
            .enumerate()
            .all(|(index, position)| index == *position)
        {
            return Self::Dense {
                len: positions.len(),
            };
        }
        let mut sorted = positions.to_vec();
        sorted.sort_unstable();
        Self::Sparse(sorted.into())
    }

    fn contains(&self, position: usize) -> bool {
        match self {
            Self::Dense { len } => position < *len,
            Self::Sparse(sorted) => sorted.binary_search(&position).is_ok(),
        }
    }
}

impl MemoryFootprintSource for ResidentDatasetView {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.dataset) {
            tracker.inline_value("dataset.view.resident_owner", self.dataset.as_ref());
            self.dataset.record_memory(tracker);
        }
        if tracker.enter_shared(&self.positions) {
            tracker.boxed("dataset.view.positions", self.positions.as_ref());
        }
        if let PositionMembership::Sparse(sorted) = &self.membership
            && tracker.enter_shared(sorted)
        {
            tracker.boxed("dataset.view.position_index", sorted.as_ref());
        }
    }
}

/// Fail closed when a fixed-schedule timestamp-offset window meets sessions
/// captured as `assistant_responses='live'` delta rows: every row depends on
/// every earlier row of its session, so a window must never select them. The
/// combination is rejected regardless of the offset values.
fn reject_live_delta_offset_window<'a>(
    start_ms: Option<f64>,
    end_ms: Option<f64>,
    conversations: impl IntoIterator<Item = &'a Conversation>,
) -> Result<()> {
    if start_ms.is_none() && end_ms.is_none() {
        return Ok(());
    }
    if conversations
        .into_iter()
        .any(|conversation| conversation.has_live_delta_rows)
    {
        return Err(DatasetError::Validation(format!(
            "mooncake trace: timestamp offset filtering (start_offset={}, end_offset={}) cannot be combined with assistant_responses='live' entries. Offsets drop individual rows before sessions are assembled, which would silently remove the initial history or preceding turns that later delta rows depend on. Remove the offsets and construct a trace file containing only the complete delta sessions to replay.",
            display_window_offset(start_ms),
            display_window_offset(end_ms),
        )));
    }
    Ok(())
}

/// User-facing rendering of an optional millisecond offset.
fn display_window_offset(offset: Option<f64>) -> String {
    offset.map_or_else(|| "none".to_string(), |value| value.to_string())
}

impl ResidentDatasetView {
    /// Select every conversation in authored insertion order.
    pub fn full(dataset: Arc<Dataset>) -> Self {
        let positions: Arc<[usize]> = (0..dataset.conversations().len())
            .collect::<Vec<_>>()
            .into();
        let membership = PositionMembership::new(&positions);
        Self {
            dataset,
            positions,
            membership,
        }
    }

    /// Iterate selected authored positions in this view's order.
    pub fn selected_positions(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.positions.iter().copied()
    }

    /// Iterate selected DAG roots and non-DAG conversations in this view's order.
    ///
    /// This is the sampling boundary: descendants retained for context are not
    /// independently dispatched as sessions.
    pub fn sampleable_positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.selected_positions().filter(|position| {
            self.metadata_at(*position).is_some_and(|metadata| {
                metadata.dag.as_ref().map(|dag| dag.is_root).unwrap_or(true)
            })
        })
    }

    /// Whether `position` is selected by this view.
    pub fn contains_position(&self, position: usize) -> bool {
        self.membership.contains(position)
    }

    /// Borrow a selected resident conversation by its original authored position.
    pub fn conversation_at(&self, position: usize) -> Option<&Conversation> {
        self.contains_position(position)
            .then(|| self.dataset.conversations().get(position))
            .flatten()
    }

    /// Borrow selected resident metadata by its original authored position.
    pub fn metadata_at(&self, position: usize) -> Option<&ConversationMetadata> {
        self.contains_position(position)
            .then(|| self.dataset.metadata().conversations.get(position))
            .flatten()
    }

    /// Authored inference flag, independent of worker body materialization.
    pub(crate) fn authored_generate(&self, position: usize, turn: usize) -> Option<bool> {
        self.contains_position(position)
            .then(|| {
                self.dataset
                    .authored_generate
                    .get(&(position, turn))
                    .copied()
            })
            .flatten()
    }

    /// Name of the sampler selected while this dataset was composed.
    pub fn sampling_strategy(&self) -> &str {
        &self.dataset.metadata.sampling_strategy
    }

    /// Read-only shared segment storage for selected conversations' handles.
    pub fn segments(&self) -> &Arc<dyn SegmentStore> {
        &self.dataset.segments
    }

    /// Shared prompt and transcript arena associated with this view's store.
    pub fn programs(&self) -> &Arc<aiperf_core::segment_store::program::ProgramArena> {
        &self.dataset.programs
    }

    /// Scalar declaration available to one selected conversation's runtime session.
    pub fn session_text_value(
        &self,
        position: usize,
        key: aiperf_core::segment_store::program::SpliceKey,
    ) -> Option<crate::dataset::program_bindings::SessionTextValue> {
        self.contains_position(position)
            .then(|| {
                self.dataset
                    .message_bindings
                    .values
                    .get(&(position, key))
                    .copied()
            })
            .flatten()
    }

    /// Endpoint token-context policy selected during dataset composition.
    pub fn token_context_policy(&self) -> TokenContextPolicy {
        self.dataset.metadata.token_context_policy
    }

    /// Effective context mode for a selected conversation.
    pub fn context_mode_at(&self, position: usize) -> Option<ConversationContextMode> {
        self.conversation_at(position)
            .map(|conversation| self.dataset.context_mode(conversation))
    }

    /// Authored turn count of each sampleable conversation, in this view's
    /// sampling order.
    ///
    /// This is the projection an *external* issuer needs and the only one it
    /// needs: a sampler built over this view addresses absolute draw position
    /// `d` as `sampleable_positions()[d % len]`, and the turn count a worker
    /// materializes for that conversation is exactly its authored
    /// `ConversationMetadata::turns` length (see
    /// `crate::multiturn`'s `build_turn_at`, which clamps `num_turns` to it).
    /// So index `d % len` of the returned vector is the number of turns draw
    /// `d` will execute — no conversation *content* required.
    ///
    /// Counts saturate at [`u32::MAX`], which no authored conversation reaches;
    /// the cast is lossless in every real corpus and cannot silently wrap.
    pub fn sampleable_turn_counts(&self) -> Vec<u32> {
        self.sampleable_positions()
            .map(|position| {
                self.metadata_at(position)
                    .map_or(0, |metadata| metadata.turns.len())
                    .try_into()
                    .unwrap_or(u32::MAX)
            })
            .collect()
    }

    /// Whether every selected conversation has at most one authored turn.
    pub fn is_single_turn(&self) -> bool {
        self.selected_positions().all(|position| {
            self.conversation_at(position)
                .is_some_and(|conversation| conversation.turns.len() <= 1)
        })
    }

    /// Return the largest authored `max_tokens` in the selected conversations.
    pub fn default_output_tokens(&self) -> Result<usize> {
        self.selected_positions()
            .filter_map(|position| self.conversation_at(position))
            .flat_map(|conversation| conversation.turns.iter())
            .filter_map(|turn| turn.max_tokens)
            .map(|tokens| usize::try_from(tokens).unwrap_or(usize::MAX))
            .max()
            .ok_or_else(|| {
                DatasetError::Validation("resident dataset has no output-token default".into())
            })
    }

    /// Whether two views retain the same immutable resident dataset allocation.
    pub fn shares_resident_dataset_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.dataset, &other.dataset)
    }

    /// Resolve a selected conversation identifier to its original authored position.
    pub fn position_for_session(&self, session_id: &SessionId) -> Option<usize> {
        let position = self.dataset.index.get(session_id).copied()?;
        self.membership.contains(position).then_some(position)
    }

    /// Whether a prepared request exists at an original resident position.
    pub fn has_prepared_request(&self, position: usize, turn_index: usize) -> bool {
        self.contains_position(position)
            && self
                .request_programs()
                .and_then(|programs| programs.profile(position, turn_index))
                .is_some()
    }

    pub(crate) fn request_programs(&self) -> Option<&request_programs::RequestPrograms> {
        self.dataset.request_programs.as_deref()
    }

    /// Borrow roots for an original resident position already validated by its session.
    pub(crate) fn context_roots(
        &self,
        position: usize,
    ) -> &crate::dataset::request::context::ContextRoots {
        // Dataset construction and lowering publish one entry per conversation.
        // Sessions retain their immutable view and validated original position.
        &self.dataset.context_roots[position]
    }

    pub(crate) fn selection(&self, position: usize) -> Option<&selection::ConversationSelection> {
        self.contains_position(position)
            .then(|| self.dataset.selections.get(position))
            .flatten()
    }

    /// Derive a view by selecting a subset of this view's original positions.
    pub fn derive(&self, positions: Arc<[usize]>) -> Result<Self> {
        let mut derived = HashSet::with_capacity(positions.len());
        for position in positions.iter().copied() {
            if !self.membership.contains(position) {
                return Err(DatasetError::Validation(format!(
                    "resident dataset position {position} is not selected by the parent view"
                )));
            }
            if !derived.insert(position) {
                return Err(DatasetError::Validation(format!(
                    "resident dataset position {position} is selected more than once"
                )));
            }
        }
        let membership = PositionMembership::new(&positions);
        Ok(Self {
            dataset: self.dataset.clone(),
            positions,
            membership,
        })
    }

    /// Select roots whose first authored timestamp lies in the inclusive window,
    /// retaining selected roots' DAG descendants in resident insertion order.
    pub fn filter_first_turn_window(
        &self,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
    ) -> Result<Self> {
        reject_live_delta_offset_window(
            start_ms,
            end_ms,
            self.positions
                .iter()
                .map(|position| &self.dataset.conversations()[*position]),
        )?;
        for (name, value) in [("start", start_ms), ("end", end_ms)] {
            if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(DatasetError::Validation(format!(
                    "fixed-schedule {name} offset must be finite and non-negative"
                )));
            }
        }
        if start_ms.zip(end_ms).is_some_and(|(start, end)| start > end) {
            return Err(DatasetError::Validation(
                "fixed-schedule start offset must be <= end offset".into(),
            ));
        }

        let available: HashSet<_> = self.positions.iter().copied().collect();
        let mut selected = HashSet::new();
        let mut pending = Vec::new();
        // Roots the window excluded: the oracle's `_skipped_traces` count for
        // the empty-window diagnostic (its row-level count equals the
        // first-turn count for single-row sessions).
        let mut window_excluded = 0_u64;
        for position in self.positions.iter().copied() {
            let conversation = &self.dataset.conversations()[position];
            if !conversation
                .dag
                .as_ref()
                .map(|dag| dag.is_root)
                .unwrap_or(true)
            {
                continue;
            }
            // The trace loaders keep
            // timestamp-less rows — the oracle's `_filter_and_cap_trace` (62510dc2b)
            // windows only rows that HAVE a timestamp — so a loaded root whose
            // first turn lacks
            // `timestamp_ms` reaches the fixed-schedule strategy, which fails
            // the run before issuance. This view seam is the first native
            // point that could silently drop such a conversation, so the
            // raise lives here: replaying only the timed subset
            // would under-report offered load. Empty-turn conversations are
            // skipped, matching the oracle's `if not conv.turns: continue`;
            // the strategy-layer guard in
            // `runtime/src/fixed_schedule.rs::build_schedule` stays as
            // defense in depth for sources built without this window.
            let Some(first_turn) = conversation.turns.first() else {
                continue;
            };
            let Some(timestamp) = first_turn.timestamp_ms else {
                return Err(DatasetError::Validation(format!(
                    "First turn of {} missing timestamp_ms",
                    conversation.session_id.as_str()
                )));
            };
            if start_ms.is_none_or(|start| timestamp >= start)
                && end_ms.is_none_or(|end| timestamp <= end)
            {
                if selected.insert(position) {
                    pending.push(position);
                }
            } else {
                window_excluded += 1;
            }
        }
        // The fixed-schedule window's everything-filtered raise is a native-only
        // diagnostic, absent from the Python oracle at 62510dc2b. It is enabled
        // only for built-in Mooncake, Bailian and H CUA Perf; other formats use
        // downstream empty-execution handling. Loader-configured windows report
        // the same message for empty source rows.
        if self.dataset.window_filtered_raise() && selected.is_empty() && window_excluded > 0 {
            return Err(DatasetError::Validation(
                crate::dataset::loader::everything_filtered_message(
                    self.dataset.source_label(),
                    window_excluded,
                    0,
                    start_ms,
                    end_ms,
                    None,
                ),
            ));
        }
        while let Some(position) = pending.pop() {
            let conversation = &self.dataset.conversations()[position];
            for child in conversation
                .dag
                .iter()
                .flat_map(|dag| dag.branches.iter())
                .flat_map(|branch| branch.child_conversation_ids.iter())
            {
                let child_position = *self
                    .dataset
                    .index
                    .get(child)
                    .ok_or_else(|| DatasetError::UnknownSession(child.to_string()))?;
                if available.contains(&child_position) && selected.insert(child_position) {
                    pending.push(child_position);
                }
            }
        }

        let positions = self
            .dataset
            .conversations()
            .iter()
            .enumerate()
            .filter_map(|(position, _)| {
                (available.contains(&position) && selected.contains(&position)).then_some(position)
            })
            .collect();
        self.derive(positions)
    }
}

impl Dataset {
    /// Validate and freeze conversations while preserving insertion order.
    pub fn new(
        conversations: Vec<Conversation>,
        segments: Arc<dyn SegmentStore>,
        programs: Arc<aiperf_core::segment_store::program::ProgramArena>,
        sampling_strategy: impl Into<String>,
        default_context_mode: ConversationContextMode,
    ) -> Result<Self> {
        Self::new_with_origin(
            conversations,
            segments,
            programs,
            sampling_strategy,
            default_context_mode,
            DatasetOrigin::General,
        )
    }

    /// Build a dataset whose origin was selected by the trusted loader registry.
    pub fn new_with_origin(
        conversations: Vec<Conversation>,
        segments: Arc<dyn SegmentStore>,
        programs: Arc<aiperf_core::segment_store::program::ProgramArena>,
        sampling_strategy: impl Into<String>,
        default_context_mode: ConversationContextMode,
        origin: DatasetOrigin,
    ) -> Result<Self> {
        Self::new_with_origin_timed(
            conversations,
            segments,
            programs,
            sampling_strategy,
            default_context_mode,
            origin,
            None,
        )
    }

    /// [`Self::new_with_origin`] with opt-in phase timing.
    ///
    /// Identical construction and validation, but reports the assembly stages
    /// (program-arena validation, message-program and message-patch validation,
    /// per-conversation validation, DAG validation, authored inference and metadata
    /// projection, selection compilation, and context-root compilation) to `timing`. The
    /// recorder only reads a clock; it cannot change what is validated or
    /// installed.
    pub fn new_with_origin_timed(
        conversations: Vec<Conversation>,
        segments: Arc<dyn SegmentStore>,
        programs: Arc<aiperf_core::segment_store::program::ProgramArena>,
        sampling_strategy: impl Into<String>,
        default_context_mode: ConversationContextMode,
        origin: DatasetOrigin,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<Self> {
        {
            let _validate = timing.map(|timing| timing.span("program_validate"));
            programs.validate(segments.as_ref())?;
        }
        {
            let _validate = timing.map(|timing| timing.span("message_programs_validate"));
            source_programs::validate_message_programs(
                &conversations,
                &programs,
                segments.as_ref(),
                default_context_mode,
            )?;
        }
        let message_bindings = {
            let _validate = timing.map(|timing| timing.span("message_patches_validate"));
            Arc::new(message_patches::validate(
                &conversations,
                &programs,
                segments.as_ref(),
            )?)
        };
        let mut index = HashMap::with_capacity(conversations.len());
        {
            let _validate = timing.map(|timing| timing.span("conversation_validate"));
            for (position, conversation) in conversations.iter().enumerate() {
                if conversation.session_id.as_str().is_empty() {
                    return Err(DatasetError::Validation(format!(
                        "conversation at index {position} has an empty session id"
                    )));
                }
                if index
                    .insert(conversation.session_id.clone(), position)
                    .is_some()
                {
                    return Err(DatasetError::DuplicateSession(
                        conversation.session_id.to_string(),
                    ));
                }
                let mode = conversation.context_mode.unwrap_or(default_context_mode);
                if conversation.turns.iter().any(|turn| turn.reset_context)
                    && (conversation.has_live_delta_rows
                        || !matches!(
                            mode,
                            ConversationContextMode::DeltasWithoutResponses
                                | ConversationContextMode::DeltasWithResponses
                        ))
                {
                    return Err(DatasetError::Validation(format!(
                        "conversation {:?} reset_context requires recorded delta context",
                        conversation.session_id.as_str()
                    )));
                }
                validate_conversation_handles(conversation, segments.as_ref(), &programs, origin)?;
            }
        }
        {
            let _validate = timing.map(|timing| timing.span("dag_validate"));
            validate_dag(&conversations, &index)?;
        }

        let authored_generate = {
            let _project = timing.map(|timing| timing.span("authored_generate_project"));
            let mut flags = HashMap::new();
            for (position, conversation) in conversations.iter().enumerate() {
                for (index, turn) in conversation.turns.iter().enumerate() {
                    let generate =
                        match crate::dataset::request::turn_generate(segments.as_ref(), turn) {
                            Ok(generate) => generate,
                            // Defer malformed or non-object JSON rejection to
                            // materialization, so unselected invalid bodies do not
                            // reject the run. Segment-store failures still propagate.
                            Err(DatasetError::InvalidWire(_)) => None,
                            Err(error) => return Err(error),
                        };
                    if let Some(generate) = generate {
                        flags.insert((position, index), generate);
                    }
                }
            }
            flags
        };
        let metadata = {
            let _project = timing.map(|timing| timing.span("metadata_project"));
            let projections: Vec<_> = conversations.iter().map(Conversation::metadata).collect();
            let total_turn_count = conversations
                .iter()
                .map(|conversation| conversation.turns.len())
                .sum();
            let has_timing_data = conversations.iter().any(|conversation| {
                conversation
                    .turns
                    .iter()
                    .any(|turn| turn.timestamp_ms.is_some() || turn.delay_ms.is_some())
            });
            let average_turn_count = if conversations.is_empty() {
                0.0
            } else {
                total_turn_count as f64 / conversations.len() as f64
            };
            DatasetMetadata {
                conversations: projections.into(),
                sampling_strategy: sampling_strategy.into(),
                has_timing_data,
                default_context_mode,
                token_context_policy: TokenContextPolicy::None,
                needs_authored_input_programs: true,
                total_turn_count,
                average_turn_count,
            }
        };

        let selections = {
            let _compile = timing.map(|timing| timing.span("selection_compile"));
            conversations
                .iter()
                .map(|conversation| {
                    selection::ConversationSelection::compile(
                        conversation,
                        conversation.context_mode.unwrap_or(default_context_mode),
                        segments.as_ref(),
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };
        let context_roots = {
            let _compile = timing.map(|timing| timing.span("context_roots_compile"));
            conversations
                .iter()
                .enumerate()
                .map(|(position, conversation)| {
                    crate::dataset::request::context::ContextRoots::compile(
                        conversation,
                        conversation.context_mode.unwrap_or(default_context_mode),
                        None,
                        position,
                    )
                })
                .collect::<Vec<_>>()
                .into()
        };
        Ok(Self {
            conversations: conversations.into(),
            origin,
            index,
            segments,
            programs,
            message_bindings,
            metadata,
            authored_generate: Arc::new(authored_generate),
            source_label: None,
            window_filtered_raise: false,
            request_programs: None,
            context_roots,
            selections: selections.into(),
        })
    }

    /// Record the dataset's provenance label for the fixed-schedule
    /// empty-window diagnostic (the oracle's `filename or "<inline records>"`).
    pub fn with_source_label(mut self, label: String) -> Self {
        self.source_label = Some(label);
        self
    }

    /// Set whether the view seam raises the oracle's everything-filtered
    /// message when a fixed-schedule window empties the selection; see the
    /// field's documentation for the oracle's actual raise set.
    pub fn with_window_filtered_raise(mut self, enabled: bool) -> Self {
        self.window_filtered_raise = enabled;
        self
    }

    /// Whether the view seam raises the everything-filtered message.
    pub(crate) fn window_filtered_raise(&self) -> bool {
        self.window_filtered_raise
    }

    /// The recorded provenance label, defaulting to the oracle's
    /// `<inline records>` when the build path recorded none.
    pub(crate) fn source_label(&self) -> &str {
        self.source_label.as_deref().unwrap_or("<inline records>")
    }

    /// The recorded provenance label exactly as authored, for snapshot
    /// persistence (the archive stores the absence, not the fallback).
    pub(crate) fn authored_source_label(&self) -> Option<&str> {
        self.source_label.as_deref()
    }

    /// Borrow conversations in authored insertion order.
    pub fn conversations(&self) -> &[Conversation] {
        &self.conversations
    }

    /// Inject a count mismatch into one recorded source turn for refusal tests.
    ///
    /// This deliberately invalidates an already validated turn without changing
    /// its source program. It must never be used to prepare or execute a run.
    #[cfg(any(test, feature = "test-only-recorded-window-fault"))]
    #[doc(hidden)]
    pub fn test_only_inject_recorded_window_count_fault(
        &mut self,
        conversation: usize,
        turn: usize,
    ) {
        let turn = &mut Arc::make_mut(&mut self.conversations)[conversation].turns[turn];
        assert!(
            turn.message_program.is_some(),
            "fault requires a recorded source turn"
        );
        turn.input_tokens = None;
    }

    /// Whether every conversation is at most a single turn.
    ///
    /// Multi-turn conversations introduce continuation think-time, which a
    /// scheduled runtime realizes as clock-scheduled deferral; a single-turn
    /// dataset issues each session exactly once with no such clock event. Used
    /// to decide whether a closed-loop concurrency run can be driven by an
    /// engine that cannot stop at a finite clock deadline.
    pub fn is_single_turn(&self) -> bool {
        self.conversations
            .iter()
            .all(|conversation| conversation.turns.len() <= 1)
    }

    /// Borrow conversation identifiers in authored insertion order.
    pub fn conversation_ids(&self) -> impl ExactSizeIterator<Item = &SessionId> {
        self.conversations
            .iter()
            .map(|conversation| &conversation.session_id)
    }

    /// Borrow only sampleable root conversation metadata in authored order.
    pub fn sampleable_metadata(&self) -> impl Iterator<Item = &ConversationMetadata> {
        self.metadata
            .conversations
            .iter()
            .filter(|metadata| metadata.dag.as_ref().map(|dag| dag.is_root).unwrap_or(true))
    }

    /// Resolve a conversation directly by authored identifier.
    pub fn get(&self, id: &SessionId) -> Result<&Conversation> {
        let position = self
            .index
            .get(id)
            .copied()
            .ok_or_else(|| DatasetError::UnknownSession(id.to_string()))?;
        Ok(&self.conversations[position])
    }

    /// Borrow the shared segment-store trait object.
    pub fn segments(&self) -> &Arc<dyn SegmentStore> {
        &self.segments
    }

    /// Portable authored prompt and transcript arena. Endpoint-bound request
    /// programs remain in the private compiled table and are rebuilt on restore.
    pub fn programs(&self) -> &Arc<aiperf_core::segment_store::program::ProgramArena> {
        &self.programs
    }

    /// Log a memory census of the resident store and conversation structure at
    /// a preparation phase boundary, gated on `AIPERF_DATASET_CENSUS=1`.
    ///
    /// Diagnostics for memory attribution: prints the segment
    /// census, conversation/turn counts, and this process's resident set.
    /// Enabled only by a true boolean value (`1/true/yes/on`), per the repo's
    /// env-var convention; unset, empty, or false values disable it.
    pub fn log_preparation_census(&self, phase: &str) {
        if !preparation_census_enabled() {
            return;
        }
        let turns: usize = self.conversations.iter().map(|c| c.turns.len()).sum();
        let rss = resident_bytes()
            .map(|bytes| format!("{:.2}GiB", bytes as f64 / 1073741824.0))
            .unwrap_or_else(|| "unknown".to_string());
        let census = self
            .segments
            .census()
            .map(|census| census.to_string())
            .unwrap_or_else(|| "store census unavailable".to_string());
        let authored_requests = self
            .request_programs
            .as_ref()
            .map_or(0, |programs| programs.authored_request_count());
        eprintln!(
            "dataset census phase={phase} conversations={} turns={turns} authored_requests={authored_requests} rss={rss} store: {}",
            self.conversations.len(),
            census,
        );
    }

    /// Compile resident requests and authored exports against their endpoint bindings.
    ///
    /// Run after composition and before publication. An unresolved override stays
    /// on the formatter path so preparation does not change dispatch-time errors.
    pub fn lower_programs(
        &mut self,
        endpoints: &(impl TurnEndpointLookup + ?Sized),
        primary_model_name: &str,
    ) -> Result<()> {
        self.lower_programs_with_timing(endpoints, primary_model_name, None, true)
    }

    /// Lower programs with an externally owned dataset-load timing recorder.
    ///
    /// Identical to [`Self::lower_programs`], but reports the dominant
    /// preparation phases (each compile pass, each publication freeze, and the
    /// arena validation inside it) to `timing`. The recorder only reads a clock
    /// and cheap size counters; it cannot change what is compiled or published.
    ///
    /// `has_warmup_phase` says whether the run that will consume this dataset
    /// plans a warmup phase. Warmup programs are read only on a warmup-phase
    /// dispatch (`request.rs` selects `programs.warmup(..)` solely for
    /// `CreditPhase::Warmup`), so a run with no warmup phase would compile a
    /// full per-conversation variant that nothing can ever read. Passing `true`
    /// is always correct; passing `false` is a pure no-op for such a run and
    /// skips that pass.
    pub fn lower_programs_with_timing(
        &mut self,
        endpoints: &(impl TurnEndpointLookup + ?Sized),
        primary_model_name: &str,
        timing: Option<&DatasetLoadTimingRecorder>,
        has_warmup_phase: bool,
    ) -> Result<()> {
        self.log_preparation_census("before-lowering");
        // Park the three fields `compile_body_programs` publishes so a failed
        // compilation or freeze can restore them, leaving the published
        // authored data and previous binding untouched. Cloning the whole
        // dataset instead would also deep-copy `index` — one hash-map entry and
        // one key allocation per conversation, hundreds of thousands of them on
        // a large corpus — even though compilation never reads or writes it.
        // Parking an already-shared handle costs a refcount bump, not a copy;
        // `Arc<dyn SegmentStore>` and `Arc<[_]>` have no `Default` placeholder,
        // so the shared clone is the cheapest move-out.
        // Park an extra shared handle first: `Arc::clone` cannot run inside the
        // `&mut` borrow `mem::replace` takes.
        let shared_segments = Arc::clone(&self.segments);
        let segments = std::mem::replace(&mut self.segments, shared_segments);
        let shared_roots = Arc::clone(&self.context_roots);
        let context_roots = std::mem::replace(&mut self.context_roots, shared_roots);
        let request_programs = self.request_programs.take();
        let result =
            self.compile_body_programs(endpoints, primary_model_name, timing, has_warmup_phase);
        if result.is_err() {
            self.segments = segments;
            self.context_roots = context_roots;
            self.request_programs = request_programs;
            return result;
        }
        self.log_preparation_census("after-body-plans");
        result
    }

    /// Compile shared prompt programs, complete envelopes, and authored exports.
    /// Warmup owns a first-turn variant for host-system folding. Request specs
    /// are interned once; unsupported structural requests retain their original
    /// dispatch-time formatting and validation behavior.
    fn compile_body_programs(
        &mut self,
        endpoints: &(impl TurnEndpointLookup + ?Sized),
        primary_model_name: &str,
        timing: Option<&DatasetLoadTimingRecorder>,
        has_warmup_phase: bool,
    ) -> Result<()> {
        self.request_programs = None;
        let mut context = {
            let _span = timing.map(|timing| timing.span("compile_context_new"));
            request_programs::CompileContext::new(self)?
        };
        {
            let _span = timing.map(|timing| timing.span("compile_bound_programs"));
            self.compile_bound_programs(endpoints, primary_model_name, &mut context, timing)?;
        }
        {
            let _span = timing.map(|timing| timing.span("compile_static_envelopes"));
            self.compile_static_envelopes(endpoints, primary_model_name, &mut context)?;
        }
        // Warmup programs are read only by a `CreditPhase::Warmup` dispatch, so
        // a run with no warmup phase never observes them. The conservative
        // caller passes `true`.
        if has_warmup_phase {
            let _span = timing.map(|timing| timing.span("compile_warmup_programs"));
            self.compile_warmup_programs(endpoints, primary_model_name, &mut context, timing)?;
        } else {
            // Publish the phase as a measured zero so a reader can tell "the
            // pass was skipped by design" from "the pass was not instrumented".
            if let Some(timing) = timing {
                timing.record_accumulated("compile_warmup_programs", 0);
                timing.record_counters(&[("rb_warmup_skipped_no_phase", 1)]);
            }
        }
        {
            let _span = timing.map(|timing| timing.span("compile_request_programs"));
            self.compile_request_programs(endpoints, primary_model_name, context, timing)
        }
    }

    fn compile_static_envelopes(
        &self,
        endpoints: &(impl TurnEndpointLookup + ?Sized),
        model: &str,
        context: &mut request_programs::CompileContext,
    ) -> Result<()> {
        let store = self.segments.as_ref();
        for (position, conversation) in self.conversations.iter().enumerate() {
            if conversation.dag.is_some() {
                continue;
            }
            let mode = self.context_mode(conversation);
            let static_mode = matches!(
                mode,
                ConversationContextMode::MessageArrayWithResponses
                    | ConversationContextMode::DeltasWithResponses
            );
            // The system and user prompts are conversation-level constants, so
            // resolve them once per conversation on first use instead of
            // re-parsing the same two handles for every turn (delta_programs
            // hoists them the same way). Resolving lazily keeps a conversation
            // whose turns are all already bound from paying for prompts it
            // never reads.
            let mut prompts: Option<(Option<Arc<str>>, Option<String>)> = None;
            for (index, turn) in conversation.turns.iter().enumerate() {
                if context.profile[position][index].is_some() || (!static_mode && index != 0) {
                    continue;
                }
                let Some(endpoint) = endpoints
                    .endpoint_for(turn.endpoint.as_deref())
                    .filter(|endpoint| endpoint.precomputable_body())
                else {
                    continue;
                };
                if raw_body_handle(turn, store)?.is_some()
                    || turn_has_tool_results(store, turn)?
                    || (token_ids_handle(turn, store)?.is_some()
                        && !endpoint.descriptor().requires_raw_token_ids)
                {
                    continue;
                }
                let Some(turns) = self.selections[position].static_turns(
                    store,
                    conversation,
                    index,
                    endpoint.splices_lowered_wires(),
                )?
                else {
                    continue;
                };
                let (system, user) = match &mut prompts {
                    Some(prompts) => &*prompts,
                    slot @ None => &*slot.insert((
                        resolve_prompt(store, conversation.system)?.map(Arc::<str>::from),
                        resolve_prompt(store, conversation.user_context)?,
                    )),
                };
                let request = PreparedRequest::new(
                    model,
                    &turns,
                    system.clone(),
                    user.as_deref(),
                    CreditPhase::Profiling,
                    None,
                    None,
                    Some(conversation.session_id.as_str()),
                );
                if let Ok(plan) = endpoint.format_payload(&request) {
                    // `prebuilt_if_static` collapses the field plan to a
                    // prebuilt body, which carries no per-turn structure, so the
                    // boundary is read off the plan first.
                    let current_turn_boundary = plan.current_turn_boundary().cloned();
                    context.profile[position][index] = context.envelope(
                        plan.prebuilt_if_static(endpoint.descriptor().supports_streaming),
                        current_turn_boundary,
                        endpoint,
                        model,
                        store,
                        endpoint.prepared_image_count(&request),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn compile_warmup_programs(
        &mut self,
        endpoints: &(impl TurnEndpointLookup + ?Sized),
        primary_model: &str,
        context: &mut request_programs::CompileContext,
        timing: Option<&DatasetLoadTimingRecorder>,
    ) -> Result<()> {
        use aiperf_core::segment_store::program::{ProgramId, PromptItem};
        /// One compiled warmup program: its reusable envelope, the compiled
        /// program, the reserved prompt field, and the current-turn boundary.
        type WarmupProgram = (
            BodyPlan,
            ProgramId,
            usize,
            Option<aiperf_core::model::exchange::endpoint::CurrentTurnBoundary>,
        );
        /// One conversation's compiled warmup program, before its wires are
        /// interned into the shared store.
        ///
        /// The fan-out phase returns these read-only against the frozen base
        /// store; the serial phase consumes them in source order so wire
        /// interning and program-node allocation stay deterministic.
        struct WarmupCompiled {
            envelope: BodyPlan,
            field: usize,
            wires: smallvec::SmallVec<[bytes::Bytes; 1]>,
            current_turn_boundary:
                Option<aiperf_core::model::exchange::endpoint::CurrentTurnBoundary>,
            tokens: u64,
            images: u32,
            message_handles: smallvec::SmallVec<[Handle; 1]>,
        }
        /// One conversation's result from the fan-out phase.
        struct WarmupOutcome {
            compiled: Option<WarmupCompiled>,
            counts: PassCounts,
            phases: WarmupPhaseNanos,
        }
        /// Per-region durations accumulated inside one fan-out unit.
        #[derive(Default, Clone, Copy)]
        struct WarmupPhaseNanos {
            probe: u64,
            resolve: u64,
            compile_body: u64,
            request_new: u64,
            handles: u64,
        }
        impl WarmupPhaseNanos {
            fn add(&mut self, unit: Self) {
                self.probe += unit.probe;
                self.resolve += unit.resolve;
                self.compile_body += unit.compile_body;
                self.request_new += unit.request_new;
                self.handles += unit.handles;
            }
            /// Publish the summed regions as the same accumulated spans the
            /// serial loop recorded, so a reader keeps the decomposition.
            ///
            /// These are summed per-unit durations, not one contiguous
            /// interval: under a fan-out several units run at once, so a
            /// region's total can exceed the enclosing phase's wall duration.
            /// Read them as work done, not as elapsed time.
            fn publish(self, timing: Option<&DatasetLoadTimingRecorder>) {
                if let Some(timing) = timing {
                    timing.record_accumulated("rb_warmup_probe", self.probe);
                    timing.record_accumulated("rb_warmup_resolve", self.resolve);
                    timing.record_accumulated("rb_warmup_compile_body", self.compile_body);
                    timing.record_accumulated("rb_warmup_request_new", self.request_new);
                    timing.record_accumulated("rb_warmup_handles", self.handles);
                }
            }
        }
        // Source binding already compiled its own warmup variants, including
        // carrier patches and image evidence. This pass only owns ordinary roots.
        if !self.conversations.iter().any(|conversation| {
            conversation
                .turns
                .first()
                .is_some_and(|turn| turn.message_program.is_none())
        }) {
            return Ok(());
        }
        let mut store =
            aiperf_core::segment_store::LayeredSegmentBuilder::over(Arc::clone(&self.segments))?;
        context.builder.new_layer(store.write_layer())?;

        // Resolve each conversation's endpoint binding once on the calling
        // thread. `&dyn PreparedEndpoint` is `Send + Sync`, so the fan-out can
        // hold these without requiring `TurnEndpointLookup: Sync`.
        let bound: Vec<Option<&dyn PreparedEndpoint>> = self
            .conversations
            .iter()
            .map(|conversation| {
                conversation
                    .turns
                    .first()
                    .and_then(|turn| endpoints.endpoint_for(turn.endpoint.as_deref()))
            })
            .collect();

        // Phase A: every unit reads only the frozen base store and its bound
        // endpoint, and returns owned intermediate data, so units are
        // independent and this half fans out. The warmup layer is still empty,
        // which makes reads through the base identical to reads through it.
        let base: &dyn SegmentStore = self.segments.as_ref();
        let compile_unit = |position: usize,
                            conversation: &Conversation|
         -> Result<WarmupOutcome> {
            let mut counts = PassCounts::default();
            let mut phases = WarmupPhaseNanos::default();
            if conversation
                .turns
                .first()
                .is_some_and(|turn| turn.message_program.is_some())
            {
                return Ok(WarmupOutcome {
                    compiled: None,
                    counts,
                    phases,
                });
            }
            let mut probe_acc = SpanAcc::new(timing, "rb_warmup_probe");
            let mut resolve_acc = SpanAcc::new(timing, "rb_warmup_resolve");
            let mut compile_acc = SpanAcc::new(timing, "rb_warmup_compile_body");
            let mut request_new_acc = SpanAcc::new(timing, "rb_warmup_request_new");
            let mut handles_acc = SpanAcc::new(timing, "rb_warmup_handles");
            let compiled = (|| -> Result<Option<WarmupCompiled>> {
                let Some(turn) = conversation.turns.first() else {
                    return Ok(None);
                };
                let Some(endpoint) = bound[position] else {
                    return Ok(None);
                };
                if endpoint.message_program_policy().is_none() {
                    return Ok(None);
                }
                let Some(mut tokens) = turn.input_tokens else {
                    return Ok(None);
                };
                probe_acc.start();
                let unlowerable = conversation.dag.is_some()
                    || raw_body_handle(turn, base)?.is_some()
                    || token_ids_handle(turn, base)?.is_some()
                    || (turn_has_tool_results(base, turn)? && conversation.has_live_delta_rows);
                probe_acc.stop();
                if unlowerable {
                    return Ok(None);
                }
                counts.conversations += 1;
                counts.turns += 1;
                let mode = self.context_mode(conversation);
                resolve_acc.start();
                let Some(turns) =
                    self.selections[position].static_turns(base, conversation, 0, false)?
                else {
                    resolve_acc.stop();
                    return Ok(None);
                };
                let system = resolve_prompt(base, conversation.system)?;
                let user = resolve_prompt(base, conversation.user_context)?;
                resolve_acc.stop();
                let request = PreparedRequest::new(
                    primary_model,
                    &turns,
                    system.as_deref().map(Into::into),
                    user.as_deref(),
                    CreditPhase::Warmup,
                    None,
                    None,
                    Some(conversation.session_id.as_str()),
                );
                compile_acc.start();
                counts.compile_body += 1;
                let Ok(compiled) = endpoint.compile_body_program(&request) else {
                    compile_acc.stop();
                    return Ok(None);
                };
                compile_acc.stop();
                request_new_acc.start();
                let Some(images) = compiled.image_count(endpoint) else {
                    request_new_acc.stop();
                    return Ok(None);
                };
                let aiperf_core::endpoints::registry::PreparedBodyCompilation::Messages {
                    envelope,
                    field,
                    wires,
                    current_turn_boundary,
                    ..
                } = compiled
                else {
                    request_new_acc.stop();
                    return Ok(None);
                };
                request_new_acc.stop();
                handles_acc.start();
                for handle in [conversation.system, conversation.user_context]
                    .into_iter()
                    .flatten()
                {
                    if let Some(count) = base.required_node(handle)?.token_count() {
                        tokens = tokens.checked_add(count as u64).ok_or_else(|| {
                            DatasetError::Validation("warmup token count overflow".into())
                        })?;
                    }
                }
                tokens = tokens
                    .checked_add(
                        crate::dataset::request::selected_tool_tokens(conversation, 0, mode)
                            .unwrap_or_default(),
                    )
                    .ok_or_else(|| {
                        DatasetError::Validation("warmup tool token count overflow".into())
                    })?;
                let message_handles = crate::dataset::request::body_message_handles(turn, base)?;
                handles_acc.stop();
                counts.body_handles += 1;
                Ok(Some(WarmupCompiled {
                    envelope,
                    field,
                    wires,
                    current_turn_boundary,
                    tokens,
                    images,
                    message_handles,
                }))
            })()?;
            phases.probe = probe_acc.total_ns;
            phases.resolve = resolve_acc.total_ns;
            phases.compile_body = compile_acc.total_ns;
            phases.request_new = request_new_acc.total_ns;
            phases.handles = handles_acc.total_ns;
            Ok(WarmupOutcome {
                compiled,
                counts,
                phases,
            })
        };
        // Phase B: serial and in source order. Interning appends to one content
        // writer and `ProgramBuilder::node` hash-conses into one arena, so this
        // half cannot fan out without changing node identity or dedup reach.
        //
        // The two phases alternate over bounded chunks: a unit's wires are the
        // serialized first-turn messages, so holding every unit's wires at once
        // would add roughly one corpus of transient bytes to peak RSS. A chunk
        // bounds that to `WARMUP_FANOUT_CHUNK` units while still giving the pool
        // enough work to amortize scheduling.
        let builder = &mut context.builder;
        let mut pending: Vec<Option<WarmupProgram>> = Vec::with_capacity(self.conversations.len());
        let mut wires_acc = SpanAcc::new(timing, "rb_warmup_wires");
        let mut counts = PassCounts::default();
        let mut phases = WarmupPhaseNanos::default();
        let parallel = warmup_parallel(self.conversations.len());
        for chunk_start in (0..self.conversations.len()).step_by(WARMUP_FANOUT_CHUNK) {
            let chunk_end = (chunk_start + WARMUP_FANOUT_CHUNK).min(self.conversations.len());
            let chunk = &self.conversations[chunk_start..chunk_end];
            // Keep one `Result` per unit rather than `Result<Vec<_>>`: the
            // serial loop published the first error in source order, and a
            // collected `Result` would publish whichever unit failed first in
            // time.
            let outcomes: Vec<Result<WarmupOutcome>> = if parallel {
                use rayon::prelude::*;
                chunk
                    .par_iter()
                    .enumerate()
                    .map(|(offset, conversation)| compile_unit(chunk_start + offset, conversation))
                    .collect()
            } else {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(offset, conversation)| compile_unit(chunk_start + offset, conversation))
                    .collect()
            };
            for outcome in outcomes {
                let WarmupOutcome {
                    compiled,
                    counts: unit_counts,
                    phases: unit_phases,
                } = outcome?;
                counts.merge(unit_counts);
                phases.add(unit_phases);
                let Some(compiled) = compiled else {
                    pending.push(None);
                    continue;
                };
                let mut prefix = ProgramId::EMPTY;
                wires_acc.start();
                for (wire_position, wire) in compiled.wires.iter().enumerate() {
                    counts.intern_wire += 1;
                    let view = request_programs::intern_message_wire_counted(
                        &mut store,
                        &compiled.message_handles,
                        wire_position,
                        wire,
                        &mut counts.intern_candidates,
                    )?;
                    prefix = builder.node(Some(prefix), &[PromptItem::Seg(view)], 0, 0, &store)?;
                }
                let id =
                    builder.node(Some(prefix), &[], compiled.tokens, compiled.images, &store)?;
                wires_acc.stop();
                counts.program_push += 1;
                pending.push(Some((
                    compiled.envelope,
                    id,
                    compiled.field,
                    compiled.current_turn_boundary,
                )));
            }
        }
        wires_acc.publish();
        phases.publish(timing);
        // The compilation counter is thread-local test evidence; the fan-out
        // compiled on worker threads, so publish the total on this one.
        #[cfg(any(test, feature = "test-util"))]
        for _ in 0..counts.compile_body {
            note_body_compilation();
        }
        let mut spec_acc = SpanAcc::new(timing, "rb_warmup_spec");
        for (position, entry) in pending.into_iter().enumerate() {
            if let Some((envelope, id, field, current_turn_boundary)) = entry {
                let turn = &self.conversations[position].turns[0];
                let endpoint = endpoints
                    .endpoint_for(turn.endpoint.as_deref())
                    .ok_or_else(|| {
                        DatasetError::Validation("warmup endpoint binding is missing".into())
                    })?;
                spec_acc.start();
                counts.spec_intern += 1;
                context.warmup[position][0] = Some(context.request(
                    (
                        envelope,
                        id,
                        field,
                        request_programs::ContextLineage::new(id, 0),
                    ),
                    current_turn_boundary,
                    (endpoint, primary_model),
                    turn,
                    &store,
                )?);
                spec_acc.stop();
            }
        }
        spec_acc.publish();
        counts.publish(timing, "rb_warmup");
        self.segments = {
            let start = timing.map(|timing| timing.mark());
            let observer = timing.map(|timing| timing.freeze_observer("validate_warmup_freeze"));
            let snapshot = store.freeze_with_programs_observed(
                &mut context.builder,
                observer
                    .as_ref()
                    .map(|observer| observer as &dyn FreezePhaseObserver),
            )?;
            if let (Some(timing), Some(start)) = (timing, start) {
                timing.record_with_arena("freeze_warmup", start, || ArenaCounts {
                    entries: snapshot.store.len() as u64,
                    program_nodes: snapshot.programs.len() as u64,
                });
            }
            snapshot.store
        };
        Ok(())
    }

    /// Inspect image evidence owned by a compiled request, not a side table.
    #[cfg(test)]
    pub(crate) fn prepared_image_count(&self, id: &SessionId, turn: usize) -> Option<u32> {
        let (request, programs) = self.request_program(id, turn)?;
        match request.plan {
            aiperf_core::segment_store::program::RequestPlan::Program { program, .. } => {
                Some(programs.arena.node(program).ok()?.counts.images)
            }
            aiperf_core::segment_store::program::RequestPlan::Envelope { spec } => {
                programs.envelope_images(spec)
            }
            aiperf_core::segment_store::program::RequestPlan::RawBody(_) => None,
        }
    }

    /// Origin selected by the trusted loader registry.
    pub fn origin(&self) -> DatasetOrigin {
        self.origin
    }

    /// Whether lowering prepared a cached request for this session turn.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn has_prepared_request(&self, id: &SessionId, turn: usize) -> bool {
        self.request_program(id, turn).is_some()
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn request_program(
        &self,
        id: &SessionId,
        turn: usize,
    ) -> Option<(
        &request_programs::ProgramRequest,
        &request_programs::RequestPrograms,
    )> {
        let position = *self.index.get(id)?;
        let programs = self.request_programs.as_deref()?;
        Some((programs.profile(position, turn)?, programs))
    }

    /// Borrow media-free structural metadata.
    pub fn metadata(&self) -> &DatasetMetadata {
        &self.metadata
    }

    /// Bind the endpoint's token-context behavior to this frozen dataset.
    pub fn with_token_context_policy(mut self, token_context_policy: TokenContextPolicy) -> Self {
        self.metadata.token_context_policy = token_context_policy;
        self
    }

    /// Skip export-only request retention when inputs.json is disabled.
    /// Token dispatch programs, including vLLM's shared compilation pass, remain prepared.
    pub fn without_authored_input_programs(mut self) -> Self {
        self.metadata.needs_authored_input_programs = false;
        self
    }

    /// Resolve the effective context mode for a conversation.
    pub fn context_mode(&self, conversation: &Conversation) -> ConversationContextMode {
        conversation
            .context_mode
            .unwrap_or(self.metadata.default_context_mode)
    }

    /// Validate endpoint-owned representation requirements after composition.
    ///
    /// This pass runs before scheduling, so a prepared endpoint never discovers
    /// missing or mixed raw-token data on the dispatch path.
    pub fn validate_for_endpoint(&self, descriptor: &EndpointDescriptor) -> Result<()> {
        if descriptor.id == "responses"
            && self
                .conversations
                .iter()
                .any(|conversation| conversation.turns.iter().any(|turn| turn.reset_context))
        {
            return Err(DatasetError::Validation(
                "Responses reset_context replay is unsupported: server-side previous_response_id chaining can retain discarded history (including echoed store); use the chat endpoint".into(),
            ));
        }
        if !descriptor.requires_raw_token_ids {
            return Ok(());
        }
        for conversation in self.conversations.iter() {
            if conversation.system.is_some() || conversation.user_context.is_some() {
                return Err(DatasetError::Validation(format!(
                    "endpoint {:?} requires raw token IDs and does not accept system or user-context text in conversation {:?}",
                    descriptor.id,
                    conversation.session_id.as_str()
                )));
            }
            // Only the cumulative policy constrains the context mode. It
            // replays authored IDs plus captured assistant token IDs, which
            // exist only under a mode that splices a live reply into later
            // turns. `None` and `Independent` dispatch exactly the current
            // turn's authored array (`request.rs`'s materializers read
            // `token_ids_handle(current, ..)`, never an accumulation) and
            // report that turn's own input-token count
            // (`ConversationSession::input_tokens` short-circuits for a
            // non-cumulative token turn), so every context mode is equivalent
            // for them.
            if descriptor.token_context_policy == TokenContextPolicy::CumulativeCaptured
                && self.context_mode(conversation)
                    != ConversationContextMode::DeltasWithoutResponses
            {
                return Err(DatasetError::Validation(format!(
                    "endpoint {:?} accumulates captured assistant token IDs and requires {:?} context, but conversation {:?} uses {:?}; author it with --context-mode/dataset.contextMode",
                    descriptor.id,
                    ConversationContextMode::DeltasWithoutResponses,
                    conversation.session_id.as_str(),
                    self.context_mode(conversation),
                )));
            }
            for (turn_index, turn) in conversation.turns.iter().enumerate() {
                if token_ids_handle(turn, self.segments.as_ref())?.is_none() {
                    return Err(DatasetError::Validation(format!(
                        "endpoint {:?} requires raw_token_ids, but conversation {:?} turn {turn_index} has none",
                        descriptor.id,
                        conversation.session_id.as_str()
                    )));
                }
                if raw_body_handle(turn, self.segments.as_ref())?.is_some() {
                    return Err(DatasetError::Validation(format!(
                        "endpoint {:?} requires token-native composition, but conversation {:?} turn {turn_index} retained raw payload bytes",
                        descriptor.id,
                        conversation.session_id.as_str()
                    )));
                }
                if !descriptor.supports_streaming && turn.streaming == Some(true) {
                    return Err(DatasetError::Validation(format!(
                        "endpoint {:?} does not accept streaming token-native turns (conversation {:?} turn {turn_index})",
                        descriptor.id,
                        conversation.session_id.as_str()
                    )));
                }
                if !turn.branch_ids.is_empty() || !turn.prerequisites.is_empty() {
                    return Err(DatasetError::Validation(format!(
                        "endpoint {:?} token-native scheduled input cannot carry graph control on conversation {:?} turn {turn_index}",
                        descriptor.id,
                        conversation.session_id.as_str()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Rebuild a dataset containing roots whose first authored timestamp lies
    /// inside an inclusive millisecond window. DAG descendants of selected
    /// roots are retained as a complete lineage even when they have no own
    /// schedule timestamp. The segment arena remains shared.
    pub fn filter_first_turn_window(
        &self,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
    ) -> Result<Self> {
        reject_live_delta_offset_window(start_ms, end_ms, self.conversations.iter())?;
        for (name, value) in [("start", start_ms), ("end", end_ms)] {
            if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(DatasetError::Validation(format!(
                    "fixed-schedule {name} offset must be finite and non-negative"
                )));
            }
        }
        if start_ms.zip(end_ms).is_some_and(|(start, end)| start > end) {
            return Err(DatasetError::Validation(
                "fixed-schedule start offset must be <= end offset".into(),
            ));
        }
        let mut selected = HashSet::new();
        let mut pending = Vec::new();
        let mut window_excluded = 0_u64;
        for conversation in self.conversations.iter().filter(|conversation| {
            conversation
                .dag
                .as_ref()
                .map(|dag| dag.is_root)
                .unwrap_or(true)
        }) {
            // Fail closed on a timestamp-less root exactly like the
            // `ResidentDatasetView` implementation above (oracle parity,
            // pinned 62510dc2b): silently skipping it would replay
            // only the timed subset. Empty-turn conversations are skipped like
            // the oracle's `if not conv.turns: continue` (pinned ai-dynamo/aiperf @ 62510dc2b).
            let Some(first_turn) = conversation.turns.first() else {
                continue;
            };
            let Some(timestamp) = first_turn.timestamp_ms else {
                return Err(DatasetError::Validation(format!(
                    "First turn of {} missing timestamp_ms",
                    conversation.session_id.as_str()
                )));
            };
            if start_ms.is_none_or(|start| timestamp >= start)
                && end_ms.is_none_or(|end| timestamp <= end)
            {
                if selected.insert(conversation.session_id.clone()) {
                    pending.push(conversation.session_id.clone());
                }
            } else {
                window_excluded += 1;
            }
        }
        // See the `ResidentDatasetView` implementation for the oracle's
        // empty-window raise, its native placement note, and the
        // build-time gate restricting it to the oracle's actual raise set.
        if self.window_filtered_raise() && selected.is_empty() && window_excluded > 0 {
            return Err(DatasetError::Validation(
                crate::dataset::loader::everything_filtered_message(
                    self.source_label(),
                    window_excluded,
                    0,
                    start_ms,
                    end_ms,
                    None,
                ),
            ));
        }
        while let Some(id) = pending.pop() {
            let conversation = self.get(&id)?;
            for child in conversation
                .dag
                .iter()
                .flat_map(|dag| dag.branches.iter())
                .flat_map(|branch| branch.child_conversation_ids.iter())
            {
                if selected.insert(child.clone()) {
                    pending.push(child.clone());
                }
            }
        }
        let conversations = self
            .conversations
            .iter()
            .filter(|conversation| selected.contains(&conversation.session_id))
            .cloned()
            .collect();
        let filtered = Self::new_with_origin(
            conversations,
            self.segments.clone(),
            self.programs.clone(),
            self.metadata.sampling_strategy.clone(),
            self.metadata.default_context_mode,
            self.origin,
        )?
        .with_window_filtered_raise(self.window_filtered_raise);
        Ok(match self.source_label.as_ref() {
            Some(label) => filtered.with_source_label(label.clone()),
            None => filtered,
        })
    }
}

fn validate_conversation_handles(
    conversation: &Conversation,
    segments: &dyn SegmentStore,
    programs: &aiperf_core::segment_store::program::ProgramArena,
    origin: DatasetOrigin,
) -> Result<()> {
    if conversation.turns.is_empty() {
        return Err(DatasetError::Validation(format!(
            "conversation {:?} contains no turns",
            conversation.session_id.as_str()
        )));
    }
    for handle in [conversation.system, conversation.user_context]
        .into_iter()
        .flatten()
    {
        let payload = segments.required_node(handle)?;
        if !matches!(
            payload.metadata,
            ContentMetadata::Text { .. } | ContentMetadata::Message { .. }
        ) {
            return payload_error(handle, "text or message", payload);
        }
    }
    for (turn_index, turn) in conversation.turns.iter().enumerate() {
        validate_turn(conversation, turn_index, turn, segments, programs, origin)?;
    }
    Ok(())
}

fn validate_turn(
    conversation: &Conversation,
    turn_index: usize,
    turn: &Turn,
    segments: &dyn SegmentStore,
    programs: &aiperf_core::segment_store::program::ProgramArena,
    origin: DatasetOrigin,
) -> Result<()> {
    let context = || {
        format!(
            "conversation {:?} turn {turn_index}",
            conversation.session_id.as_str()
        )
    };
    validate_optional_finite(turn.timestamp_ms, "timestamp_ms", &context)?;
    validate_optional_nonnegative(turn.delay_ms, "delay_ms", &context)?;
    validate_optional_nonnegative(
        turn.audio_duration_seconds,
        "audio_duration_seconds",
        &context,
    )?;
    if turn.reset_context && turn.raw_messages.is_none() {
        return Err(DatasetError::Validation(format!(
            "{} reset_context requires raw_messages",
            context()
        )));
    }
    if turn.max_tokens == Some(0) {
        return Err(DatasetError::Validation(format!(
            "{} has max_tokens=0",
            context()
        )));
    }
    if turn
        .tool_walk_start
        .is_some_and(|start| start as usize > turn_index)
    {
        return Err(DatasetError::Validation(format!(
            "{} has tool_walk_start after the current turn",
            context()
        )));
    }
    // The body admits only raw, token-ID, and message segment domains.
    let mut body_has_raw = false;
    let mut body_token_ids: Option<Handle> = None;
    let mut body_has_messages = false;
    for &handle in &turn.body {
        let payload = segments.required_node(handle)?;
        match payload.kind() {
            ContentKind::Raw => body_has_raw = true,
            ContentKind::TokenIds => body_token_ids = Some(handle),
            ContentKind::Message => body_has_messages = true,
            _ => return payload_error(handle, "raw, token-ids, or message", payload),
        }
    }
    // A complete wire body may be a projection of either identity, but trace
    // hashes are not vocabulary IDs. Refuse both at dataset admission, before
    // materializers can select one and discard the other.
    if turn.trace_hash_ids.is_some() && body_token_ids.is_some() {
        return Err(DatasetError::ConflictingPromptIdentity { context: context() });
    }
    let formatted = !turn.content.is_empty() || turn.raw_messages.is_some() || body_has_messages;
    if body_has_raw && formatted {
        return Err(DatasetError::Validation(format!(
            "{} combines raw_payload with formatted content",
            context()
        )));
    }
    if body_token_ids.is_some() && formatted {
        return Err(DatasetError::Validation(format!(
            "{} combines raw_token_ids with formatted content",
            context()
        )));
    }
    if turn.raw_messages.is_some() && body_has_messages {
        return Err(DatasetError::Validation(format!(
            "{} combines raw_messages with message handles",
            context()
        )));
    }

    for group in &turn.content {
        if group.intentional_empty {
            if origin != DatasetOrigin::Synthetic
                || group.kind == MediaKind::Text
                || !group.handles.is_empty()
                || !group.uuids.is_empty()
            {
                return Err(DatasetError::Validation(format!(
                    "{} has invalid intentional-empty {:?} content group {:?}",
                    context(),
                    group.kind,
                    group.name
                )));
            }
        } else if group.handles.is_empty() {
            return Err(DatasetError::Validation(format!(
                "{} has an empty {:?} content group {:?}",
                context(),
                group.kind,
                group.name
            )));
        }
        for handle in &group.handles {
            let payload = segments.required_node(*handle)?;
            match (group.kind, payload.metadata) {
                (MediaKind::Text, ContentMetadata::Text { .. }) => {}
                (expected, ContentMetadata::Media { kind, .. }) if expected == kind => {}
                (MediaKind::Text, _) => return payload_error(*handle, "text", payload),
                (_, _) => return payload_error(*handle, "matching media", payload),
            }
        }
    }
    for handle in [
        turn.raw_messages,
        turn.tools,
        turn.raw_system,
        turn.extra_body,
        turn.extra_headers,
        turn.request_parameters,
    ]
    .into_iter()
    .flatten()
    {
        let payload = segments.required_node(handle)?;
        if !matches!(payload.metadata, ContentMetadata::Raw { .. }) {
            return payload_error(handle, "raw", payload);
        }
    }
    if let Some(handle) = body_token_ids {
        let payload = segments.required_node(handle)?;
        if !matches!(payload.metadata, ContentMetadata::TokenIds { token_ids, .. } if !token_ids.is_empty())
        {
            return payload_error(handle, "non-empty token-ids", payload);
        }
        let count = u64::try_from(payload.token_count().unwrap_or_default()).map_err(|_| {
            DatasetError::Validation(format!("{} raw token count exceeds u64", context()))
        })?;
        if turn.input_tokens != Some(count) {
            return Err(DatasetError::Validation(format!(
                "{} declares input_tokens={:?} but raw_token_ids contains {count} IDs",
                context(),
                turn.input_tokens
            )));
        }
    }
    if let Some(program) = turn.trace_hash_ids {
        programs.validate_trace_hash_ids(program, segments)?;
    }
    for prerequisite in &turn.prerequisites {
        match prerequisite.kind {
            PrerequisiteKind::SpawnJoin if prerequisite.branch_id.is_none() => {
                return Err(DatasetError::Validation(format!(
                    "{} has spawn_join without branch_id",
                    context()
                )));
            }
            PrerequisiteKind::ChildSessionComplete
                if prerequisite.child_conversation_ids.is_empty() =>
            {
                return Err(DatasetError::Validation(format!(
                    "{} has child_session_complete without child ids",
                    context()
                )));
            }
            PrerequisiteKind::Timer
                if prerequisite
                    .timer_seconds
                    .is_none_or(|seconds| !seconds.is_finite() || seconds < 0.0) =>
            {
                return Err(DatasetError::Validation(format!(
                    "{} has timer prerequisite without a finite non-negative duration",
                    context()
                )));
            }
            PrerequisiteKind::ExternalEvent
                if prerequisite.event_name.as_deref().is_none_or(str::is_empty) =>
            {
                return Err(DatasetError::Validation(format!(
                    "{} has external_event without event_name",
                    context()
                )));
            }
            PrerequisiteKind::Barrier
                if prerequisite.barrier_id.as_deref().is_none_or(str::is_empty) =>
            {
                return Err(DatasetError::Validation(format!(
                    "{} has barrier without barrier_id",
                    context()
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Resolve one authored turn for precompute exactly the way profiling dispatch
/// resolves it: a dialect that splices lowered wires gets the wire-only resolve,
/// which skips copying the turn's composed content out of the store — content
/// the formatter never reads for a lowered turn — while every other dialect
/// keeps the full content resolve its formatter may still draw from.
///
/// The copy this skips is not bounded by the turn: a delta-mode continuation
/// resolve walks the whole history each time, so precomputing turn *N* with the
/// content resolve holds the session's accumulated prompt strings live at once.
/// On real long-session traces (thousands of turns, ~10⁵-token turns) that
/// transient working set, multiplied across the parallel precompute lanes,
/// exhausts memory before the plan cache itself matters.
fn resolve_precompute_turn(
    store: &dyn SegmentStore,
    turn: &Turn,
    spliced: bool,
) -> Result<EndpointTurn> {
    crate::dataset::request::resolve_turn_for_preparation(store, turn, spliced)
}

/// Emit through the actual progress owner for an isolated process diagnostic proof.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub fn probe_build_progress(phase: &str, done: usize, total: usize) {
    report_build_progress(phase, done, total);
}

/// Emit dataset-build progress without per-conversation spam: one
/// DEBUG completion line per stage, a DEBUG tick at roughly every 5%, and
/// per-conversation detail at TRACE. The default console carries the oracle's
/// dataset summary instead (`sampling strategy: ...`), so nothing here is INFO.
/// The parallel body-plans stage takes the counter with `fetch_add`, so
/// intermediate emission order can race; only the `done == total` completion
/// line is guaranteed, where the count is unambiguous.
/// Cheap enough to call in the hot loop: one modulo; the subscriber's level
/// filter, not an early return, drops the DEBUG/TRACE ticks.
pub fn report_build_progress(phase: &str, done: usize, total: usize) {
    if total == 0 {
        return;
    }
    if done == total {
        tracing::debug!(done, total, phase, "dataset build progress");
        return;
    }
    let step = (total / 20).max(1);
    if done.is_multiple_of(step) {
        tracing::debug!(done, total, phase, "dataset build progress");
    } else {
        tracing::trace!(done, total, phase, "dataset build progress");
    }
}

/// @env type: bool
/// @env default: const
/// @env description: Developer diagnostic: log a memory census — segment-store bytes per payload kind, conversation/turn counts, and process RSS — at the two resident-preparation boundaries (`before-lowering` and `after-body-plans`). Enabled only by a true Python-style boolean (`1/true/t/yes/y/on`); unset, empty, false, or unparseable values disable it. Not part of any artifact or protocol contract.
const DATASET_CENSUS_ENV: &str = "AIPERF_DATASET_CENSUS";
const DEFAULT_DATASET_CENSUS: bool = false;

/// Whether the preparation census is enabled: `AIPERF_DATASET_CENSUS` parses
/// as a true Python-style boolean; unset, empty, or false values disable.
fn preparation_census_enabled() -> bool {
    let Ok(value) = std::env::var(DATASET_CENSUS_ENV) else {
        return DEFAULT_DATASET_CENSUS;
    };
    aiperf_core::env::parse_python_bool(
        DATASET_CENSUS_ENV,
        &value,
        aiperf_core::env::BoolValueRedaction::Redact,
    )
    .unwrap_or(DEFAULT_DATASET_CENSUS)
}

/// This process's resident set in bytes, read from `/proc/self/status` on
/// Linux; `None` elsewhere so census logging stays portable.
#[cfg(target_os = "linux")]
fn resident_bytes() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: usize = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kb * 1024)
}

/// Non-Linux platforms report no resident set in the preparation census.
#[cfg(not(target_os = "linux"))]
fn resident_bytes() -> Option<usize> {
    None
}

fn payload_error<T>(handle: Handle, expected: &'static str, payload: NodeView<'_>) -> Result<T> {
    Err(DatasetError::PayloadKind {
        handle,
        expected,
        actual: payload.kind_name(),
    })
}

fn validate_optional_finite(
    value: Option<f64>,
    field: &str,
    context: &dyn Fn() -> String,
) -> Result<()> {
    if value.is_some_and(|value| !value.is_finite()) {
        return Err(DatasetError::Validation(format!(
            "{} has non-finite {field}",
            context()
        )));
    }
    Ok(())
}

fn validate_optional_nonnegative(
    value: Option<f64>,
    field: &str,
    context: &dyn Fn() -> String,
) -> Result<()> {
    if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(DatasetError::Validation(format!(
            "{} has invalid {field}",
            context()
        )));
    }
    Ok(())
}

fn validate_dag(conversations: &[Conversation], index: &HashMap<SessionId, usize>) -> Result<()> {
    let mut branch_owner = HashMap::new();
    let mut edges: HashMap<&SessionId, Vec<&SessionId>> = HashMap::new();

    for conversation in conversations {
        let Some(dag) = &conversation.dag else {
            continue;
        };
        if dag.is_root {
            if dag.agent_depth != 0
                || dag.parent_conversation_id.is_some()
                || dag.root_conversation_id != conversation.session_id
            {
                return Err(DatasetError::Validation(format!(
                    "root conversation {:?} has inconsistent DAG lineage",
                    conversation.session_id.as_str()
                )));
            }
        } else if (dag.parent_conversation_id.is_some() && dag.agent_depth == 0)
            || (dag.parent_conversation_id.is_none() && dag.agent_depth != 0)
        {
            return Err(DatasetError::Validation(format!(
                "child conversation {:?} has inconsistent DAG lineage",
                conversation.session_id.as_str()
            )));
        }

        let mut declared = HashSet::new();
        for branch in &dag.branches {
            if branch.child_conversation_ids.is_empty() {
                return Err(DatasetError::Validation(format!(
                    "branch {:?} contains no children",
                    branch.branch_id.as_str()
                )));
            }
            if branch.mode == ConversationBranchMode::Fork
                && branch.dispatch_timing == DispatchTiming::Pre
            {
                return Err(DatasetError::Validation(format!(
                    "fork branch {:?} cannot dispatch pre-session",
                    branch.branch_id.as_str()
                )));
            }
            if !declared.insert(branch.branch_id.clone())
                || branch_owner
                    .insert(branch.branch_id.clone(), &conversation.session_id)
                    .is_some()
            {
                return Err(DatasetError::Validation(format!(
                    "duplicate DAG branch id {:?}",
                    branch.branch_id.as_str()
                )));
            }
            let mut branch_children = HashSet::new();
            for child_id in &branch.child_conversation_ids {
                if !branch_children.insert(child_id) {
                    return Err(DatasetError::Validation(format!(
                        "branch {:?} repeats child {:?}",
                        branch.branch_id.as_str(),
                        child_id.as_str()
                    )));
                }
                let child = index
                    .get(child_id)
                    .map(|position| &conversations[*position]);
                let Some(child) = child else {
                    return Err(DatasetError::Validation(format!(
                        "branch {:?} references unknown child {:?}",
                        branch.branch_id.as_str(),
                        child_id.as_str()
                    )));
                };
                let Some(child_dag) = &child.dag else {
                    return Err(DatasetError::Validation(format!(
                        "DAG child {:?} has no lineage metadata",
                        child_id.as_str()
                    )));
                };
                let valid_lineage = match branch.mode {
                    ConversationBranchMode::Fork => {
                        child_dag.parent_conversation_id.as_ref() == Some(&conversation.session_id)
                            && child_dag.agent_depth == dag.agent_depth + 1
                            && child_dag.root_conversation_id == dag.root_conversation_id
                            && !child_dag.is_root
                    }
                    ConversationBranchMode::Spawn => {
                        !child_dag.is_root
                            && (child_dag.parent_conversation_id.is_none()
                                || child_dag.parent_conversation_id.as_ref()
                                    == Some(&conversation.session_id))
                    }
                };
                if !valid_lineage {
                    return Err(DatasetError::Validation(format!(
                        "DAG child {:?} lineage does not match {:?} parent {:?}",
                        child_id.as_str(),
                        branch.mode,
                        conversation.session_id.as_str()
                    )));
                }
                edges
                    .entry(&conversation.session_id)
                    .or_default()
                    .push(child_id);
            }
        }

        let mut seen_on_turns = HashSet::new();
        let mut earlier = HashSet::new();
        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            for branch_id in &turn.branch_ids {
                if !declared.contains(branch_id) || !seen_on_turns.insert(branch_id.clone()) {
                    return Err(DatasetError::Validation(format!(
                        "conversation {:?} turn {turn_index} references unknown or repeated branch {:?}",
                        conversation.session_id.as_str(),
                        branch_id.as_str()
                    )));
                }
            }
            for prerequisite in &turn.prerequisites {
                if let Some(branch_id) = &prerequisite.branch_id
                    && !earlier.contains(branch_id)
                {
                    return Err(DatasetError::Validation(format!(
                        "conversation {:?} turn {turn_index} prerequisite references branch {:?} before it is declared",
                        conversation.session_id.as_str(),
                        branch_id.as_str()
                    )));
                }
            }
            earlier.extend(turn.branch_ids.iter().cloned());
        }
        if seen_on_turns != declared {
            return Err(DatasetError::Validation(format!(
                "conversation {:?} has branch descriptors not attached to exactly one turn",
                conversation.session_id.as_str()
            )));
        }
    }

    for conversation in conversations {
        if let Some(dag) = &conversation.dag
            && !dag.is_root
            && !edges
                .values()
                .any(|children| children.contains(&&conversation.session_id))
        {
            return Err(DatasetError::Validation(format!(
                "DAG child {:?} is not referenced by its parent",
                conversation.session_id.as_str()
            )));
        }
    }

    // No branch edge means no cycle is possible. Row-oriented formats carry no
    // DAG at all, so the traversal below would allocate two hash sets and hash
    // every session id to prove a graph with no edges is acyclic.
    if edges.is_empty() {
        return Ok(());
    }

    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    for conversation in conversations {
        visit_dag(
            &conversation.session_id,
            &edges,
            &mut visiting,
            &mut visited,
        )?;
    }
    Ok(())
}

fn visit_dag<'a>(
    id: &'a SessionId,
    edges: &HashMap<&'a SessionId, Vec<&'a SessionId>>,
    visiting: &mut HashSet<&'a SessionId>,
    visited: &mut HashSet<&'a SessionId>,
) -> Result<()> {
    if visited.contains(id) {
        return Ok(());
    }
    if !visiting.insert(id) {
        return Err(DatasetError::Validation(format!(
            "DAG cycle reaches conversation {:?}",
            id.as_str()
        )));
    }
    if let Some(children) = edges.get(id) {
        for child in children {
            visit_dag(child, edges, visiting, visited)?;
        }
    }
    visiting.remove(id);
    visited.insert(id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig, TokenContextPolicy};
    use aiperf_core::registry::registry_id::RegistryId as EndpointId;
    use bytes::Bytes;

    use super::*;
    use crate::dataset::model::{
        BranchId, ContentGroup, ConversationBranch, DagMetadata, DispatchTiming, SessionId,
    };
    use aiperf_core::segment_store::LayeredSegmentBuilder;

    fn one_turn(id: &str, handle: Handle) -> Conversation {
        let mut conversation = Conversation::new(id);
        conversation.turns.push(Turn {
            body: smallvec::smallvec![handle],
            ..Turn::default()
        });
        conversation
    }

    #[test]
    fn unmarked_empty_groups_and_invalid_empty_media_are_rejected() {
        let cases = [
            (MediaKind::Image, false, false, DatasetOrigin::General),
            (MediaKind::Image, true, false, DatasetOrigin::General),
            (MediaKind::Text, true, false, DatasetOrigin::Synthetic),
            (MediaKind::Image, true, true, DatasetOrigin::Synthetic),
        ];
        for (kind, intentional_empty, has_uuid, origin) in cases {
            let mut conversation = Conversation::new("nonsynthetic");
            conversation.turns.push(Turn {
                content: smallvec::smallvec![ContentGroup {
                    kind,
                    name: "media".into(),
                    handles: smallvec::smallvec![],
                    uuids: if has_uuid {
                        smallvec::smallvec!["uuid".into()]
                    } else {
                        smallvec::smallvec![]
                    },
                    intentional_empty,
                }],
                input_tokens: Some(0),
                ..Turn::default()
            });
            assert!(matches!(
                Dataset::new_with_origin(
                    vec![conversation],
                    Arc::new(LayeredSegmentBuilder::new().freeze().unwrap()),
                    Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                    "sequential",
                    ConversationContextMode::DeltasWithoutResponses,
                    origin,
                ),
                Err(DatasetError::Validation(_))
            ));
        }
    }

    /// A conversation's turns are gathered by `push`, whose first allocation
    /// otherwise reserves capacity for four elements. `Conversation::new`
    /// reserves exactly one turn instead, so the common single-turn
    /// conversation never carries the three unused slots: on a row-oriented
    /// corpus that is the difference between 7.1 GB and 1.8 GB of turn storage
    /// for 2.5M conversations.
    #[test]
    fn frozen_conversations_do_not_reserve_unused_turn_capacity() {
        let mut pool = LayeredSegmentBuilder::new();
        let ids = pool.intern_token_ids([1_u32, 2]).unwrap();
        let conversations: Vec<_> = (0..64)
            .map(|index| {
                let mut conversation = Conversation::new(format!("s{index}"));
                conversation.turns.push(Turn {
                    body: Turn::dispatch_body(None, Some(ids), &[]),
                    input_tokens: Some(2),
                    ..Turn::default()
                });
                conversation
            })
            .collect();
        let dataset = Dataset::new(
            conversations,
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        assert_eq!(dataset.conversations().len(), 64);
        for conversation in dataset.conversations() {
            assert_eq!(conversation.turns.len(), 1);
            assert_eq!(
                conversation.turns.capacity(),
                1,
                "a frozen single-turn conversation must not reserve unused turn capacity"
            );
        }
    }

    #[test]
    fn cumulative_token_endpoint_requires_delta_response_capture() {
        let mut pool = LayeredSegmentBuilder::new();
        let ids = pool.intern_token_ids([1_u32, 2]).unwrap();
        let mut conversation = Conversation::new("token-session");
        conversation.turns.push(Turn {
            body: Turn::dispatch_body(None, Some(ids), &[]),
            input_tokens: Some(2),
            ..Turn::default()
        });
        let dataset = Dataset::new(
            vec![conversation],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let registry = EndpointRegistry::builtin().unwrap();
        let mut descriptor = *registry
            .prepare(
                &EndpointId::new("vllm_generate").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap()
            .descriptor();
        descriptor.token_context_policy = TokenContextPolicy::CumulativeCaptured;

        let error = dataset.validate_for_endpoint(&descriptor).unwrap_err();
        assert!(error.to_string().contains("DeltasWithoutResponses"));
    }

    #[test]
    fn independent_token_endpoint_accepts_any_context_mode() {
        // `vllm_generate` sends one turn's authored token array per request and
        // bypasses every encoder, so the conversation's context mode does not
        // change what it dispatches. The shipped synthetic raw-token composer
        // emits `DeltasWithoutResponses`, which must remain acceptable.
        let registry = EndpointRegistry::builtin().unwrap();
        let prepared = registry
            .prepare(
                &EndpointId::new("vllm_generate").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        assert_eq!(
            prepared.descriptor().token_context_policy,
            TokenContextPolicy::Independent
        );
        for mode in [
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::MessageArrayWithResponses,
        ] {
            let mut pool = LayeredSegmentBuilder::new();
            let ids = pool.intern_token_ids([1_u32, 2]).unwrap();
            let mut conversation = Conversation::new("token-session");
            conversation.turns.push(Turn {
                body: Turn::dispatch_body(None, Some(ids), &[]),
                input_tokens: Some(2),
                ..Turn::default()
            });
            let dataset = Dataset::new(
                vec![conversation],
                Arc::new(pool.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                mode,
            )
            .unwrap();
            dataset
                .validate_for_endpoint(prepared.descriptor())
                .unwrap_or_else(|error| panic!("{mode:?} rejected: {error}"));
        }
    }

    #[test]
    fn insertion_order_lookup_and_metadata_are_preserved() {
        let mut pool = LayeredSegmentBuilder::new();
        let message = pool
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"hi"}"#),
                vec![1_u32].into_boxed_slice(),
            )
            .unwrap();
        let dataset = Dataset::new(
            vec![one_turn("b", message), one_turn("a", message)],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();

        assert_eq!(
            dataset
                .conversation_ids()
                .map(SessionId::as_str)
                .collect::<Vec<_>>(),
            vec!["b", "a"]
        );
        assert_eq!(
            dataset.get(&SessionId::from("a")).unwrap().session_id,
            "a".into()
        );
        assert_eq!(dataset.metadata().total_turn_count, 2);
        assert_eq!(dataset.metadata().average_turn_count, 1.0);
    }

    #[test]
    fn authored_generate_projection_preserves_invalid_body_staging_and_view_positions() {
        for invalid in [
            br#""not an object""#.as_slice(),
            b"[1]".as_slice(),
            b"5".as_slice(),
            b"{".as_slice(),
        ] {
            let mut pool = LayeredSegmentBuilder::new();
            let message = pool
                .intern_message(
                    "user",
                    Bytes::from_static(br#"{"role":"user","content":"hi"}"#),
                    vec![1_u32].into_boxed_slice(),
                )
                .unwrap();
            let mut measured = one_turn("measured", message);
            measured.turns[0].extra_body = Some(
                pool.intern_raw(Bytes::from_static(br#"{"generate":true}"#))
                    .unwrap(),
            );
            let mut bad = one_turn("unselected", message);
            bad.turns[0].extra_body =
                Some(pool.intern_raw(Bytes::copy_from_slice(invalid)).unwrap());
            let mut prewarm = one_turn("prewarm", message);
            prewarm.turns[0].extra_body = Some(
                pool.intern_raw(Bytes::from_static(br#"{"generate":false}"#))
                    .unwrap(),
            );
            // The bad row must still load: selecting a different timestamp
            // window or sampler position never materializes its invalid body.
            let dataset = Dataset::new(
                vec![measured, bad, prewarm],
                Arc::new(pool.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap();
            let cloned = dataset.clone();
            assert!(Arc::ptr_eq(
                &dataset.authored_generate,
                &cloned.authored_generate
            ));
            let view = ResidentDatasetView::full(Arc::new(cloned));
            assert_eq!(view.authored_generate(0, 0), Some(true));
            assert_eq!(view.authored_generate(1, 0), None);
            assert_eq!(view.authored_generate(2, 0), Some(false));
            let subset = view.derive(Arc::from([2_usize, 0])).unwrap();
            assert_eq!(subset.selected_positions().collect::<Vec<_>>(), [2, 0]);
            assert_eq!(subset.authored_generate(2, 0), Some(false));
            assert_eq!(subset.authored_generate(0, 0), Some(true));
            assert_eq!(subset.authored_generate(1, 0), None);
            assert_eq!(subset.authored_generate(2, 1), None);
            assert!(matches!(
                crate::dataset::request::turn_generate(
                    view.segments().as_ref(),
                    &view.conversation_at(1).unwrap().turns[0],
                ),
                Err(DatasetError::InvalidWire(_))
            ));
        }
    }

    #[test]
    fn resident_view_shares_dataset_and_preserves_authored_positions() {
        let dataset = Arc::new(test_dataset_with_session_ids(["zeta", "alpha", "mu"]));
        let view = ResidentDatasetView::full(dataset.clone());
        let subset = view.derive(Arc::from([2_usize, 0])).unwrap();

        assert!(view.shares_resident_dataset_with(&subset));
        assert_eq!(subset.selected_positions().collect::<Vec<_>>(), vec![2, 0]);
        assert_eq!(subset.conversation_at(2).unwrap().session_id.as_str(), "mu");
        assert_eq!(
            subset.metadata_at(0).unwrap().conversation_id.as_str(),
            "zeta"
        );
        assert!(!subset.has_prepared_request(2, 0));
        assert!(subset.selection(0).is_some());
        assert!(subset.conversation_at(1).is_none());
        assert!(subset.metadata_at(1).is_none());
        assert!(!subset.has_prepared_request(1, 0));
        assert!(subset.selection(1).is_none());
        assert!(matches!(
            crate::dataset::request::ConversationSession::from_view(subset, SessionId::from("alpha")),
            Err(DatasetError::UnknownSession(id)) if id.as_str() == "alpha"
        ));
    }

    #[test]
    fn resident_view_cache_lookups_keep_original_positions_after_reordering() {
        let dataset = Arc::new(test_dataset_with_distinct_cached_entries());
        let view = ResidentDatasetView::full(dataset.clone());
        let subset = view.derive(Arc::from([2_usize, 0])).unwrap();

        let programs = subset.request_programs().unwrap();
        let expected = dataset
            .request_program(&SessionId::from("mu"), 0)
            .unwrap()
            .0;
        let first = dataset
            .request_program(&SessionId::from("zeta"), 0)
            .unwrap()
            .0;
        assert_ne!(
            expected.plan, first.plan,
            "the test needs distinct resident entries"
        );
        assert!(subset.has_prepared_request(2, 0));
        assert_eq!(programs.profile(2, 0).unwrap().plan, expected.plan);
        assert!(!subset.has_prepared_request(1, 0));
        assert_eq!(
            dataset.prepared_image_count(&SessionId::from("mu"), 0),
            Some(1)
        );
        assert_eq!(
            dataset.prepared_image_count(&SessionId::from("zeta"), 0),
            Some(0)
        );
    }

    #[test]
    fn resident_views_keep_cross_layer_handles_and_wire_bytes_identical() {
        let mut builder = LayeredSegmentBuilder::new();
        let parent = builder
            .intern_raw(Bytes::from_static(br#"{"layer":"parent"}"#))
            .unwrap();
        builder.new_layer().unwrap();
        let authored = Bytes::from_static(b" \t{\"messages\":[],\"layer\":\"child\"}\n");
        let child = builder.intern_raw(authored.clone()).unwrap();
        assert_eq!(parent.layer(), 0);
        assert_eq!(child.layer(), 1);

        let dataset = Arc::new(
            Dataset::new(
                vec![one_turn("parent", parent), one_turn("child", child)],
                Arc::new(builder.freeze().unwrap()),
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap(),
        );
        let full = ResidentDatasetView::full(dataset);
        let subset = full.derive(Arc::from([1_usize])).unwrap();

        let full_handle = full.conversation_at(1).unwrap().turns[0].body[0];
        let subset_handle = subset.conversation_at(1).unwrap().turns[0].body[0];
        assert_eq!(full_handle, child, "full view retains the original handle");
        assert_eq!(
            subset_handle, child,
            "derived view must not rebase the handle"
        );
        assert!(full.shares_resident_dataset_with(&subset));
        assert_eq!(
            full.segments().required_node(parent).unwrap().kind(),
            ContentKind::Raw,
            "the shared snapshot retains the earlier layer independently of ancestry"
        );
        assert!(Arc::ptr_eq(full.programs(), subset.programs()));

        let full_wire = aiperf_core::segment_store::body_plan::JsonBodyMaterializer::materialize(
            &BodyPlan::raw(full_handle),
            full.segments().as_ref(),
            &aiperf_core::model::exchange::endpoint::Overrides::new(),
        )
        .unwrap();
        let subset_wire = aiperf_core::segment_store::body_plan::JsonBodyMaterializer::materialize(
            &BodyPlan::raw(subset_handle),
            subset.segments().as_ref(),
            &aiperf_core::model::exchange::endpoint::Overrides::new(),
        )
        .unwrap();
        assert_eq!(full_wire, authored);
        assert_eq!(subset_wire, authored);
        // Freeze may relocate authored bytes into a sealed chunk. Dispatch must
        // share that frozen backing, not allocate another body per resident view.
        let sealed = full
            .segments()
            .bytes(full.segments().view(child).unwrap())
            .unwrap();
        assert_eq!(sealed, authored.as_ref());
        assert_eq!(full_wire.as_ptr(), sealed.as_ptr());
        assert_eq!(subset_wire.as_ptr(), sealed.as_ptr());
    }

    #[test]
    fn resident_view_rejects_positions_outside_the_parent_selection() {
        let view = ResidentDatasetView::full(Arc::new(test_dataset_with_session_ids(["a", "b"])));
        let subset = view.derive(Arc::from([1_usize])).unwrap();

        let error = subset.derive(Arc::from([0_usize])).unwrap_err();

        assert!(
            matches!(error, DatasetError::Validation(message) if message.contains("not selected"))
        );
    }

    /// Deterministic pseudo-random draw for the membership-equivalence sweep.
    /// A fixed-seed LCG keeps the case list stable across runs.
    fn membership_sweep_draw(state: &mut u64) -> usize {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(*state >> 33).expect("shifted state fits usize")
    }

    /// `contains_position` answers from a membership index rather than the
    /// selected position list. This is the equivalence proof for that index:
    /// every accessor that funnels through it must agree with a reference set
    /// built from `selected_positions()`, for the dense `full()` view and for
    /// reordered sparse derived views alike.
    #[test]
    fn position_membership_matches_the_selected_position_list() {
        const COUNT: usize = 64;
        let (message, segments) = dag_message();
        let conversations = (0..COUNT)
            .map(|index| one_turn(&format!("session-{index}"), message))
            .collect();
        let dataset = Arc::new(
            Dataset::new(
                conversations,
                segments,
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .expect("valid conversations construct"),
        );

        let full = ResidentDatasetView::full(Arc::clone(&dataset));
        assert!(
            matches!(full.membership, PositionMembership::Dense { len } if len == COUNT),
            "a whole-dataset view must take the dense membership arm"
        );
        let mut views = vec![full.clone()];
        // An identity subset in authored order is dense even though it is
        // derived, and an empty subset is dense with no members.
        views.push(
            full.derive(Arc::from((0..COUNT).collect::<Vec<_>>()))
                .expect("identity subset derives"),
        );
        views.push(
            full.derive(Arc::from(Vec::new()))
                .expect("empty subset derives"),
        );
        // Reordered and gapped subsets take the sparse arm.
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for _ in 0..8 {
            let mut selected: Vec<usize> = (0..COUNT)
                .filter(|_| !membership_sweep_draw(&mut state).is_multiple_of(3))
                .collect();
            for index in (1..selected.len()).rev() {
                let swap = membership_sweep_draw(&mut state) % (index + 1);
                selected.swap(index, swap);
            }
            views.push(full.derive(Arc::from(selected)).expect("subset derives"));
        }
        assert!(
            views
                .iter()
                .any(|view| matches!(view.membership, PositionMembership::Sparse(_))),
            "the sparse membership arm must be exercised"
        );

        for view in &views {
            let reference: HashSet<usize> = view.selected_positions().collect();
            assert_eq!(
                view.selected_positions().count(),
                reference.len(),
                "selected positions stay distinct"
            );
            // One past the end catches an off-by-one in the dense bound check.
            for position in 0..COUNT + 2 {
                let selected = reference.contains(&position);
                assert_eq!(
                    view.contains_position(position),
                    selected,
                    "membership disagrees with the position list at {position}"
                );
                assert_eq!(
                    view.conversation_at(position).is_some(),
                    selected,
                    "conversation_at disagrees at {position}"
                );
                assert_eq!(
                    view.metadata_at(position).is_some(),
                    selected,
                    "metadata_at disagrees at {position}"
                );
                assert_eq!(
                    view.selection(position).is_some(),
                    selected,
                    "selection disagrees at {position}"
                );
            }
            for position in 0..COUNT {
                let session_id = SessionId::from(format!("session-{position}"));
                assert_eq!(
                    view.position_for_session(&session_id),
                    reference.contains(&position).then_some(position),
                    "position_for_session disagrees at {position}"
                );
            }
            // The sampling boundary reads the same membership: compare it
            // against the reference filter over the same position list.
            let expected: Vec<usize> = view
                .selected_positions()
                .filter(|position| {
                    dataset.metadata().conversations[*position]
                        .dag
                        .as_ref()
                        .map(|dag| dag.is_root)
                        .unwrap_or(true)
                })
                .collect();
            assert_eq!(
                view.sampleable_positions().collect::<Vec<_>>(),
                expected,
                "sampleable_positions disagrees with the position list"
            );
        }
    }

    /// The projection an external issuer drives its conversation cursor from.
    /// It must be indexed by *sampling* order (what a sampler's
    /// `at_position` addresses), not by resident order, and it must exclude DAG
    /// descendants exactly as `sampleable_positions` does — otherwise draw `d`
    /// would be told a different conversation's turn count.
    #[test]
    fn sampleable_turn_counts_follow_sampling_order_and_exclude_dag_descendants() {
        let (message, segments) = dag_message();
        let (root, child) = valid_dag_conversations(message);
        let mut three_turns = one_turn("three", message);
        three_turns.turns.push(Turn {
            body: smallvec::smallvec![message],
            ..Turn::default()
        });
        three_turns.turns.push(Turn {
            body: smallvec::smallvec![message],
            ..Turn::default()
        });
        let single = one_turn("single", message);
        let dataset = Arc::new(
            Dataset::new(
                vec![root, child, three_turns, single],
                segments,
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .expect("valid conversations construct"),
        );
        let view = ResidentDatasetView::full(dataset);

        assert_eq!(
            view.sampleable_positions().collect::<Vec<_>>(),
            vec![0, 2, 3],
            "the DAG descendant is retained for context but is not sampleable"
        );
        assert_eq!(
            view.sampleable_turn_counts(),
            vec![1, 3, 1],
            "turn counts must line up with the sampleable draw order, not resident order"
        );
    }

    #[test]
    fn sampleable_metadata_excludes_dag_descendants() {
        let (message, segments) = dag_message();
        let (root, child) = valid_dag_conversations(message);
        let standalone = one_turn("standalone", message);
        let dataset = Dataset::new(
            vec![root, child, standalone],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("valid root, child, and standalone conversations construct");

        let sampleable_ids = dataset
            .sampleable_metadata()
            .map(|metadata| metadata.conversation_id.as_str())
            .collect::<Vec<_>>();

        assert_eq!(sampleable_ids, ["root", "standalone"]);
    }

    #[test]
    fn fixed_window_view_filter_first_turn_window_keeps_descendants_without_copying_conversations()
    {
        let dataset = Arc::new(test_dataset_with_dag_window());
        let view = ResidentDatasetView::full(dataset.clone());
        let filtered = view
            .filter_first_turn_window(Some(10.0), Some(20.0))
            .unwrap();

        assert!(filtered.shares_resident_dataset_with(&view));
        assert_eq!(
            filtered.selected_positions().collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(
            filtered.sampleable_positions().collect::<Vec<_>>(),
            vec![1],
            "the fixed window retains descendants for context but samples only the root"
        );
    }

    /// `assistant_responses='live'` delta sessions depend on every earlier row,
    /// so a fixed-schedule offset window over them fails closed exactly like the
    /// oracle's load-time rejection instead of selecting a corrupted subset.
    #[test]
    fn first_turn_window_rejects_live_delta_sessions() {
        let (message, segments) = dag_message();
        let mut live = one_turn("live", message);
        live.turns[0].timestamp_ms = Some(10.0);
        live.has_live_delta_rows = true;
        let mut plain = one_turn("plain", message);
        plain.turns[0].timestamp_ms = Some(30.0);
        let dataset = Dataset::new(
            vec![live, plain],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();

        let error = dataset
            .filter_first_turn_window(Some(10.0), None)
            .expect_err("a start offset over live delta sessions must fail closed");
        assert!(
            matches!(error, DatasetError::Validation(ref message) if message.contains(
                "mooncake trace: timestamp offset filtering (start_offset=10, end_offset=none) cannot be combined with assistant_responses='live' entries."
            )),
            "unexpected error: {error}"
        );

        let error = dataset
            .filter_first_turn_window(None, Some(40.0))
            .expect_err("an end offset over live delta sessions must fail closed");
        assert!(
            matches!(error, DatasetError::Validation(ref message) if message.contains(
                "(start_offset=none, end_offset=40) cannot be combined"
            )),
            "unexpected error: {error}"
        );

        dataset
            .filter_first_turn_window(None, None)
            .expect("no offsets configured means no window is applied");
    }

    /// The fixed-schedule window's everything-filtered raise is a native-only
    /// diagnostic enabled only for the built-in Mooncake, Bailian and H CUA Perf
    /// formats, reporting source, offsets and excluded count for an empty selection.
    /// Error wording follows the Python oracle at `0787354a`.
    #[test]
    fn first_turn_window_empty_selection_raises_the_offset_diagnostic() {
        let (message, segments) = dag_message();
        let mut first = one_turn("first", message);
        first.turns[0].timestamp_ms = Some(50.0);
        let mut second = one_turn("second", message);
        second.turns[0].timestamp_ms = Some(150.0);
        // A timestamp-less conversation cannot reach this diagnostic: it
        // fails closed with the missing-timestamp raise above first (see
        // `first_turn_window_untimed_root_preempts_the_everything_filtered_diagnostic`).
        let dataset = Dataset::new(
            vec![first, second],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("valid conversations construct")
        .with_source_label("/traces/mooncake.jsonl".to_owned())
        .with_window_filtered_raise(true);
        let view = ResidentDatasetView::full(Arc::new(dataset));

        let error = view
            .filter_first_turn_window(Some(2_000.0), Some(4_000.0))
            .expect_err("a window excluding every entry must raise")
            .to_string();
        assert_eq!(
            error,
            "invalid dataset: No trace entries remain in /traces/mooncake.jsonl after \
             filtering: 2 outside the fixed-schedule offset window (start 2000 ms, end 4000 \
             ms); check --fixed-schedule-start-offset and --fixed-schedule-end-offset against \
             the trace's timestamps.",
            "unexpected error: {error}"
        );
    }

    /// Without the build-time flag the same empty selection keeps the
    /// pre-existing behavior — the oracle's override loaders (burst_gpt,
    /// sagemaker_data_capture, baseten) never raise the everything-filtered
    /// message, so their datasets fail downstream exactly as before.
    #[test]
    fn first_turn_window_empty_selection_without_the_flag_does_not_raise() {
        let (message, segments) = dag_message();
        let mut first = one_turn("first", message);
        first.turns[0].timestamp_ms = Some(50.0);
        let dataset = Dataset::new(
            vec![first],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("valid conversations construct")
        .with_source_label("/traces/burst.csv".to_owned());
        let view = ResidentDatasetView::full(Arc::new(dataset));
        let filtered = view
            .filter_first_turn_window(Some(2_000.0), Some(4_000.0))
            .expect("flag unset: the window filters without the raise");
        assert_eq!(filtered.selected_positions().count(), 0);
    }

    /// Oracle parity (pinned 62510dc2b): a loaded root whose first
    /// turn lacks `timestamp_ms` fails the view build with the strategy's
    /// missing-timestamp message instead of being silently dropped, so a
    /// partially-untimed trace can never replay only its timed subset. The
    /// raise is unconditional on the window: the oracle's loader (pinned 62510dc2b) keeps
    /// timestamp-less rows and its strategy raises for them whether or not
    /// offsets are configured.
    #[test]
    fn first_turn_window_untimed_root_fails_closed_naming_the_conversation() {
        let (message, segments) = dag_message();
        let mut timed = one_turn("timed", message);
        timed.turns[0].timestamp_ms = Some(50.0);
        let timeless = one_turn("timeless", message);
        let dataset = Dataset::new(
            vec![timed, timeless],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("valid conversations construct");
        let view = ResidentDatasetView::full(Arc::new(dataset));

        for (start, end) in [(None, None), (Some(10.0), Some(100.0))] {
            let error = view
                .filter_first_turn_window(start, end)
                .expect_err("an untimed root must fail the fixed-schedule window");
            assert!(
                matches!(error, DatasetError::Validation(ref message)
                    if message == "First turn of timeless missing timestamp_ms"),
                "unexpected error: {error}"
            );
        }
    }

    /// The missing-timestamp raise precedes the everything-filtered
    /// diagnostic: the view loop raises at the untimed root before the
    /// empty-selection check runs. That diagnostic is a native-only
    /// oracle-shaped addition — the pinned oracle's `load_dataset` filters,
    /// groups, logs, and returns with no everything-filtered raise; an untimed
    /// session survives loading and reaches the strategy raise regardless of
    /// the window.
    #[test]
    fn first_turn_window_untimed_root_preempts_the_everything_filtered_diagnostic() {
        let (message, segments) = dag_message();
        let mut first = one_turn("first", message);
        first.turns[0].timestamp_ms = Some(50.0);
        let timeless = one_turn("timeless", message);
        let dataset = Dataset::new(
            vec![first, timeless],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("valid conversations construct")
        .with_source_label("/traces/mooncake.jsonl".to_owned())
        .with_window_filtered_raise(true);
        let view = ResidentDatasetView::full(Arc::new(dataset));

        let error = view
            .filter_first_turn_window(Some(2_000.0), Some(4_000.0))
            .expect_err("the untimed root raises even when the window excludes every timed root")
            .to_string();
        assert_eq!(
            error, "invalid dataset: First turn of timeless missing timestamp_ms",
            "unexpected error: {error}"
        );
    }

    /// The `Dataset` form fails closed identically.
    #[test]
    fn first_turn_window_dataset_form_untimed_root_fails_closed() {
        let (message, segments) = dag_message();
        let mut timed = one_turn("timed", message);
        timed.turns[0].timestamp_ms = Some(50.0);
        let timeless = one_turn("timeless", message);
        let dataset = Dataset::new(
            vec![timed, timeless],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("valid conversations construct");

        let error = dataset
            .filter_first_turn_window(None, None)
            .expect_err("the Dataset form raises the same missing-timestamp error");
        assert!(
            matches!(error, DatasetError::Validation(ref message)
                if message == "First turn of timeless missing timestamp_ms"),
            "unexpected error: {error}"
        );
    }

    /// The `Dataset` form raises the same message, and a partially selecting
    /// window preserves the provenance label for later phases.
    #[test]
    fn first_turn_window_dataset_form_raises_and_preserves_the_label() {
        let (message, segments) = dag_message();
        let mut first = one_turn("first", message);
        first.turns[0].timestamp_ms = Some(50.0);
        let mut second = one_turn("second", message);
        second.turns[0].timestamp_ms = Some(150.0);
        let dataset = Dataset::new(
            vec![first, second],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("valid conversations construct")
        .with_source_label("/traces/bailian.data".to_owned())
        .with_window_filtered_raise(true);

        let error = dataset
            .clone()
            .filter_first_turn_window(Some(2_000.0), None)
            .expect_err("the Dataset form raises the same diagnostic")
            .to_string();
        assert_eq!(
            error,
            "invalid dataset: No trace entries remain in /traces/bailian.data after \
             filtering: 2 outside the fixed-schedule offset window (start 2000 ms, end None \
             ms); check --fixed-schedule-start-offset and --fixed-schedule-end-offset against \
             the trace's timestamps.",
            "unexpected error: {error}"
        );

        let kept = dataset
            .filter_first_turn_window(Some(100.0), None)
            .expect("a window selecting one entry succeeds");
        assert_eq!(kept.source_label(), "/traces/bailian.data");
        assert!(
            kept.window_filtered_raise(),
            "the flag survives the windowed rebuild like the label"
        );
    }

    /// The guard scopes to the conversations the window would actually select:
    /// a view that already excludes every live delta session windows cleanly.
    #[test]
    fn first_turn_window_allows_views_without_live_delta_sessions() {
        let (message, segments) = dag_message();
        let mut live = one_turn("live", message);
        live.turns[0].timestamp_ms = Some(10.0);
        live.has_live_delta_rows = true;
        let mut plain = one_turn("plain", message);
        plain.turns[0].timestamp_ms = Some(30.0);
        let dataset = Arc::new(
            Dataset::new(
                vec![live, plain],
                segments,
                Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                "sequential",
                ConversationContextMode::DeltasWithoutResponses,
            )
            .unwrap(),
        );
        let view = ResidentDatasetView::full(dataset);
        let recorded_only = view.derive(Arc::from([1_usize])).unwrap();

        let filtered = recorded_only
            .filter_first_turn_window(Some(10.0), Some(40.0))
            .expect("a view containing only recorded sessions accepts a window");

        assert_eq!(filtered.selected_positions().collect::<Vec<_>>(), vec![1]);
    }

    fn valid_dag_conversations(message: Handle) -> (Conversation, Conversation) {
        let branch_id = BranchId::from("root:0");
        let mut root = one_turn("root", message);
        root.turns[0].branch_ids.push(branch_id.clone());
        root.dag = Some(DagMetadata {
            branches: smallvec::smallvec![ConversationBranch {
                branch_id,
                child_conversation_ids: smallvec::smallvec![SessionId::from("child")],
                mode: ConversationBranchMode::Spawn,
                dispatch_timing: DispatchTiming::Post,
                background: false,
            }],
            is_root: true,
            agent_depth: 0,
            parent_conversation_id: None,
            root_conversation_id: SessionId::from("root"),
        });
        let mut child = one_turn("child", message);
        child.dag = Some(DagMetadata {
            branches: smallvec::smallvec![],
            is_root: false,
            agent_depth: 1,
            parent_conversation_id: Some(SessionId::from("root")),
            root_conversation_id: SessionId::from("root"),
        });

        (root, child)
    }

    fn dag_message() -> (Handle, Arc<dyn SegmentStore>) {
        let mut pool = LayeredSegmentBuilder::new();
        let message = pool
            .intern_message(
                "user",
                Bytes::from_static(br#"{"role":"user","content":"hi"}"#),
                vec![1_u32].into_boxed_slice(),
            )
            .unwrap();
        (message, Arc::new(pool.freeze().unwrap()))
    }

    fn test_dataset_with_session_ids<const N: usize>(session_ids: [&str; N]) -> Dataset {
        let (message, segments) = dag_message();
        let conversations = session_ids
            .into_iter()
            .map(|session_id| one_turn(session_id, message))
            .collect();
        Dataset::new(
            conversations,
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap()
    }

    fn test_dataset_with_dag_window() -> Dataset {
        let (message, segments) = dag_message();
        let mut outside = one_turn("outside", message);
        outside.turns[0].timestamp_ms = Some(0.0);
        let (mut selected_root, child) = valid_dag_conversations(message);
        selected_root.turns[0].timestamp_ms = Some(10.0);
        Dataset::new(
            vec![outside, selected_root, child],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap()
    }

    fn prepared_chat() -> Box<dyn PreparedEndpoint> {
        EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &EndpointId::new("chat").unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap()
    }

    fn content_conversation(id: &str, text: Handle, image: Option<Handle>) -> Conversation {
        let mut content = smallvec::smallvec![ContentGroup {
            kind: MediaKind::Text,
            name: "text".into(),
            handles: smallvec::smallvec![text],
            uuids: smallvec::smallvec![],
            intentional_empty: false,
        }];
        if let Some(image) = image {
            content.push(ContentGroup {
                kind: MediaKind::Image,
                name: "image".into(),
                handles: smallvec::smallvec![image],
                uuids: smallvec::smallvec![],
                intentional_empty: false,
            });
        }
        let mut conversation = Conversation::new(id);
        conversation.turns.push(Turn {
            content,
            ..Turn::default()
        });
        conversation
    }

    fn test_dataset_with_distinct_cached_entries() -> Dataset {
        let mut pool = LayeredSegmentBuilder::new();
        let zeta_text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"zeta"),
                u32::try_from(vec![1].len()).unwrap(),
            )
            .unwrap();
        let alpha_text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"alpha"),
                u32::try_from(vec![2].len()).unwrap(),
            )
            .unwrap();
        let mu_text = pool
            .intern_text(
                String::from("user"),
                Bytes::from_static(b"mu"),
                u32::try_from(vec![3].len()).unwrap(),
            )
            .unwrap();
        let mu_image = pool
            .intern_media(
                MediaKind::Image,
                Bytes::from_static(b"http://example.invalid/mu.png"),
            )
            .unwrap();
        let mut dataset = Dataset::new(
            vec![
                content_conversation("zeta", zeta_text, None),
                content_conversation("alpha", alpha_text, None),
                content_conversation("mu", mu_text, Some(mu_image)),
            ],
            Arc::new(pool.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithResponses,
        )
        .unwrap();
        let endpoint = prepared_chat();
        dataset
            .lower_programs(endpoint.as_ref(), "primary-model")
            .unwrap();
        dataset
    }

    #[test]
    fn dag_valid_lineage_and_branch_attachment_are_accepted() {
        let (message, segments) = dag_message();
        let (root, child) = valid_dag_conversations(message);

        Dataset::new(
            vec![root, child],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
    }

    #[test]
    fn dag_fork_child_with_mismatched_lineage_is_rejected() {
        let (message, segments) = dag_message();
        let (mut root, mut child) = valid_dag_conversations(message);
        root.dag.as_mut().unwrap().branches[0].mode = ConversationBranchMode::Fork;
        child.dag.as_mut().unwrap().agent_depth = 2;

        let error = Dataset::new(
            vec![root, child],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect_err("a Fork child with mismatched lineage must be rejected");

        assert!(matches!(
            error,
            DatasetError::Validation(message)
                if message.contains("lineage does not match Fork parent")
        ));
    }

    #[test]
    fn dag_turn_with_unknown_branch_attachment_is_rejected() {
        let (message, segments) = dag_message();
        let (mut root, child) = valid_dag_conversations(message);
        root.turns[0].branch_ids[0] = BranchId::from("root:unknown");

        let error = Dataset::new(
            vec![root, child],
            segments,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect_err("a turn attachment to an unknown branch must be rejected");

        assert!(matches!(
            error,
            DatasetError::Validation(message)
                if message.contains("references unknown or repeated branch")
        ));
    }

    #[test]
    fn coexisting_raw_body_and_token_ids_keep_the_token_count_validation() {
        let mut pool = LayeredSegmentBuilder::new();
        let raw = pool
            .intern_raw(Bytes::from_static(
                br#"{"messages":[],"token_ids":[1,2,3]}"#,
            ))
            .unwrap();
        let token = pool.intern_token_ids([1_u32, 2, 3]).unwrap();
        let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());

        let mut ok = Conversation::new("ok");
        ok.turns.push(Turn {
            input_tokens: Some(3),
            body: Turn::dispatch_body(Some(raw), Some(token), &[]),
            ..Turn::default()
        });
        let dataset = Dataset::new(
            vec![ok],
            store.clone(),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap();
        assert_eq!(
            dataset.conversations()[0].turns[0].body.as_slice(),
            &[raw, token]
        );

        let mut bad = Conversation::new("bad");
        bad.turns.push(Turn {
            input_tokens: Some(99),
            body: Turn::dispatch_body(Some(raw), Some(token), &[]),
            ..Turn::default()
        });
        let error = Dataset::new(
            vec![bad],
            store,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("raw_token_ids contains 3 IDs"),
            "unexpected error: {error}"
        );
    }

    // One-domain-per-body invariant: only raw, token-ids, and message segments
    // are valid dispatch-body handles, and a raw body cannot coexist with the
    // formatter-driven content/raw_messages representations.
    #[test]
    fn body_rejects_non_dispatch_domains_and_mixed_representations() {
        let mut pool = LayeredSegmentBuilder::new();
        let media = pool
            .intern_media(MediaKind::Image, Bytes::from_static(b"http://x"))
            .unwrap();
        let raw = pool.intern_raw(Bytes::from_static(b"{}")).unwrap();
        let text = pool
            .intern_text(
                "user",
                Bytes::from_static(b"hi"),
                u32::try_from(vec![1_u32].len()).unwrap(),
            )
            .unwrap();
        let store: Arc<dyn SegmentStore> = Arc::new(pool.freeze().unwrap());

        let mut media_body = Conversation::new("media");
        media_body.turns.push(Turn {
            body: smallvec::smallvec![media],
            ..Turn::default()
        });
        let error = Dataset::new(
            vec![media_body],
            store.clone(),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("raw, token-ids, or message"),
            "unexpected error: {error}"
        );

        let mut mixed = Conversation::new("mixed");
        mixed.turns.push(Turn {
            body: Turn::dispatch_body(Some(raw), None, &[]),
            content: smallvec::smallvec![ContentGroup {
                kind: MediaKind::Text,
                name: "text".into(),
                handles: smallvec::smallvec![text],
                uuids: smallvec::smallvec![],
                intentional_empty: false,
            }],
            ..Turn::default()
        });
        let error = Dataset::new(
            vec![mixed],
            store,
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("combines raw_payload with formatted content"),
            "unexpected error: {error}"
        );
    }
}
