// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trie-based incremental lowering session program (`streaming_trie`).
//!
//! Accumulates [`crate::streaming::unit::DeferredRecordedRequestFragment`] fragments, converts each one
//! exactly once into the [`crate::graph::recorded_trace::trie::RecordedRequest`] the non-streaming Dynamo compiler
//! produces, and feeds one owned source window at a time to a run-scoped
//! [`crate::graph::recorded_trace::trie::StatefulRecordedLowerer`]. The lowerer keeps the triebase state across
//! windows, so a window boundary re-runs the trie passes over the accumulated
//! node set and emits segments only for the window's new nodes — already
//! ingested requests are never cloned or re-lowered. Interning goes through the
//! same [`LayeredSegmentBuilder`] and real tokenizer the non-streaming path
//! uses. A shared program arena carries prefix structure independently of
//! parentless content; action dispatch reads the emitted program root.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    rc::Rc,
    sync::Arc,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use smallvec::SmallVec;

use crate::graph::recorded_trace::{
    IdleWarpMode, LoweringSwitches, PartialGraph, PromptCorpus, RecordedRequest,
    StatefulRecordedLowerer, content::CorpusContentSynthesizer,
};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::model::{ChannelSpec, ExecutableGraphNode, LlmNode, StaticEdge};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramArena, ProgramId, ProgramNode, PromptItem};

use crate::streaming::{
    action::ActionExecutionEvent,
    budget::{BudgetError, StreamingResourceBudget},
    eviction::RetainedProgramFrontier,
    failure::SessionFailureCode,
    format::{SessionWatermark, StreamingFormatDescriptor},
    identity::{
        ContentDigest, GlobalSequence, SessionCausalFrontier, StableOrderKey, StableRecordId,
        StableSessionKey, stable_action_id, stable_record_id_from_key, stable_session_key,
    },
    session::{
        DatasetActionSink, SessionClosureCapability, SessionCoordinatorError, SessionPlacement,
        SessionSealReceipt, SessionStateRetention, StreamingSessionCoordinator,
        StreamingSessionPrepareContext, StreamingSessionProgramDescriptor,
        StreamingSessionProgramFactory, ValidatedStreamingSessionProgramConfig,
    },
    source::SourceSeal,
    unit::{
        ActionContentLeaseSet, DatasetActionKind, DatasetActionV1, EventTimeUtc,
        ExecutableDatasetAction, RetainedContentLease, SessionFragmentLease, SessionMutationV1,
        SessionRequestAction, SourcePosition, StateBudgetFailureCode, StreamingSessionFragment,
        UnitProvenance,
    },
};
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;

/// Stable registry identity of this session program.
pub const STREAMING_TRIE_PROGRAM_ID: &str = "streaming_trie";

/// Canonical fragment schema this program joins.
pub const STREAMING_TRIE_FRAGMENT_SCHEMA: &str = "aiperf.stream.session-fragment.v1";

/// Canonical action schema this program emits.
pub const STREAMING_TRIE_ACTION_SCHEMA: &str = "aiperf.action.request.v1";

/// Output token count when the fragment carries none.
const DEFAULT_OUTPUT_TOKENS: usize = 100;

/// Block size when fragments carry none (matches Dynamo default).
const DEFAULT_BLOCK_SIZE: usize = 16;

/// Immutable registry metadata for the streaming-trie session program.
pub static STREAMING_TRIE_SESSION_PROGRAM: StreamingSessionProgramDescriptor =
    StreamingSessionProgramDescriptor {
        id: STREAMING_TRIE_PROGRAM_ID,
        description: "Trie-based incremental lowering of deferred recorded requests",
        fragment_input_schemas: &[STREAMING_TRIE_FRAGMENT_SCHEMA],
        action_schemas: &[STREAMING_TRIE_ACTION_SCHEMA],
        // Windows dispatch as they close, but only a finite source seal proves
        // the trie has seen every producer turn, so it stays the one declared
        // closure event.
        closure: &[SessionClosureCapability::FiniteSeal],
        // BoundedMemory: every node retained for cross-window ancestry owns one
        // item-and-byte lease for the lifetime of the lowerer. Follow sources
        // therefore stop at the authored state-memory envelope instead of hiding
        // unbounded trie growth behind the window-sized pending buffer.
        retention: SessionStateRetention::BoundedMemory,
        placement: SessionPlacement::ControllerCanonical,
        supports_virtual_clock: true,
    };

/// Authored options for one `streaming_trie` session-program component.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingTrieConfig {
    /// Fragment window size; `None` processes all fragments at seal.
    #[serde(default)]
    pub window_size: Option<usize>,
    /// Idle-gap cap in seconds; `None` replays raw recorded gaps.
    #[serde(default)]
    pub idle_gap_cap_seconds: Option<f64>,
    /// Opt into genuine graph dispatch through a host-constructed
    /// `TraceExecutor` instead of this coordinator's flat, ungated
    /// `DatasetActionV1::Request` emission.
    ///
    /// Defaults to `false`, so an existing authored config keeps running the
    /// flat dispatch path unchanged; this field is additive, not a
    /// replacement default. The host (`streaming_execution.rs`) reads this
    /// before calling `StreamingSessionProgramFactory::prepare` and only
    /// constructs and passes `StreamingSessionPrepareContext::graph_window_sink`
    /// when it is `true`.
    #[serde(default)]
    pub graph_dispatch: bool,
    /// Minimum matched content-block run required before a content-parent
    /// causal edge is inferred; `None` disables content-parent-derived
    /// causal edges entirely.
    #[serde(default)]
    pub content_parent_min_match_blocks: Option<usize>,
}

impl StreamingTrieConfig {
    fn validate(&self) -> Result<(), SessionCoordinatorError> {
        if self.window_size == Some(0) {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnsupportedMutation,
            ));
        }
        if self
            .idle_gap_cap_seconds
            .is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnsupportedMutation,
            ));
        }
        if self.content_parent_min_match_blocks == Some(0) {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnsupportedMutation,
            ));
        }
        Ok(())
    }
}

/// Action-emission bookkeeping accompanying each pending `RecordedRequest`.
///
/// `RecordedRequest` carries the trie/content data; this carries the streaming
/// identity needed to emit the `ExecutableDatasetAction`. The fragment's own
/// budget lease is released once its geometry has been converted; `_state_lease`
/// charges the converted request before it enters `pending` and transfers to the
/// lowerer's retained lease set only after lowering commits.
struct PendingMeta {
    session_key: StableSessionKey,
    record_id: StableRecordId,
    event_time: Option<EventTimeUtc>,
    stable_order: StableOrderKey,
    source_position: SourcePosition,
    provenance: UnitProvenance,
    _state_lease: RetainedContentLease,
}

/// Run-scoped coordinator that feeds owned source windows to one stateful
/// recorded-graph lowerer.
pub struct StreamingTrieCoordinator {
    config: StreamingTrieConfig,
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    state_budget: StreamingResourceBudget,
    program_semantic_digest: ContentDigest,
    tokenizer: Arc<dyn TextTokenizer>,
    /// Dialect-erased handle onto a running graph `TraceExecutor` for this
    /// stream, when the run configured genuine graph-driven dispatch.
    ///
    /// `None` preserves this coordinator's original flat, ungated
    /// `DatasetActionV1::Request` dispatch through `scheduled_request`
    /// unchanged. `Some` engages incremental `extend_window` folding instead:
    /// each window's newly discovered nodes/edges/channels are handed to the
    /// executor, which dispatches (and honors firing-gate delays) on its own
    /// schedule rather than through this coordinator's flat action emission.
    graph_window_sink: Option<Rc<dyn crate::streaming::graph_dispatch::GraphWindowSink>>,
    /// Per-node metadata cache the graph sink reads authored input tokens and
    /// per-conversation identity from. Populated transactionally with each
    /// accepted `extend_window` delta; `None` on the flat dispatch path.
    graph_node_metadata: Option<crate::streaming::graph_dispatch::GraphNodeMetadataCache>,
    /// Requests of the open source window, in arrival order.
    pending: Vec<(RecordedRequest, PendingMeta)>,
    /// Incremental frontier over every committed window's leaf roots; a root
    /// is priced once against the arena and pinned until the run ends.
    retained_frontier: RetainedProgramFrontier,
    /// Run-scoped lowerer, constructed once the first fragment latches the
    /// recorded block size.
    lowerer: Option<StatefulRecordedLowerer>,
    /// State-memory leases retained one-for-one with accepted lowerer nodes.
    lowerer_state_leases: Vec<RetainedContentLease>,
    /// Block size latched from the first fragment; a later conflict is refused.
    block_size: Option<usize>,
    /// Per-chain turn counter.
    turn_counts: HashMap<String, usize>,
    /// Global arrival counter across all chains.
    global_order: usize,
    /// Total UTF-8 bytes in accepted node ids, used to reserve the worst-case
    /// heap owned by dense incoming edge and channel strings.
    accepted_node_id_bytes: usize,
    /// Monotonic sequence advanced per ingested fragment.
    next_sequence: u64,
    /// Actions emitted so far, which the causal frontier digest binds.
    emitted_actions: u64,
    /// Latest event time observed.
    latest_event_time: Option<EventTimeUtc>,
    /// Wall-clock origin (Unix seconds) latched from the first ingested
    /// fragment's `event_time_unix_ms`, mirroring the non-streaming Dynamo
    /// loader's `origin_ms = min(start_ms)` normalization
    /// (`crate::graph::dynamo_trace`). `RecordedRequest::start_seconds` must
    /// be graph-relative: `timing::apply_idle_warp`'s `warped_start` and the
    /// resulting `min_start_delay_us` firing gate
    /// (`crate::graph::executor::compute_firing_gate_us`) add it directly to
    /// the executor's own elapsed wall-clock microseconds, so a raw absolute
    /// Unix timestamp there stalls a root node's firing gate decades into the
    /// future instead of at graph start. Source windows arrive in
    /// non-decreasing `event_time_unix_ms` order (the trie lowerer's window
    /// monotonicity requirement), so the first-observed value is the run's
    /// minimum.
    origin_seconds: Option<f64>,
}

impl StreamingTrieCoordinator {
    fn new(config: StreamingTrieConfig, context: &StreamingSessionPrepareContext) -> Self {
        Self {
            config,
            builder: context.builder.clone(),
            programs: context.programs.clone(),
            state_budget: context.session_state_budget.clone(),
            program_semantic_digest: context.program_semantic_digest,
            tokenizer: context.tokenizer.clone(),
            graph_window_sink: context.graph_window_sink.clone(),
            graph_node_metadata: context.graph_node_metadata.clone(),
            pending: Vec::new(),
            retained_frontier: RetainedProgramFrontier::default(),
            lowerer: None,
            lowerer_state_leases: Vec::new(),
            block_size: None,
            turn_counts: HashMap::new(),
            global_order: 0,
            accepted_node_id_bytes: 0,
            next_sequence: 0,
            emitted_actions: 0,
            latest_event_time: None,
            origin_seconds: None,
        }
    }

    fn ingest_fragment(
        &mut self,
        fragment: StreamingSessionFragment,
    ) -> Result<(), SessionCoordinatorError> {
        let SessionMutationV1::DeferredRecordedRequest(deferred) = fragment.mutation else {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnsupportedMutation,
            ));
        };

        // The block size is a property of the whole recorded stream, not of one
        // window: it is latched once and a conflicting later fragment is
        // refused rather than silently re-latched after a window drains.
        let block_size = (deferred.replay.block_size as usize).max(1);
        match self.block_size {
            None => {}
            Some(latched) if latched != block_size => {
                tracing::warn!(
                    latched,
                    observed = block_size,
                    "streaming_trie: recorded block size changed mid-stream"
                );
                return Err(SessionCoordinatorError::session(
                    SessionFailureCode::UnsupportedMutation,
                ));
            }
            Some(_) => {}
        }

        let chain_id = deferred.producer_session_id.clone();
        let turn_index = self.turn_counts.get(&chain_id).copied().unwrap_or(0);
        let global_order = self.global_order;

        let session_key =
            stable_session_key(self.program_semantic_digest.as_bytes(), chain_id.as_bytes());
        let record_id = stable_record_id_from_key(
            session_key.as_bytes(),
            deferred.producer_request_id.as_bytes(),
        );

        // Convert ms to ns for EventTimeUtc, which takes nanoseconds.
        let event_time = deferred
            .recorded
            .event_time_unix_ms
            .checked_mul(1_000_000)
            .and_then(|ns| EventTimeUtc::new(ns).ok());

        let hash_ids: Vec<i128> = deferred
            .replay
            .complete_block_hashes
            .iter()
            .map(|h| h.get())
            .collect();
        let output_tokens = deferred
            .recorded
            .output_tokens
            .map(|v| (v as usize).max(1))
            .unwrap_or(DEFAULT_OUTPUT_TOKENS);

        // Graph-relative start time: latch the run's origin from the first
        // ingested fragment (source windows arrive in non-decreasing
        // `event_time_unix_ms` order, so the first value is the minimum),
        // matching `crate::graph::dynamo_trace`'s `origin_ms` normalization
        // for the non-streaming loader. See `origin_seconds`'s doc comment
        // for why an un-normalized absolute timestamp here stalls graph
        // dispatch's firing gate indefinitely.
        let raw_start_seconds = deferred.recorded.event_time_unix_ms as f64 / 1000.0;
        let origin_seconds = *self.origin_seconds.get_or_insert(raw_start_seconds);

        // Build RecordedRequest directly — the same struct the non-streaming
        // Dynamo compiler produces — so the lowerer sees identical input.
        let request = RecordedRequest {
            node_id: deferred.producer_request_id.clone(),
            chain_id: chain_id.clone(),
            turn_index,
            order: global_order,
            hash_ids,
            input_tokens: deferred.replay.input_length as usize,
            output_tokens,
            start_seconds: raw_start_seconds - origin_seconds,
            duration_seconds: deferred.recorded.total_time_ms.unwrap_or(0.0) / 1000.0,
            model: deferred.recorded.model,
            streaming: deferred.recorded.ttft_ms.is_some(),
            ttft_seconds: deferred.recorded.ttft_ms.map(|ms| ms / 1000.0),
            causal_parent_id: deferred.parent_producer_session_id,
            async_ancestors: HashSet::new(),
            max_tokens: output_tokens,
            extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            adapter_metadata: BTreeMap::new(),
            explicit_tags: None,
            block_lens: None,
        };

        // Charge the converted request before it becomes reachable through
        // `pending`. This applies equally to finite windows and `window_size=None`;
        // there is no transient uncharged buffer.
        let accepted_node_id_bytes = self
            .accepted_node_id_bytes
            .checked_add(request.node_id.len())
            .ok_or_else(|| {
                SessionCoordinatorError::state_budget(StateBudgetFailureCode::PermanentError)
            })?;
        let state_lease =
            acquire_lowerer_state(&self.state_budget, &request, self.accepted_node_id_bytes)?;

        // Commit admission bookkeeping only after the state reservation succeeds.
        self.block_size.get_or_insert(block_size);
        *self.turn_counts.entry(chain_id).or_insert(0) += 1;
        self.global_order += 1;
        self.accepted_node_id_bytes = accepted_node_id_bytes;
        self.next_sequence = self.next_sequence.saturating_add(1);
        if let Some(et) = event_time {
            self.latest_event_time = Some(match self.latest_event_time {
                Some(existing) if existing >= et => existing,
                _ => et,
            });
        }

        self.pending.push((
            request,
            PendingMeta {
                session_key,
                record_id,
                event_time,
                stable_order: fragment.stable_tie_break,
                source_position: fragment.source_position,
                provenance: fragment.provenance,
                _state_lease: state_lease,
            },
        ));
        Ok(())
    }

    /// Move the open source window into the lowerer and emit its actions.
    ///
    /// Only this window's newly emitted nodes become actions: the lowerer
    /// returns the node ids it emitted, in the order the window was fed, so the
    /// cumulative partial graph is read by id instead of rescanned.
    async fn run_window(
        &mut self,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let block_size = self.block_size.unwrap_or(DEFAULT_BLOCK_SIZE);
        let program_digest = *self.program_semantic_digest.as_bytes();
        let tokenizer: Arc<dyn TextTokenizer> = Arc::clone(&self.tokenizer);
        let mut seed = [0u8; 8];
        seed.copy_from_slice(&program_digest[..8]);
        let owned = CorpusContentSynthesizer::build_owned(
            tokenizer.as_ref(),
            PromptCorpus::Coding,
            u64::from_le_bytes(seed),
        )
        .map_err(|e| {
            tracing::warn!(error = %e, "streaming_trie: corpus synthesizer build failed");
            SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
        })?;
        let new_lowerer = if self.lowerer.is_none() {
            Some(
                StatefulRecordedLowerer::new(
                    block_size,
                    self.config.idle_gap_cap_seconds,
                    IdleWarpMode::BusyPeriod,
                    None,
                    String::new(),
                    self.config.content_parent_min_match_blocks,
                    LoweringSwitches::default(),
                )
                .map_err(|e| {
                    tracing::warn!(error = %e, "streaming_trie: lowerer construction failed");
                    SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
                })?,
            )
        } else {
            None
        };

        // All fallible preparation above leaves the committed coordinator state
        // untouched. Only now move the pending window and lowerer into the
        // transaction that knows how to restore both on failure.
        let window = std::mem::take(&mut self.pending);
        let mut requests = Vec::with_capacity(window.len());
        let mut metadata = Vec::with_capacity(window.len());
        for (request, meta) in window {
            requests.push(request);
            metadata.push(meta);
        }
        let had_lowerer = self.lowerer.is_some();
        let mut lowerer = match self.lowerer.take().or(new_lowerer) {
            Some(lowerer) => lowerer,
            None => {
                return Err(SessionCoordinatorError::session(
                    SessionFailureCode::UnsupportedMutation,
                ));
            }
        };
        let mut synthesizer = owned.as_synthesizer();
        let mut leaf_handles = Vec::with_capacity(requests.len());
        let mut callback_error = None;
        // Populated by the callback below only when this stream has a
        // configured GraphWindowSink, so `extend_window` can be called after
        // the lowerer has fully committed the window (successful lowering is
        // the precondition; the callback runs inside the lowerer's own
        // rollback transaction, before that commit).
        let mut graph_window_delta: Option<GraphWindowDelta> = None;
        let graph_window_sink = self.graph_window_sink.clone();
        let lowering_result = {
            let mut builder = self.builder.borrow_mut();
            let mut programs = self.programs.borrow_mut();
            lowerer.push_window(
                &mut requests,
                &mut synthesizer,
                &mut builder,
                &mut programs,
                &mut |_window_idx, _snapshot, graph| {
                    if graph.emitted_node_ids().len() != metadata.len() {
                        let error = SessionCoordinatorError::session(
                            SessionFailureCode::UnsupportedMutation,
                        );
                        callback_error = Some(error);
                        return Err(crate::graph::recorded_trace::RecordedTraceError(
                            "window emission did not cover its fragments".to_owned(),
                        ));
                    }
                    match graph
                        .emitted_node_ids()
                        .iter()
                        .map(|node_id| prompt_leaf(graph.programs(), graph.node(node_id), node_id))
                        .collect::<Result<Vec<_>, _>>()
                    {
                        Ok(handles) => leaf_handles = handles,
                        Err(error) => {
                            let message = error.to_string();
                            callback_error = Some(error);
                            return Err(crate::graph::recorded_trace::RecordedTraceError(message));
                        }
                    }
                    if graph_window_sink.is_some() {
                        graph_window_delta = Some(collect_graph_window_delta(&graph));
                    }
                    Ok(())
                },
            )
        };
        let emitted_ids = match lowering_result {
            Ok(emitted_ids) => emitted_ids,
            Err(error) => {
                tracing::warn!(error = %error, "streaming_trie: trie lowering failed");
                self.pending = requests.into_iter().zip(metadata).collect();
                if had_lowerer {
                    self.lowerer = Some(lowerer);
                }
                return Err(callback_error.unwrap_or_else(|| {
                    SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
                }));
            }
        };
        self.lowerer = Some(lowerer);
        if emitted_ids.len() != metadata.len() || leaf_handles.len() != metadata.len() {
            tracing::warn!(
                emitted = emitted_ids.len(),
                fragments = metadata.len(),
                leaves = leaf_handles.len(),
                "streaming_trie: window emission did not cover its fragments"
            );
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnsupportedMutation,
            ));
        }

        // Committed leaf roots are pinned here — synchronously after the
        // window's transaction committed and before the first action await —
        // so no await window leaves a committed root unpinned.
        for root in leaf_handles.iter().copied() {
            self.retained_frontier.track(root);
        }

        tracing::debug!(
            window_len = emitted_ids.len(),
            "streaming_trie: trie window complete"
        );

        // Fold this window's newly discovered nodes/edges/channels into the
        // running graph executor, when this stream is configured for
        // genuine graph-driven dispatch. This runs after the lowerer's window
        // has fully committed (segments interned, cumulative graph grown), so
        // a rejection here cannot be rolled back into the lowerer — but
        // extend_window's own state (Scheduler/channel store/node index) is
        // still left exactly as it was before this call on rejection. Admission
        // rejects an edge into an already-released target, redeclared nodes,
        // non-completion START anchors, changed prompt identities/channel
        // declarations, and contradictory payload-retention assertions;
        // cross-window mixed-anchor fan-in is admitted. The lowerer's
        // chronological, append-only construction preserves these invariants
        // for a structurally valid trace.
        if let Some(sink) = self.graph_window_sink.as_ref() {
            let delta = graph_window_delta.ok_or_else(|| {
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
            // Snapshot the per-node metadata before `new_nodes` moves into
            // `extend_window`, but publish it to the shared cache only after
            // the delta is accepted: a node cached ahead of a rejected window
            // would leave stale metadata reachable for a node the executor
            // never scheduled.
            let node_metadata: Vec<(String, LlmNode)> = match self.graph_node_metadata {
                Some(_) => delta
                    .new_nodes
                    .iter()
                    .filter_map(|(node_id, node)| {
                        node.as_llm().map(|llm| (node_id.clone(), llm.clone()))
                    })
                    .collect(),
                None => Vec::new(),
            };
            sink.extend_window(
                delta.new_nodes,
                delta.new_edges,
                delta.new_channel_specs,
                delta.new_producers,
                delta.programs,
                delta.program_channels,
            )
            .map_err(|error| {
                tracing::warn!(
                    error = %error,
                    "streaming_trie: extend_window rejected this window's graph delta"
                );
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
            if let Some(cache) = self.graph_node_metadata.as_ref() {
                let mut cache = cache.borrow_mut();
                for (node_id, node) in node_metadata {
                    cache.insert(node_id, node);
                }
            }
        }

        // When this stream is wired for genuine graph-driven dispatch, the
        // `extend_window` call above already scheduled (and, per the firing
        // gate, will dispatch) every one of this window's newly emitted
        // nodes on the executor's own schedule. Emitting a flat
        // `DatasetActionV1::Request` here too would issue a second,
        // ungated HTTP request for the same leaf — exactly the double
        // dispatch the struct's `graph_window_sink` doc comment already
        // promises is avoided. `state_lease` retention (`lowerer_state_leases`)
        // still runs unconditionally below so segment coverage is unaffected;
        // only the redundant action emission is skipped. A stream on this
        // path relies on source seal (not a `max_actions` fence) to
        // terminate, matching `streaming_trie`'s `FiniteSeal` closure
        // capability.
        let dispatch_via_graph = self.graph_window_sink.is_some();

        let mut causal_ordinal: u64 = 0;
        for ((meta, node_id), leaf_handle) in metadata
            .into_iter()
            .zip(emitted_ids.iter())
            .zip(leaf_handles)
        {
            let PendingMeta {
                session_key,
                record_id,
                event_time,
                stable_order,
                source_position,
                provenance,
                _state_lease: state_lease,
            } = meta;
            self.lowerer_state_leases.push(state_lease.clone());
            if dispatch_via_graph {
                tracing::trace!(
                    node_id,
                    "streaming_trie: node dispatch owned by the graph executor, skipping flat action"
                );
                self.emitted_actions = self.emitted_actions.saturating_add(1);
                continue;
            }
            let action_content = ActionContentLeaseSet::from_retained(state_lease);
            let causes = [record_id];
            let action_id = stable_action_id(
                &program_digest,
                session_key,
                &causes,
                DatasetActionKind::Request,
                causal_ordinal,
            );
            causal_ordinal += 1;
            let action = ExecutableDatasetAction::new(
                action_id,
                session_key,
                SmallVec::new(),
                event_time,
                stable_order,
                source_position,
                provenance,
                DatasetActionV1::Request(SessionRequestAction {
                    request: leaf_handle,
                    request_token_limits: None,
                }),
                action_content,
            )
            .map_err(map_budget_error)?;
            output.send_action(action).await?;
            self.emitted_actions = self.emitted_actions.saturating_add(1);
            tracing::trace!(node_id, "streaming_trie: emitted request action");
        }
        Ok(())
    }

    fn derive_frontier(&self) -> SessionCausalFrontier {
        let mut hasher = blake3::Hasher::new();
        hasher.update(self.program_semantic_digest.as_bytes());
        hasher.update(&self.next_sequence.to_le_bytes());
        hasher.update(&self.emitted_actions.to_le_bytes());
        SessionCausalFrontier {
            through_sequence: GlobalSequence::new(self.next_sequence),
            event_time: self.latest_event_time,
            digest: ContentDigest::from_bytes(*hasher.finalize().as_bytes()),
        }
    }
}

#[async_trait(?Send)]
impl StreamingSessionCoordinator for StreamingTrieCoordinator {
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;

        self.retained_frontier.record_memory(tracker);
        tracker.vector("streaming.trie.pending", &self.pending);
        for (request, _) in &self.pending {
            tracker.string("streaming.trie.pending.node_id", &request.node_id);
            tracker.string("streaming.trie.pending.chain_id", &request.chain_id);
            tracker.vector("streaming.trie.pending.hash_ids", &request.hash_ids);
            if let Some(model) = &request.model {
                tracker.string("streaming.trie.pending.model", model);
            }
            if let Some(parent) = &request.causal_parent_id {
                tracker.string("streaming.trie.pending.causal_parent_id", parent);
            }
            tracker.table(
                "streaming.trie.pending.async_ancestors",
                request.async_ancestors.len(),
                request.async_ancestors.capacity(),
                size_of::<String>(),
            );
            for ancestor in &request.async_ancestors {
                tracker.string("streaming.trie.pending.async_ancestor", ancestor);
            }
            tracker.btree(
                "streaming.trie.pending.adapter_metadata",
                &request.adapter_metadata,
            );
            for (key, value) in &request.adapter_metadata {
                tracker.string("streaming.trie.pending.adapter_metadata.key", key);
                tracker.json("streaming.trie.pending.adapter_metadata.value", value);
            }
            if let Some(tags) = &request.explicit_tags {
                tracker.vector("streaming.trie.pending.explicit_tags", tags);
            }
            if let Some(lengths) = &request.block_lens {
                tracker.vector("streaming.trie.pending.block_lens", lengths);
            }
        }
        if !self.pending.is_empty() {
            tracker.unknown("streaming.trie.pending.extra_headers");
        }
        tracker.vector(
            "streaming.trie.lowerer_state_leases",
            &self.lowerer_state_leases,
        );
        tracker.hash_map("streaming.trie.turn_counts", &self.turn_counts);
        for chain in self.turn_counts.keys() {
            tracker.string("streaming.trie.turn_counts.chain", chain);
        }
        if self.lowerer.is_some() {
            tracker.unknown("streaming.trie.recorded_lowerer");
        }
        if self.graph_window_sink.is_some() {
            tracker.unknown("streaming.trie.graph_window_sink");
        }
        if let Some(cache) = &self.graph_node_metadata
            && tracker.enter_local(cache)
        {
            tracker.inline_value("streaming.trie.graph_node_metadata.owner", cache.as_ref());
            match cache.try_borrow() {
                Ok(nodes) => {
                    tracker.btree("streaming.trie.graph_node_metadata", &nodes);
                    for key in nodes.keys() {
                        tracker.string("streaming.trie.graph_node_metadata.key", key);
                    }
                    if !nodes.is_empty() {
                        tracker.unknown("streaming.trie.graph_node_metadata.values");
                    }
                }
                Err(_) => tracker.unknown("streaming.trie.graph_node_metadata.busy"),
            }
        }
        tracker.unknown("streaming.trie.shared_budget_and_leases");
        tracker.unknown("streaming.trie.tokenizer");
    }

    fn retained_program_frontier(
        &mut self,
        arena: &ProgramArena,
    ) -> Result<Option<u32>, crate::streaming::eviction::RetainedFrontierError> {
        self.retained_frontier.frontier(arena)
    }

    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        let remaining = output.remaining_action_capacity();
        if remaining == Some(0) {
            return Ok(());
        }

        self.ingest_fragment(fragment)?;
        let reached_window = self
            .config
            .window_size
            .is_some_and(|window_size| self.pending.len() >= window_size);
        let reached_action_limit = remaining.is_some_and(|limit| self.pending.len() >= limit);
        if reached_window || reached_action_limit {
            self.run_window(output).await?;
            let frontier = self.derive_frontier();
            output.advance_causal_frontier(frontier).await?;
        }
        Ok(())
    }

    async fn advance_watermark(
        &mut self,
        _watermark: SessionWatermark,
        _output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        Ok(())
    }

    async fn observe_execution(
        &mut self,
        _event: ActionExecutionEvent,
        _output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        Ok(())
    }

    async fn seal(
        &mut self,
        _seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        // The seal feeds the last open window, then takes the lowerer's final
        // graph: its structural validation is the completeness check for
        // everything the run lowered incrementally.
        self.run_window(output).await?;
        if let Some(lowerer) = self.lowerer.take() {
            let pair = self
                .builder
                .borrow_mut()
                .freeze_with_programs(&mut self.programs.borrow_mut())
                .map_err(|_| {
                    SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
                })?;
            let graph = lowerer.finish(pair.programs).map_err(|e| {
                tracing::warn!(error = %e, "streaming_trie: final graph invalid at seal");
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
            tracing::debug!(
                nodes = graph.nodes.len(),
                actions = self.emitted_actions,
                "streaming_trie: sealed complete recorded graph"
            );
        }
        let frontier = self.derive_frontier();
        output.advance_causal_frontier(frontier.clone()).await?;
        Ok(SessionSealReceipt {
            digest: frontier.digest,
            causal_frontier: frontier,
        })
    }
}

/// Factory for the `streaming_trie` session program.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamingTrieProgramFactory;

impl StreamingSessionProgramFactory for StreamingTrieProgramFactory {
    fn descriptor(&self) -> &'static StreamingSessionProgramDescriptor {
        &STREAMING_TRIE_SESSION_PROGRAM
    }

    fn validate(
        &self,
        authored: &RawValue,
        _format: &StreamingFormatDescriptor,
        _workload: &WorkloadDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingSessionProgramConfig>, SessionCoordinatorError> {
        let config: StreamingTrieConfig = serde_json::from_str(authored.get()).map_err(|e| {
            tracing::warn!(error = %e, "streaming_trie: config parse failed");
            SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
        })?;
        config.validate()?;
        Ok(Box::new(config))
    }

    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingSessionProgramConfig>,
        context: &StreamingSessionPrepareContext,
    ) -> Result<Box<dyn StreamingSessionCoordinator>, SessionCoordinatorError> {
        let config = *config
            .into_any()
            .downcast::<StreamingTrieConfig>()
            .map_err(|_| {
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
        Ok(Box::new(StreamingTrieCoordinator::new(config, context)))
    }
}

#[linkme::distributed_slice(crate::streaming::declaration::STREAMING_SESSION_PROGRAM_REGISTRATIONS)]
static STREAMING_TRIE_SESSION_PROGRAM_DECLARATION:
    crate::streaming::declaration::StreamingSessionProgramRegistration =
    crate::streaming::declaration::StreamingSessionProgramRegistration {
        bundle_type_id:
            crate::streaming::declaration::builtin_streaming_session_programs_bundle_type_id,
        origin: crate::streaming::declaration::DeclarationOrigin {
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: stringify!(StreamingTrieProgramFactory),
        },
        id: "streaming_trie",
        factory: || {
            ::std::sync::Arc::new(StreamingTrieProgramFactory)
                as ::std::sync::Arc<dyn crate::streaming::session::StreamingSessionProgramFactory>
        },
    };

fn acquire_lowerer_state(
    budget: &StreamingResourceBudget,
    request: &RecordedRequest,
    prior_node_id_bytes: usize,
) -> Result<RetainedContentLease, SessionCoordinatorError> {
    // One retained item is the hard node-count bound. The byte charge covers
    // the owned request allocations, block-proportional derived state, and the
    // worst-case dense incoming frontier. A frontier may contain every prior
    // node, so charging only a constant per node would leave quadratic retained
    // edge and channel storage outside the authored state-memory envelope.
    const FIXED_NODE_BYTES: usize = 512;
    let block_bytes = request
        .hash_ids
        .capacity()
        .checked_mul(
            std::mem::size_of::<i128>()
                + std::mem::size_of::<PromptItem>()
                + std::mem::size_of::<ProgramNode>()
                + 128 // Construction index and collision-vector capacity.
                + std::mem::size_of::<Option<usize>>(),
        )
        .ok_or_else(|| {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::PermanentError)
        })?;
    let string_bytes = request
        .node_id
        .capacity()
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(request.chain_id.capacity()))
        .and_then(|bytes| bytes.checked_add(request.model.as_ref().map_or(0, String::capacity)))
        .and_then(|bytes| {
            bytes.checked_add(
                request
                    .causal_parent_id
                    .as_ref()
                    .map_or(0, String::capacity),
            )
        })
        .ok_or_else(|| {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::PermanentError)
        })?;
    let frontier_edges = request.order.max(1);
    let edge_struct_bytes = frontier_edges
        .checked_mul(
            2 * std::mem::size_of::<aiperf_core::model::graph::model::StaticEdge>()
                + std::mem::size_of::<aiperf_core::model::graph::model::ChannelRequirement>(),
        )
        .ok_or_else(|| {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::PermanentError)
        })?;
    let edge_string_bytes = prior_node_id_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(frontier_edges.checked_mul(request.node_id.len())?))
        .and_then(|bytes| bytes.checked_add(request.order.checked_mul(4)?))
        .and_then(|bytes| bytes.checked_add(aiperf_core::model::graph::model::START_NODE_ID.len()))
        .ok_or_else(|| {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::PermanentError)
        })?;
    let bytes = std::mem::size_of::<RecordedRequest>()
        .checked_add(FIXED_NODE_BYTES)
        .and_then(|bytes| bytes.checked_add(block_bytes))
        .and_then(|bytes| bytes.checked_add(string_bytes))
        .and_then(|bytes| bytes.checked_add(edge_struct_bytes))
        .and_then(|bytes| bytes.checked_add(edge_string_bytes))
        .ok_or_else(|| {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::PermanentError)
        })?;
    let lease = budget
        .try_acquire(1, bytes)
        .map_err(|error| map_budget_charge_error(error, budget, 1, bytes))?;
    Ok(SessionFragmentLease::try_from(lease)
        .map_err(map_budget_error)?
        .into_retained())
}

fn prompt_leaf(
    programs: &ProgramArena,
    node: Option<&ExecutableGraphNode>,
    _node_id: &str,
) -> Result<ProgramId, SessionCoordinatorError> {
    let Some(ExecutableGraphNode::Llm(node)) = node else {
        return Err(SessionCoordinatorError::session(
            SessionFailureCode::MissingPredecessor,
        ));
    };
    if node.program == ProgramId::EMPTY || programs.node(node.program).is_err() {
        return Err(SessionCoordinatorError::session(
            SessionFailureCode::MissingPredecessor,
        ));
    }
    Ok(node.program)
}

/// One window's newly discovered graph structure, ready for
/// `GraphWindowSink::extend_window`.
struct GraphWindowDelta {
    programs: Arc<ProgramArena>,
    program_channels: Arc<Vec<String>>,
    new_nodes: BTreeMap<String, ExecutableGraphNode>,
    new_edges: Vec<StaticEdge>,
    new_channel_specs: BTreeMap<String, ChannelSpec>,
    new_producers: BTreeMap<String, i64>,
}

/// Derive this window's `GraphWindowDelta` from the lowerer's cumulative
/// [`PartialGraph`] view.
///
/// `graph.emitted_node_ids()` is exactly this window's newly added nodes
/// (earlier windows' nodes are already folded into a running executor, so
/// re-sending them would be a duplicate node id). An edge belongs to this
/// window's delta when its `target` is one of those new nodes: the trie
/// lowerer only ever adds an edge to the cumulative set at the moment its
/// target node is emitted, though the edge's `source` may name a node an
/// earlier window already emitted (a genuine cross-window predecessor).
/// Each new node's own output channel (`"{node_id}_out"`) is declared with
/// producer count 1, matching `producers_per_channel`'s per-node counting
/// rule of the graph crate's `channels` module.
fn collect_graph_window_delta(graph: &PartialGraph<'_>) -> GraphWindowDelta {
    let emitted_ids: HashSet<&str> = graph
        .emitted_node_ids()
        .iter()
        .map(String::as_str)
        .collect();

    let mut new_nodes = BTreeMap::new();
    let mut new_channel_specs = BTreeMap::new();
    let mut new_producers = BTreeMap::new();
    for node_id in graph.emitted_node_ids() {
        if let Some(node) = graph.node(node_id) {
            new_nodes.insert(node_id.clone(), node.clone());
        }
        let channel = format!("{node_id}_out");
        if let Some(spec) = graph.channel_spec(&channel) {
            new_channel_specs.insert(channel.clone(), spec.clone());
        }
        new_producers.insert(channel, 1);
    }

    let new_edges = graph
        .edges()
        .iter()
        .filter(|edge| emitted_ids.contains(edge.target.as_str()))
        .cloned()
        .collect();

    GraphWindowDelta {
        programs: graph.program_snapshot(),
        program_channels: Arc::new(Vec::new()),
        new_nodes,
        new_edges,
        new_channel_specs,
        new_producers,
    }
}

fn map_budget_charge_error(
    error: BudgetError,
    budget: &StreamingResourceBudget,
    items: usize,
    bytes: usize,
) -> SessionCoordinatorError {
    if matches!(
        error,
        BudgetError::CapacityUnavailable | BudgetError::RequestExceedsCapacity
    ) {
        let limits = budget.limits();
        let used = budget.snapshot();
        if items > limits.max_items || used.used_items.saturating_add(items) > limits.max_items {
            return SessionCoordinatorError::state_budget(StateBudgetFailureCode::ItemCapacity);
        }
        if bytes > limits.max_bytes || used.used_bytes.saturating_add(bytes) > limits.max_bytes {
            return SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity);
        }
    }
    map_budget_error(error)
}

fn map_budget_error(error: BudgetError) -> SessionCoordinatorError {
    match error {
        BudgetError::CapacityUnavailable
        | BudgetError::RequestExceedsCapacity
        | BudgetError::ActionPayloadUndercharged { .. } => {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
        }
        _ => SessionCoordinatorError::state_budget(StateBudgetFailureCode::ItemCapacity),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use aiperf_core::model::exchange::TextTokenizer;
    use aiperf_core::model::exchange::TokenizerError;
    use aiperf_core::model::exchange::TokenizerResult;
    use aiperf_core::model::graph::model::GraphRecord;
    use aiperf_core::segment_store::SegmentStore;

    use crate::streaming::{
        budget::BudgetLimits,
        identity::{ImmutableObjectIdentity, LogicalReplayRunId},
        progress::StreamRunIdentity,
        reliability::{
            OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
            StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
        },
        unit::{
            DeferredRecordedRequestFragment, DeferredReplayGeometry, RecordedBlockHash,
            RecordedRequestFacts,
        },
    };

    const STATE_BYTE_CAPACITY: usize = 1 << 20;

    #[derive(Debug, Default)]
    struct SilentReporter;

    #[async_trait(?Send)]
    impl StreamingIssueReporterEndpoint for SilentReporter {
        async fn report(
            &self,
            _issue: OrdinaryStreamingIssue,
        ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
            Ok(StreamingIssueReportStatus::Accepted)
        }
    }

    #[derive(Default)]
    struct CollectingSink {
        actions: Vec<ExecutableDatasetAction>,
        frontiers: Vec<SessionCausalFrontier>,
    }

    #[derive(Debug)]
    struct FailingCorpusTokenizer;

    impl TextTokenizer for FailingCorpusTokenizer {
        fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
            Err(TokenizerError::Encode("corpus encode failed".to_owned()))
        }

        fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
            Err(TokenizerError::Decode("corpus decode failed".to_owned()))
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "failing-corpus"
        }
    }

    #[async_trait(?Send)]
    impl DatasetActionSink for CollectingSink {
        async fn send_action(
            &mut self,
            action: ExecutableDatasetAction,
        ) -> Result<(), SessionCoordinatorError> {
            self.actions.push(action);
            Ok(())
        }

        async fn advance_causal_frontier(
            &mut self,
            frontier: SessionCausalFrontier,
        ) -> Result<(), SessionCoordinatorError> {
            self.frontiers.push(frontier);
            Ok(())
        }
    }

    fn fragment(
        request_id: &str,
        event_time_unix_ms: i64,
        hashes: &[i128],
        lease: SessionFragmentLease,
    ) -> StreamingSessionFragment {
        fragment_with_input(
            request_id,
            event_time_unix_ms,
            hashes,
            (hashes.len() * 16) as u64,
            lease,
        )
    }

    fn fragment_with_input(
        request_id: &str,
        event_time_unix_ms: i64,
        hashes: &[i128],
        input_length: u64,
        lease: SessionFragmentLease,
    ) -> StreamingSessionFragment {
        let record_id = StableRecordId::from_bytes([7u8; 32]);
        StreamingSessionFragment {
            record_id,
            session_key: StableSessionKey::from_bytes([9u8; 32]),
            source_position: SourcePosition::new(event_time_unix_ms as u64),
            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            event_time: EventTimeUtc::new(event_time_unix_ms * 1_000_000).ok(),
            stable_tie_break: StableOrderKey::from_bytes([5u8; 32]),
            predecessors: SmallVec::new(),
            mutation: SessionMutationV1::DeferredRecordedRequest(DeferredRecordedRequestFragment {
                producer_session_id: "session-a".to_owned(),
                parent_producer_session_id: None,
                producer_request_id: request_id.to_owned(),
                replay: DeferredReplayGeometry {
                    block_size: 16,
                    input_length,
                    complete_block_hashes: hashes
                        .iter()
                        .map(|value| RecordedBlockHash::new(*value).unwrap())
                        .collect(),
                    tail_tokens: input_length.saturating_sub((hashes.len() * 16) as u64),
                },
                recorded: RecordedRequestFacts {
                    model: None,
                    event_time_unix_ms,
                    request_received_ms: None,
                    total_time_ms: Some(1_000.0),
                    ttft_ms: None,
                    input_tokens: Some(input_length as i64),
                    output_tokens: Some(8),
                    cached_tokens: None,
                },
            }),
            provenance: UnitProvenance {
                source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
                source_position: SourcePosition::new(event_time_unix_ms as u64),
                format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
            },
            lease,
        }
    }

    #[test]
    fn missing_graph_node_or_prompt_leaf_is_a_typed_error() {
        let mut graph = GraphRecord {
            version: Some("2.0".to_owned()),
            system: None,
            state: BTreeMap::new().into(),
            nodes: BTreeMap::new().into(),
            edges: Vec::new(),
            ..GraphRecord::default()
        };
        assert_eq!(
            prompt_leaf(&graph.programs, graph.nodes.get("missing"), "missing"),
            Err(SessionCoordinatorError::session(
                SessionFailureCode::MissingPredecessor,
            ))
        );
        Arc::make_mut(&mut graph.nodes).insert(
            "empty".to_owned(),
            ExecutableGraphNode::Llm(aiperf_core::model::graph::model::LlmNode {
                output: "out".to_owned(),
                streaming: true,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program: Default::default(),
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::new(),
            }),
        );
        assert_eq!(
            prompt_leaf(&graph.programs, graph.nodes.get("empty"), "empty"),
            Err(SessionCoordinatorError::session(
                SessionFailureCode::MissingPredecessor,
            ))
        );
    }

    #[tokio::test]
    async fn pending_is_charged_before_storage_and_survives_lowering_failure() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 8,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: builder.clone(),
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: None,
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 1,
            max_bytes: 1,
        })
        .expect("fragment budget");
        let lease = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("fragment lease");
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(fragment("req-0", 1_000, &[10, 11], lease), &mut sink)
            .await
            .expect("pending ingest");
        let charged = budget.snapshot();
        assert_eq!(coordinator.pending.len(), 1);
        assert_eq!(charged.used_items, 1, "pending request owns its state item");
        assert!(
            charged.used_bytes > 0,
            "pending request owns its byte charge"
        );
        assert!(coordinator.lowerer.is_none());
        assert_eq!(builder.borrow().len(), 0);

        coordinator.pending[0].0.start_seconds = f64::NAN;
        let failure = coordinator.run_window(&mut sink).await;
        assert!(failure.is_err(), "non-finite window must fail lowering");
        assert_eq!(
            coordinator.pending.len(),
            1,
            "failed window remains pending"
        );
        assert!(
            coordinator.lowerer.is_none(),
            "failed lowerer state is not committed"
        );
        assert_eq!(
            builder.borrow().len(),
            0,
            "failed segments are not committed"
        );
        let after_failure = budget.snapshot();
        assert_eq!(
            (after_failure.used_items, after_failure.used_bytes),
            (charged.used_items, charged.used_bytes),
            "failed lowering preserves live charges"
        );
        assert_eq!(
            after_failure.high_water_items, 1,
            "lowering reuses the pending content charge for its eventual action",
        );
        assert!(sink.actions.is_empty());
    }

    #[tokio::test]
    async fn rejected_window_tracks_no_new_roots_and_keeps_the_frontier() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 8,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(
            aiperf_core::segment_store::program::ProgramBuilder::default(),
        ));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: builder.clone(),
            programs: programs.clone(),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: None,
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 2,
            max_bytes: 2,
        })
        .expect("fragment budget");
        let mut sink = CollectingSink::default();

        // A committed window pins its leaf root and prices it once.
        let lease = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("fragment lease");
        coordinator
            .ingest(fragment("req-0", 1_000, &[10, 11], lease), &mut sink)
            .await
            .expect("pending ingest");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("first window commits");
        let mut tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
        coordinator.record_memory(&mut tracker);
        let census = tracker.finish();
        assert!(census.components.iter().any(|row| {
            row.name == "streaming.retained_program_frontier.unpriced" && row.elements == 1
        }));
        assert_eq!(coordinator.retained_frontier.priced_query_count(), 0);
        assert_eq!(coordinator.retained_frontier.total_pins(), 1);
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0),
            "the committed window's root pins layer 0"
        );
        let committed_len = builder.borrow().len();

        // A rejected window rolls the writers back before any pin is taken.
        let lease = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("fragment lease");
        coordinator
            .ingest(fragment("req-1", 2_000, &[12, 13], lease), &mut sink)
            .await
            .expect("pending ingest");
        coordinator.pending[0].0.start_seconds = f64::NAN;
        let failure = coordinator.run_window(&mut sink).await;
        assert!(failure.is_err(), "non-finite window must fail lowering");
        assert_eq!(
            coordinator.retained_frontier.total_pins(),
            1,
            "a rejected window tracks nothing new"
        );
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0),
            "the rejected window leaves the frontier untouched"
        );
        assert_eq!(
            builder.borrow().len(),
            committed_len,
            "rejected content is rolled back"
        );
    }

    #[tokio::test]
    async fn corpus_build_failure_preserves_pending_lowerer_and_state_leases() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 16,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder,
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: None,
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 2,
            max_bytes: 1,
        })
        .expect("fragment budget");
        let mut sink = CollectingSink::default();

        let first = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("first fragment lease");
        coordinator
            .ingest(fragment("req-0", 1_000, &[10], first), &mut sink)
            .await
            .expect("first ingest");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("first window");
        assert_eq!(coordinator.lowerer.as_ref().unwrap().node_count(), 1);

        let second = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("second fragment lease");
        coordinator
            .ingest(fragment("req-1", 2_000, &[11], second), &mut sink)
            .await
            .expect("second ingest");
        coordinator.tokenizer = Arc::new(FailingCorpusTokenizer);
        let before = budget.snapshot();

        assert!(coordinator.run_window(&mut sink).await.is_err());
        assert_eq!(
            coordinator.pending.len(),
            1,
            "failed window remains pending"
        );
        assert_eq!(
            coordinator
                .lowerer
                .as_ref()
                .map(StatefulRecordedLowerer::node_count),
            Some(1),
            "the committed lowerer is restored",
        );
        assert_eq!(
            budget.snapshot(),
            before,
            "pending and retained lowerer leases survive corpus construction failure",
        );
        assert_eq!(sink.actions.len(), 1, "failed window emits no action");
    }

    #[test]
    fn later_nodes_reserve_worst_case_incoming_edge_memory() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 2,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let mut first = fragment_request_for_state_charge(0);
        let first_lease = acquire_lowerer_state(&budget, &first, 0).expect("first state lease");
        let first_bytes = budget.snapshot().used_bytes;

        first.order = 31;
        let later_lease = acquire_lowerer_state(&budget, &first, 31 * "request".len())
            .expect("later state lease");
        let later_bytes = budget.snapshot().used_bytes - first_bytes;

        assert!(
            later_bytes
                >= first_bytes
                    + 31 * std::mem::size_of::<aiperf_core::model::graph::model::StaticEdge>(),
            "later nodes must reserve the linear worst-case frontier, first={first_bytes}, later={later_bytes}",
        );
        drop((first_lease, later_lease));
    }

    fn fragment_request_for_state_charge(order: usize) -> RecordedRequest {
        RecordedRequest {
            node_id: "request".to_owned(),
            chain_id: "session".to_owned(),
            turn_index: order,
            order,
            hash_ids: vec![1],
            input_tokens: 16,
            output_tokens: 1,
            start_seconds: order as f64,
            duration_seconds: 1.0,
            model: None,
            streaming: false,
            ttft_seconds: None,
            causal_parent_id: None,
            async_ancestors: HashSet::new(),
            max_tokens: 1,
            extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            adapter_metadata: BTreeMap::new(),
            explicit_tags: None,
            block_lens: None,
        }
    }

    #[tokio::test]
    async fn budget_refusal_happens_before_another_pending_request_is_stored() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 1,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder,
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: None,
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 2,
            max_bytes: 1,
        })
        .expect("fragment budget");
        let first = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("first fragment lease");
        let second = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("second fragment lease");
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(fragment("req-0", 1_000, &[10], first), &mut sink)
            .await
            .expect("first pending ingest");
        let refusal = coordinator
            .ingest(fragment("req-1", 2_000, &[11], second), &mut sink)
            .await;
        assert_eq!(
            refusal,
            Err(SessionCoordinatorError::state_budget(
                StateBudgetFailureCode::ItemCapacity,
            )),
            "second request must be refused by the occupied item budget",
        );
        assert_eq!(
            coordinator.pending.len(),
            1,
            "refused request was not stored"
        );
        assert_eq!(budget.snapshot().used_items, 1);
    }

    #[tokio::test]
    async fn accepted_pending_request_drains_at_full_item_capacity() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 1,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: builder.clone(),
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: None,
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 1,
            max_bytes: 1,
        })
        .expect("fragment budget");
        let lease = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("fragment lease");
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(fragment("req-0", 1_000, &[10, 11], lease), &mut sink)
            .await
            .expect("pending ingest");
        let charged = budget.snapshot();

        coordinator
            .run_window(&mut sink)
            .await
            .expect("an accepted pending request must drain without a second item permit");
        assert!(coordinator.pending.is_empty());
        assert_eq!(coordinator.lowerer.as_ref().unwrap().node_count(), 1);
        assert!(builder.borrow().len() > 0);
        assert_eq!(
            budget.snapshot().used_items,
            charged.used_items,
            "the action and retained trie node share one content charge",
        );
        assert_eq!(sink.actions.len(), 1);
    }

    #[tokio::test]
    async fn partial_and_truncated_inputs_emit_exact_reused_token_ranges() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 8,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: builder.clone(),
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: None,
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 2,
            max_bytes: 1,
        })
        .expect("fragment budget");
        let first = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("first fragment lease");
        let second = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("second fragment lease");
        let mut sink = CollectingSink::default();
        coordinator
            .ingest(
                fragment_with_input("req-0", 1_000, &[10], 21, first),
                &mut sink,
            )
            .await
            .expect("partial first prompt");
        coordinator
            .ingest(
                fragment_with_input("req-1", 2_000, &[10, 11], 37, second),
                &mut sink,
            )
            .await
            .expect("reused and truncated second prompt");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("lower window");

        let snapshot = builder
            .borrow_mut()
            .freeze_with_programs(&mut context.programs.borrow_mut())
            .unwrap();
        let requests = sink
            .actions
            .iter()
            .map(|action| {
                let DatasetActionV1::Request(request) = action.payload() else {
                    panic!("streaming_trie emits request actions");
                };
                request.request
            })
            .collect::<Vec<_>>();
        assert_eq!(requests.len(), 2);
        let mut prompts = Vec::new();
        for (request, expected) in requests.into_iter().zip([21_u64, 37]) {
            assert_eq!(
                snapshot.programs.node(request).unwrap().counts.tokens,
                expected
            );
            let mut current = Some(request);
            let mut chain = Vec::new();
            while let Some(id) = current {
                chain.push(id);
                current = snapshot.programs.node(id).expect("compiled program").prefix;
            }
            let mut tokens: Vec<u32> = Vec::new();
            for item in chain
                .into_iter()
                .rev()
                .flat_map(|id| snapshot.programs.own_items(id).expect("compiled items"))
            {
                if let aiperf_core::segment_store::program::PromptItem::Seg(view) = item {
                    let handle = snapshot
                        .store
                        .handles()
                        .find(|handle| {
                            snapshot.store.node(*handle).and_then(|node| node.bytes) == Some(*view)
                        })
                        .expect("stored prompt message");
                    tokens.extend(
                        snapshot
                            .store
                            .required_node(handle)
                            .unwrap()
                            .token_ids()
                            .expect("prompt token ids"),
                    );
                }
            }
            assert_eq!(tokens.len(), expected as usize);
            prompts.push(tokens);
        }
        assert_eq!(prompts[0][..16], prompts[1][..16]);
    }

    /// With `window_size = 1` each ingested fragment lowers immediately: one
    /// action is emitted per ingest rather than deferred to seal, its request
    /// handle resolves in the shared builder's snapshot, and accumulated lowerer
    /// state remains charged against the authored state-memory budget.
    #[tokio::test]
    async fn window_size_one_emits_per_ingest_and_charges_retained_lowerer_state() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 64,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder: builder.clone(),
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: Some(1),
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: None,
            },
            &context,
        );
        let mut sink = CollectingSink::default();

        let first_lease =
            SessionFragmentLease::try_from(budget.try_acquire(1, 0).unwrap()).unwrap();
        coordinator
            .ingest(fragment("req-0", 1_000, &[10, 11], first_lease), &mut sink)
            .await
            .expect("first ingest");
        assert_eq!(
            sink.actions.len(),
            1,
            "window_size=1 emits at ingest, not at seal"
        );

        let second_lease =
            SessionFragmentLease::try_from(budget.try_acquire(1, 0).unwrap()).unwrap();
        coordinator
            .ingest(
                fragment("req-1", 2_000, &[10, 11, 12], second_lease),
                &mut sink,
            )
            .await
            .expect("second ingest");
        assert_eq!(sink.actions.len(), 2, "second ingest emits its own action");
        let retained = budget.snapshot();
        assert!(
            retained.used_bytes > 0,
            "accumulated lowerer nodes must hold a state-memory charge"
        );
        assert!(retained.used_bytes <= STATE_BYTE_CAPACITY);

        // Every emitted request handle resolves in the shared builder snapshot.
        let snapshot = builder
            .borrow_mut()
            .freeze_with_programs(&mut context.programs.borrow_mut())
            .unwrap();
        for action in &sink.actions {
            let DatasetActionV1::Request(request) = action.payload() else {
                panic!("streaming_trie emits request actions");
            };
            assert!(
                snapshot.programs.node(request.request).is_ok(),
                "action leaf handle {:?} missing from the builder snapshot",
                request.request
            );
        }

        // Causal frontier advances monotonically across the two windows.
        assert_eq!(sink.frontiers.len(), 2);
        assert!(
            sink.frontiers[1].through_sequence > sink.frontiers[0].through_sequence,
            "causal frontier must advance"
        );
    }

    #[test]
    fn streaming_trie_config_rejects_zero_min_match_blocks() {
        let config = StreamingTrieConfig {
            window_size: None,
            idle_gap_cap_seconds: None,
            graph_dispatch: false,
            content_parent_min_match_blocks: Some(0),
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn streaming_trie_config_accepts_unset_min_match_blocks() {
        let config = StreamingTrieConfig {
            window_size: None,
            idle_gap_cap_seconds: None,
            graph_dispatch: false,
            content_parent_min_match_blocks: None,
        };
        assert_eq!(config.content_parent_min_match_blocks, None);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn streaming_trie_config_accepts_positive_min_match_blocks() {
        let config = StreamingTrieConfig {
            window_size: None,
            idle_gap_cap_seconds: None,
            graph_dispatch: false,
            content_parent_min_match_blocks: Some(4),
        };
        assert!(config.validate().is_ok());
    }

    /// End-to-end proof that content-parent inference composes through the real
    /// `StreamingTrieCoordinator` path: a third, unrelated-by-content fragment
    /// (`req-mid`) finishes between `req-0` and `req-1` and is the interval
    /// scheduler's natural predecessor for `req-1` (it covers `req-0` per
    /// `build_interval_edges_for_target`'s frontier rule, so an ordinary
    /// interval edge would run `req-mid` -> `req-1`, never `req-0` -> `req-1`).
    /// `req-1`'s complete block hashes instead fully contain `req-0`'s hashes
    /// as a prefix with no explicit lineage, so content-derived causal-parent
    /// inference must override the natural interval predecessor and bind
    /// `req-1`'s only incoming edge to `req-0` as the end-anchored `StaticEdge`
    /// (`delay_after_predecessor_us` set, the other three delay fields
    /// `None`). This distinguishes the content-derived branch from the
    /// pre-existing in-flight-parent interval edge, which would otherwise
    /// produce an identically shaped `req-0` -> `req-1` edge on its own in a
    /// plain two-node fixture.
    #[tokio::test]
    async fn content_parent_derives_causal_edge_when_no_explicit_lineage() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 16,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder,
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: Some(1),
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 3,
            max_bytes: 1,
        })
        .expect("fragment budget");
        let mut sink = CollectingSink::default();

        // req-0: no parent_producer_session_id, establishes the "finished"
        // turn (start = 1.0s, duration = 1.0s -> raw_end = 2.0s).
        let first_lease =
            SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
                .expect("first fragment lease");
        coordinator
            .ingest(fragment("req-0", 1_000, &[1, 2], first_lease), &mut sink)
            .await
            .expect("first ingest");
        // Force a window boundary so req-0 is lowered and "finished" per the
        // coordinator's own window-advance mechanism.
        coordinator
            .run_window(&mut sink)
            .await
            .expect("first window lowers");

        // req-mid: unrelated content, finishes after req-0 (start = 2.5s,
        // raw_end = 3.5s) and would be req-1's natural interval predecessor.
        let mid_lease = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("mid fragment lease");
        coordinator
            .ingest(
                fragment("req-mid", 2_500, &[100, 101], mid_lease),
                &mut sink,
            )
            .await
            .expect("mid ingest");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("mid window lowers");

        // req-1: also no parent_producer_session_id, but its
        // complete_block_hashes fully contain req-0's hashes as a prefix, and
        // it starts well after both predecessors have finished (start =
        // 6.0s).
        let second_lease =
            SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
                .expect("second fragment lease");
        coordinator
            .ingest(
                fragment("req-1", 6_000, &[1, 2, 3], second_lease),
                &mut sink,
            )
            .await
            .expect("second ingest");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("second window lowers");

        let programs = coordinator
            .builder
            .borrow_mut()
            .freeze_with_programs(&mut coordinator.programs.borrow_mut())
            .unwrap()
            .programs;
        let graph = coordinator
            .lowerer
            .take()
            .expect("lowerer retained across windows")
            .finish(programs)
            .expect("final graph is structurally valid");
        let incoming_to_second: Vec<_> = graph
            .edges
            .iter()
            .filter(|edge| edge.target == "req-1")
            .collect();
        assert_eq!(
            incoming_to_second.len(),
            1,
            "a content-derived causal parent replaces req-1's incoming edges wholesale: {:?}",
            graph.edges,
        );
        let edge = incoming_to_second[0];
        assert_eq!(
            edge.source, "req-0",
            "content-derived causal parent must override the natural interval \
             predecessor (req-mid): {:?}",
            graph.edges,
        );
        assert!(
            edge.delay_after_predecessor_us.is_some()
                && edge.delay_after_predecessor_start_us.is_none()
                && edge.delay_after_predecessor_first_token_us.is_none(),
            "content-derived causal edges are end-anchored via delay_after_predecessor_us only: {edge:?}",
        );
    }

    /// Same fixture as
    /// `content_parent_derives_causal_edge_when_no_explicit_lineage`, but the
    /// guard is set above the actual 2-block match, so no causal parent is
    /// derived from content and `req-1` keeps its natural interval
    /// predecessor, `req-mid`.
    #[tokio::test]
    async fn content_parent_below_guard_leaves_causal_parent_unset() {
        let budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 16,
            max_bytes: STATE_BYTE_CAPACITY,
        })
        .expect("budget");
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder,
            programs: Rc::new(RefCell::new(
                aiperf_core::segment_store::program::ProgramBuilder::default(),
            )),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let mut coordinator = StreamingTrieCoordinator::new(
            StreamingTrieConfig {
                window_size: None,
                idle_gap_cap_seconds: None,
                graph_dispatch: false,
                content_parent_min_match_blocks: Some(10), // higher than the 2-block match below
            },
            &context,
        );
        let fragment_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: 3,
            max_bytes: 1,
        })
        .expect("fragment budget");
        let mut sink = CollectingSink::default();

        let first_lease =
            SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
                .expect("first fragment lease");
        coordinator
            .ingest(fragment("req-0", 1_000, &[1, 2], first_lease), &mut sink)
            .await
            .expect("first ingest");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("first window lowers");

        let mid_lease = SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
            .expect("mid fragment lease");
        coordinator
            .ingest(
                fragment("req-mid", 2_500, &[100, 101], mid_lease),
                &mut sink,
            )
            .await
            .expect("mid ingest");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("mid window lowers");

        let second_lease =
            SessionFragmentLease::try_from(fragment_budget.try_acquire(1, 0).unwrap())
                .expect("second fragment lease");
        coordinator
            .ingest(
                fragment("req-1", 6_000, &[1, 2, 3], second_lease),
                &mut sink,
            )
            .await
            .expect("second ingest");
        coordinator
            .run_window(&mut sink)
            .await
            .expect("second window lowers");

        let programs = coordinator
            .builder
            .borrow_mut()
            .freeze_with_programs(&mut coordinator.programs.borrow_mut())
            .unwrap()
            .programs;
        let graph = coordinator
            .lowerer
            .take()
            .expect("lowerer retained across windows")
            .finish(programs)
            .expect("final graph is structurally valid");
        let incoming_to_second: Vec<_> = graph
            .edges
            .iter()
            .filter(|edge| edge.target == "req-1")
            .collect();
        assert_eq!(
            incoming_to_second.len(),
            1,
            "unguarded content match must not add a second incoming edge: {:?}",
            graph.edges,
        );
        assert_eq!(
            incoming_to_second[0].source, "req-mid",
            "below the configured guard, req-1 must keep its natural interval \
             predecessor rather than req-0: {:?}",
            graph.edges,
        );
    }
}
