// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared LCP-trie lowering used by the WEKA, Dynamo, and `aiperf_trace`
//! adapters.

mod messages;
mod parents;
mod timing;

pub use messages::intern_block_message;
pub use messages::{BlockTag, PromptInput, PromptSegment};
pub use timing::IdleWarpMode;

use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::exchange::headers::HeaderList;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramArena, ProgramBuilder, ProgramId, PromptItem};
use aiperf_core::segment_store::segment::SegmentStore;
use bytes::Bytes;
use rayon::prelude::*;
use serde_json::Value;

use aiperf_core::model::graph::model::{
    ChannelRequirement, ChannelSpec, ChannelType, Count, ExecutableGraphNode, GraphRecord, LlmNode,
    LlmRequestSpec, ReducerName, StaticEdge,
};

use super::content::{RecordedContentSynthesizer, assemble_message_tokens};
use super::{BlockHash, RecordedTraceError};

/// Name of the environment variable gating recorded-lowering sub-phase timing
/// diagnostics.
use crate::graph::weka_trace::WEKA_TIMING_ENV;

/// Reads [`WEKA_TIMING_ENV`] without caching, so unit tests can exercise the
/// presence check directly.
fn weka_timing_requested() -> bool {
    aiperf_core::env::read_raw_os(WEKA_TIMING_ENV).is_some()
}

/// Name of the environment variable that forces the serial content path.
///
/// @env type: presence
/// @env default: unset (small bounded-pool passes inline)
/// @env description: Presence-only switch that disables the content pre-pass in recorded-trace lowering, keeping serial per-node block sampling and tokenizer decode. Takes precedence over AIPERF_WEKA_FORCE_CONTENT_FANOUT. With both switches unset, small bounded-pool passes run inline and existing rayon-worker callers retain fan-out. Emitted bytes are identical across these paths.
const WEKA_SERIAL_CONTENT_ENV: &str = "AIPERF_WEKA_SERIAL_CONTENT";

/// Reads [`WEKA_SERIAL_CONTENT_ENV`] without caching.
fn weka_serial_content_requested() -> bool {
    aiperf_core::env::read_raw_os(WEKA_SERIAL_CONTENT_ENV).is_some()
}

/// Name of the switch restoring fan-out without changing the selected pool.
///
/// @env type: presence
/// @env default: unset (small bounded-pool passes inline)
/// @env description: Presence-only rollback and measurement switch that bypasses the small-pass inline gate in recorded-trace content synthesis. Restores fan-out on the selected pool without widening it; even an empty value enables it. AIPERF_WEKA_SERIAL_CONTENT takes precedence, and non-forkable sources still use serial synthesis. Emitted bytes are unchanged.
const WEKA_FORCE_CONTENT_FANOUT_ENV: &str = "AIPERF_WEKA_FORCE_CONTENT_FANOUT";

fn weka_force_content_fanout_requested() -> bool {
    aiperf_core::env::read_raw_os(WEKA_FORCE_CONTENT_FANOUT_ENV).is_some()
}

/// One format-normalized recorded inference request.
#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub node_id: String,
    pub chain_id: String,
    pub turn_index: usize,
    pub order: usize,
    pub hash_ids: Vec<BlockHash>,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub start_seconds: f64,
    pub duration_seconds: f64,
    pub model: Option<String>,
    pub streaming: bool,
    pub ttft_seconds: Option<f64>,
    pub causal_parent_id: Option<String>,
    pub async_ancestors: HashSet<String>,
    pub max_tokens: usize,
    pub extra_headers: HeaderList,
    pub adapter_metadata: BTreeMap<String, Value>,
    /// Ground-truth per-block `(role, starts_message)` tags supplied by the
    /// `aiperf_trace` adapter, which knows exact message boundaries. `None` for
    /// WEKA/Dynamo, which fall back to the token-geometry heuristic.
    pub explicit_tags: Option<Vec<BlockTag>>,
    /// Ground-truth per-block token lengths, aligned 1:1 with `hash_ids`, supplied
    /// by the `aiperf_trace` adapter. Every entry is `block_size` except a
    /// message's final block, which carries its exact **partial-tail** length
    /// (`tokens - (blocks - 1) * block_size`). This makes reconstruction honor the
    /// real per-segment token count instead of rounding each tail up to a full
    /// block. `None` for WEKA/Dynamo, whose blocks are uniformly `block_size` with
    /// any remainder handled as a single prompt-level tail. When present,
    /// `Σ block_lens == input_tokens`.
    pub block_lens: Option<Vec<usize>>,
}

impl RecordedRequest {
    pub(crate) fn raw_end(&self) -> f64 {
        self.start_seconds + self.duration_seconds
    }
}

/// Public, trie-independent input to one node's graph emission.
///
/// [`emit_one_node`] consumes one of these per node in place of the private
/// [`TrieNode`] plus its whole-graph tag slice. The recorded-trace adapters
/// build one from a [`TrieNode`] and the `assign_block_tags` output; a producer
/// that owns no trie — the generated-agent source — builds one directly, which
/// is why `prompt` and the dependency `incoming_edges` are explicit fields
/// rather than derived from trie state.
///
/// The hash IDs and the input token count are carried on [`Self::request`]
/// (`RecordedRequest::hash_ids` and `RecordedRequest::input_tokens`), matching
/// the [`RecordedRequest::explicit_tags`] precedent of exposing ground-truth
/// per-block facts on the request itself.
#[derive(Debug, Clone)]
pub struct NodeEmissionInput<'a> {
    /// Format-normalized request whose prompt and recorded response this node
    /// emits. Carries the node id, hash IDs, input/output token counts, model,
    /// timing, headers, and adapter metadata.
    pub request: &'a RecordedRequest,
    /// Recorded-time start after idle warping, in seconds. The arrival offset,
    /// start anchor, and start-root delay all derive from it.
    pub warped_start: f64,
    /// Ground-truth block tags or heuristic token-position message ranges.
    pub prompt: PromptInput<'a>,
    /// Explicit incoming dependency edges for this node.
    pub incoming_edges: Vec<StaticEdge>,
}

#[derive(Debug, Clone)]
struct TrieNode {
    request: RecordedRequest,
    /// Immutable global admission ordinal used only for internal tie-breaking.
    /// Source-provided request metadata remains untouched.
    admission_order: usize,
    content_parent: Option<usize>,
    /// One entry per depth with an unambiguous, recorded-time-latest
    /// content-matching finished owner, shallowest first. See
    /// `parents::derive_causal_parents_from_content` for how the chain is
    /// walked (deepest first, falling back to a shallower already-finished
    /// candidate when the deepest match is still in flight).
    causal_content_candidates: Vec<parents::CausalContentCandidate>,
    /// True only when `causal_parent_id` was set by `derive_causal_parents_from_content`
    /// (a content-derived follow-up edge), never by an explicit-chain producer. Distinguishes
    /// the sequential "parent already finished" edge semantics from `apply_start_anchor_for_target`'s
    /// existing concurrent in-flight-dispatch semantics, so explicit-chain behavior stays unchanged.
    causal_parent_from_content: bool,
    warped_start: f64,
    rank: usize,
}

impl TrieNode {
    fn end(&self) -> f64 {
        self.warped_start + self.request.duration_seconds
    }
}

pub struct RecordedGraphLowering<'a> {
    pub requests: Vec<RecordedRequest>,
    pub block_size: usize,
    pub idle_gap_cap_seconds: Option<f64>,
    pub idle_warp_mode: timing::IdleWarpMode,
    pub hash_scope: Option<&'a str>,
    pub tail_scope: &'a str,
    pub content: &'a mut dyn RecordedContentSynthesizer,
    pub store: &'a mut LayeredSegmentBuilder,
    /// Minimum matched content-block length required before a resolved
    /// `causal_content_candidates` is promoted into `causal_parent_id`. `None`
    /// disables content-derived causal-parent inference entirely.
    pub content_parent_min_match_blocks: Option<usize>,
    /// Give a child conversation's first turn its parent turn's message layout
    /// over the shared hash prefix, then one user message for the rest.
    ///
    /// This is the WEKA replay contract (upstream's default-on
    /// `AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES`); the WEKA compiler sets it.
    /// Other recorded formats keep the linear assistant/user split for every
    /// turn.
    pub fork_parent_message_layout: bool,
    /// Compute and stamp the ideal prefix-cache block totals on every emitted
    /// node.
    ///
    /// The totals are the only product of [`theoretical_prefix_cache`], and the
    /// only consumer is the `theoretical_prefix_cache_hit` metric, whose format
    /// gate accepts `generated_agent` and `weka_trace` only
    /// (`emits_static_graph_terminal_supplement`). The WEKA compiler sets this;
    /// `dynamo_trace` and `aiperf_trace` clear it, because no emitted artifact
    /// and no metric reads the totals for those formats and the pass sorts every
    /// node and accumulates every block hash in the trace.
    pub emit_prefix_cache_blocks: bool,
    /// Disable diagnostic clock reads while preparing a hosted graph.
    pub suppress_preparation_timing: bool,
}

/// Per-lowering switches that change emitted layout or diagnostics without
/// changing the trie algorithm itself.
///
/// Grouped so [`StatefulRecordedLowerer::new`] keeps a readable argument list;
/// the two options are independent and each documented on
/// [`RecordedGraphLowering`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LoweringSwitches {
    /// See [`RecordedGraphLowering::fork_parent_message_layout`].
    pub fork_parent_message_layout: bool,
    /// See [`RecordedGraphLowering::emit_prefix_cache_blocks`].
    pub emit_prefix_cache_blocks: bool,
    /// Disable diagnostic clock reads while preparing a hosted graph.
    pub suppress_preparation_timing: bool,
}

/// Lower one trace/tree through the frozen common trie algorithm.
pub fn lower_recorded_graph(
    lowering: RecordedGraphLowering<'_>,
) -> Result<GraphRecord, RecordedTraceError> {
    let RecordedGraphLowering {
        requests,
        block_size,
        idle_gap_cap_seconds,
        idle_warp_mode,
        hash_scope,
        tail_scope,
        content,
        store,
        content_parent_min_match_blocks,
        fork_parent_message_layout,
        emit_prefix_cache_blocks,
        suppress_preparation_timing,
    } = lowering;
    if requests.is_empty() {
        return Err(RecordedTraceError(
            "recorded trace contains zero inference requests".into(),
        ));
    }
    if block_size == 0 {
        return Err(RecordedTraceError(
            "recorded trace block_size must be positive".into(),
        ));
    }
    let mut nodes = requests
        .into_iter()
        .map(|request| TrieNode {
            admission_order: request.order,
            warped_start: request.start_seconds,
            request,
            content_parent: None,
            causal_content_candidates: Vec::new(),
            causal_parent_from_content: false,
            rank: 0,
        })
        .collect::<Vec<_>>();
    // Sub-phase timing for the recorded lowering, gated so it only fires for the
    // large outlier traces that dominate the parallel fan-out's tail.
    let subtiming = !suppress_preparation_timing && weka_timing_requested() && nodes.len() > 1500;
    macro_rules! subphase {
        ($label:expr, $mark:expr) => {
            if subtiming && let Some(previous) = $mark {
                let now = std::time::Instant::now();
                eprintln!(
                    "[weka-timing]     [{} nodes] {}: {:.3?}",
                    nodes.len(),
                    $label,
                    now.duration_since(previous)
                );
                #[allow(unused_assignments)]
                {
                    $mark = Some(now);
                }
            }
        };
    }
    // Diagnostics only: with the switch unset, the trace small, or hosted
    // preparation suppressing timing, no instant is read.
    let mut mark = subtiming.then(std::time::Instant::now);
    if !suppress_preparation_timing {
        crate::graph::recorded_trace::lower_stats::count(
            crate::graph::recorded_trace::lower_stats::Count::Nodes,
            u64::try_from(nodes.len()).unwrap_or(u64::MAX),
        );
        crate::graph::recorded_trace::lower_stats::count(
            crate::graph::recorded_trace::lower_stats::Count::Blocks,
            nodes
                .iter()
                .map(|node| u64::try_from(node.request.hash_ids.len()).unwrap_or(u64::MAX))
                .sum(),
        );
    }
    let resolve_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::ResolveParents,
        suppress_preparation_timing,
    );
    parents::resolve_content_parents(&mut nodes);
    parents::derive_causal_parents_from_content(&mut nodes, content_parent_min_match_blocks);
    drop(resolve_timer);
    subphase!("resolve_content_parents", mark);
    let timing_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::TimingEdges,
        suppress_preparation_timing,
    );
    timing::apply_idle_warp(&mut nodes, idle_gap_cap_seconds, idle_warp_mode);
    timing::compute_ranks(&mut nodes);
    // The single-pass lowering consumes its nodes, so each node's adapter
    // metadata moves into its emitted node rather than being cloned per node.
    // Taken before the edge map is built: that map keys itself by the nodes'
    // own id strings, so the mutable borrow has to end first.
    let metadata = nodes
        .iter_mut()
        .map(|node| std::mem::take(&mut node.request.adapter_metadata))
        .collect::<Vec<_>>();
    let mut edges = timing::build_interval_edges(&nodes);
    timing::apply_start_anchors(&nodes, &mut edges);
    drop(timing_timer);
    subphase!("timing+edges", mark);

    let tags_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::AssignTags,
        suppress_preparation_timing,
    );
    let (layouts, _, _caps) =
        messages::assign_block_tags(&nodes, block_size, fork_parent_message_layout)?;
    drop(tags_timer);
    subphase!("assign_block_tags", mark);
    let prefix_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::PrefixCache,
        suppress_preparation_timing,
    );
    let prefix_cache = emit_prefix_cache_blocks.then(|| theoretical_prefix_cache(&nodes));
    drop(prefix_timer);
    subphase!("theoretical_prefix_cache", mark);
    let emissions = nodes
        .iter()
        .enumerate()
        .zip(metadata)
        .map(|((index, node), metadata)| Emission {
            prefix: prefix_cache.as_ref().map_or((0, 0), |cache| cache[index]),
            metadata,
            input: NodeEmissionInput {
                request: &node.request,
                warped_start: node.warped_start,
                prompt: layouts[index][0].as_input(),
                incoming_edges: edges
                    .remove(node.request.node_id.as_str())
                    .unwrap_or_default(),
            },
        });
    let graph = emit_node_inputs_with(
        emissions,
        block_size,
        hash_scope,
        tail_scope,
        content,
        store,
        NodeLoopTimers {
            enabled: subtiming,
            suppress_preparation_timing,
            ..NodeLoopTimers::default()
        },
    )?;
    subphase!("node_loop (emit+decode+intern)", mark);
    Ok(graph)
}

/// Emit one graph record from explicit, trie-independent per-node inputs.
///
/// This is the emission loop shared with [`lower_recorded_graph`]: it emits,
/// decodes and interns each node's prompt and response, wires the channel
/// requirements, and assembles the [`GraphRecord`]. It runs no trie pass, so the
/// caller owns every input the trie would otherwise derive — each node's
/// per-block tags, its arrival offset, and its dependency edges.
///
/// The generated-agent source needs this entry because its delays are sampled
/// rather than read off recorded timestamps, and the trie's timestamp passes
/// ([`timing::apply_idle_warp`], [`timing::build_interval_edges`],
/// [`timing::apply_start_anchors`]) cannot express a sampled causal delay.
///
/// `prefix_cache` maps a node id to its `(hit_blocks, total_blocks)` pair under
/// the caller's ideal-hit definition. It is a pure tokenization and hashing
/// optimization and does not affect emitted bytes. Hosted acquisition sets
/// `suppress_preparation_timing` to disable aggregate diagnostic clocks too.
#[allow(clippy::too_many_arguments)]
pub fn emit_node_inputs<'a>(
    emissions: impl IntoIterator<Item = NodeEmissionInput<'a>>,
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
    content: &mut dyn RecordedContentSynthesizer,
    store: &mut LayeredSegmentBuilder,
    prefix_cache: &HashMap<String, (usize, usize)>,
    suppress_preparation_timing: bool,
) -> Result<GraphRecord, RecordedTraceError> {
    emit_node_inputs_with(
        emissions.into_iter().map(|emission| Emission {
            prefix: prefix_cache[&emission.request.node_id],
            metadata: emission.request.adapter_metadata.clone(),
            input: emission,
        }),
        block_size,
        hash_scope,
        tail_scope,
        content,
        store,
        NodeLoopTimers {
            suppress_preparation_timing,
            ..NodeLoopTimers::default()
        },
    )
}

/// One node's emission inputs plus the two values the loop resolves before the
/// node is emitted.
///
/// The adapter metadata is carried by value so a caller whose requests are
/// consumed by the lowering can hand its own map over instead of paying a
/// `BTreeMap` clone per node; a caller that must keep its requests lends a
/// clone.
struct Emission<'a> {
    /// Ideal prefix-cache `(hit_blocks, total_blocks)` for this node.
    prefix: (usize, usize),
    /// The node's adapter metadata, moved out of the request when possible.
    metadata: BTreeMap<String, Value>,
    input: NodeEmissionInput<'a>,
}

/// Per-node emission-loop attribution, populated only when
/// `AIPERF_WEKA_TIMING` is set for a trace above the instrumentation threshold.
///
/// `enabled` is false in every production run, so each bucket is guarded by one
/// predictable branch and no clock is read.
#[derive(Default)]
pub(super) struct NodeLoopTimers {
    /// Per-node attribution under the WEKA timing switch and node threshold.
    pub(super) enabled: bool,
    /// Also suppress the separately enabled aggregate lower-stats counters and
    /// timers; `enabled == false` alone must not disable native lower-stats.
    pub(super) suppress_preparation_timing: bool,
    pub(super) prompt: Duration,
    pub(super) prompt_groups: usize,
    pub(super) prompt_hits: usize,
    pub(super) prompt_misses: usize,
    pub(super) block_tokens: Duration,
    pub(super) prompt_decode: Duration,
    pub(super) prompt_intern: Duration,
    pub(super) json_ser: Duration,
    pub(super) store_intern: Duration,
    pub(super) interned_messages: usize,
    pub(super) interned_tokens: usize,
    pub(super) response: Duration,
    pub(super) response_tail: Duration,
    pub(super) response_decode: Duration,
    pub(super) response_intern: Duration,
    pub(super) metadata: Duration,
    pub(super) extra_headers: Duration,
    pub(super) program: Duration,
    pub(super) assemble: Duration,
    pub(super) validate: Duration,
    /// Time spent in the parallel content pre-pass, outside the serial loop.
    pub(super) prepare: Duration,
    pub(super) nodes: usize,
    pub(super) prompt_tokens: usize,
    pub(super) response_tokens: usize,
}

impl NodeLoopTimers {
    /// Report the emission-loop split under the same gate as the trie passes.
    fn report(&self) {
        if !self.enabled {
            return;
        }
        eprintln!(
            "[weka-timing]     [{} nodes] node_loop split: prompt={:.3?} (block_tokens={:.3?} \
             decode={:.3?} intern={:.3?} [json={:.3?} store={:.3?}]) response={:.3?} \
             (tail={:.3?} decode={:.3?} intern={:.3?}) metadata={:.3?} \
             extra_headers={:.3?} program={:.3?} assemble={:.3?} validate={:.3?} \
             prepare={:.3?} | \
             groups={} hits={} misses={} prompt_tokens={} response_tokens={} \
             interned={} interned_tokens={}",
            self.nodes,
            self.prompt,
            self.block_tokens,
            self.prompt_decode,
            self.prompt_intern,
            self.json_ser,
            self.store_intern,
            self.response,
            self.response_tail,
            self.response_decode,
            self.response_intern,
            self.metadata,
            self.extra_headers,
            self.program,
            self.assemble,
            self.validate,
            self.prepare,
            self.prompt_groups,
            self.prompt_hits,
            self.prompt_misses,
            self.prompt_tokens,
            self.response_tokens,
            self.interned_messages,
            self.interned_tokens,
        );
    }
}

/// The shared emission loop. Each item carries its node's already-resolved
/// `(hit_blocks, total_blocks)` ideal-prefix pair, so a caller holding the
/// per-node vector can index it instead of hashing a node-id key per node.
fn emit_node_inputs_with<'a>(
    emissions: impl IntoIterator<Item = Emission<'a>>,
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
    content: &mut dyn RecordedContentSynthesizer,
    store: &mut LayeredSegmentBuilder,
    mut timers: NodeLoopTimers,
) -> Result<GraphRecord, RecordedTraceError> {
    if block_size == 0 {
        return Err(RecordedTraceError(
            "recorded trace block_size must be positive".into(),
        ));
    }
    // Materialize the emissions so the content pre-pass can index them; the
    // serial assembly loop then consumes them in the same order.
    let emissions: Vec<Emission<'a>> = emissions.into_iter().collect();
    // Synthesize every distinct message in a content pre-pass before serial
    // assembly, with small bounded-pool passes inline. `None` means the source
    // cannot fork or the serial switch disabled the pre-pass.
    let prepare_mark = timers.enabled.then(Instant::now);
    let prepared = prepare_node_content(&emissions, block_size, hash_scope, tail_scope, content)?;
    if let Some(mark) = prepare_mark {
        timers.prepare += mark.elapsed();
    }

    let mut state = BTreeMap::new();
    let mut graph_nodes = BTreeMap::new();
    let mut all_edges = Vec::new();
    // Reusing interned shared-prefix messages avoids quadratic tokenization and
    // BLAKE3 hashing on deep traces.
    let mut message_cache = messages::PromptMessageCache::default();
    let mut programs = ProgramBuilder::new();
    let mut program_steps = ProgramStepCache::default();
    // One reusable seed buffer for the per-node response-tail derivation.
    let mut seed_scratch = String::new();

    match prepared {
        Some(PreparedContent {
            nodes: prepared_nodes,
            mut group_payloads,
            mut group_handles,
        }) => {
            for (emission, prepared_node) in emissions.into_iter().zip(prepared_nodes) {
                let Emission {
                    prefix,
                    metadata,
                    input,
                } = emission;
                let emitted = emit_one_node(
                    input,
                    block_size,
                    hash_scope,
                    tail_scope,
                    content,
                    store,
                    &mut message_cache,
                    &mut programs,
                    &mut program_steps,
                    prefix,
                    metadata,
                    &mut seed_scratch,
                    &mut timers,
                    Some(PreparedNodeRef {
                        prompt: &prepared_node.prompt,
                        response: &prepared_node.response,
                        group_payloads: &mut group_payloads,
                        group_handles: &mut group_handles,
                    }),
                )?;
                let mark = timers.enabled.then(Instant::now);
                state.insert(emitted.state_key, emitted.state_spec);
                all_edges.extend(emitted.incoming_edges);
                graph_nodes.insert(emitted.node_id, ExecutableGraphNode::Llm(emitted.node));
                if let Some(mark) = mark {
                    timers.assemble += mark.elapsed();
                }
                timers.nodes += 1;
            }
        }
        None => {
            for Emission {
                prefix,
                metadata,
                input,
            } in emissions
            {
                let emitted = emit_one_node(
                    input,
                    block_size,
                    hash_scope,
                    tail_scope,
                    content,
                    store,
                    &mut message_cache,
                    &mut programs,
                    &mut program_steps,
                    prefix,
                    metadata,
                    &mut seed_scratch,
                    &mut timers,
                    None,
                )?;
                let mark = timers.enabled.then(Instant::now);
                state.insert(emitted.state_key, emitted.state_spec);
                all_edges.extend(emitted.incoming_edges);
                graph_nodes.insert(emitted.node_id, ExecutableGraphNode::Llm(emitted.node));
                if let Some(mark) = mark {
                    timers.assemble += mark.elapsed();
                }
                timers.nodes += 1;
            }
        }
    }

    let graph = GraphRecord {
        programs: programs.finish(),
        version: Some("2.0".into()),
        system: None,
        state: state.into(),
        nodes: graph_nodes.into(),
        edges: all_edges,
        ..GraphRecord::default()
    };
    let validate_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::Validate,
        timers.suppress_preparation_timing,
    );
    let mark = timers.enabled.then(Instant::now);
    validate_recorded_graph(&graph)?;
    if let Some(mark) = mark {
        timers.validate += mark.elapsed();
    }
    drop(validate_timer);
    timers.report();
    Ok(graph)
}

/// Content synthesized ahead of the serial assembly loop.
struct PreparedContent {
    nodes: Vec<PreparedNode>,
    group_payloads: Vec<messages::PreparedPayload>,
    /// One handle slot per distinct prompt message, filled on first intern.
    group_handles: Vec<Option<Handle>>,
}

/// One node's pre-synthesized content.
struct PreparedNode {
    prompt: messages::PreparedPrompt,
    response: messages::PreparedPayload,
}

/// Borrowed view of one node's pre-synthesized content for [`emit_one_node`].
struct PreparedNodeRef<'a> {
    prompt: &'a messages::PreparedPrompt,
    response: &'a messages::PreparedPayload,
    group_payloads: &'a mut [messages::PreparedPayload],
    group_handles: &'a mut [Option<Handle>],
}

/// A node's prompt plan after distinct-message resolution.
enum SeedPrompt {
    Override(Vec<super::content::OverrideMessage>),
    Tiny {
        count: usize,
        seed: String,
    },
    Groups {
        indices: Vec<usize>,
        assembled: usize,
        expected: usize,
    },
    TokenSegments {
        indices: Vec<usize>,
        assembled: usize,
        expected: usize,
    },
}

/// Full token-block equivalents copied by one response/tiny-prompt job.
///
/// Use the trace's existing block geometry, not a fitted token-cost multiplier.
/// Sub-block work does not count as a full block; both payloads are included.
/// This deliberately coarse proxy omits decode and seed-construction costs and
/// is not a calibrated estimate of elapsed work or fork profitability.
fn node_synthesis_blocks(output_tokens: usize, seed: &SeedPrompt, block_size: usize) -> usize {
    let tiny_tokens = match seed {
        SeedPrompt::Tiny { count, .. } => *count,
        _ => 0,
    };
    output_tokens.saturating_add(tiny_tokens) / block_size.max(1)
}

/// Synthesize every distinct prompt message and every node's response in a
/// content pre-pass, running small bounded-pool passes inline.
///
/// Returns `Ok(None)` when `AIPERF_WEKA_SERIAL_CONTENT` is set or the content
/// source cannot fork; the caller then keeps the serial path. The plan is
/// derived in node order and the distinct
/// message table is keyed by message content, so the mapping from a message to
/// its synthesized bytes is fixed by the content alone — independent of which
/// thread computes it or in what order the threads finish.
fn prepare_node_content<'a>(
    emissions: &[Emission<'a>],
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
    content: &mut dyn RecordedContentSynthesizer,
) -> Result<Option<PreparedContent>, RecordedTraceError> {
    // Capability probe first: `message_override` is stateful (the token source
    // removes each node's messages on read), so it must not be consumed unless
    // the parallel path is actually taken.
    if weka_serial_content_requested() || content.fork_for_thread().is_none() {
        return Ok(None);
    }

    // Plan every node in node order. `message_override` stays serial; the rest
    // is pure.
    let mut seeds = Vec::with_capacity(emissions.len());
    let mut table = messages::GroupTable::default();
    for (node_index, emission) in emissions.iter().enumerate() {
        let request = emission.input.request;
        let override_messages = content.message_override(&request.node_id);
        let plan = messages::plan_prompt(
            request,
            emission.input.prompt,
            block_size,
            tail_scope,
            override_messages,
        );
        let seed = match plan {
            messages::PromptPlan::Override(messages) => SeedPrompt::Override(messages),
            messages::PromptPlan::Tiny { count, seed } => SeedPrompt::Tiny { count, seed },
            messages::PromptPlan::Groups {
                groups,
                assembled,
                expected,
            } => {
                let block_lens = request.block_lens.as_deref();
                let indices = groups
                    .iter()
                    .map(|spec| {
                        table.intern(spec, node_index, &request.hash_ids, block_lens, block_size)
                    })
                    .collect();
                SeedPrompt::Groups {
                    indices,
                    assembled,
                    expected,
                }
            }
            messages::PromptPlan::TokenSegments {
                groups,
                assembled,
                expected,
            } => {
                let indices = groups
                    .iter()
                    .map(|spec| {
                        table.intern_token(spec, node_index, request, block_size, tail_scope)
                    })
                    .collect();
                SeedPrompt::TokenSegments {
                    indices,
                    assembled,
                    expected,
                }
            }
        };
        seeds.push(seed);
    }

    // Pass 1: every distinct prompt message, once.
    let group_jobs: Vec<usize> = (0..table.groups.len()).collect();
    let prompt_blocks = prompt_blocks(&table.groups, block_size);
    let Some(group_results) = run_parallel(
        &group_jobs,
        prompt_blocks,
        &mut *content,
        |synth, &index| {
            let group = &table.groups[index];
            let request = emissions[group.node_index].input.request;
            let tokens = match group.kind {
                messages::GroupKind::Blocks => {
                    let block_lens = request.block_lens.as_deref();
                    let hashes = &request.hash_ids[group.start..group.end];
                    let lens = block_lens.map(|lens| &lens[group.start..group.end]);
                    assemble_message_tokens(synth, hashes, lens, block_size, hash_scope)?
                }
                messages::GroupKind::Tokens => messages::assemble_token_segment(
                    synth,
                    request,
                    &messages::PromptSegment {
                        role: group.role,
                        start: group.start,
                        end: group.end,
                    },
                    block_size,
                    hash_scope,
                    tail_scope,
                )?,
            };
            let text = synth.decode(&tokens)?;
            Ok::<messages::PreparedPayload, RecordedTraceError>(messages::PreparedPayload {
                role: group.role,
                tokens,
                text,
            })
        },
    ) else {
        return Ok(None);
    };
    let mut group_payloads = Vec::with_capacity(group_results.len());
    for result in group_results {
        group_payloads.push(result?);
    }

    // Pass 2: every node's response, plus the rare tiny-prompt window.
    let node_jobs: Vec<usize> = (0..emissions.len()).collect();
    let response_blocks = emissions
        .iter()
        .zip(&seeds)
        .map(|(emission, seed)| {
            node_synthesis_blocks(emission.input.request.output_tokens, seed, block_size)
        })
        .fold(0_usize, usize::saturating_add);
    let Some(node_results) = run_parallel(
        &node_jobs,
        response_blocks,
        &mut *content,
        |synth, &node_index| {
            let request = emissions[node_index].input.request;
            let mut seed = String::with_capacity(tail_scope.len() + request.node_id.len() + 9);
            seed.push_str(tail_scope);
            seed.push(':');
            seed.push_str(&request.node_id);
            seed.push_str(":response");
            let response_tokens = synth.tail_tokens(request.output_tokens, &seed);
            let response_text = synth.decode(&response_tokens)?;
            let response = messages::PreparedPayload {
                role: messages::Role::Assistant,
                tokens: response_tokens,
                text: response_text,
            };
            let tiny = match &seeds[node_index] {
                SeedPrompt::Tiny { count, seed } => {
                    let tokens = synth.tail_tokens(*count, seed);
                    let text = synth.decode(&tokens)?;
                    Some(messages::PreparedPayload {
                        role: messages::Role::User,
                        tokens,
                        text,
                    })
                }
                _ => None,
            };
            Ok::<(Option<messages::PreparedPayload>, messages::PreparedPayload), RecordedTraceError>(
                (tiny, response),
            )
        },
    ) else {
        return Ok(None);
    };

    let mut nodes = Vec::with_capacity(emissions.len());
    for (result, seed) in node_results.into_iter().zip(seeds) {
        let (tiny, response) = result?;
        let prompt = match seed {
            SeedPrompt::Override(messages) => messages::PreparedPrompt::Override(messages),
            SeedPrompt::Tiny { .. } => messages::PreparedPrompt::Tiny(tiny.ok_or_else(|| {
                RecordedTraceError("a tiny prompt plan has no synthesized payload".into())
            })?),
            SeedPrompt::Groups {
                indices,
                assembled,
                expected,
            } => messages::PreparedPrompt::Groups {
                indices,
                assembled,
                expected,
            },
            SeedPrompt::TokenSegments {
                indices,
                assembled,
                expected,
            } => messages::PreparedPrompt::TokenSegments {
                indices,
                assembled,
                expected,
            },
        };
        nodes.push(PreparedNode { prompt, response });
    }

    let group_handles = vec![None; group_payloads.len()];
    Ok(Some(PreparedContent {
        nodes,
        group_payloads,
        group_handles,
    }))
}

/// Structural minimum of total synthesis units per available bounded-pool
/// worker, not a measured break-even point or a per-chunk work guarantee.
/// Whole jobs are indivisible, so fewer jobs than workers still leave workers
/// idle even when this bar is met.
///
/// The incremental benefit of this bar on the <=16-worker content pool is
/// uncalibrated. Callers already on a rayon worker are not gated by it.
const FANOUT_MIN_UNITS_PER_WORKER: usize = 1;

/// Count block-equivalent prompt work: block runs keep their length, while
/// token ranges contribute their floor of tokens per block.
fn prompt_blocks(groups: &[messages::DistinctGroup], block_size: usize) -> usize {
    groups
        .iter()
        .map(|group| {
            let len = group.end.saturating_sub(group.start);
            match group.kind {
                messages::GroupKind::Blocks => len,
                messages::GroupKind::Tokens => len / block_size.max(1),
            }
        })
        .sum()
}

/// Run `run` over `jobs`, one forked synthesizer per chunk of a rayon fan-out.
///
/// Only the bounded-pool path applies the small-pass gate: jobs run inline
/// when the list fits in a single chunk or total `units` are below the bar
/// for the available workers. This is a structural heuristic, not a guarantee
/// that a fan-out amortizes its dispatch cost.
/// A fork's block cache is pure memoization of a per-block pure function, so
/// the inline and forked forms produce byte-identical output; only which cache
/// the blocks land in differs, and an inline pass leaves them in the caller's
/// cache for the next call.
///
/// The caller has already probed fork capability. A subsequent failed fork
/// returns `None` for its serial fallback; current corpus forks always succeed.
fn run_parallel<T, U>(
    jobs: &[T],
    units: usize,
    content: &mut dyn RecordedContentSynthesizer,
    run: impl Fn(&mut dyn RecordedContentSynthesizer, &T) -> U + Sync + Send,
) -> Option<Vec<U>>
where
    T: Sync,
    U: Send,
{
    // A caller that is already on a rayon worker owns a pool and may be running
    // many traces at once: `weka_trace` lowers every trace with an outer
    // `into_par_iter`, and `aiperf_trace` lowers every session in a batch the
    // same way. Installing onto a second pool from there is a blocking
    // cross-pool submit, so N concurrent traces would funnel all their content
    // work through one bounded pool while N outer workers waited. Inside a
    // rayon worker the fan-out therefore stays on the caller's pool, which is
    // exactly the pre-existing behaviour; only a serial caller (the per-tree
    // `dynamo_trace` path) gets the bounded pool.
    let pool = if rayon::current_thread_index().is_some() {
        None
    } else {
        content_pool()
    };
    run_parallel_in_pool(
        jobs,
        units,
        content,
        run,
        pool,
        weka_force_content_fanout_requested(),
    )
}

/// Execute on the selected pool. An explicit pool also scopes the small-pass
/// gate; existing rayon-worker callers retain their original fan-out behavior.
fn run_parallel_in_pool<T, U>(
    jobs: &[T],
    units: usize,
    content: &mut dyn RecordedContentSynthesizer,
    run: impl Fn(&mut dyn RecordedContentSynthesizer, &T) -> U + Sync + Send,
    pool: Option<&rayon::ThreadPool>,
    force_fanout: bool,
) -> Option<Vec<U>>
where
    T: Sync,
    U: Send,
{
    let threads = pool
        .map_or_else(rayon::current_num_threads, |pool| {
            pool.current_num_threads()
        })
        .max(1);
    // Chunking is `div_ceil`, so a 20-job fan-out on 16 workers becomes 10
    // chunks of 2 and leaves 6 workers idle. That is deliberate: a chunk of one
    // job costs more in dispatch than it saves, and the measured optimum on a
    // 20-job tree was ~16-24 workers (see `CONTENT_POOL_MAX_THREADS`).
    let chunk = jobs.len().div_ceil(threads).max(1);
    let chunk_count = jobs.len().div_ceil(chunk);
    if pool.is_some()
        && !force_fanout
        && (chunk_count <= 1 || units < threads.saturating_mul(FANOUT_MIN_UNITS_PER_WORKER))
    {
        return Some(jobs.iter().map(|job| run(&mut *content, job)).collect());
    }
    let chunks: Vec<&[T]> = jobs.chunks(chunk).collect();
    let mut forks = Vec::with_capacity(chunks.len());
    for _ in 0..chunks.len() {
        forks.push(content.fork_for_thread()?);
    }
    let work = || {
        chunks
            .into_par_iter()
            .zip(forks.into_par_iter())
            .map(|(chunk, mut fork)| {
                chunk
                    .iter()
                    .map(|job| run(&mut *fork, job))
                    .collect::<Vec<U>>()
            })
            .collect::<Vec<Vec<U>>>()
    };
    let results = match pool {
        Some(pool) => pool.install(work),
        None => work(),
    };
    Some(results.into_iter().flatten().collect())
}

/// Upper bound on the worker width of the content pre-pass fan-out.
///
/// The fan-out runs once per tree, and a tree carries one job per distinct
/// prompt message plus one per node — a few dozen at most for a recorded
/// capture. Spreading that handful of jobs across the process-wide rayon pool,
/// which sizes itself from the logical CPU count, leaves most workers idle, and
/// an idle rayon worker spins before it sleeps: the spinning workers compete
/// with the running ones for the same cores. Measured on a 128-thread host, a
/// 20-job fan-out took 1.63 s of wall on the process pool and 0.67 s on a
/// 16-thread pool, while a 1000-job fan-out was no faster on 128 threads
/// (0.28 s) than on 16 (0.20 s).
const CONTENT_POOL_MAX_THREADS: usize = 16;

/// The bounded pool the content pre-pass runs on, or `None` when the host
/// offers no usable parallelism or the pool cannot be built.
///
/// Its width is the host CPU count capped by [`CONTENT_POOL_MAX_THREADS`] and by
/// the shared pool's width **as resolved from the environment**
/// (`RAYON_NUM_THREADS`, then `RAYON_RS_NUM_CPUS`), so an operator's pin narrows
/// it. A width pinned in-process with `ThreadPoolBuilder::build_global` is not
/// visible here; a caller that has done that is already inside rayon, so it
/// keeps its own pool and never reaches this one.
fn content_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        // `available_parallelism` honors the affinity mask and cgroup CPU
        // quota, so a CPU-limited pod does not size the pool from node CPUs.
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let threads = content_pool_width(
            cpus,
            crate::dataset::rayon_width::rayon_shared_width_from_env(),
        )?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("aiperf-content-{index}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Worker width for [`content_pool`], or `None` when a dedicated pool would not
/// be narrower than one worker.
///
/// Split out from the pool so the `Pinned` / `HostDefault` / too-narrow arms are
/// covered by a unit test instead of by process-global environment state.
///
/// This pool only ever narrows the shared one, so an operator's rayon pin has to
/// narrow it too: a dedicated pool that ignored the pin would run wider than the
/// pool the operator asked rayon to use.
fn content_pool_width(
    cpus: usize,
    shared: crate::dataset::rayon_width::RayonSharedWidth,
) -> Option<usize> {
    use crate::dataset::rayon_width::RayonSharedWidth;
    let cap = match shared {
        RayonSharedWidth::Pinned(pin) => cpus.max(1).min(pin),
        RayonSharedWidth::HostDefault => cpus.max(1),
    };
    let threads = cap.min(CONTENT_POOL_MAX_THREADS);
    (threads >= 2).then_some(threads)
}

/// Lower one trace/tree through the frozen common trie algorithm, splitting
/// segment production into per-window layers with [`LayeredSegmentBuilder::new_layer`].
///
/// FUTURE: This batch-mode path has no production callers yet —
/// `compile_aiperf_trace_input` uses `lower_recorded_graph_concurrent`
/// (snapshot-emission) or `lower_recorded_graph` (single-pass). Wire this as
/// the third path when we need progressive layering without concurrent
/// dispatch snapshots (memory management for large single-session traces).
///
/// **Batch mode**: the same trie passes as single-pass,
/// per-window segment production for memory management:
///
/// * Phase 1: Accumulate [`TrieNode`]s across all windows (no segments).
/// * Phase 2: Run all trie passes — `resolve_content_parents`,
///   `assign_block_tags`, `apply_idle_warp`, `compute_ranks`,
///   `build_interval_edges`, `apply_start_anchors` — on the full accumulated set
///   once.
/// * Phase 3: Emit segments per window using pre-computed final tags.
///   [`LayeredSegmentBuilder::new_layer`] after each window.
///
/// Returns the same nodes, edges, state, and channel wiring as single-pass.
/// Compiled program views use window-qualified segment handles.
#[cfg(test)]
pub(crate) fn lower_recorded_graph_windowed(
    lowering: RecordedGraphLowering<'_>,
    window_size: usize,
) -> Result<GraphRecord, RecordedTraceError> {
    let RecordedGraphLowering {
        requests,
        block_size,
        idle_gap_cap_seconds,
        idle_warp_mode,
        hash_scope,
        tail_scope,
        content,
        store,
        content_parent_min_match_blocks,
        fork_parent_message_layout,
        emit_prefix_cache_blocks,
        suppress_preparation_timing,
    } = lowering;
    if requests.is_empty() {
        return Err(RecordedTraceError(
            "recorded trace contains zero inference requests".into(),
        ));
    }
    if block_size == 0 {
        return Err(RecordedTraceError(
            "recorded trace block_size must be positive".into(),
        ));
    }
    if window_size == 0 {
        return Err(RecordedTraceError(
            "window_size must be positive for windowed lowering".into(),
        ));
    }
    // ── Phase 1: Accumulate TrieNodes (no segments) ──
    let mut nodes = requests
        .into_iter()
        .map(|request| TrieNode {
            admission_order: request.order,
            warped_start: request.start_seconds,
            request,
            content_parent: None,
            causal_content_candidates: Vec::new(),
            causal_parent_from_content: false,
            rank: 0,
        })
        .collect::<Vec<_>>();

    // ── Phase 2: Full accumulated-set trie passes ──
    parents::resolve_content_parents(&mut nodes);
    parents::derive_causal_parents_from_content(&mut nodes, content_parent_min_match_blocks);
    timing::apply_idle_warp(&mut nodes, idle_gap_cap_seconds, idle_warp_mode);
    timing::compute_ranks(&mut nodes);
    let mut edges = timing::build_interval_edges(&nodes);
    timing::apply_start_anchors(&nodes, &mut edges);

    let (layouts, _, _caps) =
        messages::assign_block_tags(&nodes, block_size, fork_parent_message_layout)?;
    let prefix_cache = emit_prefix_cache_blocks.then(|| theoretical_prefix_cache(&nodes));

    // ── Phase 3: Per-window segment emission ──
    let mut state = BTreeMap::new();
    let mut graph_nodes = BTreeMap::new();
    let mut all_edges = Vec::new();
    // Fresh message cache per window: interning scope respects layer boundaries
    // so handles within a layer are valid, but cross-layer dedup still works
    // because the builder's global_ids span all layers.
    let mut message_cache = messages::PromptMessageCache::default();
    let mut programs = ProgramBuilder::new();
    let mut program_steps = ProgramStepCache::default();
    let mut seed_scratch = String::new();
    let mut nodes_done = 0_usize;

    while nodes_done < nodes.len() {
        let window_end = (nodes_done + window_size).min(nodes.len());
        for index in nodes_done..window_end {
            let node = &nodes[index];
            let incoming = edges
                .remove(node.request.node_id.as_str())
                .unwrap_or_default();
            let emitted = emit_one_node(
                NodeEmissionInput {
                    request: &node.request,
                    warped_start: node.warped_start,
                    prompt: layouts[index][0].as_input(),
                    incoming_edges: incoming,
                },
                block_size,
                hash_scope,
                tail_scope,
                content,
                store,
                &mut message_cache,
                &mut programs,
                &mut program_steps,
                prefix_cache.as_ref().map_or((0, 0), |cache| cache[index]),
                node.request.adapter_metadata.clone(),
                &mut seed_scratch,
                &mut NodeLoopTimers {
                    suppress_preparation_timing,
                    ..NodeLoopTimers::default()
                },
                None,
            )?;
            state.insert(emitted.state_key, emitted.state_spec);
            all_edges.extend(emitted.incoming_edges);
            graph_nodes.insert(emitted.node_id, ExecutableGraphNode::Llm(emitted.node));
        }
        store.new_layer()?;
        message_cache.clear();
        nodes_done = window_end;
    }

    let graph = GraphRecord {
        programs: programs.finish(),
        version: Some("2.0".into()),
        system: None,
        state: state.into(),
        nodes: graph_nodes.into(),
        edges: all_edges,
        ..GraphRecord::default()
    };
    let validate_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
        crate::graph::recorded_trace::lower_stats::Phase::Validate,
        suppress_preparation_timing,
    );
    validate_recorded_graph(&graph)?;
    drop(validate_timer);
    Ok(graph)
}

/// Borrowed cumulative graph view for one lowered window.
///
/// The lowerer retains canonical state and nodes and lends them to the callback,
/// avoiding a full cumulative graph clone on every window. Callers whose output
/// contract retains snapshots may explicitly materialize one with
/// [`PartialGraph::to_owned`].
pub struct PartialGraph<'a> {
    programs: &'a std::sync::Arc<ProgramArena>,
    state: &'a BTreeMap<String, ChannelSpec>,
    nodes: &'a BTreeMap<String, ExecutableGraphNode>,
    edges: &'a [StaticEdge],
    emitted_node_ids: &'a [String],
}

impl PartialGraph<'_> {
    /// Borrow the immutable prompt programs visible in this source window.
    pub fn programs(&self) -> &ProgramArena {
        self.programs
    }

    /// Pin the exact program owner published alongside this window's content.
    pub fn program_snapshot(&self) -> std::sync::Arc<ProgramArena> {
        std::sync::Arc::clone(self.programs)
    }

    /// Look up one node in the cumulative graph.
    #[must_use]
    pub fn node(&self, node_id: &str) -> Option<&ExecutableGraphNode> {
        self.nodes.get(node_id)
    }

    /// Node identifiers emitted by this window, in admission order.
    #[must_use]
    pub fn emitted_node_ids(&self) -> &[String] {
        self.emitted_node_ids
    }

    /// Look up a channel's spec in the cumulative graph state.
    #[must_use]
    pub fn channel_spec(&self, channel: &str) -> Option<&ChannelSpec> {
        self.state.get(channel)
    }

    /// The cumulative edge set across every window lowered so far.
    ///
    /// A caller driving incremental `Scheduler`/`TraceExecutor` growth window
    /// by window derives "this window's new edges" by filtering for a
    /// `target` in [`Self::emitted_node_ids`]: an edge only ever gets added to
    /// the cumulative set at the moment its target node is emitted, though its
    /// `source` may name a node emitted by an earlier window.
    #[must_use]
    pub fn edges(&self) -> &[StaticEdge] {
        self.edges
    }

    /// Materialize an owned cumulative graph for a caller that retains it.
    #[must_use]
    pub fn to_owned(&self) -> GraphRecord {
        GraphRecord {
            programs: std::sync::Arc::clone(self.programs),
            version: Some("2.0".into()),
            system: None,
            state: self.state.clone().into(),
            nodes: self.nodes.clone().into(),
            edges: self.edges.to_vec(),
            ..GraphRecord::default()
        }
    }
}

/// Callback invoked once per lowered source window with the frozen dispatch
/// snapshot and a borrowed cumulative graph view.
pub type WindowCallback<'a> = dyn for<'graph> FnMut(
        usize,
        std::sync::Arc<aiperf_core::segment_store::LayeredSegmentStore>,
        PartialGraph<'graph>,
    ) -> Result<(), RecordedTraceError>
    + 'a;

/// Stateful incremental lowerer that owns the triebase state across source
/// windows.
///
/// A live source hands one owned window of [`RecordedRequest`]s at a time to
/// [`push_window`](Self::push_window). The lowerer accumulates them, re-runs the
/// triebase passes over the whole accumulated set, and emits segments and graph
/// nodes only for the window's new nodes. The three shadow-replay invariants
/// (monotonic content parents, caps only tighten, monotonic edges) hold
/// because new nodes are appended after existing nodes and start no earlier
/// than every accepted node — a precondition this type enforces rather than
/// assumes.
///
/// The segment builder and the corpus content synthesizer stay caller-owned and
/// are borrowed per window, so the caller keeps the builder available for
/// snapshot reads between windows.
pub struct StatefulRecordedLowerer {
    block_size: usize,
    idle_gap_cap_seconds: Option<f64>,
    idle_warp_mode: timing::IdleWarpMode,
    hash_scope: Option<String>,
    tail_scope: String,
    /// Minimum matched content-block length required before a resolved
    /// `causal_content_candidates` is promoted into `causal_parent_id`. `None`
    /// disables content-derived causal-parent inference entirely.
    content_parent_min_match_blocks: Option<usize>,
    /// See [`RecordedGraphLowering::fork_parent_message_layout`].
    fork_parent_message_layout: bool,
    /// See [`RecordedGraphLowering::emit_prefix_cache_blocks`].
    emit_prefix_cache_blocks: bool,
    suppress_preparation_timing: bool,
    enforce_time_order: bool,
    /// Accumulated nodes across every accepted window.
    window_nodes: Vec<TrieNode>,
    /// Node ids already accepted, so a repeated id is refused before interning.
    node_ids: HashSet<String>,
    /// Emission cursor: nodes before this index were emitted in prior windows.
    w_nodes: usize,
    /// Prior-window caps, compared to detect tightening at a window boundary.
    prev_caps: Vec<Option<usize>>,
    /// Cumulative graph state across windows.
    state: BTreeMap<String, ChannelSpec>,
    graph_nodes: BTreeMap<String, ExecutableGraphNode>,
    all_edges: Vec<StaticEdge>,
    message_cache: messages::PromptMessageCache,
    window_idx: usize,
    /// Maximum `start_seconds` accepted so far; the next window's minimum may
    /// equal but not precede it.
    max_accepted_start: Option<f64>,
    /// Next immutable tie-break ordinal assigned at admission.
    next_admission_order: usize,
}

impl StatefulRecordedLowerer {
    /// Construct a lowerer for one trace/tree hash and tail scope.
    pub fn new(
        block_size: usize,
        idle_gap_cap_seconds: Option<f64>,
        idle_warp_mode: timing::IdleWarpMode,
        hash_scope: Option<String>,
        tail_scope: String,
        content_parent_min_match_blocks: Option<usize>,
        switches: LoweringSwitches,
    ) -> Result<Self, RecordedTraceError> {
        if block_size == 0 {
            return Err(RecordedTraceError(
                "recorded trace block_size must be positive".into(),
            ));
        }
        let LoweringSwitches {
            fork_parent_message_layout,
            emit_prefix_cache_blocks,
            suppress_preparation_timing,
        } = switches;
        Ok(Self {
            block_size,
            idle_gap_cap_seconds,
            idle_warp_mode,
            hash_scope,
            tail_scope,
            content_parent_min_match_blocks,
            fork_parent_message_layout,
            emit_prefix_cache_blocks,
            suppress_preparation_timing,
            enforce_time_order: true,
            window_nodes: Vec::new(),
            node_ids: HashSet::new(),
            w_nodes: 0,
            prev_caps: Vec::new(),
            state: BTreeMap::new(),
            graph_nodes: BTreeMap::new(),
            all_edges: Vec::new(),
            message_cache: messages::PromptMessageCache::default(),
            window_idx: 0,
            max_accepted_start: None,
            next_admission_order: 0,
        })
    }

    /// Drop the time-order precondition.
    ///
    /// Only the batch compatibility wrapper takes this: it partitions a trace
    /// that is already complete, so a window boundary cannot retroactively
    /// reorder a live source, and recorded adapters do not promise their
    /// flattened request order is sorted by start time.
    #[must_use]
    pub fn without_time_order_enforcement(mut self) -> Self {
        self.enforce_time_order = false;
        self
    }

    /// Number of accumulated nodes across every accepted window.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.window_nodes.len()
    }

    /// Ingest one owned source window and emit its new nodes.
    ///
    /// The caller lends an owned vector. Its requests move into retained lowerer
    /// state on success and are restored to the same vector on any lowering or
    /// callback error. Segment-builder changes and lowerer bookkeeping roll back
    /// to the prior committed window without cloning cumulative state.
    pub fn push_window(
        &mut self,
        requests: &mut Vec<RecordedRequest>,
        content: &mut dyn RecordedContentSynthesizer,
        store: &mut LayeredSegmentBuilder,
        programs: &mut ProgramBuilder,
        on_window: &mut WindowCallback<'_>,
    ) -> Result<Vec<String>, RecordedTraceError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        self.check_window_admissible(requests)?;

        let old_len = self.window_nodes.len();
        let old_max_accepted_start = self.max_accepted_start;
        let old_next_admission_order = self.next_admission_order;
        let old_edges_len = self.all_edges.len();
        let old_prev_caps = std::mem::take(&mut self.prev_caps);
        let admission_base = self.next_admission_order;
        self.next_admission_order += requests.len();
        self.window_nodes
            .extend(
                requests
                    .drain(..)
                    .enumerate()
                    .map(|(offset, request)| TrieNode {
                        admission_order: admission_base + offset,
                        warped_start: request.start_seconds,
                        request,
                        content_parent: None,
                        causal_content_candidates: Vec::new(),
                        causal_parent_from_content: false,
                        rank: 0,
                    }),
            );
        for node in &self.window_nodes[old_len..] {
            self.node_ids.insert(node.request.node_id.clone());
            self.max_accepted_start = Some(match self.max_accepted_start {
                Some(current) if current > node.request.start_seconds => current,
                _ => node.request.start_seconds,
            });
        }

        // Roll back content and program publication together if the callback fails.
        let result = store.try_transaction(|store| {
            programs.try_transaction(|programs| {
                // Re-run triebase passes on the accumulated set. The time-order
                // admission boundary guarantees these passes do not rewrite prior
                // windows' derived parent, timing, or rank values.
                parents::resolve_content_parents(&mut self.window_nodes);
                parents::derive_causal_parents_from_content(
                    &mut self.window_nodes,
                    self.content_parent_min_match_blocks,
                );
                let (layouts, _, caps) = messages::assign_block_tags(
                    &self.window_nodes,
                    self.block_size,
                    self.fork_parent_message_layout,
                )?;
                self.report_cap_tightening(&old_prev_caps, &caps);

                timing::apply_idle_warp(
                    &mut self.window_nodes,
                    self.idle_gap_cap_seconds,
                    self.idle_warp_mode,
                );
                timing::compute_ranks(&mut self.window_nodes);
                let by_rank = timing::ranked_indices(&self.window_nodes);
                let by_id = timing::node_index_by_id(&self.window_nodes);
                let mut edge_scratch = timing::EdgeScratch::default();
                let prefix_cache = self
                    .emit_prefix_cache_blocks
                    .then(|| theoretical_prefix_cache(&self.window_nodes));

                self.message_cache.clear();
                let mut seed_scratch = String::new();
                // Window-scoped: a failed callback rolls the program arena back,
                // so a memo that outlived the transaction could name ids the
                // rollback removed.
                let mut program_steps = ProgramStepCache::default();
                let mut emitted_ids = Vec::with_capacity(self.window_nodes.len() - self.w_nodes);
                for (index, node_layout) in layouts
                    .iter()
                    .enumerate()
                    .take(self.window_nodes.len())
                    .skip(self.w_nodes)
                {
                    let node = &self.window_nodes[index];
                    let mut incoming = timing::build_interval_edges_for_target(
                        &self.window_nodes,
                        &by_rank,
                        index,
                        &mut edge_scratch,
                    );
                    timing::apply_start_anchor_for_target(
                        &self.window_nodes,
                        &by_id,
                        index,
                        &mut incoming,
                    );
                    let emitted = emit_one_node(
                        NodeEmissionInput {
                            request: &node.request,
                            warped_start: node.warped_start,
                            prompt: node_layout[0].as_input(),
                            incoming_edges: incoming,
                        },
                        self.block_size,
                        self.hash_scope.as_deref(),
                        &self.tail_scope,
                        content,
                        store,
                        &mut self.message_cache,
                        programs,
                        &mut program_steps,
                        prefix_cache.as_ref().map_or((0, 0), |cache| cache[index]),
                        // Retained across windows for a possible callback retry,
                        // so this path lends a clone instead of moving.
                        node.request.adapter_metadata.clone(),
                        &mut seed_scratch,
                        &mut NodeLoopTimers {
                            suppress_preparation_timing: self.suppress_preparation_timing,
                            ..NodeLoopTimers::default()
                        },
                        None,
                    )?;
                    self.state.insert(emitted.state_key, emitted.state_spec);
                    emitted_ids.push(emitted.node_id.clone());
                    self.graph_nodes
                        .insert(emitted.node_id, ExecutableGraphNode::Llm(emitted.node));
                    self.all_edges.extend(emitted.incoming_edges);
                }
                let snapshot = store.freeze_with_programs(programs)?;
                on_window(
                    self.window_idx,
                    snapshot.store,
                    PartialGraph {
                        programs: &snapshot.programs,
                        state: &self.state,
                        nodes: &self.graph_nodes,
                        edges: &self.all_edges,
                        emitted_node_ids: &emitted_ids,
                    },
                )?;
                Ok((emitted_ids, caps))
            })
        });

        match result {
            Ok((emitted_ids, caps)) => {
                self.prev_caps = caps;
                self.w_nodes = self.window_nodes.len();
                self.window_idx += 1;
                Ok(emitted_ids)
            }
            Err(error) => {
                for node in &self.window_nodes[old_len..] {
                    self.node_ids.remove(&node.request.node_id);
                    self.graph_nodes.remove(&node.request.node_id);
                    self.state.remove(&format!("{}_out", node.request.node_id));
                }
                requests.extend(self.window_nodes.drain(old_len..).map(|mut node| {
                    // Restore authored input, not a parent inferred during the
                    // rejected transaction. Retry must derive its provenance again.
                    if node.causal_parent_from_content {
                        node.request.causal_parent_id = None;
                    }
                    node.request
                }));
                // Retained nodes keep their committed causal provenance; only
                // trie-shape bookkeeping needs rebuilding after the drain.
                parents::resolve_content_parents(&mut self.window_nodes);
                timing::apply_idle_warp(
                    &mut self.window_nodes,
                    self.idle_gap_cap_seconds,
                    self.idle_warp_mode,
                );
                timing::compute_ranks(&mut self.window_nodes);
                self.max_accepted_start = old_max_accepted_start;
                self.next_admission_order = old_next_admission_order;
                self.all_edges.truncate(old_edges_len);
                self.prev_caps = old_prev_caps;
                self.message_cache.clear();
                Err(error)
            }
        }
    }

    /// Refuse a window that violates the time-order precondition or repeats an
    /// already-accepted node id, before any state is mutated.
    fn check_window_admissible(
        &self,
        requests: &[RecordedRequest],
    ) -> Result<(), RecordedTraceError> {
        self.next_admission_order
            .checked_add(requests.len())
            .ok_or_else(|| RecordedTraceError("recorded admission order overflow".into()))?;
        let mut window_ids = HashSet::with_capacity(requests.len());
        for request in requests {
            if self.node_ids.contains(&request.node_id) || !window_ids.insert(&request.node_id) {
                return Err(RecordedTraceError(format!(
                    "recorded source window repeats node id {:?}",
                    request.node_id
                )));
            }
        }
        if !self.enforce_time_order {
            return Ok(());
        }
        let mut window_min = f64::INFINITY;
        for request in requests {
            if !request.start_seconds.is_finite() {
                return Err(RecordedTraceError(format!(
                    "node {:?}: recorded start time is not finite",
                    request.node_id
                )));
            }
            window_min = window_min.min(request.start_seconds);
        }
        if self
            .max_accepted_start
            .is_some_and(|accepted_max| window_min < accepted_max)
        {
            return Err(RecordedTraceError(format!(
                "recorded source windows must arrive in non-decreasing start-time order: \
                 window minimum {window_min} precedes accepted maximum {:?}",
                self.max_accepted_start
            )));
        }
        Ok(())
    }

    /// Log ancestors whose assistant-block cap tightened at this boundary.
    ///
    /// Already-dispatched segments used the looser grouping; the token content
    /// is identical, so this is observability, not a refusal.
    fn report_cap_tightening(&self, previous_caps: &[Option<usize>], caps: &[Option<usize>]) {
        if self.window_idx == 0 {
            return;
        }
        let mut tightened = 0u64;
        for (node_idx, cap) in caps.iter().enumerate().take(self.w_nodes) {
            let (Some(old), Some(new)) = (previous_caps.get(node_idx).copied().flatten(), *cap)
            else {
                continue;
            };
            if new < old {
                tracing::debug!(
                    ancestor_node_id = node_idx,
                    old_cap = old,
                    new_cap = new,
                    window = self.window_idx,
                    "cap tightened from prior window"
                );
                tightened += 1;
            }
        }
        if tightened > 0 {
            tracing::warn!(
                tightened_count = tightened,
                window = self.window_idx,
                "ancestor caps tightened at window boundary"
            );
        }
    }

    /// Finish lowering and return the complete graph with the full edge set.
    pub fn finish(
        self,
        programs: std::sync::Arc<ProgramArena>,
    ) -> Result<GraphRecord, RecordedTraceError> {
        if self.window_nodes.is_empty() {
            return Err(RecordedTraceError(
                "recorded trace contains zero inference requests".into(),
            ));
        }
        let graph = GraphRecord {
            programs,
            version: Some("2.0".into()),
            system: None,
            state: self.state.into(),
            nodes: self.graph_nodes.into(),
            edges: self.all_edges,
            ..GraphRecord::default()
        };
        validate_recorded_graph(&graph)?;
        Ok(graph)
    }
}

/// Lower one trace with incremental per-window triebase passes and concurrent
/// dispatch snapshots.
///
/// **Concurrent mode**: after each window's segments are
/// frozen and the store snapshot is handed to workers via `on_window`, the
/// ingestion thread immediately starts the next window's triebase passes while
/// workers dispatch against the frozen snapshot.
///
/// This is the batch compatibility wrapper over [`StatefulRecordedLowerer`]:
/// the whole trace is already owned here, so it is partitioned into
/// `window_size` chunks and fed sequentially. A live source drives the stateful
/// lowerer directly instead.
///
/// Returns the final complete `GraphRecord` after all windows. Each
/// `on_window` call receives `(window_index, Arc<LayeredSegmentStore>,
/// cumulative_partial_GraphRecord)` so the caller can spawn or signal
/// worker threads for immediate dispatch.
pub fn lower_recorded_graph_concurrent(
    lowering: RecordedGraphLowering<'_>,
    window_size: usize,
    on_window: &mut WindowCallback<'_>,
) -> Result<GraphRecord, RecordedTraceError> {
    let RecordedGraphLowering {
        requests,
        block_size,
        idle_gap_cap_seconds,
        idle_warp_mode,
        hash_scope,
        tail_scope,
        content,
        store,
        content_parent_min_match_blocks,
        fork_parent_message_layout,
        emit_prefix_cache_blocks,
        suppress_preparation_timing,
    } = lowering;
    if requests.is_empty() {
        return Err(RecordedTraceError(
            "recorded trace contains zero inference requests".into(),
        ));
    }
    if window_size == 0 {
        return Err(RecordedTraceError(
            "window_size must be positive for concurrent lowering".into(),
        ));
    }

    let mut programs = ProgramBuilder::new();
    let mut lowerer = StatefulRecordedLowerer::new(
        block_size,
        idle_gap_cap_seconds,
        idle_warp_mode,
        hash_scope.map(str::to_owned),
        tail_scope.to_owned(),
        content_parent_min_match_blocks,
        LoweringSwitches {
            fork_parent_message_layout,
            emit_prefix_cache_blocks,
            suppress_preparation_timing,
        },
    )?
    .without_time_order_enforcement();

    let mut remaining = requests;
    while !remaining.is_empty() {
        let tail = remaining.split_off(window_size.min(remaining.len()));
        let mut window = std::mem::replace(&mut remaining, tail);
        lowerer.push_window(&mut window, content, store, &mut programs, on_window)?;
    }
    lowerer.finish(programs.freeze_and_snapshot()?)
}

/// One lowered node ready to be spliced into the graph, with its segment handles
/// already interned into the caller's store.
struct EmittedNode {
    node_id: String,
    node: LlmNode,
    state_key: String,
    state_spec: ChannelSpec,
    incoming_edges: Vec<aiperf_core::model::graph::model::StaticEdge>,
}

/// Memo for one prompt-chain step: `(prefix program, message handle) -> program`.
///
/// A replay prompt chain is rebuilt from [`ProgramId::EMPTY`] for every node, so
/// without this memo the same step is re-derived once per node that carries the
/// message — a replay corpus repeats 98.5% of its message handles, which made
/// this the largest single cost of the lowering fan-out. [`ProgramBuilder::node`]
/// is content-addressed, so for one trace's fixed, append-only store this
/// mapping is a pure function of its inputs: a memoized id is exactly the id a
/// re-derivation would return, and the cached step also skips re-reading and
/// re-validating the message wire that `ProgramBuilder::node` derives its own
/// accounting from.
pub(super) type ProgramStepCache = rustc_hash::FxHashMap<(ProgramId, Handle), ProgramId>;

/// Emit one node: reconstruct and intern its prompt (and response), then build
/// its `LlmNode`, channel state, and incoming edges. The only per-node mutable
/// state is `store` and `message_cache`.
#[allow(clippy::too_many_arguments)]
fn emit_one_node(
    emission: NodeEmissionInput<'_>,
    block_size: usize,
    hash_scope: Option<&str>,
    tail_scope: &str,
    content: &mut dyn RecordedContentSynthesizer,
    store: &mut LayeredSegmentBuilder,
    message_cache: &mut messages::PromptMessageCache,
    programs: &mut ProgramBuilder,
    program_steps: &mut ProgramStepCache,
    prefix: (usize, usize),
    mut metadata: BTreeMap<String, Value>,
    seed_scratch: &mut String,
    timers: &mut NodeLoopTimers,
    mut prepared: Option<PreparedNodeRef<'_>>,
) -> Result<EmittedNode, RecordedTraceError> {
    let NodeEmissionInput {
        request,
        warped_start,
        prompt,
        incoming_edges,
    } = emission;
    {
        let mark = timers.enabled.then(Instant::now);
        let prompt = match prepared.as_mut() {
            Some(prepared) => messages::intern_planned_prompt(
                &request.node_id,
                prepared.prompt,
                &mut *prepared.group_payloads,
                &mut *prepared.group_handles,
                store,
                Some(&mut *timers),
            )?,
            None => messages::emit_prompt(
                request,
                prompt,
                block_size,
                hash_scope,
                tail_scope,
                content,
                store,
                message_cache,
                timers,
            )?,
        };
        if let Some(mark) = mark {
            timers.prompt += mark.elapsed();
        }
        let response_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
            crate::graph::recorded_trace::lower_stats::Phase::EmitResponse,
            timers.suppress_preparation_timing,
        );
        let mark = timers.enabled.then(Instant::now);
        match prepared.as_ref() {
            Some(prepared) => {
                messages::intern_message(
                    store,
                    "assistant",
                    &prepared.response.text,
                    &prepared.response.tokens,
                    Some(&mut *timers),
                )?;
                if timers.enabled {
                    timers.response_tokens += prepared.response.tokens.len();
                }
                if !timers.suppress_preparation_timing {
                    crate::graph::recorded_trace::lower_stats::count(
                        crate::graph::recorded_trace::lower_stats::Count::ResponseTokens,
                        u64::try_from(prepared.response.tokens.len()).unwrap_or(u64::MAX),
                    );
                }
            }
            None => {
                // The response corpus window is seeded by
                // `tail_scope:node_id:response` exactly as before, but built
                // into a reused buffer: a fresh `format!` here is one heap
                // allocation per node.
                seed_scratch.clear();
                seed_scratch.push_str(tail_scope);
                seed_scratch.push(':');
                seed_scratch.push_str(&request.node_id);
                seed_scratch.push_str(":response");
                let response_tokens =
                    content.tail_tokens(request.output_tokens, seed_scratch.as_str());
                let tail_mark = timers.enabled.then(Instant::now);
                if let Some(tail_mark) = tail_mark {
                    timers.response_tail += tail_mark.elapsed();
                    timers.response_tokens += response_tokens.len();
                }
                if !timers.suppress_preparation_timing {
                    crate::graph::recorded_trace::lower_stats::count(
                        crate::graph::recorded_trace::lower_stats::Count::ResponseTokens,
                        u64::try_from(response_tokens.len()).unwrap_or(u64::MAX),
                    );
                }
                let response_content = content.decode(&response_tokens)?;
                let decode_mark = timers.enabled.then(Instant::now);
                if let Some(decode_mark) = decode_mark {
                    timers.response_decode += decode_mark.elapsed();
                }
                messages::intern_message(
                    store,
                    "assistant",
                    &response_content,
                    &response_tokens,
                    Some(&mut *timers),
                )?;
                if let Some(decode_mark) = decode_mark {
                    timers.response_intern += decode_mark.elapsed();
                }
            }
        }
        if let Some(mark) = mark {
            timers.response += mark.elapsed();
        }
        drop(response_timer);
        let metadata_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
            crate::graph::recorded_trace::lower_stats::Phase::EmitMetadata,
            timers.suppress_preparation_timing,
        );

        let mark = timers.enabled.then(Instant::now);
        let inputs = incoming_edges
            .iter()
            .filter(|edge| {
                edge.source != aiperf_core::model::graph::model::START_NODE_ID
                    && edge.delay_after_predecessor_start_us.is_none()
            })
            .map(|edge| ChannelRequirement {
                channel: format!("{}_out", edge.source),
                count: Count::N(1),
            })
            .collect::<Vec<_>>();
        let is_start_root = incoming_edges
            .iter()
            .any(|edge| edge.source == aiperf_core::model::graph::model::START_NODE_ID);

        metadata.insert(
            "conversation_id".into(),
            Value::String(request.chain_id.clone()),
        );
        metadata.insert("turn_index".into(), Value::from(request.turn_index));
        metadata.insert("input_tokens".into(), Value::from(request.input_tokens));
        metadata.insert(
            "recorded_output_tokens".into(),
            Value::from(request.output_tokens),
        );
        metadata.entry("expected".into()).or_insert_with(|| {
            serde_json::json!({
                "input_tokens": request.input_tokens,
                "output_tokens": request.output_tokens,
                "cache_read_tokens": null,
            })
        });
        let arrival_offset_us = (warped_start * 1_000_000.0).round_ties_even();
        if !(0.0..u64::MAX as f64).contains(&arrival_offset_us) {
            return Err(RecordedTraceError(format!(
                "node {:?}: warped arrival offset is outside u64 microseconds",
                request.node_id
            )));
        }
        metadata.insert(
            aiperf_core::model::graph::input::ARRIVAL_OFFSET_US_METADATA.into(),
            Value::from(arrival_offset_us as u64),
        );
        // Pre-known recorded response latency (api_time) for this request, carried
        // so the `dry_run` transport can reproduce the recorded timeline exactly
        // under `--dry-run-latency-model recorded` (timing-parity checking). Stored
        // in microseconds to match `arrival_offset_us`; the recorded TTFT is
        // propagated too when the trace supplies it.
        let api_time_us = (request.duration_seconds * 1_000_000.0).round_ties_even();
        if api_time_us.is_finite() && (0.0..u64::MAX as f64).contains(&api_time_us) {
            metadata.insert(
                "recorded_api_time_us".into(),
                Value::from(api_time_us as u64),
            );
        }
        if let Some(ttft_seconds) = request.ttft_seconds {
            let ttft_us = (ttft_seconds * 1_000_000.0).round_ties_even();
            if ttft_us.is_finite() && (0.0..u64::MAX as f64).contains(&ttft_us) {
                metadata.insert("recorded_ttft_us".into(), Value::from(ttft_us as u64));
            }
        }
        if let Some(model) = &request.model {
            metadata.insert("model".into(), Value::String(model.clone()));
        }
        let (hit_blocks, total_blocks) = prefix;
        if total_blocks > 0 {
            metadata.insert(
                "theoretical_prefix_cache_hit_blocks".into(),
                Value::from(hit_blocks),
            );
            metadata.insert(
                "theoretical_prefix_cache_total_blocks".into(),
                Value::from(total_blocks),
            );
        }
        if let Some(mark) = mark {
            timers.metadata += mark.elapsed();
        }
        let mark = timers.enabled.then(Instant::now);
        if !request.extra_headers.is_empty() {
            let wire = serde_json::to_vec(&request.extra_headers)?;
            let handle = store.intern_raw(Bytes::from(wire))?;
            metadata.insert("extra_headers_handle".into(), Value::from(handle.raw()));
        }
        if let Some(mark) = mark {
            timers.extra_headers += mark.elapsed();
        }

        drop(metadata_timer);
        let program_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
            crate::graph::recorded_trace::lower_stats::Phase::EmitProgram,
            timers.suppress_preparation_timing,
        );
        let output = format!("{}_out", request.node_id);
        let state_spec = ChannelSpec {
            channel_type: ChannelType::Text,
            reducer: ReducerName::Overwrite,
            // This lowering emits only static `Seg` prompt programs: no node's
            // prompt splices any channel, and successors reference predecessor
            // outputs only as count-gated readiness inputs. The per-node output
            // payload is therefore proven unread; the executor keeps readiness
            // accounting but retains no reply bytes for these channels.
            unused_output: true,
        };
        let mark = timers.enabled.then(Instant::now);
        let mut program = ProgramId::EMPTY;
        for handle in prompt {
            // Reuse the already-resolved step: the chain's prefix is shared with
            // every earlier node that carried the same message run, so only the
            // steps this node actually extends are derived here. The key carries
            // the prefix's `ProgramId`, whose layer bits make the memo
            // self-invalidating across a program-layer change, so no separate
            // layer guard is needed.
            if let Some(&cached) = program_steps.get(&(program, handle)) {
                program = cached;
                continue;
            }
            let tokens = store
                .required_node(handle)?
                .token_count()
                .unwrap_or_default() as u64;
            let next = programs.node(
                Some(program),
                &[PromptItem::Seg((store).view(handle)?)],
                tokens,
                0,
                store,
            )?;
            program_steps.insert((program, handle), next);
            program = next;
        }
        if let Some(mark) = mark {
            timers.program += mark.elapsed();
        }
        let llm_node = LlmNode {
            output: output.clone(),
            streaming: request.streaming,
            inputs,
            min_start_delay_us: is_start_root.then_some(warped_start * 1_000_000.0),
            max_tokens: Some(request.max_tokens.max(1)),
            program,
            request: request
                .model
                .clone()
                .map(|model| LlmRequestSpec::new(None, Some(model), None)),
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata,
        };
        drop(program_timer);
        Ok(EmittedNode {
            node_id: request.node_id.clone(),
            node: llm_node,
            state_key: output,
            state_spec,
            incoming_edges,
        })
    }
}

/// Structurally validate the graph assembled from the per-node output.
fn validate_recorded_graph(graph: &GraphRecord) -> Result<(), RecordedTraceError> {
    let errors = aiperf_core::model::graph::validate::validate(graph);
    if !errors.is_empty() {
        return Err(RecordedTraceError(format!(
            "recorded graph failed structural validation: {}",
            errors
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        )));
    }
    Ok(())
}

/// Ideal prefix-cache statistics, one `(hit_blocks, total_blocks)` pair per node
/// in node order.
///
/// Index-addressed rather than keyed by node id: the emission loop already walks
/// the nodes in order, so a node-id key would cost one `String` clone per node
/// plus a string hash per lookup for no benefit.
fn theoretical_prefix_cache(nodes: &[TrieNode]) -> Vec<(usize, usize)> {
    let mut order = (0..nodes.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        nodes[*left]
            .request
            .start_seconds
            .total_cmp(&nodes[*right].request.start_seconds)
            .then_with(|| {
                nodes[*left]
                    .admission_order
                    .cmp(&nodes[*right].admission_order)
            })
    });
    // `seen` accumulates every block hash across the whole trace (millions on the
    // largest traces); an integer-keyed FxHashSet avoids SipHash on the hot path.
    // The final size is known before the first insert — it is exactly the number
    // of recorded blocks — so reserve it. Growing from a 1024-entry seed to
    // millions rehashes the whole set a dozen times, and at that size every
    // rehash is a full sweep of a table far larger than cache.
    let total_blocks: usize = nodes.iter().map(|node| node.request.hash_ids.len()).sum();
    let mut seen = rustc_hash::FxHashSet::<BlockHash>::with_capacity_and_hasher(
        total_blocks,
        Default::default(),
    );
    let mut stats = vec![(0_usize, 0_usize); nodes.len()];
    for index in order {
        let request = &nodes[index].request;
        let hit = request
            .hash_ids
            .iter()
            .take_while(|hash| seen.contains(*hash))
            .count();
        stats[index] = (hit, request.hash_ids.len());
        seen.extend(request.hash_ids.iter().cloned());
    }
    stats
}

pub fn graph_plan(
    graph: GraphRecord,
    trace_id: String,
) -> aiperf_core::model::graph::model::GraphTracePlan {
    aiperf_core::model::graph::model::GraphTracePlan {
        graph,
        trace: aiperf_core::model::graph::model::TraceRecord {
            id: trace_id,
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    }
}

#[cfg(test)]
mod windowed_tests {
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Arc;

    use serde_json::Value;

    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::segment_store::{LayeredSegmentStore, SegmentStore};

    use super::*;
    use crate::graph::recorded_trace::BlockHash;
    use crate::graph::recorded_trace::content::RecordedContentSynthesizer;

    /// Deterministic content for testing: each block hash maps to
    /// `token = (hash + 1) * 10`, repeated `block_size` times.
    struct FixedContent;

    impl RecordedContentSynthesizer for FixedContent {
        fn block_tokens(
            &mut self,
            hashes: &[BlockHash],
            block_size: usize,
            _trace_scope: Option<&str>,
        ) -> Result<Vec<u32>, RecordedTraceError> {
            let mut output = Vec::new();
            for hash in hashes {
                let token = ((hash + 1) * 10) as u32;
                output.extend(std::iter::repeat_n(token, block_size));
            }
            Ok(output)
        }

        fn tail_tokens(&self, count: usize, _seed: &str) -> Vec<u32> {
            vec![777; count]
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError> {
            Ok(tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","))
        }
    }

    /// Fork counter observes scheduling decisions independently of output bytes.
    struct CountingContent(Arc<std::sync::atomic::AtomicUsize>);

    impl RecordedContentSynthesizer for CountingContent {
        fn block_tokens(
            &mut self,
            hashes: &[BlockHash],
            block_size: usize,
            trace_scope: Option<&str>,
        ) -> Result<Vec<u32>, RecordedTraceError> {
            FixedContent.block_tokens(hashes, block_size, trace_scope)
        }

        fn tail_tokens(&self, count: usize, seed: &str) -> Vec<u32> {
            FixedContent.tail_tokens(count, seed)
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError> {
            FixedContent.decode(tokens)
        }

        fn fork_for_thread(&self) -> Option<Box<dyn RecordedContentSynthesizer + Send + '_>> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Some(Box::new(Self(Arc::clone(&self.0))))
        }
    }

    #[test]
    fn bounded_content_gate_counts_forks_at_the_units_boundary() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let jobs: Vec<usize> = (0..20).collect();
        for width in [1_usize, 3, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .build()
                .unwrap();
            for units in [0, width - 1, width, width + 1] {
                let forks = Arc::new(AtomicUsize::new(0));
                let mut content = CountingContent(Arc::clone(&forks));
                let result = run_parallel_in_pool(
                    &jobs,
                    units,
                    &mut content,
                    |synth, &job| synth.tail_tokens(job, "test"),
                    Some(&pool),
                    false,
                )
                .unwrap();
                let expected_forks = if width == 1 || units < width {
                    0
                } else {
                    jobs.len().div_ceil(jobs.len().div_ceil(width))
                };
                assert_eq!(forks.load(Ordering::SeqCst), expected_forks);
                assert_eq!(
                    result,
                    jobs.iter().map(|&job| vec![777; job]).collect::<Vec<_>>()
                );
            }
            // Empty and single-job passes must not fork even above the bar.
            for jobs in [&[][..], &[7_usize][..]] {
                let forks = Arc::new(AtomicUsize::new(0));
                let mut content = CountingContent(Arc::clone(&forks));
                let result = run_parallel_in_pool(
                    jobs,
                    usize::MAX,
                    &mut content,
                    |_, &job| job,
                    Some(&pool),
                    false,
                )
                .unwrap();
                assert_eq!(result, jobs);
                assert_eq!(forks.load(Ordering::SeqCst), 0);
            }
        }
    }

    #[test]
    fn prompt_blocks_floor_token_ranges_to_block_equivalents() {
        let groups = [
            messages::DistinctGroup {
                role: messages::Role::User,
                node_index: 0,
                start: 0,
                end: 63,
                kind: messages::GroupKind::Tokens,
            },
            messages::DistinctGroup {
                role: messages::Role::User,
                node_index: 1,
                start: 63,
                end: 66,
                kind: messages::GroupKind::Tokens,
            },
            messages::DistinctGroup {
                role: messages::Role::User,
                node_index: 2,
                start: 0,
                end: 2,
                kind: messages::GroupKind::Blocks,
            },
        ];
        assert_eq!(prompt_blocks(&groups, 4), 17);
    }

    #[test]
    fn response_work_counts_blocks_and_includes_tiny_prompts() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let jobs = [0_usize, 1, 2, 3];
        let ordinary = SeedPrompt::Override(Vec::new());
        let tiny = SeedPrompt::Tiny {
            count: 15,
            seed: "tiny".into(),
        };
        // Full blocks count, not one-token responses: four one-token responses
        // do not pass a four-worker bar; a tiny prompt can complete a block.
        for (output, seed, expected_units, expected_forks) in [
            (1, &ordinary, 0, 0),
            (15, &ordinary, 0, 0),
            (16, &ordinary, 4, 4),
            (1, &tiny, 4, 4),
        ] {
            let units = jobs
                .iter()
                .map(|_| node_synthesis_blocks(output, seed, 16))
                .sum();
            assert_eq!(units, expected_units);
            let forks = Arc::new(AtomicUsize::new(0));
            let mut content = CountingContent(Arc::clone(&forks));
            let result = run_parallel_in_pool(
                &jobs,
                units,
                &mut content,
                |_, &job| job,
                Some(&pool),
                false,
            )
            .unwrap();
            assert_eq!(result, jobs);
            assert_eq!(forks.load(Ordering::SeqCst), expected_forks);
        }
        assert_eq!(
            node_synthesis_blocks(usize::MAX, &tiny, 16),
            usize::MAX / 16
        );
    }

    #[test]
    fn force_content_fanout_restores_small_pass_forks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::force_content_fanout_restores_small_pass_forks"
            ),
            &[
                (WEKA_FORCE_CONTENT_FANOUT_ENV, Some("")),
                (WEKA_SERIAL_CONTENT_ENV, None),
            ],
        ) {
            return;
        }
        assert!(weka_force_content_fanout_requested());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for jobs in [&[0_usize, 1, 2, 3][..], &[7_usize][..]] {
            let forks = Arc::new(AtomicUsize::new(0));
            let mut content = CountingContent(Arc::clone(&forks));
            let result = run_parallel_in_pool(
                jobs,
                0,
                &mut content,
                |_, &job| job,
                Some(&pool),
                weka_force_content_fanout_requested(),
            )
            .unwrap();
            assert_eq!(result, jobs);
            assert_eq!(forks.load(Ordering::SeqCst), jobs.len());
        }
    }

    #[test]
    fn serial_content_switch_takes_precedence_over_forced_fanout() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::serial_content_switch_takes_precedence_over_forced_fanout"
            ),
            &[
                (WEKA_FORCE_CONTENT_FANOUT_ENV, Some("1")),
                (WEKA_SERIAL_CONTENT_ENV, Some("1")),
            ],
        ) {
            return;
        }
        assert!(weka_force_content_fanout_requested());
        let forks = Arc::new(AtomicUsize::new(0));
        let mut content = CountingContent(Arc::clone(&forks));
        assert!(
            prepare_node_content(&[], 16, None, "test", &mut content)
                .unwrap()
                .is_none()
        );
        assert_eq!(forks.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn existing_rayon_callers_keep_fanout_below_the_units_bar() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            let forks = Arc::new(AtomicUsize::new(0));
            let mut content = CountingContent(Arc::clone(&forks));
            let jobs: Vec<usize> = (0..8).collect();
            let result = run_parallel(&jobs, 0, &mut content, |_, &job| job).unwrap();
            assert_eq!(result, jobs);
            assert_eq!(forks.load(Ordering::SeqCst), 4);
        });
    }

    /// The production chunking rule, restated independently so the expected
    /// fork count is derived in the test rather than read back from the code
    /// under test.
    fn expected_chunks(jobs: usize, threads: usize) -> usize {
        let threads = threads.max(1);
        let chunk = jobs.div_ceil(threads).max(1);
        jobs.div_ceil(chunk)
    }

    /// Drive the production emission entry — `emit_node_inputs`, the seam the
    /// generated-agent source calls after it has built its requests — over `n`
    /// independent single-block nodes, and return the number of
    /// `fork_for_thread` calls its content pre-pass made plus the emitted graph.
    ///
    /// Each node carries one distinct prompt block and `output_tokens` response
    /// tokens, so the production code derives the prompt units (`n` one-block
    /// messages) and the response units (`n * output_tokens / block_size`) from
    /// the real requests instead of a test-supplied count.
    fn emit_through_production_seam(
        n: usize,
        block_size: usize,
        output_tokens: usize,
    ) -> (usize, GraphRecord) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let requests = (0..n)
            .map(|index| {
                node(
                    &format!("node_{index}"),
                    index,
                    0.0,
                    1.0,
                    &[1000 + index as i64],
                    block_size,
                    output_tokens,
                )
            })
            .map(|node| node.request)
            .collect::<Vec<RecordedRequest>>();
        // One message per node: a single block that starts a user message.
        let tags = (0..n)
            .map(|_| vec![BlockTag::from_authored("user", true)])
            .collect::<Vec<_>>();
        let prefix_cache = requests
            .iter()
            .map(|request| (request.node_id.clone(), (0_usize, 0_usize)))
            .collect::<HashMap<String, (usize, usize)>>();
        let emissions = requests
            .iter()
            .zip(&tags)
            .map(|(request, tags)| NodeEmissionInput {
                request,
                warped_start: 0.0,
                prompt: PromptInput::BlockTags(tags.as_slice()),
                // Every node is an independent root, exactly as the
                // generated-agent source emits a dependency-free node: one
                // START edge, so the graph validator can reach it.
                incoming_edges: vec![StaticEdge {
                    source: aiperf_core::model::graph::model::START_NODE_ID.to_string(),
                    target: request.node_id.clone(),
                    delay_after_predecessor_us: None,
                    min_start_delay_us: Some(0.0),
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                }],
            })
            .collect::<Vec<NodeEmissionInput<'_>>>();
        let forks = Arc::new(AtomicUsize::new(0));
        let mut content = CountingContent(Arc::clone(&forks));
        let mut store = LayeredSegmentBuilder::new();
        let graph = emit_node_inputs(
            emissions,
            block_size,
            None,
            "test",
            &mut content,
            &mut store,
            &prefix_cache,
            false,
        )
        .expect("the production emitter lowers the synthetic graph");
        (forks.load(Ordering::SeqCst), graph)
    }

    /// The production emitter must derive the prompt and
    /// response synthesis units from the real requests, select the bounded pool
    /// only for a serial caller, and forward the force switch into the gate.
    ///
    /// The boundary tests above call the selected-pool helper directly, and the
    /// real-corpus digest is byte-identical on either scheduling path, so
    /// neither observes this wiring. This test counts the `fork_for_thread`
    /// calls `emit_node_inputs` itself makes.
    #[test]
    fn production_emitter_gates_on_computed_units_and_selected_pool() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::production_emitter_gates_on_computed_units_and_selected_pool"
            ),
            &[
                (WEKA_FORCE_CONTENT_FANOUT_ENV, None),
                (WEKA_SERIAL_CONTENT_ENV, None),
            ],
        ) {
            return;
        }
        const BLOCK: usize = 16;
        // Sub-block response: zero full blocks but fifteen tokens, so a units
        // formula that counted tokens instead of blocks would cross the gate.
        const SUB_BLOCK_OUTPUT: usize = 15;

        // A serial caller is the only shape that reaches the bounded pool.
        assert!(
            rayon::current_thread_index().is_none(),
            "the serial-caller control must run outside a rayon worker"
        );
        match content_pool() {
            Some(pool) => {
                let width = pool.current_num_threads();
                assert!(width >= 2, "the content pool is only built at width >= 2");

                // Small units: two one-block prompts and two sub-block
                // responses. The response pass must inline even though two jobs
                // exceed one chunk; the prompt pass inlines while 2 < width.
                let (small_forks, small_graph) =
                    emit_through_production_seam(2, BLOCK, SUB_BLOCK_OUTPUT);
                assert_eq!(small_graph.nodes.len(), 2);
                let prompt_forks = usize::from(2 >= width) * expected_chunks(2, width);
                assert_eq!(
                    small_forks,
                    1 + prompt_forks,
                    "a serial caller on a {width}-worker pool must inline the small \
                     prompt and response passes (one fork is the capability probe)"
                );

                // Large units: one full response block and one prompt block per
                // node clear the per-worker bar, so both passes fan out.
                let large_nodes = width + 1;
                let (large_forks, large_graph) =
                    emit_through_production_seam(large_nodes, BLOCK, BLOCK);
                assert_eq!(large_graph.nodes.len(), large_nodes);
                let chunks = expected_chunks(large_nodes, width);
                assert!(chunks > 1, "the large control must exceed one chunk");
                assert_eq!(
                    large_forks,
                    1 + 2 * chunks,
                    "a serial caller on a {width}-worker pool must fork both large passes"
                );
            }
            None => {
                // One CPU or a rayon pin of one: no bounded pool exists, so the
                // production path keeps the pre-existing fan-out and the
                // small-pass gate is unreachable. Assert that fallback rather
                // than passing vacuously.
                let threads = rayon::current_num_threads().max(1);
                let (forks, graph) = emit_through_production_seam(2, BLOCK, SUB_BLOCK_OUTPUT);
                assert_eq!(graph.nodes.len(), 2);
                assert_eq!(
                    forks,
                    1 + 2 * expected_chunks(2, threads),
                    "without a bounded pool the production path must retain fan-out"
                );
            }
        }

        // A caller already on a rayon worker keeps its own pool, so the
        // small-pass gate must not apply even though the units are below the
        // bar. A four-worker test pool makes the expectation host-independent.
        let worker_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("test pool builds");
        let worker_forks = worker_pool.install(|| {
            let (forks, graph) = emit_through_production_seam(2, BLOCK, SUB_BLOCK_OUTPUT);
            assert_eq!(graph.nodes.len(), 2);
            forks
        });
        assert_eq!(
            worker_forks,
            1 + 2 * expected_chunks(2, 4),
            "a rayon-worker caller must keep fan-out on its own pool"
        );
    }

    /// The force switch must reach the gate through the
    /// production emitter, so a small pass that inlines by default fans out
    /// when it is set.
    #[test]
    fn production_emitter_force_switch_inverts_the_small_pass_gate() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::production_emitter_force_switch_inverts_the_small_pass_gate"
            ),
            &[
                (WEKA_FORCE_CONTENT_FANOUT_ENV, Some("")),
                (WEKA_SERIAL_CONTENT_ENV, None),
            ],
        ) {
            return;
        }
        assert!(weka_force_content_fanout_requested());
        const BLOCK: usize = 16;
        const SUB_BLOCK_OUTPUT: usize = 15;
        match content_pool() {
            Some(pool) => {
                let width = pool.current_num_threads();
                let (forks, graph) = emit_through_production_seam(2, BLOCK, SUB_BLOCK_OUTPUT);
                assert_eq!(graph.nodes.len(), 2);
                let chunks = expected_chunks(2, width);
                assert_eq!(
                    forks,
                    1 + 2 * chunks,
                    "the force switch must restore both small-pass fan-outs on a \
                     {width}-worker pool"
                );
                let gated = 1 + usize::from(2 >= width) * chunks;
                assert_ne!(
                    forks, gated,
                    "the forced and gated counts must differ or this control cannot \
                     observe the switch"
                );
            }
            None => {
                // No bounded pool: the gate is unreachable, so the switch is
                // inert by construction. Assert the retained fan-out instead of
                // passing vacuously.
                let threads = rayon::current_num_threads().max(1);
                let (forks, graph) = emit_through_production_seam(2, BLOCK, SUB_BLOCK_OUTPUT);
                assert_eq!(graph.nodes.len(), 2);
                assert_eq!(
                    forks,
                    1 + 2 * expected_chunks(2, threads),
                    "the switch cannot widen a pool that does not exist"
                );
            }
        }
    }

    fn node(
        id: &str,
        order: usize,
        start: f64,
        duration: f64,
        hashes: &[i64],
        input: usize,
        output: usize,
    ) -> TrieNode {
        TrieNode {
            admission_order: order,
            request: RecordedRequest {
                node_id: id.into(),
                chain_id: "chain".into(),
                turn_index: order,
                order,
                hash_ids: hashes.iter().copied().map(i128::from).collect(),
                input_tokens: input,
                output_tokens: output,
                start_seconds: start,
                duration_seconds: duration,
                model: None,
                streaming: false,
                ttft_seconds: None,
                causal_parent_id: None,
                async_ancestors: HashSet::new(),
                max_tokens: output.max(1),
                extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                adapter_metadata: BTreeMap::new(),
                explicit_tags: None,
                block_lens: None,
            },
            content_parent: None,
            causal_content_candidates: Vec::new(),
            causal_parent_from_content: false,
            warped_start: start,
            rank: 0,
        }
    }

    /// Build a [`GraphRecord`] from pre-built [`TrieNode`]s via the single-pass path,
    /// using a fresh [`LayeredSegmentBuilder`] and [`FixedContent`].
    fn lower_single_pass(nodes: Vec<TrieNode>, block_size: usize) -> GraphRecord {
        lower_single_pass_with(nodes, block_size, true)
    }

    /// Single-pass lowering with an explicit prefix-cache-block switch.
    fn lower_single_pass_with(
        nodes: Vec<TrieNode>,
        block_size: usize,
        emit_prefix_cache_blocks: bool,
    ) -> GraphRecord {
        let requests: Vec<RecordedRequest> = nodes.into_iter().map(|node| node.request).collect();
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        lower_recorded_graph(RecordedGraphLowering {
            requests,
            block_size,
            idle_gap_cap_seconds: None,
            idle_warp_mode: timing::IdleWarpMode::BusyPeriod,
            hash_scope: None,
            tail_scope: "test",
            content: &mut content,
            store: &mut store,
            content_parent_min_match_blocks: None,
            fork_parent_message_layout: false,
            emit_prefix_cache_blocks,
            suppress_preparation_timing: false,
        })
        .unwrap()
    }

    /// Delegates to a corpus synthesizer but refuses to fork, so the lowering
    /// takes the serial path over byte-identical content.
    struct SerialCorpus<'a>(crate::graph::recorded_trace::content::CorpusContentSynthesizer<'a>);

    impl RecordedContentSynthesizer for SerialCorpus<'_> {
        fn block_tokens(
            &mut self,
            hashes: &[BlockHash],
            block_size: usize,
            trace_scope: Option<&str>,
        ) -> Result<Vec<u32>, RecordedTraceError> {
            self.0.block_tokens(hashes, block_size, trace_scope)
        }

        fn tail_tokens(&self, count: usize, seed: &str) -> Vec<u32> {
            self.0.tail_tokens(count, seed)
        }

        fn decode(&self, tokens: &[u32]) -> Result<String, RecordedTraceError> {
            self.0.decode(tokens)
        }

        fn message_override(
            &mut self,
            node_id: &str,
        ) -> Option<Vec<crate::graph::recorded_trace::content::OverrideMessage>> {
            self.0.message_override(node_id)
        }
    }

    /// Canonical digest of every compiled prompt `Seg` body, in node-id order.
    fn graph_content_digest(graph: &GraphRecord, store: &dyn SegmentStore) -> String {
        let mut hasher = blake3::Hasher::new();
        for (node_id, node) in graph.nodes.iter() {
            hasher.update(node_id.as_bytes());
            if let ExecutableGraphNode::Llm(node) = node {
                let mut current = Some(node.program);
                let mut chain = Vec::new();
                while let Some(id) = current {
                    chain.push(id);
                    current = graph.programs.node(id).expect("compiled program").prefix;
                }
                for item in chain
                    .into_iter()
                    .rev()
                    .flat_map(|id| graph.programs.own_items(id).expect("compiled items"))
                {
                    if let PromptItem::Seg(view) = item {
                        let wire = view.bytes(store).expect("seg bytes");
                        hasher.update(&(wire.len() as u64).to_le_bytes());
                        hasher.update(wire);
                    }
                }
            }
        }
        hasher.finalize().to_hex().to_string()
    }

    fn assert_recorded_prompt_lengths(
        graph: &GraphRecord,
        store: &dyn SegmentStore,
        requests: &[RecordedRequest],
    ) {
        for request in requests {
            let node = graph.nodes[&request.node_id].as_llm().unwrap();
            let mut current = Some(node.program);
            let mut chain = Vec::new();
            while let Some(id) = current {
                chain.push(id);
                current = graph.programs.node(id).expect("compiled program").prefix;
            }
            let mut count = 0;
            for item in chain
                .into_iter()
                .rev()
                .flat_map(|id| graph.programs.own_items(id).expect("compiled items"))
            {
                if let PromptItem::Seg(view) = item {
                    let handle = store
                        .handles()
                        .find(|handle| {
                            store.node(*handle).and_then(|node| node.bytes) == Some(*view)
                        })
                        .expect("stored prompt message");
                    count += store
                        .required_node(handle)
                        .unwrap()
                        .token_count()
                        .expect("prompt message token count");
                }
            }
            assert_eq!(
                count, request.input_tokens,
                "node {:?} must emit exactly its recorded input length",
                request.node_id
            );
        }
    }

    #[test]
    fn parallel_content_prepass_matches_serial_lowering() {
        // The parallel path is what this test is for. `AIPERF_WEKA_SERIAL_CONTENT`
        // is presence-only, so an inherited value would make every assertion
        // below vacuous.
        assert!(
            !weka_serial_content_requested(),
            "this test asserts the parallel content pre-pass; unset AIPERF_WEKA_SERIAL_CONTENT"
        );
        // Shared prefixes, hash-derived partial tails and truncated hash lists
        // exercise token-position assembly as well as distinct-message dedup.
        let nodes = (0..12)
            .map(|index| {
                let mut hashes = (0..=index as i64)
                    .chain([index as i64 % 3])
                    .collect::<Vec<_>>();
                if index % 4 == 3 {
                    hashes.pop();
                }
                node(
                    &format!("turn_{index}"),
                    index,
                    index as f64,
                    1.0,
                    &hashes,
                    (index + 1) * 16 - index % 5,
                    16,
                )
            })
            .collect::<Vec<_>>();
        let requests: Vec<RecordedRequest> = nodes.into_iter().map(|node| node.request).collect();

        let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
        let shared = crate::graph::recorded_trace::content::CorpusShared::new(
            &tokenizer,
            crate::graph::recorded_trace::PromptCorpus::Coding,
            1234,
        )
        .unwrap();
        assert!(
            shared.synthesizer().fork_for_thread().is_some(),
            "the corpus synthesizer must be forkable or the parallel path is skipped"
        );

        let mut serial_content = SerialCorpus(shared.synthesizer());
        let mut serial_store = LayeredSegmentBuilder::new();
        let serial_graph = lower_recorded_graph(RecordedGraphLowering {
            requests: requests.clone(),
            block_size: 16,
            idle_gap_cap_seconds: None,
            idle_warp_mode: timing::IdleWarpMode::BusyPeriod,
            hash_scope: None,
            tail_scope: "test",
            content: &mut serial_content,
            store: &mut serial_store,
            content_parent_min_match_blocks: None,
            fork_parent_message_layout: false,
            suppress_preparation_timing: false,
            emit_prefix_cache_blocks: true,
        })
        .unwrap();
        let serial_frozen = serial_store.freeze().unwrap();
        assert_recorded_prompt_lengths(&serial_graph, &serial_frozen, &requests);
        let reference = graph_content_digest(&serial_graph, &serial_frozen);

        // The plain-caller leg exercises bounded-pool scheduling; installed
        // pools cover the unchanged concurrent WEKA/AIPerf caller topology.
        // All paths must preserve the real corpus bytes, not just scheduling.
        for width in [None, Some(1_usize), Some(3), Some(16)] {
            let lower = || {
                let mut content = shared.synthesizer();
                let mut store = LayeredSegmentBuilder::new();
                let graph = lower_recorded_graph(RecordedGraphLowering {
                    requests: requests.clone(),
                    block_size: 16,
                    idle_gap_cap_seconds: None,
                    idle_warp_mode: timing::IdleWarpMode::BusyPeriod,
                    hash_scope: None,
                    tail_scope: "test",
                    content: &mut content,
                    store: &mut store,
                    content_parent_min_match_blocks: None,
                    fork_parent_message_layout: false,
                    suppress_preparation_timing: false,
                    emit_prefix_cache_blocks: true,
                })
                .unwrap();
                let frozen = store.freeze().unwrap();
                assert_recorded_prompt_lengths(&graph, &frozen, &requests);
                (graph_content_digest(&graph, &frozen), frozen.len())
            };
            let (digest, bodies) = match width {
                Some(width) => rayon::ThreadPoolBuilder::new()
                    .num_threads(width)
                    .build()
                    .expect("test pool builds")
                    .install(lower),
                None => lower(),
            };
            assert!(bodies > 0, "width {width:?} interned no segments");
            assert_eq!(
                digest, reference,
                "content pre-pass at width {width:?} must emit byte-identical \
                 prompt bodies to the serial path"
            );
        }
    }

    /// The dedicated pool's width resolves as the host CPU count capped by both
    /// the bound and the environment-resolved shared width.
    #[test]
    fn content_pool_width_caps_and_falls_back() {
        use crate::dataset::rayon_width::RayonSharedWidth;
        // Host default: capped by the bound, never zero.
        assert_eq!(
            content_pool_width(128, RayonSharedWidth::HostDefault),
            Some(16)
        );
        assert_eq!(
            content_pool_width(4, RayonSharedWidth::HostDefault),
            Some(4)
        );
        // An operator pin narrows, and only narrows.
        assert_eq!(
            content_pool_width(128, RayonSharedWidth::Pinned(8)),
            Some(8)
        );
        assert_eq!(
            content_pool_width(128, RayonSharedWidth::Pinned(64)),
            Some(16)
        );
        assert_eq!(content_pool_width(4, RayonSharedWidth::Pinned(64)), Some(4));
        // One worker is not a pool: fall back to the caller's pool.
        assert_eq!(content_pool_width(1, RayonSharedWidth::HostDefault), None);
        assert_eq!(content_pool_width(128, RayonSharedWidth::Pinned(1)), None);
        assert_eq!(content_pool_width(0, RayonSharedWidth::HostDefault), None);
    }
    /// `window_size`.  Returns `(graph, store)` — the store so tests can compare
    /// layering and materialized bodies.
    fn lower_windowed(
        nodes: Vec<TrieNode>,
        block_size: usize,
        window_size: usize,
    ) -> (GraphRecord, LayeredSegmentStore) {
        let requests: Vec<RecordedRequest> = nodes.into_iter().map(|node| node.request).collect();
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let graph = lower_recorded_graph_windowed(
            RecordedGraphLowering {
                requests,
                block_size,
                idle_gap_cap_seconds: None,
                idle_warp_mode: timing::IdleWarpMode::BusyPeriod,
                hash_scope: None,
                tail_scope: "test",
                content: &mut content,
                store: &mut store,
                content_parent_min_match_blocks: None,
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
            window_size,
        )
        .unwrap();
        let frozen = store.freeze().unwrap();
        (graph, frozen)
    }

    /// Compare topology and semantic prefix extensions independently of archive layout.
    /// Compiled view lengths remain part of identity; placement coordinates do not.
    fn normalize_graph_json(graph: &GraphRecord) -> Value {
        let mut json = serde_json::to_value(graph).unwrap();
        let roots = graph
            .nodes
            .values()
            .filter_map(ExecutableGraphNode::as_llm)
            .map(|node| node.program)
            .collect::<Vec<_>>();
        let (arena, mapping) = graph.programs.closure(&roots).unwrap();
        let canonical = arena
            .ids()
            .enumerate()
            .map(|(index, id)| (id, index + 1))
            .collect::<HashMap<_, _>>();
        let mut extensions = Vec::new();
        for id in arena.ids() {
            let node = arena.node(id).unwrap();
            let items = arena
                .own_items(id)
                .unwrap()
                .iter()
                .map(|item| {
                    let PromptItem::Seg(view) = item else {
                        panic!("recorded lowering must compile message views");
                    };
                    let mut view = serde_json::to_value(view).unwrap();
                    let object = view.as_object_mut().unwrap();
                    object.remove("chunk");
                    object.remove("off");
                    object.remove("offset");
                    view
                })
                .collect::<Vec<_>>();
            extensions.push(serde_json::json!({"prefix":node.prefix.map(|prefix| canonical[&prefix]),"items":items,"counts":node.counts}));
        }
        json["programs"] = serde_json::json!(extensions);
        for (name, node) in graph.nodes.iter() {
            if let Some(node) = node.as_llm() {
                let mapped = mapping[&node.program];
                json["nodes"][name]["program"] =
                    serde_json::json!(canonical.get(&mapped).copied().unwrap_or(0));
            }
        }
        // Strip handle-bearing metadata, retaining program structure.
        // ExecutableGraphNode serializes with `#[serde(tag = "kind")]`
        // so Llm nodes are `{"kind": "llm", ...}`.
        if let Value::Object(ref mut nodes_map) = json["nodes"] {
            for (_id, node) in nodes_map.iter_mut() {
                if node["kind"] == "llm" {
                    // The handle is a raw registry id, so it tracks archive
                    // layout rather than graph semantics and must not reach the
                    // comparison.
                    if let Value::Object(ref mut meta) = node["metadata"] {
                        meta.remove("extra_headers_handle");
                    }
                }
            }
        }
        // Sort edges by (source, target) for deterministic comparison.
        if let Value::Array(ref mut edges) = json["edges"] {
            let mut edge_list: Vec<Value> = std::mem::take(edges);
            edge_list.sort_by(|a, b| {
                let a_src = a["source"].as_str().unwrap_or("");
                let b_src = b["source"].as_str().unwrap_or("");
                a_src.cmp(b_src).then_with(|| {
                    let a_tgt = a["target"].as_str().unwrap_or("");
                    let b_tgt = b["target"].as_str().unwrap_or("");
                    a_tgt.cmp(b_tgt)
                })
            });
            *edges = edge_list;
        }
        json
    }

    #[test]
    fn recorded_chain_retains_linear_shared_prompt_items() {
        for turns in [16, 64, 128] {
            let nodes = (0..turns)
                .map(|index| {
                    let hashes = (0..=index as i64).collect::<Vec<_>>();
                    node(
                        &format!("turn_{index}"),
                        index,
                        index as f64,
                        1.0,
                        &hashes,
                        (index + 1) * 16,
                        16,
                    )
                })
                .collect::<Vec<_>>();
            let graph = lower_single_pass(nodes, 16);
            let items = graph.programs.item_count();
            assert_eq!(items, turns);
            for index in 1..turns {
                let previous = graph.nodes[&format!("turn_{}", index - 1)]
                    .as_llm()
                    .unwrap()
                    .program;
                let current = graph.nodes[&format!("turn_{index}")]
                    .as_llm()
                    .unwrap()
                    .program;
                assert_eq!(graph.programs.node(current).unwrap().prefix, Some(previous));
                assert_eq!(graph.programs.own_items(current).unwrap().len(), 1);
            }
        }
    }

    #[test]
    fn prefix_cache_blocks_are_stamped_only_when_requested() {
        let nodes = || {
            (0..3)
                .map(|index| {
                    let hashes = (0..=index as i64).collect::<Vec<_>>();
                    node(
                        &format!("turn_{index}"),
                        index,
                        index as f64,
                        1.0,
                        &hashes,
                        16,
                        16,
                    )
                })
                .collect::<Vec<_>>()
        };
        let stamped = lower_single_pass_with(nodes(), 16, true);
        let skipped = lower_single_pass_with(nodes(), 16, false);
        for (id, node) in stamped.nodes.iter() {
            let llm = node.as_llm().unwrap();
            assert!(
                llm.metadata
                    .contains_key("theoretical_prefix_cache_hit_blocks"),
                "{id} carries the hit-block total"
            );
            assert!(
                llm.metadata
                    .contains_key("theoretical_prefix_cache_total_blocks"),
                "{id} carries the total-block count"
            );
        }
        for (id, node) in skipped.nodes.iter() {
            let llm = node.as_llm().unwrap();
            assert!(
                !llm.metadata
                    .contains_key("theoretical_prefix_cache_hit_blocks"),
                "{id} must not carry the skipped hit-block total"
            );
            assert!(
                !llm.metadata
                    .contains_key("theoretical_prefix_cache_total_blocks"),
                "{id} must not carry the skipped total-block count"
            );
        }
        // The switch removes only the two counters: everything else the graph
        // emits is identical.
        let strip = |graph: &GraphRecord| {
            let mut json = normalize_graph_json(graph);
            if let Value::Object(nodes_map) = &mut json["nodes"] {
                for node in nodes_map.values_mut() {
                    if let Value::Object(meta) = &mut node["metadata"] {
                        meta.remove("theoretical_prefix_cache_hit_blocks");
                        meta.remove("theoretical_prefix_cache_total_blocks");
                    }
                }
            }
            json
        };
        assert_eq!(strip(&stamped), strip(&skipped));
    }

    #[test]
    fn recorded_lowering_marks_every_output_channel_provably_unread() {
        let nodes = (0..4)
            .map(|index| {
                let hashes = (0..=index as i64).collect::<Vec<_>>();
                node(
                    &format!("turn_{index}"),
                    index,
                    index as f64,
                    1.0,
                    &hashes,
                    (index + 1) * 16,
                    16,
                )
            })
            .collect::<Vec<_>>();
        let graph = lower_single_pass(nodes, 16);

        // Every declared channel is a unique per-node output whose payload no
        // consumer reads; the marker must cover the whole state set.
        assert_eq!(graph.state.len(), 4);
        for (channel, spec) in graph.state.iter() {
            assert!(
                spec.unused_output,
                "channel {channel:?} must be marked unused_output"
            );
            assert_eq!(spec.reducer, ReducerName::Overwrite);
        }
        // The soundness invariant behind the marker: no compiled prompt program
        // references any channel (no Splice/Patched items anywhere in the
        // arena). If this lowering ever emits a channel-consuming item, this
        // assertion fails before the marker can elide a consumed payload.
        for id in graph.programs.ids() {
            for item in graph.programs.own_items(id).unwrap() {
                assert!(
                    !matches!(item, PromptItem::Splice(_) | PromptItem::Patched { .. }),
                    "recorded lowering must never emit channel-consuming items"
                );
            }
        }
        // Readiness wiring is retained: each continuation still declares its
        // count-gated input on the predecessor's output channel.
        for index in 1..4 {
            let node = graph.nodes[&format!("turn_{index}")].as_llm().unwrap();
            assert_eq!(
                node.inputs[0].channel,
                format!("turn_{}_out", index - 1),
                "successor keeps its arrival-gated input on the predecessor output"
            );
        }
    }

    #[test]
    fn two_window_recorded_graph_matches_single_pass() {
        // 8 nodes: three chains with prefix-sharing, one deep standalone.
        //   root:    [hash 0] (chain ancestor; child inherits)
        //   child:   [hash 0, hash 1] (inherits root's block, adds new)
        //   leaf:    [hash 0, hash 1, hash 2] (inherits child, adds new)
        //   fresh:   [hash 9, hash 10] (independent root)
        //   fresh_c: [hash 9, hash 10, hash 11] (inherits fresh, adds new)
        //   deep:    [hash 20..28] (9 blocks, standalone root)
        //   deep_c:  [hash 20..30] (11 blocks, inherits deep)
        //   last:    [hash 40, hash 41] (standalone short)
        let nodes = vec![
            node("root", 0, 0.0, 1.0, &[0], 16, 8),
            node("child", 1, 1.0, 1.0, &[0, 1], 32, 4),
            node("leaf", 2, 2.0, 1.0, &[0, 1, 2], 48, 2),
            node("fresh", 3, 3.0, 1.0, &[9, 10], 32, 4),
            node("fresh_c", 4, 4.0, 1.0, &[9, 10, 11], 48, 2),
            node(
                "deep",
                5,
                5.0,
                1.0,
                &[20, 21, 22, 23, 24, 25, 26, 27, 28],
                144,
                4,
            ),
            node(
                "deep_c",
                6,
                6.0,
                1.0,
                &[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
                176,
                4,
            ),
            node("last", 7, 7.0, 1.0, &[40, 41], 32, 8),
        ];
        let block_size = 16;

        let ref_graph = lower_single_pass(nodes.clone(), block_size);
        let (win_graph, win_store) = lower_windowed(nodes, block_size, 4);

        let ref_json = normalize_graph_json(&ref_graph);
        let win_json = normalize_graph_json(&win_graph);

        assert_eq!(
            ref_json, win_json,
            "two-window graph differs from single-pass"
        );

        // ── Verify layering ──
        // 2 windows of 4 nodes each → at least 2 layers.
        assert_eq!(
            win_store.snapshot_layout().next_layer as usize,
            2,
            "expected 2 layers (8 nodes in 2 windows of 4)"
        );
    }

    /// Window sizes 1, 2, and 3: verify the windowed graph is byte-identical to
    /// single-pass regardless of how the 5 nodes are split.
    #[test]
    fn window_size_variants_all_match_single_pass() {
        let nodes = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8),
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4),
            node("c", 2, 2.0, 1.0, &[0, 1, 2], 48, 2),
            node("d", 3, 3.0, 1.0, &[9, 10], 32, 4),
            node("e", 4, 4.0, 1.0, &[9, 10, 11], 48, 2),
        ];
        let block_size = 16;

        let ref_graph = lower_single_pass(nodes.clone(), block_size);
        let ref_json = normalize_graph_json(&ref_graph);

        for win_size in [1usize, 2, 3] {
            let (win_graph, _store) = lower_windowed(nodes.clone(), block_size, win_size);
            let win_json = normalize_graph_json(&win_graph);
            assert_eq!(
                ref_json, win_json,
                "windowed graph (window_size={win_size}) differs from single-pass"
            );
        }
    }

    // ── Shadow replay monotonic invariants ──

    /// Verify that content_parent values for window-0 nodes are unchanged when
    /// window-1 nodes are added to the accumulated set. Content parent trie is
    /// monotonic: adding new nodes after existing ones never changes prior nodes'
    /// content_parent assignments (the tree only grows leaves, never restructures
    /// ancestors).
    #[test]
    fn content_parents_unchanged_across_windows() {
        // Window 0: root[0], child[0,1] — parent established
        // Window 1: branch[0,5] — a fresh branch off hash[0] that must NOT
        //           change child's content_parent back to root.
        let mut w0 = vec![
            node("root", 0, 0.0, 1.0, &[0], 16, 8),
            node("child", 1, 1.0, 1.0, &[0, 1], 32, 4),
        ];
        let w1 = node("branch", 2, 2.0, 1.0, &[0, 5], 32, 4);

        // Run content_parents on window 0 alone.
        parents::resolve_content_parents(&mut w0);
        let cp_layer0: Vec<Option<usize>> = w0.iter().map(|n| n.content_parent).collect();

        // Now add window 1 and re-run on full set.
        let mut full = w0.clone();
        full.push(w1.clone());
        parents::resolve_content_parents(&mut full);
        let cp_full: Vec<Option<usize>> = full.iter().map(|n| n.content_parent).collect();

        // Window 0 nodes' content_parent must be identical.
        for i in 0..cp_layer0.len() {
            assert_eq!(
                cp_layer0[i], cp_full[i],
                "content_parent[{i}] changed from {:?} to {:?}",
                cp_layer0[i], cp_full[i]
            );
        }
    }

    /// Verify warped_start is monotonic: adding new nodes with start times after
    /// all existing nodes never changes existing nodes' warped_start (idle_warp
    /// cuts apply only to nodes with start >= cut.start).
    #[test]
    fn warped_start_unchanged_for_prior_windows() {
        let mut w0 = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8),
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4),
        ];
        let gap_cap = Some(60.0);

        timing::apply_idle_warp(&mut w0, gap_cap, timing::IdleWarpMode::BusyPeriod);
        let ws_layer0: Vec<f64> = w0.iter().map(|n| n.warped_start).collect();

        // Add window 1 with large gap — cuts the new nodes but not w0's.
        let mut full = w0.clone();
        full.push(node("c", 2, 100.0, 1.0, &[2], 16, 4));
        timing::apply_idle_warp(&mut full, gap_cap, timing::IdleWarpMode::BusyPeriod);
        for i in 0..ws_layer0.len() {
            assert_eq!(
                ws_layer0[i], full[i].warped_start,
                "warped_start[{i}] shifted from {} to {}",
                ws_layer0[i], full[i].warped_start
            );
        }
        // Window-1 node at start=100: a→end=1, b→end=2, idle=98 >60, excess=38.
        // So c warps to 100-38=62.
        assert!(
            (full[2].warped_start - 62.0).abs() < 0.001,
            "w1 node warped_start={}, expected 62.0",
            full[2].warped_start
        );
    }

    /// Verify rank ordering is preserved for prior windows: new nodes may
    /// intersperse, but relative order among window-0 nodes is unchanged.
    #[test]
    fn rank_ordering_preserved_across_windows() {
        let mut w0 = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8),
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4),
            node("c", 2, 2.0, 1.0, &[0, 1, 2], 48, 2),
        ];
        // Run full passes on w0 alone.
        parents::resolve_content_parents(&mut w0);
        timing::compute_ranks(&mut w0);
        let ranks_layer0: Vec<usize> = w0.iter().map(|n| n.rank).collect();
        // Verify relative order: a < b < c
        assert!(ranks_layer0[0] < ranks_layer0[1]);
        assert!(ranks_layer0[1] < ranks_layer0[2]);

        // Add window 1: a node at earlier warped time intersperses.
        let mut full = w0.clone();
        full.push(node("d", 3, 0.5, 0.2, &[3], 16, 4));
        parents::resolve_content_parents(&mut full);
        timing::compute_ranks(&mut full);
        let ranks_full: Vec<usize> = full.iter().map(|n| n.rank).collect();

        // Relative ordering among w0 nodes preserved.
        assert!(ranks_full[0] < ranks_full[1], "a rank < b rank");
        assert!(ranks_full[1] < ranks_full[2], "b rank < c rank");
        // New node d should intersperse — its rank should be between a and b
        // (warped_start 0.5 after a at 0.0, before b at 1.0).
        assert!(
            ranks_full[0] < ranks_full[3] && ranks_full[3] < ranks_full[1],
            "d({}) should rank between a({}) and b({})",
            ranks_full[3],
            ranks_full[0],
            ranks_full[1]
        );
    }

    /// Verify frontier edges span windows: a window-1 node whose raw_end <=
    /// target.start_seconds filter catches only window-0 predecessors correctly,
    /// and a window-1 node that depends on a window-0 node gets the correct edge.
    #[test]
    fn frontier_candidates_span_windows() {
        // Window 0: a(0..1), b(1..2) — two sequential nodes.
        // Window 1: c at 3.0 — after both a and b complete.
        //   a raw_end = 1.0 <= 3.0 ✓
        //   b raw_end = 2.0 <= 3.0 ✓
        //   b covers a (a.end <= b.start = 1.0) so frontier is just [b].
        let mut nodes = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8),
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4),
            node("c", 2, 3.0, 1.0, &[2], 16, 4),
        ];
        parents::resolve_content_parents(&mut nodes);
        timing::compute_ranks(&mut nodes);
        let edges = timing::build_interval_edges(&nodes);

        // c's edges: should be [b→c] (not START→c and not a→c).
        let c_edges = &edges["c"];
        assert_eq!(
            c_edges.len(),
            1,
            "c should have 1 frontier edge, got {:?}",
            c_edges
        );
        assert_eq!(c_edges[0].source, "b");
    }

    // ── Shadow replay caps tightening ──

    /// Caps tightening: window 1 creates a degenerate pull-back that tightens a
    /// window-0 ancestor's cap whose content_parent.is_some().
    ///
    /// Fixture (4 nodes, block_size=16):
    ///   base:    [1], 16 in, 8 out    → content_parent=None (root)
    ///   mid:     [1,2], 32 in, 16 out → content_parent=Some(0)
    ///   deep:    [1,2,3], 48 in, 16 out → content_parent=Some(1)
    ///   shallow: [1,2], 32 in, 1 out  → content_parent=Some(1), degenerate pull-back
    ///
    /// shallow's degenerate pull-back: new_count=0, synth_tail=0, e=2>=1.
    /// owner = tiles[mid][e-1] = tiles[1][1] = mid. mid content_parent.is_some()
    /// → bound = e-1-eff[mid] = 2-1-1 = 0 → cap[mid] = Some(0).
    #[test]
    fn caps_tighten_when_later_window_pulls_back() {
        let block_size = 16;
        let mut nodes = vec![
            node("base", 0, 0.0, 1.0, &[1], 16, 8),
            node("mid", 1, 1.0, 1.0, &[1, 2], 32, 16),
            node("deep", 2, 2.0, 1.0, &[1, 2, 3], 48, 16),
            node("shallow", 3, 3.0, 1.0, &[1, 2], 32, 1),
        ];
        parents::resolve_content_parents(&mut nodes);
        // Verify content_parent assignments.
        assert_eq!(nodes[0].content_parent, None, "base: root, no parent");
        assert_eq!(nodes[1].content_parent, Some(0), "mid: inherits base");
        assert_eq!(nodes[2].content_parent, Some(1), "deep: inherits mid");
        assert_eq!(
            nodes[3].content_parent,
            Some(1),
            "shallow: inherits mid (full LCP)"
        );

        // Run assign_block_tags on window 0 only (base + mid + deep).
        let (_, _, caps_w0) = messages::assign_block_tags(&nodes[..3], block_size, false).unwrap();
        assert_eq!(caps_w0[0], None, "base: root never capped");
        assert_eq!(caps_w0[1], None, "mid alone: no pull-back child");

        // Run assign_block_tags on full set.
        let (_, _, caps_full) = messages::assign_block_tags(&nodes, block_size, false).unwrap();
        // mid's cap should tighten.
        assert_eq!(
            caps_full[1],
            Some(0),
            "mid cap tightens to Some(0), got {:?}",
            caps_full[1]
        );
        // base (content_parent is None) is never capped.
        assert_eq!(caps_full[0], None);
    }

    /// A window_size larger than the node count: behaves identically to
    /// single-pass — one layer, no re-freeze.
    #[test]
    fn oversized_window_is_single_pass() {
        let nodes = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8),
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4),
        ];
        let block_size = 16;

        let ref_graph = lower_single_pass(nodes.clone(), block_size);
        let (win_graph, win_store) = lower_windowed(nodes.clone(), block_size, 100);

        let ref_json = normalize_graph_json(&ref_graph);
        let win_json = normalize_graph_json(&win_graph);
        assert_eq!(ref_json, win_json);

        // Single window → new_layer() produces the one layer.
        assert_eq!(
            win_store.snapshot_layout().next_layer as usize,
            1,
            "expected 1 layer for oversized window"
        );
    }

    /// Collect every prompt-segment handle carried by a graph's LLM nodes.
    fn prompt_handles(graph: &GraphRecord, store: &dyn SegmentStore) -> Vec<Handle> {
        let mut handles = Vec::new();
        for node in graph.nodes.values() {
            if let ExecutableGraphNode::Llm(llm) = node {
                let mut current = Some(llm.program);
                let mut chain = Vec::new();
                while let Some(id) = current {
                    let node = graph.programs.node(id).unwrap();
                    chain.push(id);
                    current = node.prefix;
                }
                for id in chain.into_iter().rev() {
                    for item in graph.programs.own_items(id).unwrap() {
                        if let PromptItem::Seg(view) = item {
                            handles.push(
                                store
                                    .handles()
                                    .find(|handle| {
                                        store.node(*handle).and_then(|node| node.bytes)
                                            == Some(*view)
                                    })
                                    .unwrap(),
                            );
                        }
                    }
                }
            }
        }
        handles
    }

    /// Two independently owned source windows through the stateful lowerer:
    /// each window is emitted before the next is fed, window-0 handles stay
    /// resolvable in window 0's own snapshot, a window-1 node resolves its
    /// frontier predecessor from window 0, and the finished graph equals the
    /// single-pass lowering of the same requests.
    #[test]
    fn stateful_lowerer_emits_each_window_before_the_next_is_fed() {
        let block_size = 16;
        let all = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8),
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4),
            node("c", 2, 2.0, 1.0, &[0, 1, 2], 48, 2),
        ];
        let reference = normalize_graph_json(&lower_single_pass(all.clone(), block_size));

        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut lowerer = StatefulRecordedLowerer::new(
            block_size,
            None,
            timing::IdleWarpMode::BusyPeriod,
            None,
            "test".to_string(),
            None,
            LoweringSwitches {
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
        )
        .unwrap();

        let mut windows: Vec<(usize, Arc<LayeredSegmentStore>, GraphRecord)> = Vec::new();
        let mut window_zero: Vec<RecordedRequest> =
            all[..2].iter().cloned().map(|n| n.request).collect();
        let emitted_zero = lowerer
            .push_window(
                &mut window_zero,
                &mut content,
                &mut store,
                &mut programs,
                &mut |index, snapshot, partial| {
                    windows.push((index, snapshot, partial.to_owned()));
                    Ok(())
                },
            )
            .unwrap();

        assert_eq!(emitted_zero, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(windows.len(), 1, "window 0 emits before window 1 is fed");

        let window_zero_snapshot = Arc::clone(&windows[0].1);
        let window_zero_handles = prompt_handles(&windows[0].2, window_zero_snapshot.as_ref());
        assert!(!window_zero_handles.is_empty(), "window 0 interned prompts");
        for handle in &window_zero_handles {
            assert!(
                window_zero_snapshot.node(*handle).is_some(),
                "window 0 handle {handle:?} missing from its own snapshot"
            );
        }

        let mut window_one: Vec<RecordedRequest> =
            all[2..].iter().cloned().map(|n| n.request).collect();
        let emitted_one = lowerer
            .push_window(
                &mut window_one,
                &mut content,
                &mut store,
                &mut programs,
                &mut |index, snapshot, partial| {
                    windows.push((index, snapshot, partial.to_owned()));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(emitted_one, vec!["c".to_string()]);
        assert_eq!(windows.len(), 2);

        // Window-0 handles remain resolvable in the snapshot taken at window 0.
        for handle in &window_zero_handles {
            assert!(
                window_zero_snapshot.node(*handle).is_some(),
                "window 0 snapshot invalidated by window 1"
            );
        }

        // Cross-window parent resolution: c's only frontier predecessor is b.
        let incoming: Vec<&StaticEdge> = windows[1]
            .2
            .edges
            .iter()
            .filter(|edge| edge.target == "c")
            .collect();
        assert_eq!(incoming.len(), 1, "c has one incoming edge: {incoming:?}");
        assert_eq!(incoming[0].source, "b");

        let final_graph = lowerer
            .finish(programs.freeze_and_snapshot().unwrap())
            .unwrap();
        assert_eq!(
            normalize_graph_json(&final_graph),
            reference,
            "stateful two-window graph differs from single-pass"
        );
    }

    /// Rejected inferred continuations must not acquire an explicit-chain join
    /// dependency on a branch that is still running when the continuation starts.
    #[test]
    fn callback_retry_preserves_inferred_parent_timing_and_explicit_inputs() {
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut lowerer = StatefulRecordedLowerer::new(
            16,
            None,
            timing::IdleWarpMode::BusyPeriod,
            None,
            "test".into(),
            Some(1),
            LoweringSwitches {
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
        )
        .unwrap();
        let mut branch = node("branch", 1, 1.0, 10.0, &[9], 16, 8).request;
        branch.chain_id = "branch-chain".into();
        branch.causal_parent_id = Some("root".into());
        let mut first = vec![node("root", 0, 0.0, 1.0, &[0], 16, 8).request, branch];
        lowerer
            .push_window(
                &mut first,
                &mut content,
                &mut store,
                &mut programs,
                &mut |_, _, _| Ok(()),
            )
            .unwrap();
        let mut requests = vec![node("inferred", 2, 2.0, 1.0, &[0, 1], 32, 8).request, {
            let mut explicit = node("explicit", 3, 6.0, 1.0, &[8], 16, 8).request;
            explicit.causal_parent_id = Some("root".into());
            explicit
        }];
        let mut original = None;
        assert!(
            lowerer
                .push_window(
                    &mut requests,
                    &mut content,
                    &mut store,
                    &mut programs,
                    &mut |_, _, graph| {
                        let incoming = graph
                            .edges()
                            .iter()
                            .filter(|edge| edge.target == "inferred")
                            .collect::<Vec<_>>();
                        assert_eq!(incoming.len(), 1);
                        assert_eq!(incoming[0].source, "root");
                        assert_eq!(incoming[0].delay_after_predecessor_us, Some(1_000_000.0));
                        original = Some(normalize_graph_json(&graph.to_owned()));
                        Err(RecordedTraceError("reject inferred window".into()))
                    }
                )
                .is_err()
        );
        assert_eq!(requests[0].causal_parent_id, None);
        assert_eq!(requests[1].causal_parent_id.as_deref(), Some("root"));
        lowerer
            .push_window(
                &mut requests,
                &mut content,
                &mut store,
                &mut programs,
                &mut |_, _, graph| {
                    assert_eq!(Some(normalize_graph_json(&graph.to_owned())), original);
                    Ok(())
                },
            )
            .unwrap();
        assert!(lowerer.window_nodes[2].causal_parent_from_content);
        assert!(!lowerer.window_nodes[3].causal_parent_from_content);
    }

    #[test]
    fn callback_failure_rolls_back_paired_owners_and_retries_same_window() {
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut lowerer = StatefulRecordedLowerer::new(
            16,
            None,
            timing::IdleWarpMode::BusyPeriod,
            None,
            "test".into(),
            None,
            LoweringSwitches {
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
        )
        .unwrap();
        let mut requests = vec![node("retry", 0, 0.0, 1.0, &[0], 16, 8).request];
        let mut failed_graph = None;
        let refused = lowerer.push_window(
            &mut requests,
            &mut content,
            &mut store,
            &mut programs,
            &mut |index, _, graph| {
                assert_eq!(index, 0);
                failed_graph = Some(normalize_graph_json(&graph.to_owned()));
                Err(RecordedTraceError("callback refused".into()))
            },
        );
        assert!(refused.is_err());
        assert_eq!(requests.len(), 1);
        assert_eq!(store.len(), 0);
        assert_eq!(programs.arena().ids().count(), 0);
        let mut published = None;
        lowerer
            .push_window(
                &mut requests,
                &mut content,
                &mut store,
                &mut programs,
                &mut |index, _, graph| {
                    assert_eq!(index, 0);
                    let owned = graph.to_owned();
                    assert!(std::sync::Arc::ptr_eq(
                        &owned.programs,
                        &graph.program_snapshot()
                    ));
                    assert_eq!(Some(normalize_graph_json(&owned)), failed_graph);
                    published = Some(owned.programs.clone());
                    Ok(())
                },
            )
            .unwrap();
        assert!(requests.is_empty());
        let final_graph = lowerer.finish(published.unwrap()).unwrap();
        assert_eq!(Some(normalize_graph_json(&final_graph)), failed_graph);
    }

    #[test]
    fn stateful_lowerer_refuses_out_of_time_order_window() {
        let block_size = 16;
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut lowerer = StatefulRecordedLowerer::new(
            block_size,
            None,
            timing::IdleWarpMode::BusyPeriod,
            None,
            "test".to_string(),
            None,
            LoweringSwitches {
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
        )
        .unwrap();

        let mut first = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8).request,
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4).request,
        ];
        lowerer
            .push_window(
                &mut first,
                &mut content,
                &mut store,
                &mut programs,
                &mut |_, _, _| Ok(()),
            )
            .unwrap();

        let mut late = vec![node("c", 2, 0.5, 1.0, &[0, 1, 2], 48, 2).request];
        let refused = lowerer.push_window(
            &mut late,
            &mut content,
            &mut store,
            &mut programs,
            &mut |_, _, _| Ok(()),
        );
        assert!(
            refused.is_err(),
            "out-of-time-order window must be refused, got {refused:?}"
        );

        let mut duplicate = vec![node("a", 3, 9.0, 1.0, &[0], 16, 8).request];
        let refused_duplicate = lowerer.push_window(
            &mut duplicate,
            &mut content,
            &mut store,
            &mut programs,
            &mut |_, _, _| Ok(()),
        );
        assert!(
            refused_duplicate.is_err(),
            "duplicate node id must be refused, got {refused_duplicate:?}"
        );
    }

    /// An accepted window may be internally unsorted, and a later node at the
    /// prior maximum timestamp must remain after all already-emitted equal-time
    /// nodes so their ranks and incoming edges cannot change retroactively.
    #[test]
    fn stateful_lowerer_accepts_unsorted_window_without_equal_time_reordering() {
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut lowerer = StatefulRecordedLowerer::new(
            16,
            None,
            timing::IdleWarpMode::BusyPeriod,
            None,
            "test".to_string(),
            None,
            LoweringSwitches {
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
        )
        .unwrap();
        let mut partials = Vec::new();

        let mut first_window = vec![
            node("b", 0, 2.0, 1.0, &[1], 16, 1).request,
            node("z", 1, 1.0, 1.0, &[2], 16, 1).request,
        ];
        lowerer
            .push_window(
                &mut first_window,
                &mut content,
                &mut store,
                &mut programs,
                &mut |_, _, graph| {
                    partials.push(graph.to_owned());
                    Ok(())
                },
            )
            .expect("an internally unsorted first window is valid");
        let prior_ranks = lowerer.window_nodes[..2]
            .iter()
            .map(|node| (node.request.node_id.clone(), node.rank))
            .collect::<BTreeMap<_, _>>();
        let mut prior_edges = partials[0]
            .edges
            .iter()
            .map(|edge| (edge.source.clone(), edge.target.clone()))
            .collect::<Vec<_>>();
        prior_edges.sort();

        let mut equal_time_window = vec![node("a", 0, 2.0, 0.25, &[3], 16, 1).request];
        lowerer
            .push_window(
                // Deliberately reuse a smaller source `order` and a lexically
                // earlier id. Admission order, not caller-provided tie metadata,
                // must keep this later-window peer after the emitted nodes.
                &mut equal_time_window,
                &mut content,
                &mut store,
                &mut programs,
                &mut |_, _, graph| {
                    partials.push(graph.to_owned());
                    Ok(())
                },
            )
            .expect("equality with the prior maximum is normalized by source order");

        let current_ranks = lowerer.window_nodes[..2]
            .iter()
            .map(|node| (node.request.node_id.clone(), node.rank))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(current_ranks, prior_ranks, "existing ranks changed");
        let mut current_prior_edges = partials[1]
            .edges
            .iter()
            .filter(|edge| edge.target == "b" || edge.target == "z")
            .map(|edge| (edge.source.clone(), edge.target.clone()))
            .collect::<Vec<_>>();
        current_prior_edges.sort();
        assert_eq!(current_prior_edges, prior_edges, "existing edges changed");
    }

    #[test]
    fn stateful_lowerer_streams_dense_interval_edges_without_complete_maps() {
        const FRONTIER: usize = 8;
        const TARGETS: usize = 8;

        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        let mut lowerer = StatefulRecordedLowerer::new(
            16,
            None,
            timing::IdleWarpMode::BusyPeriod,
            None,
            "test".to_string(),
            None,
            LoweringSwitches {
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
        )
        .unwrap();
        let mut observed_edge_counts = Vec::new();

        // Every frontier interval overlaps every other one and ends at t=10,
        // so none covers another. Each later target therefore needs all eight
        // predecessors, yielding a dense 8x8 edge set.
        let mut frontier = (0..FRONTIER)
            .map(|index| {
                node(
                    &format!("frontier-{index}"),
                    index,
                    index as f64,
                    10.0 - index as f64,
                    &[index as i64],
                    16,
                    1,
                )
                .request
            })
            .collect::<Vec<_>>();
        timing::reset_complete_edge_map_builds();
        lowerer
            .push_window(
                &mut frontier,
                &mut content,
                &mut store,
                &mut programs,
                &mut |_, _, graph| {
                    observed_edge_counts.push(graph.edges.len());
                    Ok(())
                },
            )
            .unwrap();

        let mut targets = (0..TARGETS)
            .map(|offset| {
                node(
                    &format!("target-{offset}"),
                    FRONTIER + offset,
                    11.0,
                    100.0,
                    &[100 + offset as i64],
                    16,
                    1,
                )
                .request
            })
            .collect::<Vec<_>>();
        lowerer
            .push_window(
                &mut targets,
                &mut content,
                &mut store,
                &mut programs,
                &mut |_, _, graph| {
                    observed_edge_counts.push(graph.edges.len());
                    Ok(())
                },
            )
            .unwrap();

        let expected_edges = FRONTIER + FRONTIER * TARGETS;
        assert_eq!(observed_edge_counts, vec![FRONTIER, expected_edges]);
        assert_eq!(
            timing::complete_edge_map_builds(),
            0,
            "incremental lowering must not stage complete quadratic edge maps",
        );
        assert_eq!(
            lowerer
                .finish(programs.freeze_and_snapshot().unwrap())
                .unwrap()
                .edges
                .len(),
            expected_edges
        );
        assert_eq!(
            timing::complete_edge_map_builds(),
            0,
            "finish must reuse the incrementally retained canonical edges",
        );
    }

    /// Concurrent shadow replay E2E: two-window concurrent dispatch with
    /// worker threads reading from snapshots while the ingestion thread
    /// continues building the next window.
    ///
    /// Spec lines 1000-1007: recorded trace with two windows, dispatch window
    /// 0 on spawn_blocking workers, immediately start window 1 ingestion on
    /// the main thread. Verify:
    /// - No deadlocks, no use-after-free.
    /// - Final graph matches single-pass structurally.
    /// - Aggregate segment count from full store matches single-pass.
    /// - Workers complete segment reads successfully.
    /// - Caps tightening at window boundary is detected.
    #[test]
    fn concurrent_two_window_dispatch_workers_read_while_ingestion_continues() {
        let block_size = 16;
        // Build enough nodes for two distinct windows. Use varying hash_id
        // prefixes so trie passes produce real content_parent assignments across
        // windows and the concurrent path exercises full accumulated-set passes.
        let nodes = vec![
            node("a", 0, 0.0, 1.0, &[0], 16, 8),
            node("b", 1, 1.0, 1.0, &[0, 1], 32, 4),
            node("c", 2, 2.0, 1.0, &[0, 1, 2], 48, 16),
            node("d", 3, 3.0, 1.0, &[3], 16, 4),
            node("e", 4, 4.0, 1.0, &[3, 4], 32, 8),
            node("f", 5, 5.0, 1.0, &[3, 4, 5], 48, 16),
        ];
        let window_size = 3; // 2 windows: a,b,c then d,e,f
        let single_pass = lower_single_pass(nodes.clone(), block_size);
        let single_pass_json = normalize_graph_json(&single_pass);

        // ── Concurrent lowering ──
        let requests: Vec<RecordedRequest> = nodes.into_iter().map(|n| n.request).collect();
        let mut content = FixedContent;
        let mut store = LayeredSegmentBuilder::new();
        let mut windows = Vec::new();
        let final_graph = lower_recorded_graph_concurrent(
            RecordedGraphLowering {
                requests,
                block_size,
                idle_gap_cap_seconds: None,
                idle_warp_mode: timing::IdleWarpMode::BusyPeriod,
                hash_scope: None,
                tail_scope: "test",
                content: &mut content,
                store: &mut store,
                content_parent_min_match_blocks: None,
                fork_parent_message_layout: false,
                suppress_preparation_timing: false,
                emit_prefix_cache_blocks: true,
            },
            window_size,
            &mut |window_idx, segments, partial| {
                windows.push((window_idx, segments, partial.to_owned()));
                Ok(())
            },
        )
        .unwrap();

        // Final graph structurally matches single-pass.
        let final_json = normalize_graph_json(&final_graph);
        assert_eq!(
            final_json, single_pass_json,
            "concurrent two-window graph differs from single-pass"
        );

        // Two windows were dispatched.
        assert_eq!(windows.len(), 2, "expected 2 windows");
        // First window covers nodes a,b,c; second covers all 6.
        assert_eq!(windows[0].2.nodes.len(), 3);
        assert_eq!(windows[1].2.nodes.len(), 6);

        // ── Simulate concurrent dispatch ──
        // Per spec: dispatch window 0 on spawn_blocking workers, immediately
        // start window 1 ingestion on the main thread. The lowering already
        // called on_window for both windows, so snapshots exist. Now we prove
        // workers can read from window 0's snapshot while we examine window 1's.
        let w0_snap = Arc::clone(&windows[0].1);
        let w0_partial_nodes = windows[0].2.nodes.clone();
        let w1_snap = Arc::clone(&windows[1].1);

        // Spawn a worker that reads window 0 segments.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let snap_for_worker = Arc::clone(&w0_snap);
        let worker = std::thread::spawn({
            let barrier = Arc::clone(&barrier);
            move || {
                barrier.wait();
                // Verify window-0 segments are accessible.
                // Window 0: 3 nodes in layer 0, local indices 0..2.
                for local in 0..3u32 {
                    let h = Handle::from_parts(0, local);
                    assert!(
                        snap_for_worker.node(h).is_some(),
                        "segment (0,{local}) missing from window 0 snapshot"
                    );
                }
                // Window 1 nodes (layer 1, locals 0..2) not yet in snapshot.
                for local in 0..3u32 {
                    let h = Handle::from_parts(1, local);
                    assert!(
                        snap_for_worker.node(h).is_none(),
                        "window 1 segments absent from window 0 snapshot"
                    );
                }
                // Confirm partial graph has content — nodes with items.
                assert_eq!(w0_partial_nodes.len(), 3);
                let first_node = w0_partial_nodes.values().next().unwrap();
                match first_node {
                    ExecutableGraphNode::Llm(llm) => {
                        assert_ne!(
                            llm.program,
                            ProgramId::EMPTY,
                            "window 0 node has a prompt program"
                        );
                    }
                    _ => panic!("expected Llm node"),
                }
                assert!(snap_for_worker.len() > 0, "window 0 snapshot has segments");
            }
        });

        // Main thread examines window 1 snapshot while worker reads window 0.
        barrier.wait();
        // Window 1 snapshot has 6 segments (3 from layer 0 + 3 from layer 1).
        assert!(
            w1_snap.len() > w0_snap.len(),
            "window 1 snapshot cumulative > window 0"
        );
        // Layer access: window 0 snapshot has 1 layer, window 1 has 2.
        assert_eq!(w0_snap.snapshot_layout().next_layer as usize, 1);
        assert_eq!(w1_snap.snapshot_layout().next_layer as usize, 2);

        worker.join().unwrap();

        // Total segments across the final store.
        let frozen = store.freeze().unwrap();
        assert!(frozen.len() > 0, "final store has segments");
        // Window 0 snapshot: only layer-0 segments (before d,e,f were emitted).
        // Window 1 snapshot: cumulative layers 0+1.
        let w0_seg_count = w0_snap.len();
        let w1_seg_count = w1_snap.len();
        assert!(w0_seg_count > 0, "window 0 snapshot non-empty");
        assert!(
            w1_seg_count > w0_seg_count,
            "window 1 snapshot ({w1_seg_count}) > window 0 ({w0_seg_count})"
        );
        assert_eq!(
            frozen.len(),
            w1_seg_count,
            "final store matches last snapshot"
        );

        // ── No stale handles ──
        // A handle in layer 999 (bogus) returns None, not a panic.
        assert!(frozen.node(Handle::from_parts(999, 0)).is_none());
    }
}

#[cfg(test)]
mod weka_timing_env_tests {
    use super::*;

    // The requested flag is read from the process environment, so setting it in
    // the shared test process would leak into any test that queries it
    // concurrently. Each case runs in its own child, the mechanism
    // the Rust workspace guidance prescribes for process-wide state.

    #[test]
    fn unset_disables_timing() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::unset_disables_timing"),
            &[(WEKA_TIMING_ENV, None)],
        ) {
            return;
        }
        assert!(!weka_timing_requested());
    }

    #[test]
    fn any_set_value_enables_timing() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::any_set_value_enables_timing"),
            &[(WEKA_TIMING_ENV, Some("1"))],
        ) {
            return;
        }
        assert!(weka_timing_requested());
    }
}
