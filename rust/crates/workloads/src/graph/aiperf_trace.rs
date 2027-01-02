// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native `aiperf.trace.v1` compiler.
//!
//! `aiperf.trace.v1` is a per-session, content-addressed recorded-trace format:
//! a deduplicating **segment pool** (`segments`, each a message with an explicit
//! `role` and its block `hash_ids`) plus **`inference_calls`** that reference
//! pooled segments by index and carry timing, usage, and the conversation graph
//! (`previous_ref`, `compaction`, hashed agent ids). One session = one trace;
//! each call = one leaf request. Unlike WEKA/Dynamo — which carry only opaque
//! block hashes and must *reconstruct* message boundaries heuristically — this
//! format supplies **ground-truth** message boundaries, injected straight into
//! the shared lowering via `RecordedRequest::explicit_tags`.

pub(crate) mod schema;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::dataset::{DatasetSource, LoadConfig};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::layered::MIN_CHUNK_BYTES;
use aiperf_core::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore};
use bytes::Bytes;
use rayon::prelude::*;
use serde_json::Value;

use crate::graph::aiperf_trace::schema::{
    AIPerfSegment, AIPerfTrace, RawDocument, parse_documents, parse_trace,
};
use crate::graph::recorded_trace::content::CorpusShared;
use crate::graph::recorded_trace::source::load_aiperf_documents;
use crate::graph::recorded_trace::trie::{
    BlockTag, IdleWarpMode, RecordedGraphLowering, RecordedRequest, graph_plan,
    lower_recorded_graph, lower_recorded_graph_concurrent,
};
use crate::graph::recorded_trace::{
    BlockHash, LOWER_BATCH_TRACES, MERGE_WINDOW_BYTES, RecordedTraceError,
    RecordedTraceInputConfig, import_staged_window, merge_staged_trees, relocate_staged_plan,
    relocate_staged_window, staged_fingerprints,
};
use aiperf_core::model::graph::input::{ConcurrentWindow, GraphInputBundle, GraphInputMetadata};
use aiperf_core::model::graph::model::{GraphTracePlan, GraphTraceProgram};

/// Name of the presence-only switch that enables `[aiperf-trace-timing]`
/// sub-phase diagnostics on the load path.
///
/// @env type: presence
/// @env default: unset (timing diagnostics disabled)
/// @env description: Presence-only switch that enables `[aiperf-trace-timing]` sub-phase `eprintln!` diagnostics on the `aiperf.trace.v1` load path (document framing and decode, corpus build, per-batch lowering and staging freeze, dedup fingerprints, merged import, plan relocation, program sort, and bundle freeze). It changes no behavior and records nothing when unset.
const AIPERF_TRACE_TIMING_ENV: &str = "AIPERF_AIPERF_TRACE_TIMING";

/// Packing chunk target for one session's staging writer.
///
/// A session stages a few kilobytes of wire and token ids, so the standard 1 MiB
/// target would reserve hundreds of times what the session fills before the
/// import copies it anyway. The store's floor keeps the chunk count of a
/// pathological session bounded. This is `aiperf.trace.v1` tuning, not shared
/// substrate: `weka-trace` stages at 128 KiB and must keep its own value.
const STAGING_CHUNK_TARGET_BYTES: usize = MIN_CHUNK_BYTES;

/// Reads [`AIPERF_TRACE_TIMING_ENV`] without caching.
fn trace_timing_requested() -> bool {
    aiperf_core::env::read_raw_os(AIPERF_TRACE_TIMING_ENV).is_some()
}

/// Sub-phase stopwatch for the [`AIPERF_TRACE_TIMING_ENV`] diagnostic.
///
/// Every method is a no-op unless the switch is present, so the load path pays
/// one `bool` test per phase and nothing else. The labels match the phases a
/// `dataset-load-timings` receipt would show for this format.
struct PhaseTiming {
    enabled: bool,
    mark: Option<std::time::Instant>,
}

impl PhaseTiming {
    /// Hosted preparation suppresses the diagnostic regardless of the switch.
    fn new(suppress_preparation_timing: bool) -> Self {
        Self::with_enabled(!suppress_preparation_timing && trace_timing_requested())
    }

    /// Build a stopwatch in an explicit state.
    ///
    /// The mark is captured only when the diagnostic is enabled, so a run with
    /// `AIPERF_TRACE_TIMING` unset (the production and simulated default) never
    /// reads the wall clock.
    fn with_enabled(enabled: bool) -> Self {
        Self {
            enabled,
            mark: enabled.then(std::time::Instant::now),
        }
    }

    fn phase(&mut self, label: &str) {
        if let (true, Some(previous)) = (self.enabled, self.mark) {
            let now = std::time::Instant::now();
            eprintln!(
                "[aiperf-trace-timing] {label}: {:.3?}",
                now.duration_since(previous)
            );
            self.mark = Some(now);
        }
    }
}

/// Parse, reconstruct, and lower an `aiperf.trace.v1` source exactly once.
pub async fn compile_aiperf_trace_input(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
) -> Result<GraphInputBundle, RecordedTraceError> {
    config.validate()?;
    if let Some(name) = config.load.options.keys().next() {
        return Err(RecordedTraceError(format!(
            "aiperf_trace graph input does not support loader option {name:?}"
        )));
    }
    let mut timing = PhaseTiming::new(config.suppress_preparation_timing);
    let documents = load_trace_documents(&config.load).await?;
    timing.phase("load_documents");
    if documents.is_empty() {
        return Err(RecordedTraceError(
            "aiperf_trace source contains no sessions".into(),
        ));
    }
    let source_is_single = documents.len() == 1;

    // Lowering is the whole load: every session's graph is a pure function of
    // that session's own calls, its own hash namespace and its own recorded
    // timestamps, so sessions are independent units of work. They are lowered
    // concurrently in bounded batches, each into a private staging writer and a
    // private block cache, and merged back in source order. Decoding stays in
    // source order so the first schema or duplicate-id failure is still the one
    // reported, and the merge order is the interning order a single shared
    // writer would have produced.
    let shared = CorpusShared::new(tokenizer, config.prompt_corpus, config.content_root_seed)?;
    timing.phase("corpus_new");
    let mut merged = LayeredSegmentBuilder::new();
    let mut programs = Vec::new();
    let mut concurrent_windows: Option<Vec<ConcurrentWindow>> = None;

    let options = LoweringOptions {
        suppress_preparation_timing: config.suppress_preparation_timing,
        use_concurrent: config.window_size.unwrap_or(0) > 0,
        window_size: config.window_size.unwrap_or(0),
        idle_gap_cap_seconds: config.idle_gap_cap_seconds,
        source_is_single,
    };

    let mut ids = HashSet::new();
    let mut documents = documents.into_trace_iter();

    if source_is_single {
        // A source that is exactly one session has nothing to fan out, so it
        // lowers straight into the published writer: staging it would copy every
        // interned message once more for no gain.
        let trace = documents.next_trace().ok_or_else(|| {
            RecordedTraceError("a single-document AIPerf trace source yielded no document".into())
        })??;
        let lowered = lower_session(&trace, &shared, options, &mut merged)?;
        timing.phase("lower_single");
        programs.push(GraphTraceProgram::static_graph(lowered.plan));
        concurrent_windows = lowered.windows;
    } else {
        let mut hit_root_limit = false;
        loop {
            let mut batch = Vec::with_capacity(LOWER_BATCH_TRACES);
            while batch.len() < LOWER_BATCH_TRACES {
                let Some(document) = documents.next_trace() else {
                    break;
                };
                let trace = document?;
                if !ids.insert(trace.id.clone()) {
                    return Err(RecordedTraceError(format!(
                        "aiperf_trace source contains duplicate session id {:?}",
                        trace.id
                    )));
                }
                batch.push(trace);
                if let Some(limit) = config.root_limit
                    && ids.len() >= limit
                {
                    hit_root_limit = true;
                    break;
                }
            }
            if batch.is_empty() {
                break;
            }

            // Lower every session in this batch, and freeze its staging writer
            // on the same fan-out. A session's store is a pure function of that
            // session, so sealing it is independent work; doing it here keeps it
            // off the serial merge below.
            let lowered: Vec<Result<(LoweredPlan, LayeredSegmentStore), RecordedTraceError>> =
                batch
                    .into_par_iter()
                    .map(|trace| {
                        let mut store =
                            LayeredSegmentBuilder::with_chunk_target(STAGING_CHUNK_TARGET_BYTES)?;
                        let lowered = lower_session(&trace, &shared, options, &mut store)?;
                        Ok((lowered, store.freeze()?))
                    })
                    .collect();
            timing.phase("lower_batch");
            let mut frozen = Vec::with_capacity(lowered.len());
            for session in lowered {
                // Folded in source order so the first diagnostic in source order
                // stays the reported one.
                frozen.push(session?);
            }

            // Fingerprint every staged node and measure the store's retained
            // bytes on the same fan-out. Both are pure functions of one frozen
            // store, and the byte total is what bounds a merge window below.
            let computed: Vec<(Vec<u64>, usize)> = frozen
                .par_iter()
                .map(|(_, store)| staged_fingerprints(store, &merged))
                .collect::<Result<Vec<_>, RecordedTraceError>>()?;
            timing.phase("fingerprints");

            // Interning mutates the one merged writer, so it stays serial and in
            // source order; the fingerprints above only supply its candidate
            // buckets, and exact metadata and byte comparison still decide every
            // dedup. A window's staging stores stay resident until its relocation
            // finishes, so the window is bounded by the bytes it retains rather
            // than by a session count: a payload-heavy batch would otherwise hold
            // a complete staged copy of every session alongside the merged copy.
            let staged: Vec<(LoweredPlan, LayeredSegmentStore, Vec<u64>, usize)> = frozen
                .into_iter()
                .zip(computed)
                .map(|((lowered, store), (fingerprints, retained_bytes))| {
                    (lowered, store, fingerprints, retained_bytes)
                })
                .collect();
            merge_staged_trees(staged, MERGE_WINDOW_BYTES, |window| {
                merge_window(
                    window,
                    &mut merged,
                    &mut programs,
                    &mut concurrent_windows,
                    &mut timing,
                )
            })?;
            if hit_root_limit {
                break;
            }
        }
    }
    programs.sort_by(|left, right| left.profiling.trace.id.cmp(&right.profiling.trace.id));
    timing.phase("sort");
    let segments = merged.freeze()?;
    timing.phase("bundle_freeze");
    let metadata = GraphInputMetadata {
        format: "aiperf_trace".into(),
        root_count: programs.len(),
        node_count: programs
            .iter()
            .map(|program| program.profiling.graph.llm_node_count())
            .sum(),
        warning_facts: Vec::new(),
    };
    Ok(GraphInputBundle {
        programs,
        segments: Arc::new(segments),
        metadata,
        concurrent_windows,
    })
}

/// Import one byte-bounded window of staged sessions and relocate its plans.
///
/// The import stays serial and in source order because it mutates the one merged
/// writer; relocation only reads that writer, so it runs on the fan-out. Both
/// finish before the window's staging stores are dropped, which is what bounds
/// the retained copy to this window. The import and relocation halves are the
/// shared recorded-trace mechanism; this wrapper only owns the per-format
/// `LoweredPlan` and the timing phases.
fn merge_window(
    window: Vec<(LoweredPlan, LayeredSegmentStore, Vec<u64>)>,
    merged: &mut LayeredSegmentBuilder,
    programs: &mut Vec<GraphTraceProgram>,
    concurrent_windows: &mut Option<Vec<ConcurrentWindow>>,
    timing: &mut PhaseTiming,
) -> Result<(), RecordedTraceError> {
    let staged = import_staged_window(window, merged)?;
    timing.phase("import");

    let relocated =
        relocate_staged_window(staged, merged, |mut lowered, store, target, relocation| {
            relocate_staged_plan(&mut lowered.plan, store, target, relocation)?;
            Ok(lowered)
        });
    // Emit the phase before propagating a relocation failure, so the diagnostic
    // still reports the time spent when the window fails.
    timing.phase("relocate");
    let relocated = relocated?;
    for lowered in relocated {
        programs.push(GraphTraceProgram::static_graph(lowered.plan));
        if let Some(windows) = lowered.windows {
            concurrent_windows
                .get_or_insert_with(Vec::new)
                .extend(windows);
        }
    }
    Ok(())
}

/// Fixed lowering policy shared by every session in a load.
#[derive(Clone, Copy)]
struct LoweringOptions {
    suppress_preparation_timing: bool,
    use_concurrent: bool,
    window_size: usize,
    idle_gap_cap_seconds: Option<f64>,
    source_is_single: bool,
}

/// One session's lowered plan plus the per-window snapshots it produced.
struct LoweredPlan {
    plan: GraphTracePlan,
    windows: Option<Vec<ConcurrentWindow>>,
}

/// Lower one session into `store`.
///
/// Each session is its own hash namespace (block ids are per-session salted) and
/// its own tail scope, and it borrows a fresh per-session block cache over the
/// shared corpus, so nothing here reads or writes another session's state. The
/// writer is the caller's: a concurrent batch hands every session a private
/// staging writer, while a single-session source lowers straight into the writer
/// the bundle publishes.
fn lower_session(
    trace: &AIPerfTrace,
    shared: &CorpusShared<'_>,
    options: LoweringOptions,
    store: &mut LayeredSegmentBuilder,
) -> Result<LoweredPlan, RecordedTraceError> {
    let requests = flatten_trace(trace)?;
    let hash_scope = Some(trace.id.as_str());
    let mut content = shared.synthesizer();

    if options.use_concurrent {
        // Multi-trace concurrent dispatch is not supported: per-trace window indices
        // restart at 0, so a flat `Vec<ConcurrentWindow>` across traces has repeated
        // indices. It would need a trace_id on ConcurrentWindow or per-trace nesting.
        let mut windows = Vec::new();
        let final_graph = lower_recorded_graph_concurrent(
            RecordedGraphLowering {
                requests,
                block_size: trace.block_size,
                idle_gap_cap_seconds: options.idle_gap_cap_seconds,
                idle_warp_mode: IdleWarpMode::BusyPeriod,
                hash_scope,
                tail_scope: &trace.id,
                content: &mut content,
                store,
                content_parent_min_match_blocks: None,
                fork_parent_message_layout: false,
                suppress_preparation_timing: options.suppress_preparation_timing,
                emit_prefix_cache_blocks: false,
            },
            options.window_size,
            &mut |window_idx, segments, partial| {
                windows.push(ConcurrentWindow {
                    window_index: window_idx,
                    segments,
                    partial_graph: partial.to_owned(),
                });
                Ok(())
            },
        )?;
        let mut plan = graph_plan(final_graph, trace.id.clone());
        if !options.source_is_single {
            plan.trace.graph_ref = Some(plan.trace.id.clone());
        }
        Ok(LoweredPlan {
            plan,
            windows: Some(windows),
        })
    } else {
        let graph = lower_recorded_graph(RecordedGraphLowering {
            requests,
            block_size: trace.block_size,
            idle_gap_cap_seconds: options.idle_gap_cap_seconds,
            idle_warp_mode: IdleWarpMode::BusyPeriod,
            hash_scope,
            tail_scope: &trace.id,
            content: &mut content,
            store,
            content_parent_min_match_blocks: None,
            fork_parent_message_layout: false,
            suppress_preparation_timing: options.suppress_preparation_timing,
            emit_prefix_cache_blocks: false,
        })?;
        let mut plan = graph_plan(graph, trace.id.clone());
        if !options.source_is_single {
            plan.trace.graph_ref = Some(plan.trace.id.clone());
        }
        Ok(LoweredPlan {
            plan,
            windows: None,
        })
    }
}

/// The session documents one `aiperf.trace.v1` source resolves to.
enum TraceDocuments {
    /// Exact bytes read from a file or supplied in memory: each session is
    /// decoded from its own document text, with no intermediate `Value` tree.
    Raw {
        documents: Vec<RawDocument>,
        label: String,
    },
    /// Documents the shared acquisition path already decoded: remote (URL /
    /// Hugging Face) and pre-parsed inline sources.
    Values(Vec<Value>),
}

impl TraceDocuments {
    fn len(&self) -> usize {
        match self {
            Self::Raw { documents, .. } => documents.len(),
            Self::Values(values) => values.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Decode documents lazily, in source order, so a `root_limit` truncation
    /// never parses a document it will not use.
    fn into_trace_iter(self) -> TraceDocumentIter {
        match self {
            Self::Raw { documents, label } => TraceDocumentIter::Raw {
                documents: documents.into_iter(),
                label,
            },
            Self::Values(values) => TraceDocumentIter::Values(values.into_iter()),
        }
    }
}

/// Lazy semantic decoder over documents already validated source-wide.
///
/// Syntax failures take precedence over schema errors and duplicate identities,
/// even beyond `root_limit`. The source validation uses Value-equivalent scalar
/// and nesting rules without retaining a Value tree.
enum TraceDocumentIter {
    Raw {
        documents: std::vec::IntoIter<RawDocument>,
        label: String,
    },
    Values(std::vec::IntoIter<Value>),
}

impl TraceDocumentIter {
    /// Decode the next document in source order after source-wide validation.
    fn next_trace(&mut self) -> Option<Result<AIPerfTrace, RecordedTraceError>> {
        match self {
            Self::Raw { documents, label } => {
                documents.next().map(|document| document.parse(label))
            }
            Self::Values(values) => values.next().map(parse_trace),
        }
    }
}

/// Resolve a load config into session documents.
///
/// Single-file and in-memory byte sources are decoded straight from their own
/// bytes. Directory, remote, and pre-parsed inline sources keep the shared
/// acquisition path so their framing, filtering, and diagnostics are unchanged.
async fn load_trace_documents(load: &LoadConfig) -> Result<TraceDocuments, RecordedTraceError> {
    match &load.source {
        DatasetSource::Path(path) if !path.is_dir() => {
            let label = path.display().to_string();
            let bytes = std::fs::read(path)
                .map_err(|error| RecordedTraceError(format!("{label}: {error}")))?;
            Ok(TraceDocuments::Raw {
                documents: parse_documents(Bytes::from(bytes), &label)?,
                label,
            })
        }
        DatasetSource::Bytes(bytes) | DatasetSource::InlineObject(bytes) => {
            let label = "in-memory aiperf trace".to_string();
            Ok(TraceDocuments::Raw {
                documents: parse_documents(bytes.clone(), &label)?,
                label,
            })
        }
        _ => Ok(TraceDocuments::Values(load_aiperf_documents(load).await?)),
    }
}

/// Flatten one session's `inference_calls` into normalized `RecordedRequest`s.
///
/// Calls are taken in file order (`aiperf.trace.v1` emits them time-sorted, and
/// its `previous_ref`/`compaction.prior_ref` are indices into that same order,
/// while `segment_refs`/`response_refs` index the segment pool). Each call's
/// prompt is the concatenation of its referenced
/// segments' block ids; per-block `(role, starts_message)` tags come straight
/// from the segment roles. `input_tokens` is the **exact** sum of the referenced
/// segments' token counts, and `block_lens` records each block's true length —
/// full `block_size` blocks plus each segment's partial-tail remainder — so the
/// reconstruction honors the real per-segment length rather than rounding every
/// tail up to a whole block.
fn flatten_trace(trace: &AIPerfTrace) -> Result<Vec<RecordedRequest>, RecordedTraceError> {
    let block_size = trace.block_size;
    let mut identities = assign_node_ids(trace);
    let mut requests = Vec::with_capacity(trace.calls.len());

    for (index, call) in trace.calls.iter().enumerate() {
        // The causal and response references are indices into this session's own
        // call and segment lists. An out-of-range value is a diagnostic, like an
        // out-of-range `segment_refs` entry: `identities.get`/`segments.get` would
        // return `None` and silently drop the node's recorded causal edge or
        // undercount its response, so the run would complete with a graph that
        // differs from the source. Reject them at the same seam so a malformed
        // record fails closed instead of lowering a silently different topology.
        for &response_ref in &call.response_refs {
            if response_ref >= trace.segments.len() {
                return Err(RecordedTraceError(format!(
                    "session {:?} call {index}: response_ref {response_ref} out of range",
                    trace.id
                )));
            }
        }
        for (field, reference) in [
            ("previous_ref", call.previous_ref),
            (
                "compaction.prior_ref",
                call.compaction
                    .as_ref()
                    .and_then(|compaction| compaction.prior_ref),
            ),
        ] {
            if let Some(parent) = reference
                && parent >= trace.calls.len()
            {
                return Err(RecordedTraceError(format!(
                    "session {:?} call {index}: {field} {parent} out of range",
                    trace.id
                )));
            }
        }
        // Validate every reference and size the three aligned vectors before
        // reserving anything. Summing unvalidated references let a small source
        // demand an arbitrary amount of memory, and the reservation ran before
        // the range and token checks, so a malformed trace aborted the process
        // instead of producing a diagnostic.
        let mut block_total = 0_usize;
        for &seg_ref in &call.segment_refs {
            let (segment, _) = validated_segment(trace, index, seg_ref, block_size)?;
            block_total = block_total
                .checked_add(segment.hash_ids.len())
                .ok_or_else(|| {
                    RecordedTraceError(format!(
                        "session {:?} call {index}: segment block count overflows usize",
                        trace.id
                    ))
                })?;
        }
        // Reserving the exact block count once replaces one growth
        // reallocation chain per vector; past the cap the vectors grow
        // normally rather than attempting one enormous allocation.
        let mut hash_ids = preallocated(block_total);
        let mut explicit_tags = preallocated(block_total);
        let mut block_lens = preallocated(block_total);
        let mut token_sum = 0_usize;
        for &seg_ref in &call.segment_refs {
            let (segment, tail) = validated_segment(trace, index, seg_ref, block_size)?;
            let blocks = segment.hash_ids.len();
            token_sum = token_sum.saturating_add(segment.tokens);
            for (block, id) in segment.hash_ids.iter().enumerate() {
                hash_ids.push(BlockHash::from(*id));
                explicit_tags.push(BlockTag::from_authored(&segment.role, block == 0));
                block_lens.push(if block + 1 == blocks {
                    tail
                } else {
                    block_size
                });
            }
        }
        // Exact reconstructed input length: `Σ segment.tokens == Σ block_lens`.
        let input_tokens = token_sum;
        let output_tokens = call.output_tokens.unwrap_or_else(|| {
            call.response_refs
                .iter()
                .filter_map(|&r| trace.segments.get(r))
                .map(|seg| seg.tokens)
                .sum()
        });

        let causal_parent_id = call
            .previous_ref
            .or_else(|| call.compaction.as_ref().and_then(|c| c.prior_ref))
            .and_then(|parent| {
                identities
                    .get(parent)
                    .map(|identity| identity.node_id.clone())
            });
        let async_ancestors = call
            .parent_agent_id
            .map(|parent| HashSet::from([parent.to_string()]))
            .unwrap_or_default();

        let mut adapter_metadata = BTreeMap::new();
        adapter_metadata.insert("recorded_input_tokens".into(), Value::from(token_sum));
        if let Some(kind) = &call.request_kind {
            adapter_metadata.insert("request_kind".into(), Value::String(kind.clone()));
        }
        if let Some(compaction) = &call.compaction {
            adapter_metadata.insert("compaction".into(), Value::Bool(true));
            if let Some(prior) = compaction.prior_segments {
                adapter_metadata.insert("compaction_prior_segments".into(), Value::from(prior));
            }
        }

        // `node_id` stays behind in the index (later calls resolve their causal
        // parent through it, in either direction), so it is copied out; the chain
        // id and turn counter are not needed again and move instead of cloning.
        let identity = &mut identities[index];
        let chain_id = std::mem::take(&mut identity.chain_id);
        let node_id = identity.node_id.clone();
        let turn_index = identity.turn;

        requests.push(RecordedRequest {
            node_id,
            chain_id,
            turn_index,
            order: index,
            hash_ids,
            input_tokens,
            output_tokens,
            start_seconds: call.ts_ms / 1_000.0,
            duration_seconds: call.e2e_latency_ms.unwrap_or(0.0) / 1_000.0,
            model: call.model.clone(),
            streaming: call.ttft_ms.is_some(),
            ttft_seconds: call.ttft_ms.map(|value| value / 1_000.0),
            causal_parent_id,
            async_ancestors,
            max_tokens: output_tokens.max(1),
            extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            adapter_metadata,
            explicit_tags: Some(explicit_tags),
            block_lens: Some(block_lens),
        });
    }

    if requests.is_empty() {
        return Err(RecordedTraceError(format!(
            "aiperf_trace session {:?} has no inference calls",
            trace.id
        )));
    }
    Ok(requests)
}

/// Largest block count preallocated for one call's aligned vectors.
///
/// The block count is NOT bounded by the segment pool: `segment_refs` may
/// repeat one segment arbitrarily, so a small pool can legitimately expand into
/// a very large prompt (`huge_multiplicity_segment_refs_error_instead_of_aborting` does exactly that). This cap
/// exists so such a trace gets no giant *upfront* reservation and grows normally
/// instead, which keeps a hostile trace from turning into one enormous
/// allocation at the reservation site while leaving ordinary traces fully
/// preallocated. Growth beyond the cap is unbounded.
const MAX_BLOCK_PREALLOC: usize = 1 << 20;

/// Reserve `total` elements when it is within [`MAX_BLOCK_PREALLOC`], else
/// start empty and let the vector grow.
fn preallocated<T>(total: usize) -> Vec<T> {
    if total <= MAX_BLOCK_PREALLOC {
        Vec::with_capacity(total)
    } else {
        Vec::new()
    }
}

/// Validate one referenced segment and return it with its tail block length.
///
/// The final block of a segment is a partial tail: its length is the remainder
/// `tokens - (blocks - 1) * block_size`, which must fall in `1..=block_size`
/// (i.e. `blocks == ceil(tokens / block_size)`). Every earlier block is a full
/// `block_size`. This preserves the segment's *exact* token count instead of
/// rounding the tail up to a whole block.
fn validated_segment(
    trace: &AIPerfTrace,
    call_index: usize,
    seg_ref: usize,
    block_size: usize,
) -> Result<(&AIPerfSegment, usize), RecordedTraceError> {
    let segment = trace.segments.get(seg_ref).ok_or_else(|| {
        RecordedTraceError(format!(
            "session {:?} call {call_index}: segment_ref {seg_ref} out of range",
            trace.id
        ))
    })?;
    let blocks = segment.hash_ids.len();
    if blocks == 0 {
        return Err(RecordedTraceError(format!(
            "session {:?} call {call_index}: segment {seg_ref} has no hash_ids",
            trace.id
        )));
    }
    let tail = segment
        .tokens
        .checked_sub(blocks.saturating_sub(1).saturating_mul(block_size))
        .filter(|tail| (1..=block_size).contains(tail))
        .ok_or_else(|| {
            RecordedTraceError(format!(
                "session {:?} call {call_index}: segment {seg_ref} has {} tokens \
                 inconsistent with {blocks} block(s) of size {block_size}",
                trace.id, segment.tokens
            ))
        })?;
    Ok((segment, tail))
}

/// One call's assigned identity: its `"{chain}:{turn}"` node id, the chain id it
/// was built from, and the turn counter that closes it.
struct NodeIdentity {
    node_id: String,
    chain_id: String,
    turn: usize,
}

/// Assign `"{chain}:{turn}"` node ids: `chain` = `agent_id` (else session id),
/// `turn` = per-chain counter in call order.
///
/// The chain id and turn counter are computed once here and carried on
/// [`NodeIdentity`], so the flatten pass neither rebuilds the chain id nor
/// re-parses the turn out of the formatted node id. The counter is keyed by the
/// numeric chain identity, which is exactly the key the chain id formats to: a
/// subagent whose hashed id equals the session id continues the same chain.
fn assign_node_ids(trace: &AIPerfTrace) -> Vec<NodeIdentity> {
    let mut turn_by_chain: HashMap<u64, usize> = HashMap::new();
    let mut identities = Vec::with_capacity(trace.calls.len());
    for call in &trace.calls {
        let chain = call.agent_id.unwrap_or(trace.session);
        let chain_id = match call.agent_id {
            Some(agent) => agent.to_string(),
            None => trace.id.clone(),
        };
        let turn = {
            let turn = turn_by_chain.entry(chain).or_insert(0);
            let assigned = *turn;
            *turn += 1;
            assigned
        };
        identities.push(NodeIdentity {
            node_id: format!("{chain_id}:{turn}"),
            chain_id,
            turn,
        });
    }
    identities
}

#[cfg(test)]
mod tests {
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::segment_store::program::PromptItem;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;

    use super::*;
    use aiperf_core::model::graph::model::LlmNode;

    /// The disabled diagnostic must not capture an instant: an unconditional
    /// `Instant::now()` here would read the host wall clock on every
    /// `aiperf.trace.v1` load, including virtual-clock runs.
    #[test]
    fn disabled_sub_phase_timing_reads_no_clock() {
        let mut timing = PhaseTiming::with_enabled(false);
        assert!(timing.mark.is_none());
        timing.phase("disabled");
        assert!(timing.mark.is_none());
    }

    fn config(records: Value) -> RecordedTraceInputConfig {
        RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(records)),
            root_limit: None,
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: crate::graph::recorded_trace::PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        }
    }

    #[test]
    fn hosted_acquisition_suppresses_ambient_timers_and_preserves_the_graph() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hosted_acquisition_suppresses_ambient_timers_and_preserves_the_graph"
            ),
            &[
                ("AIPERF_AIPERF_TRACE_TIMING", Some("1")),
                ("AIPERF_WEKA_TIMING", Some("1")),
                ("AIPERF_WEKA_LOWER_STATS", Some("1")),
            ],
        ) {
            return;
        }
        assert!(trace_timing_requested());
        let hosted_timing = PhaseTiming::new(true);
        assert!(!hosted_timing.enabled);
        assert!(hosted_timing.mark.is_none());
        let native_timing = PhaseTiming::new(false);
        assert!(native_timing.enabled);
        assert!(native_timing.mark.is_some());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut hosted_config = config(json!([session()]));
        hosted_config.suppress_preparation_timing = true;
        let hosted = runtime
            .block_on(compile_aiperf_trace_input(hosted_config, &tokenizer))
            .unwrap();
        let native = runtime
            .block_on(compile_aiperf_trace_input(
                config(json!([session()])),
                &tokenizer,
            ))
            .unwrap();
        assert_eq!(hosted.programs.len(), 1);
        assert_eq!(hosted.metadata.node_count, 2);
        assert_eq!(segment_payloads(&hosted), segment_payloads(&native));
        assert_eq!(
            serde_json::to_value(&hosted.programs[0].profiling.graph).unwrap(),
            serde_json::to_value(&native.programs[0].profiling.graph).unwrap(),
        );
    }

    /// The same loader configuration, with the session supplied as exact bytes.
    fn bytes_config(payload: Vec<u8>) -> RecordedTraceInputConfig {
        RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Bytes(payload.into())),
            ..config(Value::Null)
        }
    }

    fn node<'a>(bundle: &'a GraphInputBundle, node_id: &str) -> &'a LlmNode {
        bundle.programs[0].profiling.graph.nodes[node_id]
            .as_llm()
            .unwrap()
    }

    fn session() -> Value {
        json!({
            "schema": "aiperf.trace.v1",
            "session_id": 42,
            "block_size": 16,
            "source_metadata": {"provider": "anthropic", "generator": "x", "models": ["m"]},
            "hash_id_salt": 42,
            "time_anchor_ms": 0,
            "segments": [
                {"role": "system", "kind": ["system"], "hash_ids": [1, 2], "tokens": 32},
                {"role": "user", "kind": ["text"], "hash_ids": [3], "tokens": 16},
                {"role": "assistant", "kind": ["response"], "hash_ids": [4], "tokens": 16},
                {"role": "tool", "kind": ["tool_result"], "hash_ids": [5], "tokens": 16}
            ],
            "inference_calls": [
                {"ts": 0.0, "model": "m", "ttft_ms": 100.0, "e2e_latency_ms": 200.0,
                 "segment_refs": [0, 1], "response_ref": 2, "usage": {"output_tokens": 8}},
                {"ts": 1000.0, "model": "m", "ttft_ms": 120.0, "e2e_latency_ms": 210.0,
                 "segment_refs": [0, 1, 2, 3], "usage": {"output_tokens": 8}}
            ],
            "role_counts": {},
            "meta": {}
        })
    }

    fn prompt_handles(bundle: &GraphInputBundle, node_id: &str) -> Vec<Handle> {
        let graph = &bundle.programs[0].profiling.graph;
        let mut next = Some(node(bundle, node_id).program);
        let mut chain = Vec::new();
        while let Some(id) = next {
            chain.push(id);
            next = graph.programs.node(id).unwrap().prefix;
        }
        chain
            .into_iter()
            .rev()
            .flat_map(|id| graph.programs.own_items(id).unwrap())
            .map(|item| {
                let PromptItem::Seg(view) = item else {
                    panic!("recorded prompt message");
                };
                bundle
                    .segments
                    .handles()
                    .find(|handle| {
                        bundle.segments.node(*handle).and_then(|node| node.bytes) == Some(*view)
                    })
                    .unwrap()
            })
            .collect()
    }

    fn prompt_roles(bundle: &GraphInputBundle, node_id: &str) -> Vec<String> {
        prompt_handles(bundle, node_id)
            .into_iter()
            .map(|handle| {
                bundle
                    .segments
                    .required_node(handle)
                    .unwrap()
                    .role()
                    .unwrap()
                    .to_owned()
            })
            .collect()
    }

    /// Every pooled segment's `(role, token count, payload bytes)` in handle
    /// order. Handle order is the interning order, so this is the exact pool the
    /// load produced, not merely its contents.
    fn segment_payloads(bundle: &GraphInputBundle) -> Vec<(String, usize, Vec<u8>)> {
        bundle
            .segments
            .handles()
            .map(|handle| {
                let node = bundle.segments.required_node(handle).unwrap();
                (
                    node.role().unwrap_or_default().to_owned(),
                    node.token_count().unwrap_or(0),
                    node.bytes
                        .map(|view| bundle.segments.bytes(view).unwrap_or_default().to_vec())
                        .unwrap_or_default(),
                )
            })
            .collect()
    }

    /// A deterministic fold over everything a load produced: the trace ids, the
    /// node ids, each node's full encoding, and the pooled payloads in order.
    fn bundle_fold(bundle: &GraphInputBundle) -> u64 {
        fn fold(digest: &mut u64, bytes: &[u8]) {
            for byte in bytes {
                *digest ^= u64::from(*byte);
                *digest = digest.wrapping_mul(0x100_0000_01b3);
            }
        }
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        fold(&mut digest, &bundle.metadata.root_count.to_le_bytes());
        for program in &bundle.programs {
            fold(&mut digest, program.profiling.trace.id.as_bytes());
            for (node_id, node) in program.profiling.graph.nodes.iter() {
                fold(&mut digest, node_id.as_bytes());
                fold(&mut digest, &serde_json::to_vec(node).unwrap());
            }
        }
        for (role, tokens, payload) in segment_payloads(bundle) {
            fold(&mut digest, role.as_bytes());
            fold(&mut digest, &tokens.to_le_bytes());
            fold(&mut digest, &payload);
            fold(&mut digest, b"\0");
        }
        digest
    }

    /// Three sessions with distinct identities, as one JSONL source.
    fn multi_session_jsonl(ids: &[u64]) -> (Vec<u8>, Vec<Value>) {
        let mut jsonl = Vec::new();
        let mut sessions = Vec::new();
        for &id in ids {
            let mut records = session();
            records["session_id"] = json!(id);
            jsonl.extend(serde_json::to_vec(&records).unwrap());
            jsonl.push(b'\n');
            sessions.push(records);
        }
        (jsonl, sessions)
    }

    #[tokio::test]
    async fn multi_session_source_merges_the_pool_in_source_order() {
        // Sessions are lowered concurrently into private staging writers and
        // then merged. The merged pool must be exactly the concatenation of the
        // per-session pools in source order — the order a single shared writer
        // produced — not a completion order and not a trace-id order.
        let tokenizer = TiktokenTokenizer::builtin();
        // Source order deliberately differs from trace-id order, so a merge that
        // sorted by id instead of following the source is caught here.
        let (jsonl, sessions) = multi_session_jsonl(&[13, 7, 11]);
        let bundle = compile_aiperf_trace_input(bytes_config(jsonl), &tokenizer)
            .await
            .unwrap();
        assert_eq!(bundle.metadata.root_count, 3);

        let mut expected = Vec::new();
        for records in sessions {
            let single = compile_aiperf_trace_input(config(records), &tokenizer)
                .await
                .unwrap();
            expected.extend(segment_payloads(&single));
        }
        assert_eq!(segment_payloads(&bundle), expected);
    }

    #[tokio::test]
    async fn the_first_failing_session_in_source_order_is_the_reported_error() {
        // Two sessions in one batch both fail. The diagnostic must be the first
        // one in source order, so folding a batch's results cannot depend on
        // which worker finished first. The first session in source order carries
        // the larger id, so a fold that sorted by id would report the wrong one.
        //
        // Measured against mutants: collecting the batch as `Result<Vec<_>>`
        // instead of folding the per-item results in order does NOT break this
        // (rayon's indexed `Result` collect keeps the leftmost error). What it
        // guards is a fold that reorders results — a `par_bridge`, a map keyed by
        // index, or a reverse iteration.
        let mut first = session();
        first["session_id"] = json!(202);
        first["inference_calls"][0]["segment_refs"] = json!([99]);
        let mut second = session();
        second["session_id"] = json!(101);
        second["inference_calls"][0]["segment_refs"] = json!([98]);

        let mut jsonl = Vec::new();
        for records in [&first, &second] {
            jsonl.extend(serde_json::to_vec(records).unwrap());
            jsonl.push(b'\n');
        }
        let error = compile_aiperf_trace_input(bytes_config(jsonl), &TiktokenTokenizer::builtin())
            .await
            .err()
            .expect("both sessions are invalid");
        let message = error.to_string();
        assert!(message.contains("session \"202\""), "{message}");
        assert!(!message.contains("session \"101\""), "{message}");
    }

    #[test]
    fn loaded_graph_does_not_depend_on_the_pool_width() {
        // The fan-out is a scheduling decision: a one-thread pool and a wide
        // pool must produce the same pool, the same nodes and the same order.
        let (jsonl, _) = multi_session_jsonl(&[3, 5, 8, 13, 21, 34, 55, 89]);
        let load = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(compile_aiperf_trace_input(
                        bytes_config(jsonl.clone()),
                        &TiktokenTokenizer::builtin(),
                    ))
                    .unwrap()
            })
        };
        assert_eq!(bundle_fold(&load(1)), bundle_fold(&load(8)));
    }

    /// Sessions in the batch-boundary tests: more than one
    /// [`LOWER_BATCH_TRACES`] batch, so the outer loop must run twice.
    const BATCH_BOUNDARY_SESSIONS: u64 = 600;

    /// A JSONL source of `count` sessions with ids `0..count`.
    fn batch_boundary_source(count: u64) -> Vec<u8> {
        let ids: Vec<u64> = (0..count).collect();
        multi_session_jsonl(&ids).0
    }

    /// The trace ids a loaded bundle represents, as a set.
    fn trace_ids(bundle: &GraphInputBundle) -> HashSet<String> {
        bundle
            .programs
            .iter()
            .map(|program| program.profiling.trace.id.clone())
            .collect()
    }

    #[tokio::test]
    async fn a_source_spanning_more_than_one_batch_lowers_every_session() {
        // The whole new control flow is the outer loop over bounded batches.
        // Every other test uses at most eight sessions, so a regression that
        // stops after the first batch — an inverted `if batch.is_empty() {
        // break; }`, a misplaced `hit_root_limit` — would lower 512 of 600
        // sessions and still return a valid-looking bundle with
        // `root_count: 512`. This crosses the boundary and asserts coverage by
        // identity, not merely the count.
        assert!(
            BATCH_BOUNDARY_SESSIONS as usize > LOWER_BATCH_TRACES,
            "the fixture must cross a batch boundary"
        );
        let bundle = compile_aiperf_trace_input(
            bytes_config(batch_boundary_source(BATCH_BOUNDARY_SESSIONS)),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();

        assert_eq!(bundle.metadata.root_count, BATCH_BOUNDARY_SESSIONS as usize);
        let expected: HashSet<String> = (0..BATCH_BOUNDARY_SESSIONS)
            .map(|id| id.to_string())
            .collect();
        assert_eq!(trace_ids(&bundle), expected);
        // Two calls per session, so every session's nodes are present too.
        assert_eq!(
            bundle.metadata.node_count,
            BATCH_BOUNDARY_SESSIONS as usize * 2
        );
        for program in &bundle.programs {
            assert_eq!(
                program.profiling.graph.nodes.len(),
                2,
                "session {}",
                program.profiling.trace.id
            );
        }
    }

    #[tokio::test]
    async fn root_limit_truncates_across_a_batch_boundary() {
        // A limit above one batch: the first batch fills normally, the second
        // must be entered and stopped at the limit. A truncation that only
        // fires inside the batch that reaches `LOWER_BATCH_TRACES` would
        // return 512 instead of the requested 520, and the pre-boundary
        // limit=1 tests could not see it.
        let limit = LOWER_BATCH_TRACES + 8;
        let bundle = compile_aiperf_trace_input(
            RecordedTraceInputConfig {
                root_limit: Some(limit),
                ..bytes_config(batch_boundary_source(BATCH_BOUNDARY_SESSIONS))
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();

        assert_eq!(bundle.metadata.root_count, limit);
        // The first `limit` sessions in source order, by identity.
        let expected: HashSet<String> = (0..limit as u64).map(|id| id.to_string()).collect();
        assert_eq!(trace_ids(&bundle), expected);
        assert_eq!(bundle.metadata.node_count, limit * 2);
    }

    /// The sequential reference: the single-pass loop, lowering every session in
    /// source order into one shared writer. Handles are therefore the global interning coordinates the merged
    /// writer must reproduce.
    fn sequential_reference(sessions: &[Value], tokenizer: &dyn TextTokenizer) -> GraphInputBundle {
        let shared = CorpusShared::new(
            tokenizer,
            crate::graph::recorded_trace::PromptCorpus::Sonnet,
            42,
        )
        .unwrap();
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = Vec::with_capacity(sessions.len());
        let options = LoweringOptions {
            suppress_preparation_timing: false,
            use_concurrent: false,
            window_size: 0,
            idle_gap_cap_seconds: Some(60.0),
            source_is_single: false,
        };
        for records in sessions {
            let trace = parse_trace(records.clone()).unwrap();
            let lowered = lower_session(&trace, &shared, options, &mut store).unwrap();
            programs.push(GraphTraceProgram::static_graph(lowered.plan));
        }
        programs.sort_by(|left, right| left.profiling.trace.id.cmp(&right.profiling.trace.id));
        let node_count = programs
            .iter()
            .map(|program| program.profiling.graph.llm_node_count())
            .sum();
        GraphInputBundle {
            programs,
            segments: Arc::new(store.freeze().unwrap()),
            metadata: GraphInputMetadata {
                format: "aiperf_trace".into(),
                root_count: sessions.len(),
                node_count,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        }
    }

    /// Every node's prompt program resolved to the exact bytes it places, in
    /// program-chain order.
    ///
    /// The program arena's item views are the references `relocate_staged_plan`
    /// relocates into the published store, so resolving them through the
    /// bundle's own store is what proves the relocation landed on the same
    /// content rather than merely the same program identity.
    fn resolved_prompts(
        bundle: &GraphInputBundle,
        program: &GraphTraceProgram,
    ) -> Vec<(String, Vec<Vec<u8>>)> {
        let graph = &program.profiling.graph;
        let mut resolved = Vec::new();
        for (node_id, node) in graph.nodes.iter() {
            let Some(llm) = node.as_llm() else {
                continue;
            };
            let mut next = Some(llm.program);
            let mut chain = Vec::new();
            while let Some(id) = next {
                chain.push(id);
                next = graph.programs.node(id).unwrap().prefix;
            }
            let bytes = chain
                .into_iter()
                .rev()
                .flat_map(|id| graph.programs.own_items(id).unwrap())
                .map(|item| {
                    let PromptItem::Seg(view) = item else {
                        panic!("recorded prompt message");
                    };
                    bundle.segments.bytes(*view).unwrap().to_vec()
                })
                .collect();
            resolved.push((node_id.clone(), bytes));
        }
        resolved
    }

    #[tokio::test]
    async fn parallel_merge_matches_the_sequential_reference_node_for_node() {
        // The fan-out is a scheduling decision, so the merged plan must be the
        // sequential plan. `loaded_graph_does_not_depend_on_the_pool_width`
        // compares two *parallel* pools, so it cannot see a relocation
        // difference. This compares the merged nodes — program ids and the
        // relocated program views — against the sequential single-pass
        // reference byte for byte, and the pooled content in interning order.
        let (jsonl, sessions) = multi_session_jsonl(&[13, 7, 11, 5, 3]);
        let tokenizer = TiktokenTokenizer::builtin();
        let parallel = compile_aiperf_trace_input(bytes_config(jsonl), &tokenizer)
            .await
            .unwrap();
        let sequential = sequential_reference(&sessions, &tokenizer);

        assert_eq!(parallel.programs.len(), sequential.programs.len());
        for (merged, reference) in parallel.programs.iter().zip(&sequential.programs) {
            assert_eq!(merged.profiling.trace.id, reference.profiling.trace.id);
            assert_eq!(
                serde_json::to_vec(&merged.profiling.graph.nodes).unwrap(),
                serde_json::to_vec(&reference.profiling.graph.nodes).unwrap(),
                "nodes differ for session {}",
                merged.profiling.trace.id
            );
            assert_eq!(
                resolved_prompts(&parallel, merged),
                resolved_prompts(&sequential, reference),
                "relocated prompt content differs for session {}",
                merged.profiling.trace.id
            );
        }
        // The relocated handles resolve to the same pooled content, in the same
        // interning order.
        assert_eq!(segment_payloads(&parallel), segment_payloads(&sequential));
    }

    #[tokio::test]
    async fn lowers_calls_with_flattened_hash_ids_and_timing() {
        let bundle = compile_aiperf_trace_input(config(session()), &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        assert_eq!(bundle.metadata.format, "aiperf_trace");
        let graph = &bundle.programs[0].profiling.graph;
        assert_eq!(graph.nodes.len(), 2);
        // streaming + model carried through; call 1 continues call 0's prefix.
        assert!(graph.nodes["42:1"].as_llm().unwrap().streaming);
        assert_eq!(graph.nodes["42:0"].as_llm().unwrap().metadata["model"], "m");
        assert_eq!(
            graph.nodes["42:0"].as_llm().unwrap().metadata["arrival_offset_us"],
            0
        );
        assert_eq!(
            graph.nodes["42:1"].as_llm().unwrap().metadata["arrival_offset_us"],
            1_000_000
        );
    }

    #[tokio::test]
    async fn explicit_segment_roles_drive_the_pool_verbatim() {
        // The heuristic path can only ever emit user/assistant; our ground-truth
        // system + tool roles must survive into the compiled messages exactly.
        let bundle = compile_aiperf_trace_input(config(session()), &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        assert_eq!(prompt_roles(&bundle, "42:0"), ["system", "user"]);
        assert_eq!(
            prompt_roles(&bundle, "42:1"),
            ["system", "user", "assistant", "tool"]
        );
    }

    fn prompt_token_counts(bundle: &GraphInputBundle, node_id: &str) -> Vec<usize> {
        prompt_handles(bundle, node_id)
            .into_iter()
            .map(|handle| {
                bundle
                    .segments
                    .required_node(handle)
                    .unwrap()
                    .token_count()
                    .unwrap()
            })
            .collect()
    }

    #[tokio::test]
    async fn partial_tail_segments_materialize_exact_token_counts() {
        // block_size 16; token counts are deliberately NOT multiples of 16, so
        // every segment ends on a partial tail. Each must materialize at its exact
        // length — 40 -> 16+16+8, NOT rounded up to a full 3*16 = 48.
        let records = json!({
            "schema": "aiperf.trace.v1", "session_id": 7, "block_size": 16,
            "segments": [
                {"role": "system", "hash_ids": [1, 2, 3], "tokens": 40},
                {"role": "user", "hash_ids": [4], "tokens": 10},
                {"role": "assistant", "hash_ids": [5], "tokens": 12},
                {"role": "tool", "hash_ids": [6], "tokens": 9}
            ],
            "inference_calls": [
                {"ts": 0.0, "model": "m", "segment_refs": [0, 1],
                 "response_ref": 2, "usage": {"output_tokens": 5}},
                {"ts": 1000.0, "model": "m", "segment_refs": [0, 1, 2, 3],
                 "previous_ref": 0, "usage": {"output_tokens": 5}}
            ]
        });
        let bundle = compile_aiperf_trace_input(config(records), &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        // Per-message counts are the true segment token counts, partial tails intact.
        assert_eq!(prompt_token_counts(&bundle, "7:0"), [40, 10]);
        assert_eq!(prompt_token_counts(&bundle, "7:1"), [40, 10, 12, 9]);
        // Reported ISL is the exact sum (50 / 71), not the block-rounded
        // 4*16 = 64 / 6*16 = 96.
        assert_eq!(
            prompt_token_counts(&bundle, "7:0").iter().sum::<usize>(),
            50
        );
        assert_eq!(
            prompt_token_counts(&bundle, "7:1").iter().sum::<usize>(),
            71
        );
        // The shared-prefix messages still dedup to the same pooled handles across
        // calls (identical bytes => a KV cache hits), partial tail and all.
        let handles = |id: &str| prompt_handles(&bundle, id);
        let (call0, call1) = (handles("7:0"), handles("7:1"));
        assert_eq!(call0, call1[..call0.len()]);
    }

    #[tokio::test]
    async fn response_refs_sum_multiple_segments_into_output_tokens() {
        // A response spanning two pooled segments (assistant text + a tool-call
        // segment): output tokens is their sum, not just the first.
        let records = json!({
            "schema": "aiperf.trace.v1", "session_id": 9, "block_size": 16,
            "segments": [
                {"role": "user", "hash_ids": [1], "tokens": 10},
                {"role": "assistant", "hash_ids": [2], "tokens": 12},
                {"role": "assistant", "hash_ids": [3], "tokens": 7}
            ],
            "inference_calls": [
                {"ts": 0.0, "model": "m", "segment_refs": [0],
                 "response_refs": [1, 2], "usage": {}}
            ]
        });
        let bundle = compile_aiperf_trace_input(config(records), &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        // `max_tokens` equals both response segments: 12 + 7 = 19.
        assert_eq!(node(&bundle, "9:0").max_tokens, Some(19));
    }

    #[tokio::test]
    async fn subagent_call_forms_its_own_chain() {
        let mut records = session();
        // Tag call 1 as a subagent turn: its own chain + an async ancestor.
        records["inference_calls"][1]["agent_id"] = json!(777);
        records["inference_calls"][1]["parent_agent_id"] = json!(42);
        let bundle = compile_aiperf_trace_input(config(records), &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        let graph = &bundle.programs[0].profiling.graph;
        assert!(graph.nodes.contains_key("42:0"));
        assert!(graph.nodes.contains_key("777:0"));
    }

    #[tokio::test]
    async fn exact_byte_sources_load_the_same_graph_as_inline_values() {
        // The file and in-memory byte sources decode each document straight from
        // its own text instead of from a `Value` tree; every framing the format
        // accepts must still produce exactly the inline-loaded graph.
        let records = session();
        let tokenizer = TiktokenTokenizer::builtin();
        let inline = compile_aiperf_trace_input(config(records.clone()), &tokenizer)
            .await
            .unwrap();
        let object = serde_json::to_vec(&records).unwrap();

        for (label, payload) in [
            ("whole object", object.clone()),
            (
                "single-element array",
                serde_json::to_vec(&[records]).unwrap(),
            ),
        ] {
            let bundle = compile_aiperf_trace_input(bytes_config(payload), &tokenizer)
                .await
                .unwrap();
            assert_eq!(
                bundle.metadata.node_count, inline.metadata.node_count,
                "{label}"
            );
            assert_eq!(
                prompt_roles(&bundle, "42:0"),
                prompt_roles(&inline, "42:0"),
                "{label}"
            );
            assert_eq!(
                prompt_roles(&bundle, "42:1"),
                prompt_roles(&inline, "42:1"),
                "{label}"
            );
            assert_eq!(
                prompt_token_counts(&bundle, "42:1"),
                prompt_token_counts(&inline, "42:1"),
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn jsonl_byte_source_loads_every_session_on_its_own_line() {
        let mut second = session();
        second["session_id"] = json!(43);
        let mut jsonl = serde_json::to_vec(&session()).unwrap();
        jsonl.push(b'\n');
        jsonl.extend(serde_json::to_vec(&second).unwrap());
        jsonl.push(b'\n');

        let bundle = compile_aiperf_trace_input(bytes_config(jsonl), &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        assert_eq!(bundle.metadata.root_count, 2);
        assert_eq!(bundle.metadata.node_count, 4);
        let mut trace_ids: Vec<&str> = bundle
            .programs
            .iter()
            .map(|program| program.profiling.trace.id.as_str())
            .collect();
        trace_ids.sort_unstable();
        assert_eq!(trace_ids, ["42", "43"]);
    }

    #[tokio::test]
    async fn exact_byte_source_rejects_unknown_top_level_keys() {
        let mut records = session();
        records["surprise"] = json!(true);
        let error = compile_aiperf_trace_input(
            bytes_config(serde_json::to_vec(&records).unwrap()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("a byte source must stay strictly parsed");
        assert!(error.to_string().contains("unknown field"), "{error}");
    }

    #[tokio::test]
    async fn pretty_printed_schema_error_is_an_object_error_not_a_jsonl_one() {
        // A single pretty-printed object is not a JSONL corpus. Its schema
        // failure must be reported as an object failure; re-framing it as lines
        // reports the leading `{` as `invalid JSON line 1: EOF`.
        let mut records = session();
        records["block_size"] = json!("sixteen");
        let error = compile_aiperf_trace_input(
            bytes_config(serde_json::to_vec_pretty(&records).unwrap()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("a schema error must be rejected");
        let message = error.to_string();
        assert!(
            message.contains("invalid aiperf.trace.v1 object"),
            "{message}"
        );
        assert!(!message.contains("invalid JSON line"), "{message}");
    }

    #[tokio::test]
    async fn duplicate_keys_keep_the_last_value_on_every_source_kind() {
        // The format's `Value` projection has always collapsed a repeated key to
        // its last occurrence, so a raw byte source must accept the same document
        // instead of rejecting it because a derived decoder sees the duplicate.
        // The duplicate is both top-level and nested in a segment.
        let payload = br#"{"schema":"aiperf.trace.v1","session_id":41,"block_size":16,
            "segments":[{"role":"system","hash_ids":[1],"tokens":16,"role":"user"}],
            "session_id":42,
            "inference_calls":[{"ts":0.0,"segment_refs":[0],"usage":{}}]}"#;
        let bundle = compile_aiperf_trace_input(
            bytes_config(payload.to_vec()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .expect("a repeated key is accepted with the last value winning");

        // The identical document with the duplicates collapsed, supplied as an
        // inline value, must compile to the same graph.
        let collapsed = json!({
            "schema": "aiperf.trace.v1", "session_id": 42, "block_size": 16,
            "segments": [{"role": "user", "hash_ids": [1], "tokens": 16}],
            "inference_calls": [{"ts": 0.0, "segment_refs": [0], "usage": {}}]
        });
        let inline = compile_aiperf_trace_input(config(collapsed), &TiktokenTokenizer::builtin())
            .await
            .unwrap();

        assert_eq!(bundle.programs[0].profiling.trace.id, "42");
        assert_eq!(prompt_roles(&bundle, "42:0"), ["user"]);
        assert_eq!(bundle.metadata.node_count, inline.metadata.node_count);
        assert_eq!(prompt_roles(&bundle, "42:0"), prompt_roles(&inline, "42:0"));
    }

    #[tokio::test]
    async fn jsonl_lines_past_the_root_limit_are_still_syntax_checked() {
        // Truncation skips decoding, not framing: a malformed trailing line is a
        // malformed source, rejected before the lazy decode.
        let mut jsonl = serde_json::to_vec(&session()).unwrap();
        jsonl.push(b'\n');
        jsonl.extend_from_slice(b"{\"schema\":");
        let error = compile_aiperf_trace_input(
            RecordedTraceInputConfig {
                root_limit: Some(1),
                ..bytes_config(jsonl)
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("a malformed line past the root limit must be rejected");
        assert!(error.to_string().contains("invalid JSON line 2"), "{error}");

        // The same truncation over a well-formed corpus still truncates.
        let mut second = session();
        second["session_id"] = json!(43);
        let mut valid = serde_json::to_vec(&session()).unwrap();
        valid.push(b'\n');
        valid.extend(serde_json::to_vec(&second).unwrap());
        valid.push(b'\n');
        let bundle = compile_aiperf_trace_input(
            RecordedTraceInputConfig {
                root_limit: Some(1),
                ..bytes_config(valid)
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
        assert_eq!(bundle.metadata.root_count, 1);
        assert_eq!(bundle.programs[0].profiling.trace.id, "42");
    }

    #[tokio::test]
    async fn jsonl_schema_errors_keep_the_object_diagnostic() {
        // A JSONL line that is well-formed JSON but not a valid session is a
        // schema failure: it must carry the same `invalid aiperf.trace.v1 object`
        // diagnostic as the other framings, not the line framing message.
        let mut jsonl = serde_json::to_vec(&session()).unwrap();
        jsonl.push(b'\n');
        jsonl.extend_from_slice(b"{\"schema\":\"aiperf.trace.v1\",\"session_id\":43}\n");
        let error = compile_aiperf_trace_input(bytes_config(jsonl), &TiktokenTokenizer::builtin())
            .await
            .err()
            .expect("a schema-invalid line must be rejected");
        let message = error.to_string();
        assert!(
            message.contains("invalid aiperf.trace.v1 object"),
            "{message}"
        );
        assert!(!message.contains("invalid JSON line"), "{message}");
    }

    #[tokio::test]
    async fn jsonl_reports_a_later_syntax_error_before_an_early_schema_error() {
        // The base validates the entire source before schema conversion.
        let mut jsonl = serde_json::to_vec(&session()).unwrap();
        jsonl.push(b'\n');
        jsonl.extend_from_slice(b"{\"schema\":\"aiperf.trace.v1\",\"session_id\":43}\n");
        jsonl.extend_from_slice(b"{\"schema\":");
        let error = compile_aiperf_trace_input(bytes_config(jsonl), &TiktokenTokenizer::builtin())
            .await
            .err()
            .expect("the later syntax error must be reported");
        let message = error.to_string();
        assert!(message.contains("invalid JSON line 3"), "{message}");
        assert!(
            !message.contains("invalid aiperf.trace.v1 object"),
            "{message}"
        );
    }

    #[tokio::test]
    async fn jsonl_reports_a_later_syntax_error_before_a_duplicate_session_id() {
        // The base validates the entire source before duplicate detection.
        let mut jsonl = serde_json::to_vec(&session()).unwrap();
        jsonl.push(b'\n');
        jsonl.extend(serde_json::to_vec(&session()).unwrap());
        jsonl.push(b'\n');
        jsonl.extend_from_slice(b"{\"schema\":");
        let error = compile_aiperf_trace_input(bytes_config(jsonl), &TiktokenTokenizer::builtin())
            .await
            .err()
            .expect("the later syntax error must be reported");
        let message = error.to_string();
        assert!(message.contains("invalid JSON line 3"), "{message}");
        assert!(!message.contains("duplicate session id"), "{message}");
    }

    #[tokio::test]
    async fn out_of_f64_range_numbers_are_rejected_in_ignored_fields() {
        // Unused fields retain the base Value reader's numeric validation.
        let payload = br#"{"schema":"aiperf.trace.v1","session_id":7,"block_size":16,"segments":[{"role":"user","hash_ids":[1],"tokens":16}],"inference_calls":[{"ts":0.0,"segment_refs":[0],"usage":{}}],"meta":{"huge":1e400},"role_counts":{"user":1e400}}"#;
        let error = compile_aiperf_trace_input(
            bytes_config(payload.to_vec()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("an out-of-f64-range number in an ignored field must be rejected");
        assert!(error.to_string().contains("number out of range"), "{error}");
    }

    #[tokio::test]
    async fn out_of_f64_range_numbers_past_the_root_limit_are_rejected() {
        // root_limit skips semantic conversion, not Value-equivalent validation.
        let mut jsonl = serde_json::to_vec(&session()).unwrap();
        jsonl.push(b'\n');
        jsonl.extend_from_slice(
            b"{\"schema\":\"aiperf.trace.v1\",\"session_id\":43,\"block_size\":16,\
              \"segments\":[],\"inference_calls\":[],\"meta\":{\"huge\":1e400}}\n",
        );
        let error = compile_aiperf_trace_input(
            RecordedTraceInputConfig {
                root_limit: Some(1),
                ..bytes_config(jsonl)
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("an out-of-f64-range number past the root limit must be rejected");
        assert!(error.to_string().contains("invalid JSON line 2"), "{error}");
        assert!(error.to_string().contains("number out of range"), "{error}");
    }

    #[tokio::test]
    async fn root_limit_skips_schema_but_not_value_validation_in_each_framing() {
        let first = serde_json::to_string(&session()).unwrap();
        let deep = format!("{}0{}", "[".repeat(128), "]".repeat(128));
        for tail in [
            "{}",
            r#"{"meta":"\uD800"}"#,
            r#"{"\uDC00":0}"#,
            deep.as_str(),
        ] {
            let is_valid = serde_json::from_str::<Value>(tail).is_ok();
            for source in [format!("{first}\n{tail}\n"), format!("[{first},{tail}]")] {
                let result = compile_aiperf_trace_input(
                    RecordedTraceInputConfig {
                        root_limit: Some(1),
                        ..bytes_config(source.into_bytes())
                    },
                    &TiktokenTokenizer::builtin(),
                )
                .await;
                assert_eq!(result.is_ok(), is_valid, "tail {tail}");
                if let Ok(bundle) = result {
                    assert_eq!(bundle.metadata.root_count, 1);
                }
            }
        }
    }

    #[tokio::test]
    async fn huge_multiplicity_segment_refs_error_instead_of_aborting() {
        // A tiny source that expands to an enormous prompt: one segment with a
        // million hash ids and zero tokens, referenced a million times. Summing
        // the unvalidated references asked the allocator for ~16 TB before the
        // token-consistency check could reject it, so the process aborted in
        // `handle_alloc_error` instead of reporting a validation error.
        const COUNT: usize = 1_000_000;
        let hash_ids = vec!["1"; COUNT].join(",");
        let segment_refs = vec!["0"; COUNT].join(",");
        let payload = format!(
            "{{\"schema\":\"aiperf.trace.v1\",\"session_id\":5,\"block_size\":16,\
              \"segments\":[{{\"role\":\"user\",\"hash_ids\":[{hash_ids}],\"tokens\":0}}],\
              \"inference_calls\":[{{\"ts\":0.0,\"segment_refs\":[{segment_refs}],\
              \"usage\":{{}}}}]}}"
        );
        let error = compile_aiperf_trace_input(
            bytes_config(payload.into_bytes()),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .err()
        .expect("a malformed trace must produce a diagnostic, never an abort");
        assert!(error.to_string().contains("inconsistent"), "{error}");
    }

    #[tokio::test]
    async fn out_of_range_first_segment_ref_is_a_diagnostic() {
        let records = json!({
            "schema": "aiperf.trace.v1", "session_id": 6, "block_size": 16,
            "segments": [{"role": "user", "hash_ids": [1], "tokens": 16}],
            "inference_calls": [{"ts": 0.0, "segment_refs": [9], "usage": {}}]
        });
        let error = compile_aiperf_trace_input(config(records), &TiktokenTokenizer::builtin())
            .await
            .err()
            .expect("an out-of-range reference must be rejected");
        assert!(error.to_string().contains("out of range"), "{error}");
    }

    /// A causal or response reference outside its list must not be dropped by
    /// `identities.get`/`segments.get`, which would silently lose the node's
    /// recorded edge (or undercount its response) and complete the run with a
    /// graph that differs from the source. Each is the same diagnostic an
    /// out-of-range `segment_refs` entry produces.
    #[tokio::test]
    async fn out_of_range_causal_and_response_refs_are_diagnostics() {
        let cases = [
            (
                "previous_ref",
                json!({"ts": 1000.0, "segment_refs": [0], "previous_ref": 9,
                       "usage": {"output_tokens": 4}}),
            ),
            (
                "compaction.prior_ref",
                json!({"ts": 1000.0, "segment_refs": [0],
                       "compaction": {"prior_ref": 9},
                       "usage": {"output_tokens": 4}}),
            ),
            (
                "response_ref",
                json!({"ts": 1000.0, "segment_refs": [0], "response_ref": 9,
                       "usage": {}}),
            ),
        ];
        for (field, second_call) in cases {
            let records = json!({
                "schema": "aiperf.trace.v1", "session_id": 8, "block_size": 16,
                "segments": [{"role": "user", "hash_ids": [1], "tokens": 16}],
                "inference_calls": [
                    {"ts": 0.0, "segment_refs": [0], "usage": {"output_tokens": 4}},
                    second_call,
                ]
            });
            let error = compile_aiperf_trace_input(config(records), &TiktokenTokenizer::builtin())
                .await
                .err()
                .unwrap_or_else(|| panic!("{field} out of range must be rejected"));
            let message = error.to_string();
            assert!(message.contains(field), "{field}: {message}");
            assert!(message.contains("out of range"), "{field}: {message}");
        }
    }
}
