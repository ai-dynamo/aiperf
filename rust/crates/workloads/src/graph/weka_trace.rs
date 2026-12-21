// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native WEKA trace compiler.

/// WEKA schema recognition and replay parsing.
pub mod weka {
    pub mod schema;
}
/// TraceLab schema recognition and recorded trace conversion.
pub mod tracelab;

mod load_stats;

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use rayon::prelude::*;
use serde_json::Value;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::segment_store::program::ProgramBuilder;
use aiperf_core::segment_store::{AdoptionSource, LayeredSegmentBuilder, LayeredSegmentStore};

use crate::graph::recorded_trace::content::CorpusShared;
use crate::graph::recorded_trace::source::{SourcedDocument, load_weka_documents};
use crate::graph::recorded_trace::trie::{
    IdleWarpMode, RecordedGraphLowering, RecordedRequest, graph_plan, lower_recorded_graph,
};
use crate::graph::recorded_trace::weka_timestamps::{
    WekaResolvedBasis, WekaTimestampResolution, WekaTimestampScan,
    canonicalize_subagent_inner_timestamps,
};
use crate::graph::recorded_trace::{
    RecordedTraceError, RecordedTraceInputConfig, rejected_peak_context_error, relocate_staged_plan,
};
use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata, GraphInputWarning};
use aiperf_core::model::graph::model::{ExecutableGraphNode, GraphTracePlan, GraphTraceProgram};
#[cfg(test)]
use weka::schema::parse_trace;
use weka::schema::{WekaEntry, WekaTrace};

/// Packing chunk target for the per-trace staging writer.
///
/// The staging writer's chunks are internal scratch: they are sealed, imported
/// into the merged writer and dropped. A trace stages far less than the 1 MiB
/// standard target, so the target is sized to keep a typical trace in one or
/// two chunks instead of reserving a megabyte per trace.
const STAGING_CHUNK_TARGET_BYTES: usize = 128 * 1024;

pub use tracelab::compile_tracelab_trace_input;

/// Name of the environment variable gating WEKA trace-compile phase timing
/// diagnostics.
///
/// @env type: presence
/// @env default: unset (timing diagnostics disabled)
/// @env description: Presence-only switch that enables `tracing::debug!` phase-timing diagnostics while compiling a WEKA trace into a graph input bundle.
pub(crate) const WEKA_TIMING_ENV: &str = "AIPERF_WEKA_TIMING";

/// Reads [`WEKA_TIMING_ENV`] without caching, so unit tests can exercise the
/// presence check directly.
fn weka_timing_requested() -> bool {
    aiperf_core::env::read_raw_os(WEKA_TIMING_ENV).is_some()
}

/// Parse, select, reconstruct, and lower a WEKA source exactly once.
pub async fn compile_weka_trace_input(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
) -> Result<GraphInputBundle, RecordedTraceError> {
    compile_weka_trace_input_with_source(config, tokenizer, "WEKA source").await
}

/// [`compile_weka_trace_input`] with the product load-phase recorder attached.
///
/// The phases recorded here are the same ones the `AIPERF_WEKA_TIMING`
/// diagnostics name (`load_documents`, `parse_traces`,
/// `normalize_timestamps`, `build_corpus`, `parallel_lower`, `merge_pools`),
/// so a receipt and the existing debug output share one vocabulary. `None`
/// records nothing and changes no behavior.
pub async fn compile_weka_trace_input_timed(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<GraphInputBundle, RecordedTraceError> {
    compile_weka_trace_input_with_source_timed(config, tokenizer, "WEKA source", timing).await
}

pub(crate) async fn compile_weka_trace_input_with_source(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
    selection_source: &str,
) -> Result<GraphInputBundle, RecordedTraceError> {
    compile_weka_trace_input_with_source_timed(config, tokenizer, selection_source, None).await
}

pub(crate) async fn compile_weka_trace_input_with_source_timed(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
    selection_source: &str,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<GraphInputBundle, RecordedTraceError> {
    config.validate()?;
    // Decode the loader options before the source is acquired. A bad option
    // must not cost a remote fetch or a multi-gigabyte read before it is
    // reported, and the shared tail receives the decoded value so the option
    // bag is read exactly once.
    let options = WekaLoaderOptions::parse(&config)?;
    let timing = timing.filter(|_| !config.suppress_preparation_timing);
    let suppress_preparation_timing = config.suppress_preparation_timing;
    let debug_timing = !suppress_preparation_timing && weka_timing_requested();
    let clock = || std::time::Instant::now();
    // Diagnostics only: with the switch unset or hosted preparation suppressing
    // timing, no instant is read.
    let mut mark = debug_timing.then(clock);
    let mut recorded_mark = timing.map(|timing| timing.mark());
    macro_rules! phase {
        ($label:expr) => {
            if let (Some(recorder), Some(previous)) = (timing, recorded_mark) {
                #[allow(unused_assignments)]
                {
                    recorded_mark = Some(recorder.record($label, previous));
                }
            }
            if debug_timing && let Some(previous) = mark {
                let now = clock();
                tracing::debug!(
                    phase = $label,
                    elapsed = ?now.duration_since(previous),
                    "weka trace-lowering phase timing"
                );
                #[allow(unused_assignments)]
                {
                    mark = Some(now);
                }
            }
        };
    }

    let documents = load_weka_documents(&config.load).await?;
    if documents.is_empty() {
        return Err(RecordedTraceError("WEKA source contains no traces".into()));
    }
    // Single vs multi is a document-count property, never a source-variant
    // property: inline `records` reach here as `\n`-delimited Bytes so wide
    // hash ids never round-trip through `f64`, a whole JSONL corpus can live
    // in one file (the published `semianalysisai/cc-traces-weka-*`
    // `traces.jsonl` shape), and a directory can hold exactly one trace. The
    // count decides only `plan.trace.graph_ref` below; it no
    // longer gates selection.
    let source_is_single = documents.len() == 1;
    phase!("load_documents");
    // Filter-then-cap runs whenever a cap is authored, with no corpus-count
    // condition: skipping selection for a one-document source would silently
    // admit a lone over-cap trace. Configured filters are applied before
    // admission, and an eligible pool that cannot satisfy the request fails
    // clearly at load time. The pinned oracle behaves the same
    // way for any file-backed source; the selector itself has no count check.
    let selection_enabled = config.root_limit.is_some() || config.max_context_length.is_some();
    // An authored cap that cannot truncate the corpus actually acquired, with no
    // context filter, leaves selection nothing to drop and no early stop to
    // take. The product path sets `root_limit` from `--num-dataset-entries` and
    // bounds the Hugging Face fetch by the same value, so a full-corpus
    // `entries` run lands here: the sequential scan would decode every document
    // in source order, in one thread, to reject none of them. The cap is
    // compared against the acquired document count rather than assumed from the
    // source variant, because a file-backed source keeps every row it read.
    let selection_is_noop = selection_is_noop(&config, documents.len());

    // A root/context cap that can still truncate is order-dependent and must
    // stop before decoding unselected documents, so it stays a sequential scan.
    // A no-op selection still emits its once-per-compile summary, so it parses
    // in parallel and reports the same six fields. Otherwise the whole source is
    // taken and every document parses in parallel.
    if !suppress_preparation_timing {
        load_stats::reset();
    }
    let parsed = if selection_is_noop {
        select_all_traces_parallel(&documents, &config, selection_source)?.0
    } else if selection_enabled {
        select_traces_sequential(&documents, &config, selection_source)?.0
    } else {
        parse_all_traces_parallel(&documents, config.suppress_preparation_timing)?
    };
    if parsed.is_empty() {
        return Err(RecordedTraceError(
            "WEKA selection rejected every trace".into(),
        ));
    }
    phase!("parse_traces");
    if !suppress_preparation_timing && let Some(report) = load_stats::report() {
        tracing::debug!("{report}");
    }
    compile_parsed_traces_timed(
        config,
        tokenizer,
        parsed,
        source_is_single,
        selection_source,
        PhaseTiming {
            recorder: timing,
            mark_ns: recorded_mark,
        },
        options,
    )
    .await
}

/// Compile a corpus a format already decoded into the WEKA trace shape.
///
/// A format that converts recorded rows into this schema itself (TraceLab) hands
/// the typed traces over here instead of rendering them to a `Value` wire, which
/// the shared compiler would only decode again. Selection still runs, because a
/// root/context cap is a loader contract and not a property of how the corpus
/// was acquired.
async fn compile_weka_trace_input_from_traces(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
    traces: Vec<WekaTrace>,
    selection_source: &str,
    options: WekaLoaderOptions,
) -> Result<GraphInputBundle, RecordedTraceError> {
    config.validate()?;
    if traces.is_empty() {
        return Err(RecordedTraceError("WEKA source contains no traces".into()));
    }
    // Only native preparation owns process-wide parse diagnostics; hosted
    // acquisition must leave an earlier native load's totals untouched.
    if !config.suppress_preparation_timing {
        load_stats::reset();
    }
    // Document count decides only `plan.trace.graph_ref`, and it is a
    // pre-selection property in the document path, so it is measured here
    // before the cap can drop traces.
    let source_is_single = traces.len() == 1;
    let parsed = select_converted_traces(traces, &config, selection_source)?;
    if parsed.is_empty() {
        return Err(RecordedTraceError(
            "WEKA selection rejected every trace".into(),
        ));
    }
    compile_parsed_traces_timed(
        config,
        tokenizer,
        parsed,
        source_is_single,
        selection_source,
        PhaseTiming {
            recorder: None,
            mark_ns: None,
        },
        options,
    )
    .await
}

/// The two optional timing handles a caller threads into the shared lowering
/// tail: the recorder itself, and the mark already taken before the source was
/// acquired. Bundled so the tail stays inside the argument limit.
struct PhaseTiming<'a> {
    recorder: Option<&'a crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    mark_ns: Option<u64>,
}

/// Normalize, lower, and merge one already-selected corpus.
///
/// Seven inputs is at the lint's limit; the neighbouring lowering inputs are
/// bundled rather than split further.
#[allow(clippy::too_many_arguments)]
async fn compile_parsed_traces_timed(
    config: RecordedTraceInputConfig,
    tokenizer: &dyn TextTokenizer,
    mut parsed: Vec<WekaTrace>,
    source_is_single: bool,
    selection_source: &str,
    timing: PhaseTiming<'_>,
    options: WekaLoaderOptions,
) -> Result<GraphInputBundle, RecordedTraceError> {
    let mut recorded_mark = timing.mark_ns;
    let timing = timing.recorder;
    let suppress_preparation_timing = config.suppress_preparation_timing;
    let debug_timing = !suppress_preparation_timing && weka_timing_requested();
    let clock = || std::time::Instant::now();
    // Diagnostics only: with the switch unset or hosted preparation suppressing
    // timing, no instant is read.
    let mut mark = debug_timing.then(clock);
    macro_rules! phase {
        ($label:expr) => {
            if let (Some(recorder), Some(previous)) = (timing, recorded_mark) {
                #[allow(unused_assignments)]
                {
                    recorded_mark = Some(recorder.record($label, previous));
                }
            }
            if debug_timing && let Some(previous) = mark {
                let now = clock();
                tracing::debug!(
                    phase = $label,
                    elapsed = ?now.duration_since(previous),
                    "weka trace-lowering phase timing"
                );
                #[allow(unused_assignments)]
                {
                    mark = Some(now);
                }
            }
        };
    }

    // Resolve one corpus-wide nested timestamp basis over the selected corpus
    // and rewrite every subagent child timestamp into root-trace absolute time
    // before flattening, so graph lowering and the AgentX trajectory scheduler
    // share one canonicalization policy (upstream WekaTraceLoader
    // `preflight_nested_timestamps`, scoped here to the selected corpus).
    let timestamp_resolution = normalize_nested_timestamps(&mut parsed, &config, selection_source)?;
    tracing::info!(
        basis = %timestamp_resolution.basis.as_str(),
        reason = ?timestamp_resolution.reason,
        "{}",
        timestamp_resolution.summary_line()
    );
    let warning_facts = match &timestamp_resolution.warning {
        Some(warning) => {
            tracing::warn!("{warning}");
            vec![GraphInputWarning::new(
                "weka_nested_timestamp_basis_conflict",
                BTreeMap::from([
                    (
                        "basis".into(),
                        timestamp_resolution.basis.as_str().to_string(),
                    ),
                    ("message".into(), warning.clone()),
                ]),
            )]
        }
        None => Vec::new(),
    };
    phase!("normalize_timestamps");

    // Build the immutable corpus once, then lower every independent trace in
    // parallel: a trace's graph references only its own segments, so each
    // borrows the shared corpus and interns into a private builder + private block
    // cache. The fan-out is deterministic per trace (its seeds and intern order
    // are a pure function of its own content) and independent of the thread
    // count. One CoW corpus is shared by reference with no process or
    // serialization overhead.
    let shared = CorpusShared::new(tokenizer, config.prompt_corpus, config.content_root_seed)?;
    phase!("build_corpus");
    let max_osl = config.max_osl;
    let mut lowered = parsed
        .into_par_iter()
        .map(|mut trace| {
            let started = debug_timing.then(std::time::Instant::now);
            let flatten_timer = crate::graph::recorded_trace::lower_stats::Timer::new(
                crate::graph::recorded_trace::lower_stats::Phase::Flatten,
                suppress_preparation_timing,
            );
            let requests = flatten_trace(&mut trace, max_osl)?;
            drop(flatten_timer);
            let turn_timing =
                if options.use_think_time_only || options.inter_turn_delay_cap_seconds.is_some() {
                    let mut think_times = Vec::new();
                    collect_think_times(&trace.requests, &mut think_times);
                    requests
                        .iter()
                        .map(|request| {
                            (
                                request.node_id.clone(),
                                (request.chain_id.clone(), think_times[request.order]),
                            )
                        })
                        .collect::<BTreeMap<_, _>>()
                } else {
                    BTreeMap::new()
                };
            // A local WEKA hash namespace is scoped by trace id, not file hash.
            let hash_scope = (!trace.global_hash_scope).then_some(trace.id.as_str());
            let mut content = shared.synthesizer();
            // Each trace lowers into a private staging writer that is frozen,
            // imported into `merged` and dropped; none of its chunks reach the
            // returned bundle. The 1 MiB default would reserve several times
            // what one trace stages before the import copies it anyway.
            let mut store = LayeredSegmentBuilder::with_chunk_target(STAGING_CHUNK_TARGET_BYTES)?;
            let mut graph = lower_recorded_graph(RecordedGraphLowering {
                requests,
                block_size: trace.block_size,
                // Trace caps operate on actual runtime tree idleness, never on
                // the recorded source timestamps or predecessor delays.
                idle_gap_cap_seconds: None,
                idle_warp_mode: IdleWarpMode::BusyPeriod,
                hash_scope,
                tail_scope: &trace.id,
                content: &mut content,
                store: &mut store,
                content_parent_min_match_blocks: None,
                fork_parent_message_layout: true,
                suppress_preparation_timing,
                emit_prefix_cache_blocks: true,
            })?;
            // Override only conversation continuations: spawn anchors and join
            // gates retain their recorded topology and timing.
            for edge in &mut graph.edges {
                let Some((source_chain, _)) = turn_timing.get(&edge.source) else {
                    continue;
                };
                let Some((target_chain, think_time)) = turn_timing.get(&edge.target) else {
                    continue;
                };
                if source_chain != target_chain {
                    continue;
                }
                if let Some(delay) = &mut edge.delay_after_predecessor_us {
                    if options.use_think_time_only
                        && let Some(think_time) = think_time
                    {
                        *delay = think_time * 1_000_000.0;
                    }
                    if let Some(cap) = options.inter_turn_delay_cap_seconds {
                        *delay = delay.min(cap * 1_000_000.0);
                    }
                }
            }
            if !turn_timing.is_empty() {
                let issues = aiperf_core::model::graph::validate::validate_detailed(&graph);
                if !issues.is_empty() {
                    return Err(RecordedTraceError(format!(
                        "recorded graph failed structural validation: {}",
                        issues
                            .iter()
                            .map(|issue| format!("{}: {}", issue.code, issue.message))
                            .collect::<Vec<_>>()
                            .join("; ")
                    )));
                }
            }
            let node_count = graph.nodes.len();
            let mut plan = graph_plan(graph, trace.id);
            if !source_is_single {
                plan.trace.graph_ref = Some(plan.trace.id.clone());
            }
            if let Some(started) = started {
                let elapsed = started.elapsed();
                if elapsed.as_secs_f64() > 0.4 {
                    tracing::debug!(
                        trace_id = %plan.trace.id,
                        elapsed = ?elapsed,
                        node_count,
                        "weka trace lowering exceeded timing threshold"
                    );
                }
            }
            Ok((plan, store))
        })
        .collect::<Result<Vec<(GraphTracePlan, LayeredSegmentBuilder)>, RecordedTraceError>>()?;
    phase!("parallel_lower");
    if !suppress_preparation_timing
        && let Some(report) = crate::graph::recorded_trace::lower_stats::report()
    {
        eprint!("{report}");
        crate::graph::recorded_trace::lower_stats::reset();
    }

    // `merge_pools` is the serial half of the load, so a single total cannot say
    // which part of it to attack. These sub-intervals are accumulated locally
    // and reported once, because the three passes below are not one loop and
    // recording a span per trace would put a span per trace into the timing
    // artifact.
    let merge_started = debug_timing.then(clock);
    let mut merge_content = std::time::Duration::ZERO;
    let mut merge_fingerprints = std::time::Duration::ZERO;
    let mut merge_content_intern = std::time::Duration::ZERO;
    let mut merge_relocate = std::time::Duration::ZERO;
    let mut merge_program_counts = std::time::Duration::ZERO;
    let mut merge_programs = std::time::Duration::ZERO;
    // Import in deterministic trace order so equal compiled lineages and prompt
    // prefixes share one owner across traces, independent of parallel completion.
    lowered.sort_by(|(left, _), (right, _)| left.trace.id.cmp(&right.trace.id));
    // Freeze every staging writer before the merge so each trace's content is
    // already published as immutable layers the merged writer can adopt by
    // `Arc` instead of copying.
    let frozen = lowered
        .into_iter()
        .map(
            |(plan, builder)| -> Result<(GraphTracePlan, LayeredSegmentStore), RecordedTraceError> {
                Ok((plan, builder.freeze()?))
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    let mut merged = LayeredSegmentBuilder::new();
    use aiperf_core::segment_store::segment::SegmentStore as _;
    // The merge is three passes rather than one loop because only the first and
    // the last mutate a shared accumulator. The content import adopts every
    // staging layer into the single merged writer; the program relocation
    // re-addresses each trace's programs onto that content and proves the
    // placement, reading the merged store and nothing else; the program import
    // re-interns those programs into the single merged arena. Only the middle
    // pass is read-only and independent per trace, so it runs on the same
    // fan-out the lowering used.
    let mut staged = Vec::with_capacity(frozen.len());
    let content_started = debug_timing.then(clock);
    // Adoption is serial because it mutates one merged accumulator, but the
    // dedup fingerprint is a pure function of a node, so it is the only part of
    // the content import that can leave the serial pass. Computing it here
    // removes a full hash read of every compiled token array and message wire
    // from the loop below, and it is what the adopted layers' dedup indexes are
    // rebuilt from.
    let fingerprints_started = debug_timing.then(clock);
    let fingerprints = frozen
        .par_iter()
        .map(|(_, store)| {
            store
                .handles()
                .map(|handle| {
                    let node = store.required_node(handle)?;
                    let bytes = node.bytes.map(|view| store.bytes(view)).transpose()?;
                    Ok(merged.content_fingerprint(node.metadata, bytes))
                })
                .collect::<Result<Vec<u64>, RecordedTraceError>>()
        })
        .collect::<Result<Vec<_>, RecordedTraceError>>()?;
    if let Some(fingerprints_started) = fingerprints_started {
        merge_fingerprints += fingerprints_started.elapsed();
    }
    let intern_started = debug_timing.then(clock);
    // One batch, so the adopted layers' dedup index is built once for the
    // whole merge instead of once per trace.
    let sources = frozen
        .iter()
        .zip(&fingerprints)
        .map(|((_, store), fingerprints)| AdoptionSource {
            store,
            fingerprints,
        })
        .collect::<Vec<_>>();
    let relocations = merged.adopt_layers(&sources)?;
    for ((plan, local_store), relocation) in frozen.into_iter().zip(relocations) {
        staged.push((plan, local_store, relocation));
    }
    if let Some(intern_started) = intern_started {
        merge_content_intern += intern_started.elapsed();
    }
    if let Some(content_started) = content_started {
        merge_content += content_started.elapsed();
    }
    let relocate_started = debug_timing.then(clock);
    let relocated = staged
        .into_par_iter()
        .map(
            |(mut plan, local_store, relocation)| -> Result<GraphTracePlan, RecordedTraceError> {
                relocate_staged_plan(&mut plan, &local_store, &merged, &relocation)?;
                Ok(plan)
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(relocate_started) = relocate_started {
        merge_relocate += relocate_started.elapsed();
    }
    let programs_started = debug_timing.then(clock);
    // Interning a program node is serial because it mutates one merged arena,
    // but deriving its own accounting is a pure function of the node and the
    // (read-only) merged store, and it is the only part that reads and
    // validates payload wires. Deriving it on the same fan-out the relocation
    // used leaves only hash-consing and appends on the serial path.
    let counts_started = debug_timing.then(clock);
    let own_counts = relocated
        .par_iter()
        .map(|plan| {
            plan.graph
                .programs
                .own_counts_map(&merged)
                .map_err(Into::into)
        })
        .collect::<Result<Vec<_>, RecordedTraceError>>()?;
    if let Some(counts_started) = counts_started {
        merge_program_counts += counts_started.elapsed();
    }
    let mut arena = ProgramBuilder::new();
    let mut programs = Vec::with_capacity(relocated.len());
    for (mut plan, own_counts) in relocated.into_iter().zip(own_counts) {
        // The proof is recorded but never compared here: weka-trace seals with
        // `merged.freeze()` below, and `freeze()` does not call `validate_above`
        // — only `freeze_with_programs_observed` does. It becomes live if this
        // path ever moves to the paired freeze.
        let ids = arena.import_with_own_counts(&plan.graph.programs, &merged, Some(&own_counts))?;
        for node in Arc::make_mut(&mut plan.graph.nodes).values_mut() {
            if let ExecutableGraphNode::Llm(node) = node {
                node.program = ids[&node.program];
            }
        }
        programs.push(GraphTraceProgram::static_graph(plan));
    }
    if let Some(programs_started) = programs_started {
        merge_programs += programs_started.elapsed();
    }
    let arena = arena.finish();
    for program in &mut programs {
        program.profiling.graph.programs = Arc::clone(&arena);
    }
    phase!("merge_pools");
    if let Some(merge_started) = merge_started {
        tracing::debug!(
            content_import = ?merge_content,
            fingerprints = ?merge_fingerprints,
            content_intern = ?merge_content_intern,
            relocate = ?merge_relocate,
            program_counts = ?merge_program_counts,
            program_import = ?merge_programs,
            total = ?merge_started.elapsed(),
            "weka merge breakdown"
        );
    }

    let metadata = GraphInputMetadata {
        format: "weka_trace".into(),
        root_count: programs.len(),
        node_count: programs
            .iter()
            .map(|program| program.profiling.graph.llm_node_count())
            .sum(),
        warning_facts,
    };
    // Start the tokenizer's one-time encode-path preparation after the load,
    // mirroring the dataset builders: this load's interval never pays it, and a
    // later load in the same process takes the linear-time encode path.
    tokenizer.warm_encode_path();
    Ok(GraphInputBundle {
        programs,
        segments: Arc::new(merged.freeze()?),
        metadata,
        concurrent_windows: None,
    })
}

/// Resolve the corpus-wide nested timestamp basis over the selected traces and
/// canonicalize every subagent child timestamp into root-trace absolute time
/// (upstream `_canonicalize_weka_nested_timestamps`, scoped to the selected
/// corpus because selection must stop before decoding unselected documents).
fn normalize_nested_timestamps(
    traces: &mut [WekaTrace],
    config: &RecordedTraceInputConfig,
    source: &str,
) -> Result<WekaTimestampResolution, RecordedTraceError> {
    let mut scan = WekaTimestampScan::new();
    for trace in traces.iter() {
        scan.note_trace();
        scan_weka_entries(
            &weka_trace_location(&trace.id, source),
            &trace.requests,
            &mut scan,
        )?;
    }
    let decision = scan.resolve(config.weka_nested_timestamp_basis);
    let mut clamped_request_count = 0_usize;
    for trace in traces.iter_mut() {
        clamped_request_count += canonicalize_weka_entries(
            &weka_trace_location(&trace.id, source),
            decision.basis,
            &mut trace.requests,
        )?;
    }
    Ok(decision.complete(&scan, clamped_request_count))
}

/// Upstream `_weka_trace_location`: `Trace '<id>'` plus the source when known.
fn weka_trace_location(trace_id: &str, source: &str) -> String {
    if source.is_empty() {
        format!("Trace '{trace_id}'")
    } else {
        format!("Trace '{trace_id}' in {source}")
    }
}

/// Validate every raw timestamp scalar and accumulate basis evidence over one
/// trace entry list, recursing into nested subagent markers. Inner leaf
/// timestamps are validated by the enclosing marker scan under the upstream
/// `inner request[..]` labels, so only top-level leaves validate here.
fn scan_weka_entries(
    location: &str,
    entries: &[WekaEntry],
    scan: &mut WekaTimestampScan,
) -> Result<(), RecordedTraceError> {
    for (index, entry) in entries.iter().enumerate() {
        match entry {
            WekaEntry::Leaf(leaf) => WekaTimestampScan::validate_timestamp(
                leaf.start_seconds,
                location,
                &format!("request[{index}].t"),
            )?,
            WekaEntry::Subagent(subagent) => {
                scan.scan_subagent(
                    location,
                    &subagent.agent_id,
                    subagent.t,
                    &inner_timestamps(&subagent.requests),
                )?;
                scan_nested_subagent_entries(location, &subagent.requests, scan)?;
            }
        }
    }
    Ok(())
}

/// Recurse into nested subagent markers; their inner leaves are validated by
/// their own marker scan, so leaves are skipped at this depth.
fn scan_nested_subagent_entries(
    location: &str,
    entries: &[WekaEntry],
    scan: &mut WekaTimestampScan,
) -> Result<(), RecordedTraceError> {
    for entry in entries {
        let WekaEntry::Subagent(subagent) = entry else {
            continue;
        };
        scan.scan_subagent(
            location,
            &subagent.agent_id,
            subagent.t,
            &inner_timestamps(&subagent.requests),
        )?;
        scan_nested_subagent_entries(location, &subagent.requests, scan)?;
    }
    Ok(())
}

/// Rewrite one entry list's subagent child timestamps to root-absolute time,
/// recursing into nested markers so their children shift by the canonical
/// (already rewritten) nested marker time.
fn canonicalize_weka_entries(
    location: &str,
    basis: WekaResolvedBasis,
    entries: &mut [WekaEntry],
) -> Result<usize, RecordedTraceError> {
    let mut clamped = 0_usize;
    for entry in entries.iter_mut() {
        let WekaEntry::Subagent(subagent) = entry else {
            continue;
        };
        let mut inner_ts = inner_timestamps(&subagent.requests);
        clamped += canonicalize_subagent_inner_timestamps(
            basis,
            location,
            &subagent.agent_id,
            subagent.t,
            &mut inner_ts,
        )?;
        apply_inner_timestamps(&mut subagent.requests, &inner_ts);
        clamped += canonicalize_weka_entries(location, basis, &mut subagent.requests)?;
    }
    Ok(clamped)
}

/// Snapshot every direct child timestamp of one marker: leaf start times and
/// nested marker spawn times. Upstream treats every entry in a marker's
/// request list as an inner request timestamp.
fn inner_timestamps(entries: &[WekaEntry]) -> Vec<f64> {
    entries
        .iter()
        .map(|entry| match entry {
            WekaEntry::Leaf(leaf) => leaf.start_seconds,
            WekaEntry::Subagent(subagent) => subagent.t,
        })
        .collect()
}

/// Write canonicalized child timestamps back onto a marker's entries.
fn apply_inner_timestamps(entries: &mut [WekaEntry], inner_ts: &[f64]) {
    debug_assert_eq!(entries.len(), inner_ts.len());
    for (entry, canonical_t) in entries.iter_mut().zip(inner_ts) {
        match entry {
            WekaEntry::Leaf(leaf) => leaf.start_seconds = *canonical_t,
            WekaEntry::Subagent(subagent) => subagent.t = *canonical_t,
        }
    }
}

/// Graph-local equivalent of the AgentX loader's `SelectionStats`
/// (`aiperf_workloads::agentx::selection`) for one filter-then-cap pass. Peaks are
/// `usize` to match `peak_context`; `largest_observed` and `smallest_observed`
/// cover every scanned candidate, rejected or not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct WekaSelectionStats {
    /// Candidates examined before the scan ended.
    scanned: usize,
    /// Candidates dropped for exceeding `max_context_length`.
    rejected_by_maxctx: usize,
    /// Candidates that passed the context filter.
    eligible: usize,
    /// Candidates kept; equals `eligible` unless the root cap truncated.
    loaded: usize,
    /// Largest peak context observed across all scanned candidates.
    largest_observed: usize,
    /// Smallest peak context observed across all scanned candidates.
    smallest_observed: Option<usize>,
}

impl WekaSelectionStats {
    /// Human summary modeled on the pinned oracle's `log_selection_summary`,
    /// without the Python thousands separators and with `None` rendered for
    /// absent knobs, the same rendering the rejection diagnostic uses
    /// (`rejected_peak_context_error`).
    fn summary_line(&self, source: &str, config: &RecordedTraceInputConfig) -> String {
        let max_context_length = config
            .max_context_length
            .map_or_else(|| "None".to_string(), |value| value.to_string());
        let num_dataset_entries = config
            .root_limit
            .map_or_else(|| "None".to_string(), |value| value.to_string());
        let smallest_observed = self
            .smallest_observed
            .map_or_else(|| "None".to_string(), |value| value.to_string());
        format!(
            "weka trace selection [{source}]: scanned {scanned}, rejected_by_maxctx {rejected} \
             (--max-context-length={max_context_length}), eligible {eligible}, loaded {loaded} \
             (--num-dataset-entries={num_dataset_entries}), largest_observed_peak_context \
             {largest}, smallest_observed_peak_context {smallest_observed}",
            scanned = self.scanned,
            rejected = self.rejected_by_maxctx,
            eligible = self.eligible,
            loaded = self.loaded,
            largest = self.largest_observed,
        )
    }
}

/// Whether an authored selection pass can neither drop nor truncate the corpus
/// that was actually acquired.
///
/// True only when a root cap is authored, no context filter is authored, and
/// the cap covers every acquired document. The scan then has no filter to
/// apply and can never reach its early stop, so its only remaining effect is
/// the once-per-compile summary line.
fn selection_is_noop(config: &RecordedTraceInputConfig, document_count: usize) -> bool {
    config.max_context_length.is_none()
        && config
            .root_limit
            .is_some_and(|limit| limit >= document_count)
}

/// Sequential selection scan for the capped path: parse documents in order,
/// drop any whose peak context exceeds the cap, reject duplicate ids, and stop
/// as soon as the root cap is met so unselected documents are never decoded.
/// Logs the once-per-compile selection summary on every outcome — success or
/// all-rejected — before the empty-selection error returns, matching the
/// oracle's log-then-raise ordering.
fn select_traces_sequential(
    documents: &[SourcedDocument],
    config: &RecordedTraceInputConfig,
    selection_source: &str,
) -> Result<(Vec<WekaTrace>, WekaSelectionStats), RecordedTraceError> {
    let mut parsed = Vec::new();
    let mut ids = HashSet::new();
    let mut stats = WekaSelectionStats::default();
    let mut smallest_rejected = None;
    for (index, document) in documents.iter().enumerate() {
        let trace = weka::schema::parse_trace_with_diagnostics_policy(
            &document.raw,
            config.suppress_preparation_timing,
        )
        .map_err(|error| attributed(index, document, error))?;
        stats.scanned += 1;
        let peak = peak_context(&trace, config.max_osl);
        if peak > stats.largest_observed {
            stats.largest_observed = peak;
        }
        stats.smallest_observed = Some(
            stats
                .smallest_observed
                .map_or(peak, |smallest| smallest.min(peak)),
        );
        if let Some(limit) = config.max_context_length
            && peak > limit
        {
            stats.rejected_by_maxctx += 1;
            smallest_rejected =
                Some(smallest_rejected.map_or(peak, |smallest: usize| smallest.min(peak)));
            continue;
        }
        stats.eligible += 1;
        if !ids.insert(trace.id.clone()) {
            return Err(RecordedTraceError(format!(
                "WEKA source contains duplicate trace id {:?}",
                trace.id
            )));
        }
        parsed.push(trace);
        if parsed.len() >= config.root_limit.unwrap_or(usize::MAX) {
            break;
        }
    }
    stats.loaded = parsed.len();
    report_selection(&stats, config, selection_source, smallest_rejected)?;
    Ok((parsed, stats))
}

/// Filter-then-cap over a corpus a format already decoded into the WEKA trace
/// shape. Same policy and same summary line as the document scan; only the
/// decode step is skipped, so no trace is re-parsed just to be selected.
///
/// Duplicate ids are rejected by the producing format before it hands the
/// corpus over, so they are not re-checked here.
fn select_converted_traces(
    traces: Vec<WekaTrace>,
    config: &RecordedTraceInputConfig,
    selection_source: &str,
) -> Result<Vec<WekaTrace>, RecordedTraceError> {
    if config.root_limit.is_none() && config.max_context_length.is_none() {
        return Ok(traces);
    }
    let mut selected = Vec::new();
    let mut stats = WekaSelectionStats::default();
    let mut smallest_rejected = None;
    for trace in traces {
        stats.scanned += 1;
        let peak = peak_context(&trace, config.max_osl);
        if peak > stats.largest_observed {
            stats.largest_observed = peak;
        }
        stats.smallest_observed = Some(
            stats
                .smallest_observed
                .map_or(peak, |smallest| smallest.min(peak)),
        );
        if let Some(limit) = config.max_context_length
            && peak > limit
        {
            stats.rejected_by_maxctx += 1;
            smallest_rejected =
                Some(smallest_rejected.map_or(peak, |smallest: usize| smallest.min(peak)));
            continue;
        }
        stats.eligible += 1;
        selected.push(trace);
        if selected.len() >= config.root_limit.unwrap_or(usize::MAX) {
            break;
        }
    }
    stats.loaded = selected.len();
    report_selection(&stats, config, selection_source, smallest_rejected)?;
    Ok(selected)
}

/// Emit the once-per-compile selection summary and, when nothing survived the
/// context filter, the all-rejected diagnostic. One owner for the oracle's
/// log-then-raise ordering, shared by every selection scan.
fn report_selection(
    stats: &WekaSelectionStats,
    config: &RecordedTraceInputConfig,
    selection_source: &str,
    smallest_rejected: Option<usize>,
) -> Result<(), RecordedTraceError> {
    tracing::info!(
        source = %selection_source,
        scanned = stats.scanned,
        rejected_by_maxctx = stats.rejected_by_maxctx,
        eligible = stats.eligible,
        loaded = stats.loaded,
        largest_observed_peak_context = stats.largest_observed,
        smallest_observed_peak_context = ?stats.smallest_observed,
        max_context_length = ?config.max_context_length,
        num_dataset_entries = ?config.root_limit,
        "{}",
        stats.summary_line(selection_source, config)
    );
    if stats.loaded == 0
        && let (Some(limit), Some(smallest)) = (config.max_context_length, smallest_rejected)
    {
        return Err(rejected_peak_context_error(
            selection_source,
            stats.scanned,
            config.root_limit,
            limit,
            smallest,
        ));
    }
    Ok(())
}

/// Parse every document in parallel (whole source taken, no early-break to
/// preserve), then reject duplicate ids in a cheap sequential pass.
fn parse_all_traces_parallel(
    documents: &[SourcedDocument],
    suppress_preparation_timing: bool,
) -> Result<Vec<WekaTrace>, RecordedTraceError> {
    let parsed = parse_traces_lpt(documents, suppress_preparation_timing)?;
    let traces = parsed
        .into_iter()
        .map(|(_, trace)| trace)
        .collect::<Vec<_>>();
    let duplicate_timer =
        load_stats::Timer::new(load_stats::Phase::DuplicateIds, suppress_preparation_timing);
    reject_duplicate_trace_ids(&traces)?;
    drop(duplicate_timer);
    Ok(traces)
}

/// Parse every document in parallel for a selection pass that can neither drop
/// nor truncate, then emit the same once-per-compile summary the sequential
/// scan would have emitted.
///
/// Every document is eligible and the root cap covers all of them, so the scan
/// has no filter to apply and no early stop to reach. Document order is
/// restored before the duplicate check and the summary, so the corpus-wide
/// timestamp scan and first-duplicate diagnostic keep source order after a
/// successful decode. Failure precedence is deliberately whole-corpus: the
/// lowest-index parse failure wins before any duplicate-id check, unlike the
/// sequential scan's interleaved checks. A duplicate-only refusal therefore
/// pays for a full corpus decode instead of stopping at the first duplicate.
fn select_all_traces_parallel(
    documents: &[SourcedDocument],
    config: &RecordedTraceInputConfig,
    selection_source: &str,
) -> Result<(Vec<WekaTrace>, WekaSelectionStats), RecordedTraceError> {
    tracing::debug!(
        documents = documents.len(),
        "WEKA no-op selection uses parallel document parsing"
    );
    let mut parsed = parse_traces_lpt(documents, config.suppress_preparation_timing)?;
    parsed.sort_unstable_by_key(|(index, _)| *index);
    let duplicate_timer = load_stats::Timer::new(
        load_stats::Phase::DuplicateIds,
        config.suppress_preparation_timing,
    );
    let traces = parsed
        .into_iter()
        .map(|(_, trace)| trace)
        .collect::<Vec<_>>();
    reject_duplicate_trace_ids(&traces)?;
    drop(duplicate_timer);
    let peaks = traces
        .par_iter()
        .map(|trace| peak_context(trace, config.max_osl))
        .collect::<Vec<_>>();
    let stats = WekaSelectionStats {
        scanned: traces.len(),
        rejected_by_maxctx: 0,
        eligible: traces.len(),
        loaded: traces.len(),
        largest_observed: peaks.iter().copied().max().unwrap_or(0),
        smallest_observed: peaks.iter().copied().min(),
    };
    report_selection(&stats, config, selection_source, None)?;
    Ok((traces, stats))
}

/// Parse every document in parallel, largest first, carrying each trace's
/// source document index.
///
/// Trace sizes are extremely skewed (a ~150 MB outlier next to an ~800 KB
/// median), and both parse and lower are per-trace-atomic, so starting the
/// biggest trace last would strand cores at the tail. Longest-processing-time-
/// first ordering lets small traces backfill behind the outlier, and the index
/// lets a caller restore document order without re-parsing.
fn parse_traces_lpt(
    documents: &[SourcedDocument],
    suppress_preparation_timing: bool,
) -> Result<Vec<(usize, WekaTrace)>, RecordedTraceError> {
    let mut ordered: Vec<(usize, &SourcedDocument)> = documents.iter().enumerate().collect();
    let order_timer = load_stats::Timer::new(load_stats::Phase::Order, suppress_preparation_timing);
    ordered.sort_by_key(|(_, document)| std::cmp::Reverse(document.raw.get().len()));
    drop(order_timer);
    // Collect every result rather than Rayon's short-circuiting Result collect,
    // whose chosen error depends on the worker race. Keep successful traces in
    // LPT order, but choose a refusal by the original document index.
    let parsed: Vec<_> = ordered
        .par_iter()
        .map(|(index, document)| {
            (
                *index,
                weka::schema::parse_trace_with_diagnostics_policy(
                    &document.raw,
                    suppress_preparation_timing,
                )
                .map_err(|error| attributed(*index, document, error)),
            )
        })
        .collect();
    let mut traces = Vec::with_capacity(parsed.len());
    let mut first_error: Option<(usize, RecordedTraceError)> = None;
    for (index, result) in parsed {
        match result {
            Ok(trace) => traces.push((index, trace)),
            Err(error) => {
                if first_error
                    .as_ref()
                    .is_none_or(|(earlier, _)| index < *earlier)
                {
                    first_error = Some((index, error));
                }
            }
        }
    }
    match first_error {
        Some((_, error)) => Err(error),
        None => Ok(traces),
    }
}

/// Reject a repeated trace id, naming the first duplicate in the order given.
fn reject_duplicate_trace_ids(traces: &[WekaTrace]) -> Result<(), RecordedTraceError> {
    let mut ids = HashSet::with_capacity(traces.len());
    for trace in traces {
        if !ids.insert(trace.id.as_str()) {
            return Err(RecordedTraceError(format!(
                "WEKA source contains duplicate trace id {:?}",
                trace.id
            )));
        }
    }
    Ok(())
}

/// Prefix a schema rejection with the document's source coordinate.
///
/// The acquisition records a coordinate for a Hugging Face row (`hf://…` with
/// its row index) and for a whole-document URL body (the redacted URL). A URL
/// *JSONL* body has no per-row source label — its rows are framed as
/// `RowOrigin::Inline`, so it renders `inline record N` with no URL. A local
/// file or in-memory body carries no coordinate at all, and this wraps only
/// the `parse_trace` schema rejection, which does not name the file, so those
/// documents fall back to their position in the corpus (`WEKA document N`).
fn attributed(
    index: usize,
    document: &SourcedDocument,
    error: RecordedTraceError,
) -> RecordedTraceError {
    match &document.origin {
        Some(origin) => RecordedTraceError(format!("{origin}: {error}")),
        None => RecordedTraceError(format!("WEKA document {index}: {error}")),
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct WekaLoaderOptions {
    #[serde(default)]
    inter_turn_delay_cap_seconds: Option<f64>,
    #[serde(default)]
    use_think_time_only: bool,
}

impl WekaLoaderOptions {
    fn parse(config: &RecordedTraceInputConfig) -> Result<Self, RecordedTraceError> {
        let options: Self = serde_json::from_value(serde_json::json!(config.load.options))
            .map_err(|error| RecordedTraceError(format!("invalid WEKA loader options: {error}")))?;
        if options
            .inter_turn_delay_cap_seconds
            .is_some_and(|cap| !cap.is_finite() || cap < 0.0)
        {
            return Err(RecordedTraceError(format!(
                "--inter-turn-delay-cap-seconds (inter_turn_delay_cap_seconds) value {:?} is outside the finite non-negative range [0, f64::MAX]",
                options.inter_turn_delay_cap_seconds
            )));
        }
        Ok(options)
    }
}

fn collect_think_times(entries: &[WekaEntry], output: &mut Vec<Option<f64>>) {
    for entry in entries {
        match entry {
            WekaEntry::Leaf(leaf) => output.push(leaf.think_time_seconds),
            WekaEntry::Subagent(subagent) => collect_think_times(&subagent.requests, output),
        }
    }
}

fn peak_context(trace: &WekaTrace, max_osl: Option<usize>) -> usize {
    fn visit(entries: &[WekaEntry], max_osl: Option<usize>, top_level: bool) -> usize {
        entries
            .iter()
            .map(|entry| match entry {
                WekaEntry::Leaf(leaf) => {
                    let output = if top_level {
                        max_osl.map_or(leaf.output_tokens, |cap| leaf.output_tokens.min(cap))
                    } else {
                        leaf.output_tokens
                    };
                    // `flatten_entries` emits `max_tokens.max(1)` for every
                    // leaf, so a recorded `out: 0` still costs one output token
                    // on the wire. Charge the same one here, matching the
                    // oracle's `_peak_output_tokens`
                    // (`capped if capped >= 1 else 1`); charging zero keeps a
                    // trace whose emitted request is one token over the cap.
                    leaf.input_tokens.saturating_add(output.max(1))
                }
                WekaEntry::Subagent(subagent) => visit(&subagent.requests, None, false),
            })
            .max()
            .unwrap_or(0)
    }
    visit(&trace.requests, max_osl, true)
}

/// Flatten one trace into its admission-ordered request list, consuming the
/// parsed leaf payloads (hash lineage and model name) instead of cloning them:
/// no later phase reads those leaf fields.
fn flatten_trace(
    trace: &mut WekaTrace,
    max_osl: Option<usize>,
) -> Result<Vec<RecordedRequest>, RecordedTraceError> {
    let mut output = Vec::with_capacity(leaf_count(&trace.requests));
    flatten_entries(
        &mut trace.requests,
        &trace.id,
        None,
        &HashSet::new(),
        true,
        max_osl,
        &mut output,
    )?;
    split_flattened_top_level_chains(trace, &mut output);
    if output.is_empty() {
        return Err(RecordedTraceError(format!(
            "WEKA trace {:?} flattens to zero normal/streaming leaf requests",
            trace.id
        )));
    }
    Ok(output)
}

/// Number of leaf requests in an entry list, including nested subagent leaves.
fn leaf_count(entries: &[WekaEntry]) -> usize {
    entries
        .iter()
        .map(|entry| match entry {
            WekaEntry::Leaf(_) => 1,
            WekaEntry::Subagent(subagent) => leaf_count(&subagent.requests),
        })
        .sum()
}

/// Recover independent top-level WEKA conversations from cache-block lineage.
///
/// The graph compiler owns this before trie lowering because this is the last
/// point where a recorded request still carries both its exact hash sequence
/// and its authoring-session identity. A request extends the deepest compatible
/// preceding chain when its hash sequence contains that chain's complete tail;
/// otherwise it begins a sibling flattened-agent chain. Each recovered chain
/// receives the public Weka session name and a typed marker for artifact
/// projection, while the graph runner retains its separate execution-instance
/// correlation identity.
fn split_flattened_top_level_chains(trace: &WekaTrace, requests: &mut [RecordedRequest]) {
    let top_level: Vec<usize> = requests
        .iter()
        .enumerate()
        .filter_map(|(index, request)| (request.chain_id == trace.id).then_some(index))
        .collect();
    if top_level.len() < 2 {
        return;
    }

    let mut chains: Vec<Vec<usize>> = Vec::new();
    for index in top_level {
        let request = &requests[index];
        let extension = chains
            .iter()
            .enumerate()
            .filter_map(|(chain_index, chain)| {
                let tail = &requests[*chain.last()?];
                let compatible = tail.model == request.model
                    && (tail.start_seconds + tail.duration_seconds <= request.start_seconds
                        // Some valid WEKA exports omit a per-turn timestamp and
                        // serialize every top-level request at 0.0. Their list
                        // order is the only available sequentiality evidence.
                        || (tail.start_seconds == request.start_seconds
                            && tail.order < request.order))
                    && !tail.hash_ids.is_empty()
                    && tail.hash_ids.len() <= request.hash_ids.len()
                    && request.hash_ids[..tail.hash_ids.len()] == tail.hash_ids;
                compatible.then_some((chain_index, tail.hash_ids.len()))
            })
            .max_by_key(|(_, depth)| *depth)
            .map(|(chain_index, _)| chain_index);
        match extension {
            Some(chain_index) => chains[chain_index].push(index),
            None => chains.push(vec![index]),
        }
    }
    if chains.len() == 1 {
        return;
    }

    for (chain_index, chain) in chains.into_iter().enumerate() {
        let session_id = if chain_index == 0 {
            trace.id.clone()
        } else {
            format!("{}::fa:{:03}", trace.id, chain_index - 1)
        };
        let mut parent = None;
        for (turn_index, request_index) in chain.into_iter().enumerate() {
            let request = &mut requests[request_index];
            let node_id = format!("{session_id}:{turn_index}");
            request.node_id = node_id.clone();
            request.chain_id = session_id.clone();
            request.turn_index = turn_index;
            request.causal_parent_id = parent.replace(node_id);
            request.adapter_metadata.insert(
                "artifact_conversation_id".to_owned(),
                Value::String(session_id.clone()),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn flatten_entries(
    entries: &mut [WekaEntry],
    scope: &str,
    inherited_spawner: Option<String>,
    async_ancestors: &HashSet<String>,
    top_level: bool,
    max_osl: Option<usize>,
    output: &mut Vec<RecordedRequest>,
) -> Result<(), RecordedTraceError> {
    let mut previous = inherited_spawner;
    let mut turn_index = 0_usize;
    for entry in entries.iter_mut() {
        match entry {
            WekaEntry::Leaf(leaf) => {
                let node_id = format!("{scope}:{turn_index}");
                let max_tokens = if top_level {
                    max_osl.map_or(leaf.output_tokens, |cap| leaf.output_tokens.min(cap))
                } else {
                    leaf.output_tokens
                }
                .max(1);
                output.push(RecordedRequest {
                    node_id: node_id.clone(),
                    chain_id: scope.to_string(),
                    turn_index,
                    order: output.len(),
                    // Move the recorded lineage and model out of the parsed
                    // trace: lowering owns them from here on.
                    hash_ids: std::mem::take(&mut leaf.hashes),
                    input_tokens: leaf.input_tokens,
                    output_tokens: leaf.output_tokens,
                    start_seconds: leaf.start_seconds,
                    duration_seconds: leaf.duration_seconds,
                    model: Some(std::mem::take(&mut leaf.model)),
                    streaming: leaf.streaming,
                    ttft_seconds: leaf.ttft_seconds,
                    causal_parent_id: previous.clone(),
                    async_ancestors: async_ancestors.clone(),
                    max_tokens,
                    extra_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                    adapter_metadata: BTreeMap::new(),
                    explicit_tags: None,
                    block_lens: None,
                });
                previous = Some(node_id);
                turn_index += 1;
            }
            WekaEntry::Subagent(subagent) => {
                let mut child_async = async_ancestors.clone();
                if subagent.status == "async_launched" {
                    child_async.insert(subagent.agent_id.clone());
                }
                flatten_entries(
                    &mut subagent.requests,
                    &subagent.agent_id,
                    previous.clone(),
                    &child_async,
                    false,
                    None,
                    output,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::model::exchange::endpoint::Handle;
    use aiperf_core::segment_store::SegmentStore;
    use aiperf_core::segment_store::segment::ContentKind;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::json;

    use super::*;
    use crate::graph::recorded_trace::PromptCorpus;
    use crate::graph::recorded_trace::import_staged_plan;
    use crate::graph::recorded_trace::weka_timestamps::WekaNestedTimestampBasis;

    fn prompt_handles(
        graph: &aiperf_core::model::graph::model::GraphRecord,
        name: &str,
        store: &dyn SegmentStore,
    ) -> Vec<Handle> {
        use aiperf_core::segment_store::program::PromptItem;
        let mut current = Some(graph.nodes[name].as_llm().unwrap().program);
        let mut chain = Vec::new();
        while let Some(id) = current {
            chain.push(id);
            current = graph.programs.node(id).unwrap().prefix;
        }
        chain
            .into_iter()
            .rev()
            .flat_map(|id| {
                graph
                    .programs
                    .own_items(id)
                    .unwrap()
                    .iter()
                    .map(|item| match item {
                        PromptItem::Seg(view) => store
                            .handles()
                            .find(|handle| {
                                store.node(*handle).and_then(|node| node.bytes) == Some(*view)
                            })
                            .expect("full compiled message view"),
                        _ => panic!("WEKA prompts must contain stored messages"),
                    })
            })
            .collect()
    }

    fn message_identity(store: &dyn SegmentStore, handle: Handle) -> (String, Vec<u32>, Vec<u8>) {
        let node = store.required_node(handle).unwrap();
        (
            node.role().unwrap().to_owned(),
            node.token_ids().unwrap().to_vec(),
            store.bytes(store.view(handle).unwrap()).unwrap().to_vec(),
        )
    }

    /// Base config for one inline WEKA source; tests override the basis.
    fn weka_test_config(documents: Value) -> RecordedTraceInputConfig {
        RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(documents)),
            root_limit: None,
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        }
    }

    #[test]
    fn hosted_compile_does_not_count_or_reset_native_lowering_diagnostics() {
        let test = concat!(
            module_path!(),
            "::hosted_compile_does_not_count_or_reset_native_lowering_diagnostics"
        );
        let mut environment = vec![
            ("AIPERF_WEKA_LOWER_STATS", Some("1")),
            ("AIPERF_WEKA_TIMING", None),
            ("AIPERF_WEKA_SERIAL_CONTENT", None),
        ];
        if let Some(parallel) =
            aiperf_test_support::isolation::captured_child_output(test, &environment)
        {
            environment.last_mut().unwrap().1 = Some("1");
            let serial =
                aiperf_test_support::isolation::captured_child_output(test, &environment).unwrap();
            for output in [parallel, serial] {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let counters = stderr
                    .lines()
                    .filter(|line| line.starts_with("[lower-stats] nodes="))
                    .collect::<Vec<_>>();
                assert_eq!(counters.len(), 2, "{stderr}");
                assert!(
                    counters[0].starts_with("[lower-stats] nodes=2 "),
                    "{stderr}"
                );
                assert!(
                    counters[1].starts_with("[lower-stats] nodes=9 "),
                    "{stderr}"
                );
                assert_eq!(
                    counters[1].replacen("nodes=9", "nodes=2", 1),
                    counters[0],
                    "hosted work must not add any blocks/messages/tokens: {stderr}"
                );
            }
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let compile = |nodes, suppress| {
            let requests = (0..nodes)
                .map(|index| {
                    json!({
                        "t": index, "type":"n", "model":"m", "in":16,
                        "out":1, "hash_ids":[1,2,3,4]
                    })
                })
                .collect::<Vec<_>>();
            let mut config = weka_test_config(json!([{
                "id":"trace", "models":["m"], "block_size":4,
                "hash_id_scope":"global", "requests":requests
            }]));
            config.suppress_preparation_timing = suppress;
            runtime
                .block_on(compile_weka_trace_input(config, &tokenizer))
                .unwrap()
        };
        assert_eq!(compile(2, false).programs[0].profiling.graph.nodes.len(), 2);
        // Stand in for accumulation owned by another native preparation. The
        // hosted compile may neither add to it nor clear it; no global reset is
        // introduced on the hosted path.
        crate::graph::recorded_trace::lower_stats::count(
            crate::graph::recorded_trace::lower_stats::Count::Nodes,
            7,
        );
        let before = crate::graph::recorded_trace::lower_stats::report().unwrap();
        assert_eq!(compile(3, true).programs[0].profiling.graph.nodes.len(), 3);
        assert_eq!(
            crate::graph::recorded_trace::lower_stats::report().unwrap(),
            before
        );
        assert_eq!(compile(2, false).programs[0].profiling.graph.nodes.len(), 2);
    }

    #[test]
    fn hosted_compile_leaves_native_parse_diagnostics_untouched() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hosted_compile_leaves_native_parse_diagnostics_untouched"
            ),
            &[("AIPERF_WEKA_TIMING", Some("1"))],
        ) {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let tokenizer = TiktokenTokenizer::builtin();
        let trace = |id| {
            json!({
                "id":id, "models":["m"], "block_size":4,
                "hash_id_scope":"global",
                "requests":[{"t":0,"type":"n","model":"m","in":4,"out":1,"hash_ids":[1]}]
            })
        };
        runtime
            .block_on(compile_weka_trace_input(
                weka_test_config(json!([trace("native".to_owned())])),
                &tokenizer,
            ))
            .unwrap();
        let before = load_stats::report().unwrap();
        for (documents, root_limit) in [(1, None), (1, Some(1)), (2, Some(1))] {
            let rows = (0..documents)
                .map(|id| trace(id.to_string()))
                .collect::<Vec<_>>();
            let mut config = weka_test_config(Value::Array(rows));
            config.root_limit = root_limit;
            config.suppress_preparation_timing = true;
            runtime
                .block_on(compile_weka_trace_input(config, &tokenizer))
                .unwrap();
            assert_eq!(load_stats::report().unwrap(), before);
        }
        // TraceLab supplies an already-decoded corpus through this entrypoint;
        // it must not clear parse diagnostics owned by the native compile above.
        let value = trace("typed".to_owned());
        let raw = serde_json::value::RawValue::from_string(value.to_string()).unwrap();
        let typed = weka::schema::parse_trace_with_diagnostics_policy(&raw, true).unwrap();
        let mut config = weka_test_config(json!([value]));
        config.suppress_preparation_timing = true;
        let options = WekaLoaderOptions::parse(&config).unwrap();
        runtime
            .block_on(compile_weka_trace_input_from_traces(
                config,
                &tokenizer,
                vec![typed],
                "typed TraceLab corpus",
                options,
            ))
            .unwrap();
        assert_eq!(load_stats::report().unwrap(), before);
    }

    #[test]
    fn timed_compile_records_every_lowering_phase_in_order() {
        // `DatasetLoadTimingRecorder::real` collects spans only when the
        // operator asked for them, and an in-process `set_var` would race the
        // other tests in this binary, so the request is made in an isolated
        // child rather than by observing an empty recorder.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::timed_compile_records_every_lowering_phase_in_order"
            ),
            &[
                (
                    crate::dataset::dataset_timing::DATASET_TIMING_ENV,
                    Some("1"),
                ),
                (
                    crate::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV,
                    None,
                ),
            ],
        ) {
            return;
        }
        let recorder = crate::dataset::dataset_timing::DatasetLoadTimingRecorder::real();
        let tokenizer = TiktokenTokenizer::builtin();
        let config = weka_test_config(json!([{
            "id": "trace-a",
            "models": ["m"],
            "block_size": 4,
            "hash_id_scope": "global",
            "requests": [
                {"t": 0, "type": "n", "model": "m", "in": 16, "out": 4,
                 "hash_ids": [1, 2, 3, 4]},
                {"t": 1, "type": "n", "model": "m", "in": 24, "out": 4,
                 "hash_ids": [1, 2, 3, 4, 5, 6]}
            ]
        }]));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime
            .block_on(compile_weka_trace_input_timed(
                config,
                &tokenizer,
                Some(&recorder),
            ))
            .unwrap();
        let timings = recorder.finish();
        assert_eq!(
            timings.phase_names(),
            vec![
                "load_documents",
                "parse_traces",
                "normalize_timestamps",
                "build_corpus",
                "parallel_lower",
                "merge_pools",
            ],
            "the receipt must reuse the AIPERF_WEKA_TIMING vocabulary: {:?}",
            timings.spans
        );
        // Spans are a mark-to-mark sequence, so each starts where the previous
        // ended.
        for pair in timings.spans.windows(2) {
            assert_eq!(pair[0].end_ns, pair[1].start_ns, "{:?}", timings.spans);
        }
    }

    #[test]
    fn cross_trace_import_relocates_partial_views_holes_and_all_metadata_handles() {
        use aiperf_core::model::graph::model::{GraphRecord, LlmNode, LlmRequestSpec};
        use aiperf_core::segment_store::program::{Hole, PromptItem, SpliceKey};
        let mut source = LayeredSegmentBuilder::new();
        let body = br#"{"role":"user","content":"name"}"#;
        let wrapped = [b"xx".as_slice(), body, b"yy".as_slice()].concat();
        let wire = source.intern_raw(wrapped).unwrap();
        let partial = source
            .view(wire)
            .unwrap()
            .slice(2..2 + body.len() as u32)
            .unwrap();
        let headers = source.intern_raw(br#"{"x-id":"value"}"#).unwrap();
        let tools = source.intern_raw(b"[]").unwrap();
        let extra = source.intern_raw(b"{}").unwrap();
        let response = source
            .intern_raw(br#"{"role":"assistant","content":"reply"}"#)
            .unwrap();
        let mut programs = ProgramBuilder::new();
        let prefix = programs
            .node(None, &[PromptItem::Seg(partial)], 3, 0, &source)
            .unwrap();
        let leaf = programs
            .node(
                Some(prefix),
                &[PromptItem::Patched {
                    wire: partial,
                    holes: vec![Hole {
                        range: 26..30,
                        value: 0,
                    }]
                    .into_boxed_slice(),
                    from: SpliceKey(0),
                }],
                3,
                0,
                &source,
            )
            .unwrap();
        let mut node: LlmNode = serde_json::from_value(json!({"output":"reply"})).unwrap();
        node.program = leaf;
        node.metadata
            .insert("extra_headers_handle".into(), json!(headers.raw()));
        node.request = Some(LlmRequestSpec::new(
            Some(tools),
            Some("model".into()),
            Some(extra),
        ));
        node.recorded_assistant_response = Some(response);
        let mut plan = graph_plan(
            GraphRecord {
                programs: programs.finish(),
                program_channels: Arc::new(vec!["ids".into()]),
                nodes: BTreeMap::from([("call".into(), node.into())]).into(),
                ..GraphRecord::default()
            },
            "relocate".into(),
        );
        let source = source.freeze().unwrap();
        let mut target = LayeredSegmentBuilder::new();
        target.intern_raw(b"unrelated target bytes").unwrap();
        import_staged_plan(&mut plan, &source, &mut target).unwrap();
        assert_eq!(plan.graph.programs.node(leaf).unwrap().prefix, Some(prefix));
        let [PromptItem::Seg(relocated)] = plan.graph.programs.own_items(prefix).unwrap() else {
            panic!("prefix view");
        };
        assert_ne!(*relocated, partial);
        assert_eq!(target.bytes(*relocated).unwrap(), body);
        let [PromptItem::Patched { wire, holes, from }] =
            plan.graph.programs.own_items(leaf).unwrap()
        else {
            panic!("patched view");
        };
        assert_eq!(target.bytes(*wire).unwrap(), body);
        assert_eq!(holes[0].range, 26..30);
        assert_eq!(*from, SpliceKey(0));
        let node = plan.graph.nodes["call"].as_llm().unwrap();
        let request = node.request.as_ref().unwrap();
        for (original, relocated) in [
            (
                headers,
                Handle::from_raw(node.metadata["extra_headers_handle"].as_u64().unwrap()),
            ),
            (tools, request.tools.unwrap()),
            (extra, request.additional_body.unwrap()),
            (response, node.recorded_assistant_response.unwrap()),
        ] {
            assert_eq!(
                source.required_node(original).unwrap().metadata,
                target.required_node(relocated).unwrap().metadata
            );
            assert_eq!(
                source.bytes(source.view(original).unwrap()).unwrap(),
                target.bytes(target.view(relocated).unwrap()).unwrap()
            );
        }
    }

    #[test]
    fn cross_trace_import_preserves_exact_role_wire_and_tokens() {
        let mut source = LayeredSegmentBuilder::new();
        let wire = br#"{"role":"user","content":"x"}"#;
        let root = source.intern_message("user", wire, [1, 2]).unwrap();
        assert_eq!(root, source.intern_message("user", wire, [1, 2]).unwrap());
        source.intern_message("assistant", wire, [1, 2]).unwrap();
        source
            .intern_message("user", br#"{"role":"user","content":"y"}"#, [1, 2])
            .unwrap();
        source.intern_message("user", wire, [1, 3]).unwrap();
        let source = source.freeze().unwrap();
        let mut target = LayeredSegmentBuilder::new();
        let mut plan = graph_plan(Default::default(), "exact".into());
        import_staged_plan(&mut plan, &source, &mut target).unwrap();
        assert_eq!(source.len(), 4);
        assert_eq!(target.len(), 4);
        import_staged_plan(&mut plan, &source, &mut target).unwrap();
        assert_eq!(target.len(), 4);
        for handle in source.handles() {
            let imported = target.import_node(&source, handle).unwrap();
            assert_eq!(
                source.required_node(handle).unwrap().metadata,
                target.required_node(imported).unwrap().metadata
            );
            assert_eq!(
                source.bytes(source.view(handle).unwrap()).unwrap(),
                target.bytes(target.view(imported).unwrap()).unwrap()
            );
        }
    }

    #[tokio::test]
    async fn cross_trace_prompts_share_arena_segments_and_prefixes() {
        let trace = |id: &str, hashes: [u32; 4]| {
            json!({
                "id": id, "models": ["m"], "block_size": 16,
                "hash_id_scope": "global",
                "requests": [
                    {"t": 0, "type": "n", "model": "m", "in": 32,
                     "out": 16, "hash_ids": hashes[..2]},
                    {"t": 1, "type": "n", "model": "m", "in": 64,
                     "out": 16, "hash_ids": hashes}
                ]
            })
        };
        let documents = [
            trace("a", [1, 2, 3, 4]),
            trace("b", [1, 2, 3, 4]),
            trace("c", [9, 10, 11, 12]),
        ];
        let tokenizer = TiktokenTokenizer::builtin();
        let mut separate_segments = 0;
        let mut expected = Vec::new();
        for document in &documents {
            let bundle = compile_weka_trace_input(weka_test_config(json!([document])), &tokenizer)
                .await
                .unwrap();
            separate_segments += bundle.segments.len();
            let graph = &bundle.programs[0].profiling.graph;
            expected.push(
                (0..2)
                    .map(|turn| {
                        prompt_handles(
                            graph,
                            &format!("{}:{turn}", bundle.programs[0].profiling.trace.id),
                            bundle.segments.as_ref(),
                        )
                        .into_iter()
                        .map(|handle| message_identity(bundle.segments.as_ref(), handle))
                        .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let bundle = compile_weka_trace_input(weka_test_config(json!(documents)), &tokenizer)
            .await
            .unwrap();
        let graphs = bundle
            .programs
            .iter()
            .map(|program| &program.profiling.graph)
            .collect::<Vec<_>>();
        assert_eq!(bundle.segments.len(), separate_segments - 3);
        assert!(Arc::ptr_eq(&graphs[0].programs, &graphs[1].programs));
        assert!(Arc::ptr_eq(&graphs[0].programs, &graphs[2].programs));
        for (index, id) in ["a", "b", "c"].into_iter().enumerate() {
            for (turn, expected_turn) in expected[index].iter().enumerate() {
                let actual = prompt_handles(
                    graphs[index],
                    &format!("{id}:{turn}"),
                    bundle.segments.as_ref(),
                )
                .into_iter()
                .map(|handle| message_identity(bundle.segments.as_ref(), handle))
                .collect::<Vec<_>>();
                assert_eq!(&actual, expected_turn);
            }
        }
        for turn in 0..2 {
            let a = graphs[0].nodes[&format!("a:{turn}")]
                .as_llm()
                .unwrap()
                .program;
            let b = graphs[1].nodes[&format!("b:{turn}")]
                .as_llm()
                .unwrap()
                .program;
            let c = graphs[2].nodes[&format!("c:{turn}")]
                .as_llm()
                .unwrap()
                .program;
            assert_eq!(a, b);
            assert_ne!(a, c);
        }
        assert_eq!(graphs[0].programs.item_count(), 6);
    }

    #[tokio::test]
    async fn merged_layers_preserve_dedup_and_resolve_every_handle() {
        let trace = |id: &str, hashes: [u32; 4]| {
            json!({
                "id": id, "models": ["m"], "block_size": 16,
                "hash_id_scope": "global",
                "requests": [
                    {"t": 0, "type": "n", "model": "m", "in": 32,
                     "out": 16, "hash_ids": hashes[..2]},
                    {"t": 1, "type": "n", "model": "m", "in": 64,
                     "out": 16, "hash_ids": hashes}
                ]
            })
        };
        let documents = [
            trace("a", [1, 2, 3, 4]),
            trace("b", [1, 2, 3, 4]),
            trace("c", [9, 10, 11, 12]),
        ];
        let tokenizer = TiktokenTokenizer::builtin();
        let single = compile_weka_trace_input(weka_test_config(json!(documents)), &tokenizer)
            .await
            .unwrap();
        // Adoption publishes each staging layer as its own merged layer, which
        // is what keeps a corpus whose total content exceeds one layer's `u32`
        // capacity addressable.
        let layered = compile_weka_trace_input_with_source_timed(
            weka_test_config(json!(documents)),
            &tokenizer,
            "layered test",
            None,
        )
        .await
        .unwrap();
        assert!(
            layered.segments.snapshot_layout().next_layer >= 3,
            "expected one merged layer per trace, got {:?}",
            layered.segments.snapshot_layout()
        );
        // Splitting layers must not change content identity or dedup: the same
        // nodes are stored, every handle still resolves, and every node's
        // prompt resolves to the same message identities as the single-layer
        // compile.
        assert_eq!(layered.segments.len(), single.segments.len());
        for handle in layered.segments.handles() {
            assert!(
                layered.segments.required_node(handle).is_ok(),
                "layered store lost handle {handle:?}"
            );
        }
        assert_eq!(layered.programs.len(), single.programs.len());
        for (layered_program, single_program) in layered.programs.iter().zip(&single.programs) {
            let layered_graph = &layered_program.profiling.graph;
            let single_graph = &single_program.profiling.graph;
            let trace_id = &layered_program.profiling.trace.id;
            for turn in 0..2 {
                let name = format!("{trace_id}:{turn}");
                let layered_prompt =
                    prompt_handles(layered_graph, &name, layered.segments.as_ref())
                        .into_iter()
                        .map(|handle| message_identity(layered.segments.as_ref(), handle))
                        .collect::<Vec<_>>();
                let single_prompt = prompt_handles(single_graph, &name, single.segments.as_ref())
                    .into_iter()
                    .map(|handle| message_identity(single.segments.as_ref(), handle))
                    .collect::<Vec<_>>();
                assert_eq!(layered_prompt, single_prompt, "{name}");
                // Every content handle a node carries must resolve in the
                // layered store, including the recorded assistant response.
                let node = layered_graph.nodes[&name].as_llm().unwrap();
                if let Some(handle) = node.recorded_assistant_response {
                    layered.segments.required_node(handle).unwrap();
                }
                for handle in node.current_turn_messages.iter().flatten() {
                    layered.segments.required_node(*handle).unwrap();
                }
            }
        }
    }

    #[tokio::test]
    async fn declared_block_size_preserves_shared_prompt_segments() {
        // Both sides of the oracle plugin default (64) must use the trace's
        // declaration. Segment identity avoids accidental lexical token-prefix
        // collisions; stored token lengths establish the exact shared size.
        for block_size in [16, 128] {
            let trace = json!({
                "id": "declared-size",
                "models": ["m"],
                "block_size": block_size,
                "hash_id_scope": "global",
                "requests": [
                    {"t": 0, "type": "n", "model": "m", "in": 4 * block_size,
                     "out": block_size, "hash_ids": [1, 2, 3, 4]},
                    {"t": 1, "type": "n", "model": "m", "in": 6 * block_size,
                     "out": block_size, "hash_ids": [1, 2, 3, 4, 5, 6]},
                    {"t": 2, "type": "n", "model": "m", "in": 8 * block_size,
                     "out": block_size, "hash_ids": [1, 2, 3, 4, 5, 6, 7, 8]}
                ]
            });
            let bundle = compile_weka_trace_input(
                weka_test_config(json!([trace])),
                &TiktokenTokenizer::builtin(),
            )
            .await
            .expect("declared-size trace compiles");
            let graph = &bundle.programs[0].profiling.graph;
            let prompts: Vec<Vec<Handle>> = (0..3)
                .map(|turn| {
                    prompt_handles(
                        graph,
                        &format!("declared-size:{turn}"),
                        bundle.segments.as_ref(),
                    )
                })
                .collect();
            let token_count = |handles: &[Handle]| -> usize {
                handles
                    .iter()
                    .map(|handle| {
                        bundle
                            .segments
                            .required_node(*handle)
                            .unwrap()
                            .token_count()
                            .unwrap()
                    })
                    .sum()
            };
            for (prompt, blocks) in prompts.iter().zip([4, 6, 8]) {
                assert_eq!(token_count(prompt), blocks * block_size);
            }
            for pair in prompts.windows(2) {
                let shared_segments = pair[0]
                    .iter()
                    .zip(&pair[1])
                    .take_while(|(left, right)| left == right)
                    .count();
                assert_eq!(
                    shared_segments,
                    pair[0].len(),
                    "trace block_size={block_size} must share the previous {}-token prompt",
                    token_count(&pair[0])
                );
            }
        }
    }

    /// One trace with a single top-level request and one subagent marker whose
    /// children carry the given raw nested timestamps. Every leaf stays active
    /// for 100 seconds so each child start lands inside its causal parent's
    /// active window and the scheduler anchors it with a start-to-start delay
    /// edge (the raw scheduled child time relative to the parent's start).
    fn weka_subagent_trace(id: &str, marker_t: f64, agent_id: &str, inner_ts: &[f64]) -> Value {
        let inner: Vec<Value> = inner_ts
            .iter()
            .enumerate()
            .map(|(index, t)| {
                json!({"t": t, "type": "n", "model": "m", "in": 16, "out": 1,
                       "hash_ids": [index + 2], "api_time": 100})
            })
            .collect();
        json!({
            "id": id,
            "models": ["m"],
            "block_size": 16,
            "hash_id_scope": "global",
            "requests": [
                {"t": 0, "type": "n", "model": "m", "in": 16, "out": 1,
                 "hash_ids": [1], "api_time": 100},
                {"t": marker_t, "type": "subagent", "agent_id": agent_id,
                 "subagent_type": "x", "status": "completed", "models": ["m"],
                 "requests": inner}
            ]
        })
    }

    /// Every scheduled predecessor-to-child delay, keyed by (source, target).
    fn scheduled_delays(bundle: &GraphInputBundle) -> BTreeMap<(String, String), f64> {
        let mut delays = BTreeMap::new();
        for program in &bundle.programs {
            for edge in &program.profiling.graph.edges {
                if let Some(delay) = edge.delay_after_predecessor_start_us {
                    delays.insert((edge.source.clone(), edge.target.clone()), delay);
                }
            }
        }
        delays
    }

    /// Every scheduled predecessor-completion-to-child delay, keyed by
    /// (source, target). Explicit same-chain continuations replay the full
    /// inter-turn delay from the predecessor's ACTUAL completion
    /// (graph-recorded-trace trie/timing.rs `completion_edge`), so
    /// those edges land here rather than in `scheduled_delays`.
    fn completion_delays(bundle: &GraphInputBundle) -> BTreeMap<(String, String), f64> {
        let mut delays = BTreeMap::new();
        for program in &bundle.programs {
            for edge in &program.profiling.graph.edges {
                if let Some(delay) = edge.delay_after_predecessor_us {
                    delays.insert((edge.source.clone(), edge.target.clone()), delay);
                }
            }
        }
        delays
    }

    #[tokio::test]
    async fn auto_relative_shifts_every_subagent_child_corpus_wide() {
        let mut config = weka_test_config(json!([
            // Absolute-looking anchor evidence: children align with the marker.
            weka_subagent_trace("a", 10.0, "sa", &[10.0, 12.0]),
            // One child preceding its marker flips the whole corpus to relative.
            weka_subagent_trace("b", 5.0, "sb", &[1.0]),
        ]));
        config.weka_nested_timestamp_basis = Some(WekaNestedTimestampBasis::Auto);

        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("relative corpus compiles");

        let delays = scheduled_delays(&bundle);
        // Trace a children shift by the marker even though they looked absolute.
        assert_eq!(delays[&("a:0".into(), "sa:0".into())], 20_000_000.0);
        assert_eq!(delays[&("b:0".into(), "sb:0".into())], 6_000_000.0);
        // The same-chain continuation sa:0 -> sa:1 replays the inter-turn
        // delay from sa:0's ACTUAL completion: sa:0 stays active for
        // 100s, so the raw 2s gap is fully absorbed and the edge carries a
        // zero completion delay instead of a start delay.
        assert!(!delays.contains_key(&("sa:0".into(), "sa:1".into())));
        assert_eq!(
            completion_delays(&bundle)[&("sa:0".into(), "sa:1".into())],
            0.0
        );

        let warning_facts = &bundle.metadata.warning_facts;
        assert_eq!(warning_facts.len(), 1, "{warning_facts:?}");
        assert_eq!(
            warning_facts[0].code,
            "weka_nested_timestamp_basis_conflict"
        );
        assert_eq!(warning_facts[0].context["basis"], "relative");
        assert_eq!(
            warning_facts[0].context["message"],
            "Auto-selected relative Weka timestamps while also finding absolute-looking \
             anchor evidence at Trace 'a' in WEKA source, subagent 'sa' (marker=10.0, \
             first_inner=10.0); honoring the corpus-wide ordering heuristic because \
             timestamp values cannot prove their basis."
        );
    }

    #[tokio::test]
    async fn explicit_absolute_rejects_a_pre_marker_child() {
        let mut config = weka_test_config(json!([weka_subagent_trace("x", 5.0, "c", &[1.0])]));
        config.weka_nested_timestamp_basis = Some(WekaNestedTimestampBasis::Absolute);

        let error = match compile_weka_trace_input(config, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("an explicit absolute basis must reject a pre-marker child"),
            Err(error) => error,
        };
        assert_eq!(
            error.0,
            "Trace 'x' in WEKA source, subagent 'c': inner request[0] timestamp 1.0 \
             precedes its marker timestamp 5.0 under the absolute timestamp basis"
        );
    }

    #[tokio::test]
    async fn sub_microsecond_pre_marker_child_clamps_to_the_marker() {
        let config = weka_test_config(json!([weka_subagent_trace("x", 2.0, "c", &[2.0 - 5e-7])]));

        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("within-epsilon jitter clamps instead of rejecting");

        // The child lands exactly on its marker rather than 0.5us before it.
        assert_eq!(
            scheduled_delays(&bundle)[&("x:0".into(), "c:0".into())],
            2_000_000.0
        );
        assert_eq!(bundle.metadata.warning_facts, Vec::new());
    }

    #[tokio::test]
    async fn zero_markers_compile_under_the_equivalent_absolute_basis() {
        let config = weka_test_config(json!([weka_subagent_trace("x", 0.0, "c", &[0.0, 1.0])]));

        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("zero markers make both bases equivalent");

        // c:0 -> c:1 is an explicit same-chain continuation, so it anchors
        // on c:0's ACTUAL completion: c:0's 100s active window
        // absorbs the raw 1s gap, leaving a zero completion delay and no
        // start delay.
        assert!(!scheduled_delays(&bundle).contains_key(&("c:0".into(), "c:1".into())));
        assert_eq!(
            completion_delays(&bundle)[&("c:0".into(), "c:1".into())],
            0.0
        );
        assert_eq!(bundle.metadata.warning_facts, Vec::new());
    }

    #[tokio::test]
    async fn relative_shift_that_overflows_milliseconds_is_rejected() {
        let mut config = weka_test_config(json!([weka_subagent_trace("o", 1e305, "c", &[1e305])]));
        config.weka_nested_timestamp_basis = Some(WekaNestedTimestampBasis::Relative);

        let error = match compile_weka_trace_input(config, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("a canonical sum that overflows milliseconds must fail"),
            Err(error) => error,
        };
        assert_eq!(
            error.0,
            "Trace 'o' in WEKA source, subagent 'c': canonical inner request[0].t after \
             adding marker 1e305 must be finite, non-negative, and representable in \
             milliseconds, got 2e305"
        );
    }

    #[tokio::test]
    async fn negative_child_timestamp_is_rejected() {
        let config = weka_test_config(json!([weka_subagent_trace("x", 1.0, "c", &[-1.0])]));

        let error = match compile_weka_trace_input(config, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("a negative nested timestamp must fail"),
            Err(error) => error,
        };
        assert!(
            error
                .0
                .contains("requests[1].requests[0].t must be finite and non-negative"),
            "{}",
            error.0
        );
    }

    #[tokio::test]
    async fn nested_subagent_children_shift_by_the_canonical_marker_time() {
        let trace = json!({
            "id": "n",
            "models": ["m"],
            "block_size": 16,
            "hash_id_scope": "global",
            "requests": [
                {"t": 0, "type": "n", "model": "m", "in": 16, "out": 1,
                 "hash_ids": [1], "api_time": 100},
                {"t": 4, "type": "subagent", "agent_id": "outer",
                 "subagent_type": "x", "status": "completed", "models": ["m"],
                 "requests": [
                     {"t": 1, "type": "subagent", "agent_id": "inner",
                      "subagent_type": "x", "status": "completed", "models": ["m"],
                      "requests": [
                          {"t": 0.5, "type": "n", "model": "m", "in": 16, "out": 1,
                           "hash_ids": [2]}
                      ]},
                     {"t": 2, "type": "n", "model": "m", "in": 16, "out": 1,
                      "hash_ids": [3]}
                 ]}
            ]
        });
        let config = weka_test_config(json!([trace]));

        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("nested relative markers compile");

        let delays = scheduled_delays(&bundle);
        // Relative basis: outer's children become 4+1 and 4+2; the inner leaf
        // then shifts by the canonical nested marker time (5+0.5).
        assert_eq!(delays[&("n:0".into(), "inner:0".into())], 5_500_000.0);
        assert_eq!(delays[&("n:0".into(), "outer:0".into())], 6_000_000.0);
    }

    #[tokio::test]
    async fn repeated_compilation_of_one_source_is_a_fixed_point() {
        let documents = || {
            json!([
                weka_subagent_trace("a", 10.0, "sa", &[10.0, 12.0]),
                weka_subagent_trace("b", 5.0, "sb", &[1.0]),
            ])
        };

        let first =
            compile_weka_trace_input(weka_test_config(documents()), &TiktokenTokenizer::builtin())
                .await
                .expect("first compile");
        let second =
            compile_weka_trace_input(weka_test_config(documents()), &TiktokenTokenizer::builtin())
                .await
                .expect("second compile");

        // Native preparation always re-reads the raw source, so every compile
        // canonicalizes exactly once and lands on the same fixed point.
        assert_eq!(scheduled_delays(&first), scheduled_delays(&second));
        assert_eq!(first.metadata.warning_facts, second.metadata.warning_facts);
    }

    /// Stable fold over a loaded bundle: every accessible content node in store
    /// order, then every root program in bundle order.
    ///
    /// Handle identities are part of the fold because the merge assigns them,
    /// so anything that let completion order decide content or program identity
    /// changes this string.
    fn bundle_digest(bundle: &GraphInputBundle) -> String {
        use std::fmt::Write as _;

        let store: &dyn SegmentStore = bundle.segments.as_ref();
        let mut digest = String::new();
        for handle in store.handles() {
            let node = store
                .required_node(handle)
                .expect("accessible content node");
            write!(digest, "{}|{:?}|", handle.raw(), node.metadata).expect("write to string");
            if let Some(view) = node.bytes {
                write!(digest, "{:?}", store.bytes(view).expect("accessible bytes"))
                    .expect("write to string");
            }
            digest.push(';');
        }
        for program in &bundle.programs {
            write!(
                digest,
                "{}|{}|{};",
                program.profiling.trace.id,
                program.profiling.graph.programs.len(),
                program.profiling.graph.nodes.len()
            )
            .expect("write to string");
        }
        digest
    }

    /// The merge's relocation pass runs on the lowering fan-out, so the loaded
    /// content must not depend on how many workers ran it, and it must still
    /// import in by-id order.
    ///
    /// The merge imports traces in a fixed by-id order precisely so that equal
    /// compiled lineages and prompt prefixes share one owner across traces. The
    /// source below is emitted in `c`, `a`, `b` order, so a merge that followed
    /// document order, parallel completion order, or any other order produces a
    /// different root order and a different bundle digest.
    #[test]
    fn merge_output_is_independent_of_the_worker_count() {
        let documents = || {
            json!([
                {
                    "id": "c",
                    "models": ["m"],
                    "block_size": 4,
                    "hash_id_scope": "global",
                    "requests": [
                        {"t": 0, "type": "n", "model": "m", "in": 16, "out": 4,
                         "hash_ids": [1, 2, 3, 4]},
                        {"t": 1, "type": "n", "model": "m", "in": 24, "out": 4,
                         "hash_ids": [1, 2, 3, 4, 5, 6]}
                    ]
                },
                weka_subagent_trace("a", 10.0, "sa", &[10.0, 12.0]),
                weka_subagent_trace("b", 5.0, "sb", &[1.0])
            ])
        };
        let compile = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("rayon pool");
            pool.install(|| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("current-thread runtime");
                runtime
                    .block_on(compile_weka_trace_input(
                        weka_test_config(documents()),
                        &TiktokenTokenizer::builtin(),
                    ))
                    .expect("compile")
            })
        };

        let single = compile(1);
        assert_eq!(bundle_digest(&single), bundle_digest(&compile(8)));
        let roots: Vec<&str> = single
            .programs
            .iter()
            .map(|program| program.profiling.trace.id.as_str())
            .collect();
        assert_eq!(roots, ["a", "b", "c"]);
    }

    /// A subagent's first turn keeps the parent turn's message layout over the
    /// shared hash prefix, then adds the rest as ONE user message.
    ///
    /// Upstream default-on `AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES`
    /// (`environment.py` for the default-on switch,
    /// `weka_synth_buf.py` for the loader); the tokens are
    /// unchanged, only the message boundaries move.
    #[tokio::test]
    async fn subagent_first_turn_keeps_the_parent_message_layout() {
        let trace = json!({
            "id": "fork",
            "models": ["m"],
            "block_size": 16,
            "hash_id_scope": "global",
            "requests": [
                {"t": 0, "type": "n", "model": "m", "in": 32, "out": 16,
                 "hash_ids": [1, 2], "api_time": 1},
                {"t": 1, "type": "n", "model": "m", "in": 80, "out": 16,
                 "hash_ids": [1, 2, 3, 4, 5], "api_time": 1},
                {"t": 2, "type": "subagent", "agent_id": "child",
                 "subagent_type": "x", "status": "completed", "models": ["m"],
                 "requests": [
                     {"t": 2, "type": "n", "model": "m", "in": 112, "out": 16,
                      "hash_ids": [1, 2, 3, 4, 5, 90, 91], "api_time": 1}
                 ]}
            ]
        });
        let bundle = compile_weka_trace_input(
            weka_test_config(json!([trace])),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
        let graph = &bundle.programs[0].profiling.graph;
        let roles = |node: &str| -> Vec<String> {
            prompt_handles(graph, node, bundle.segments.as_ref())
                .into_iter()
                .map(|handle| message_identity(bundle.segments.as_ref(), handle).0)
                .collect()
        };
        // Parent turn 1: user[1,2] + assistant[3] + user[4,5].
        assert_eq!(roles("fork:1"), ["user", "assistant", "user"]);
        // Child turn 0 keeps those three messages and adds one user message for
        // its own two blocks. The linear split would have emitted a fourth
        // assistant message for the parent's recorded response.
        assert_eq!(roles("child:0"), ["user", "assistant", "user", "user"]);
        let tokens: usize = prompt_handles(graph, "child:0", bundle.segments.as_ref())
            .into_iter()
            .map(|handle| {
                bundle
                    .segments
                    .required_node(handle)
                    .unwrap()
                    .token_count()
                    .unwrap()
            })
            .sum();
        assert_eq!(tokens, 7 * 16);
    }

    #[tokio::test]
    async fn inline_sonnet_trace_lowers_nested_start_anchor_and_materialized_messages() {
        let config = RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(json!({
                "id": "root",
                "models": ["m"],
                "block_size": 16,
                "hash_id_scope": "global",
                "requests": [
                    {"t": 0, "type": "s", "model": "m", "in": 32, "out": 8,
                     "hash_ids": [1, 2], "api_time": 2, "ttft": 0.5},
                    {"t": 0.5, "type": "subagent", "agent_id": "child",
                     "subagent_type": "x", "status": "completed", "models": ["m"],
                     "requests": [
                         {"t": 0.5, "type": "n", "model": "m", "in": 16,
                          "out": 4, "hash_ids": [9], "api_time": 0.5}
                     ]}
                ]
            }))),
            root_limit: None,
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        };
        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .unwrap();
        let graph = &bundle.programs[0].profiling.graph;
        assert_eq!(graph.nodes.len(), 2);
        let edge = graph
            .edges
            .iter()
            .find(|edge| edge.target == "child:0")
            .unwrap();
        assert_eq!(edge.source, "root:0");
        assert_eq!(edge.delay_after_predecessor_start_us, Some(500_000.0));
        let handle = prompt_handles(graph, "root:0", bundle.segments.as_ref())[0];
        assert!(matches!(
            bundle.segments.required_node(handle).unwrap().kind(),
            ContentKind::Message
        ));
    }

    #[tokio::test]
    async fn multi_trace_cap_stops_before_decoding_unselected_documents() {
        let selected = json!({
            "id": "selected",
            "models": ["m"],
            "block_size": 16,
            "hash_id_scope": "global",
            "requests": [
                {"t": 0, "type": "n", "model": "m", "in": 16, "out": 1,
                 "hash_ids": [1]}
            ]
        });
        let config = RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(json!([
                selected,
                {"id": "selected", "invalid_after_cap": true}
            ]))),
            root_limit: Some(1),
            max_context_length: None,
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        };

        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("the cap must stop the schema scan after one eligible trace");
        assert_eq!(bundle.programs.len(), 1);
        assert_eq!(bundle.programs[0].profiling.trace.id, "selected");
    }

    #[tokio::test]
    async fn multi_trace_selection_filters_before_applying_the_root_cap() {
        let trace = |id: &str, input_tokens: usize| {
            json!({
                "id": id,
                "models": ["m"],
                "block_size": 16,
                "hash_id_scope": "global",
                "requests": [
                    {"t": 0, "type": "n", "model": "m", "in": input_tokens,
                     "out": 1, "hash_ids": [1]}
                ]
            })
        };
        let config = RecordedTraceInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(json!([
                trace("too-large", 64),
                trace("first-eligible", 16),
                {"id": "unread-after-cap", "invalid": true}
            ]))),
            root_limit: Some(1),
            max_context_length: Some(17),
            max_osl: None,
            idle_gap_cap_seconds: Some(60.0),
            prompt_corpus: PromptCorpus::Sonnet,
            content_root_seed: 42,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis: None,
        };

        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("selection must filter before capping");
        assert_eq!(bundle.programs.len(), 1);
        assert_eq!(bundle.programs[0].profiling.trace.id, "first-eligible");
    }

    #[tokio::test]
    async fn all_context_rejected_traces_report_the_smallest_peak() {
        let trace = |id: &str, input_tokens: usize| {
            json!({
                "id": id,
                "models": ["m"],
                "block_size": 16,
                "hash_id_scope": "global",
                "requests": [{
                    "t": 0,
                    "type": "n",
                    "model": "m",
                    "in": input_tokens,
                    "out": 4,
                    "hash_ids": [1]
                }]
            })
        };
        let error = match compile_weka_trace_input(
            RecordedTraceInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(json!([
                    trace("larger", 120),
                    trace("smaller", 40)
                ]))),
                root_limit: None,
                max_context_length: Some(20),
                max_osl: None,
                idle_gap_cap_seconds: Some(60.0),
                prompt_corpus: PromptCorpus::Sonnet,
                content_root_seed: 42,
                window_size: None,
                suppress_preparation_timing: false,
                weka_nested_timestamp_basis: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("every trace exceeds the context cap"),
            Err(error) => error,
        };

        assert!(
            error.0.contains("No eligible traces in WEKA source after filter-then-cap (scanned 2, --max-context-length=20"),
            "{}",
            error.0
        );
        assert!(
            error.0.contains("Smallest trace requires 44 tokens; raise --max-context-length to at least that (e.g. --max-context-length 44) to admit any trace."),
            "{}",
            error.0
        );
    }

    /// The direct-execute door converts inline `records` to `\n`-delimited
    /// Bytes so wide hash ids never round through `f64`; the compiler gate
    /// must still see the corpus as multi-trace and apply filter-then-cap.
    #[tokio::test]
    async fn bytes_source_with_multiple_traces_still_filters_then_caps() {
        let trace = |id: &str, input_tokens: usize| {
            json!({
                "id": id,
                "models": ["m"],
                "block_size": 16,
                "hash_id_scope": "global",
                "requests": [{
                    "t": 0,
                    "type": "n",
                    "model": "m",
                    "in": input_tokens,
                    "out": 4,
                    "hash_ids": [1]
                }]
            })
        };
        let bytes = [trace("larger", 120), trace("smaller", 40)]
            .iter()
            .map(|trace| serde_json::to_string(trace).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        let error = match compile_weka_trace_input(
            RecordedTraceInputConfig {
                load: LoadConfig::new(DatasetSource::Bytes(bytes.into())),
                root_limit: None,
                max_context_length: Some(20),
                max_osl: None,
                idle_gap_cap_seconds: Some(60.0),
                prompt_corpus: PromptCorpus::Sonnet,
                content_root_seed: 42,
                window_size: None,
                suppress_preparation_timing: false,
                weka_nested_timestamp_basis: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("every trace exceeds the context cap"),
            Err(error) => error,
        };

        assert!(
            error.0.contains("No eligible traces in WEKA source after filter-then-cap (scanned 2, --max-context-length=20"),
            "{}",
            error.0
        );
        assert!(
            error.0.contains("Smallest trace requires 44 tokens; raise --max-context-length to at least that (e.g. --max-context-length 44) to admit any trace."),
            "{}",
            error.0
        );
    }

    /// One minimal trace document whose single request peaks at
    /// `input_tokens + 4` context tokens, as a sourced selection candidate.
    fn selection_doc(id: &str, input_tokens: usize) -> SourcedDocument {
        selection_doc_with_output(id, input_tokens, 4)
    }

    /// [`selection_doc`] with an explicit recorded `out` value, so a candidate
    /// can carry the zero output the emission path upgrades to one.
    fn selection_doc_with_output(
        id: &str,
        input_tokens: usize,
        output_tokens: usize,
    ) -> SourcedDocument {
        SourcedDocument {
            raw: serde_json::value::to_raw_value(&json!({
                "id": id,
                "models": ["m"],
                "block_size": 16,
                "hash_id_scope": "global",
                "requests": [{"t": 0, "type": "n", "model": "m", "in": input_tokens,
                              "out": output_tokens, "hash_ids": [1]}]
            }))
            .expect("trace document serializes"),
            origin: None,
        }
    }

    /// A recorded `out: 0` is emitted as `max_tokens: 1` (`Turn.max_tokens` is
    /// `ge=1`), so the peak-context filter must charge the same one token the
    /// wire request will carry. The pinned oracle's `_peak_output_tokens`
    /// upgrades a zero output to 1 before adding it
    /// (`src/aiperf/dataset/loader/weka_trace.py:457-467` at `a56e9873`,
    /// `return capped if capped >= 1 else 1`); charging 0 instead keeps a trace
    /// whose emitted request is one token over the configured limit, which is
    /// exactly the mid-run 4xx the filter exists to prevent.
    #[test]
    fn peak_context_charges_one_token_for_a_zero_recorded_output() {
        let documents = vec![
            selection_doc_with_output("zero-out", 20, 0),
            selection_doc("normal", 16),
        ];
        let mut config = selection_config();
        config.max_context_length = Some(20);
        let (selected, stats) = select_traces_sequential(&documents, &config, "WEKA source")
            .expect("the 16+4 trace still fits the cap");

        assert_eq!(
            selected
                .iter()
                .map(|trace| trace.id.as_str())
                .collect::<Vec<_>>(),
            vec!["normal"],
            "a 20-token prompt with an emitted 1-token output peaks at 21 and must be rejected"
        );
        assert_eq!(stats.rejected_by_maxctx, 1);
        assert_eq!(stats.eligible, 1);
        assert_eq!(stats.loaded, 1);
        assert_eq!(stats.largest_observed, 21);
        assert_eq!(stats.smallest_observed, Some(20));
    }

    /// A base config for direct selector calls; tests override the knobs. The
    /// inline source is never read by `select_traces_sequential`.
    fn selection_config() -> RecordedTraceInputConfig {
        weka_test_config(json!([]))
    }

    /// In-memory `tracing` writer for observability assertions.
    #[derive(Clone, Default)]
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    thread_local! {
        static LOG_CAPTURE: std::cell::RefCell<Option<Capture>> = const {
            std::cell::RefCell::new(None)
        };
    }

    struct CaptureWriter;

    impl std::io::Write for CaptureWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            LOG_CAPTURE.with(|sink| match sink.borrow().as_ref() {
                Some(capture) => std::io::Write::write(&mut capture.clone(), buf),
                None => Ok(buf.len()),
            })
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct RestoreCapture(Option<Capture>);

    impl Drop for RestoreCapture {
        fn drop(&mut self) {
            LOG_CAPTURE.with(|sink| *sink.borrow_mut() = self.0.take());
        }
    }

    impl Capture {
        fn contents(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }

        /// Run `f` with a DEBUG-level fmt subscriber writing into this capture.
        fn record<T>(&self, f: impl FnOnce() -> T) -> T {
            // A first hit on another test thread must see the same dispatcher:
            // tracing's single-dispatch fast path caches that thread's interest.
            static INSTALL: std::sync::Once = std::sync::Once::new();
            INSTALL.call_once(|| {
                tracing::subscriber::set_global_default(
                    tracing_subscriber::fmt()
                        .with_ansi(false)
                        .with_max_level(tracing::Level::DEBUG)
                        .with_writer(|| CaptureWriter)
                        .finish(),
                )
                .expect("install the test capture dispatcher once");
            });
            let _restore =
                RestoreCapture(LOG_CAPTURE.with(|sink| sink.replace(Some(self.clone()))));
            f()
        }
    }

    /// The six stats fields cover every scanned candidate — the largest peak
    /// comes from the rejected trace — and the cap stops the scan before the
    /// trailing documents are decoded.
    #[test]
    fn selection_stats_cover_rejected_candidates_and_cap_truncation() {
        let documents = vec![
            selection_doc("huge", 64),
            selection_doc("small", 16),
            selection_doc("never-scanned", 32),
        ];
        let mut config = selection_config();
        config.root_limit = Some(1);
        config.max_context_length = Some(40);

        let (selected, stats) = select_traces_sequential(&documents, &config, "WEKA source")
            .expect("one trace fits the cap");

        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].id, "small");
        assert_eq!(
            stats,
            WekaSelectionStats {
                scanned: 2,
                rejected_by_maxctx: 1,
                eligible: 1,
                loaded: 1,
                largest_observed: 68,
                smallest_observed: Some(20),
            }
        );
    }

    /// With no context filter every candidate is eligible and the root cap
    /// alone truncates the scan after the first document.
    #[test]
    fn selection_stats_stop_at_the_root_cap_without_a_context_filter() {
        let documents = vec![selection_doc("first", 16), selection_doc("second", 32)];
        let mut config = selection_config();
        config.root_limit = Some(1);

        let (selected, stats) = select_traces_sequential(&documents, &config, "WEKA source")
            .expect("the first trace fills the cap");

        assert_eq!(selected.len(), 1);
        assert_eq!(
            stats,
            WekaSelectionStats {
                scanned: 1,
                rejected_by_maxctx: 0,
                eligible: 1,
                loaded: 1,
                largest_observed: 20,
                smallest_observed: Some(20),
            }
        );
    }

    /// A root cap that covers every acquired document, with no context filter,
    /// leaves selection nothing to do. The parallel replacement must return the
    /// same traces in the same document order, the same six stats, and the same
    /// summary record the sequential scan emits.
    #[test]
    fn noop_selection_parallel_matches_the_sequential_scan() {
        // `Capture::record` installs its dispatcher process-globally, which
        // would swallow every sibling test's events in this binary. Run the test
        // in a child so the install cannot escape it.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::noop_selection_parallel_matches_the_sequential_scan"
            ),
            &[],
        ) {
            return;
        }
        // Deliberately not in descending-size order: the parallel parse schedules
        // longest-first, so a missing order restore would be visible here.
        let documents = vec![
            selection_doc("mid", 32),
            selection_doc("small", 16),
            selection_doc("huge", 64),
        ];
        let sizes: Vec<_> = documents
            .iter()
            .map(|document| document.raw.get().len())
            .collect();
        assert!(sizes[0] < sizes[2] && sizes[2] < sizes[1], "{sizes:?}");
        assert_eq!(
            parse_traces_lpt(&documents, false)
                .unwrap()
                .iter()
                .map(|(index, _)| *index)
                .collect::<Vec<_>>(),
            [1, 2, 0],
            "the fixture must actually permute under LPT scheduling"
        );
        let mut config = selection_config();
        config.root_limit = Some(documents.len());

        assert!(selection_is_noop(&config, documents.len()));
        let sequential_capture = Capture::default();
        let (sequential, sequential_stats) = sequential_capture
            .record(|| select_traces_sequential(&documents, &config, "WEKA source"))
            .expect("every document fits the cap");
        let parallel_capture = Capture::default();
        let (parallel, parallel_stats) = parallel_capture
            .record(|| select_all_traces_parallel(&documents, &config, "WEKA source"))
            .expect("every document fits the cap");

        assert_eq!(
            parallel
                .iter()
                .map(|trace| trace.id.as_str())
                .collect::<Vec<_>>(),
            ["mid", "small", "huge"],
            "the parallel path must restore document order"
        );
        assert_eq!(
            sequential
                .iter()
                .map(|trace| trace.id.as_str())
                .collect::<Vec<_>>(),
            ["mid", "small", "huge"]
        );
        assert_eq!(parallel_stats, sequential_stats);
        assert_eq!(
            parallel_stats,
            WekaSelectionStats {
                scanned: 3,
                rejected_by_maxctx: 0,
                eligible: 3,
                loaded: 3,
                largest_observed: 68,
                smallest_observed: Some(20),
            }
        );
        assert_eq!(
            parallel_capture
                .contents()
                .matches("weka trace selection")
                .count(),
            1,
            "the no-op path still emits exactly one selection summary"
        );
        // Compare the record body, not the whole formatted line: the fmt
        // subscriber stamps each capture with its own wall-clock timestamp.
        let summary = |capture: &Capture| {
            capture
                .contents()
                .lines()
                .find_map(|line| {
                    line.find("weka trace selection")
                        .map(|at| line[at..].to_string())
                })
                .expect("selection summary emitted")
        };
        assert_eq!(
            summary(&parallel_capture),
            summary(&sequential_capture),
            "the summary record must be identical to the sequential scan's"
        );
    }

    #[test]
    fn production_compiler_routes_a_cap_covered_corpus_to_parallel_selection() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::production_compiler_routes_a_cap_covered_corpus_to_parallel_selection"
            ),
            &[],
        ) {
            return;
        }
        let documents = [
            selection_doc("b", 16),
            selection_doc("aaa", 16),
            selection_doc("cc", 16),
        ];
        assert!(documents[1].raw.get().len() > documents[2].raw.get().len());
        assert!(documents[2].raw.get().len() > documents[0].raw.get().len());
        let input: Vec<Value> = documents
            .iter()
            .map(|document| serde_json::from_str(document.raw.get()).unwrap())
            .collect();
        let mut config = weka_test_config(Value::Array(input));
        config.root_limit = Some(documents.len());
        assert!(config.max_context_length.is_none());
        let capture = Capture::default();
        let bundle = capture
            .record(|| {
                block_on(compile_weka_trace_input(
                    config,
                    &TiktokenTokenizer::builtin(),
                ))
            })
            .unwrap();
        assert_eq!(
            bundle
                .programs
                .iter()
                .map(|program| program.profiling.trace.id.as_str())
                .collect::<Vec<_>>(),
            ["aaa", "b", "cc"],
            "lowering still restores the canonical by-id program order"
        );
        assert_eq!(
            capture
                .contents()
                .matches("WEKA no-op selection uses parallel document parsing")
                .count(),
            1,
            "the production entrypoint must actually call the no-op parallel selector"
        );
    }

    #[test]
    fn noop_selection_applies_max_osl_to_every_observed_peak() {
        let documents = vec![
            selection_doc("mid", 32),
            selection_doc("small", 16),
            selection_doc("huge", 64),
        ];
        let mut config = selection_config();
        config.root_limit = Some(documents.len() + 1);
        config.max_osl = Some(2);
        assert!(selection_is_noop(&config, documents.len()));
        let (sequential, sequential_stats) =
            select_traces_sequential(&documents, &config, "WEKA source").unwrap();
        let (parallel, parallel_stats) =
            select_all_traces_parallel(&documents, &config, "WEKA source").unwrap();
        for traces in [&sequential, &parallel] {
            assert_eq!(
                traces
                    .iter()
                    .map(|trace| trace.id.as_str())
                    .collect::<Vec<_>>(),
                ["mid", "small", "huge"]
            );
        }
        assert_eq!(parallel_stats, sequential_stats);
        assert_eq!(
            parallel_stats,
            WekaSelectionStats {
                scanned: 3,
                rejected_by_maxctx: 0,
                eligible: 3,
                loaded: 3,
                largest_observed: 66,
                smallest_observed: Some(18),
            }
        );
    }

    #[test]
    fn noop_selection_names_the_first_duplicate_in_document_order() {
        // LPT puts both long ids first, but the first repeated source id is z.
        let documents = vec![
            selection_doc("z", 16),
            selection_doc("a-much-longer-id", 16),
            selection_doc("z", 16),
            selection_doc("a-much-longer-id", 16),
        ];
        assert_eq!(
            parse_traces_lpt(&documents, false)
                .unwrap()
                .iter()
                .map(|(_, trace)| trace.id.as_str())
                .collect::<Vec<_>>(),
            ["a-much-longer-id", "a-much-longer-id", "z", "z"]
        );
        let mut config = selection_config();
        config.root_limit = Some(documents.len());
        let sequential = select_traces_sequential(&documents, &config, "WEKA source")
            .unwrap_err()
            .to_string();
        let parallel = select_all_traces_parallel(&documents, &config, "WEKA source")
            .unwrap_err()
            .to_string();
        assert_eq!(sequential, "WEKA source contains duplicate trace id \"z\"");
        assert_eq!(parallel, sequential);
    }

    fn invalid_selection_document(id: &str) -> SourcedDocument {
        SourcedDocument {
            raw: serde_json::value::to_raw_value(&json!({
                "id": id, "models": ["m"], "block_size": 8,
                "hash_id_scope": "bogus", "requests": []
            }))
            .unwrap(),
            origin: None,
        }
    }

    #[test]
    fn parallel_parse_failure_uses_the_lowest_source_index_not_lpt_or_worker_order() {
        let documents = vec![
            invalid_selection_document("first"),
            selection_doc("valid", 16),
            invalid_selection_document("a-much-longer-later-failure"),
        ];
        assert!(documents[2].raw.get().len() > documents[0].raw.get().len());
        let mut config = selection_config();
        config.root_limit = Some(documents.len());
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let error = select_all_traces_parallel(&documents, &config, "WEKA source")
                    .unwrap_err()
                    .to_string();
                assert!(error.starts_with("WEKA document 0:"), "{error}");
                assert!(error.contains("hash_id_scope"), "{error}");
                let uncapped = parse_all_traces_parallel(&documents, false)
                    .unwrap_err()
                    .to_string();
                assert_eq!(uncapped, error);
            });
        }
    }

    #[test]
    fn noop_selection_documents_parse_failure_precedence_over_an_earlier_duplicate() {
        let documents = vec![
            selection_doc("duplicate", 16),
            selection_doc("duplicate", 16),
            invalid_selection_document("later-invalid"),
        ];
        let mut config = selection_config();
        config.root_limit = Some(documents.len());
        let sequential = select_traces_sequential(&documents, &config, "WEKA source")
            .unwrap_err()
            .to_string();
        assert_eq!(
            sequential,
            "WEKA source contains duplicate trace id \"duplicate\""
        );
        let parallel = select_all_traces_parallel(&documents, &config, "WEKA source")
            .unwrap_err()
            .to_string();
        assert!(parallel.starts_with("WEKA document 2:"), "{parallel}");
        assert!(parallel.contains("hash_id_scope"), "{parallel}");
    }

    /// The no-op predicate must not swallow a cap that can still truncate, a
    /// context filter, or the uncapped path.
    #[test]
    fn selection_is_noop_only_when_nothing_can_be_dropped_or_stopped() {
        let mut config = selection_config();
        assert!(
            !selection_is_noop(&config, 3),
            "uncapped is not a selection"
        );

        config.root_limit = Some(3);
        assert!(
            selection_is_noop(&config, 3),
            "the cap covers every document"
        );
        assert!(selection_is_noop(&config, 2), "the cap exceeds the corpus");
        assert!(!selection_is_noop(&config, 4), "the cap truncates");

        config.max_context_length = Some(50);
        assert!(
            !selection_is_noop(&config, 3),
            "a context filter can still drop candidates"
        );

        config.root_limit = None;
        assert!(
            !selection_is_noop(&config, 3),
            "a lone context filter is not a no-op"
        );
    }

    /// The human summary follows the pinned oracle's `log_selection_summary`
    /// field order and labels, without the Python thousands separators.
    #[test]
    fn selection_summary_line_matches_the_oracle_shape() {
        let mut config = selection_config();
        config.root_limit = Some(2);
        config.max_context_length = Some(50);
        let stats = WekaSelectionStats {
            scanned: 3,
            rejected_by_maxctx: 1,
            eligible: 2,
            loaded: 2,
            largest_observed: 68,
            smallest_observed: Some(20),
        };

        assert_eq!(
            stats.summary_line("WEKA source", &config),
            "weka trace selection [WEKA source]: scanned 3, rejected_by_maxctx 1 \
             (--max-context-length=50), eligible 2, loaded 2 (--num-dataset-entries=2), \
             largest_observed_peak_context 68, smallest_observed_peak_context 20"
        );
    }

    /// Absent knobs and an absent smallest peak render as `None`, the same
    /// rendering `rejected_peak_context_error` uses.
    #[test]
    fn selection_summary_line_renders_absent_knobs_as_none() {
        let mut config = selection_config();
        config.root_limit = Some(5);
        let stats = WekaSelectionStats {
            scanned: 1,
            rejected_by_maxctx: 0,
            eligible: 1,
            loaded: 1,
            largest_observed: 20,
            smallest_observed: None,
        };

        let line = stats.summary_line("WEKA source", &config);
        assert!(
            line.contains("rejected_by_maxctx 0 (--max-context-length=None)"),
            "{line}"
        );
        assert!(
            line.contains("smallest_observed_peak_context None"),
            "{line}"
        );
    }

    /// The oracle logs the selection summary before raising the empty-selection
    /// error (log-then-raise): an
    /// all-rejected scan still emits its full stats line on the way out.
    #[test]
    fn selection_summary_is_logged_before_the_empty_selection_error() {
        // The first hit of the summary callsite can race the capture helper's
        // interest-cache rebuild on a sibling thread, which the helper documents
        // as able to commit a stale `never`. Run alone for the absolute
        // guarantee; the scan reads no tracing environment variable, so no
        // overlay is needed.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::selection_summary_is_logged_before_the_empty_selection_error"
            ),
            &[],
        ) {
            return;
        }
        let (result, log) = aiperf_test_support::tracing_capture::capture_logs_at_level(
            tracing::Level::DEBUG,
            || {
                let documents = vec![selection_doc("larger", 120), selection_doc("smaller", 40)];
                let mut config = selection_config();
                config.max_context_length = Some(20);
                select_traces_sequential(&documents, &config, "WEKA source")
            },
        );

        let error = match result {
            Ok(_) => panic!("every trace exceeds the context cap"),
            Err(error) => error,
        };
        assert!(
            error.0.contains(
                "No eligible traces in WEKA source after filter-then-cap (scanned 2, \
                 --max-context-length=20, --num-dataset-entries=None)"
            ),
            "{}",
            error.0
        );
        assert!(
            log.contains(
                "weka trace selection [WEKA source]: scanned 2, rejected_by_maxctx 2 \
                 (--max-context-length=20), eligible 0, loaded 0 (--num-dataset-entries=None), \
                 largest_observed_peak_context 124, smallest_observed_peak_context 44"
            ),
            "{log}"
        );
    }

    /// The success path carries the same six-field summary line.
    #[test]
    fn selection_summary_is_logged_on_the_success_path() {
        // Same interest-cache window as the sibling error-path test; see there.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::selection_summary_is_logged_on_the_success_path"
            ),
            &[],
        ) {
            return;
        }
        let (result, log) = aiperf_test_support::tracing_capture::capture_logs_at_level(
            tracing::Level::DEBUG,
            || {
                let documents = vec![selection_doc("huge", 64), selection_doc("small", 16)];
                let mut config = selection_config();
                config.root_limit = Some(1);
                config.max_context_length = Some(40);
                select_traces_sequential(&documents, &config, "WEKA source")
            },
        );
        let (selected, _) = result.expect("one trace fits the cap");

        assert_eq!(selected.len(), 1);
        assert!(
            log.contains(
                "weka trace selection [WEKA source]: scanned 2, rejected_by_maxctx 1 \
                 (--max-context-length=40), eligible 1, loaded 1 (--num-dataset-entries=1), \
                 largest_observed_peak_context 68, smallest_observed_peak_context 20"
            ),
            "{log}"
        );
        assert!(log.contains("source=WEKA source"), "{log}");
    }

    /// One trace whose single request peaks at `input_tokens + 4` context
    /// tokens.
    fn lone_peak_trace(input_tokens: usize) -> Value {
        json!({
            "id": "lone",
            "models": ["m"],
            "block_size": 16,
            "hash_id_scope": "global",
            "requests": [{"t": 0, "type": "n", "model": "m", "in": input_tokens,
                          "out": 4, "hash_ids": [1]}]
        })
    }

    /// A config with a `max_context_length` of 20 on the given source shape,
    /// under which `lone_peak_trace(120)` is over cap (peak 124).
    fn lone_over_cap_config(source: DatasetSource) -> RecordedTraceInputConfig {
        let mut config = weka_test_config(json!([]));
        config.load = LoadConfig::new(source);
        config.max_context_length = Some(20);
        config
    }

    /// The lone-trace-over-cap diagnostic — filter-then-cap scanned
    /// the one document, rejected it, and fails clearly at load time naming
    /// the cap and the smallest rejected peak (the ai-dynamo/aiperf#1106
    /// observability ask), corroborated by the oracle's
    /// no-corpus-count-condition selection.
    fn assert_lone_over_cap_rejection(error: RecordedTraceError) {
        assert!(
            error.0.contains("No eligible traces in WEKA source after filter-then-cap (scanned 1, --max-context-length=20"),
            "{}",
            error.0
        );
        assert!(
            error.0.contains("Smallest trace requires 124 tokens; raise --max-context-length to at least that (e.g. --max-context-length 124) to admit any trace."),
            "{}",
            error.0
        );
    }

    #[tokio::test]
    async fn lone_inline_trace_over_cap_is_rejected() {
        let config = lone_over_cap_config(DatasetSource::Inline(lone_peak_trace(120)));

        let error = match compile_weka_trace_input(config, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("a lone trace over the context cap must be rejected"),
            Err(error) => error,
        };
        assert_lone_over_cap_rejection(error);
    }

    /// The direct-execute door lowers inline `records` to `\n`-delimited
    /// Bytes; a lone over-cap trace in that shape is rejected too.
    #[tokio::test]
    async fn lone_bytes_trace_over_cap_is_rejected() {
        let bytes = serde_json::to_string(&lone_peak_trace(120)).unwrap();
        let config = lone_over_cap_config(DatasetSource::Bytes(bytes.into()));

        let error = match compile_weka_trace_input(config, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("a lone Bytes trace over the context cap must be rejected"),
            Err(error) => error,
        };
        assert_lone_over_cap_rejection(error);
    }

    #[tokio::test]
    async fn lone_file_trace_over_cap_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("lone.json");
        std::fs::write(&path, serde_json::to_string(&lone_peak_trace(120)).unwrap()).unwrap();
        let config = lone_over_cap_config(DatasetSource::Path(path));

        let error = match compile_weka_trace_input(config, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("a lone file trace over the context cap must be rejected"),
            Err(error) => error,
        };
        assert_lone_over_cap_rejection(error);
    }

    #[tokio::test]
    async fn lone_directory_trace_over_cap_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("lone.json"),
            serde_json::to_string(&lone_peak_trace(120)).unwrap(),
        )
        .unwrap();
        let config = lone_over_cap_config(DatasetSource::Path(directory.path().to_path_buf()));

        let error = match compile_weka_trace_input(config, &TiktokenTokenizer::builtin()).await {
            Ok(_) => panic!("a one-trace directory over the context cap must be rejected"),
            Err(error) => error,
        };
        assert_lone_over_cap_rejection(error);
    }

    /// A lone trace under the caps still compiles, and the document count
    /// keeps its one remaining role: `graph_ref` stays unset.
    #[tokio::test]
    async fn lone_trace_under_cap_is_admitted() {
        let mut config = lone_over_cap_config(DatasetSource::Inline(lone_peak_trace(12)));
        config.root_limit = Some(1);

        let bundle = compile_weka_trace_input(config, &TiktokenTokenizer::builtin())
            .await
            .expect("a lone trace under the caps compiles");
        assert_eq!(bundle.programs.len(), 1);
        assert_eq!(bundle.programs[0].profiling.trace.id, "lone");
        assert_eq!(bundle.programs[0].profiling.trace.graph_ref, None);
    }

    #[tokio::test]
    async fn empty_source_retains_its_preselection_error() {
        let error = match compile_weka_trace_input(
            RecordedTraceInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(json!([]))),
                root_limit: None,
                max_context_length: Some(20),
                max_osl: None,
                idle_gap_cap_seconds: Some(60.0),
                prompt_corpus: PromptCorpus::Sonnet,
                content_root_seed: 42,
                window_size: None,
                suppress_preparation_timing: false,
                weka_nested_timestamp_basis: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("an empty WEKA source must fail"),
            Err(error) => error,
        };
        assert_eq!(error.0, "WEKA source contains no traces");
    }

    #[tokio::test]
    async fn malformed_source_retains_its_parse_error() {
        let error = match compile_weka_trace_input(
            RecordedTraceInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(json!([{"id": "bad"}]))),
                root_limit: None,
                max_context_length: Some(20),
                max_osl: None,
                idle_gap_cap_seconds: Some(60.0),
                prompt_corpus: PromptCorpus::Sonnet,
                content_root_seed: 42,
                window_size: None,
                suppress_preparation_timing: false,
                weka_nested_timestamp_basis: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        {
            Ok(_) => panic!("a malformed WEKA source must fail"),
            Err(error) => error,
        };
        assert!(!error.0.contains("Smallest trace requires"), "{}", error.0);
    }

    /// Gate revision: the log-then-raise ordering contract of
    /// `select_traces_sequential` witnessed at the synchronous boundary —
    /// event EMISSION order, captured in `on_event` (event creation, on the
    /// emitting thread), never at writer time. The witness is immune by
    /// construction to the console layer's format-time-then-locked-write
    /// reordering and to the diagnostics stream's stdout-then-stderr
    /// concatenation, and it compares no timestamps, so same-millisecond ties
    /// and midnight-crossing time-of-day strings cannot weaken it.
    use tracing_subscriber::layer::SubscriberExt as _;

    #[derive(Clone, Default)]
    struct EmissionOrder(std::sync::Arc<std::sync::Mutex<Vec<(tracing::Level, String)>>>);

    impl EmissionOrder {
        fn events(&self) -> Vec<(tracing::Level, String)> {
            self.0.lock().expect("capture lock").clone()
        }
    }

    struct EmissionOrderLayer {
        capture: EmissionOrder,
    }

    struct MessageField(String);

    impl tracing::field::Visit for MessageField {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }

    impl<S> tracing_subscriber::Layer<S> for EmissionOrderLayer
    where
        S: tracing::Subscriber,
    {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let mut message = MessageField(String::new());
            event.record(&mut message);
            self.capture
                .0
                .lock()
                .expect("capture lock")
                .push((*event.metadata().level(), message.0));
        }
    }

    /// The summary prefix every selection scan logs, and the boundary marker
    /// the test emits strictly after the selector returns the rejection
    /// (standing in for the caller-side ERROR log).
    const ALL_REJECTED_SUMMARY: &str = "weka trace selection [WEKA source]:";
    const REJECTION_BOUNDARY: &str = "selector returned the all-rejected rejection";

    /// The oracle's log-then-raise ordering as an emission-order check: the
    /// selection summary must have been emitted before the post-return
    /// boundary marker. A missing summary, a missing marker, and reversed
    /// order are all failures.
    fn check_summary_before_rejection_boundary(
        events: &[(tracing::Level, String)],
    ) -> Result<(), String> {
        let summary_at = events
            .iter()
            .position(|(level, message)| {
                *level == tracing::Level::INFO && message.contains(ALL_REJECTED_SUMMARY)
            })
            .ok_or_else(|| format!("selection summary missing from capture: {events:?}"))?;
        let boundary_at = events
            .iter()
            .position(|(level, message)| {
                *level == tracing::Level::ERROR && message.contains(REJECTION_BOUNDARY)
            })
            .ok_or_else(|| format!("rejection boundary marker missing from capture: {events:?}"))?;
        if summary_at < boundary_at {
            Ok(())
        } else {
            Err(format!(
                "selection summary emitted after the rejection boundary \
                 (summary index {summary_at}, boundary index {boundary_at}): {events:?}"
            ))
        }
    }

    /// One WEKA document whose single leaf peaks at `16 * hashes + 4` context
    /// tokens, as a sourced document for the sequential selector.
    fn selection_raw_doc(id: &str, hashes: &[u64]) -> SourcedDocument {
        let doc = json!({
            "id": id,
            "models": ["m"],
            "block_size": 16,
            "hash_id_scope": "local",
            "tool_tokens": 0,
            "system_tokens": 0,
            "requests": [{
                "t": 0.0, "type": "n", "model": "m",
                "in": 16 * hashes.len() as u64, "out": 4,
                "hash_ids": hashes,
                "input_types": ["text"], "output_types": ["text"],
                "stop": "end_turn", "api_time": 0.05, "think_time": 0.0,
            }],
        });
        SourcedDocument {
            raw: serde_json::from_str(&serde_json::to_string(&doc).expect("serialize doc"))
                .expect("doc is valid JSON"),
            origin: None,
        }
    }

    /// The all-rejected scan logs its summary before the selector returns the
    /// rejection: the summary event must precede a boundary marker emitted
    /// strictly after the return. Had the summary moved past the boundary
    /// (caller-side logging), it would land after the marker in this capture
    /// or be absent from it — both fail.
    #[test]
    fn all_rejected_scan_logs_summary_before_returning_rejection() {
        // This test asserts an emission *order*. Run it in a fresh child so no
        // concurrent test can interleave events into the capture or mutate the
        // tracing environment underneath it.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::all_rejected_scan_logs_summary_before_returning_rejection"
            ),
            &[(WEKA_TIMING_ENV, None)],
        ) {
            return;
        }
        // Peaks 116 and 36 against a cap of 20: every trace rejected.
        let documents = vec![
            selection_raw_doc("larger", &[1, 2, 3, 4, 5, 6, 7]),
            selection_raw_doc("smaller", &[1, 2]),
        ];
        let mut config = weka_test_config(json!([]));
        config.max_context_length = Some(20);
        config.root_limit = Some(2);
        let capture = EmissionOrder::default();
        let layer = EmissionOrderLayer {
            capture: capture.clone(),
        };
        let subscriber = tracing_subscriber::registry().with(layer);
        let result = tracing::subscriber::with_default(subscriber, || {
            let result = select_traces_sequential(&documents, &config, "WEKA source");
            if result.is_err() {
                tracing::error!("{REJECTION_BOUNDARY}");
            }
            result
        });
        let error = result.expect_err("an all-rejected corpus must fail");
        assert!(
            error.0.contains(
                "No eligible traces in WEKA source after filter-then-cap (scanned 2, \
                 --max-context-length=20, --num-dataset-entries=2)"
            ),
            "{}",
            error.0
        );
        check_summary_before_rejection_boundary(&capture.events())
            .unwrap_or_else(|violation| panic!("log-then-raise ordering violated: {violation}"));
    }

    /// Negative control: the ordering witness must REJECT a reversed emission
    /// (boundary marker before the summary). An assertion that passes
    /// regardless of order would prove nothing.
    #[test]
    fn selection_ordering_witness_rejects_reversed_emission() {
        // `Capture::record` installs its dispatcher process-globally, which
        // would swallow every sibling test's events in this binary. Run the test
        // in a child so the install cannot escape it.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::selection_ordering_witness_rejects_reversed_emission"
            ),
            &[(WEKA_TIMING_ENV, None)],
        ) {
            return;
        }
        let capture = EmissionOrder::default();
        let layer = EmissionOrderLayer {
            capture: capture.clone(),
        };
        let subscriber = tracing_subscriber::registry().with(layer);
        tracing::subscriber::with_default(subscriber, || {
            tracing::error!("{REJECTION_BOUNDARY}");
            tracing::info!(
                "{ALL_REJECTED_SUMMARY} scanned 2, rejected_by_maxctx 2 (--max-context-length=20), \
                 eligible 0, loaded 0 (--num-dataset-entries=2), \
                 largest_observed_peak_context 116, smallest_observed_peak_context 36"
            );
        });
        let violation = check_summary_before_rejection_boundary(&capture.events())
            .expect_err("a reversed emission must fail the ordering witness");
        assert!(
            violation.contains("emitted after the rejection boundary"),
            "{violation}"
        );
    }

    /// Acquire one WEKA JSONL document from a temp file and return the sourced
    /// tokens the compiler parses.
    fn load_one_document(body: &str) -> Vec<SourcedDocument> {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("traces.jsonl");
        std::fs::write(&path, body).unwrap();
        let config = LoadConfig::new(DatasetSource::Path(path));
        block_on(load_weka_documents(&config)).unwrap()
    }

    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(future)
    }

    /// A hash id above `u64::MAX` survives the raw-document acquisition exactly.
    ///
    /// The acquisition frames each row's authored bytes without a `Value` round
    /// trip, so the schema's raw-text hash parser sees every digit; a `Value`
    /// decode would round this id through `f64`.
    #[test]
    fn raw_document_acquisition_preserves_a_wide_hash_id() {
        const WIDE: &str = "184467440737095516170";
        let body = format!(
            "{{\"id\":\"t0\",\"models\":[\"m\"],\"block_size\":8,\"hash_id_scope\":\"local\",\
             \"requests\":[{{\"t\":0,\"type\":\"n\",\"model\":\"m\",\"in\":1,\"out\":1,\
             \"hash_ids\":[{WIDE}]}}]}}\n"
        );
        let documents = load_one_document(&body);
        assert_eq!(documents.len(), 1);
        assert!(
            documents[0].raw.get().contains(WIDE),
            "the authored bytes must survive acquisition verbatim: {}",
            documents[0].raw.get()
        );
        let trace = parse_trace(&documents[0].raw).unwrap();
        let WekaEntry::Leaf(leaf) = &trace.requests[0] else {
            panic!("a leaf request");
        };
        assert_eq!(leaf.hashes, [WIDE.parse::<i128>().unwrap()]);
    }

    /// The raw-document framing accepts a document a `Value` decode rejects, and
    /// the WEKA schema's own full decode is what refuses it.
    ///
    /// `1e400` is outside `f64` range: the framing validates numbers lexically
    /// and keeps the document, while `parse_trace`'s full decode rejects it. The
    /// weaker seam is sound only because of that re-decode, so the failure must
    /// be a WEKA diagnostic — never a panic and never silent acceptance.
    #[test]
    fn a_document_the_raw_framing_accepts_is_rejected_by_the_schema() {
        let body = "{\"id\":\"t0\",\"models\":[\"m\"],\"block_size\":1e400,\
                    \"hash_id_scope\":\"local\",\"requests\":[]}\n";
        // The framing keeps the document: this is the weaker seam, not a bug.
        let documents = load_one_document(body);
        assert_eq!(
            documents.len(),
            1,
            "the raw framing accepts an out-of-range number"
        );
        let error = parse_trace(&documents[0].raw)
            .expect_err("the schema's full decode must reject it")
            .to_string();
        assert!(error.starts_with("WEKA trace:"), "{error}");
        assert!(error.contains("number out of range"), "{error}");
    }

    /// A fetcher that serves the Hub revision metadata, the artifact shard and
    /// the Dataset Viewer page, so one test can drive both Hugging Face routes.
    struct HuggingFaceRouteFetcher {
        metadata: bytes::Bytes,
        shard: bytes::Bytes,
        viewer_page: bytes::Bytes,
    }

    #[async_trait::async_trait]
    impl crate::dataset::DatasetFetcher for HuggingFaceRouteFetcher {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> crate::dataset::Result<bytes::Bytes> {
            if url.contains("/api/datasets/") {
                return Ok(self.metadata.clone());
            }
            if url.contains("datasets-server.huggingface.co/rows") {
                return Ok(self.viewer_page.clone());
            }
            Ok(self.shard.clone())
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> crate::dataset::Result<bytes::Bytes> {
            self.fetch(url, url, bearer_token).await
        }
    }

    const HF_ROUTE_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    /// A revision-pinned Hugging Face source keeps a schema-invalid document
    /// and the consumer rejects it, naming the document.
    ///
    /// `hash_id_scope: "bogus"` is valid JSON, so the injected-fetcher artifact
    /// route acquires it; `parse_trace` is the rejecting authority. The
    /// coordinate the acquisition recorded rides into the diagnostic, which is
    /// what names the source in the diagnostic.
    ///
    /// An injected fetcher opts out of `hf-hub` streaming, so this body takes
    /// the whole-body fallback (`rows_from_public_bytes` →
    /// `rows_from_validated_pairs`) rather than `read_jsonl_head`. That
    /// fallback lands on `JsonPointer { hf://…#/0 }` because a single-object
    /// body is one container row; a multi-line shard on the same fallback
    /// would produce `Inline { index }` instead. The production JSONL
    /// coordinate is pinned separately by
    /// `read_jsonl_head_trims_jsonl_whitespace_and_keeps_source_origin`.
    #[test]
    fn hugging_face_artifact_route_rejects_a_schema_invalid_document() {
        const BODY: &str = "{\"id\":\"t0\",\"models\":[\"m\"],\"block_size\":8,\
                            \"hash_id_scope\":\"bogus\",\"requests\":[]}";
        let fetcher = std::sync::Arc::new(HuggingFaceRouteFetcher {
            metadata: bytes::Bytes::from(
                serde_json::json!({
                    "sha": HF_ROUTE_COMMIT,
                    "siblings": [{"rfilename": "train.jsonl"}],
                })
                .to_string(),
            ),
            shard: bytes::Bytes::from(format!("{BODY}\n")),
            viewer_page: bytes::Bytes::from_static(b"{}"),
        });
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: Some(HF_ROUTE_COMMIT.into()),
        });
        config.fetcher = fetcher;

        let documents = block_on(load_weka_documents(&config))
            .expect("the artifact route must acquire the document, not reject it");
        assert_eq!(documents.len(), 1);
        // Go through the real consumer so the origin prefix is exercised.
        let error = parse_all_traces_parallel(&documents, false)
            .expect_err("the schema must reject the invalid scope")
            .to_string();
        assert!(error.contains("hash_id_scope"), "{error}");
        assert!(
            error.contains("record 0") || error.contains("hf://org/ds"),
            "the rejection must name the document it refused: {error}"
        );
    }

    #[test]
    fn noop_selection_keeps_source_coordinates_on_parse_refusal() {
        for (origin, prefix) in [
            (
                Some(crate::dataset::loader::RowOrigin::JsonPointer {
                    path: None,
                    pointer: "hf://org/ds/default/train/137".into(),
                }),
                "hf://org/ds/default/train/137:",
            ),
            (None, "WEKA document 0:"),
        ] {
            let document = SourcedDocument {
                raw: serde_json::value::to_raw_value(&json!({
                    "id": "bad", "models": ["m"], "block_size": 8,
                    "hash_id_scope": "bogus", "requests": []
                }))
                .unwrap(),
                origin,
            };
            let mut config = selection_config();
            config.root_limit = Some(1);
            let error = select_all_traces_parallel(&[document], &config, "WEKA source")
                .expect_err("the no-op selector must attribute schema errors")
                .to_string();
            assert!(error.starts_with(prefix), "{error}");
            assert!(error.contains("hash_id_scope"), "{error}");
        }
    }

    /// A Dataset Viewer Hugging Face source keeps a document the framing
    /// accepts and the schema rejects.
    ///
    /// `1e400` is outside `f64` range: the Viewer's page-envelope gate is
    /// lexical, so the row survives acquisition, and `parse_trace`'s full
    /// decode is the rejecting authority. Swapping `Skip` for `Build` makes
    /// acquisition itself reject the row, which this test would see as a load
    /// error instead of a parse error.
    #[test]
    fn hugging_face_viewer_route_rejects_a_document_the_framing_accepts() {
        const BODY: &str = "{\"id\":\"t0\",\"models\":[\"m\"],\"block_size\":1e400,\
                            \"hash_id_scope\":\"local\",\"requests\":[]}";
        let fetcher = std::sync::Arc::new(HuggingFaceRouteFetcher {
            metadata: bytes::Bytes::from_static(b"{}"),
            shard: bytes::Bytes::from_static(b""),
            viewer_page: bytes::Bytes::from(format!(
                "{{\"num_rows_total\":1,\"rows\":[{{\"row\":{BODY}}}]}}"
            )),
        });
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.fetcher = fetcher;

        let documents = block_on(load_weka_documents(&config))
            .expect("the Viewer route must acquire the document, not reject it");
        assert_eq!(documents.len(), 1);
        // Go through the real consumer so the origin prefix is exercised.
        let error = parse_all_traces_parallel(&documents, false)
            .expect_err("the schema's full decode must reject it")
            .to_string();
        assert!(error.contains("number out of range"), "{error}");
        assert!(
            error.contains("hf://org/ds/default/train/0"),
            "the rejection must name the served row: {error}"
        );
    }
}

#[cfg(test)]
mod weka_timing_env_tests {
    use super::*;

    // The requested flag is read from the process environment, so setting it in
    // the shared test process would leak into any test that queries it
    // concurrently. Each case runs in its own child, the mechanism
    // the test harness prescribes for process-wide state.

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
