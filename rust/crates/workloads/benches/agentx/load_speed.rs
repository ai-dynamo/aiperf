// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX load-speed calibration:
//! `cargo bench -p aiperf-workloads --bench agentx_load_speed`.
//!
//! Measures the public AgentX load path in ONE allocation + time interval: raw
//! JSON trace documents -> [`load_weka_traces_from_documents`] (parse, corpus-wide
//! nested-timestamp canonicalization, filter-then-cap selection) ->
//! [`convert_traces_parallel`] (preamble split, flat-chain split, subagent
//! expansion, per-turn reconstruction) -> [`build_dispatch_plan_with_cachebust`]
//! (replay schedule + transport-ready wire bodies). It prints one JSON receipt
//! line describing a single whole load: the median allocation count, allocated
//! bytes and wall time, plus the conversation count and a content checksum.
//!
//! The dispatch-plan stage is inside the measured region, not a separate probe.
//! It is the only public stage that consumes reconstructed conversations through
//! `replay::computed_dispatch` and `wire::chat_request_body`, so excluding it
//! would leave those two paths unmeasured. Stages 1-2 match the online engine
//! path (`online_execution.rs:3906`, `:4198`). Stage 3 shares
//! `replay::computed_dispatch` with the trajectory replay path, but
//! `wire::chat_request_body` is reachable only from
//! `build_dispatch_plan_with_cachebust` itself — so that half is measured here
//! and nowhere else. Note `switch::run_legacy_pipeline` is a different
//! composition — it uses `convert_trace_to_conversations` + `raw_export_trace`
//! and never reaches the dispatch plan — so it is not the model for this bench.
//!
//! Allocation counts are the primary evidence: exact integers produced by the
//! counting allocator, so comparing two builds is not sensitive to machine drift
//! on a shared host. The process-global scope is required because reconstruction
//! fans out over rayon. The pool is pinned to one worker so the receipt is a pure
//! function of the fixture; the allocator counts across threads, so a worker-count
//! change could not hide allocations anyway. Timing is reported as a secondary
//! signal. The checksum is a stable fold over the loaded conversations and the
//! emitted request bodies, so any change in loaded content is detectable
//! independently of both counters.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::model::exchange::cache_bust::{CacheBustLedger, CacheBustTarget};
use aiperf_workloads::agentx::config::WekaConfig;
use aiperf_workloads::agentx::corpus::CorpusTokenSynth;
use aiperf_workloads::agentx::hf_dataset::load_hf_weka_traces_from_jsonl;
use aiperf_workloads::agentx::loader::{
    MainReconstructOptions, ReconstructedConversation, convert_traces_parallel,
    load_weka_traces_from_documents,
};
use aiperf_workloads::agentx::replay::{DispatchItem, build_dispatch_plan_with_cachebust};
use aiperf_workloads::agentx::trace::{WekaRequest, WekaTrace};
use aiperf_workloads::agentx::trajectory_source::ReplayPhase;
use aiperf_workloads::agentx::wire::ChatRequestOptions;
use aiperf_workloads::dataset::huggingface::jsonl_source::{
    JsonRepresentation, JsonlBatch, JsonlFile, JsonlSource,
};
use serde_json::json;
use serde_json::value::RawValue;

/// Trace documents in the fixture corpus.
///
/// Overridable with `AIPERF_BENCH_TRACES` so the same binary can measure the
/// small default fixture and a corpus-scale one. The default stays small: a
/// corpus-scale run is minutes per leg, and the receipt is only comparable
/// between two legs that used the same value.
const TRACES: usize = 6;
/// Top-level main-chain turns per trace.
const MAIN_TURNS: usize = 24;
/// Interleaved flat-worker-chain turns per trace.
const WORKER_TURNS: usize = 8;
/// Inner main-chain turns per subagent.
const INNER_TURNS: usize = 6;
/// Inner flat-worker-chain turns per subagent.
const INNER_WORKER_TURNS: usize = 3;
/// Cache-block size, matching the published WEKA corpora.
const BLOCK_SIZE: i64 = 16;
/// Blocks in the main chain's first retained request.
const BASE_BLOCKS: usize = 64;
/// Blocks the main chain grows by per turn.
const GROWTH_BLOCKS: usize = 8;
/// Blocks in the flat worker chain's first request (after the shared block).
const WORKER_BASE_BLOCKS: usize = 32;
/// Blocks in a subagent's first inner request.
const INNER_BASE_BLOCKS: usize = 16;
/// Blocks in a subagent's first inner worker request (after the shared block).
const INNER_WORKER_BASE_BLOCKS: usize = 8;
/// Tokenized corpus size shared by every per-trace synth.
const CORPUS_TOKENS: usize = 4_096;
/// Model name carried by every request.
const MODEL: &str = "claude-sonnet-4-5-20250929";
/// Source label recorded in loader diagnostics.
const SOURCE_NAME: &str = "agentx-load-bench";
/// Fixed benchmark id for the cache-bust marker digest.
const BENCHMARK_ID: &str = "agentx-load-bench";
/// Fixed RNG base seed for the corpus-backed synth.
const BASE_SEED: u64 = 1234;
/// Replay instant sampled inside every trace's recorded span.
const T_STAR_MS: f64 = 20_000.0;
const WARMUP_ITERATIONS: u64 = 3;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const MEASURED_ITERATIONS: u64 = 10;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .expect("install the single-worker rayon pool");

    let traces = env_usize("AIPERF_BENCH_TRACES", TRACES);
    let measured_iterations = env_u64("AIPERF_BENCH_ITERATIONS", MEASURED_ITERATIONS);
    assert!(traces > 0, "trace count must be positive");
    assert!(measured_iterations > 0, "iteration count must be positive");

    let corpus = corpus();

    // The cache-bust target is part of the measured configuration. Prove once,
    // before measuring, that it actually changes the emitted first body: the
    // marker branch of `chat_request_body` clones the message list, the unmarked
    // branch borrows it, so identical bytes would mean the branch never ran.
    let marked = load_agentx(
        fixture_documents(traces),
        &corpus,
        CacheBustTarget::FirstTurnPrefix,
    )
    .expect("load the marked AgentX calibration fixture");
    let unmarked = load_agentx(fixture_documents(traces), &corpus, CacheBustTarget::None)
        .expect("load the unmarked AgentX calibration fixture");
    assert_ne!(
        first_body(&marked),
        first_body(&unmarked),
        "the cache-bust target must change the first dispatched body"
    );

    let mut expected_shape = None;
    for _ in 0..WARMUP_ITERATIONS {
        let loaded = load_agentx(
            fixture_documents(traces),
            &corpus,
            CacheBustTarget::FirstTurnPrefix,
        )
        .expect("warm up the AgentX calibration fixture");
        let shape = Shape::of(&loaded);
        assert!(shape.conversations > 0, "fixture loaded no conversations");
        assert!(shape.dispatches > 0, "fixture emitted no dispatches");
        expected_shape = Some(shape);
    }
    let expected_shape = expected_shape.expect("at least one warmup iteration");

    let mut allocation_counts = Vec::with_capacity(measured_iterations as usize);
    let mut allocated_bytes = Vec::with_capacity(measured_iterations as usize);
    let mut elapsed_nanos = Vec::with_capacity(measured_iterations as usize);

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for _ in 0..measured_iterations {
        // Fixture generation is setup, not load: it allocates, so it stays
        // outside the measured interval.
        let documents = fixture_documents(traces);
        let (loaded, elapsed) = if elapsed_with_probe {
            // Diagnostic: probe active while the load is timed (not a valid
            // receipt).
            let probe = AllocationProbe::start();
            let start = Instant::now();
            let loaded = load_agentx(documents, &corpus, CacheBustTarget::FirstTurnPrefix)
                .expect("load the AgentX calibration fixture");
            let elapsed = start.elapsed();
            let _ = probe.finish();
            (loaded, elapsed)
        } else {
            let start = Instant::now();
            let loaded = load_agentx(documents, &corpus, CacheBustTarget::FirstTurnPrefix)
                .expect("load the AgentX calibration fixture");
            (loaded, start.elapsed())
        };
        assert_eq!(
            Shape::of(&loaded),
            expected_shape,
            "every iteration must load the whole fixture"
        );
        elapsed_nanos.push(u64::try_from(elapsed.as_nanos()).expect("iteration fits u64"));
    }

    // Allocation pass: the same load again, this time counted. Its wall-clock is
    // not reported.
    for _ in 0..measured_iterations {
        let documents = fixture_documents(traces);
        let probe = AllocationProbe::start();
        let loaded = load_agentx(documents, &corpus, CacheBustTarget::FirstTurnPrefix)
            .expect("load the AgentX calibration fixture");
        let sample = probe.finish();
        assert_eq!(
            Shape::of(&loaded),
            expected_shape,
            "every counted iteration must load the whole fixture"
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
    }

    // Outside the measured interval: the fold itself allocates, and it must not
    // enter the counters it is used to interpret.
    let loaded = load_agentx(
        fixture_documents(traces),
        &corpus,
        CacheBustTarget::FirstTurnPrefix,
    )
    .expect("load the checksum AgentX calibration fixture");
    assert_eq!(
        Shape::of(&loaded),
        expected_shape,
        "checksum load must be the whole fixture"
    );
    let checksum = checksum(&loaded);

    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    let stage_nanos = if env_flag("AIPERF_BENCH_STAGES") {
        Some(stage_timings(
            &corpus,
            CacheBustTarget::FirstTurnPrefix,
            traces,
        ))
    } else {
        None
    };
    let mut receipt = json!({
        "format": "agentx",
        "iterations": measured_iterations,
        "allocation_count": allocation_count,
        "allocated_bytes": allocated_bytes,
        "nanoseconds": nanoseconds,
        "ns_per_conversation": per_conversation(nanoseconds, expected_shape.conversations as u64),
        "conversations": expected_shape.conversations,
        "checksum": checksum,
    });
    if let Some([parse, reconstruct, dispatch]) = stage_nanos {
        receipt["stage_parse_ns"] = json!(parse);
        receipt["stage_reconstruct_ns"] = json!(reconstruct);
        receipt["stage_dispatch_ns"] = json!(dispatch);
    }
    println!("{receipt}");

    measure_hf_jsonl(traces, measured_iterations);
}

/// The same fixture corpus as one physical JSONL source.
///
/// The online Hugging Face path hands the source-preparation stage raw batch
/// bytes, not decoded documents, so this arm frames the identical traces as
/// newline delimited rows in a single batch.
fn fixture_jsonl(traces: usize) -> JsonlSource {
    let mut bytes = Vec::with_capacity(traces * 96 * 1024);
    for trace in 0..traces {
        bytes.extend_from_slice(trace_json(trace).as_bytes());
        bytes.push(b'\n');
    }
    let len = bytes.len() as u64;
    JsonlSource {
        files: vec![JsonlFile {
            label: SOURCE_NAME.to_owned(),
            shard_index: 0,
            batches: vec![JsonlBatch {
                bytes: bytes.into(),
                source_byte_range: 0..len,
                batch_index: 0,
                stripped_bom_bytes: 0,
                representation: JsonRepresentation::Lines,
            }],
        }],
        max_rows: None,
    }
}

/// One whole HF-dataset load: physical JSONL bytes -> typed traces.
fn load_hf_jsonl(source: JsonlSource) -> Result<Vec<(String, WekaTrace)>, String> {
    load_hf_weka_traces_from_jsonl(source, SOURCE_NAME, None, None, None, None)
        .map(|(traces, _selection)| traces)
}

/// Measure the physical-source HF-dataset load and print its receipt.
///
/// This is the arm that executes the source-preparation path
/// (`hf_dataset::prepare::decode`), which the document arm above does not
/// reach. Both arms share the fixture corpus, so a content change is visible in
/// the same way.
fn measure_hf_jsonl(traces: usize, measured_iterations: u64) {
    let mut expected = None;
    for _ in 0..WARMUP_ITERATIONS {
        let loaded = load_hf_jsonl(fixture_jsonl(traces)).expect("warm up the HF JSONL fixture");
        assert!(!loaded.is_empty(), "HF JSONL fixture loaded no traces");
        expected = Some(loaded.len());
    }
    let expected = expected.expect("at least one warmup iteration");

    let mut elapsed_nanos = Vec::with_capacity(measured_iterations as usize);
    for _ in 0..measured_iterations {
        let source = fixture_jsonl(traces);
        let start = Instant::now();
        let loaded = load_hf_jsonl(source).expect("load the HF JSONL fixture");
        elapsed_nanos.push(u64::try_from(start.elapsed().as_nanos()).expect("fits u64"));
        assert_eq!(
            loaded.len(),
            expected,
            "every iteration must load the whole fixture"
        );
    }

    let mut allocation_counts = Vec::with_capacity(measured_iterations as usize);
    let mut allocated_bytes = Vec::with_capacity(measured_iterations as usize);
    for _ in 0..measured_iterations {
        let source = fixture_jsonl(traces);
        let probe = AllocationProbe::start();
        let loaded = load_hf_jsonl(source).expect("load the HF JSONL fixture");
        let sample = probe.finish();
        assert_eq!(
            loaded.len(),
            expected,
            "every counted iteration must load the whole fixture"
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
    }

    let loaded = load_hf_jsonl(fixture_jsonl(traces)).expect("checksum HF JSONL fixture");
    assert_eq!(
        loaded.len(),
        expected,
        "checksum load must be the whole fixture"
    );

    let nanoseconds = median(&mut elapsed_nanos);
    println!(
        "{}",
        json!({
            "format": "agentx_hf_jsonl",
            "iterations": measured_iterations,
            "allocation_count": median(&mut allocation_counts),
            "allocated_bytes": median(&mut allocated_bytes),
            "nanoseconds": nanoseconds,
            "ns_per_trace": per_conversation(nanoseconds, expected as u64),
            "traces": expected,
            "checksum": trace_checksum(&loaded),
        })
    );
}

/// Stable fold over the loaded traces, so any content change moves it.
fn trace_checksum(traces: &[(String, WekaTrace)]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold(hash, traces.len() as u64);
    for (id, trace) in traces {
        hash = fold_bytes(hash, id.as_bytes());
        hash = fold_bytes(hash, trace.id.as_bytes());
        hash = fold(hash, trace.block_size as u64);
        hash = fold(hash, trace.tool_tokens as u64);
        hash = fold(hash, trace.system_tokens as u64);
        for model in &trace.models {
            hash = fold_bytes(hash, model.as_bytes());
        }
        hash = fold(hash, trace.requests.len() as u64);
        for request in &trace.requests {
            match request {
                WekaRequest::Normal(request) => {
                    hash = fold(hash, 1);
                    hash = fold(hash, request.t.to_bits());
                    hash = fold_bytes(hash, request.model.as_bytes());
                    hash = fold(hash, request.input_length as u64);
                    hash = fold(hash, request.output_length as u64);
                    hash = fold(hash, request.hash_ids.len() as u64);
                    for id in &request.hash_ids {
                        hash = fold(hash, *id as u64);
                        hash = fold(hash, (*id >> 64) as u64);
                    }
                }
                WekaRequest::Streaming(request) => {
                    hash = fold(hash, 2);
                    hash = fold(hash, request.t.to_bits());
                    hash = fold_bytes(hash, request.model.as_bytes());
                    hash = fold(hash, request.input_length as u64);
                    hash = fold(hash, request.output_length as u64);
                    hash = fold(hash, request.hash_ids.len() as u64);
                    for id in &request.hash_ids {
                        hash = fold(hash, *id as u64);
                        hash = fold(hash, (*id >> 64) as u64);
                    }
                }
                WekaRequest::Subagent(request) => {
                    hash = fold(hash, 3);
                    hash = fold(hash, request.t.to_bits());
                    hash = fold_bytes(hash, request.agent_id.as_bytes());
                    hash = fold(hash, request.requests.len() as u64);
                }
            }
        }
    }
    hash
}

/// Median wall time of each of the three stages, measured separately over the
/// same iteration count. A decomposition, not the whole-load number.
fn stage_timings(corpus: &Arc<[u32]>, target: CacheBustTarget, trace_count: usize) -> [u64; 3] {
    let mut parse_ns = Vec::with_capacity(MEASURED_ITERATIONS as usize);
    let mut reconstruct_ns = Vec::with_capacity(MEASURED_ITERATIONS as usize);
    let mut dispatch_ns = Vec::with_capacity(MEASURED_ITERATIONS as usize);
    for _ in 0..MEASURED_ITERATIONS {
        let documents = fixture_documents(trace_count);
        let start = Instant::now();
        let traces = parse_traces(documents).expect("parse the stage fixture");
        parse_ns.push(u64::try_from(start.elapsed().as_nanos()).expect("fits u64"));
        let start = Instant::now();
        let conversations = reconstruct(&traces, corpus).expect("reconstruct the stage fixture");
        reconstruct_ns.push(u64::try_from(start.elapsed().as_nanos()).expect("fits u64"));
        let start = Instant::now();
        let _ = dispatch_plan(&conversations, target);
        dispatch_ns.push(u64::try_from(start.elapsed().as_nanos()).expect("fits u64"));
    }
    [
        median(&mut parse_ns),
        median(&mut reconstruct_ns),
        median(&mut dispatch_ns),
    ]
}

/// What one whole load produced, used to prove every iteration loaded the same
/// fixture and to derive the receipt's per-conversation ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shape {
    conversations: usize,
    dispatches: usize,
}

impl Shape {
    fn of(loaded: &LoadedAgentx) -> Self {
        Self {
            conversations: loaded.conversations.len(),
            dispatches: loaded.dispatches.len(),
        }
    }
}

/// The complete loaded result of one AgentX load.
struct LoadedAgentx {
    conversations: Vec<ReconstructedConversation>,
    dispatches: Vec<DispatchItem>,
}

/// One whole AgentX load: raw documents -> loaded conversations -> emitted
/// transport-ready request bodies.
fn load_agentx(
    documents: Vec<Box<RawValue>>,
    corpus: &Arc<[u32]>,
    cache_bust_target: CacheBustTarget,
) -> Result<LoadedAgentx, String> {
    let traces = parse_traces(documents)?;
    let conversations = reconstruct(&traces, corpus)?;
    let dispatches = dispatch_plan(&conversations, cache_bust_target);
    Ok(LoadedAgentx {
        conversations,
        dispatches,
    })
}

/// Stage 1: parse the raw JSON trace documents into validated traces.
fn parse_traces(
    documents: Vec<Box<RawValue>>,
) -> Result<Vec<(String, aiperf_workloads::agentx::trace::WekaTrace)>, String> {
    let (traces, _selection) =
        load_weka_traces_from_documents(documents, SOURCE_NAME, None, None, None, None)?;
    Ok(traces)
}

/// Stage 2: reconstruct every trace into conversations.
fn reconstruct(
    traces: &[(String, aiperf_workloads::agentx::trace::WekaTrace)],
    corpus: &Arc<[u32]>,
) -> Result<Vec<ReconstructedConversation>, String> {
    let results = convert_traces_parallel(
        traces,
        &HashMap::new(),
        &WekaConfig::default(),
        &MainReconstructOptions::default(),
        |trace_id: &str, block_size: i64| {
            CorpusTokenSynth::new(
                corpus.clone(),
                block_size,
                BASE_SEED,
                trace_id,
                decode_tokens,
            )
        },
    );
    let mut conversations: Vec<ReconstructedConversation> = Vec::new();
    for ((trace_id, _), result) in traces.iter().zip(results) {
        conversations.extend(result.map_err(|error| format!("trace {trace_id}: {error}"))?);
    }
    Ok(conversations)
}

/// Stage 3 builds the transport-ready dispatch plan.
///
/// `AIPERF_BENCH_AGENTX_ROUNDTRIP=1` selects an explicit round-trip reference:
/// render each turn into an export-record `Value`, re-decode `raw_messages`,
/// and build the request body. Both algorithms run in the same binary to
/// avoid layout and build confounds.
fn dispatch_plan(
    conversations: &[ReconstructedConversation],
    cache_bust_target: CacheBustTarget,
) -> Vec<DispatchItem> {
    if env_flag("AIPERF_BENCH_AGENTX_ROUNDTRIP") {
        roundtrip_dispatch_plan(conversations, cache_bust_target)
    } else {
        let mut ledger = CacheBustLedger::default();
        build_dispatch_plan_with_cachebust(
            conversations,
            T_STAR_MS,
            false,
            &base_request_options(),
            &mut ledger,
            BENCHMARK_ID,
            cache_bust_target,
            |conversation| conversation.turns.len() as i64,
        )
    }
}

/// Bench-local round-trip dispatch reference. Each turn renders an export
/// record before its messages are decoded; allocation measurements include
/// that round trip rather than sharing the direct helper.
fn roundtrip_computed_dispatch(conv: &ReconstructedConversation) -> Vec<(i64, serde_json::Value)> {
    use aiperf_workloads::agentx::export::raw_export_records;
    use aiperf_workloads::agentx::trajectory_source::{
        profiling_dispatch_delays_ms, replay_schedule,
    };
    const NS_PER_MS: i64 = 1_000_000;
    let ts: Vec<Option<f64>> = conv.turns.iter().map(|t| t.timestamp_ms).collect();
    let schedule = replay_schedule(&ts, T_STAR_MS);
    let records = raw_export_records(conv, Some(T_STAR_MS));
    let prof_offsets: Vec<f64> = schedule
        .iter()
        .filter(|st| st.phase == ReplayPhase::Profiling)
        .map(|st| st.offset_ms.unwrap_or(0.0))
        .collect();
    let keys = vec![conv.replay_scope_id.as_str(); prof_offsets.len()];
    let prof_delays = profiling_dispatch_delays_ms(&prof_offsets, &keys, false, None);
    let mut dispatches: Vec<(i64, usize, serde_json::Value)> = Vec::new();
    let mut prof_i = 0usize;
    let mut records = records.into_iter();
    for (k, st) in schedule.iter().enumerate() {
        let Some(record) = records.next() else { break };
        match st.phase {
            ReplayPhase::Warmup => dispatches.push((0, k, record)),
            ReplayPhase::Profiling => {
                let delay_ms = prof_delays[prof_i];
                prof_i += 1;
                dispatches.push(((delay_ms * NS_PER_MS as f64) as i64, k, record));
            }
            ReplayPhase::History => {}
        }
    }
    dispatches.sort_by_key(|(ns, i, _)| (*ns, *i));
    dispatches
        .into_iter()
        .map(|(ns, _, rec)| (ns, rec))
        .collect()
}

/// Bench-local round-trip dispatch-plan builder for the same-binary toggle.
/// Its output must match the production builder byte for byte.
fn roundtrip_dispatch_plan(
    conversations: &[ReconstructedConversation],
    target: CacheBustTarget,
) -> Vec<DispatchItem> {
    use aiperf_workloads::agentx::synth::ChatMessage;
    let base_opts = base_request_options();
    let mut ledger = CacheBustLedger::default();
    let mut plan: Vec<DispatchItem> = Vec::new();
    for conv in conversations {
        let correlation_id = conv
            .parent_conversation_id
            .clone()
            .unwrap_or_else(|| conv.session_id.clone());
        let marker = aiperf_core::model::exchange::cache_bust::resolve_tree_marker(
            &mut ledger,
            &correlation_id,
            BENCHMARK_ID,
            conv.turns.len() as i64,
            &conv.session_id,
            target,
        );
        for (idx, (dispatch_ns, rec)) in roundtrip_computed_dispatch(conv).into_iter().enumerate() {
            let messages: Vec<ChatMessage> = rec["raw_messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    ChatMessage::plain(
                        m["role"].as_str().unwrap_or(""),
                        m["content"].as_str().unwrap_or("").to_string(),
                    )
                })
                .collect();
            let model = rec["model"].as_str().unwrap_or("").to_string();
            let max_tokens = rec["max_tokens"].as_i64().unwrap_or(1);
            let phase = match rec["phase"].as_str() {
                Some("warmup") => ReplayPhase::Warmup,
                _ => ReplayPhase::Profiling,
            };
            let warmup_isolation = matches!(
                target,
                CacheBustTarget::WarmupIsolationSystem | CacheBustTarget::WarmupIsolationFirstTurn
            );
            let marker_for_turn = if idx == 0 && (!warmup_isolation || phase == ReplayPhase::Warmup)
            {
                marker.clone()
            } else {
                None
            };
            let opts = if marker_for_turn.is_some() {
                ChatRequestOptions {
                    cache_bust_marker: marker_for_turn,
                    cache_bust_first_user_turn: target.marks_first_user_turn(),
                    ..base_opts.clone()
                }
            } else {
                ChatRequestOptions {
                    cache_bust_marker: None,
                    cache_bust_first_user_turn: false,
                    ..base_opts.clone()
                }
            };
            let body = aiperf_workloads::agentx::wire::chat_request_body(
                &model, &messages, max_tokens, &opts,
            );
            plan.push(DispatchItem {
                dispatch_ns,
                session_id: rec["conversation_id"].as_str().unwrap_or("").to_string(),
                correlation_id: correlation_id.clone(),
                phase,
                model,
                max_tokens,
                request_body: body,
            });
        }
    }
    plan
}

/// Production-shaped wire policy for the fixture corpus.
fn base_request_options() -> ChatRequestOptions {
    ChatRequestOptions {
        streaming: true,
        ..ChatRequestOptions::default()
    }
}

/// The first emitted body, used only to prove the marker branch ran.
fn first_body(loaded: &LoadedAgentx) -> Option<String> {
    loaded
        .dispatches
        .first()
        .map(|dispatch| dispatch.request_body.to_string())
}

/// A positive integer environment override, or `default` when unset.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .trim()
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("{name} must be a positive integer"))
        })
        .unwrap_or(default)
}

/// A positive integer environment override, or `default` when unset.
fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .trim()
                .parse::<u64>()
                .unwrap_or_else(|_| panic!("{name} must be a positive integer"))
        })
        .unwrap_or(default)
}

/// Whether an on/off environment flag is set.
fn env_flag(name: &str) -> bool {
    match std::env::var_os(name) {
        Some(value) => {
            let value = value.as_encoded_bytes();
            let value = value.trim_ascii();
            value.eq_ignore_ascii_case(b"1")
                || value.eq_ignore_ascii_case(b"true")
                || value.eq_ignore_ascii_case(b"yes")
                || value.eq_ignore_ascii_case(b"on")
        }
        None => false,
    }
}

/// Median of one measured quantity across the measured iterations.
fn median(values: &mut [u64]) -> u64 {
    assert!(!values.is_empty(), "at least one measured iteration");
    values.sort_unstable();
    values[values.len() / 2]
}

/// Four-decimal per-conversation ratio, so the receipt reads the same on every run.
fn per_conversation(total: u64, conversations: u64) -> f64 {
    let ratio = total as f64 / conversations as f64;
    (ratio * 10_000.0).round() / 10_000.0
}

/// Stable fold over the loaded content: FNV-1a 64 over every conversation, every
/// turn's timing and message geometry, and every emitted request body. Any
/// content change moves it.
fn checksum(loaded: &LoadedAgentx) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold(
        hash,
        u64::try_from(loaded.conversations.len()).expect("conversation count fits u64"),
    );
    for conversation in &loaded.conversations {
        hash = fold_bytes(hash, conversation.session_id.as_bytes());
        hash = fold_bytes(hash, conversation.replay_scope_id.as_bytes());
        hash = fold_bytes(
            hash,
            conversation
                .parent_conversation_id
                .as_deref()
                .unwrap_or("")
                .as_bytes(),
        );
        hash = fold(
            hash,
            u64::try_from(conversation.turns.len()).expect("turn count fits u64"),
        );
        for turn in &conversation.turns {
            hash = fold(hash, turn.timestamp_ms.map_or(u64::MAX, f64::to_bits));
            hash = fold(hash, turn.delay_ms.map_or(u64::MAX, f64::to_bits));
            hash = fold_bytes(hash, turn.source_kind.as_bytes());
            hash = fold_bytes(hash, turn.model.as_bytes());
            hash = fold(
                hash,
                u64::try_from(turn.raw_messages.len()).expect("message count fits u64"),
            );
            for message in &turn.raw_messages {
                hash = fold_bytes(hash, message.role.as_bytes());
                hash = fold(
                    hash,
                    u64::try_from(message.content.len()).expect("content length fits u64"),
                );
            }
            hash = fold(
                hash,
                u64::try_from(turn.spawn_branch.len()).expect("branch count fits u64"),
            );
            hash = fold(
                hash,
                u64::try_from(turn.join_prerequisite.len()).expect("join count fits u64"),
            );
        }
    }
    hash = fold(
        hash,
        u64::try_from(loaded.dispatches.len()).expect("dispatch count fits u64"),
    );
    for dispatch in &loaded.dispatches {
        hash = fold(hash, dispatch.dispatch_ns as u64);
        hash = fold_bytes(hash, dispatch.session_id.as_bytes());
        hash = fold_bytes(hash, dispatch.correlation_id.as_bytes());
        hash = fold(hash, phase_code(dispatch.phase));
        hash = fold_bytes(hash, dispatch.model.as_bytes());
        hash = fold(hash, dispatch.max_tokens as u64);
        // The body is the wire bytes the marker branch produced.
        hash = fold_bytes(hash, dispatch.request_body.to_string().as_bytes());
    }
    hash
}

fn phase_code(phase: ReplayPhase) -> u64 {
    match phase {
        ReplayPhase::History => 0,
        ReplayPhase::Warmup => 1,
        ReplayPhase::Profiling => 2,
    }
}

fn fold(hash: u64, value: u64) -> u64 {
    fold_bytes(hash, &value.to_le_bytes())
}

fn fold_bytes(hash: u64, bytes: &[u8]) -> u64 {
    let mut hash = hash;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Deterministic tokenized corpus shared by every per-trace synth.
fn corpus() -> Arc<[u32]> {
    (0..CORPUS_TOKENS)
        .map(|index| ((index as u64).wrapping_mul(2_654_435_761) % 50_000) as u32)
        .collect::<Vec<u32>>()
        .into()
}

/// Token-to-text decoder: one lowercase letter per token, so a message's length
/// tracks its token count without a tokenizer dependency.
fn decode_tokens(tokens: &[u32]) -> String {
    tokens
        .iter()
        .map(|token| char::from(b'a' + (*token % 26) as u8))
        .collect()
}

/// Deterministic wide hash id: above `i64::MAX` but within `u64`, the range the
/// source-preparation numeric model admits. A lexeme above `u64::MAX` fails
/// `validate_ujson`, which skips mixed-struct discovery and makes the
/// physical-source path fill every merged field with `null`. `lane` keeps each
/// chain in its own prefix space.
fn hash_id(trace: usize, lane: i128, index: i128) -> i128 {
    15_000_000_000_000_000_000 + (trace as i128) * 1_000_000 + lane * 10_000 + index
}

/// Parse the in-process fixture into the loader's document boundary.
fn fixture_documents(traces: usize) -> Vec<Box<RawValue>> {
    (0..traces)
        .map(|trace| {
            RawValue::from_string(trace_json(trace)).expect("fixture trace is a JSON document")
        })
        .collect()
}

/// One trace: a title-generation preamble, an interleaved main/flat-worker chain,
/// and two subagents whose inner requests carry their own flat worker chain.
fn trace_json(trace: usize) -> String {
    let mut out = String::with_capacity(96 * 1024);
    write!(
        out,
        "{{\"id\":\"agentx-load-{trace:03}\",\"models\":[\"{MODEL}\"],\
         \"block_size\":{BLOCK_SIZE},\"hash_id_scope\":\"local\",\"tool_tokens\":0,\
         \"system_tokens\":0,\"requests\":["
    )
    .expect("write into a String");

    let mut first = true;
    // Title-generation preamble: one block, disjoint from every other chain, so
    // `split_off_preamble_owned` pulls it off before chain detection.
    push_comma(&mut out, &mut first);
    write_normal(
        &mut out,
        0.0,
        false,
        &[hash_id(trace, 0, 0)],
        BLOCK_SIZE,
        32,
    );

    for turn in 0..MAIN_TURNS {
        // Main chain: each turn extends the previous hash list.
        let blocks = BASE_BLOCKS + turn * GROWTH_BLOCKS;
        push_comma(&mut out, &mut first);
        write_normal(
            &mut out,
            1.0 + 2.0 * turn as f64,
            turn % 3 == 0,
            &lane_hashes(trace, 1, blocks),
            (blocks * BLOCK_SIZE as usize) as i64,
            320 + (turn % 5) as i64 * 40,
        );

        // Flat worker chain: shares only the main chain's first block, then
        // diverges, so detection forks a worker chain that later extends itself.
        if turn < WORKER_TURNS {
            let worker_blocks = WORKER_BASE_BLOCKS + turn * 2;
            push_comma(&mut out, &mut first);
            write_normal(
                &mut out,
                2.0 + 2.0 * turn as f64,
                false,
                &worker_hashes(trace, 2, worker_blocks),
                ((worker_blocks + 1) * BLOCK_SIZE as usize) as i64,
                180 + (turn % 3) as i64 * 30,
            );
        }

        if turn == 9 {
            push_comma(&mut out, &mut first);
            write_subagent(&mut out, trace, 0, 20.0);
        }
        if turn == 14 {
            push_comma(&mut out, &mut first);
            write_subagent(&mut out, trace, 1, 30.0);
        }
    }

    out.push_str("]}");
    out
}

/// One subagent marker whose inner requests carry a main chain and a diverging
/// flat worker chain, so nested detection runs too.
fn write_subagent(out: &mut String, trace: usize, index: usize, spawn_t: f64) {
    let main_lane = 3 + index as i128 * 2;
    let worker_lane = main_lane + 1;
    write!(
        out,
        "{{\"t\":{spawn_t:.3},\"type\":\"subagent\",\"agent_id\":\"agent-{trace:03}-{index}\",\
         \"subagent_type\":\"Explore\",\"duration_ms\":8400,\"total_tokens\":9000,\
         \"tool_use_count\":12,\"status\":\"completed\",\"models\":[\"{MODEL}\"],\
         \"tool_tokens\":0,\"system_tokens\":0,\"requests\":["
    )
    .expect("write into a String");

    let mut first = true;
    for turn in 0..INNER_TURNS {
        let blocks = INNER_BASE_BLOCKS + turn * 2;
        push_comma(out, &mut first);
        write_normal(
            out,
            spawn_t + 0.2 + turn as f64,
            false,
            &lane_hashes(trace, main_lane, blocks),
            (blocks * BLOCK_SIZE as usize) as i64,
            240 + (turn % 4) as i64 * 20,
        );
        if turn < INNER_WORKER_TURNS {
            let worker_blocks = INNER_WORKER_BASE_BLOCKS + turn;
            push_comma(out, &mut first);
            write_normal(
                out,
                spawn_t + 0.7 + turn as f64,
                false,
                &worker_hashes(trace, worker_lane, worker_blocks),
                ((worker_blocks + 1) * BLOCK_SIZE as usize) as i64,
                160 + (turn % 3) as i64 * 20,
            );
        }
    }

    out.push_str("]}");
}

/// One `type: "n"`/`type: "s"` request object.
fn write_normal(
    out: &mut String,
    t: f64,
    streaming: bool,
    hash_ids: &[i128],
    input_length: i64,
    output_length: i64,
) {
    let tag = if streaming { "s" } else { "n" };
    write!(
        out,
        "{{\"t\":{t:.3},\"type\":\"{tag}\",\"model\":\"{MODEL}\",\"in\":{input_length},\
         \"out\":{output_length},\"hash_ids\":"
    )
    .expect("write into a String");
    out.push('[');
    for (index, hash) in hash_ids.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write!(out, "{hash}").expect("write into a String");
    }
    out.push(']');
    if streaming {
        out.push_str(",\"api_time\":0.900,\"ttft\":0.412}");
    } else {
        out.push_str(",\"api_time\":0.900}");
    }
}

/// A cumulative hash list in one lane.
fn lane_hashes(trace: usize, lane: i128, blocks: usize) -> Vec<i128> {
    (0..blocks)
        .map(|index| hash_id(trace, lane, index as i128))
        .collect()
}

/// A diverging worker hash list: the main chain's first block, then its own lane.
fn worker_hashes(trace: usize, lane: i128, blocks: usize) -> Vec<i128> {
    let mut hashes = Vec::with_capacity(blocks + 1);
    hashes.push(hash_id(trace, lane - 1, 0));
    hashes.extend(lane_hashes(trace, lane, blocks));
    hashes
}

fn push_comma(out: &mut String, first: &mut bool) {
    if *first {
        *first = false;
    } else {
        out.push(',');
    }
}
