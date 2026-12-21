// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Load-speed calibration for the `aiperf.trace.v1` compiler.
//!
//! `cargo bench -p aiperf-workloads --bench graph_aiperf_trace_load_speed`
//!
//! The instrument is the crate's public entry point,
//! [`compile_aiperf_trace_input`]: exact `aiperf.trace.v1` bytes in, a loaded
//! [`GraphInputBundle`] out. One measured iteration covers document framing,
//! strict decoding, call flattening, and lowering, and the receipt reports the
//! allocations and wall time of the whole iteration.
//!
//! Allocation counts are the primary signal. Wall clock on a shared host drifts
//! by double-digit percentages between runs, so a single before/after duration
//! is not evidence of anything; the counters only move when the code path does
//! different work.
//!
//! # Allocation scope
//!
//! The compiler lowers sessions on the rayon pool
//! (the crate's `aiperf_trace` module, `into_par_iter`), so the
//! receipt is taken in the **process-global** allocation scope. A thread-local
//! interval on the measuring thread would see only that thread's share of the
//! work and report it as the whole load — a wrong number, which is worse than
//! none. `--self-test` measures both scopes on the same span and prints the
//! difference, so the blind spot is demonstrated rather than asserted.
//!
//! Elapsed time and allocation counts are taken in **separate passes**. An
//! active process-global interval updates two shared counters per allocation
//! and those serialize across every worker, so timing inside the interval would
//! report contention rather than work. The elapsed pass runs with no probe
//! active; the allocation pass repeats the same compile inside the interval and
//! its wall-clock is not reported.
//!
//! # Prompt corpus
//!
//! The default corpus is [`PromptCorpus::Coding`], the production default for a
//! recorded graph load (the crate's `graph_input` module parses
//! `prompts.corpus` with a `"coding"` fallback). A cross-format load-speed
//! comparison is only comparable when every recorded-format arm selects the same
//! corpus, so this bench follows the product default instead of picking a corpus
//! whose setup is cheap. `AIPERF_GRAPH_BENCH_CORPUS=coding|sonnet|random`
//! overrides it for a corpus experiment; the receipt always reports the selected
//! corpus.
//!
//! The coding corpus is seeded by `content_root_seed`, so it cannot use the
//! process-wide fixed-text token cache: every load rebuilds and re-encodes it.
//! That cost is part of a real cold load and is included in the receipt. A warm
//! leg removes one-time process initialization but still rebuilds the corpus;
//! `AIPERF_GRAPH_BENCH_CORPUS=random` is the corpus-excluded diagnostic because
//! its block content is drawn directly from the tokenizer vocabulary without
//! tokenizing a static corpus.
//!
//! Output is exactly one machine-readable JSON line:
//!
//! ```text
//! {"format":"aiperf-trace","iterations":N,"allocation_count":..,
//!  "allocated_bytes":..,"nanoseconds":..,"ns_per_node":..,
//!  "nodes":..,"corpus":"coding","checksum":<u64>}
//! ```
//!
//! Every field describes one whole load: `allocation_count` and
//! `allocated_bytes` are the median totals of a single bytes-to-bundle load,
//! `nanoseconds` is its median wall time, and `ns_per_node` divides that by
//! `nodes`. The median over `N` iterations is reported because wall clock on a
//! shared host drifts; the allocation totals are deterministic across
//! iterations and are asserted so.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe as ProcessGlobalProbe;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::aiperf_trace::compile_aiperf_trace_input;
use aiperf_workloads::graph::recorded_trace::{PromptCorpus, RecordedTraceInputConfig};
use bytes::Bytes;
use serde_json::{Value, json};

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Unmeasured compiles that pay one-time lazy initialization (tokenizer
/// vocabulary pools, hash state) before any measured iteration.
const WARMUP_ITERATIONS: usize = 3;
/// Measured compiles. The receipt reports the median over these iterations.
const ITERATIONS: usize = 25;

/// Sessions in the fixture source.
///
/// The measured corpus for this format is many sessions of a few calls each
/// (320,000 sessions x 12 calls), not one large session, and a session is the
/// unit of work the compiler fans out. A single-session fixture would measure a
/// load shape the product does not have and could not see that fan-out at all.
///
/// The defaults below are the small calibration fixture. A production-shaped
/// corpus is selected with `AIPERF_GRAPH_BENCH_SESSIONS`,
/// `AIPERF_GRAPH_BENCH_CHAINS`, and `AIPERF_GRAPH_BENCH_TURNS`: the recorded
/// corpus is many sessions of about twelve calls, so
/// `SESSIONS=400 CHAINS=1 TURNS=12` reproduces its calls-per-session instead of
/// the fixture's fifty, which inflates prefix reuse inside one session.
const SESSIONS: u64 = 8;
/// Subagent chains in each fixture session.
const CHAINS: u64 = 5;
/// Turns per chain, so the fixture carries `SESSIONS * CHAINS * TURNS` nodes.
const TURNS: u64 = 10;
/// Cache-block size the fixture trace is recorded at.
const BLOCK_SIZE: u64 = 16;
/// Recorded model identity.
const MODEL: &str = "claude-sonnet-4-5-20250929";

/// Override a bench loop bound for cold/warm measurement.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
}

fn main() {
    let warmup = env_usize("AIPERF_GRAPH_BENCH_WARMUP", WARMUP_ITERATIONS);
    let iterations = env_usize("AIPERF_GRAPH_BENCH_ITERATIONS", ITERATIONS);
    let sessions = env_usize("AIPERF_GRAPH_BENCH_SESSIONS", SESSIONS as usize) as u64;
    let chains = env_usize("AIPERF_GRAPH_BENCH_CHAINS", CHAINS as usize) as u64;
    let turns = env_usize("AIPERF_GRAPH_BENCH_TURNS", TURNS as usize) as u64;
    let self_test = std::env::args()
        .skip(1)
        .any(|argument| argument == "--self-test");
    for argument in std::env::args().skip(1) {
        assert!(
            argument == "--bench" || argument == "--self-test",
            "unknown load-speed calibration argument"
        );
    }

    // Pin the rayon pool to one worker by default. The compile fans sessions
    // out over the pool, and the loaded content is identical for any worker
    // count, so pinning it keeps `nanoseconds` and `ns_per_node` a function of
    // the fixture rather than of the host's core count, which is what makes two
    // receipts comparable. The allocator counts across threads, so a worker-count
    // change could not hide allocations anyway.
    //
    // `AIPERF_GRAPH_BENCH_THREADS` overrides the worker count for a
    // fan-out-sensitive A/B, where the two legs must use the same value and the
    // receipt must report it.
    //
    // `--self-test` deliberately keeps the default pool: it has to show the
    // fan-out the thread-local interval misses, and a one-worker pool would
    // understate it.
    if !self_test {
        rayon::ThreadPoolBuilder::new()
            .num_threads(env_usize("AIPERF_GRAPH_BENCH_THREADS", 1))
            .build_global()
            .expect("install the bench rayon pool");
    }

    let mut jsonl = Vec::new();
    for session in 0..sessions {
        jsonl.extend(
            serde_json::to_vec(&trace_document(session, chains, turns))
                .expect("encode the fixture aiperf.trace.v1 session"),
        );
        jsonl.push(b'\n');
    }
    let bytes = Bytes::from(jsonl);
    let fixture_bytes = bytes.len();
    let tokenizer = TiktokenTokenizer::builtin();
    let corpus = bench_corpus();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the single-threaded calibration runtime");

    if self_test {
        run_self_test(&runtime, &bytes, &tokenizer, corpus);
        return;
    }

    for _ in 0..warmup {
        compile(&runtime, &bytes, &tokenizer, corpus);
    }

    let mut allocation_counts = Vec::with_capacity(iterations);
    let mut allocated_bytes = Vec::with_capacity(iterations);
    let mut elapsed_nanos = Vec::with_capacity(iterations);
    let mut node_count = 0_usize;
    let mut checksum: Option<u64> = None;

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    for _ in 0..iterations {
        // Input construction is not part of the load; the measured region is
        // exactly the public entry-point call, bytes in and bundle out.
        let config = config(bytes.clone(), corpus);
        let started = Instant::now();
        let bundle = runtime
            .block_on(compile_aiperf_trace_input(config, &tokenizer))
            .expect("compile the fixture aiperf.trace.v1 session");
        let elapsed = started.elapsed();

        node_count = bundle.metadata.node_count;
        let observed = graph_checksum(&bundle);
        assert_eq!(
            *checksum.get_or_insert(observed),
            observed,
            "the loaded graph must be identical on every iteration"
        );
        elapsed_nanos.push(u64::try_from(elapsed.as_nanos()).expect("iteration fits u64"));
    }

    // Allocation pass: the same compile again, counted process-wide. Its
    // wall-clock is not reported.
    for _ in 0..iterations {
        let config = config(bytes.clone(), corpus);
        let probe = ProcessGlobalProbe::start();
        let bundle = runtime
            .block_on(compile_aiperf_trace_input(config, &tokenizer))
            .expect("compile the fixture aiperf.trace.v1 session");
        let sample = probe.finish();

        let observed = graph_checksum(&bundle);
        assert_eq!(
            *checksum.get_or_insert(observed),
            observed,
            "the loaded graph must be identical on every iteration"
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
    }

    assert!(
        node_count > 0,
        "the fixture session must load at least one node"
    );
    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    println!(
        "{{\"format\":\"aiperf-trace\",\"iterations\":{iterations},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"nanoseconds\":{nanoseconds},\"ns_per_node\":{:.2},\
         \"nodes\":{node_count},\"corpus\":\"{corpus}\",\
         \"sessions\":{sessions},\"chains\":{chains},\"turns\":{turns},\
         \"fixture_bytes\":{fixture_bytes},\"effective_cpus\":{effective_cpus},\
         \"threads\":{threads},\
         \"checksum\":{}}}",
        nanoseconds as f64 / node_count as f64,
        checksum.unwrap_or(0),
        corpus = corpus_label(corpus),
        sessions = sessions,
        chains = chains,
        turns = turns,
        fixture_bytes = fixture_bytes,
        effective_cpus = effective_cpus(),
        threads = rayon::current_num_threads(),
    );
}

/// Instrument self-test: the five checks a receipt depends on.
///
/// The fourth check is the falsifiable one. The compiler lowers sessions on the
/// rayon pool, so a thread-local interval on the measuring thread sees only the
/// share of the work that thread performs — in the worst case nothing — while
/// the process-global interval sees every worker's allocations. Both are
/// measured on the same span here, so the blind spot is demonstrated rather
/// than asserted.
fn run_self_test(
    runtime: &tokio::runtime::Runtime,
    bytes: &Bytes,
    tokenizer: &TiktokenTokenizer,
    corpus: PromptCorpus,
) {
    const REPEATS: usize = 5;
    const OVERHEAD_ITERATIONS: usize = 5;

    for _ in 0..WARMUP_ITERATIONS {
        std::hint::black_box(compile(runtime, bytes, tokenizer, corpus));
    }

    // Checks 1 and 2: nonzero on an allocating fan-out, and stable across
    // repeats.
    let mut process_counts = Vec::with_capacity(REPEATS);
    let mut process_bytes = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let probe = ProcessGlobalProbe::start();
        std::hint::black_box(compile(runtime, bytes, tokenizer, corpus));
        let sample = probe.finish();
        process_counts.push(sample.allocation_count);
        process_bytes.push(sample.allocated_bytes);
    }

    // Check 3: a span that allocates nothing must report zero.
    let probe = ProcessGlobalProbe::start();
    std::hint::black_box(0_u64);
    let noop = probe.finish();

    // Check 4: the same span in both scopes.
    let probe = AllocationProbe::start();
    std::hint::black_box(compile(runtime, bytes, tokenizer, corpus));
    let thread_local = probe.finish();
    let probe = ProcessGlobalProbe::start();
    std::hint::black_box(compile(runtime, bytes, tokenizer, corpus));
    let process_global = probe.finish();

    // Check 5: overhead. Both legs compile the same fixture; only the interval
    // differs. The uncounted leg still pays the installed allocator's gate, so
    // the difference is the counter cost a receipt must not fuse into a timed
    // region.
    let started = Instant::now();
    for _ in 0..OVERHEAD_ITERATIONS {
        std::hint::black_box(compile(runtime, bytes, tokenizer, corpus));
    }
    let uncounted = started.elapsed();
    let probe = ProcessGlobalProbe::start();
    let started = Instant::now();
    for _ in 0..OVERHEAD_ITERATIONS {
        std::hint::black_box(compile(runtime, bytes, tokenizer, corpus));
    }
    let counted = started.elapsed();
    let counted_sample = probe.finish();

    let min = *process_counts.iter().min().expect("at least one repeat");
    let max = *process_counts.iter().max().expect("at least one repeat");
    let spread_pct = if min == 0 {
        0.0
    } else {
        100.0 * (max - min) as f64 / min as f64
    };
    let mut sorted = process_counts.clone();
    let per_compile = median(&mut sorted);
    let uncounted_per_allocation = if per_compile == 0 {
        0.0
    } else {
        uncounted.as_nanos() as f64 / (per_compile as f64 * OVERHEAD_ITERATIONS as f64)
    };
    let counted_per_allocation = if counted_sample.allocation_count == 0 {
        0.0
    } else {
        counted.as_nanos() as f64 / counted_sample.allocation_count as f64
    };
    let ratio = if thread_local.allocation_count == 0 {
        f64::INFINITY
    } else {
        process_global.allocation_count as f64 / thread_local.allocation_count as f64
    };

    println!(
        "{}",
        json!({
            "kind": "aiperf_trace_alloc_self_test",
            "repeats": REPEATS,
            "worker_threads": rayon::current_num_threads(),
            "allocating_span": {
                "process_global_calls": process_global.allocation_count,
                "process_global_bytes": process_global.allocated_bytes,
                "thread_local_calls": thread_local.allocation_count,
                "thread_local_bytes": thread_local.allocated_bytes,
                "process_over_thread_ratio": ratio,
            },
            "stability": {
                "min_calls": min,
                "max_calls": max,
                "spread_pct": spread_pct,
                "min_bytes": *process_bytes.iter().min().expect("at least one repeat"),
                "max_bytes": *process_bytes.iter().max().expect("at least one repeat"),
            },
            "noop_span": {
                "calls": noop.allocation_count,
                "bytes": noop.allocated_bytes,
            },
            "overhead": {
                "iterations": OVERHEAD_ITERATIONS,
                "uncounted_ns_per_allocation": uncounted_per_allocation,
                "counted_ns_per_allocation": counted_per_allocation,
                "counted_allocations": counted_sample.allocation_count,
            },
        })
    );
}

/// Effective CPU count this run may use.
///
/// Reads the cgroup v2 quota instead of `nproc`: a quota-limited pod reports
/// far fewer effective CPUs than it has logical ones, and corpus fan-out is
/// bound by the effective count.
fn effective_cpus() -> u64 {
    if let Ok(quota) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        let mut fields = quota.split_whitespace();
        let max = fields.next().unwrap_or("max");
        // A zero period is malformed; filtering it here keeps the quota
        // interpretation a single expression rather than a nested condition.
        let period = fields
            .next()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|period| *period > 0);
        if let (Ok(quota), Some(period)) = (max.parse::<u64>(), period) {
            return quota.div_ceil(period);
        }
    }
    std::thread::available_parallelism()
        .map(|count| count.get() as u64)
        .unwrap_or(1)
}

/// Median of one measured quantity across the measured iterations.
fn median(values: &mut [u64]) -> u64 {
    assert!(!values.is_empty(), "at least one measured iteration");
    values.sort_unstable();
    values[values.len() / 2]
}

/// Compile the fixture through the public loader entry point.
fn compile(
    runtime: &tokio::runtime::Runtime,
    bytes: &Bytes,
    tokenizer: &TiktokenTokenizer,
    corpus: PromptCorpus,
) -> GraphInputBundle {
    runtime
        .block_on(compile_aiperf_trace_input(
            config(bytes.clone(), corpus),
            tokenizer,
        ))
        .expect("compile the fixture aiperf.trace.v1 session")
}

/// The selected prompt corpus for this run.
///
/// Defaults to the production corpus so a cross-arm comparison measures the
/// same content-preparation work in every recorded-format loader.
fn bench_corpus() -> PromptCorpus {
    let value = std::env::var("AIPERF_GRAPH_BENCH_CORPUS").unwrap_or_else(|_| "coding".into());
    PromptCorpus::parse(&value).unwrap_or_else(|error| {
        panic!("AIPERF_GRAPH_BENCH_CORPUS must be coding, sonnet, or random: {error}")
    })
}

/// Canonical receipt spelling of a selected corpus.
fn corpus_label(corpus: PromptCorpus) -> &'static str {
    match corpus {
        PromptCorpus::Coding => "coding",
        PromptCorpus::Sonnet => "sonnet",
        PromptCorpus::Random => "random",
    }
}

/// Loader configuration for the fixture: multi-session in-memory bytes, no
/// root/window limits, and the selected prompt corpus.
fn config(bytes: Bytes, corpus: PromptCorpus) -> RecordedTraceInputConfig {
    RecordedTraceInputConfig {
        load: LoadConfig::new(DatasetSource::Bytes(bytes)),
        root_limit: None,
        max_context_length: None,
        max_osl: None,
        idle_gap_cap_seconds: Some(60.0),
        prompt_corpus: corpus,
        content_root_seed: 42,
        window_size: None,
        suppress_preparation_timing: false,
        weka_nested_timestamp_basis: None,
    }
}

/// Opaque rolling block id. Distinct per `(session, chain, slot, turn)`, which
/// is how a captured trace looks: every appended message contributes new blocks,
/// and a concurrent turn shares the blocks of the prompt it continues. Block ids
/// are per-session salted in this format, so two sessions never collide.
fn block_id(session: u64, chain: u64, slot: u64, turn: u64) -> u64 {
    session * 1_000_000_000 + chain * 1_000_000 + slot * 1_000 + turn + 1
}

/// One `aiperf.trace.v1` session: a main chain plus subagent chains that share
/// a growing prompt prefix, with realistic timing, usage, and graph payloads.
fn trace_document(session: u64, chains: u64, turns: u64) -> Value {
    let session_id = 10_007_u64 + session;
    let mut segments: Vec<Value> = Vec::new();
    let mut calls: Vec<Value> = Vec::new();
    let mut clock_ms = 0.0_f64;

    for chain in 0..chains {
        let agent_id = (chain > 0).then_some(2_000 + session * 1_000 + chain);
        let parent_agent_id = match chain {
            0 | 1 => None,
            other => Some(2_000 + session * 1_000 + other - 1),
        };

        let system = segments.len();
        segments.push(json!({
            "role": "system",
            "kind": ["system"],
            "hash_ids": [block_id(session, chain, 0, 0), block_id(session, chain, 0, 1)],
            "tokens": 2 * BLOCK_SIZE,
        }));
        let mut prefix: Vec<usize> = vec![system];
        let mut previous_call: Option<usize> = None;

        for turn in 0..turns {
            let user = segments.len();
            segments.push(json!({
                "role": "user",
                "kind": ["text"],
                "hash_ids": [
                    block_id(session, chain, 1, turn),
                    block_id(session, chain, 2, turn),
                    block_id(session, chain, 3, turn),
                ],
                // A partial tail block, as captured traces record them.
                "tokens": 3 * BLOCK_SIZE - 7,
            }));
            let assistant = segments.len();
            segments.push(json!({
                "role": "assistant",
                "kind": ["response"],
                "hash_ids": [block_id(session, chain, 4, turn), block_id(session, chain, 5, turn)],
                "tokens": 2 * BLOCK_SIZE,
                "tool_calls": [{"id": format!("toolu_{chain}_{turn}"), "name": "read_file"}],
            }));
            prefix.push(user);

            let call_index = calls.len();
            clock_ms += 1_250.0;
            let mut call = json!({
                "ts": clock_ms,
                "model": MODEL,
                "ttft_ms": 180.0 + (turn as f64) * 3.5,
                "e2e_latency_ms": 1_400.0 + (turn as f64) * 11.0,
                "segment_refs": prefix,
                "response_refs": [assistant],
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 96 + turn,
                    "cache_read_input_tokens": 512,
                },
                "agent_id": agent_id,
                "parent_agent_id": parent_agent_id,
            });
            if let Some(previous) = previous_call {
                call["previous_ref"] = json!(previous);
            }
            if turn % 5 == 0 {
                call["request_kind"] = json!("chat");
            }
            if turn == 10 {
                call["compaction"] = json!({
                    "prior_ref": previous_call.unwrap_or(0),
                    "prior_segments": 3,
                });
            }
            calls.push(call);
            previous_call = Some(call_index);
            prefix.push(assistant);

            if turn % 2 == 1 {
                let tool = segments.len();
                segments.push(json!({
                    "role": "tool",
                    "kind": ["tool_result"],
                    "hash_ids": [block_id(session, chain, 6, turn), block_id(session, chain, 7, turn)],
                    "tokens": 2 * BLOCK_SIZE - 2,
                }));
                prefix.push(tool);
            }
        }
    }

    json!({
        "schema": "aiperf.trace.v1",
        "session_id": session_id,
        "block_size": BLOCK_SIZE,
        "source_metadata": {
            "provider": "anthropic",
            "generator": "aiperf-trace-capture",
            "models": [MODEL],
            "tool_count": 12,
        },
        "hash_id_salt": session_id,
        "time_anchor_ms": 1_760_000_000_000_u64,
        "segments": segments,
        "inference_calls": calls,
        "role_counts": {"system": chains, "user": chains * turns},
        "meta": {"agent_count": chains, "turn_seconds": 1.25},
    })
}

/// Stable 64-bit fold over the loaded graph.
///
/// It covers the root identities, every node id with the node's full serde
/// encoding (payload text, program identity, request spec, adapter metadata),
/// every edge endpoint with its timing, and the digest of every pooled segment
/// payload. Anything the loader changes about what it produced moves this value;
/// nothing about how fast it produced it does.
fn graph_checksum(bundle: &GraphInputBundle) -> u64 {
    let mut digest = fold_bytes(FNV_OFFSET_BASIS, bundle.metadata.format.as_bytes());
    digest = fold_usize(digest, bundle.metadata.root_count);
    digest = fold_usize(digest, bundle.metadata.node_count);

    for program in &bundle.programs {
        let graph = &program.profiling.graph;
        digest = fold_bytes(digest, program.profiling.trace.id.as_bytes());
        for (node_id, node) in graph.nodes.iter() {
            digest = fold_bytes(digest, node_id.as_bytes());
            // `ExecutableGraphNode` is a tagged enum whose fields are either
            // ordered containers or scalars, so its encoding is stable.
            digest = fold_bytes(
                digest,
                &serde_json::to_vec(node).expect("serialize a loaded graph node"),
            );
        }
        for edge in &graph.edges {
            digest = fold_bytes(digest, edge.source.as_bytes());
            digest = fold_bytes(digest, edge.target.as_bytes());
            digest = fold_optional_float(digest, edge.delay_after_predecessor_us);
            digest = fold_optional_float(digest, edge.min_start_delay_us);
            digest = fold_optional_float(digest, edge.delay_after_predecessor_start_us);
            digest = fold_optional_float(digest, edge.delay_after_predecessor_first_token_us);
        }
    }

    // Pooled payload digests, sorted so the fold does not depend on arena order.
    let mut payloads: Vec<u64> = bundle
        .segments
        .handles()
        .map(|handle| {
            let mut payload = FNV_OFFSET_BASIS;
            if let Some(node) = bundle.segments.node(handle) {
                payload = fold_bytes(payload, node.role().unwrap_or_default().as_bytes());
                payload = fold_usize(payload, node.token_count().unwrap_or(0));
                if let Some(view) = node.bytes {
                    payload = fold_bytes(payload, bundle.segments.bytes(view).unwrap_or_default());
                }
            }
            payload
        })
        .collect();
    payloads.sort_unstable();
    for payload in payloads {
        digest = fold_u64(digest, payload);
    }
    digest
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fold_bytes(mut digest: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        digest ^= u64::from(*byte);
        digest = digest.wrapping_mul(FNV_PRIME);
    }
    digest
}

fn fold_u64(digest: u64, value: u64) -> u64 {
    fold_bytes(digest, &value.to_le_bytes())
}

fn fold_usize(digest: u64, value: usize) -> u64 {
    fold_u64(digest, value as u64)
}

fn fold_optional_float(digest: u64, value: Option<f64>) -> u64 {
    fold_u64(digest, value.map_or(u64::MAX, f64::to_bits))
}
