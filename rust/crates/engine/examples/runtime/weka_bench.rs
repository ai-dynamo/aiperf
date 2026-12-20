// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wall-clock timing harness for the native WEKA trace compiler.
//!
//! Loads the full `semianalysisai/cc-traces-weka-062126` corpus from a local
//! JSONL file (fully offline, no HF metadata fetch) and times
//! `compile_weka_trace_input` end to end with the production knobs
//! (coding corpus, seed 1234, builtin tokenizer, 60 s idle-gap cap).
//!
//! Run:
//! ```bash
//! AIPERF_BENCH_SOURCE_HEAD=<verified-source-sha> cargo run -p aiperf-engine \
//!   --release --example runtime_weka_bench -- /path/to/traces.jsonl 1000
//! ```
//!
//! Run on a quiet, dedicated host. JSON lines report retained
//! capacities/lower bounds, self PSS/RSS, fixture/executable identity, and warmed
//! production graph body rendering. These are not HTTP dispatch or wire proof.
//! A separate measurement harness samples an owned command's tree PSS.
//! Optional trailing `--root-limit N` caps typed roots, not raw-file acquisition.
//! `--skip-static-digest` is for full-corpus memory/performance runs only, never
//! exact parity: fixture/executable hashes remain, but prefix content is not hashed.
//! `--alloc-count` adds a process-wide allocation receipt for the compile span:
//! a second compile pass runs inside an interval that counts every rayon worker,
//! because the compile fans out and a thread-local counter on the main thread
//! cannot see worker allocations. The two passes are separate on purpose — an
//! active process-global interval serializes two shared counters across workers,
//! so a wall number taken inside it reports contention rather than work.
//! `--self-test` runs the instrument's own correctness and overhead checks and
//! needs no corpus; see `weka_bench/alloc_self_test.rs`.
//! A separate fixture generator writes labelled 1/10/50/100-turn chains.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::PathBuf;
use std::time::Instant;

#[path = "weka_bench/alloc_self_test.rs"]
mod alloc_self_test;
#[path = "weka_bench/probe.rs"]
mod probe;

// Keep the production allocator underneath thread-local dispatch counters.
#[global_allocator]
static GLOBAL: probe::CountingAllocator = probe::CountingAllocator;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::recorded_trace::{PromptCorpus, RecordedTraceInputConfig};
use aiperf_workloads::graph::weka_trace::compile_weka_trace_input;

/// Structural identity of a compiled bundle.
///
/// The allocation pass recompiles the same corpus, so it must produce the same
/// shape as the timed pass; a mismatch means the receipt describes different
/// work than the elapsed number does.
#[derive(Debug, PartialEq, Eq)]
struct CompiledShape {
    traces: usize,
    nodes: usize,
    segments: usize,
}

impl CompiledShape {
    fn of(bundle: &GraphInputBundle) -> Self {
        Self {
            traces: bundle.programs.len(),
            nodes: bundle
                .programs
                .iter()
                .map(|program| program.profiling.graph.total_node_count())
                .sum(),
            segments: bundle.segments.len(),
        }
    }
}

fn main() -> anyhow::Result<()> {
    // The compiler's phase diagnostics and its merge/parse breakdowns are
    // `tracing::debug!` events, so without a subscriber every one of them is
    // dropped and the bench cannot report its own phase split. Install the
    // subscriber only when the switch is present, so the default run stays
    // exactly as before.
    if std::env::var_os("AIPERF_WEKA_TIMING").is_some() {
        let _ = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(std::io::stderr)
            .try_init();
    }
    if std::env::args().nth(1).as_deref() == Some("--self-test") {
        return alloc_self_test::run();
    }
    let path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .expect("usage: weka_bench <path-to-traces.jsonl>");

    let iterations = std::env::args()
        .nth(2)
        .map(|value| value.parse::<u64>())
        .transpose()?
        .unwrap_or(1000);
    let mut root_limit = None;
    let mut skip_static_digest = false;
    let mut count_allocations = false;
    let mut options = std::env::args().skip(3);
    while let Some(option) = options.next() {
        match option.as_str() {
            "--root-limit" => {
                let limit = options
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--root-limit needs a positive integer"))?
                    .parse::<usize>()?;
                anyhow::ensure!(limit > 0, "--root-limit must be positive");
                root_limit = Some(limit);
            }
            "--skip-static-digest" => skip_static_digest = true,
            "--alloc-count" => count_allocations = true,
            _ => anyhow::bail!("unknown WEKA benchmark option: {option}"),
        }
    }
    let source_head = std::env::var("AIPERF_BENCH_SOURCE_HEAD")?;
    anyhow::ensure!(
        source_head.len() == 40 && source_head.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "AIPERF_BENCH_SOURCE_HEAD must be the verified full source SHA"
    );
    let fixture_digest = probe::digest(&path)?;
    println!(
        "{}",
        serde_json::json!({
            "kind":"weka_bench_identity", "source_head_declared":source_head,
            "fixture":path, "fixture_blake3":fixture_digest,
            "executable_blake3":probe::digest(&std::env::current_exe()?)?,
            "configuration":{"seed":1234,"prompt_corpus":"coding","idle_gap_cap_seconds":60,"root_limit":root_limit,"alloc_count_requested":count_allocations},
            "selection_scope":if root_limit.is_some() { "capped roots; full raw input still acquired" } else { "uncapped supplied file; not necessarily the public full corpus" },
            "static_prefix_digest_enabled":!skip_static_digest,
            "rayon_threads":rayon::current_num_threads(),
            "argv":std::env::args().collect::<Vec<_>>(),
        })
    );

    let config = || RecordedTraceInputConfig {
        load: LoadConfig::new(DatasetSource::Path(path.clone())),
        root_limit,
        max_context_length: None,
        max_osl: None,
        idle_gap_cap_seconds: Some(60.0),
        prompt_corpus: PromptCorpus::Coding,
        content_root_seed: 1234,
        window_size: None,
        weka_nested_timestamp_basis: None,
        suppress_preparation_timing: false,
    };

    let tokenizer = TiktokenTokenizer::builtin();

    // Current-thread runtime: the compile fans its CPU work out to the rayon
    // global pool, so the async layer only awaits the one-shot document load.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");

    let threads = rayon::current_num_threads();
    let started = Instant::now();
    let bundle = runtime
        .block_on(compile_weka_trace_input(config(), &tokenizer))
        .expect("compile weka corpus");
    let elapsed = started.elapsed();
    let compiled = CompiledShape::of(&bundle);
    probe::retained(&bundle)?;
    let fixture_digest_after = probe::digest(&path)?;
    anyhow::ensure!(
        fixture_digest == fixture_digest_after,
        "WEKA fixture changed during compilation"
    );
    println!(
        "{}",
        serde_json::json!({"kind":"weka_fixture_stability", "blake3_before_and_after_compile":fixture_digest_after, "stable":true, "scope":"before/after byte identity; not an atomic input snapshot"})
    );
    probe::dispatch(&bundle, iterations)?;

    // Allocation receipt for the compile span, taken in a second pass. An
    // active process-wide interval updates two shared counters per allocation
    // and those serialize across every rayon worker, so timing and counting
    // must not share a region: the timed pass above runs with no interval open.
    // The second pass is dropped before the digest walk so only one bundle is
    // ever resident.
    let allocation = if count_allocations {
        let started = Instant::now();
        let (result, totals) = probe::counted_by_process(|| {
            runtime.block_on(compile_weka_trace_input(config(), &tokenizer))
        });
        let pass_seconds = started.elapsed();
        let counted = result.expect("compile weka corpus (allocation pass)");
        let counted_shape = CompiledShape::of(&counted);
        anyhow::ensure!(
            counted_shape == compiled,
            "allocation pass compiled a different bundle: {counted_shape:?} vs {compiled:?}"
        );
        drop(counted);
        Some((totals, pass_seconds))
    } else {
        None
    };

    println!(
        "{}",
        serde_json::json!({
            "kind":"weka_compile_summary", "traces":compiled.traces,
            "nodes":compiled.nodes, "segments":compiled.segments,
            "elapsed_seconds":elapsed.as_secs_f64(),
            "rayon_threads":threads,
            "alloc_calls":allocation.map(|(totals, _)| totals.calls),
            "alloc_bytes":allocation.map(|(totals, _)| totals.bytes),
            "alloc_count_pass_seconds":allocation.map(|(_, seconds)| seconds.as_secs_f64()),
            "alloc_count_shape_verified":allocation.is_some(),
            "alloc_count_scope":if count_allocations {
                "process-wide interval over a second compile pass; every rayon worker counts; includes tokio/rayon runtime allocations; the pass is not timed for throughput"
            } else {
                "not requested; pass --alloc-count"
            },
        })
    );
    if skip_static_digest {
        println!(
            "{}",
            serde_json::json!({"kind":"weka_static_content_digest", "digest":null, "reason":"explicit full-corpus measurement skip; no static-prefix equivalence claim"})
        );
        return Ok(());
    }
    // Static-content v2 hashes exact Seg views, independent of chunk placement.
    // It is not a full request/wire oracle: dynamic splices and envelope fields
    // are omitted. The prior scheme included owning Payload role metadata;
    // never compare its digest with this explicitly versioned scheme.
    use aiperf_core::model::graph::model::ExecutableGraphNode;
    use aiperf_core::segment_store::program::PromptItem;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"weka-static-seg-views-v2\0");
    for program in &bundle.programs {
        let plan = &program.profiling;
        hasher.update(plan.trace.id.as_bytes());
        for (node_id, node) in plan.graph.nodes.iter() {
            hasher.update(node_id.as_bytes());
            match node {
                ExecutableGraphNode::Llm(node) => {
                    hasher.update(b"llm");
                    hasher.update(&[node.streaming as u8]);
                    hasher.update(&node.max_tokens.unwrap_or(0).to_le_bytes());
                    let mut current = Some(node.program);
                    let mut chain = Vec::new();
                    while let Some(id) = current {
                        chain.push(id);
                        current = plan
                            .graph
                            .programs
                            .node(id)
                            .expect("compiled program")
                            .prefix;
                    }
                    for item in chain
                        .into_iter()
                        .rev()
                        .flat_map(|id| plan.graph.programs.own_items(id).expect("compiled items"))
                    {
                        if let PromptItem::Seg(view) = item {
                            let wire = view.bytes(bundle.segments.as_ref())?;
                            hasher.update(&(wire.len() as u64).to_le_bytes());
                            hasher.update(wire);
                        }
                    }
                }
                ExecutableGraphNode::Tool(node) => {
                    hasher.update(b"tool");
                    hasher.update(node.output.as_bytes());
                    for command in &node.commands {
                        hasher.update(command.as_bytes());
                    }
                    hasher.update(&node.timeout_ns.unwrap_or(0).to_le_bytes());
                }
                ExecutableGraphNode::NoRequest(node) => {
                    hasher.update(b"no_request");
                    hasher.update(node.output.as_bytes());
                }
            }
        }
    }
    let digest = hasher.finalize();

    let node_count: usize = bundle
        .programs
        .iter()
        .map(|program| program.profiling.graph.total_node_count())
        .sum();
    println!("content_digest_scheme=weka-static-seg-views-v2");
    println!("content_digest={}", digest.to_hex());
    println!(
        "weka full corpus: {plans} traces, {nodes} nodes, {segs} segments in {elapsed:.3?} \
         ({threads} rayon threads)",
        plans = bundle.programs.len(),
        nodes = node_count,
        segs = bundle.segments.len(),
    );
    println!("elapsed_seconds={:.3}", elapsed.as_secs_f64());
    Ok(())
}
