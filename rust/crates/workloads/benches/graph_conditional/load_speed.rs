// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conditional-graph load calibration:
//! `cargo bench -p aiperf-workloads --bench graph_conditional_load_speed`.
//!
//! One measured iteration loads a deterministic authored fixture through the
//! crate's public entry point, [`compile_conditional_graph_input`]: strict
//! decode, raw-to-clean conversion, per-trace branch resolution and pruning,
//! replay folding, prompt compilation, and flat-graph emission. The fixture is
//! generated in memory (no committed binaries) and is a realistic authored
//! shape: a pipeline of stages whose LLM node fans out through a conditional
//! edge into either a recorded replay node or a direct LLM successor.
//!
//! The output is one JSON line describing one whole load: the median
//! allocation count, allocated bytes, and wall time of a single bytes-to-bundle
//! load, plus the node count and a content checksum. Allocation counts are the
//! primary evidence: they are exact integers, so a change that removes an
//! allocation moves them by a whole unit, while a single-shot wall-clock
//! comparison on a shared machine cannot distinguish a real win from drift.
//! `checksum` folds over the loaded content (ids, edge endpoints, payload
//! digests, prompt program identity) so two builds can be proven to load
//! identical graphs.
//!
//! Every graph load-speed arm uses the process-global allocation probe and takes
//! elapsed time in a separate, probe-free pass: content preparation can fan out
//! over rayon, so a thread-local interval would miss worker allocations, while
//! an active probe would serialize the counters and inflate wall time. The
//! receipt's `allocation_count` comes from a counted load and `nanoseconds` from
//! an uncounted load of the same fixture. A cold receipt runs the two passes in
//! two fresh processes (`AIPERF_GRAPH_BENCH_ALLOC_FIRST=1` selects the allocation
//! order), so both instruments sample the first load; a warm receipt runs both
//! passes in one process, where both are steady-state.
//!
//! This arm selects no `PromptCorpus`: its content is the authored document's
//! literal prompt text, prepared by `compile_conditional_graph_input`. It is
//! an authored-graph arm, not a recorded-format arm, so its content-preparation
//! cost is not comparable to the corpus-driven recorded loaders.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::collections::BTreeSet;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::conditional::compile_conditional_graph_input;
use bytes::Bytes;

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

const WARMUP_ITERATIONS: usize = 5;
const MEASURED_ITERATIONS: usize = 40;

/// Override a bench loop bound for cold/warm measurement.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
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

/// The two measured passes.
#[derive(Clone, Copy)]
enum BenchPass {
    Elapsed,
    Alloc,
}

/// Measured passes in execution order.
///
/// A process-global probe may not stay active while a load is timed, so a
/// receipt takes its two instruments from two passes. A cold receipt must
/// sample each instrument from the first load of a fresh process, so the cold
/// protocol runs the bench twice: `AIPERF_GRAPH_BENCH_ALLOC_FIRST=1` puts the
/// allocation pass first, and the default order puts the elapsed pass first.
/// Warm receipts use the default order; both passes are then steady-state.
fn bench_passes(alloc_first: bool) -> [BenchPass; 2] {
    if alloc_first {
        [BenchPass::Alloc, BenchPass::Elapsed]
    } else {
        [BenchPass::Elapsed, BenchPass::Alloc]
    }
}

fn main() {
    let warmup = env_usize("AIPERF_GRAPH_BENCH_WARMUP", WARMUP_ITERATIONS);
    let iterations = env_usize("AIPERF_GRAPH_BENCH_ITERATIONS", MEASURED_ITERATIONS);
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let source = Bytes::from(fixture_document().into_bytes());
    let fixture_bytes = source.len();
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("benchmark runtime");

    for _ in 0..warmup {
        let config = GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Bytes(source.clone())),
            root_limit: None,
        };
        drop(load(&runtime, config, &tokenizer));
    }

    let mut allocation_counts = Vec::with_capacity(iterations);
    let mut allocated_bytes = Vec::with_capacity(iterations);
    let mut elapsed_nanos = Vec::with_capacity(iterations);
    let mut checksums = BTreeSet::new();
    let mut expected_nodes: Option<usize> = None;
    // See `bench_passes`: the cold protocol runs this bench twice so each
    // instrument samples the first load of a fresh process.
    let alloc_first = env_flag("AIPERF_GRAPH_BENCH_ALLOC_FIRST");
    // Load ordinal (1-based) of the first load each instrument samples. A cold
    // default-order receipt therefore reports `allocation_load: 2`, which is
    // why the cold protocol runs the allocation order in a fresh process.
    let allocation_load = warmup + if alloc_first { 0 } else { iterations } + 1;
    let elapsed_load = warmup + if alloc_first { iterations } else { 0 } + 1;
    for pass in bench_passes(alloc_first) {
        match pass {
            BenchPass::Elapsed => {
                // Elapsed pass: no probe is active, so the process-global
                // counters are untouched and cross-worker counter updates cannot
                // distort wall time.
                for _ in 0..iterations {
                    // Input construction is not part of the load; the measured
                    // region is exactly the public entry-point call, bytes in and
                    // bundle out.
                    let config = GraphInputConfig {
                        load: LoadConfig::new(DatasetSource::Bytes(source.clone())),
                        root_limit: None,
                    };
                    let start = Instant::now();
                    let bundle = load(&runtime, config, &tokenizer);
                    let elapsed = start.elapsed();
                    let nodes = bundle.metadata.node_count;
                    assert_eq!(
                        *expected_nodes.get_or_insert(nodes),
                        nodes,
                        "the loaded graph must be identical on every iteration"
                    );
                    checksums.insert(checksum(&bundle));
                    elapsed_nanos.push(elapsed.as_nanos() as u64);
                }
            }
            BenchPass::Alloc => {
                // Allocation pass: the same load, counted. Its wall-clock is not
                // reported. The probe is process-global so allocations made on
                // rayon workers during content preparation are included.
                for _ in 0..iterations {
                    let config = GraphInputConfig {
                        load: LoadConfig::new(DatasetSource::Bytes(source.clone())),
                        root_limit: None,
                    };
                    let probe = AllocationProbe::start();
                    let bundle = load(&runtime, config, &tokenizer);
                    let sample = probe.finish();
                    let nodes = bundle.metadata.node_count;
                    assert_eq!(
                        *expected_nodes.get_or_insert(nodes),
                        nodes,
                        "the loaded graph must be identical on every iteration"
                    );
                    allocation_counts.push(sample.allocation_count);
                    allocated_bytes.push(sample.allocated_bytes);
                }
            }
        }
    }
    let node_count = expected_nodes.expect("at least one measured iteration");

    assert_eq!(
        checksums.len(),
        1,
        "loaded graph content must be identical across iterations"
    );
    assert!(node_count > 0, "fixture must lower to at least one node");
    let checksum = *checksums.iter().next().expect("one checksum");

    let allocation_count = median(&mut allocation_counts);
    let allocated_bytes = median(&mut allocated_bytes);
    let nanoseconds = median(&mut elapsed_nanos);
    let ns_per_node = nanoseconds as f64 / node_count as f64;
    println!(
        "{{\"format\":\"conditional\",\"iterations\":{iterations},\"allocation_load\":{allocation_load},\"elapsed_load\":{elapsed_load},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"nanoseconds\":{nanoseconds},\"ns_per_node\":{ns_per_node:.1},\
         \"nodes\":{node_count},\"fixture_bytes\":{fixture_bytes},\
         \"effective_cpus\":{effective_cpus},\"checksum\":{checksum}}}",
        fixture_bytes = fixture_bytes,
        effective_cpus = effective_cpus(),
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

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn load(
    runtime: &tokio::runtime::Runtime,
    config: GraphInputConfig,
    tokenizer: &TiktokenTokenizer,
) -> GraphInputBundle {
    runtime
        .block_on(compile_conditional_graph_input(config, tokenizer, 0))
        .expect("the authored conditional-graph fixture loads")
}

/// Stable 64-bit FNV-1a fold over the loaded graph content.
struct Digest(u64);

impl Digest {
    fn start() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn field(&mut self, text: &str) {
        self.integer(text.len() as u64);
        self.bytes(text.as_bytes());
    }

    fn integer(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn optional_f64(&mut self, value: Option<f64>) {
        match value {
            Some(value) => {
                self.integer(1);
                self.integer(value.to_bits());
            }
            None => self.integer(0),
        }
    }

    fn json(&mut self, value: &serde_json::Value) {
        let bytes = serde_json::to_vec(value).expect("serialize a loaded graph payload");
        self.integer(bytes.len() as u64);
        self.bytes(&bytes);
    }
}

fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut digest = Digest::start();
    digest.field(&bundle.metadata.format);
    digest.integer(bundle.metadata.root_count as u64);
    digest.integer(bundle.metadata.node_count as u64);
    digest.integer(bundle.metadata.warning_facts.len() as u64);
    digest.integer(bundle.programs.len() as u64);
    for program in &bundle.programs {
        let plan = &program.profiling;
        digest.field(&plan.trace.id);
        digest.field(plan.trace.graph_ref.as_deref().unwrap_or(""));
        match plan.arrival_offset_ns {
            Some(offset) => {
                digest.integer(1);
                digest.integer(offset as u64);
            }
            None => digest.integer(0),
        }
        digest.integer(plan.trace.initial_state.len() as u64);
        for (channel, value) in &plan.trace.initial_state {
            digest.field(channel);
            digest.json(value);
        }

        let graph = &plan.graph;
        digest.integer(graph.program_channels.len() as u64);
        for channel in graph.program_channels.iter() {
            digest.field(channel);
        }
        digest.integer(graph.state.len() as u64);
        for (name, spec) in graph.state.iter() {
            digest.field(name);
            digest.field(&format!("{:?}", spec.channel_type));
            digest.field(&format!("{:?}", spec.reducer));
            digest.integer(u64::from(spec.unused_output));
        }
        digest.integer(graph.nodes.len() as u64);
        for (id, node) in graph.nodes.iter() {
            digest.field(id);
            let llm = node
                .as_llm()
                .expect("conditional lowering emits only llm nodes");
            digest.field(&llm.output);
            digest.integer(u64::from(llm.streaming));
            digest.optional_f64(llm.min_start_delay_us);
            match llm.max_tokens {
                Some(max_tokens) => {
                    digest.integer(1);
                    digest.integer(max_tokens as u64);
                }
                None => digest.integer(0),
            }
            digest.integer(u64::from(llm.program.layer()));
            digest.integer(u64::from(llm.program.local()));
            digest.integer(llm.inputs.len() as u64);
            for input in &llm.inputs {
                digest.field(&input.channel);
                digest.field(&format!("{:?}", input.count));
            }
            digest.integer(llm.metadata.len() as u64);
            for (key, value) in &llm.metadata {
                digest.field(key);
                digest.json(value);
            }
        }
        digest.integer(graph.edges.len() as u64);
        for edge in &graph.edges {
            digest.field(&edge.source);
            digest.field(&edge.target);
            digest.optional_f64(edge.delay_after_predecessor_us);
            digest.optional_f64(edge.min_start_delay_us);
            digest.optional_f64(edge.delay_after_predecessor_start_us);
            digest.optional_f64(edge.delay_after_predecessor_first_token_us);
        }
    }
    digest.0
}

// ---------------------------------------------------------------------------
// Deterministic in-memory fixture
// ---------------------------------------------------------------------------

const STAGES: usize = 80;
const TRACES: usize = 6;

/// Declared state channels: `(name, authored type, reducer)`.
const CHANNELS: [(&str, &str, &str); 8] = [
    ("messages", "messages", "add_messages"),
    ("intent", "text", "overwrite"),
    ("plan", "text", "overwrite"),
    ("results", "json", "overwrite"),
    ("raw", "json", "overwrite"),
    ("summary", "text", "overwrite"),
    ("notes", "text", "overwrite"),
    ("final", "text", "overwrite"),
];

const SYSTEM_TEXT: &str = "You are a retrieval planner. Read the conversation, choose the next \
tool call, and answer with one short sentence naming the tool and the argument you would pass.";
const USER_TEXT: &str = "Given the shopper intent above, list the two most relevant catalogue \
filters and justify each choice with one clause, then stop.";
const LITERAL_TEXT: &str = "Summarize the previous step in one sentence.";

/// Build the authored document: `STAGES` pipeline stages of two LLM nodes and
/// one recorded replay node, wired by one conditional and two static edges,
/// plus `TRACES` traces that pin every conditional edge.
fn fixture_document() -> String {
    let mut document = String::with_capacity(256 * 1024);
    document.push_str("graph:\n  state:\n");
    for (name, kind, reducer) in CHANNELS {
        document.push_str(&format!(
            "    {name}: {{type: {kind}, reducer: {reducer}}}\n"
        ));
    }
    document.push_str("  nodes:\n");
    for stage in 0..STAGES {
        push_llm_node(&mut document, stage, 'a');
        push_replay_node(&mut document, stage);
        push_llm_node(&mut document, stage, 'b');
    }
    document.push_str("  edges:\n");
    document.push_str("    - {source: START, target: llm000a}\n");
    for stage in 0..STAGES {
        document.push_str(&format!(
            "    - {{source: llm{stage:03}a, branches: {{alpha: rp{stage:03}, beta: llm{stage:03}b}}, \
branch_weights: {{alpha: 0.7, beta: 0.3}}, delay_after_predecessor_us: {conditional_delay}}}\n",
            conditional_delay = (stage % 5) as f64 * 0.25,
        ));
        document.push_str(&format!(
            "    - {{source: rp{stage:03}, target: llm{stage:03}b}}\n"
        ));
        let target = if stage + 1 == STAGES {
            "END".to_string()
        } else {
            format!("llm{:03}a", stage + 1)
        };
        let mut timing = format!("delay_after_predecessor_us: {}", stage as f64 * 0.5);
        if stage % 11 == 0 {
            timing.push_str(", min_start_delay_us: 0.5");
        }
        if stage % 13 == 0 {
            timing.push_str(", delay_after_predecessor_start_us: 1.25");
        }
        document.push_str(&format!(
            "    - {{source: llm{stage:03}b, target: {target}, {timing}}}\n"
        ));
    }

    document.push_str("traces:\n");
    for trace in 0..TRACES {
        document.push_str(&format!("  - id: trace-{trace:03}\n"));
        document.push_str("    selected_branches: {");
        for stage in 0..STAGES {
            if stage > 0 {
                document.push_str(", ");
            }
            let branch = if (stage + trace) % 3 == 0 {
                "beta"
            } else {
                "alpha"
            };
            document.push_str(&format!("llm{stage:03}a: {branch}"));
        }
        document.push_str("}\n");
        document.push_str(&format!(
            "    initial_state: {{messages: [], intent: \"trace {trace} intent\", notes: \"seed\"}}\n"
        ));
        if trace % 2 == 0 {
            document.push_str(&format!("    arrival_time: {}\n", trace as f64 * 0.5));
        }
        document.push_str("    tags: [smoke, stage]\n");
        document.push_str("    replay_outputs:\n");
        for stage in 0..STAGES {
            document.push_str(&format!(
                "      rp{stage:03}: {{results: [{{title: \"result {stage}\", score: {score}, \
url: \"https://example.invalid/catalogue/{stage}\"}}, {{title: \"alternate {stage}\", score: 2, \
url: \"https://example.invalid/catalogue/{stage}/b\"}}], raw: \"recorded tool payload for stage \
{stage} with a short deterministic body\"}}\n",
                score = stage % 7,
            ));
        }
    }
    document
}

/// The channel an LLM node writes; every authored writer names a declared
/// channel, and several nodes share a channel exactly as a real authored graph
/// does.
fn llm_output_channel(stage: usize, which: char) -> &'static str {
    let offset = usize::from(which == 'b');
    CHANNELS[2 + (stage * 2 + offset) % (CHANNELS.len() - 2)].0
}

fn push_llm_node(document: &mut String, stage: usize, which: char) {
    let output = llm_output_channel(stage, which);
    document.push_str(&format!(
        "    llm{stage:03}{which}:\n      node_type: llm\n      prompt:\n"
    ));
    match (stage * 2 + usize::from(which == 'b')) % 4 {
        0 => {
            document.push_str(&format!(
                "        - {{role: system, content: \"{SYSTEM_TEXT}\"}}\n"
            ));
            document.push_str(&format!(
                "        - {{role: user, content: [\"{USER_TEXT}\", \"@intent\"]}}\n"
            ));
        }
        1 => {
            document.push_str(&format!(
                "        - {{role: system, content: \"{SYSTEM_TEXT}\"}}\n"
            ));
            document.push_str("        - \"@messages\"\n");
        }
        2 => {
            document.push_str(&format!(
                "        - {{role: user, content: \"{USER_TEXT}\"}}\n"
            ));
            document.push_str(&format!(
                "        - {{role: assistant, content: [\"{LITERAL_TEXT}\", \"@plan\"]}}\n"
            ));
        }
        _ => {
            document.push_str(&format!("        - \"{LITERAL_TEXT}\"\n"));
            document.push_str(&format!(
                "        - {{role: user, content: [\"{USER_TEXT}\", \"@messages\", \"@notes\"]}}\n"
            ));
        }
    }
    document.push_str(&format!("      output: {output}\n"));
    document.push_str(&format!(
        "      streaming: {}\n",
        !(stage + usize::from(which == 'b')).is_multiple_of(3)
    ));
    if stage.is_multiple_of(4) {
        document.push_str(&format!("      max_tokens: {}\n", 256 + (stage % 5) * 64));
    }
    if stage.is_multiple_of(6) {
        document.push_str("      endpoint: chat\n");
    }
    document.push_str(&format!(
        "      metadata: {{team: {}, attempt: {}}}\n",
        if stage.is_multiple_of(2) {
            "search"
        } else {
            "writer"
        },
        stage % 4
    ));
    if which == 'b' && stage + 1 == STAGES {
        document.push_str("      terminal_for_user: true\n");
    }
}

fn push_replay_node(document: &mut String, stage: usize) {
    document.push_str(&format!(
        "    rp{stage:03}:\n      node_type: replay\n      outputs: [results, raw]\n      \
duration_ms: {}\n      metadata: {{tool: search, attempt: {}}}\n",
        (stage % 9) as f64 * 0.5,
        stage % 3,
    ));
}
