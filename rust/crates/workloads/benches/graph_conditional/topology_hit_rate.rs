// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Topology-reuse calibration for the conditional-graph load path.
//!
//! `AIPERF_COND_CORPUS=<path> cargo bench -p aiperf-workloads --bench graph_conditional_topology_hit_rate`
//!
//! Loads one authored conditional-graph corpus and reports, per trace, the
//! lowered topology key (node ids in order, then edge endpoints in order) — the
//! exact key `StructuralValidationCache` compares. From that sequence it prints:
//!
//! * `traces` — trace count,
//! * `distinct_topologies` — how many different keys occur,
//! * `single_entry_hits` — consecutive repeats, i.e. what a single-entry cache
//!   would hit. The shipped cache holds a front entry plus up to 15 retained
//!   topologies, so this is a lower bound on its hit rate,
//! * `multi_entry_hits` — every repeat after the first occurrence of a key,
//!   i.e. what an unbounded multi-entry cache would hit,
//! * `topology_histogram_top8` — occurrence count per topology, most frequent
//!   first, truncated to eight entries.
//!
//! It also reports the allocation count of one whole uncached fold pass, so the
//! cost of a miss is known independently of the corpus shape, and the allocation
//! count plus content checksum of one whole public
//! `compile_conditional_graph_input` pass — the path the cache actually sits on.
//! The checksum is the same fold the `load_speed` bench reports, so two builds
//! can be proven to load identical graphs.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::collections::HashMap;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::model::GraphRecord;
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::conditional::{
    AuthoredTrace, StructuralValidationCache, compile_conditional_graph_input, compile_prompts,
    compile_state_map, fold_replay_and_emit, parse_authored_graph, resolve_and_prune,
};

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// The topology identity `StructuralValidationCache` keys on.
type TopologyKey = (Vec<String>, Vec<(String, String)>);

fn topology_key(graph: &GraphRecord) -> TopologyKey {
    (
        graph.nodes.keys().cloned().collect(),
        graph
            .edges
            .iter()
            .map(|edge| (edge.source.clone(), edge.target.clone()))
            .collect(),
    )
}

fn main() {
    let path = std::env::var("AIPERF_COND_CORPUS")
        .expect("AIPERF_COND_CORPUS must name an authored conditional-graph corpus");
    let bytes = std::fs::read(&path).expect("read the corpus");
    let doc = parse_authored_graph(&bytes).expect("parse the authored graph");
    let tokenizer = TiktokenTokenizer::builtin();
    let mut store = LayeredSegmentBuilder::new();
    let prompts = compile_prompts(&doc.graph, &mut store, &tokenizer).expect("compile prompts");
    // The emitted channel-spec map comes from the authored `state` block, so the
    // production path builds it once and shares it across every trace. Build it
    // here too, outside every timed region: rebuilding it per trace would put an
    // allocation into the "uncached" pass that the shipped path never pays.
    let state_map = compile_state_map(&doc.graph.state);

    // Pass 1: the per-trace topology sequence. Uninstrumented — the stats below
    // are bookkeeping, not the cost being measured.
    let mut previous: Option<TopologyKey> = None;
    let mut occurrences: HashMap<TopologyKey, usize> = HashMap::new();
    let mut single_entry_hits = 0_usize;
    let mut multi_entry_hits = 0_usize;
    for trace in &doc.traces {
        let taken = resolve_and_prune(&doc.graph, trace, 0).expect("resolve and prune");
        let mut fresh = StructuralValidationCache::default();
        // Pass 1 is uninstrumented, so the clone the consuming fold needs is
        // free here; the timed passes below hoist theirs out of the region.
        let folded = fold_replay_and_emit(
            &taken,
            trace.clone(),
            &doc.graph.state,
            state_map.clone(),
            &prompts,
            &mut fresh,
        )
        .expect("fold the trace");
        let key = topology_key(&folded.graph);
        if previous.as_ref() == Some(&key) {
            single_entry_hits += 1;
        }
        let seen = occurrences.entry(key.clone()).or_insert(0);
        if *seen > 0 {
            multi_entry_hits += 1;
        }
        *seen += 1;
        previous = Some(key);
    }

    // One whole uncached fold pass: resolve and fold every trace with a fresh
    // cache, so no findings are reused.
    //
    // The fold consumes its trace, so each pass needs its own copy. The copy is
    // taken by the caller *before* the timed region: cloning inside the loop
    // would put a per-trace memcpy of the authored document into
    // `uncached_nanoseconds` and into the allocation counts, which is exactly
    // the cost this bench exists to measure.
    let fold_every_trace_uncached = |traces: Vec<AuthoredTrace>| {
        for trace in traces {
            let taken = resolve_and_prune(&doc.graph, &trace, 0).expect("resolve and prune");
            let mut fresh = StructuralValidationCache::default();
            let folded = fold_replay_and_emit(
                &taken,
                trace,
                &doc.graph.state,
                state_map.clone(),
                &prompts,
                &mut fresh,
            )
            .expect("fold the trace");
            std::hint::black_box(&folded);
        }
    };

    // Pass 2: elapsed in its own probe-free pass, matching `measure_load`'s
    // practice, so `uncached_nanoseconds` is comparable to `load_nanoseconds`.
    // Only resolve/fold are in the timed region: topology extraction, key
    // cloning, the per-pass trace copy and histogram bookkeeping are excluded.
    let timed_traces = doc.traces.clone();
    let start = Instant::now();
    fold_every_trace_uncached(timed_traces);
    let nanoseconds = start.elapsed().as_nanos() as u64;

    // Pass 3: the same pass with the probe active, for the allocation counts.
    // A probe active during a timed region would serialize the allocator's
    // counters into the elapsed number.
    let probed_traces = doc.traces.clone();
    let probe = AllocationProbe::start();
    fold_every_trace_uncached(probed_traces);
    let sample = probe.finish();

    let traces = doc.traces.len();
    let distinct_topologies = occurrences.len();
    let mut histogram = occurrences.into_iter().collect::<Vec<_>>();
    histogram.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let histogram = histogram
        .iter()
        .take(8)
        .map(|(_, count)| *count)
        .collect::<Vec<_>>();
    let reuse = format!(
        "\"traces\":{traces},\"distinct_topologies\":{distinct_topologies},\
         \"single_entry_hits\":{single_entry_hits},\
         \"single_entry_hit_rate\":{single_rate:.6},\
         \"multi_entry_hits\":{multi_entry_hits},\
         \"multi_entry_hit_rate\":{multi_rate:.6},\
         \"uncached_allocation_count\":{allocation_count},\
         \"uncached_allocated_bytes\":{allocated_bytes},\
         \"uncached_nanoseconds\":{nanoseconds},\
         \"topology_histogram_top8\":{histogram:?}",
        single_rate = single_entry_hits as f64 / traces.max(1) as f64,
        multi_rate = multi_entry_hits as f64 / traces.max(1) as f64,
        allocation_count = sample.allocation_count,
        allocated_bytes = sample.allocated_bytes,
    );

    // The whole public load path, which is what the cache actually sits on.
    // Measured in its own pass: a probe active during a timed region would
    // serialize the allocator's counters into the elapsed number.
    let load = measure_load(&path);

    println!("{{\"corpus\":{path:?},{reuse},{load}}}");
}

/// One whole `compile_conditional_graph_input` pass, counted.
fn measure_load(path: &str) -> String {
    let source = bytes::Bytes::from(std::fs::read(path).expect("read the corpus"));
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("benchmark runtime");
    let config = || GraphInputConfig {
        load: LoadConfig::new(DatasetSource::Bytes(source.clone())),
        root_limit: None,
    };
    // Warm the tokenizer's one-time encode-path preparation before counting.
    drop(load_once(&runtime, config(), &tokenizer));

    // Elapsed in its own pass: the probe's counters serialize the allocator, so
    // timing inside an active interval would measure contention, not work.
    let start = Instant::now();
    drop(load_once(&runtime, config(), &tokenizer));
    let nanoseconds = start.elapsed().as_nanos() as u64;

    let probe = AllocationProbe::start();
    let bundle = load_once(&runtime, config(), &tokenizer);
    let sample = probe.finish();
    format!(
        "\"load_allocation_count\":{},\"load_allocated_bytes\":{},\
         \"load_nanoseconds\":{nanoseconds},\"load_checksum\":{}",
        sample.allocation_count,
        sample.allocated_bytes,
        checksum(&bundle),
    )
}

fn load_once(
    runtime: &tokio::runtime::Runtime,
    config: GraphInputConfig,
    tokenizer: &TiktokenTokenizer,
) -> GraphInputBundle {
    runtime
        .block_on(compile_conditional_graph_input(config, tokenizer, 0))
        .expect("the authored conditional-graph corpus loads")
}

/// Stable 64-bit FNV-1a fold over the loaded graph content, identical to the
/// `load_speed` bench so the two report comparable checksums.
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
        // `state` and `nodes` are `Arc<BTreeMap<..>>` on the executable graph
        // (`aiperf_core::model::graph::model`), and `&Arc<T>` is not an
        // `IntoIterator`; iterate the map through the deref instead.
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
