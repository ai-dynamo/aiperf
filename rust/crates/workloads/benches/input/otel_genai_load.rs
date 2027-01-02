// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OTLP GenAI graph-input allocation calibration:
//! `cargo bench -p aiperf-workloads --features alloc-probe --bench input_otel_genai_load`.
//!
//! One invocation loads one authored OTLP corpus through the product execution
//! entry point, [`load_execution_graph_input`], and reports the allocation
//! receipt for that single load: strict decode of the OTLP document, resource
//! and span flattening, per-trace grouping, span decoding, lowering, prompt
//! compilation, and flat-graph emission.
//!
//! # One load per process
//!
//! The load is deliberately performed exactly once per process. The corpus is
//! hundreds of megabytes; a second load in the same process would read the same
//! local path with a warm page cache and different allocator state, so a
//! within-process median would describe a different region than the first one.
//! The sampled unit is therefore the process: the harness runs this binary
//! fresh per sample and takes the median across samples. This binary prints one
//! JSON line per invocation.
//!
//! # Why an allocation count, and not wall clock
//!
//! Allocation counts are exact integers, so a change that removes an allocation
//! moves them by a whole unit, while a single-shot wall-clock comparison on a
//! shared pod cannot distinguish a real win from drift.
//!
//! The count comes from the product instrument: `AIPERF_DATASET_ALLOCATIONS`
//! makes [`DatasetLoadTimingRecorder`] open one process-global interval around
//! the load, and the installed [`CountingAllocator`] feeds that same
//! `aiperf_core::host_probe::allocation_probe::process_global` counter, which observes
//! every thread. The bench reports the interval's own total, so its numbers mean
//! exactly what a measured `aiperf profile` load's would. `AIPERF_DATASET_TIMING`
//! is not needed and is deliberately not set: allocation counting and elapsed
//! measurement must not share a region, so `timing_collected` is `false` by
//! design. The `nanoseconds` field is reported for orientation only and is
//! perturbed by the active counter.
//!
//! `AIPERF_OTEL_BENCH_TIMINGS_OUT`, when set, is the path the recorder's
//! `dataset-load-timings.json` artifact is written to, so a claim record can
//! cite the instrument's own evidence instead of the bench's summary line.
//!
//! `checksum` folds over the loaded content (trace ids, node identity, initial
//! state, prompt program identity, edge endpoints) so two builds can be proven
//! to load byte-identical graphs, and `roots`/`nodes` are the bundle's own
//! reported counts. A change that alters the produced graph therefore fails the
//! checksum assertion in the harness rather than silently reporting a smaller
//! allocation count.
//!
//! The corpus path is supplied by `AIPERF_OTEL_BENCH_PATH`; there is no embedded
//! fixture because the point of this calibration is a realistic authored
//! corpus, and an invented one would not predict production allocation counts.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::Path;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::COUNTING_ALLOCATOR_INSTALLED;
use aiperf_core::host_probe::test_util::CountingAllocator;
use aiperf_core::host_probe::test_util::ProcessGlobal;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV;
use aiperf_workloads::dataset::dataset_timing::DATASET_TIMING_ENV;
use aiperf_workloads::dataset::dataset_timing::DatasetLoadTimingRecorder;
use aiperf_workloads::dataset::dataset_timing::LoadContentIdentity;
use aiperf_workloads::dataset::dataset_timing::LoadSource;
use aiperf_workloads::dataset::dataset_timing::dataset_allocations_requested;
use aiperf_workloads::dataset::dataset_timing::dataset_timing_requested;
use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;
use aiperf_workloads::input::graph_input::GRAPH_INPUT_LOAD_PHASE;
use aiperf_workloads::input::graph_input::GraphInputContext;
use aiperf_workloads::input::graph_input::GraphInputExecutionPolicy;
use aiperf_workloads::input::graph_input::load_execution_graph_input;
use serde_json::value::RawValue;

// The product instrument (`DatasetLoadTimingRecorder`) opens a process-global
// interval and reads the same counter this allocator feeds, so the bench and a
// measured `aiperf profile` load report allocation counts through one
// mechanism. `ProcessGlobal` because a load may fan out over the rayon pool.
#[global_allocator]
static ALLOCATOR: CountingAllocator<ProcessGlobal> = CountingAllocator::new();

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let path = std::env::var("AIPERF_OTEL_BENCH_PATH").unwrap_or_else(|_| {
        panic!(
            "AIPERF_OTEL_BENCH_PATH must name the OTLP corpus file \
             (.json, .jsonl, .json.gz, or .jsonl.gz)"
        )
    });

    // The input document is the authored graph-input shape, serialized once
    // outside the measured region.
    let document = serde_json::json!({
        "type": "file",
        "format": "otel_genai",
        "sampling": "sequential",
        "path": path,
    });
    let raw = RawValue::from_string(document.to_string()).expect("authored input is valid JSON");

    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: None,
        load_timing: None,
    };
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("benchmark runtime");

    // A count is only a measurement if an allocator can observe it and a
    // recorder was asked to take it. Both are build/process facts, so refuse
    // rather than report a zero that means "not measured".
    // `COUNTING_ALLOCATOR_INSTALLED` is a compile-time constant, so this is a
    // refusal rather than a runtime assertion. Written as an `if`/`panic!` so
    // `clippy::assertions_on_constants` does not reject the bench build.
    let allocation_mode = dataset_allocations_requested();
    if allocation_mode && !COUNTING_ALLOCATOR_INSTALLED {
        panic!("this build has no counting allocator; build with --features alloc-probe");
    }
    // The two instruments are mutually exclusive by design: counter updates
    // serialize, so an allocation receipt and a wall-clock timeline must not
    // share a region. Exactly one mode is selected per invocation.
    assert!(
        allocation_mode ^ dataset_timing_requested(),
        "set exactly one of {DATASET_ALLOCATIONS_ENV} (allocation receipt) or \
         {DATASET_TIMING_ENV} (wall-clock load timeline)"
    );

    // The recorder opens its process-global interval here and closes it in
    // `finish`, so exactly the execution-boundary load is inside the measured
    // region.
    let recorder = DatasetLoadTimingRecorder::real();
    // Report the source so the artifact names what was read. No content digest
    // is computed: hashing would be a second full read inside the measured
    // region, which is exactly what the instrument refuses to do.
    recorder.note_source(LoadSource {
        kind: "local_file",
        path: Some(path.clone()),
        is_remote_ref: false,
        resolved_path: None,
        name: None,
        seed: None,
        content: LoadContentIdentity::for_local_file(Path::new(&path)),
    });

    let start = Instant::now();
    let prepared = runtime
        .block_on(load_execution_graph_input(
            &resolver,
            &raw,
            &context,
            "chat",
            GraphInputExecutionPolicy::default(),
            Some(&recorder),
        ))
        .expect("the authored OTLP corpus loads");
    let elapsed = start.elapsed();
    let timings = recorder.finish();

    if let Ok(destination) = std::env::var("AIPERF_OTEL_BENCH_TIMINGS_OUT") {
        let bytes = timings
            .to_artifact_json()
            .expect("dataset load timings serialize");
        std::fs::write(&destination, bytes).expect("write the dataset load timings artifact");
    }

    // Allocation mode reports the interval total; timing mode reports the
    // load's own wall clock. Each field is absent when its instrument was not
    // the selected mode, so a zero can never be read as a measurement.
    let allocation = timings
        .allocation_total
        .as_ref()
        .map(|total| (total.count, total.bytes));
    let load_ns =
        (timings.timing_collected).then(|| timings.phase_total_ns(GRAPH_INPUT_LOAD_PHASE));

    let bundle = &prepared.bundle;
    assert!(
        !bundle.programs.is_empty(),
        "corpus must lower to at least one root"
    );
    let checksum = checksum(bundle);
    let nanoseconds = elapsed.as_nanos() as u64;

    println!(
        "{{\"format\":\"otel_genai\",\"samples\":1,\
         \"allocation_count\":{},\"allocated_bytes\":{},\"nanoseconds\":{},\
         \"load_ns\":{},\"roots\":{},\"nodes\":{},\"checksum\":\"{:016x}\",\
         \"threads_observed\":{},\"timing_collected\":{},\
         \"allocation_instrument\":{},\"load_index\":{}}}",
        optional(allocation.map(|total| total.0)),
        optional(allocation.map(|total| total.1)),
        nanoseconds,
        optional(load_ns),
        bundle.metadata.root_count,
        bundle.metadata.node_count,
        checksum,
        timings.threads_observed,
        timings.timing_collected,
        COUNTING_ALLOCATOR_INSTALLED,
        timings.load_index,
    );
}

/// Render an absent measurement as JSON `null`, never as a zero.
fn optional(value: Option<u64>) -> String {
    value.map_or_else(|| "null".to_owned(), |value| value.to_string())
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

    fn optional_usize(&mut self, value: Option<usize>) {
        match value {
            Some(value) => {
                self.integer(1);
                self.integer(value as u64);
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

/// Fold every emitted fact that a reader could observe differing between two
/// builds: trace identity, initial state, node identity and prompt program
/// placement, and edge endpoints.
fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut digest = Digest::start();
    digest.field(&bundle.metadata.format);
    digest.integer(bundle.metadata.root_count as u64);
    digest.integer(bundle.metadata.node_count as u64);
    digest.integer(bundle.metadata.warning_facts.len() as u64);
    for warning in &bundle.metadata.warning_facts {
        digest.field(&warning.code);
        digest.integer(warning.context.len() as u64);
        for (key, value) in &warning.context {
            digest.field(key);
            digest.field(value);
        }
    }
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
            if let Some(llm) = node.as_llm() {
                digest.integer(1);
                digest.field(&llm.output);
                digest.integer(u64::from(llm.streaming));
                digest.optional_f64(llm.min_start_delay_us);
                digest.optional_usize(llm.max_tokens);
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
            } else {
                digest.integer(0);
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
