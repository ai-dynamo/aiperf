// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load receipt for the file dataset source's authored-text decode.
//!
//! The measured region is the production entry point the runtime uses for one
//! authored file source:
//!
//! ```text
//! dataset_input_for_preparation -> BuiltinRunnerDatasetInputAdapterResolver::load
//!   -> decode_file_dataset_spec -> loader -> composer -> frozen dataset
//! ```
//!
//! Two source shapes are measured with identical rows: an inline `records`
//! array (the member whose text the decode must preserve) and a path-backed
//! source of the same rows. The inline arm is where a redundant whole-document
//! scan and an authored-text copy are paid; the path-backed arm is the control
//! that must not move.
//!
//! Four arms separate the two costs:
//!
//! * `inline_records_load` / `path_backed_load` — the adapter load alone.
//! * `inline_records_prep_load` / `path_backed_prep_load` — the runtime's
//!   preparation step followed by the same load, so the authored-source copy is
//!   inside the interval.
//!
//! One JSON line is printed per arm with the median, mean and 95% confidence
//! interval of the elapsed nanoseconds, plus the allocation receipt and the
//! loaded-content checksum. After every arm has run, the bench asserts two
//! invariants and exits non-zero when either breaks, so neither rests on a
//! reader comparing printed lines:
//!
//! * every arm loads identical content (checksum, conversation and segment
//!   counts), because all four carry the same rows;
//! * each `*_prep_load` arm allocates exactly what its `*_load` arm does: with
//!   no landed override the preparation step borrows the authored source, so a
//!   reintroduced copy of it fails the run instead of only moving a number.
//!
//! The absolute allocation totals track every loader and composer change, so
//! they are recorded rather than asserted. At the receipt for this bench
//! (5,000 rows, 3,123,209-byte inline source) they were 99,167 allocations /
//! 54,726,744 B for both inline arms and 39,159 / 32,998,509 B for both
//! path-backed arms.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench input_inline_records_load
//! ```
//!
//! `AIPERF_BENCH_ITERATIONS` overrides the timed iteration count and
//! `AIPERF_BENCH_ROWS` the authored row count (both legs must pass the same
//! values).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::endpoints::ChatEndpoint;
use aiperf_core::endpoints::Endpoint;
use aiperf_core::protocol::protocol_dto::ModelsSpec;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;
use aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory;
use aiperf_workloads::input::dataset_input::{
    BuiltinRunnerDatasetInputAdapterResolver, DatasetInputAdapterResolver, DatasetInputContext,
    PreparedDatasetInput,
};
use aiperf_workloads::input::prepared_source::{
    PreparedSourceOverrides, dataset_input_for_preparation,
};
use serde_json::value::RawValue;

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Process-global counting allocator for the allocation receipt.
#[global_allocator]
static ALLOCATOR: counting_allocator::CountingAllocator = counting_allocator::CountingAllocator;

/// Fixed composition seed: every pass must load byte-identical content.
const RNG_SEED: u64 = 0x5EED;
/// Authored rows per fixture, unless `AIPERF_BENCH_ROWS` overrides.
const DEFAULT_ROWS: usize = 5_000;
/// Approximate literal prompt size per record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: usize = 25;
/// Warmup passes, so lazily built tables and page faults are warm.
const WARMUP_PASSES: u32 = 3;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown inline_records_load argument");
    }
    let iterations = env_usize("AIPERF_BENCH_ITERATIONS", DEFAULT_ITERATIONS);
    let rows = env_usize("AIPERF_BENCH_ROWS", DEFAULT_ROWS);
    assert!(iterations > 0, "iteration count must be positive");
    assert!(rows > 0, "row count must be positive");

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let registry = builtin_registry();
    let models: ModelsSpec = serde_json::from_value(serde_json::json!({
        "strategy": "round_robin",
        "items": [{"name": "bench-model"}],
    }))
    .expect("benchmark model spec decodes");
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");

    let fixtures = Fixtures::new(directory.path(), rows);
    let context = DatasetInputContext {
        endpoint_extra: None,
        cancellation: None,
        dataset_formats: &registry,
        models: &models,
        run_rng_root: RngRoot::new(Some(RNG_SEED)),
        tokenizer: &tokenizer,
        rankings: false,
        endpoint_descriptor: ChatEndpoint.descriptor(),
        trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
        media_resolver: None,
        media_generator_factory: Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        prompt_budget: Default::default(),
        trace_window: Default::default(),
        fixed_schedule_phase: None,
        profiling_request_cap: None,
        load_timing: None,
    };
    let resolver = BuiltinRunnerDatasetInputAdapterResolver::new();
    let run = benchmark_run();
    let overrides = PreparedSourceOverrides::default();

    let mut receipts = Vec::new();
    for arm in fixtures.arms() {
        let receipt = measure(
            &runtime, &resolver, &context, &run, &overrides, &arm, iterations,
        );
        receipts.push(receipt);
    }
    assert_receipts(&receipts);
}

/// What one arm loaded and what its probe-enabled pass allocated.
struct Receipt {
    label: &'static str,
    content: (u64, usize, usize),
    allocation: counting_allocator::AllocationSample,
}

/// Cross-arm invariants: identical content everywhere, and a preparation step
/// that allocates nothing on top of the load it feeds.
fn assert_receipts(receipts: &[Receipt]) {
    let [first, rest @ ..] = receipts else {
        panic!("at least one arm must run");
    };
    for receipt in rest {
        assert_eq!(
            receipt.content, first.content,
            "{} loaded different content from {}; every arm carries the same rows",
            receipt.label, first.label
        );
    }
    for (load, prep_load) in [
        ("inline_records_load", "inline_records_prep_load"),
        ("path_backed_load", "path_backed_prep_load"),
    ] {
        let load = receipt_for(receipts, load);
        let prep_load = receipt_for(receipts, prep_load);
        assert_eq!(
            prep_load.allocation, load.allocation,
            "{} allocated differently from {}; with no landed override the preparation \
             step must borrow the authored source, not copy it",
            prep_load.label, load.label
        );
    }
}

fn receipt_for<'r>(receipts: &'r [Receipt], label: &str) -> &'r Receipt {
    receipts
        .iter()
        .find(|receipt| receipt.label == label)
        .unwrap_or_else(|| panic!("no receipt for arm {label}"))
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

/// The production registry: every built-in format declaration linked into this
/// executable, applied in the same stable order production applies them.
fn builtin_registry() -> LoaderRegistry {
    aiperf_workloads::dataset::link();
    LoaderRegistry::with_builtin_formats().expect("built-in dataset formats register")
}

/// The authored sources for one row set: inline `records` and a JSONL file.
struct Fixtures {
    inline: Box<RawValue>,
    path: Box<RawValue>,
    rows: usize,
    inline_bytes: u64,
    path_bytes: u64,
}

impl Fixtures {
    fn new(directory: &Path, rows: usize) -> Self {
        let authored: Vec<String> = (0..rows)
            .map(|index| {
                serde_json::json!({
                    "session_id": format!("session-{}", index / 10),
                    "text": filler(index),
                    "output_length": 64 + (index % 32),
                    "timestamp": index as f64 * 1.5,
                })
                .to_string()
            })
            .collect();
        let inline_text = format!(
            "{{\"type\":\"file\",\"format\":\"single_turn\",\"records\":[{}]}}",
            authored.join(",")
        );
        let path = directory.join("rows.jsonl");
        let mut jsonl = String::new();
        for row in &authored {
            jsonl.push_str(row);
            jsonl.push('\n');
        }
        std::fs::write(&path, &jsonl).expect("fixture file");
        let path_text = serde_json::json!({
            "type": "file",
            "format": "single_turn",
            "path": path,
        })
        .to_string();
        Self {
            inline_bytes: inline_text.len() as u64,
            path_bytes: jsonl.len() as u64,
            inline: RawValue::from_string(inline_text).expect("inline source is valid JSON"),
            path: RawValue::from_string(path_text).expect("path source is valid JSON"),
            rows,
        }
    }

    fn arms(&self) -> Vec<Arm<'_>> {
        vec![
            Arm {
                label: "inline_records_load",
                source: &self.inline,
                source_bytes: self.inline_bytes,
                prepare: false,
                rows: self.rows,
            },
            Arm {
                label: "inline_records_prep_load",
                source: &self.inline,
                source_bytes: self.inline_bytes,
                prepare: true,
                rows: self.rows,
            },
            Arm {
                label: "path_backed_load",
                source: &self.path,
                source_bytes: self.path_bytes,
                prepare: false,
                rows: self.rows,
            },
            Arm {
                label: "path_backed_prep_load",
                source: &self.path,
                source_bytes: self.path_bytes,
                prepare: true,
                rows: self.rows,
            },
        ]
    }
}

struct Arm<'a> {
    label: &'static str,
    source: &'a RawValue,
    source_bytes: u64,
    prepare: bool,
    rows: usize,
}

/// One complete production load for this arm.
fn load(
    runtime: &tokio::runtime::Runtime,
    resolver: &BuiltinRunnerDatasetInputAdapterResolver,
    context: &DatasetInputContext<'_>,
    run: &BenchmarkRun,
    overrides: &PreparedSourceOverrides,
    arm: &Arm<'_>,
) -> PreparedDatasetInput {
    // Both the owned (`Box<RawValue>`) and borrowed (`Cow<RawValue>`) return
    // shapes of `dataset_input_for_preparation` coerce to `&RawValue` here, so
    // one benchmark source builds against both legs.
    let prepared = if arm.prepare {
        Some(
            dataset_input_for_preparation(overrides, run, arm.source)
                .expect("preparation source resolves"),
        )
    } else {
        None
    };
    let source: &RawValue = prepared.as_deref().unwrap_or(arm.source);
    runtime
        .block_on(resolver.load(source, context))
        .unwrap_or_else(|error| panic!("{} load failed: {error}", arm.label))
}

fn measure(
    runtime: &tokio::runtime::Runtime,
    resolver: &BuiltinRunnerDatasetInputAdapterResolver,
    context: &DatasetInputContext<'_>,
    run: &BenchmarkRun,
    overrides: &PreparedSourceOverrides,
    arm: &Arm<'_>,
    iterations: usize,
) -> Receipt {
    let mut expected: Option<(u64, usize, usize)> = None;
    for _ in 0..WARMUP_PASSES {
        let prepared = load(runtime, resolver, context, run, overrides, arm);
        let observed = observed(&prepared.dataset);
        assert!(
            observed.1 > 0,
            "{} produced no conversations; the fixture did not traverse the load",
            arm.label
        );
        match expected {
            None => expected = Some(observed),
            Some(expected) => assert_eq!(
                observed, expected,
                "{} loaded content drifted between warmup passes",
                arm.label
            ),
        }
    }
    let (expected_checksum, expected_conversations, expected_segments) =
        expected.expect("warmup established an expectation");

    let mut nanoseconds = Vec::with_capacity(iterations);
    for iteration in 0..iterations {
        let started = Instant::now();
        let prepared = load(runtime, resolver, context, run, overrides, arm);
        nanoseconds.push(started.elapsed().as_nanos());
        let observed = observed(&prepared.dataset);
        assert_eq!(
            observed,
            (expected_checksum, expected_conversations, expected_segments),
            "{} loaded content drifted on iteration {iteration}",
            arm.label
        );
    }

    // Allocation receipt in a separate probe-enabled pass: the probe's shared
    // counter updates must never be inside a timed interval.
    let probe = counting_allocator::AllocationProbe::start();
    let prepared = load(runtime, resolver, context, run, overrides, arm);
    let allocation = probe.finish();
    assert_eq!(
        observed(&prepared.dataset),
        (expected_checksum, expected_conversations, expected_segments),
        "{} loaded different content under the allocation probe",
        arm.label
    );

    let stats = Stats::new(&nanoseconds);
    println!(
        "{{\"arm\":\"{}\",\"iterations\":{iterations},\"rows\":{},\"source_bytes\":{},\
         \"median_ns\":{:.1},\"mean_ns\":{:.1},\"ci95_low_ns\":{:.1},\"ci95_high_ns\":{:.1},\
         \"stddev_ns\":{:.1},\"allocation_count\":{},\"allocated_bytes\":{},\
         \"conversations\":{expected_conversations},\"segments\":{expected_segments},\
         \"checksum\":{expected_checksum}}}",
        arm.label,
        arm.rows,
        arm.source_bytes,
        stats.median,
        stats.mean,
        stats.ci_low,
        stats.ci_high,
        stats.stddev,
        allocation.allocation_count,
        allocation.allocated_bytes,
    );
    Receipt {
        label: arm.label,
        content: (expected_checksum, expected_conversations, expected_segments),
        allocation,
    }
}

/// Median, mean and normal-approximation 95% confidence interval.
struct Stats {
    /// The middle sample, or the mean of the two middle samples for an even
    /// count.
    median: f64,
    mean: f64,
    stddev: f64,
    ci_low: f64,
    ci_high: f64,
}

impl Stats {
    fn new(samples: &[u128]) -> Self {
        assert!(!samples.is_empty(), "at least one sample is required");
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let middle = sorted.len() / 2;
        let median = if sorted.len().is_multiple_of(2) {
            (sorted[middle - 1] as f64 + sorted[middle] as f64) / 2.0
        } else {
            sorted[middle] as f64
        };
        let count = samples.len() as f64;
        let mean = samples.iter().map(|value| *value as f64).sum::<f64>() / count;
        let variance = if samples.len() > 1 {
            samples
                .iter()
                .map(|value| {
                    let delta = *value as f64 - mean;
                    delta * delta
                })
                .sum::<f64>()
                / (count - 1.0)
        } else {
            0.0
        };
        let stddev = variance.sqrt();
        let half_width = 1.96 * stddev / count.sqrt();
        Self {
            median,
            mean,
            stddev,
            ci_low: mean - half_width,
            ci_high: mean + half_width,
        }
    }
}

/// Stable fold over the loaded dataset: conversation/turn structure and every
/// retained segment (kind, exact bytes).
fn observed(dataset: &Dataset) -> (u64, usize, usize) {
    let mut fold = Fold::default();
    fold.u64(dataset.conversations().len() as u64);
    for conversation in dataset.conversations() {
        fold.bytes(conversation.session_id.as_str().as_bytes());
        fold.u64(conversation.turns.len() as u64);
        for turn in &conversation.turns {
            fold.option_str(turn.role.as_deref());
            fold.u64(turn.content.len() as u64);
            for group in &turn.content {
                fold.u64(group.handles.len() as u64);
                for handle in &group.handles {
                    fold.u64(handle.raw());
                }
            }
        }
    }
    let store = dataset.segments();
    fold.u64(store.len() as u64);
    for handle in store.handles() {
        fold.u64(handle.raw());
        let node = store.node(handle).expect("frozen store handle resolves");
        fold.bytes(node.kind_name().as_bytes());
        if let Some(view) = node.bytes {
            fold.bytes(store.bytes(view).expect("frozen segment bytes resolve"));
        }
    }
    (
        fold.0,
        dataset.conversations().len(),
        dataset.segments().len(),
    )
}

/// FNV-1a folding in 8-byte words.
struct Fold(u64);

impl Default for Fold {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fold {
    fn bytes(&mut self, bytes: &[u8]) {
        let mut hash = self.0;
        let (words, remainder) = bytes.as_chunks::<8>();
        for word in words {
            let word = u64::from_le_bytes(*word);
            hash = (hash ^ word).wrapping_mul(0x100_0000_01b3);
        }
        for &byte in remainder {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
        hash = (hash ^ bytes.len() as u64).wrapping_mul(0x100_0000_01b3);
        self.0 = hash;
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn option_str(&mut self, value: Option<&str>) {
        match value {
            Some(value) => {
                self.u64(1);
                self.bytes(value.as_bytes());
            }
            None => self.u64(0),
        }
    }
}

fn filler(index: usize) -> String {
    let mut text = format!("row {index:04} ");
    while text.len() < PROMPT_BYTES {
        text.push_str(
            "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor ",
        );
    }
    text
}

fn benchmark_run() -> BenchmarkRun {
    BenchmarkRun {
        benchmark_id: "inline-records-bench".to_owned(),
        artifact_dir: PathBuf::from("/tmp/aiperf-inline-records-bench"),
        cfg: Default::default(),
        cli_command: None,
        label: String::new(),
        random_seed: Some(RNG_SEED),
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    }
}
