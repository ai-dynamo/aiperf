// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Baseten trace load-speed calibration.
//!
//! Measures the exact public entry point from a Parquet trace file to loaded
//! rows: `LoaderRegistry::build_dataset` (the `aiperf-workloads` loader registry),
//! which runs `BasetenTraceDatasetLoader::load`
//! (the `baseten` dataset module) and then
//! `BasetenTraceComposer::compose`
//! (in the same `baseten` module) -- the same call the
//! engine's `build_file_dataset` makes for a `baseten_trace` dataset.
//!
//! The fixture is generated into a temporary directory at startup (nothing
//! large is committed): a representative capture of 20 sessions x 20 turns
//! with ~1.5 KB literal prompts, per-row duration/cache columns, 32 KV hash
//! ids per turn and a 16-token block size.
//!
//! Primary instrument: allocation counts from a counting global allocator --
//! deterministic integers, so an interleaved before/after comparison is
//! airtight. Wall-clock nanoseconds are reported as a secondary signal only.
//!
//! # Allocation scope
//!
//! The measured region is `build_dataset`, which runs the composer. The
//! composer counts corpus pieces on the rayon pool
//! (the `compose` loader module, `par_iter`), so the receipt is
//! taken in the **process-global** allocation scope. A thread-local interval on
//! the measuring thread would see only that thread's share and report it as the
//! whole load — a wrong number, which is worse than none. `--self-test`
//! measures both scopes on the same span and prints the difference, so the
//! blind spot is demonstrated rather than asserted.
//!
//! Elapsed time and allocation counts are taken in **separate passes**. An
//! active process-global interval updates two shared counters per allocation
//! and those serialize across every worker, so timing inside the interval would
//! report contention rather than work. The elapsed pass runs with no probe
//! active; the allocation pass repeats the same build inside the interval and
//! its wall-clock is not reported.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench dataset_baseten_load_speed
//! ```
//!
//! Prints exactly one JSON line:
//!
//! ```text
//! {"format":"baseten_trace","iterations":N,"allocation_count":..,"allocated_bytes":..,
//!  "allocs_per_row":..,"nanoseconds":..,"ns_per_row":..,"checksum":..}
//! ```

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

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe as ProcessGlobalProbe;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::SegmentStore;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::baseten::{BasetenTraceComposer, BasetenTraceDatasetLoader};
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
use arrow::array::{ArrayRef, Float64Array, Int64Array, ListArray, StringArray};
use arrow::datatypes::{DataType, Field, Int64Type, Schema};
use parquet::arrow::ArrowWriter;

// The counting global allocator is POSIX-only; on Windows the probe reports
// zero counts.
#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Sessions in the generated fixture.
const SESSIONS: usize = 20;
/// Turns per generated session.
const TURNS_PER_SESSION: usize = 20;
/// Loaded rows in the generated fixture.
const ROWS: usize = SESSIONS * TURNS_PER_SESSION;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: u32 = 20;
/// Warmup passes, so the tokenizer's regex caches and the allocator arena are warm.
const WARMUP_PASSES: u32 = 3;
/// Fixed seed for the dataset RNG root (the fixture does not sample sessions).
const RNG_SEED: u64 = 20261104;

fn main() {
    let self_test = std::env::args()
        .skip(1)
        .any(|argument| argument == "--self-test");
    for argument in std::env::args().skip(1) {
        assert!(
            argument == "--bench" || argument == "--self-test",
            "unknown calibration argument"
        );
    }
    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let path = write_fixture(directory.path());
    let tokenizer = TiktokenTokenizer::builtin();
    let (load_config, compose_config, registry) = configuration(&path);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");

    if self_test {
        run_self_test(
            &runtime,
            &registry,
            &load_config,
            &compose_config,
            &tokenizer,
        );
        return;
    }

    // Warmup outside the measured interval: proves the fixture settles the
    // counters the report reads, and keeps first-touch page faults and the
    // tokenizer's lazily built regex tables out of the measurement.
    let mut expected_checksum = 0_u64;
    let mut expected_turns = 0_usize;
    for pass in 0..WARMUP_PASSES {
        let dataset = build(
            &runtime,
            &registry,
            &load_config,
            &compose_config,
            &tokenizer,
        );
        let turns = total_turns(&dataset);
        let checksum = checksum(&dataset);
        assert_eq!(
            turns, ROWS,
            "warmup pass {pass} composed {turns} turns, expected {ROWS}"
        );
        if pass == 0 {
            expected_checksum = checksum;
        } else {
            assert_eq!(
                checksum, expected_checksum,
                "loaded content drifted between warmup passes"
            );
        }
        expected_turns = turns;
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u128;

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    for iteration in 0..iterations {
        let started = std::time::Instant::now();
        let dataset = build(
            &runtime,
            &registry,
            &load_config,
            &compose_config,
            &tokenizer,
        );
        nanoseconds += started.elapsed().as_nanos();
        // The checksum walk allocates; it runs with no probe active.
        assert_eq!(
            checksum(&dataset),
            expected_checksum,
            "loaded content drifted on iteration {iteration}"
        );
        drop(dataset);
    }

    // Allocation pass: the same build again, counted process-wide. Its
    // wall-clock is not reported.
    for iteration in 0..iterations {
        let probe = ProcessGlobalProbe::start();
        let dataset = build(
            &runtime,
            &registry,
            &load_config,
            &compose_config,
            &tokenizer,
        );
        let sample = probe.finish();
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;
        // The checksum walk allocates; it runs after the probe interval closes.
        assert_eq!(
            checksum(&dataset),
            expected_checksum,
            "loaded content drifted on iteration {iteration}"
        );
        drop(dataset);
    }
    let rows = u64::try_from(expected_turns).expect("row count fits in u64");
    let measured_rows = rows * u64::from(iterations);
    let allocs_per_row = allocation_count as f64 / measured_rows as f64;
    let ns_per_row = nanoseconds as f64 / measured_rows as f64;
    println!(
        "{{\"format\":\"baseten_trace\",\"iterations\":{iterations},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"allocs_per_row\":{allocs_per_row:.3},\"nanoseconds\":{nanoseconds},\
         \"ns_per_row\":{ns_per_row:.1},\"checksum\":{expected_checksum}}}"
    );
}

/// Instrument self-test: the five checks a receipt depends on.
///
/// The fourth check is the falsifiable one. The composer counts corpus pieces
/// on the rayon pool, so a thread-local interval on the measuring thread sees
/// only the share of the work that thread performs — in the worst case nothing
/// — while the process-global interval sees every worker's allocations. Both
/// are measured on the same span here, so the blind spot is demonstrated rather
/// than asserted.
fn run_self_test(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    load_config: &LoadConfig,
    compose_config: &ComposeConfig,
    tokenizer: &TiktokenTokenizer,
) {
    const REPEATS: usize = 5;
    const OVERHEAD_ITERATIONS: usize = 5;

    let build_once = || build(runtime, registry, load_config, compose_config, tokenizer);

    for _ in 0..WARMUP_PASSES {
        std::hint::black_box(build_once());
    }

    // Checks 1 and 2: nonzero on an allocating fan-out, and stable across
    // repeats.
    let mut process_counts = Vec::with_capacity(REPEATS);
    let mut process_bytes = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let probe = ProcessGlobalProbe::start();
        std::hint::black_box(build_once());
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
    std::hint::black_box(build_once());
    let thread_local = probe.finish();
    let probe = ProcessGlobalProbe::start();
    std::hint::black_box(build_once());
    let process_global = probe.finish();

    // Check 5: overhead. Both legs build the same fixture; only the interval
    // differs. The uncounted leg still pays the installed allocator's gate, so
    // the difference is the counter cost a receipt must not fuse into a timed
    // region.
    let started = std::time::Instant::now();
    for _ in 0..OVERHEAD_ITERATIONS {
        std::hint::black_box(build_once());
    }
    let uncounted = started.elapsed();
    let probe = ProcessGlobalProbe::start();
    let started = std::time::Instant::now();
    for _ in 0..OVERHEAD_ITERATIONS {
        std::hint::black_box(build_once());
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
    sorted.sort_unstable();
    let per_build = sorted[sorted.len() / 2];
    let uncounted_per_allocation = if per_build == 0 {
        0.0
    } else {
        uncounted.as_nanos() as f64 / (per_build as f64 * OVERHEAD_ITERATIONS as f64)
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
        serde_json::json!({
            "kind": "baseten_alloc_self_test",
            "repeats": REPEATS,
            "host_parallelism": std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1),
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

/// One `baseten_trace` registry configured exactly as the engine configures it:
/// automatic session grouping (no pre-resolved group keys), default replay
/// options, and the builtin model/tokenizer pair.
fn configuration(path: &Path) -> (LoadConfig, ComposeConfig, LoaderRegistry) {
    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            Arc::new(BasetenTraceDatasetLoader),
            Arc::new(BasetenTraceComposer),
        ))
        .expect("register baseten_trace");
    let load_config = LoadConfig::new(DatasetSource::Path(path.to_path_buf()));
    let compose_config = ComposeConfig::new("model", RngRoot::new(Some(RNG_SEED)));
    (load_config, compose_config, registry)
}

fn build(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    load_config: &LoadConfig,
    compose_config: &ComposeConfig,
    tokenizer: &TiktokenTokenizer,
) -> Dataset {
    runtime
        .block_on(registry.build_dataset(
            Some("baseten_trace"),
            load_config,
            compose_config,
            tokenizer,
        ))
        .expect("build baseten dataset")
}

fn total_turns(dataset: &Dataset) -> usize {
    dataset
        .conversations()
        .iter()
        .map(|conversation| conversation.turns.len())
        .sum()
}

/// Stable fold over everything the load path produced: conversation ids and
/// context modes, per-turn timing/token/outcome fields, and the exact stored
/// bytes behind every content and extra-body handle.
fn checksum(dataset: &Dataset) -> u64 {
    let store: &dyn SegmentStore = dataset.segments().as_ref();
    let mut fold = Fold::default();
    fold.u64(dataset.conversations().len() as u64);
    for conversation in dataset.conversations() {
        fold.bytes(conversation.session_id.as_str().as_bytes());
        // Mode is a fieldless enum; its debug name is a stable one-token label.
        let context_mode = format!("{:?}", conversation.context_mode);
        fold.bytes(context_mode.as_bytes());
        fold.u64(conversation.turns.len() as u64);
        for turn in &conversation.turns {
            fold.option_str(turn.role.as_deref());
            fold.option_str(turn.model.as_ref().map(|model| model.as_str()));
            fold.u64(u64::from(turn.max_tokens.unwrap_or(u32::MAX)));
            fold.u64(u64::from(turn.streaming.unwrap_or(false)));
            fold.u64(turn.input_tokens.unwrap_or(u64::MAX));
            fold.option_f64(turn.timestamp_ms);
            fold.option_f64(turn.delay_ms);
            match turn.recorded_outcome {
                Some(outcome) => {
                    fold.u64(1);
                    fold.option_f64(outcome.duration_e2e_ms);
                    fold.option_f64(outcome.duration_ttft_ms);
                    fold.u64(outcome.cached_tokens_reference.unwrap_or(u64::MAX));
                }
                None => fold.u64(0),
            }
            fold.u64(turn.content.len() as u64);
            for group in &turn.content {
                fold.bytes(format!("{:?}", group.kind).as_bytes());
                fold.bytes(group.name.as_bytes());
                fold.u64(group.handles.len() as u64);
                for handle in &group.handles {
                    fold.handle(store, *handle);
                }
            }
            match turn.extra_body {
                Some(handle) => {
                    fold.u64(1);
                    fold.handle(store, handle);
                }
                None => fold.u64(0),
            }
        }
    }
    fold.u64(store.len() as u64);
    fold.0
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

    fn option_f64(&mut self, value: Option<f64>) {
        match value {
            Some(value) => {
                self.u64(1);
                self.u64(value.to_bits());
            }
            None => self.u64(0),
        }
    }

    /// Fold one content handle: its identity plus the exact stored metadata and
    /// bytes, so the fold covers prompt text and request-body JSON, not just the
    /// handle numbering.
    fn handle(
        &mut self,
        store: &dyn SegmentStore,
        handle: aiperf_core::model::exchange::endpoint::Handle,
    ) {
        self.u64(u64::from(handle.layer()));
        self.u64(u64::from(handle.local()));
        let Some(node) = store.node(handle) else {
            self.u64(u64::MAX);
            return;
        };
        self.bytes(node.kind_name().as_bytes());
        self.option_str(node.role());
        self.u64(node.token_count().unwrap_or(0) as u64);
        match node.bytes {
            Some(view) => match store.bytes(view) {
                Ok(bytes) => {
                    self.u64(1);
                    self.bytes(bytes);
                }
                Err(_) => self.u64(u64::MAX - 1),
            },
            None => self.u64(u64::MAX),
        }
    }
}

/// Deterministic fixture row.
struct FixtureRow {
    timestamp_start_unix_ms: i64,
    prompt: String,
    input_tokens: i64,
    output_tokens: i64,
    provided_session_id: String,
    duration_e2e_ms: f64,
    duration_ttft_ms: f64,
    cached_tokens_reference: i64,
    total_hashes: Vec<i64>,
    block_size: i64,
}

/// Write a representative Baseten capture to `directory` and return its path.
///
/// Rows interleave sessions in timestamp order, the way a real capture does,
/// with unique literal prompts so the segment store cannot deduplicate them.
fn write_fixture(directory: &Path) -> PathBuf {
    let rows = fixture_rows();
    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_start_unix_ms", DataType::Int64, false),
        Field::new("prompt", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("provided_session_id", DataType::Utf8, false),
        Field::new("poor_man_session_id", DataType::Utf8, true),
        Field::new("duration_e2e_ms", DataType::Float64, true),
        Field::new("duration_ttft_ms", DataType::Float64, true),
        Field::new("cached_tokens_reference", DataType::Int64, true),
        Field::new(
            "total_hashes",
            DataType::new_list(DataType::Int64, true),
            true,
        ),
        Field::new("block_size", DataType::Int64, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|row| row.timestamp_start_unix_ms),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|row| row.prompt.as_str()),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|row| row.input_tokens),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|row| row.output_tokens),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|row| row.provided_session_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|row| row.provided_session_id.as_str()),
        )),
        Arc::new(Float64Array::from_iter_values(
            rows.iter().map(|row| row.duration_e2e_ms),
        )),
        Arc::new(Float64Array::from_iter_values(
            rows.iter().map(|row| row.duration_ttft_ms),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|row| row.cached_tokens_reference),
        )),
        Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            rows.iter()
                .map(|row| Some(row.total_hashes.iter().copied().map(Some))),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|row| row.block_size),
        )),
    ];
    let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), columns)
        .expect("fixture record batch");
    let path = directory.join("baseten-trace.parquet");
    let file = std::fs::File::create(&path).expect("create fixture file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
    writer.write(&batch).expect("write fixture batch");
    writer.close().expect("close parquet writer");
    path
}

fn fixture_rows() -> Vec<FixtureRow> {
    let mut rows = Vec::with_capacity(ROWS);
    for turn in 0..TURNS_PER_SESSION {
        for session in 0..SESSIONS {
            let ordinal = turn * SESSIONS + session;
            rows.push(FixtureRow {
                timestamp_start_unix_ms: 1_700_000_000_000
                    + (turn as i64) * 1_000
                    + (session as i64) * 7,
                prompt: fixture_prompt(session, turn),
                input_tokens: 320 + (ordinal as i64 % 311),
                output_tokens: 40 + (ordinal as i64 % 57),
                provided_session_id: format!("sess-{session:04}"),
                duration_e2e_ms: 420.0 + f64::from((ordinal % 43) as u32),
                duration_ttft_ms: 61.0 + f64::from((ordinal % 17) as u32),
                cached_tokens_reference: 256 + (ordinal as i64 % 97),
                total_hashes: (0..32_i64)
                    .map(|index| ((ordinal as i64) * 37 + index * 11) % 9_973)
                    .collect(),
                block_size: 16,
            });
        }
    }
    rows
}

/// A unique ~1.4 KB literal prompt, the realistic Baseten replay payload size.
fn fixture_prompt(session: usize, turn: usize) -> String {
    const WORDS: [&str; 16] = [
        "summarize",
        "the",
        "following",
        "customer",
        "transcript",
        "and",
        "list",
        "every",
        "action",
        "item",
        "with",
        "its",
        "owner",
        "deadline",
        "priority",
        "context",
    ];
    let mut prompt = format!(
        "Session {session} turn {turn}: you are a support operations assistant replaying a \
         recorded production conversation. "
    );
    let mut index = 0_usize;
    while prompt.len() < 1_400 {
        prompt.push_str(WORDS[index % WORDS.len()]);
        prompt.push(' ');
        index += 1;
    }
    prompt.push_str(&format!("ref={session}/{turn}/{index}"));
    prompt
}
