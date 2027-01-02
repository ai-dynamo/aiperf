// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI-boundary dataset-load receipt: what a user pays from `aiperf profile`
//! argv to a ready runtime dataset, broken into the phases that actually run.
//!
//! The library-level receipt (`end_to_end_dataset` in the workloads benches)
//! starts at `build_file_dataset_with_format`. A user does not: `aiperf profile`
//! resolves Config v2, prepares the canonical plan, serializes a `RunRequestV2`,
//! and only then does the `--execute-v2` child compose its registry and build
//! the dataset. This benchmark measures that whole in-process path, one phase
//! at a time, so a win (or a null) inside the dataset builder can be read
//! against the cost the user actually experiences.
//!
//! Phases, in execution order:
//!
//! ```text
//! config_resolve      profile::bench_support::compile   (parent: argv -> plan)
//! plan_prepare        profile::bench_support::prepare   (parent: plan -> RunRequestV2)
//! request_roundtrip   encode + decode_run_request_v2    (parent write / child read)
//! application_compose Application::new                  (child: registry composition)
//! static_validate     validate_run_static               (child: admission)
//! dataset_build       materialize_prepared_input        (child: tokenizer + dataset)
//! ```
//!
//! The interval deliberately stops at the ready runtime dataset. Execution
//! (transports, request loop, metrics) is not measured.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf --bench cli_dataset_load --features bench-support
//! ```
//!
//! One JSON line is printed:
//!
//! ```text
//! {"arm":"single_turn","iterations":N,"total_nanoseconds":..,
//!  "phases":{"config_resolve":{"nanoseconds":..,"allocation_count":..,
//!  "allocated_bytes":..}, ...},"checksum":..}
//! ```
//!
//! `AIPERF_BENCH_ITERATIONS` overrides the positive iteration count (default 15).
//! By default the `single_turn` arm loads a generated JSONL file. Setting
//! `AIPERF_BENCH_INLINE_BYTES` selects `inline_records` instead, with an
//! approximate total literal prompt size in decimal bytes (e.g. `1048576`,
//! not `1MiB`). Both variables reject invalid or non-Unicode values rather
//! than silently selecting defaults. The emitted `arm` identifies the fixture.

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

use aiperf_core::protocol::runner_v2::{RunRequestV2, decode_run_request_v2};
use aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver;
use aiperf_core::segment_store::segment::ContentMetadata;
use aiperf_engine::phase::execute::plan::NativeStaticAccuracyPlan;
use aiperf_engine::phase::precache::{
    RuntimePreparedInputSnapshot, UnreachableStaticAccuracyEvaluatorFactory,
};
use aiperf_engine::runtime::application::Application;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver;
use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;
use aiperf_workloads::plan::CanonicalDatasetPlan;
use aiperf_workloads::static_validation::RunRole;
use serde_json::json;

type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Process-global counting allocator for the measured interval.
#[global_allocator]
static ALLOCATOR: counting_allocator::CountingAllocator = counting_allocator::CountingAllocator;

/// Rows in the row-oriented fixture. Matches the library-level receipt's
/// default arm so the two measurements describe the same corpus.
const ROWS: usize = 300;
/// Approximate literal prompt size per record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: u32 = 15;
/// Warmup passes, so first-touch page faults and lazily built tables are warm.
const WARMUP_PASSES: u32 = 3;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown cli_dataset_load argument");
    }
    let iterations = match std::env::var("AIPERF_BENCH_ITERATIONS") {
        Ok(value) => value
            .parse::<u32>()
            .expect("AIPERF_BENCH_ITERATIONS must be a positive decimal u32"),
        Err(std::env::VarError::NotPresent) => DEFAULT_ITERATIONS,
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("AIPERF_BENCH_ITERATIONS must be Unicode")
        }
    };
    assert!(iterations > 0, "iteration count must be positive");

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let artifact_directory = directory.path().join("artifacts");
    // `AIPERF_BENCH_INLINE_BYTES` selects an inline-records config instead of
    // the file fixture. Inline records live inside the encoded request, so the
    // decode/validation path pays for the whole dataset text there.
    let (argv, rows, arm) = match std::env::var("AIPERF_BENCH_INLINE_BYTES") {
        Ok(value) => {
            let bytes = value
                .parse::<usize>()
                .expect("AIPERF_BENCH_INLINE_BYTES must be a decimal byte count fitting usize");
            let (config, records) = write_inline_config(directory.path(), bytes);
            (
                inline_argv(&config, &artifact_directory),
                records,
                "inline_records",
            )
        }
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("AIPERF_BENCH_INLINE_BYTES must be Unicode")
        }
        Err(std::env::VarError::NotPresent) => {
            let fixture = write_jsonl(directory.path(), "single_turn.jsonl", &single_turn_rows());
            (
                profile_argv(&fixture, &artifact_directory),
                ROWS,
                "single_turn",
            )
        }
    };

    // The first pass is the cold one: it pays the parent's one-time registry
    // composition, dynamic-loader page faults, lazily built tables, and the
    // tokenizer's one-time setup. A real `aiperf profile` invocation pays all
    // of that exactly once, so it is reported separately rather than hidden in
    // the warm medians.
    counting_allocator::start();
    let cold = run_once(&argv);
    let expected_checksum = cold.checksum;
    for _ in 0..WARMUP_PASSES {
        let pass = run_once(&argv);
        assert_eq!(
            pass.checksum, expected_checksum,
            "loaded content drifted between warmup passes"
        );
    }

    let capacity = usize::try_from(iterations).expect("iteration count fits in usize");
    let mut totals = Vec::with_capacity(capacity);
    let mut phases: Vec<Vec<PhaseSample>> = (0..PHASE_NAMES.len())
        .map(|_| Vec::with_capacity(capacity))
        .collect();
    let mut checksums = Vec::with_capacity(capacity);
    for iteration in 0..iterations {
        let pass = run_once(&argv);
        assert_eq!(
            pass.checksum, expected_checksum,
            "loaded content drifted on iteration {iteration}"
        );
        totals.push(pass.total_nanoseconds);
        checksums.push(pass.checksum);
        for (index, sample) in pass.phases.into_iter().enumerate() {
            phases[index].push(sample);
        }
    }

    let phase_json: Vec<String> = PHASE_NAMES
        .iter()
        .zip(phases.iter_mut())
        .map(|(name, samples)| {
            let nanoseconds =
                median_u128(&mut samples.iter().map(|s| s.nanoseconds).collect::<Vec<_>>());
            let allocation_count = median_u64(
                &mut samples
                    .iter()
                    .map(|s| s.allocation_count)
                    .collect::<Vec<_>>(),
            );
            let allocated_bytes = median_u64(
                &mut samples
                    .iter()
                    .map(|s| s.allocated_bytes)
                    .collect::<Vec<_>>(),
            );
            format!(
                "\"{name}\":{{\"nanoseconds\":{nanoseconds},\
                 \"allocation_count\":{allocation_count},\
                 \"allocated_bytes\":{allocated_bytes}}}"
            )
        })
        .collect();
    let cold_phase_json: Vec<String> = PHASE_NAMES
        .iter()
        .zip(cold.phases.iter())
        .map(|(name, sample)| {
            format!(
                "\"{name}\":{{\"nanoseconds\":{},\
                 \"allocation_count\":{},\"allocated_bytes\":{}}}",
                sample.nanoseconds, sample.allocation_count, sample.allocated_bytes
            )
        })
        .collect();
    println!(
        "{{\"arm\":\"{arm}\",\"iterations\":{iterations},\
         \"total_nanoseconds\":{},\"phases\":{{{}}},\
         \"cold_total_nanoseconds\":{},\"cold_phases\":{{{}}},\
         \"rows\":{rows},\"checksum\":{expected_checksum}}}",
        median_u128(&mut totals),
        phase_json.join(","),
        cold.total_nanoseconds,
        cold_phase_json.join(","),
    );
}

/// Phase names, in execution order.
const PHASE_NAMES: [&str; 6] = [
    "config_resolve",
    "plan_prepare",
    "request_roundtrip",
    "application_compose",
    "static_validate",
    "dataset_build",
];

/// One phase's elapsed time and allocation delta.
struct PhaseSample {
    nanoseconds: u128,
    allocation_count: u64,
    allocated_bytes: u64,
}

/// One complete pass through the measured interval.
struct Pass {
    total_nanoseconds: u128,
    phases: Vec<PhaseSample>,
    checksum: u64,
}

/// Run the whole CLI-boundary interval once, timing each phase.
fn run_once(argv: &[String]) -> Pass {
    let total_started = Instant::now();
    let mut phases = Vec::with_capacity(PHASE_NAMES.len());

    let before = counting_allocator::read();
    let started = Instant::now();
    let plan = aiperf::profile::bench_support::compile(argv).expect("compile profile");
    let elapsed = started.elapsed().as_nanos();
    phases.push(sample(before, elapsed));

    let before = counting_allocator::read();
    let started = Instant::now();
    let request = aiperf::profile::bench_support::prepare(plan).expect("prepare plan");
    let elapsed = started.elapsed().as_nanos();
    phases.push(sample(before, elapsed));

    let before = counting_allocator::read();
    let started = Instant::now();
    let encoded = serde_json::to_vec(&request).expect("encode request");
    let decoded: RunRequestV2 = decode_run_request_v2(&encoded).expect("decode request");
    let elapsed = started.elapsed().as_nanos();
    phases.push(sample(before, elapsed));

    let before = counting_allocator::read();
    let started = Instant::now();
    let application = compose_application();
    let elapsed = started.elapsed().as_nanos();
    phases.push(sample(before, elapsed));

    let before = counting_allocator::read();
    let started = Instant::now();
    application
        .validate_run_static(&decoded.run, RunRole::InitialPython)
        .expect("static validation");
    let elapsed = started.elapsed().as_nanos();
    phases.push(sample(before, elapsed));

    let before = counting_allocator::read();
    let started = Instant::now();
    let snapshot = application
        .materialize_prepared_input(&decoded.run)
        .expect("materialize prepared input");
    let elapsed = started.elapsed().as_nanos();
    phases.push(sample(before, elapsed));

    // Close the interval before the checksum walk: restoring and hashing the
    // dataset allocates, and that work is instrument overhead, not user cost.
    let total_nanoseconds = total_started.elapsed().as_nanos();
    let checksum = content_checksum(&snapshot.snapshot);

    Pass {
        total_nanoseconds,
        phases,
        checksum,
    }
}

/// Stable fold over the restored runtime dataset's semantic content.
///
/// The prepared-snapshot *bytes* are not a cross-leg identity: the branch may
/// change the segment store's serialized form while the dataset it represents
/// is unchanged. Restoring the snapshot and folding conversations, turns and
/// frozen segments compares what the user actually gets.
fn content_checksum(snapshot: &RuntimePreparedInputSnapshot) -> u64 {
    let plan = snapshot
        .restore(Arc::new(UnreachableStaticAccuracyEvaluatorFactory))
        .expect("restore prepared snapshot");
    let NativeDatasetPlan::PreparedLinear(input) = plan else {
        panic!("expected a prepared linear dataset");
    };
    dataset_checksum(&input.dataset)
}

/// FNV-1a fold over conversation/turn structure and every frozen segment.
fn dataset_checksum(dataset: &Dataset) -> u64 {
    let mut fold = Fold::default();
    fold.u64(dataset.conversations().len() as u64);
    for conversation in dataset.conversations() {
        fold.bytes(conversation.session_id.as_str().as_bytes());
        fold.u64(conversation.turns.len() as u64);
        for turn in &conversation.turns {
            fold.option_str(turn.role.as_deref());
            fold.option_str(turn.model.as_ref().map(|model| model.as_str()));
            fold.option_u64(turn.max_tokens.map(u64::from));
            fold.option_u64(turn.input_tokens);
            fold.u64(turn.tool_tokens);
            fold.option_f64(turn.timestamp_ms);
            fold.option_f64(turn.delay_ms);
            fold.u64(turn.content.len() as u64);
            for group in &turn.content {
                fold.u64(group.handles.len() as u64);
                for handle in &group.handles {
                    fold.u64(handle.raw());
                }
            }
            fold.option_u64(turn.raw_messages.map(|handle| handle.raw()));
            fold.option_u64(turn.tools.map(|handle| handle.raw()));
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
        match node.metadata {
            ContentMetadata::Message { role, token_ids } => {
                fold.bytes(role.as_bytes());
                for token in token_ids {
                    fold.u64(u64::from(*token));
                }
            }
            ContentMetadata::Text { role, token_count } => {
                fold.bytes(role.as_bytes());
                fold.u64(u64::from(token_count));
            }
            ContentMetadata::Raw => {}
            ContentMetadata::TokenIds { token_ids } => {
                for token in token_ids {
                    fold.u64(u64::from(*token));
                }
            }
            ContentMetadata::Media { kind } => {
                fold.bytes(format!("{kind:?}").as_bytes());
            }
            ContentMetadata::TraceHashIds {
                hash_ids,
                block_size,
            } => {
                for hash in hash_ids {
                    fold.u64(*hash as u64);
                }
                fold.u64(block_size as u64);
            }
        }
    }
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

    fn option_u64(&mut self, value: Option<u64>) {
        match value {
            Some(value) => {
                self.u64(1);
                self.u64(value);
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
}

fn sample(before: counting_allocator::AllocationReading, nanoseconds: u128) -> PhaseSample {
    let delta = counting_allocator::delta(before, counting_allocator::read());
    PhaseSample {
        nanoseconds,
        allocation_count: delta.allocation_count,
        allocated_bytes: delta.allocated_bytes,
    }
}

/// Compose the same application the `--execute-v2` child composes.
fn compose_application() -> Application {
    Application::new(
        // `Application::new` requires the image identity form: `blake3:` plus
        // 64 lowercase hex digits.
        "blake3:0000000000000000000000000000000000000000000000000000000000000000",
        &aiperf::host::accuracy_native::NativeAIPerfRegistryFactory,
        aiperf_engine::runtime::execution_factories::native_execution_factories(),
        Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerSidecarInputAdapterResolver::new()),
    )
    .expect("compose stock application")
}

/// The argv a user would author for a single-turn file dataset, minus the
/// leading `profile` token.
fn profile_argv(fixture: &Path, artifact_directory: &Path) -> Vec<String> {
    [
        "--model",
        "openai/gpt-oss-120b",
        "--endpoint-type",
        "chat",
        "--streaming",
        "--tokenizer",
        "cl100k_base",
        "--output-tokens-mean",
        "4",
        "--output-tokens-stddev",
        "0",
        "--input-file",
        fixture.to_str().expect("fixture path is UTF-8"),
        "--custom-dataset-type",
        "single_turn",
        "--num-conversations",
        "30",
        "--concurrency",
        "1",
        "--random-seed",
        "24184",
        "--dry-run",
        "--artifact-dir",
        artifact_directory.to_str().expect("artifact path is UTF-8"),
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

/// The argv a user would author for a Config-v2 document, minus the leading
/// `profile` token.
fn inline_argv(config: &Path, artifact_directory: &Path) -> Vec<String> {
    [
        "--config",
        config.to_str().expect("config path is UTF-8"),
        "--dry-run",
        "--artifact-dir",
        artifact_directory.to_str().expect("artifact path is UTF-8"),
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

/// Write a Config-v2 document whose single-turn dataset carries roughly
/// `target_bytes` of inline records. Returns the path and the record count.
fn write_inline_config(directory: &Path, target_bytes: usize) -> (PathBuf, usize) {
    let records: Vec<serde_json::Value> = (0..target_bytes.div_ceil(PROMPT_BYTES).max(1))
        .map(|index| {
            json!({
                "session_id": format!("session-{}", index / 10),
                "text": filler(index),
                "output_length": 64 + (index % 32),
                "timestamp": index as f64 * 1.5,
            })
        })
        .collect();
    let count = records.len();
    let document = json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": "openai/gpt-oss-120b",
            "endpoint": {
                "url": "http://localhost:8000/v1/chat/completions",
                "type": "chat",
            },
            "dataset": {
                "name": "inline_records",
                "type": "file",
                "format": "single_turn",
                "records": records,
            },
            "phases": {
                "name": "profiling",
                "type": "concurrency",
                "requests": 1,
                "concurrency": 1,
            },
        },
    });
    let path = directory.join("inline-records.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&document).expect("inline config serializes"),
    )
    .expect("inline config file");
    (path, count)
}

fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn median_u128(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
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

fn write_jsonl(directory: &Path, name: &str, rows: &[String]) -> PathBuf {
    let mut bytes = String::new();
    for row in rows {
        bytes.push_str(row);
        bytes.push('\n');
    }
    let path = directory.join(name);
    std::fs::write(&path, bytes).expect("fixture file");
    path
}

fn single_turn_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "session_id": format!("session-{}", index / 10),
                "text": filler(index),
                "output_length": 64 + (index % 32),
                "timestamp": index as f64 * 1.5,
            })
            .to_string()
        })
        .collect()
}
