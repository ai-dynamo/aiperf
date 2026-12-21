// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interleaved whole-load receipt for the loader ids that are not registered
//! public dataset formats: `mooncake_trace`, `bailian_trace`, `inputs_json`,
//! `multi_turn`, `single_turn`, `random_pool`, `sagemaker_data_capture`.
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench dataset_loaders_loaders_ab
//! ```
//!
//! The measured region is the whole production path from source to frozen
//! runtime dataset: `DatasetLoader::load` -> `Composer::compose` ->
//! `apply_common_contexts` -> `LayeredSegmentBuilder::freeze` ->
//! `Dataset::new_with_origin`. That is exactly
//! `LoaderRegistry::build_from_rows` (the `aiperf-workloads` registry),
//! reproduced here because it is private; the run asserts that this pipeline
//! produces the same dataset checksum as the public entry point
//! `LoaderRegistry::build_dataset_with_format` before it measures anything, so
//! the replication cannot silently diverge from production.
//!
//! Two legs run in ONE binary and alternate per iteration:
//!
//! * `baseline` — the two-tree SageMaker loader/composer reference in
//!   `support/baseline_sagemaker.rs`;
//! * `optimized` — the shipped loader and composer.
//!
//! For the six non-SageMaker ids, both legs run the identical
//! shipped composer: their delta is a measured noise control, not a claim.
//!
//! Primary instrument: allocation count and allocated bytes from the shared
//! process-global counting allocator. Wall clock is reported per iteration; the
//! summary is the median over the samples each leg received.
//!
//! ```text
//! {"format":"sagemaker_data_capture","iterations":40,"samples_per_leg":20,
//!  "baseline":{"allocation_count":..,"allocated_bytes":..,"median_nanoseconds":..},
//!  "optimized":{...},"checksum":..}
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
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::segment::ContentMetadata;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::error::Result as DatasetResult;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::{
    ComposeConfig, SessionIdGenerator, apply_common_contexts,
};
use aiperf_workloads::dataset::model::Conversation;
use aiperf_workloads::dataset::runtime_dataset::DatasetOrigin;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// SageMaker reference composer for the same-process A/B.
#[path = "support/baseline_sagemaker.rs"]
mod baseline_sagemaker;

/// Rows in each row-oriented fixture.
const ROWS: usize = 300;
/// Rows in the `sagemaker_data_capture` fixture.
///
/// A capture row carries two base64 bodies, so the same row count is a much
/// larger corpus than the other fixtures; this is the scale at which the
/// per-row decode cost dominates the compose cost.
const SAGEMAKER_ROWS: usize = 2_000;
/// Multi-turn sessions in the generated fixture (three turns each).
const MULTI_TURN_SESSIONS: usize = 100;
/// Shards in each directory fixture.
const SHARDS: usize = 3;
/// Approximate literal prompt size per record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Interleaved iterations; each leg is sampled half of them.
const ITERATIONS: u32 = 40;
/// Untimed warmup passes per leg.
const WARMUP_PASSES: u32 = 2;
/// Fixed composition seed.
const RNG_SEED: u64 = 0x5EED;
/// Hash-block size for the trace fixtures.
const TRACE_BLOCK_SIZE: usize = 16;

/// One fixture arm.
struct Case {
    /// Registered format id.
    format: &'static str,
    /// Fixture source.
    path: PathBuf,
}

/// Which composer a measured leg runs.
#[derive(Clone, Copy)]
enum Leg {
    Baseline,
    Optimized,
}

impl Leg {
    fn label(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Optimized => "optimized",
        }
    }
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown loaders_ab argument");
    }
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let registry = LoaderRegistry::with_core_formats().expect("built-in formats register");
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    for case in cases(directory.path()) {
        measure(&runtime, &registry, &tokenizer, &case);
    }
}

fn cases(directory: &Path) -> Vec<Case> {
    let single_turn = write_jsonl_file(directory, "single_turn.jsonl", &single_turn_rows());
    let multi_turn = write_jsonl_file(directory, "multi_turn.jsonl", &multi_turn_rows());
    let random_pool = write_sharded_jsonl(directory, "random_pool", &random_pool_rows());
    let mooncake = write_jsonl_file(directory, "mooncake_trace.jsonl", &mooncake_rows());
    let bailian = write_jsonl_file(directory, "bailian_trace.jsonl", &bailian_rows());
    let sagemaker = write_sharded_jsonl(directory, "sagemaker_data_capture", &sagemaker_rows());
    let inputs_json = write_file(directory, "inputs.json", inputs_json_document());
    vec![
        Case {
            format: "single_turn",
            path: single_turn,
        },
        Case {
            format: "multi_turn",
            path: multi_turn,
        },
        Case {
            format: "mooncake_trace",
            path: mooncake,
        },
        Case {
            format: "bailian_trace",
            path: bailian,
        },
        Case {
            format: "sagemaker_data_capture",
            path: sagemaker,
        },
        Case {
            format: "random_pool",
            path: random_pool,
        },
        Case {
            format: "inputs_json",
            path: inputs_json,
        },
    ]
}

fn compose_config() -> ComposeConfig {
    ComposeConfig::new("bench-model", RngRoot::new(Some(RNG_SEED)))
}

/// A composition config that pins the trace hash-block size the fixture uses.
fn trace_compose(block_size: usize) -> ComposeConfig {
    let mut compose = compose_config();
    compose
        .format_options
        .insert("block_size".into(), Value::from(block_size as u64));
    compose
}

fn case_compose(case: &Case) -> ComposeConfig {
    match case.format {
        "mooncake_trace" | "bailian_trace" => trace_compose(TRACE_BLOCK_SIZE),
        _ => compose_config(),
    }
}

/// Run one complete production load through the selected composer leg.
fn build(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
    leg: Leg,
) -> Dataset {
    let compose = case_compose(case);
    let load = LoadConfig::new(DatasetSource::Path(case.path.clone()));
    runtime.block_on(async {
        let registration = registry.get(case.format).expect("format is registered");
        let mut effective = load.clone();
        effective.rng_root = compose.rng_root;
        let rows = if matches!(
            (case.format, leg),
            ("sagemaker_data_capture", Leg::Baseline)
        ) {
            baseline_sagemaker::load_rows(&effective.source)
        } else {
            registration.loader.load(&effective).await
        }
        .unwrap_or_else(|error| panic!("{} load failed: {error}", case.format));
        let mut store = LayeredSegmentBuilder::with_chunk_target(
            aiperf_core::segment_store::layered::MAX_CHUNK_BYTES,
        )
        .expect("resident segment builder");
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        let mut conversations = match (case.format, leg) {
            ("sagemaker_data_capture", Leg::Baseline) => {
                baseline_sagemaker::compose(rows, &compose, tokenizer, &mut store, &mut session_ids)
            }
            _ => registration.composer.compose(
                rows,
                &compose,
                tokenizer,
                &mut store,
                &mut programs,
                &mut session_ids,
            ),
        }
        .unwrap_or_else(|error| panic!("{} compose failed: {error}", case.format));
        let contexts: fn(
            &mut [Conversation],
            &ComposeConfig,
            &dyn TextTokenizer,
            &mut LayeredSegmentBuilder,
        ) -> DatasetResult<()> = apply_common_contexts;
        contexts(&mut conversations, &compose, tokenizer, &mut store)
            .unwrap_or_else(|error| panic!("{} contexts failed: {error}", case.format));
        let context_mode = compose.resolve_context_mode(registration.loader.default_context_mode());
        Dataset::new_with_origin(
            conversations,
            Arc::new(store.freeze().expect("freeze")),
            programs.finish(),
            load.sampling_strategy
                .as_deref()
                .unwrap_or_else(|| registration.loader.preferred_sampling_strategy()),
            context_mode,
            DatasetOrigin::General,
        )
        .unwrap_or_else(|error| panic!("{} assemble failed: {error}", case.format))
    })
}

/// Per-leg accumulated samples.
#[derive(Default)]
struct Samples {
    allocation_count: Vec<u64>,
    allocated_bytes: Vec<u64>,
    nanoseconds: Vec<u128>,
}

impl Samples {
    fn push_elapsed(&mut self, elapsed: u128) {
        self.nanoseconds.push(elapsed);
    }

    fn push_allocations(
        &mut self,
        probe: aiperf_core::host_probe::allocation_probe::AllocationSample,
    ) {
        self.allocation_count.push(probe.allocation_count);
        self.allocated_bytes.push(probe.allocated_bytes);
    }

    fn median_u64(values: &mut [u64]) -> u64 {
        values.sort_unstable();
        values[values.len() / 2]
    }

    fn median_u128(values: &mut [u128]) -> u128 {
        values.sort_unstable();
        values[values.len() / 2]
    }

    fn summary(&mut self) -> (u64, u64, u128) {
        (
            Self::median_u64(&mut self.allocation_count),
            Self::median_u64(&mut self.allocated_bytes),
            Self::median_u128(&mut self.nanoseconds),
        )
    }
}

/// Warm up, then measure the two legs interleaved and print one line.
fn measure(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
) {
    // Prove the bench pipeline is the production path.
    let production = runtime
        .block_on(registry.build_dataset_with_format(
            Some(case.format),
            &LoadConfig::new(DatasetSource::Path(case.path.clone())),
            &case_compose(case),
            tokenizer,
        ))
        .unwrap_or_else(|error| panic!("{} production load failed: {error}", case.format))
        .0;
    let production_checksum = dataset_checksum(&production);
    assert!(
        !production.conversations().is_empty(),
        "{} produced no conversations; the fixture did not traverse the load",
        case.format
    );

    for _ in 0..WARMUP_PASSES {
        for leg in [Leg::Baseline, Leg::Optimized] {
            let dataset = build(runtime, registry, tokenizer, case, leg);
            assert_eq!(
                dataset_checksum(&dataset),
                production_checksum,
                "{} {} leg diverged from build_dataset_with_format",
                case.format,
                leg.label()
            );
        }
    }

    let mut baseline = Samples::default();
    let mut optimized = Samples::default();

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for iteration in 0..ITERATIONS {
        // Alternate legs every iteration so machine drift affects both equally.
        let leg = if iteration % 2 == 0 {
            Leg::Baseline
        } else {
            Leg::Optimized
        };
        let (dataset, elapsed) = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let dataset = build(runtime, registry, tokenizer, case, leg);
            let elapsed = started.elapsed().as_nanos();
            let _ = probe.finish();
            (dataset, elapsed)
        } else {
            let started = Instant::now();
            let dataset = build(runtime, registry, tokenizer, case, leg);
            (dataset, started.elapsed().as_nanos())
        };
        // The checksum walk allocates; it runs with no probe active.
        assert_eq!(
            dataset_checksum(&dataset),
            production_checksum,
            "{} {} leg drifted on iteration {iteration}",
            case.format,
            leg.label()
        );
        match leg {
            Leg::Baseline => baseline.push_elapsed(elapsed),
            Leg::Optimized => optimized.push_elapsed(elapsed),
        }
    }

    // Allocation pass: the same interleaved legs again, this time counted. Its
    // wall-clock is not reported.
    for iteration in 0..ITERATIONS {
        let leg = if iteration % 2 == 0 {
            Leg::Baseline
        } else {
            Leg::Optimized
        };
        let probe = AllocationProbe::start();
        let dataset = build(runtime, registry, tokenizer, case, leg);
        let sample = probe.finish();
        assert_eq!(
            dataset_checksum(&dataset),
            production_checksum,
            "{} {} leg counted content drifted on iteration {iteration}",
            case.format,
            leg.label()
        );
        match leg {
            Leg::Baseline => baseline.push_allocations(sample),
            Leg::Optimized => optimized.push_allocations(sample),
        }
    }

    let (base_allocs, base_bytes, base_ns) = baseline.summary();
    let (opt_allocs, opt_bytes, opt_ns) = optimized.summary();
    let samples_per_leg = ITERATIONS / 2;
    println!(
        "{{\"format\":\"{}\",\"iterations\":{ITERATIONS},\"samples_per_leg\":{samples_per_leg},\
         \"baseline\":{{\"allocation_count\":{base_allocs},\"allocated_bytes\":{base_bytes},\
         \"median_nanoseconds\":{base_ns}}},\
         \"optimized\":{{\"allocation_count\":{opt_allocs},\"allocated_bytes\":{opt_bytes},\
         \"median_nanoseconds\":{opt_ns}}},\
         \"checksum\":{production_checksum}}}",
        case.format
    );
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

fn filler(index: usize) -> String {
    let mut text = format!("row {index:04} ");
    while text.len() < PROMPT_BYTES {
        text.push_str(
            "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor ",
        );
    }
    text
}

fn write_jsonl_file(directory: &Path, name: &str, rows: &[String]) -> PathBuf {
    let mut bytes = String::new();
    for row in rows {
        bytes.push_str(row);
        bytes.push('\n');
    }
    write_file(directory, name, bytes.into_bytes())
}

fn write_sharded_jsonl(directory: &Path, name: &str, rows: &[String]) -> PathBuf {
    let shard_dir = directory.join(name);
    std::fs::create_dir_all(&shard_dir).expect("shard directory");
    let per_shard = rows.len().div_ceil(SHARDS);
    for (shard, chunk) in rows.chunks(per_shard).enumerate() {
        let mut bytes = String::new();
        for row in chunk {
            bytes.push_str(row);
            bytes.push('\n');
        }
        std::fs::write(shard_dir.join(format!("shard-{shard:02}.jsonl")), bytes)
            .expect("shard file");
    }
    shard_dir
}

fn write_file(directory: &Path, name: &str, contents: Vec<u8>) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, contents).expect("fixture file");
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

fn multi_turn_rows() -> Vec<String> {
    (0..MULTI_TURN_SESSIONS)
        .map(|index| {
            let turns: Vec<Value> = (0..3)
                .map(|turn| {
                    json!({
                        "text": filler(index * 3 + turn),
                        "output_length": 48,
                    })
                })
                .collect();
            json!({
                "session_id": format!("session-{index}"),
                "turns": turns,
            })
            .to_string()
        })
        .collect()
}

fn random_pool_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "type": "random_pool",
                "texts": [filler(index), filler(index + ROWS)],
            })
            .to_string()
        })
        .collect()
}

fn mooncake_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            let session = index / 10;
            let input_length = 512 + (session % 8) * TRACE_BLOCK_SIZE;
            json!({
                "session_id": format!("session-{session}"),
                "timestamp": 1_000.0 + index as f64,
                "input_length": input_length,
                "output_length": 64,
                "hash_ids": hash_ids_for(session, input_length),
            })
            .to_string()
        })
        .collect()
}

fn bailian_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            let input_length = 512 + (index % 8) * TRACE_BLOCK_SIZE;
            json!({
                "chat_id": index,
                "parent_chat_id": -1,
                "timestamp": 61.114 + index as f64,
                "input_length": input_length,
                "output_length": 132,
                "turn": 1,
                "hash_ids": hash_ids_for(index, input_length),
            })
            .to_string()
        })
        .collect()
}

fn hash_ids_for(base: usize, input_length: usize) -> Vec<i64> {
    let blocks = input_length.div_ceil(TRACE_BLOCK_SIZE);
    let base = (base as i64) * 1_000_000;
    (0..blocks).map(|offset| base + offset as i64).collect()
}

fn sagemaker_rows() -> Vec<String> {
    (0..SAGEMAKER_ROWS)
        .map(|index| {
            // Every tenth capture carries `function_call` items without a
            // top-level `tools` field. `extract_payload` prices those items, so
            // the recorded-count shortcut must too; the checksum assertion then
            // covers a shape a plain user message cannot.
            let messages = if index % 10 == 0 {
                json!([
                    {"role": "user", "content": filler(index)},
                    {"type": "function_call", "name": "lookup", "arguments": "{\"q\":\"x\"}"},
                    {"type": "function_call_output", "output": "the answer"},
                ])
            } else {
                json!([{"role": "user", "content": filler(index)}])
            };
            let request = json!({
                "messages": messages,
                "max_tokens": 64,
            });
            // A realistic capture retains the full completion body, not just
            // its usage block; the request is the large field whose copying
            // contributes to a re-decode's allocation cost.
            let response = json!({
                "id": format!("cmpl-{index:04}"),
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": filler(index + SAGEMAKER_ROWS)},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 512 + (index % 64), "completion_tokens": 64},
            });
            json!({
                "captureData": {
                    "endpointInput": {
                        "data": STANDARD.encode(request.to_string()),
                        "encoding": "BASE64",
                    },
                    "endpointOutput": {
                        "data": STANDARD.encode(response.to_string()),
                        "encoding": "BASE64",
                    },
                },
                "eventMetadata": {
                    "inferenceTime": format!("2024-01-01T00:00:00.{index:03}Z"),
                },
            })
            .to_string()
        })
        .collect()
}

fn inputs_json_document() -> Vec<u8> {
    let sessions: Vec<Value> = (0..10)
        .map(|session| {
            let payloads: Vec<Value> = (0..ROWS / 10)
                .map(|payload| {
                    json!({
                        "model": "bench-model",
                        "max_tokens": 64,
                        "messages": [{
                            "role": "user",
                            "content": filler(session * (ROWS / 10) + payload),
                        }],
                    })
                })
                .collect();
            json!({"session_id": format!("session-{session}"), "payloads": payloads})
        })
        .collect();
    json!({"data": sessions}).to_string().into_bytes()
}

/// Stable fold over the whole loaded dataset.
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
