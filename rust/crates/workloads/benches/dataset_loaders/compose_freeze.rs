// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole compose-and-freeze receipt: `cargo bench -p aiperf-workloads
//! --bench dataset_loaders_compose_freeze`.
//!
//! The measured region is the whole production path from loaded rows to the
//! frozen runtime dataset: `DatasetLoader::load` -> `Composer::compose` ->
//! `apply_common_contexts` -> `LayeredSegmentBuilder::freeze` ->
//! `Dataset::new_with_origin`. That is exactly
//! `LoaderRegistry::build_from_rows` (`aiperf-workloads`'s dataset loader registry),
//! reproduced here because it is private; the run asserts that this pipeline
//! produces the same dataset checksum as the public entry point
//! `LoaderRegistry::build_dataset_with_format` before it measures anything, so
//! the replication cannot silently diverge from production.
//!
//! Two legs run in ONE binary and alternate per iteration:
//!
//! * `baseline` — per-conversation prompt encoding/interning through
//!   `support/baseline_contexts.rs`;
//! * `optimized` — the shipped `apply_common_contexts`.
//!
//! Everything else in both legs is the identical production code. The two legs
//! must emit byte-identical datasets, which every measured iteration checks.
//!
//! Fixtures are generated deterministically in-process into a temporary
//! directory. Both carry a `--system-prompt`-style verbatim system prompt, the
//! configuration that exercises shared-prompt interning.
//!
//! Primary instrument: allocation count and allocated bytes from the shared
//! process-global counting allocator. Wall-clock nanoseconds are reported per
//! iteration; the summary is the median over the samples each leg received.
//!
//! ```text
//! {"format":"single_turn","iterations":40,"samples_per_leg":20,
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
use serde_json::{Value, json};

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Per-conversation context reference for the same-process A/B.
#[path = "support/baseline_contexts.rs"]
mod baseline_contexts;

/// Rows in the single-turn fixture.
const SINGLE_TURN_ROWS: usize = 800;
/// Sessions in the multi-turn fixture (three turns each).
const MULTI_TURN_SESSIONS: usize = 200;
/// Approximate literal prompt size per record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Verbatim system prompt size in bytes, applied to every conversation.
const SYSTEM_PROMPT_BYTES: usize = 320;
/// Interleaved iterations; each leg is sampled half of them.
const ITERATIONS: u32 = 40;
/// Untimed warmup passes per leg.
const WARMUP_PASSES: u32 = 2;
/// Fixed composition seed.
const RNG_SEED: u64 = 0x5EED;

/// One fixture arm.
struct Case {
    /// Registered format id.
    format: &'static str,
    /// Fixture path.
    path: PathBuf,
    /// Authored records the fixture feeds.
    rows: usize,
}

/// Which `apply_common_contexts` body a measured leg runs.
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
        assert_eq!(argument, "--bench", "unknown compose_freeze argument");
    }
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let registry = LoaderRegistry::with_core_formats().expect("built-in formats register");
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let cases = cases(directory.path());
    for case in &cases {
        measure(&runtime, &registry, &tokenizer, case);
    }
}

fn cases(directory: &Path) -> Vec<Case> {
    let single_turn = write_jsonl_file(directory, "single_turn.jsonl", &single_turn_rows());
    let multi_turn = write_jsonl_file(directory, "multi_turn.jsonl", &multi_turn_rows());
    vec![
        Case {
            format: "single_turn",
            path: single_turn,
            rows: SINGLE_TURN_ROWS,
        },
        Case {
            format: "multi_turn",
            path: multi_turn,
            rows: MULTI_TURN_SESSIONS,
        },
    ]
}

/// Compose config with the verbatim system prompt both legs apply.
fn compose_config() -> ComposeConfig {
    let mut compose = ComposeConfig::new("bench-model", RngRoot::new(Some(RNG_SEED)));
    compose.verbatim_system_prompt = Some(system_prompt());
    compose
}

/// Deterministic verbatim system prompt.
fn system_prompt() -> String {
    let mut text = String::from("You are a precise assistant. ");
    while text.len() < SYSTEM_PROMPT_BYTES {
        text.push_str("Follow the user's instructions exactly and cite the relevant context. ");
    }
    text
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

/// Deterministic prompt body of at least [`PROMPT_BYTES`], unique per row.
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
    let path = directory.join(name);
    std::fs::write(&path, bytes).expect("fixture file");
    path
}

fn single_turn_rows() -> Vec<String> {
    (0..SINGLE_TURN_ROWS)
        .map(|index| {
            json!({
                "session_id": format!("session-{index}"),
                "text": filler(index),
                "output_length": 64 + (index % 32),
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

/// Run one complete compose-and-freeze pass through the production pipeline,
/// with the selected `apply_common_contexts` body.
fn build(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
    leg: Leg,
) -> Dataset {
    let compose = compose_config();
    let load = LoadConfig::new(DatasetSource::Path(case.path.clone()));
    runtime.block_on(async {
        let registration = registry.get(case.format).expect("format is registered");
        let mut effective = load.clone();
        effective.rng_root = compose.rng_root;
        let rows = registration
            .loader
            .load(&effective)
            .await
            .unwrap_or_else(|error| panic!("{} load failed: {error}", case.format));
        let mut store = LayeredSegmentBuilder::with_chunk_target(
            aiperf_core::segment_store::layered::MAX_CHUNK_BYTES,
        )
        .expect("resident segment builder");
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        let mut conversations = registration
            .composer
            .compose(
                rows,
                &compose,
                tokenizer,
                &mut store,
                &mut programs,
                &mut session_ids,
            )
            .unwrap_or_else(|error| panic!("{} compose failed: {error}", case.format));
        let contexts: fn(
            &mut [Conversation],
            &ComposeConfig,
            &dyn TextTokenizer,
            &mut LayeredSegmentBuilder,
        ) -> DatasetResult<()> = match leg {
            Leg::Baseline => baseline_contexts::apply_common_contexts,
            Leg::Optimized => apply_common_contexts,
        };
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

/// Warm up, then measure the two legs interleaved and print one line.
fn measure(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
) {
    // Prove the bench pipeline is the production path: the public entry point
    // must yield the same checksum as the optimized leg.
    let production = runtime
        .block_on(registry.build_dataset_with_format(
            Some(case.format),
            &LoadConfig::new(DatasetSource::Path(case.path.clone())),
            &compose_config(),
            tokenizer,
        ))
        .unwrap_or_else(|error| panic!("{} production load failed: {error}", case.format))
        .0;
    let production_checksum = dataset_checksum(&production);
    let optimized = build(runtime, registry, tokenizer, case, Leg::Optimized);
    assert_eq!(
        dataset_checksum(&optimized),
        production_checksum,
        "{} bench pipeline diverged from build_dataset_with_format",
        case.format
    );
    assert!(
        !optimized.conversations().is_empty(),
        "{} produced no conversations; the fixture did not traverse compose",
        case.format
    );

    for _ in 0..WARMUP_PASSES {
        for leg in [Leg::Baseline, Leg::Optimized] {
            let dataset = build(runtime, registry, tokenizer, case, leg);
            assert_eq!(
                dataset_checksum(&dataset),
                production_checksum,
                "{} {} leg drifted during warmup",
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

    println!(
        "{{\"format\":\"{}\",\"iterations\":{ITERATIONS},\"samples_per_leg\":{},\
         \"baseline\":{},\"optimized\":{},\"rows\":{},\"checksum\":{production_checksum}}}",
        case.format,
        ITERATIONS / 2,
        baseline.summary(),
        optimized.summary(),
        case.rows,
    );
}

#[derive(Default)]
struct Samples {
    allocation_counts: Vec<u64>,
    allocated_bytes: Vec<u64>,
    nanoseconds: Vec<u128>,
}

impl Samples {
    fn push_elapsed(&mut self, nanoseconds: u128) {
        self.nanoseconds.push(nanoseconds);
    }

    fn push_allocations(
        &mut self,
        probe: aiperf_core::host_probe::allocation_probe::AllocationSample,
    ) {
        self.allocation_counts.push(probe.allocation_count);
        self.allocated_bytes.push(probe.allocated_bytes);
    }

    fn summary(&mut self) -> String {
        self.allocation_counts.sort_unstable();
        self.allocated_bytes.sort_unstable();
        self.nanoseconds.sort_unstable();
        let middle = self.nanoseconds.len() / 2;
        format!(
            "{{\"allocation_count\":{},\"allocated_bytes\":{},\"median_nanoseconds\":{}}}",
            self.allocation_counts[middle], self.allocated_bytes[middle], self.nanoseconds[middle],
        )
    }
}

/// Stable fold over the whole frozen dataset: conversation/turn structure and
/// every segment the store retains (kind, exact bytes, typed metadata).
fn dataset_checksum(dataset: &Dataset) -> u64 {
    let mut fold = Fold::default();
    fold.u64(dataset.conversations().len() as u64);
    for conversation in dataset.conversations() {
        fold.bytes(conversation.session_id.as_str().as_bytes());
        fold.u64(conversation.turns.len() as u64);
        fold.option_u64(conversation.system.map(|handle| handle.raw()));
        fold.option_u64(conversation.user_context.map(|handle| handle.raw()));
        for turn in &conversation.turns {
            fold.option_str(turn.role.as_deref());
            fold.option_str(turn.model.as_ref().map(|model| model.as_str()));
            fold.option_u64(turn.max_tokens.map(u64::from));
            fold.option_u64(turn.input_tokens);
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
}
