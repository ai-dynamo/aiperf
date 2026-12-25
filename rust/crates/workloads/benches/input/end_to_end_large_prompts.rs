// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end dataset-load receipt for the large-prompt SPEED-Bench throughput
//! formats, where tokenization is expected to dominate the whole path.
//!
//! The measured region is the production entry point
//! `build_file_dataset_with_format`,
//! the function the file-dataset adapter calls. One call runs:
//!
//! ```text
//! FileDatasetSpec decode -> compose_config -> registry get
//!   -> SpeedBenchDatasetLoader::load     (local JSONL framing + row parse)
//!   -> SpeedBenchComposer::compose       (parallel per-row tokenize + intern)
//!   -> apply_common_contexts
//!   -> LayeredSegmentBuilder::freeze     (segment interning + arena freeze)
//!   -> Dataset::new_with_origin          (ready runtime dataset)
//! ```
//!
//! The fixture is the pinned SPEED-Bench skeleton (880 qualitative rows, 1536
//! rows for each 1k / 2k / 8k / 16k / 32k throughput config, and 384 for 100k),
//! embedded under `benches/fixtures/speed_bench/`. Synthetic prompt bodies use
//! the published words-per-row approximations: 19 / 35 / 131 / 259 / 515 / 1609
//! for those five configs and 100k (target-token ratios 1:2:8:16:32:100). The
//! skeleton digest is what the resolver pins; the prompt text is not part of
//! it, so synthetic bodies stand in for the resolved prompts without touching
//! the network.
//!
//! Each format is measured once per selected tokenizer arm:
//!
//! Besides the six throughput configs, two control arms cover the small end:
//! `speed_bench_qualitative` (the short-prompt split) and `mt_bench` (a
//! prompt-list format whose composer uses the separate bounded prompt-list
//! prepass, so it must stay at parity when SPEED-Bench pool sizing changes).
//!
//! * `o200k_base` / `o200k_harmony` / `cl100k_base` / `p50k_base` /
//!   `p50k_edit` / `r50k_base` — the six production built-in tiktoken
//!   encodings.
//! * `native_tiktoken` — [`NativeTiktokenTokenizer`], loaded from a
//!   `tiktoken.model` / `*.tiktoken` file in `AIPERF_BENCH_NATIVE_DIR`.
//! * `huggingface` — every [`HuggingFaceTokenizer`] named by
//!   `AIPERF_BENCH_HF_TOKENIZERS` (comma-separated `label=path` pairs, each a
//!   `tokenizer.json`). Several are measured because HF tokenizers differ in
//!   algorithm, vocabulary, and pre-tokenization, so one is not representative.
//! * `server` — [`ServerTokenizer`] against the endpoint at
//!   `AIPERF_BENCH_SERVER_URL` (needs a live server).
//! * `none` — the identical path through a stub `TextTokenizer` that reports a
//!   comparable token count without BPE or the tiktoken regex. The difference
//!   between a real arm and `none` is that tokenizer's slice of the whole path,
//!   measured end-to-end rather than inferred from a stage bench. Its ids and
//!   checksum differ by construction; only elapsed time, allocation count, and
//!   allocated bytes are compared.
//!
//! A tokenizer whose assets are unavailable prints a `status: "unmeasurable"`
//! line with the reason instead of a number, so a missing offline asset is a
//! recorded result rather than a silently omitted row.
//!
//! The `single_turn` control uses the same 300-row / 512-byte-prompt fixture as
//! `end_to_end_dataset`, so the large-prompt share can be read against the
//! established 93.63% default-fixture number.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench input_end_to_end_large_prompts
//! ```
//!
//! One JSON line is printed per (format, tokenizer) arm:
//!
//! ```text
//! {"format":"throughput_32k","tokenizer":"tiktoken","iterations":N,
//!  "allocation_count":..,"allocated_bytes":..,"nanoseconds":..,"rows":..,
//!  "conversations":..,"segments":..,"checksum":..}
//! ```
//!
//! `AIPERF_BENCH_ITERATIONS` overrides the iteration count.
//! `AIPERF_BENCH_FORMATS` selects a comma-separated subset of formats.
//! `AIPERF_BENCH_TOKENIZERS` selects a comma-separated subset of tokenizers
//! (default `o200k_base,none`).
//! `AIPERF_BENCH_ELAPSED_WITH_PROBE=1` measures elapsed with the allocation
//! probe active (a diagnostic, not a valid receipt); elapsed is probe-free by
//! default and allocations are counted in a separate pass.
//! `AIPERF_BENCH_NATIVE_DIR` is a directory holding a `tiktoken.model` /
//! `*.tiktoken` file for the `native_tiktoken` arm.
//! `AIPERF_BENCH_HF_TOKENIZERS` is a comma-separated list of `label=path`
//! `tokenizer.json` entries for the `huggingface` arm.
//! `AIPERF_BENCH_SERVER_URL` is the base URL for the `server` arm.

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

use aiperf_core::endpoints::TokenContextPolicy;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::TokenizerResult;
use aiperf_core::protocol::protocol_dto::ModelsSpec;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::segment::ContentMetadata;
use aiperf_core::tokenizers::{
    HuggingFaceTokenizer, NativeTiktokenTokenizer, ServerTokenizer, TiktokenEncoding,
    TiktokenTokenizer,
};
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::TraceWindow;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;
use aiperf_workloads::input::dataset_builders::{
    FileDatasetBuildContext, build_file_dataset_with_format,
};
use aiperf_workloads::input::dataset_input::FileDatasetSpec;
use serde_json::{Value, json};

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Process-global counting allocator for the measured interval.
#[global_allocator]
static ALLOCATOR: counting_allocator::CountingAllocator = counting_allocator::CountingAllocator;

/// Rows in the `single_turn` control fixture.
const SINGLE_TURN_ROWS: usize = 300;
/// Approximate literal prompt size per control record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Fixed composition seed: every pass must load byte-identical content.
const RNG_SEED: u64 = 0x5EED;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: u32 = 5;
/// Warmup passes, so first-touch page faults and lazily built tables are warm.
const WARMUP_PASSES: u32 = 2;

/// Published words per row for each SPEED-Bench throughput config.
///
/// The published configs target 1k/2k/8k/16k/32k/100k-token prompts; the
/// resolved prompt bodies scale 1:2:8:16:32:100.
const THROUGHPUT_WORDS: &[(&str, usize)] = &[
    ("throughput_1k", 19),
    ("throughput_2k", 35),
    ("throughput_8k", 131),
    ("throughput_16k", 259),
    ("throughput_32k", 515),
    ("throughput_100k", 1609),
];

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(
            argument, "--bench",
            "unknown end_to_end_large_prompts argument"
        );
    }
    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let registry = builtin_registry();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "bench-model"}],
    }))
    .expect("benchmark model spec decodes");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");

    let selected = std::env::var("AIPERF_BENCH_FORMATS").ok().map(|value| {
        value
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>()
    });
    let is_selected = |format: &str| {
        selected
            .as_ref()
            .is_none_or(|selected| selected.iter().any(|entry| entry == format))
    };

    // Build every requested tokenizer once, outside every measured interval.
    let tokenizers = build_tokenizers();

    for arm in arms(directory.path()) {
        if !is_selected(arm.format) {
            continue;
        }
        for tokenizer in &tokenizers {
            match tokenizer {
                BuiltTokenizer::Ready { label, tokenizer } => {
                    measure(
                        &runtime,
                        &registry,
                        &models,
                        tokenizer.as_ref(),
                        label,
                        &arm,
                        iterations,
                    );
                }
                BuiltTokenizer::Unmeasurable { label, reason } => println!(
                    "{{\"format\":\"{}\",\"tokenizer\":\"{label}\",\
                     \"status\":\"unmeasurable\",\"reason\":\"{reason}\"}}",
                    arm.format
                ),
            }
        }
    }
}

/// One requested tokenizer arm, built once before any measurement.
enum BuiltTokenizer {
    /// Constructed and ready to drive the production path.
    Ready {
        label: String,
        tokenizer: Box<dyn TextTokenizer>,
    },
    /// Could not be constructed offline; the reason is recorded, not omitted.
    Unmeasurable { label: String, reason: String },
}

impl BuiltTokenizer {
    fn ready(label: &str, tokenizer: impl TextTokenizer + 'static) -> Self {
        Self::Ready {
            label: label.to_string(),
            tokenizer: Box::new(tokenizer),
        }
    }

    fn unmeasurable(label: &str, reason: impl Into<String>) -> Self {
        Self::Unmeasurable {
            label: label.to_string(),
            reason: reason.into(),
        }
    }
}

/// Build the tokenizer arms named by `AIPERF_BENCH_TOKENIZERS`.
///
/// Defaults to `o200k_base,none`. A name
/// that needs an offline asset (native model file, HuggingFace `tokenizer.json`,
/// live server) reports `Unmeasurable` with the missing input instead of
/// failing the run, so the matrix records what could not be measured.
fn build_tokenizers() -> Vec<BuiltTokenizer> {
    let requested = std::env::var("AIPERF_BENCH_TOKENIZERS")
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|entry| !entry.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec!["o200k_base".to_string(), "none".to_string()]);

    requested
        .into_iter()
        .flat_map(|name| match name.as_str() {
            "none" => vec![BuiltTokenizer::ready("none", NoTokenizeTokenizer)],
            "native_tiktoken" => vec![build_native()],
            // One arm per named HF tokenizer, so a single `huggingface` entry in
            // the selection expands to the whole HF matrix.
            "huggingface" => build_huggingfaces(),
            "server" => vec![build_server()],
            encoding => match encoding.parse::<TiktokenEncoding>() {
                Ok(encoding) => vec![BuiltTokenizer::ready(
                    encoding.as_str(),
                    TiktokenTokenizer::new(encoding),
                )],
                Err(_) => vec![BuiltTokenizer::unmeasurable(
                    &name,
                    format!("unknown tokenizer name {name:?}"),
                )],
            },
        })
        .collect()
}

/// Load `NativeTiktokenTokenizer` from `AIPERF_BENCH_NATIVE_DIR`.
fn build_native() -> BuiltTokenizer {
    let Some(directory) = std::env::var_os("AIPERF_BENCH_NATIVE_DIR") else {
        return BuiltTokenizer::unmeasurable(
            "native_tiktoken",
            "AIPERF_BENCH_NATIVE_DIR is unset; no tiktoken.model / *.tiktoken file was provided",
        );
    };
    let directory = PathBuf::from(directory);
    match NativeTiktokenTokenizer::from_directory(&directory) {
        Ok(tokenizer) => BuiltTokenizer::ready("native_tiktoken", tokenizer),
        Err(error) => BuiltTokenizer::unmeasurable(
            "native_tiktoken",
            format!("loading {}: {error}", directory.display()),
        ),
    }
}

/// Load one `HuggingFaceTokenizer` per entry in `AIPERF_BENCH_HF_TOKENIZERS`.
///
/// The value is a comma-separated list of `label=path` pairs. The single-path
/// `AIPERF_BENCH_HF_TOKENIZER` form is still accepted and labelled
/// `huggingface`. Every entry is reported independently: a missing or invalid
/// file is an `Unmeasurable` row, not a silently dropped tokenizer.
fn build_huggingfaces() -> Vec<BuiltTokenizer> {
    let entries: Vec<(String, String)> = match std::env::var("AIPERF_BENCH_HF_TOKENIZERS") {
        Ok(value) => value
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| match entry.split_once('=') {
                Some((label, path)) => (label.trim().to_string(), path.trim().to_string()),
                None => (
                    format!("huggingface_{}", entries_slug(entry)),
                    entry.to_string(),
                ),
            })
            .collect(),
        Err(_) => match std::env::var("AIPERF_BENCH_HF_TOKENIZER") {
            Ok(path) => vec![("huggingface".to_string(), path)],
            Err(_) => {
                return vec![BuiltTokenizer::unmeasurable(
                    "huggingface",
                    "AIPERF_BENCH_HF_TOKENIZERS is unset; no tokenizer.json was provided",
                )];
            }
        },
    };

    entries
        .into_iter()
        .map(|(label, path)| {
            let path = PathBuf::from(path);
            match HuggingFaceTokenizer::from_file(&path) {
                Ok(tokenizer) => BuiltTokenizer::ready(&label, tokenizer),
                Err(error) => BuiltTokenizer::unmeasurable(
                    &label,
                    format!("loading {}: {error}", path.display()),
                ),
            }
        })
        .collect()
}

/// A filesystem-safe label fragment derived from a path, used only when an HF
/// entry omits an explicit `label=`.
fn entries_slug(path: &str) -> String {
    path.rsplit('/')
        .find(|segment| !segment.is_empty() && *segment != "tokenizer.json")
        .unwrap_or("tokenizer")
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect()
}

/// Build `ServerTokenizer` against `AIPERF_BENCH_SERVER_URL`.
fn build_server() -> BuiltTokenizer {
    let Some(base_url) = std::env::var_os("AIPERF_BENCH_SERVER_URL") else {
        return BuiltTokenizer::unmeasurable(
            "server",
            "AIPERF_BENCH_SERVER_URL is unset; server-side counting needs a live tokenize endpoint",
        );
    };
    let base_url = base_url.to_string_lossy().into_owned();
    match ServerTokenizer::new(&base_url, None) {
        Ok(tokenizer) => BuiltTokenizer::ready("server", tokenizer),
        Err(error) => BuiltTokenizer::unmeasurable(
            "server",
            format!("constructing a server tokenizer for {base_url}: {error}"),
        ),
    }
}

/// The production registry: every built-in format declaration linked into this
/// executable, applied in the same stable order production applies them.
fn builtin_registry() -> LoaderRegistry {
    aiperf_workloads::dataset::link();
    LoaderRegistry::with_builtin_formats().expect("built-in dataset formats register")
}

/// One measured arm: a resolved source plus the composition options a real run
/// would author for that format.
struct Arm {
    /// Format id this arm loads (also its printed label).
    format: &'static str,
    /// Decoded production file-dataset spec.
    spec: FileDatasetSpec,
    /// Authored records the fixture feeds.
    rows: usize,
    /// Total prompt bytes the fixture authors, for arms whose composer sizes a
    /// prepass from that volume. `None` for arms the bench writes differently.
    prompt_bytes: Option<usize>,
}

/// Tokenizer stub for the ablation arm: reports a comparable token count
/// without running BPE or the tiktoken regex, so the measured interval is the
/// same whole path minus tokenization compute. Its ids and checksum differ by
/// construction; only its elapsed time is compared with the real arm.
struct NoTokenizeTokenizer;

impl TextTokenizer for NoTokenizeTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(vec![0_u32; text.len() / 4 + 1])
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        Ok("x".repeat(token_ids.len()))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "bench-no-tokenize"
    }
}

/// Warm up, then measure `iterations` complete loads of one arm and print its
/// line.
fn measure(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    models: &ModelsSpec,
    tokenizer: &dyn TextTokenizer,
    tokenizer_label: &str,
    arm: &Arm,
    iterations: u32,
) {
    let mut expected: Option<(u64, usize, usize)> = None;
    for _ in 0..WARMUP_PASSES {
        let dataset = build(runtime, registry, models, tokenizer, arm);
        let observed = (
            dataset_checksum(&dataset),
            dataset.conversations().len(),
            dataset.segments().len(),
        );
        assert!(
            observed.1 > 0,
            "{} produced no conversations; the fixture did not traverse the load",
            arm.format
        );
        match expected {
            None => expected = Some(observed),
            Some(expected) => assert_eq!(
                observed, expected,
                "{} loaded content drifted between warmup passes",
                arm.format
            ),
        }
    }
    let (expected_checksum, expected_conversations, expected_segments) =
        expected.expect("warmup established an expectation");

    let capacity = usize::try_from(iterations).expect("iteration count fits in usize");
    let mut allocation_counts = Vec::with_capacity(capacity);
    let mut allocated_bytes = Vec::with_capacity(capacity);
    let mut nanoseconds = Vec::with_capacity(capacity);

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for iteration in 0..iterations {
        let (dataset, elapsed) = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = counting_allocator::AllocationProbe::start();
            let started = Instant::now();
            let dataset = build(runtime, registry, models, tokenizer, arm);
            let elapsed = started.elapsed().as_nanos();
            let _ = probe.finish();
            (dataset, elapsed)
        } else {
            let started = Instant::now();
            let dataset = build(runtime, registry, models, tokenizer, arm);
            (dataset, started.elapsed().as_nanos())
        };
        // The checksum walk allocates; it runs with no probe active.
        let observed = (
            dataset_checksum(&dataset),
            dataset.conversations().len(),
            dataset.segments().len(),
        );
        assert_eq!(
            observed,
            (expected_checksum, expected_conversations, expected_segments),
            "{} loaded content drifted on iteration {iteration}",
            arm.format
        );
        nanoseconds.push(elapsed);
    }

    // Allocation pass: the same load again, this time with the probe enabled.
    // Its wall-clock is not reported.
    for iteration in 0..iterations {
        let probe = counting_allocator::AllocationProbe::start();
        let dataset = build(runtime, registry, models, tokenizer, arm);
        let sample = probe.finish();
        let observed = (
            dataset_checksum(&dataset),
            dataset.conversations().len(),
            dataset.segments().len(),
        );
        assert_eq!(
            observed,
            (expected_checksum, expected_conversations, expected_segments),
            "{} counted content drifted on iteration {iteration}",
            arm.format
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
    }

    let allocation_count = median_u64(&mut allocation_counts);
    let allocated_bytes = median_u64(&mut allocated_bytes);
    let nanoseconds = median_u128(&mut nanoseconds);
    println!(
        "{{\"format\":\"{}\",\"tokenizer\":\"{tokenizer_label}\",\"iterations\":{iterations},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"nanoseconds\":{nanoseconds},\"rows\":{},\"conversations\":{expected_conversations},\
         \"segments\":{expected_segments},\"checksum\":{expected_checksum},\
         \"prompt_bytes\":{}}}",
        arm.format,
        arm.rows,
        arm.prompt_bytes
            .map_or_else(|| "null".to_string(), |bytes| bytes.to_string())
    );
}

/// Run one complete production load through the file-dataset entry point.
fn build(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    models: &ModelsSpec,
    tokenizer: &dyn TextTokenizer,
    arm: &Arm,
) -> Dataset {
    let context = FileDatasetBuildContext {
        endpoint_extra: None,
        dataset_formats: registry,
        models,
        run_rng_root: RngRoot::new(Some(RNG_SEED)),
        tokenizer,
        trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
        inline_message_lowerer: None,
        media_resolver: None,
        requires_raw_token_ids: false,
        requires_inline_media: false,
        token_context_policy: TokenContextPolicy::None,
        consumes_system_message: false,
        load_timing: None,
        trace_window: TraceWindow::default(),
    };
    runtime
        .block_on(async move { build_file_dataset_with_format(&arm.spec, context).await })
        .unwrap_or_else(|error| panic!("{} load failed: {error}", arm.format))
        .0
}

/// Every arm: the default single-turn control, the `qualitative` skeleton, each
/// large-prompt SPEED-Bench throughput config, and the `mt_bench` parity control.
fn arms(directory: &Path) -> Vec<Arm> {
    let mut arms = Vec::with_capacity(3 + THROUGHPUT_WORDS.len());
    let single_turn = write_jsonl(directory, "single_turn.jsonl", &single_turn_rows());
    arms.push(Arm {
        format: "single_turn",
        spec: file_spec(single_turn, "single_turn", Map::new()),
        rows: SINGLE_TURN_ROWS,
        prompt_bytes: None,
    });
    // The qualitative split is the short-prompt one: its prompts are a sentence
    // or two, so it exercises the small end of the prepass sizing while mt_bench
    // exercises the separate prompt-list path as a control.
    let (qualitative, qualitative_bytes) = write_speed_bench_fixture(directory, "qualitative", 19);
    arms.push(Arm {
        format: "speed_bench_qualitative",
        spec: file_spec(qualitative, "speed_bench_qualitative", Map::new()),
        rows: skeleton_rows("qualitative"),
        prompt_bytes: Some(qualitative_bytes),
    });
    for &(config, words) in THROUGHPUT_WORDS {
        let (path, prompt_bytes) = write_speed_bench_fixture(directory, config, words);
        // The arm table lives for the whole process; leaking the composed id
        // keeps `format` a `&'static str` without threading an owned string
        // through every helper.
        let format: &'static str = Box::leak(format!("speed_bench_{config}").into_boxed_str());
        arms.push(Arm {
            format,
            spec: file_spec(path, format, Map::new()),
            rows: skeleton_rows(config),
            prompt_bytes: Some(prompt_bytes),
        });
    }
    let (mt_bench, mt_bench_bytes) = write_mt_bench_fixture(directory);
    arms.push(Arm {
        format: "mt_bench",
        spec: file_spec(mt_bench, "mt_bench", Map::new()),
        rows: MT_BENCH_ROWS,
        prompt_bytes: Some(mt_bench_bytes),
    });
    arms
}

type Map = serde_json::Map<String, Value>;

/// Authored rows in the mt_bench control fixture (the published file's 80
/// questions).
const MT_BENCH_ROWS: usize = 80;
/// Words per authored mt_bench turn: the published questions are a sentence or
/// two, so they exercise the small end of the prompt-list path.
const MT_BENCH_WORDS: usize = 35;

/// Data rows in one pinned SPEED-Bench skeleton, read from the embedded file so
/// the printed row count cannot drift from the fixture.
fn skeleton_rows(config: &str) -> usize {
    speed_bench_skeleton(config)
        .lines()
        .filter(|line| {
            let line = line.trim_end();
            !line.is_empty() && !line.starts_with('#')
        })
        .count()
}

/// Decode the production file-dataset spec for one fixture.
fn file_spec(path: PathBuf, format: &'static str, options: Map) -> FileDatasetSpec {
    let mut value = json!({
        "path": path,
        "format": format,
        "random_seed": RNG_SEED,
    });
    value["options"] = Value::Object(options);
    serde_json::from_value(value).expect("file dataset spec decodes")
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

fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn median_u128(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Stable fold over the whole loaded dataset: conversation/turn structure and
/// every segment the frozen store retains (kind, exact bytes, typed metadata).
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
    (0..SINGLE_TURN_ROWS)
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

/// Natural-English word cycle for the synthetic prompt bodies.
///
/// The words are ordinary prose vocabulary rather than one repeated phrase, so
/// the BPE merge pattern stays representative of natural text instead of
/// collapsing into a handful of long merges.
const PROMPT_WORDS: &[&str] = &[
    "the",
    "analysis",
    "requires",
    "careful",
    "attention",
    "to",
    "every",
    "detail",
    "because",
    "small",
    "changes",
    "can",
    "alter",
    "measured",
    "results",
    "across",
    "repeated",
    "trials",
    "and",
    "introduce",
    "noise",
    "that",
    "hides",
    "the",
    "real",
    "signal",
    "in",
    "throughput",
    "latency",
    "memory",
    "allocation",
    "patterns",
    "while",
    "the",
    "benchmark",
    "harness",
    "records",
    "each",
    "interval",
    "separately",
    "so",
    "regressions",
    "remain",
    "visible",
    "when",
    "workloads",
    "grow",
    "larger",
    "and",
    "prompts",
    "become",
    "longer",
    "than",
    "earlier",
    "fixtures",
    "assumed",
    "during",
    "initial",
    "calibration",
    "runs",
];

/// One synthetic resolved-prompt body with exactly `words` whitespace tokens.
fn content_with_words(row: usize, words: usize) -> String {
    let mut text = String::with_capacity(words * 7 + 16);
    text.push_str(&format!("row{row}"));
    let mut produced = 1;
    let mut cursor = row.wrapping_mul(31);
    while produced < words {
        text.push(' ');
        text.push_str(PROMPT_WORDS[cursor % PROMPT_WORDS.len()]);
        cursor += 7;
        produced += 1;
    }
    text
}

/// Write one config's local JSONL fixture from the embedded pinned skeleton.
///
/// Each skeleton row becomes one row with a single user message whose content
/// has the config's published words-per-row. The file name matches the pinned
/// split file name, so the explicit-format loader sees the same shape it sees
/// for the resolved cache.
fn write_speed_bench_fixture(directory: &Path, config: &str, words: usize) -> (PathBuf, usize) {
    let path = directory.join(format!("{config}.jsonl"));
    let mut buffer = String::new();
    let mut prompt_bytes = 0;
    let mut row = 0_usize;
    for line in speed_bench_skeleton(config).lines() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split('|');
        let question_id = fields.next().expect("skeleton row has a question id");
        let category = fields.next().expect("skeleton row has a category");
        let turns: usize = fields
            .next()
            .expect("skeleton row has a turn count")
            .parse()
            .expect("skeleton turn count is a number");
        let messages: Vec<Value> = (0..turns)
            .map(|turn| {
                let role = if turn % 2 == 0 { "user" } else { "assistant" };
                let content = content_with_words(row * 17 + turn, words);
                prompt_bytes += content.len();
                json!({
                    "role": role,
                    "content": content,
                })
            })
            .collect();
        let value = json!({
            "question_id": question_id,
            "category": category,
            "messages": messages,
        });
        buffer.push_str(&value.to_string());
        buffer.push('\n');
        row += 1;
    }
    std::fs::write(&path, buffer).expect("SPEED-Bench fixture");
    (path, prompt_bytes)
}

/// Write the mt_bench control fixture.
///
/// mt_bench is a prompt-list format, so its composer takes the bounded
/// prompt-list prepass rather than the SPEED-Bench row prepass. It is measured
/// as a control: a change to SPEED-Bench pool sizing must leave it at parity.
fn write_mt_bench_fixture(directory: &Path) -> (PathBuf, usize) {
    let path = directory.join("mt_bench.jsonl");
    let mut buffer = String::new();
    let mut prompt_bytes = 0;
    for row in 0..MT_BENCH_ROWS {
        let first = content_with_words(row * 2, MT_BENCH_WORDS);
        let second = content_with_words(row * 2 + 1, MT_BENCH_WORDS);
        prompt_bytes += first.len() + second.len();
        let value = json!({
            "question_id": format!("mt-bench-{row}"),
            "prompt": [first, second],
        });
        buffer.push_str(&value.to_string());
        buffer.push('\n');
    }
    std::fs::write(&path, buffer).expect("mt_bench fixture");
    (path, prompt_bytes)
}

/// The pinned skeleton fixture for `config`, embedded so the bench never reads
/// the published dataset at run time.
fn speed_bench_skeleton(config: &str) -> &'static str {
    match config {
        "qualitative" => include_str!("fixtures/speed_bench/qualitative.skeleton"),
        "throughput_1k" => include_str!("fixtures/speed_bench/throughput_1k.skeleton"),
        "throughput_2k" => include_str!("fixtures/speed_bench/throughput_2k.skeleton"),
        "throughput_8k" => include_str!("fixtures/speed_bench/throughput_8k.skeleton"),
        "throughput_16k" => include_str!("fixtures/speed_bench/throughput_16k.skeleton"),
        "throughput_32k" => include_str!("fixtures/speed_bench/throughput_32k.skeleton"),
        "throughput_100k" => include_str!("fixtures/speed_bench/throughput_100k.skeleton"),
        other => panic!("no pinned SPEED-Bench skeleton for {other}"),
    }
}
