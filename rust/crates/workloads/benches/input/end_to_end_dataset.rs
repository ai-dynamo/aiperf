// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end dataset-load receipt: one resolved dataset source -> ready
//! runtime dataset, measured as a single interval, for every dataset format
//! id this build registers.
//!
//! The measured region is the production entry point for the format's own
//! source kind. One call runs the whole path:
//!
//! ```text
//! source decode -> compose_config -> registry get/detect
//!   -> DatasetLoader::load            (framing + row parse)
//!   -> Composer::compose              (per-format canonical composition)
//!   -> apply_common_contexts          (shared prompt/context interning)
//!   -> LayeredSegmentBuilder::freeze  (segment interning + arena freeze)
//!   -> Dataset::new_with_origin       (ready runtime dataset)
//! ```
//!
//! Three production entry points are used, one per source kind, because a
//! format's loader only accepts the source kind production gives it:
//!
//! * [`build_file_dataset_with_format`] — file/inline formats (the file-dataset
//!   adapter's own call, the `aiperf-workloads` dataset input module).
//! * [`build_public_dataset`] — the pinned SPEED-Bench ids, which resolve only
//!   from a `DatasetSource::HuggingFace` source plus the pinned cache.
//! * [`build_synthetic_dataset`] — the two synthetic ids, which require an
//!   inline marker source and a `SyntheticDatasetConfig`.
//!
//! There are no per-stage counters. The allocation probe and the stopwatch
//! bracket the single production call, so a fixture that stops traversing one
//! stage cannot hide the loss behind another stage: the whole path is in the
//! interval.
//!
//! The registry is composed exactly as production composes it — every built-in
//! format declaration linked into this executable — so public formats
//! (`hf_conversation`, ...), the loader-owned formats (`single_turn`, ...), and
//! the separately-crated formats (`hf_asr`, `exgentic`, `baseten_trace`) are
//! resolved through the same registry.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench input_end_to_end_dataset
//! ```
//!
//! One JSON line is printed per arm:
//!
//! ```text
//! {"arm":"single_turn","entry":"file","iterations":N,"allocation_count":..,
//!  "allocated_bytes":..,"nanoseconds":..,"rows":..,"conversations":..,
//!  "segments":..,"checksum":..}
//! ```
//!
//! `allocation_count`, `allocated_bytes`, and `nanoseconds` are the median of
//! the `iterations` measured passes. `AIPERF_BENCH_ITERATIONS` overrides the
//! iteration count.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::borrow::Cow;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use aiperf_core::endpoints::TokenContextPolicy;
use aiperf_core::model::exchange::{TextTokenizer, TokenizerResult};
use aiperf_core::protocol::protocol_dto::ModelsSpec;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::segment::ContentMetadata;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::TraceWindow;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;
use aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory;
use aiperf_workloads::dataset::synthesis::prompt_budget::PromptBudget;
use aiperf_workloads::input::dataset_builders::{
    FileDatasetBuildContext, SyntheticDatasetBuildContext, build_file_dataset_with_format,
    build_public_dataset, build_synthetic_dataset,
};
use aiperf_workloads::input::dataset_input::{
    FileDatasetSpec, PublicDatasetSpec, SyntheticDatasetSpec,
};
use arrow::array::{ArrayRef, Float64Array, Int64Array, ListArray, StringArray};
use arrow::datatypes::{DataType, Field, Int64Type, Schema};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};
use sha2::Digest;

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Process-global counting allocator for the measured interval.
#[global_allocator]
static ALLOCATOR: counting_allocator::CountingAllocator = counting_allocator::CountingAllocator;

/// Rows in each row-oriented fixture.
const ROWS: usize = 300;
/// Row-count multiplier for the three opaque-payload fixtures.
///
/// The default 300-row fixture is far below the corpus size at which a
/// whole-load wall-clock difference clears this measurement's minimum
/// detectable effect, so a real per-row saving can hide under noise. Setting
/// `AIPERF_BENCH_SCALE=N` multiplies the row count of `raw_payload`,
/// `sagemaker_data_capture` and `inputs_json` — the formats that carry a whole
/// authored request body per row — so the same production entry point can be
/// measured at a corpus size where the interval is meaningful. Every other arm
/// keeps its default fixture, so the scaled arms stay the only rows whose
/// absolute numbers are not comparable with an unscaled receipt. The value is
/// read once per process; both legs of an A/B must pass the same value.
fn scale() -> usize {
    std::env::var("AIPERF_BENCH_SCALE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(1)
}

/// Scaled row count for the opaque-payload fixtures.
fn scaled_rows() -> usize {
    ROWS * scale()
}
/// Multi-turn sessions in the generated fixture (three turns each).
const MULTI_TURN_SESSIONS: usize = 100;
/// Shards in each directory fixture.
const SHARDS: usize = 3;
/// Approximate literal prompt size per record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Run-wide verbatim system prompt applied to every conversation in the
/// interning arm. Realistic shared-prefix text, long enough that re-encoding
/// and re-interning it per conversation is visible in the interval.
const SYSTEM_PROMPT: &str = "You are a careful, helpful assistant operating in a \
production benchmark harness. Answer every request precisely, keep responses \
concise, and never invent facts. When the user asks for code, return complete \
compilable snippets with no placeholders. When the user asks for analysis, \
state assumptions explicitly and separate measured facts from inference. Follow \
the requested format exactly, preserve identifiers verbatim, and refuse steps \
that would compromise safety or data integrity.";
/// Authored turns per `hf_conversation` row.
const HF_MESSAGES_PER_ROW: usize = 4;
/// Fixed composition seed: every pass must load byte-identical content.
const RNG_SEED: u64 = 0x5EED;
/// Hash-block size for the trace fixtures.
const TRACE_BLOCK_SIZE: usize = 16;
/// Conversations the `synthetic` fixture generates.
const SYNTHETIC_ENTRIES: usize = 200;
/// Conversations the `synthetic_rankings` fixture generates.
const RANKINGS_ENTRIES: usize = 100;
/// Agent sessions in the Exgentic fixture (one loaded row each).
const EXGENTIC_SESSIONS: usize = 64;
/// Replayable LLM-call spans recorded per Exgentic session.
const EXGENTIC_SPANS_PER_SESSION: usize = 6;
/// Authored messages per Exgentic span.
const EXGENTIC_MESSAGES_PER_SPAN: usize = 8;
/// Rows in the ASR fixture.
const ASR_ROWS: usize = 256;
/// ASR clips are one second of 16 kHz mono PCM16.
const ASR_SAMPLE_RATE: u32 = 16_000;
/// ASR fixture transcription.
const ASR_TRANSCRIPTION: &str = "a man said that in the middle of the night the door opened";
/// Baseten capture sessions.
const BASETEN_SESSIONS: usize = 20;
/// Baseten capture turns per session.
const BASETEN_TURNS_PER_SESSION: usize = 20;
/// `h_cua_perf` trajectories in the fixture trace.
const H_CUA_TRAJECTORIES: usize = 16;
/// Requests per `h_cua_perf` trajectory.
const H_CUA_REQUESTS_PER_TRAJECTORY: usize = 4;
/// Authored records in the `h_cua_perf` fixture trace: one per trajectory
/// request. The writer asserts it emits exactly this many records, and the arm
/// reports it as `rows`, so the declared count cannot drift from the fixture.
const H_CUA_RECORDS: usize = H_CUA_TRAJECTORIES * H_CUA_REQUESTS_PER_TRAJECTORY;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: u32 = 15;
/// Warmup passes, so first-touch page faults and lazily built tables are warm.
const WARMUP_PASSES: u32 = 3;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown end_to_end_dataset argument");
    }
    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    // The pinned SPEED-Bench resolver reads its cache from
    // `<AIPERF_DATASET_CACHE_DIR>/speed-bench/v1.1`, so point it at the fixture
    // directory before any dataset call and pre-stage every pinned config.
    // SAFETY: this runs before any thread is spawned (the runtime is built
    // below), so no concurrent environment access is possible.
    unsafe {
        std::env::set_var(
            "AIPERF_DATASET_CACHE_DIR",
            directory.path().join("dataset-cache"),
        );
    }
    pre_stage_speed_bench_cache(&directory.path().join("dataset-cache/speed-bench/v1.1"));

    let registry = builtin_registry();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "bench-model"}],
    }))
    .expect("benchmark model spec decodes");
    let tokenizer = TiktokenTokenizer::builtin();
    // Calibration-only one-time-cost probes. Each mode runs in a fresh process
    // and times exactly one first-use derivation, so a cold build's one-time
    // cost can be attributed without instrumenting the production path. They
    // are inert unless `AIPERF_BENCH_PROFILE` names a mode.
    if let Ok(mode) = std::env::var("AIPERF_BENCH_PROFILE") {
        profile_one_time_cost(&mode, &tokenizer);
        return;
    }
    let timing = TimingTokenizer::new(TiktokenTokenizer::builtin());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");

    // Arm inventory: a driver that measures one arm per process must discover
    // the arm list from the built binary rather than keep a hand-written copy
    // that can drift from the fixtures.
    if env_flag("AIPERF_BENCH_LIST_ARMS") {
        let inventory: Vec<serde_json::Value> = arms(directory.path())
            .iter()
            .map(|arm| {
                json!({
                    "arm": arm.label,
                    "rows": arm.rows,
                    "fixture_bytes": arm.fixture_bytes(),
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string(&inventory).expect("arm inventory serializes")
        );
        return;
    }

    // Cold mode: measure the FIRST build in this process separately from the
    // builds that follow it. The branch's linear-time encoder derives its
    // token-bytes -> id rank table on the first `encode` of the process, so a
    // warmup pass would absorb that one-time cost before any measurement and
    // make a cold run indistinguishable from a warm one. This mode therefore
    // runs no warmup: iteration 0 is the cold sample and iterations 1..N are
    // the warm samples from the same process. One process must be launched per
    // arm for the cold sample to be genuinely first.
    if env_flag("AIPERF_BENCH_COLD") {
        let selected = std::env::var("AIPERF_BENCH_ARM")
            .expect("AIPERF_BENCH_COLD requires AIPERF_BENCH_ARM so exactly one arm is measured");
        let all_arms = arms(directory.path());
        let arm = all_arms
            .iter()
            .find(|arm| arm.label == selected)
            .unwrap_or_else(|| panic!("unknown AIPERF_BENCH_ARM {selected}"));
        measure_cold(&runtime, &registry, &models, &tokenizer, arm, iterations);
        return;
    }

    // `AIPERF_BENCH_ARM` selects one warm arm so an A/B comparison pays for the
    // arm under test rather than every registered format. Unset runs them all.
    // A selected label that matches no arm is a mistake in the harness, not an
    // empty measurement: the cold path already refuses it, and skipping every
    // arm here would exit 0 and record an empty run as a success.
    let selected = std::env::var("AIPERF_BENCH_ARM").ok();
    let all_arms = arms(directory.path());
    if let Some(selected) = selected.as_deref() {
        assert!(
            all_arms.iter().any(|arm| arm.label == selected),
            "unknown AIPERF_BENCH_ARM {selected}"
        );
    }
    for arm in all_arms {
        if selected
            .as_deref()
            .is_some_and(|selected| selected != arm.label)
        {
            continue;
        }
        measure(
            &runtime, &registry, &models, &tokenizer, &timing, &arm, iterations,
        );
    }
}

/// Whether an `AIPERF_BENCH_*` switch is set to `1`.
fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| value == "1")
}

/// Time one first-use derivation in a fresh process.
///
/// `corpus` times the first tokenization of the embedded Shakespeare corpus,
/// which is the one-time cost every corpus-driven format pays on its first
/// build. `corpus_fast` publishes the linear-time encoder first, so the same
/// tokenization runs on the warm path and the two numbers separate the corpus
/// work from the encoder's own one-time setup. `rank` times the rank-table walk
/// alone: the first `warm_encode_path` call only records reuse, the second
/// derives the table.
fn profile_one_time_cost(mode: &str, tokenizer: &TiktokenTokenizer) {
    match mode {
        "corpus" => {
            let started = Instant::now();
            let tokens = aiperf_workloads::dataset::synthesis::tokenize_sonnet_corpus(tokenizer)
                .expect("the embedded corpus tokenizes");
            println!(
                "{{\"profile\":\"corpus\",\"nanoseconds\":{},\"tokens\":{}}}",
                started.elapsed().as_nanos(),
                tokens.len()
            );
        }
        "corpus_fast" => {
            tokenizer.warm_encode_path();
            tokenizer.warm_encode_path();
            let started = Instant::now();
            let tokens = aiperf_workloads::dataset::synthesis::tokenize_sonnet_corpus(tokenizer)
                .expect("the embedded corpus tokenizes");
            println!(
                "{{\"profile\":\"corpus_fast\",\"nanoseconds\":{},\"tokens\":{}}}",
                started.elapsed().as_nanos(),
                tokens.len()
            );
        }
        "rank" => {
            tokenizer.warm_encode_path();
            let started = Instant::now();
            tokenizer.warm_encode_path();
            println!(
                "{{\"profile\":\"rank\",\"nanoseconds\":{}}}",
                started.elapsed().as_nanos()
            );
        }
        "corpus_overhead" => {
            // Chunking + rayon fan-out + result collection, with encoding
            // reduced to a constant, so the corpus cost that is not the
            // encoder is visible on its own.
            //
            // The embedded corpus takes the build-time precomputed chunk list,
            // so measuring it here would report the lookup and skip the
            // chunking this profile exists to isolate. One prepended line keeps
            // the body off the embedded path, so the runtime chunker runs and
            // the cost stays measurable; the extra line is negligible against
            // the ~5 MB body.
            struct NoopTokenizer;
            impl TextTokenizer for NoopTokenizer {
                fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
                    Ok(vec![0])
                }
                fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
                    Ok(String::new())
                }
                fn bos_token_id(&self) -> Option<u32> {
                    None
                }
                fn eos_token_id(&self) -> Option<u32> {
                    None
                }
                fn name(&self) -> &str {
                    "noop"
                }
            }
            let mut body = String::with_capacity(
                aiperf_workloads::dataset::synthesis::SHAKESPEARE_CORPUS.len() + 32,
            );
            body.push_str("one prepended line\n");
            body.push_str(aiperf_workloads::dataset::synthesis::SHAKESPEARE_CORPUS);
            let started = Instant::now();
            let tokens = aiperf_workloads::dataset::synthesis::tokenize_corpus_chunked(
                &body,
                &NoopTokenizer,
            )
            .expect("the perturbed corpus chunks");
            println!(
                "{{\"profile\":\"corpus_overhead\",\"nanoseconds\":{},\"tokens\":{}}}",
                started.elapsed().as_nanos(),
                tokens.len()
            );
        }
        "encode_ab" => {
            // Slow vs fast encode of the same 200 KiB text, so the encoder's
            // own cost is separated from the corpus chunking/parallelism
            // overhead. 200 KiB stays below the tokenizer's inline-derivation
            // bound, so the first pass is the pinned path.
            let corpus = aiperf_workloads::dataset::synthesis::SHAKESPEARE_CORPUS;
            let mut end = 200_000.min(corpus.len());
            while end > 0 && !corpus.is_char_boundary(end) {
                end -= 1;
            }
            let text = &corpus[..end];
            let started = Instant::now();
            let slow = tokenizer.encode(text).expect("the slow path encodes");
            let slow_ns = started.elapsed().as_nanos();
            tokenizer.warm_encode_path();
            tokenizer.warm_encode_path();
            let started = Instant::now();
            let fast = tokenizer.encode(text).expect("the fast path encodes");
            let fast_ns = started.elapsed().as_nanos();
            assert_eq!(slow, fast, "the fast and slow encoders disagree");
            println!(
                "{{\"profile\":\"encode_ab\",\"slow_ns\":{slow_ns},\"fast_ns\":{fast_ns},\
                 \"tokens\":{}}}",
                slow.len()
            );
        }
        other => panic!("unknown AIPERF_BENCH_PROFILE {other}"),
    }
}

/// Measure the first build in a fresh process (cold) and the builds that
/// follow it in the same process (warm), printing both on one line.
///
/// No warmup runs before the cold sample: the cost under test is paid on the
/// first `encode` of the process, so any prior pass would hide it.
fn measure_cold(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    models: &ModelsSpec,
    tokenizer: &TiktokenTokenizer,
    arm: &Arm,
    warm_iterations: u32,
) {
    // Allocation receipt for the cold build. The probe's two shared counter
    // updates per allocation serialize across threads, so a probe-enabled pass
    // must never be timed: this mode runs instead of the timing loop, in its
    // own fresh process, and its first build is still the process's first.
    if env_flag("AIPERF_BENCH_ALLOC") {
        measure_cold_allocations(runtime, registry, models, tokenizer, arm, warm_iterations);
        return;
    }
    let mut cold_nanoseconds = 0_u128;
    let mut expected: Option<(u64, usize, usize)> = None;
    let mut warm = Vec::with_capacity(usize::try_from(warm_iterations).unwrap_or(0));
    for _ in 0..=warm_iterations {
        let started = Instant::now();
        let dataset = build(runtime, registry, models, tokenizer, arm);
        let elapsed = started.elapsed().as_nanos();
        let observed = (
            dataset_checksum(&dataset),
            dataset.conversations().len(),
            dataset.segments().len(),
        );
        assert!(
            observed.1 > 0,
            "{} produced no conversations; the fixture did not traverse the load",
            arm.label
        );
        match expected {
            None => {
                cold_nanoseconds = elapsed;
                expected = Some(observed);
            }
            Some(expected) => {
                assert_eq!(
                    observed, expected,
                    "{} loaded content drifted after the cold pass",
                    arm.label
                );
                warm.push(elapsed);
            }
        }
    }
    let (checksum, conversations, segments) = expected.expect("the cold pass established content");
    let warm_nanoseconds = median_u128(&mut warm);
    println!(
        "{{\"arm\":\"{}\",\"mode\":\"cold\",\"cold_nanoseconds\":{cold_nanoseconds},\
         \"warm_nanoseconds\":{warm_nanoseconds},\"warm_iterations\":{warm_iterations},\
         \"rows\":{},\"fixture_bytes\":{},\"conversations\":{conversations},\"segments\":{segments},\
         \"checksum\":{checksum}}}",
        arm.label,
        arm.rows,
        arm.fixture_bytes()
    );
}

/// Cold-build allocation receipt: one probe-enabled first build (the process's
/// first, so it is the cold sample) plus `warm_iterations` probe-enabled warm
/// builds, printed on one line.
///
/// Allocation counts are the primary instrument for a one-time-cost question:
/// a first-use derivation that allocates shows up here even when wall clock is
/// too noisy to separate it. Nothing is timed in this mode.
fn measure_cold_allocations(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    models: &ModelsSpec,
    tokenizer: &TiktokenTokenizer,
    arm: &Arm,
    warm_iterations: u32,
) {
    let probe = counting_allocator::AllocationProbe::start();
    let dataset = build(runtime, registry, models, tokenizer, arm);
    let cold = probe.finish();
    // The checksum walk allocates; it runs after the probe interval closes.
    let expected = (
        dataset_checksum(&dataset),
        dataset.conversations().len(),
        dataset.segments().len(),
    );
    assert!(
        expected.1 > 0,
        "{} produced no conversations; the fixture did not traverse the load",
        arm.label
    );
    drop(dataset);

    let mut warm_counts = Vec::with_capacity(usize::try_from(warm_iterations).unwrap_or(0));
    let mut warm_bytes = Vec::with_capacity(usize::try_from(warm_iterations).unwrap_or(0));
    for _ in 0..warm_iterations {
        let probe = counting_allocator::AllocationProbe::start();
        let dataset = build(runtime, registry, models, tokenizer, arm);
        let sample = probe.finish();
        let observed = (
            dataset_checksum(&dataset),
            dataset.conversations().len(),
            dataset.segments().len(),
        );
        assert_eq!(
            observed, expected,
            "{} loaded content drifted after the cold allocation pass",
            arm.label
        );
        warm_counts.push(sample.allocation_count);
        warm_bytes.push(sample.allocated_bytes);
    }
    let warm_allocation_count = median_u64(&mut warm_counts);
    let warm_allocated_bytes = median_u64(&mut warm_bytes);
    let (checksum, conversations, segments) = expected;
    println!(
        "{{\"arm\":\"{}\",\"mode\":\"cold-alloc\",\
         \"cold_allocation_count\":{},\"cold_allocated_bytes\":{},\
         \"warm_allocation_count\":{warm_allocation_count},\
         \"warm_allocated_bytes\":{warm_allocated_bytes},\
         \"warm_iterations\":{warm_iterations},\"rows\":{},\"fixture_bytes\":{},\
         \"conversations\":{conversations},\"segments\":{segments},\
         \"checksum\":{checksum}}}",
        arm.label,
        cold.allocation_count,
        cold.allocated_bytes,
        arm.rows,
        arm.fixture_bytes()
    );
}

/// The production registry: every built-in format declaration linked into this
/// executable, applied in the same stable order production applies them.
fn builtin_registry() -> LoaderRegistry {
    aiperf_workloads::dataset::link();
    LoaderRegistry::with_builtin_formats().expect("built-in dataset formats register")
}

/// Which production entry point builds this arm's dataset.
enum Entry {
    /// File/inline source through `build_file_dataset_with_format`.
    File(FileDatasetSpec),
    /// Remote source through `build_public_dataset` (pinned SPEED-Bench ids).
    Public(PublicDatasetSpec),
    /// Inline marker + synthetic config through `build_synthetic_dataset`.
    Synthetic {
        spec: SyntheticDatasetSpec,
        rankings: bool,
    },
}

/// One measured arm: a resolved source plus the composition options a real run
/// would author for that format.
struct Arm {
    /// Label printed on this arm's line.
    label: &'static str,
    /// Production entry point for this arm's source kind.
    entry: Entry,
    /// Authored records the fixture feeds.
    rows: usize,
    /// `requires_raw_token_ids`, set only for the token-native raw-payload arm.
    requires_raw_token_ids: bool,
    /// Non-default configuration this arm needs for the change under test to
    /// be reachable. Printed on the arm's line so the receipt states it.
    gating: Option<&'static str>,
}

impl Arm {
    fn file(label: &'static str, spec: FileDatasetSpec, rows: usize) -> Self {
        Self {
            label,
            entry: Entry::File(spec),
            rows,
            requires_raw_token_ids: false,
            gating: None,
        }
    }

    /// Authored bytes in this arm's fixture, so a receipt states the corpus
    /// size it was measured at instead of leaving it to be inferred from the
    /// row count. Zero for arms whose source is not a local file.
    fn fixture_bytes(&self) -> u64 {
        match &self.entry {
            Entry::File(spec) => spec.path.as_deref().map(source_bytes).unwrap_or(0),
            Entry::Public(_) | Entry::Synthetic { .. } => 0,
        }
    }
}

/// Total authored bytes in a fixture source: one file, or every file under a
/// sharded directory.
fn source_bytes(path: &Path) -> u64 {
    let metadata = std::fs::metadata(path).expect("fixture source exists");
    if metadata.is_file() {
        return metadata.len();
    }
    let mut total = 0;
    let mut stack = vec![path.to_path_buf()];
    while let Some(directory) = stack.pop() {
        for entry in std::fs::read_dir(directory).expect("fixture directory") {
            let entry = entry.expect("fixture entry");
            let metadata = entry.metadata().expect("fixture entry metadata");
            if metadata.is_dir() {
                stack.push(entry.path());
            } else {
                total += metadata.len();
            }
        }
    }
    total
}

/// The real tokenizer, wrapped so one pass reports how much of the whole path
/// its `encode` calls account for.
///
/// The measured end-to-end iterations use the plain tokenizer; this wrapper is
/// used only for the single attribution pass, so the reported delta is not
/// distorted by the per-call timer. Every method that affects encoding
/// behavior is forwarded. `create_encoder` is deliberately not forwarded,
/// because its doc forbids a wrapper that overrides `encode` from forwarding
/// it. `create_preparation_counts` is forwarded, because its own condition is
/// that `count` delegate unchanged — and it does: this wrapper overrides
/// neither `count` nor the value `encode` returns, it only times and counts the
/// call. Withholding it would make the attribution pass report the uncached
/// call count and hide the very reuse it exists to show.
struct TimingTokenizer {
    inner: TiktokenTokenizer,
    nanos: AtomicU64,
    calls: AtomicU64,
}

impl TimingTokenizer {
    fn new(inner: TiktokenTokenizer) -> Self {
        Self {
            inner,
            nanos: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        }
    }

    /// Reset and read the accumulated encode time and call count.
    fn take(&self) -> (u64, u64) {
        (
            self.nanos.swap(0, Ordering::Relaxed),
            self.calls.swap(0, Ordering::Relaxed),
        )
    }
}

impl TextTokenizer for TimingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let started = Instant::now();
        let result = self.inner.encode(text);
        self.nanos
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        result
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        self.inner.decode(token_ids)
    }

    fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        self.inner.decode_lossy(token_ids)
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    fn vocab_size(&self) -> Option<u32> {
        self.inner.vocab_size()
    }

    fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
        self.inner.allowed_random_token_ids()
    }

    fn all_decodable_token_ids(&self) -> Option<Arc<[u32]>> {
        self.inner.all_decodable_token_ids()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn corpus_cache_key(&self) -> Option<Cow<'static, str>> {
        self.inner.corpus_cache_key()
    }

    fn create_preparation_counts(
        &self,
    ) -> Option<aiperf_core::model::exchange::PreparedContentCounts<'_>> {
        self.inner.create_preparation_counts()
    }
}

/// Warm up, then measure `iterations` complete loads of one arm and print its
/// line.
fn measure(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    models: &ModelsSpec,
    tokenizer: &TiktokenTokenizer,
    timing: &TimingTokenizer,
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

    let capacity = usize::try_from(iterations).expect("iteration count fits in usize");
    let mut allocation_counts = Vec::with_capacity(capacity);
    let mut allocated_bytes = Vec::with_capacity(capacity);
    let mut nanoseconds = Vec::with_capacity(capacity);
    for iteration in 0..iterations {
        let probe = counting_allocator::AllocationProbe::start();
        let started = Instant::now();
        let dataset = build(runtime, registry, models, tokenizer, arm);
        let elapsed = started.elapsed().as_nanos();
        let sample = probe.finish();
        // The checksum walk allocates; it runs after the probe interval closes.
        let observed = (
            dataset_checksum(&dataset),
            dataset.conversations().len(),
            dataset.segments().len(),
        );
        assert_eq!(
            observed,
            (expected_checksum, expected_conversations, expected_segments),
            "{} loaded content drifted on iteration {iteration}",
            arm.label
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
        nanoseconds.push(elapsed);
    }

    let allocation_count = median_u64(&mut allocation_counts);
    let allocated_bytes = median_u64(&mut allocated_bytes);
    let nanoseconds = median_u128(&mut nanoseconds);

    // One attribution pass with the timer-wrapped real tokenizer. This is not
    // part of the measured delta; it reports how much of the whole path the
    // tokenizer's own `encode` calls account for on this fixture.
    let _ = timing.take();
    let attribution_started = Instant::now();
    let attribution_dataset = build(runtime, registry, models, timing, arm);
    let attribution_total = attribution_started.elapsed().as_nanos();
    let (tokenizer_nanos, tokenizer_calls) = timing.take();
    assert_eq!(
        (
            dataset_checksum(&attribution_dataset),
            attribution_dataset.conversations().len(),
            attribution_dataset.segments().len(),
        ),
        (expected_checksum, expected_conversations, expected_segments),
        "{} loaded different content under the attribution tokenizer",
        arm.label
    );
    let tokenizer_share_pct = if attribution_total == 0 {
        0.0
    } else {
        tokenizer_nanos as f64 / attribution_total as f64 * 100.0
    };

    let entry = match &arm.entry {
        Entry::File(_) => "file",
        Entry::Public(_) => "public",
        Entry::Synthetic { .. } => "synthetic",
    };
    let gating = arm
        .gating
        .map(|gating| format!(",\"gating\":\"{gating}\""))
        .unwrap_or_default();
    println!(
        "{{\"arm\":\"{}\",\"entry\":\"{entry}\",\"iterations\":{iterations},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"nanoseconds\":{nanoseconds},\"rows\":{},\"conversations\":{expected_conversations},\
         \"segments\":{expected_segments},\"checksum\":{expected_checksum},\
         \"tokenizer_nanoseconds\":{tokenizer_nanos},\"tokenizer_calls\":{tokenizer_calls},\
         \"tokenizer_share_pct\":{tokenizer_share_pct:.3}{gating}}}",
        arm.label, arm.rows
    );
}

/// Run one complete production load for this arm.
fn build(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    models: &ModelsSpec,
    tokenizer: &dyn TextTokenizer,
    arm: &Arm,
) -> Dataset {
    match &arm.entry {
        Entry::File(spec) => {
            let context = FileDatasetBuildContext {
                endpoint_extra: None,
                dataset_formats: registry,
                models,
                run_rng_root: RngRoot::new(Some(RNG_SEED)),
                tokenizer,
                trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
                inline_message_lowerer: None,
                media_resolver: None,
                requires_raw_token_ids: arm.requires_raw_token_ids,
                requires_inline_media: false,
                token_context_policy: TokenContextPolicy::None,
                consumes_system_message: false,
                load_timing: None,
                trace_window: TraceWindow::default(),
            };
            runtime
                .block_on(async move { build_file_dataset_with_format(spec, context).await })
                .unwrap_or_else(|error| panic!("{} load failed: {error}", arm.label))
                .0
        }
        Entry::Public(spec) => runtime
            .block_on(async {
                build_public_dataset(
                    registry,
                    spec,
                    models,
                    RngRoot::new(Some(RNG_SEED)),
                    tokenizer,
                    false,
                    false,
                    TokenContextPolicy::None,
                    false,
                    None,
                    None,
                    None,
                    &aiperf_workloads::dataset::loader::AcquisitionPolicy::default(),
                )
                .await
            })
            .unwrap_or_else(|error| panic!("{} load failed: {error}", arm.label)),
        Entry::Synthetic { spec, rankings } => {
            let context = SyntheticDatasetBuildContext {
                cancellation: None,
                dataset_formats: registry,
                models,
                rng_root: RngRoot::new(Some(RNG_SEED)),
                tokenizer,
                rankings: *rankings,
                media_generator_factory: Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
                prompt_budget: PromptBudget::default(),
                requires_raw_token_ids: false,
                token_context_policy: TokenContextPolicy::None,
                load_timing: None,
            };
            runtime
                .block_on(async move { build_synthetic_dataset(spec, context).await })
                .unwrap_or_else(|error| panic!("{} load failed: {error}", arm.label))
        }
    }
}

/// Every registered dataset format id, in registration order, with a fixture
/// shaped the way that format's loader and composer read it.
///
/// The two extra arms after the ids are configurations a stage receipt was
/// measured under and that the default arm does not reach.
fn arms(directory: &Path) -> Vec<Arm> {
    let single_turn = write_jsonl(directory, "single_turn.jsonl", &single_turn_rows());
    let multi_turn = write_jsonl(directory, "multi_turn.jsonl", &multi_turn_rows());
    let random_pool = write_sharded_jsonl(directory, "random_pool", &random_pool_rows());
    let raw_payload = write_sharded_jsonl(directory, "raw_payload", &raw_payload_rows());
    let raw_payload_token_native = write_sharded_jsonl(
        directory,
        "raw_payload_token_native",
        &raw_payload_token_native_rows(),
    );
    let mooncake = write_jsonl(directory, "mooncake_trace.jsonl", &mooncake_rows());
    let bailian = write_jsonl(directory, "bailian_trace.jsonl", &bailian_rows());
    let sagemaker = write_sharded_jsonl(directory, "sagemaker_data_capture", &sagemaker_rows());
    let inputs_json = write_file(directory, "inputs.json", inputs_json_document());
    let burst = write_file(directory, "burst_gpt.csv", burst_csv());
    let accuracy = write_jsonl(directory, "accuracy.jsonl", &accuracy_fixture());
    let sharegpt = write_jsonl(directory, "sharegpt.jsonl", &sharegpt_fixture());
    let hf_instruction = write_jsonl(
        directory,
        "hf_instruction_response.jsonl",
        &hf_instruction_fixture(),
    );
    let hf_conversation = write_jsonl(directory, "hf_conversation.jsonl", &hf_conversation_rows());
    let hf_auto = write_jsonl(directory, "hf_auto.jsonl", &hf_auto_fixture());
    let mt_bench = write_jsonl(directory, "mt_bench.jsonl", &mt_bench_fixture());
    let mmvu = write_jsonl(directory, "mmvu.jsonl", &mmvu_fixture());
    let spec_bench = write_jsonl(directory, "spec_bench.jsonl", &spec_bench_fixture());
    let mooncake_hf = write_jsonl(directory, "mooncake_hf.jsonl", &mooncake_hf_fixture());
    let h_cua = write_h_cua_perf_fixture(directory);
    let hf_asr = write_jsonl(directory, "hf_asr.jsonl", &hf_asr_rows());
    let exgentic = write_jsonl(directory, "exgentic.jsonl", &exgentic_rows());
    let baseten = write_baseten_fixture(directory);

    vec![
        Arm {
            label: "synthetic_rankings",
            entry: Entry::Synthetic {
                spec: synthetic_spec(RANKINGS_ENTRIES, true),
                rankings: true,
            },
            rows: RANKINGS_ENTRIES,
            requires_raw_token_ids: false,
            gating: None,
        },
        Arm {
            label: "synthetic",
            entry: Entry::Synthetic {
                spec: synthetic_spec(SYNTHETIC_ENTRIES, false),
                rankings: false,
            },
            rows: SYNTHETIC_ENTRIES,
            requires_raw_token_ids: false,
            gating: None,
        },
        Arm::file(
            "single_turn",
            file_spec(single_turn.clone(), "single_turn", Map::new(), None),
            ROWS,
        ),
        Arm::file(
            "multi_turn",
            file_spec(multi_turn, "multi_turn", Map::new(), None),
            MULTI_TURN_SESSIONS,
        ),
        Arm::file(
            "mooncake_trace",
            file_spec(
                mooncake,
                "mooncake_trace",
                options(&[("block_size", Value::from(TRACE_BLOCK_SIZE as u64))]),
                None,
            ),
            ROWS,
        ),
        Arm::file(
            "sagemaker_data_capture",
            file_spec(sagemaker, "sagemaker_data_capture", Map::new(), None),
            scaled_rows(),
        ),
        Arm::file(
            "bailian_trace",
            file_spec(
                bailian,
                "bailian_trace",
                options(&[("block_size", Value::from(TRACE_BLOCK_SIZE as u64))]),
                None,
            ),
            ROWS,
        ),
        Arm::file(
            "burst_gpt_trace",
            file_spec(burst, "burst_gpt_trace", Map::new(), None),
            ROWS,
        ),
        Arm::file(
            "random_pool",
            with_entries(
                file_spec(random_pool, "random_pool", Map::new(), None),
                ROWS,
            ),
            ROWS,
        ),
        Arm::file(
            "inputs_json",
            file_spec(inputs_json, "inputs_json", Map::new(), None),
            scaled_rows(),
        ),
        Arm::file(
            "raw_payload",
            file_spec(raw_payload, "raw_payload", Map::new(), None),
            scaled_rows(),
        ),
        Arm::file(
            "accuracy",
            file_spec(accuracy, "accuracy", Map::new(), None),
            ROWS,
        ),
        Arm::file(
            "sharegpt",
            file_spec(sharegpt, "sharegpt", Map::new(), None),
            ROWS,
        ),
        Arm::file(
            "hf_instruction_response",
            file_spec(
                hf_instruction,
                "hf_instruction_response",
                options(&[("prompt_column", Value::from("instruction"))]),
                None,
            ),
            ROWS,
        ),
        Arm::file(
            "hf_conversation",
            file_spec(
                hf_conversation.clone(),
                "hf_conversation",
                options(&[
                    ("conversation_column", Value::from("messages")),
                    ("multi_turn", Value::from(true)),
                ]),
                None,
            ),
            ROWS,
        ),
        // Measurement-only arm for `hf_conversation`'s default single-turn
        // configuration (no `multi_turn`): same fixture, first user message
        // only. Present identically in both measured legs; not a production
        // source change.
        Arm::file(
            "hf_conversation_single_turn",
            file_spec(
                hf_conversation,
                "hf_conversation",
                options(&[("conversation_column", Value::from("messages"))]),
                None,
            ),
            ROWS,
        ),
        Arm::file("hf", file_spec(hf_auto, "hf", Map::new(), None), ROWS),
        Arm::file(
            "mt_bench",
            file_spec(mt_bench, "mt_bench", Map::new(), None),
            ROWS,
        ),
        Arm::file("mmvu", file_spec(mmvu, "mmvu", Map::new(), None), ROWS),
        Arm::file(
            "spec_bench",
            file_spec(
                spec_bench,
                "spec_bench",
                options(&[("multi_turn", Value::from(true))]),
                None,
            ),
            ROWS,
        ),
        Arm {
            label: "speed_bench",
            entry: Entry::Public(speed_bench_spec("speed_bench", "qualitative")),
            rows: speed_bench_rows("qualitative"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm::file(
            "h_cua_perf",
            file_spec(h_cua, "h_cua_perf", Map::new(), None),
            H_CUA_RECORDS,
        ),
        Arm {
            label: "speed_bench_qualitative",
            entry: Entry::Public(speed_bench_spec("speed_bench_qualitative", "qualitative")),
            rows: speed_bench_rows("qualitative"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm {
            label: "speed_bench_throughput_1k",
            entry: Entry::Public(speed_bench_spec(
                "speed_bench_throughput_1k",
                "throughput_1k",
            )),
            rows: speed_bench_rows("throughput_1k"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm {
            label: "speed_bench_throughput_2k",
            entry: Entry::Public(speed_bench_spec(
                "speed_bench_throughput_2k",
                "throughput_2k",
            )),
            rows: speed_bench_rows("throughput_2k"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm {
            label: "speed_bench_throughput_8k",
            entry: Entry::Public(speed_bench_spec(
                "speed_bench_throughput_8k",
                "throughput_8k",
            )),
            rows: speed_bench_rows("throughput_8k"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm {
            label: "speed_bench_throughput_16k",
            entry: Entry::Public(speed_bench_spec(
                "speed_bench_throughput_16k",
                "throughput_16k",
            )),
            rows: speed_bench_rows("throughput_16k"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm {
            label: "speed_bench_throughput_32k",
            entry: Entry::Public(speed_bench_spec(
                "speed_bench_throughput_32k",
                "throughput_32k",
            )),
            rows: speed_bench_rows("throughput_32k"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm {
            label: "speed_bench_throughput_100k",
            entry: Entry::Public(speed_bench_spec(
                "speed_bench_throughput_100k",
                "throughput_100k",
            )),
            rows: speed_bench_rows("throughput_100k"),
            requires_raw_token_ids: false,
            gating: Some("pinned HuggingFace source + pre-staged resolver cache"),
        },
        Arm::file(
            "mooncake_hf",
            file_spec(mooncake_hf, "mooncake_hf", Map::new(), None),
            ROWS,
        ),
        Arm::file(
            "hf_asr",
            file_spec(hf_asr, "hf_asr", Map::new(), None),
            ASR_ROWS,
        ),
        Arm::file(
            "exgentic",
            file_spec(
                exgentic.clone(),
                "exgentic",
                options(&[("max_conversations", Value::from(EXGENTIC_SESSIONS as u64))]),
                None,
            ),
            EXGENTIC_SESSIONS,
        ),
        Arm::file(
            "exgentic_v2",
            file_spec(
                exgentic,
                "exgentic_v2",
                options(&[("max_conversations", Value::from(EXGENTIC_SESSIONS as u64))]),
                None,
            ),
            EXGENTIC_SESSIONS,
        ),
        Arm::file(
            "baseten_trace",
            file_spec(baseten, "baseten_trace", Map::new(), None),
            BASETEN_SESSIONS * BASETEN_TURNS_PER_SESSION,
        ),
        // Extra arm: the same shape with a run-wide verbatim system prompt.
        // This configuration exercises shared-prompt interning: without it
        // `apply_common_contexts` has no shared prompt to intern, so the stage
        // win cannot appear in the interval.
        Arm {
            label: "single_turn_system_prompt",
            entry: Entry::File(file_spec(
                single_turn,
                "single_turn",
                Map::new(),
                Some(SYSTEM_PROMPT),
            )),
            rows: ROWS,
            requires_raw_token_ids: false,
            gating: Some("run-wide verbatim system prompt"),
        },
        // Extra arm: the same registered format with `requires_raw_token_ids`,
        // the only configuration that reaches `token_native_extra_body`
        // (the `aiperf-workloads` raw payload loader). The plain
        // `raw_payload` arm above never enters that branch.
        Arm {
            label: "raw_payload_token_native",
            entry: Entry::File(file_spec(
                raw_payload_token_native,
                "raw_payload",
                Map::new(),
                None,
            )),
            rows: ROWS,
            requires_raw_token_ids: true,
            gating: Some("requires_raw_token_ids (token-native extra body)"),
        },
    ]
}

type Map = serde_json::Map<String, Value>;

fn options(pairs: &[(&str, Value)]) -> Map {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), value.clone()))
        .collect()
}

/// Decode the production file-dataset spec for one fixture.
fn file_spec(
    path: PathBuf,
    format: &str,
    options: Map,
    system_prompt: Option<&str>,
) -> FileDatasetSpec {
    let mut value = json!({
        "path": path,
        "format": format,
        "random_seed": RNG_SEED,
    });
    value["options"] = Value::Object(options);
    if let Some(system_prompt) = system_prompt {
        value["system_prompt"] = Value::from(system_prompt);
    }
    serde_json::from_value(value).expect("file dataset spec decodes")
}

/// Set the `entries` bound on a decoded file spec (the random-pool
/// conversation count).
fn with_entries(mut spec: FileDatasetSpec, entries: usize) -> FileDatasetSpec {
    spec.entries = Some(entries);
    spec
}

/// Decode the production public-dataset spec for a pinned SPEED-Bench id.
fn speed_bench_spec(format: &str, config: &str) -> PublicDatasetSpec {
    serde_json::from_value(json!({
        "name": format,
        "format": format,
        "source": {
            "type": "hugging_face",
            "dataset": "nvidia/SPEED-Bench",
            "subset": config,
            "split": "test",
            "revision": "fa4e669bee2a4393c56aa8ed05a7c667897f9590",
        },
        "random_seed": RNG_SEED,
    }))
    .expect("public dataset spec decodes")
}

/// Decode the production synthetic spec, with real generated conversations.
fn synthetic_spec(entries: usize, rankings: bool) -> SyntheticDatasetSpec {
    let mut value = json!({
        "entries": entries,
        "random_seed": RNG_SEED,
        "prompts": {
            "isl": {"value": 512},
            "osl": {"value": 64},
        },
    });
    if rankings {
        value["rankings"] = json!({
            "passages": {"value": 10},
            "passage_tokens": {"value": 128},
            "query_tokens": {"value": 32},
        });
    }
    serde_json::from_value(value).expect("synthetic dataset spec decodes")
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
    write_file(directory, name, bytes.into_bytes())
}

/// Split `rows` across [`SHARDS`] JSONL shards under `directory/name/`.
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

fn raw_payload_rows() -> Vec<String> {
    (0..scaled_rows())
        .map(|index| {
            json!({
                "model": "bench-model",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": filler(index)}],
            })
            .to_string()
        })
        .collect()
}

/// Rows for the token-native arm: authored `token_ids` plus the sampling fields
/// `token_native_extra_body` keeps.
fn raw_payload_token_native_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            let token_ids: Vec<u64> = (0..512)
                .map(|offset| ((index * 512 + offset) % 50_000) as u64)
                .collect();
            json!({
                "token_ids": token_ids,
                "model": "bench-model",
                "temperature": 0.5,
                "top_p": 0.9,
                "max_tokens": 64,
                "sampling_params": {"temperature": 0.5, "top_p": 0.9, "max_tokens": 64},
                "request_id": format!("row-{index:04}"),
            })
            .to_string()
        })
        .collect()
}

fn mooncake_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            // One input length per session, so every turn of a session shares
            // the same hash-addressed prefix blocks and the block cache is
            // reused (the realistic prefix-cache shape).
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

/// Hash identities covering `input_length` tokens at [`TRACE_BLOCK_SIZE`].
fn hash_ids_for(base: usize, input_length: usize) -> Vec<i64> {
    let blocks = input_length.div_ceil(TRACE_BLOCK_SIZE);
    let base = (base as i64) * 1_000_000;
    (0..blocks).map(|offset| base + offset as i64).collect()
}

fn sagemaker_rows() -> Vec<String> {
    (0..scaled_rows())
        .map(|index| {
            let request = json!({
                "messages": [{"role": "user", "content": filler(index)}],
                "max_tokens": 64,
            });
            let response = json!({"usage": {"prompt_tokens": 512 + (index % 64)}});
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
    let per_session = scaled_rows() / 10;
    let sessions: Vec<Value> = (0..10)
        .map(|session| {
            let payloads: Vec<Value> = (0..per_session)
                .map(|payload| {
                    json!({
                        "model": "bench-model",
                        "max_tokens": 64,
                        "messages": [{
                            "role": "user",
                            "content": filler(session * per_session + payload),
                        }],
                    })
                })
                .collect();
            json!({"session_id": format!("session-{session}"), "payloads": payloads})
        })
        .collect();
    json!({"data": sessions}).to_string().into_bytes()
}

/// BurstGPT trace rows in the published six-column layout
/// (`Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type`,
/// `docs/tutorials/burst-gpt-trace.md`), one independent request per row.
///
/// The loader reads only the three token/timestamp columns, so the parsed
/// record is identical to a bare three-field row; the extra columns are what
/// the real trace carries, and they keep the measured CSV framing, header
/// detection and per-row lexing on records of a realistic width instead of
/// ~14-byte stubs.
fn burst_csv() -> Vec<u8> {
    let mut csv =
        String::from("Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n");
    for index in 0..ROWS {
        let request = 512 + (index % 64);
        let response = 64 + (index % 32);
        csv.push_str(&format!(
            "{:.4},gpt-4,{request},{response},{},chat\n",
            0.001 * (index as f64 + 1.0),
            request + response,
        ));
    }
    csv.into_bytes()
}

/// Accuracy problems: a prompt plus the task id that keys the result.
fn accuracy_fixture() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "prompt": filler(index),
                "task": "bench-task",
                "metadata": {"generation_size": 64},
            })
            .to_string()
        })
        .collect()
}

/// ShareGPT conversations: two human/gpt pairs per row.
fn sharegpt_fixture() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "conversations": [
                    {"from": "human", "value": filler(index)},
                    {"from": "gpt", "value": filler(index + 1)},
                    {"from": "human", "value": filler(index + 2)},
                    {"from": "gpt", "value": filler(index + 3)},
                ],
            })
            .to_string()
        })
        .collect()
}

/// Flat Hugging Face instruction/response rows.
fn hf_instruction_fixture() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "instruction": filler(index),
                "response": filler(index + 1),
            })
            .to_string()
        })
        .collect()
}

/// Arbitrary Hugging Face rows whose prompt/completion layout the auto
/// composer infers (a non-empty `messages` array selects the message arm).
fn hf_auto_fixture() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "messages": [
                    {"role": "user", "content": filler(index)},
                    {"role": "assistant", "content": filler(index + 1)},
                ],
            })
            .to_string()
        })
        .collect()
}

/// Authored messages per trajectory for the two conversation-shaped arms.
///
/// The default fixtures carry one assistant boundary, which cannot show a cost
/// that scales with trajectory depth. `AIPERF_BENCH_TURNS` sets the number of
/// assistant boundaries (so `2 * turns` messages) for `hf_conversation` and
/// `mooncake_hf` only; every other arm keeps its fixture. Absent or zero keeps
/// each arm's own shallow default (`default_messages`), and both arms then
/// generate the same rows as the default fixture.
///
/// That identity is what keeps a deep A/B honest: a base leg taken from an
/// unmodified checkout cannot express the switch. The base leg for a deep
/// comparison must therefore be built from the base revision plus this bench
/// file alone; with the variable unset the two legs produce the same fixture and
/// the same checksum, so the harness change is inert on its own and the only
/// difference under test is the loader.
fn conversation_messages(default_messages: usize) -> usize {
    std::env::var("AIPERF_BENCH_TURNS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|turns| *turns > 0)
        .map_or(default_messages, |turns| turns * 2)
}

fn hf_conversation_rows() -> Vec<String> {
    let messages_per_row = conversation_messages(HF_MESSAGES_PER_ROW);
    (0..ROWS)
        .map(|index| {
            let messages: Vec<Value> = (0..messages_per_row)
                .map(|turn| {
                    let role = if turn % 2 == 0 { "user" } else { "assistant" };
                    json!({"role": role, "content": filler(index * messages_per_row + turn)})
                })
                .collect();
            json!({"id": format!("row-{index:04}"), "messages": messages}).to_string()
        })
        .collect()
}

/// MT-Bench prompt lists.
fn mt_bench_fixture() -> Vec<String> {
    (0..ROWS)
        .map(|index| json!({"prompt": [filler(index), filler(index + 1)]}).to_string())
        .collect()
}

/// MMVU video questions: a question, choices, and one video reference.
fn mmvu_fixture() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            json!({
                "question": filler(index),
                "choices": {"A": "alpha", "B": "beta"},
                "video": "http://example.invalid/video.mp4",
            })
            .to_string()
        })
        .collect()
}

/// Spec-Bench turn lists.
fn spec_bench_fixture() -> Vec<String> {
    (0..ROWS)
        .map(|index| json!({"turns": [filler(index), filler(index + 1)]}).to_string())
        .collect()
}

/// Hugging Face trajectories mapped into recorded Mooncake replay.
///
/// Each assistant boundary records the whole prefix before it, so a trajectory
/// of `n` messages emits `n/2` records whose prefixes total O(n²) bytes. The
/// default two-message row cannot show that depth cost; `AIPERF_BENCH_TURNS`
/// deepens it (see [`conversation_messages`]).
///
/// The row stride is `messages_per_row / 2`, not `messages_per_row`, because
/// the default fixture packs two messages per row at stride one
/// (`filler(index)`, `filler(index + 1)`). At the default depth that
/// reproduces those exact indices, so an unset run generates the default
/// fixture rows.
fn mooncake_hf_fixture() -> Vec<String> {
    let messages_per_row = conversation_messages(2);
    let row_stride = messages_per_row / 2;
    (0..ROWS)
        .map(|index| {
            let messages: Vec<Value> = (0..messages_per_row)
                .map(|turn| {
                    let role = if turn % 2 == 0 { "user" } else { "assistant" };
                    json!({
                        "role": role,
                        "content": filler(index * row_stride + turn),
                    })
                })
                .collect();
            json!({
                "session_id": format!("session-{index}"),
                "messages": messages,
                "output_length": 64,
            })
            .to_string()
        })
        .collect()
}

/// In-memory JSONL fixture: rows of an embedded PCM16 WAV clip and a
/// transcription, the shape a Hugging Face `Audio` column produces.
fn hf_asr_rows() -> Vec<String> {
    let encoded = STANDARD.encode(wav_clip(ASR_SAMPLE_RATE as usize));
    (0..ASR_ROWS)
        .map(|index| {
            json!({
                "id": index,
                "audio": {
                    "bytes": encoded.as_str(),
                    "path": format!("clips/{index:05}.wav"),
                },
                "transcription": ASR_TRANSCRIPTION,
            })
            .to_string()
        })
        .collect()
}

/// One canonical PCM16 WAV clip with deterministic sample data.
fn wav_clip(samples: usize) -> Vec<u8> {
    let data_len = samples * 2;
    let align = 2_u32;
    let mut clip = Vec::with_capacity(44 + data_len);
    clip.extend_from_slice(b"RIFF");
    clip.extend_from_slice(
        &u32::try_from(36 + data_len)
            .expect("fixture clip fits the RIFF size field")
            .to_le_bytes(),
    );
    clip.extend_from_slice(b"WAVEfmt ");
    clip.extend_from_slice(&16_u32.to_le_bytes());
    clip.extend_from_slice(&1_u16.to_le_bytes());
    clip.extend_from_slice(&1_u16.to_le_bytes());
    clip.extend_from_slice(&ASR_SAMPLE_RATE.to_le_bytes());
    clip.extend_from_slice(&(ASR_SAMPLE_RATE * align).to_le_bytes());
    clip.extend_from_slice(
        &u16::try_from(align)
            .expect("block alignment fits u16")
            .to_le_bytes(),
    );
    clip.extend_from_slice(&16_u16.to_le_bytes());
    clip.extend_from_slice(b"data");
    clip.extend_from_slice(
        &u32::try_from(data_len)
            .expect("fixture clip fits the data size field")
            .to_le_bytes(),
    );
    for sample in 0..samples {
        let value = ((sample * 37) % 512) as i16 - 256;
        clip.extend_from_slice(&value.to_le_bytes());
    }
    clip
}

/// A recorded-trace shape: sessions of replayable spans whose attributes carry
/// system instructions, authored messages, tool definitions, usage counts and
/// request settings. v1 traces encode the message/tool columns as JSON strings
/// and v2 traces carry native arrays, so both encodings appear here.
fn exgentic_rows() -> Vec<String> {
    (0..EXGENTIC_SESSIONS)
        .map(|session| {
            let spans: Vec<Value> = (0..EXGENTIC_SPANS_PER_SESSION)
                .map(|span| exgentic_span(session, span))
                .collect();
            json!({
                "harness": "claude_code",
                "session_id": format!("trace-{session:03}"),
                "models": ["claude-opus-4-5"],
                "benchmark": "swebench",
                "spans": spans,
            })
            .to_string()
        })
        .collect()
}

fn exgentic_span(session: usize, span: usize) -> Value {
    let messages = exgentic_messages(session, span);
    let tools = exgentic_tools(session);
    // v1 stores the columns as JSON text; v2 stores native arrays.
    let encoded = span % 2 == 1;
    let message_column = if encoded {
        Value::String(serde_json::to_string(&messages).expect("encode messages"))
    } else {
        Value::Array(messages)
    };
    let tool_column = if encoded {
        Value::String(serde_json::to_string(&tools).expect("encode tools"))
    } else {
        Value::Array(tools)
    };
    json!({
        "type": "llm_call",
        "start_time": exgentic_timestamp(session * EXGENTIC_SPANS_PER_SESSION + span),
        "end_time": exgentic_timestamp(session * EXGENTIC_SPANS_PER_SESSION + span + 1),
        "status": {"code": 0},
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.usage.input_tokens": 1024 + (session * 31 + span * 7) as u64,
            "gen_ai.usage.output_tokens": 128 + (session + span) as u64,
            "gen_ai.request.max_tokens": 4096,
            "gen_ai.request.temperature": 0.2,
            "gen_ai.request.stop_sequences": ["</answer>"],
            "gen_ai.system_instructions": [{
                "type": "text",
                "content": exgentic_system_prompt(session),
            }],
            "gen_ai.input.messages": message_column,
            "gen_ai.tool.definitions": tool_column,
        },
    })
}

fn exgentic_messages(session: usize, span: usize) -> Vec<Value> {
    (0..EXGENTIC_MESSAGES_PER_SPAN)
        .map(|index| match index % 4 {
            0 => json!({
                "role": "user",
                "parts": [
                    {"type": "text", "content": exgentic_narrative("request", session, span, index)},
                    {"type": "text", "content": exgentic_narrative("context", session, span, index)},
                ],
            }),
            1 => json!({
                "role": "assistant",
                "parts": [
                    {"type": "thinking", "content": exgentic_narrative("plan", session, span, index)},
                    {"type": "text", "content": exgentic_narrative("reply", session, span, index)},
                ],
            }),
            2 => json!({
                "role": "assistant",
                "parts": [{
                    "type": "tool_call",
                    "id": format!("call_{session}_{span}_{index}"),
                    "name": "read_file",
                    "arguments": {
                        "path": format!("src/module_{session}/{index}.rs"),
                        "start_line": index,
                        "end_line": index + 40,
                    },
                }],
            }),
            _ => json!({
                "role": "tool",
                "parts": [{
                    "type": "tool_call_response",
                    "id": format!("call_{session}_{span}_{index}"),
                    "result": {
                        "status": "ok",
                        "content": exgentic_narrative("result", session, span, index),
                    },
                }],
            }),
        })
        .collect()
}

fn exgentic_tools(session: usize) -> Vec<Value> {
    ["read_file", "write_file", "run_tests"]
        .into_iter()
        .map(|name| {
            json!({
                "type": "function",
                "name": name,
                "description": format!(
                    "Exgentic fixture tool {name} for session {session}: {EXGENTIC_FILLER}"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": EXGENTIC_FILLER},
                        "content": {"type": "string", "description": EXGENTIC_FILLER},
                    },
                    "required": ["path"],
                },
            })
        })
        .collect()
}

const EXGENTIC_FILLER: &str = "the recorded request snapshot carries this authored text verbatim \
into the replayed prompt so the loader copies real payload bytes rather than \
a placeholder token";

fn exgentic_narrative(kind: &str, session: usize, span: usize, index: usize) -> String {
    format!("{kind} {session:03}/{span}/{index}: {EXGENTIC_FILLER}")
}

fn exgentic_system_prompt(session: usize) -> String {
    format!("You are a coding agent in session {session}. {EXGENTIC_FILLER}. {EXGENTIC_FILLER}.")
}

/// RFC 3339 second-resolution timestamp `total` seconds into the fixture day.
fn exgentic_timestamp(total: usize) -> String {
    let total = total % 86_400;
    let (hours, minutes, seconds) = (total / 3_600, (total / 60) % 60, total % 60);
    format!("2026-01-01T{hours:02}:{minutes:02}:{seconds:02}Z")
}

/// Write a representative Baseten capture to `directory` and return its path.
fn write_baseten_fixture(directory: &Path) -> PathBuf {
    let rows = baseten_rows();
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

struct BasetenRow {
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

fn baseten_rows() -> Vec<BasetenRow> {
    let mut rows = Vec::with_capacity(BASETEN_SESSIONS * BASETEN_TURNS_PER_SESSION);
    for turn in 0..BASETEN_TURNS_PER_SESSION {
        for session in 0..BASETEN_SESSIONS {
            let ordinal = turn * BASETEN_SESSIONS + session;
            rows.push(BasetenRow {
                timestamp_start_unix_ms: 1_700_000_000_000
                    + (turn as i64) * 1_000
                    + (session as i64) * 7,
                prompt: baseten_prompt(session, turn),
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
fn baseten_prompt(session: usize, turn: usize) -> String {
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

/// Write the `h_cua_perf` fixture trace and its manifest into `directory` and
/// return the trace path.
///
/// The loader resolves a local build from a trace path: it reads the manifest
/// beside it (`<base>.meta.json`), sha256-verifies the trace against the
/// manifest's digest, then streams the planned prefix. The trace is
/// zstd-compressed so the measured load covers the decompression the published
/// corpus pays for.
fn write_h_cua_perf_fixture(directory: &Path) -> PathBuf {
    const TRACE_NAME: &str = "h_cua.jsonl.zst";
    let trace = directory.join(TRACE_NAME);

    let mut plain = Vec::new();
    let mut session_turns = Map::new();
    let mut written = 0usize;
    for trajectory in 0..H_CUA_TRAJECTORIES {
        let session = format!("traj-{trajectory:02}");
        session_turns.insert(session.clone(), json!(H_CUA_REQUESTS_PER_TRAJECTORY));
        for request in 0..H_CUA_REQUESTS_PER_TRAJECTORY {
            serde_json::to_writer(&mut plain, &h_cua_record(&session, request))
                .expect("h_cua_perf fixture record serializes");
            plain.push(b'\n');
            written += 1;
        }
    }
    assert_eq!(
        written, H_CUA_RECORDS,
        "h_cua_perf must write exactly the row count its arm declares"
    );

    let compressed = zstd::stream::encode_all(Cursor::new(&plain), 0)
        .expect("compress the h_cua_perf fixture trace");
    std::fs::write(&trace, &compressed).expect("write the h_cua_perf fixture trace");

    let mut digests = Map::new();
    digests.insert(
        TRACE_NAME.to_owned(),
        Value::String(format!("{:x}", sha2::Sha256::digest(&compressed))),
    );
    let manifest = json!({
        "session_turns": session_turns,
        "sha256": digests,
        // Small enough that the loader's parsed-size advisory stays silent.
        "size_mb": 0.001,
        "num_turns": H_CUA_RECORDS,
    });
    std::fs::write(
        directory.join("h_cua.meta.json"),
        serde_json::to_vec(&manifest).expect("h_cua_perf fixture manifest serializes"),
    )
    .expect("write the h_cua_perf fixture manifest");
    trace
}

/// One `h_cua_perf` request: a system prompt, a user observation carrying a
/// screenshot, and the agent's tool call with its observation result.
fn h_cua_record(session: &str, request: usize) -> Value {
    let observation = |slot: usize| {
        json!([
            {"type": "text", "text": format!("obs {slot} before")},
            {
                "type": "image_url",
                "image_url": {"url": format!("data:image/png;base64,{session}-{slot}")},
                "uuid": format!("{slot:016x}"),
            },
            {"type": "text", "text": format!("obs {slot} after")},
        ])
    };
    let mut messages = vec![
        json!({"role": "system", "content": "You are a computer-use agent."}),
        json!({"role": "user", "content": observation(0)}),
    ];
    for slot in 1..=request {
        messages.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("call_{slot}"),
                "type": "function",
                "function": {"name": "shell", "arguments": "{\"cmd\": \"ls\"}"},
            }],
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("call_{slot}"),
            "content": observation(slot),
        }));
    }
    let mut record = json!({
        "session_id": session,
        "messages": messages,
        "tools": [{
            "type": "function",
            "function": {
                "name": "shell",
                "description": "Run a shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
        }],
        "output_length": 10 + request,
        "extra": {"tool_choice": "auto"},
    });
    if request > 0 {
        record["delay"] = json!(2000);
    }
    record
}

/// The pinned SPEED-Bench configs and their row counts.
const SPEED_BENCH_CONFIGS: &[(&str, usize)] = &[
    ("qualitative", 880),
    ("throughput_1k", 1536),
    ("throughput_2k", 1536),
    ("throughput_8k", 1536),
    ("throughput_16k", 1536),
    ("throughput_32k", 1536),
    ("throughput_100k", 384),
];

fn speed_bench_rows(config: &str) -> usize {
    SPEED_BENCH_CONFIGS
        .iter()
        .find_map(|(name, rows)| (*name == config).then_some(*rows))
        .expect("every SPEED-Bench arm names a pinned config")
}

/// Pre-stage every pinned SPEED-Bench config under `root`, the directory
/// `speed_bench::resolve::cache_root` derives from `AIPERF_DATASET_CACHE_DIR`.
///
/// The cache-hit branch validates the cached rows against the pinned manifest
/// before returning them, so the fixture must reproduce the resolved skeleton
/// exactly: the same `question_id|category|turn_count` sequence in the same
/// order. The prompt text is not part of that digest, so deterministic
/// synthetic content stands in for the resolved prompts.
fn pre_stage_speed_bench_cache(root: &Path) {
    std::fs::create_dir_all(root).expect("create the SPEED-Bench cache directory");
    for (config, _) in SPEED_BENCH_CONFIGS {
        write_speed_bench_cache(root, config);
    }
}

/// Write one config's cache file from its embedded skeleton fixture.
fn write_speed_bench_cache(root: &Path, config: &str) {
    let path = root.join(format!("{config}.jsonl"));
    let mut buffer = Vec::new();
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
        let weight = speed_bench_content_weight(config);
        let messages: Vec<Value> = (0..turns)
            .map(|turn| {
                let role = if turn % 2 == 0 { "user" } else { "assistant" };
                json!({
                    "role": role,
                    "content": speed_bench_content(question_id, turn, weight),
                })
            })
            .collect();
        let row = json!({
            "question_id": question_id,
            "category": category,
            "messages": messages,
        });
        serde_json::to_writer(&mut buffer, &row).expect("SPEED-Bench cache row serializes");
        buffer.push(b'\n');
    }
    std::fs::write(&path, buffer).expect("write the pre-staged SPEED-Bench cache");
}

/// Relative prompt-size weight for a pinned SPEED-Bench config.
fn speed_bench_content_weight(config: &str) -> usize {
    match config {
        "qualitative" | "throughput_1k" => 1,
        "throughput_2k" => 2,
        "throughput_8k" => 8,
        "throughput_16k" => 16,
        "throughput_32k" => 32,
        "throughput_100k" => 100,
        other => panic!("no SPEED-Bench content weight for {other}"),
    }
}

/// One synthetic resolved-prompt message body, sized by the config's weight.
fn speed_bench_content(question_id: &str, turn: usize, weight: usize) -> String {
    let body = filler(turn);
    let mut content = format!("{question_id} turn {turn}: ");
    for index in 0..weight {
        if index > 0 {
            content.push(' ');
        }
        content.push_str(&body);
    }
    content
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
