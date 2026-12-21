// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end load calibration for every dataset format this crate registers.
//!
//! The measured region is the *entire* production load, not an internal
//! sub-path. For each registered format id the bench:
//!
//! 1. uses the production registry constructor,
//!    [`LoaderRegistry::with_core_formats`], and resolves the format through
//!    the registry (`get(<id>)` inside the entry point) — no hand-built loader
//!    instances;
//! 2. calls the same entry point production calls,
//!    [`LoaderRegistry::build_dataset_with_format`]
//!    (`aiperf_workloads::dataset::loaders::registry`), which runs the real
//!    `DatasetLoader::load(&LoadConfig)`, then `Composer::compose(...)`, then
//!    `LayeredSegmentBuilder::freeze()`, and finally assembles a usable
//!    [`Dataset`];
//! 3. times that whole call and counts every allocation it makes.
//!
//! There are no per-stage counters or internal probes: the instrument brackets
//! the single `build_dataset_with_format` call. If a fixture stops traversing
//! the code an optimization touched, the measured region still covers it, so a
//! regression cannot hide behind a stage the fixture skipped.
//!
//! Allocation accounting is process-global
//! ([`aiperf_core::host_probe::allocation_probe::process_global`]) because trace
//! composition fans prompt generation out over the rayon pool; a thread-local
//! interval would silently miss every worker allocation.
//!
//! Fixtures are generated deterministically in-process into a temporary
//! directory (nothing large is committed): hundreds of records per format,
//! realistic prompt sizes, multiple shards for the directory formats, and a
//! fully populated synthetic shape so `synthetic`/`synthetic_rankings` actually
//! generate conversations instead of returning an empty row set.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench dataset_loaders_load_speed
//! ```
//!
//! Prints exactly one JSON line per registered format id, plus one extra line
//! for each additional configuration arm. `raw_payload_token_native` is such an
//! arm: it drives the registered `raw_payload` format with
//! `requires_raw_token_ids`, which is the only way `token_native_extra_body`
//! runs, so that path gets an end-to-end receipt instead of the plain arm's
//! zero-delta one.
//!
//! ```text
//! {"format":"<id>","iterations":N,"allocation_count":..,"allocated_bytes":..,
//!  "nanoseconds":..,"ns_per_row":..,"rows":..,"checksum":..}
//! ```
//!
//! `nanoseconds`, `allocation_count`, and `allocated_bytes` describe one
//! complete load and are the median across the `iterations` measured passes.
//! `rows` is the number of authored records the fixture feeds (for the
//! synthetic formats, the number of generated conversations). A format that
//! genuinely cannot be driven end-to-end from this crate prints
//! `{"format":..,"status":"unmeasurable","reason":..}` instead of a number.
//!
//! `AIPERF_BENCH_COLD=1 AIPERF_BENCH_ARM=<arm> AIPERF_BENCH_STAGES=time|alloc`
//! instead splits that same first build into `load` -> `compose` ->
//! `apply_common_contexts` -> `freeze` -> `assemble` and prints one line per
//! stage. This is a diagnostic breakdown for a format whose whole-load delta is
//! small; the production claim is always the whole-load cold number, and the
//! mode proves its replica matches the production entry point before printing.
//!
//! `AIPERF_BENCH_RAW_PAYLOAD_DIR=<shard dir or .jsonl>` replaces the generated
//! `raw_payload` fixture with a real corpus, so that arm can be measured at a
//! real size instead of the few hundred generated records.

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
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::segment::ContentMetadata;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::synthesis::generator::{
    SyntheticDatasetConfig, SyntheticRankingsConfig,
};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

// The counting global allocator is POSIX-only; on Windows the probe reports
// zero counts.
#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Rows in each row-oriented fixture.
const ROWS: usize = 300;
/// Multi-turn sessions in the generated fixture (three turns each).
const MULTI_TURN_SESSIONS: usize = 100;
/// Shards in each directory fixture.
const SHARDS: usize = 3;
/// Approximate literal prompt size per record, in bytes.
const PROMPT_BYTES: usize = 512;
/// Authored token IDs per token-native raw-payload row. Sized like a real
/// prompt and large enough that `token_native_extra_body` skipping the
/// `token_ids` field is visible in the measured region.
const TOKEN_NATIVE_TOKENS: usize = 512;
/// Distinct pool entries in the `random_pool_wide` fixture.
///
/// Sits above the per-build text-length memo's entry bound, so the arm measures
/// what a corpus larger than that bound pays: whether a repeated pooled text is
/// encoded once per build or once per draw.
const RANDOM_POOL_WIDE_ENTRIES: usize = 20_000;
/// Conversations the `random_pool_wide` fixture composes.
///
/// Each shard is its own pool, so every conversation draws one entry from each
/// of [`SHARDS`] pools: `SHARDS * conversations / entries` draws per distinct
/// text. At these sizes that is nine draws per text.
const RANDOM_POOL_WIDE_CONVERSATIONS: usize = 60_000;
/// Conversations the `synthetic` fixture generates.
const SYNTHETIC_ENTRIES: usize = 200;
/// Conversations the `synthetic_rankings` fixture generates.
///
/// Overridable with `AIPERF_BENCH_RANKINGS_ENTRIES` so the same binary can
/// measure both the small default fixture and a corpus-scale one; the receipt
/// is only comparable between two legs that used the same value.
const RANKINGS_ENTRIES: usize = 100;
/// Timed iterations after warmup, unless `AIPERF_BENCH_ITERATIONS` overrides.
const DEFAULT_ITERATIONS: u32 = 10;
/// Warmup passes, so first-touch page faults and lazily built tables are warm.
const WARMUP_PASSES: u32 = 3;
/// Fixed composition seed: every pass must load byte-identical content.
const RNG_SEED: u64 = 0x5EED;
/// Hash-block size for the trace fixtures. The fixture's `hash_ids` are sized
/// to `input_length` at this block size so the hash-addressed prompt path runs.
const TRACE_BLOCK_SIZE: usize = 16;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    let iterations = std::env::var("AIPERF_BENCH_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(DEFAULT_ITERATIONS);
    assert!(iterations > 0, "iteration count must be positive");

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let registry = LoaderRegistry::with_core_formats().expect("built-in formats register");
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let cases = cases(directory.path());

    // Calibration-only one-time-cost probes, each in a fresh process and inert
    // unless `AIPERF_BENCH_PROFILE` names a mode.
    if let Ok(mode) = std::env::var("AIPERF_BENCH_PROFILE") {
        profile_one_time_cost(&mode, &tokenizer);
        return;
    }

    // Cold mode: the first build in a fresh process is the sample under test, so
    // no warmup may run before it. Only one arm is measured per process, because
    // the process-global corpus and piece caches are warmed by whichever arm
    // runs first; measuring more than one would make every arm after the first
    // warm. Mirrors the `end_to_end_dataset` bench.
    if env_flag("AIPERF_BENCH_COLD") {
        let label = std::env::var("AIPERF_BENCH_ARM")
            .expect("AIPERF_BENCH_COLD requires AIPERF_BENCH_ARM so exactly one arm is measured");
        let case = cases
            .iter()
            .find(|case| case.label == label || case.format == label)
            .unwrap_or_else(|| panic!("no fixture arm labelled {label:?}"));
        match std::env::var("AIPERF_BENCH_STAGES") {
            Ok(mode) => {
                measure_cold_stages(&runtime, &registry, &tokenizer, case, &mode);
            }
            Err(_) => measure_cold(&runtime, &registry, &tokenizer, case, iterations),
        }
        return;
    }

    // Warm mode: `AIPERF_BENCH_ARM` restricts the pass to one fixture arm so a
    // profiler or a focused receipt does not pay for every other arm.
    let only = std::env::var("AIPERF_BENCH_ARM").ok();
    let selected = |label: &str, format: &str| {
        only.as_deref()
            .is_none_or(|wanted| wanted == label || wanted == format)
    };

    // Iterate the registry, not the fixture list, so the receipt always has one
    // line per registered id and a missing fixture is reported, never omitted.
    let names: Vec<String> = registry.names().map(str::to_string).collect();
    for name in &names {
        match cases.iter().find(|case| case.label == name.as_str()) {
            Some(case) if selected(case.label, case.format) => {
                measure(&runtime, &registry, &tokenizer, case, iterations)
            }
            Some(_) => {}
            None => println!(
                "{{\"format\":\"{name}\",\"status\":\"unmeasurable\",\
                 \"reason\":\"this crate registers the format but has no end-to-end fixture for it\"}}"
            ),
        }
    }
    // Extra arms reuse a registered format id under a distinct label, so the
    // registry pass above never selects them; measure them after it.
    for case in cases
        .iter()
        .filter(|case| !names.iter().any(|name| name.as_str() == case.label))
        .filter(|case| selected(case.label, case.format))
    {
        measure(&runtime, &registry, &tokenizer, case, iterations);
    }
}

/// One format's production source and composition configuration.
struct Case {
    /// Registered format id passed to the registry.
    format: &'static str,
    /// Label printed on this arm's line. Equal to `format` for the
    /// one-line-per-registered-id pass; a distinct label marks an extra arm
    /// that drives the same registered format through another configuration.
    label: &'static str,
    load: LoadConfig,
    compose: ComposeConfig,
    /// Authored records the fixture feeds (synthetic: generated conversations).
    rows: usize,
}

/// Warm up, then measure `iterations` complete loads of one format and print
/// its line.
fn measure(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
    iterations: u32,
) {
    let mut expected_checksum = 0_u64;
    let mut expected_conversations = 0_usize;
    for pass in 0..WARMUP_PASSES {
        let dataset = build(runtime, registry, tokenizer, case);
        let conversations = dataset.conversations().len();
        assert!(
            conversations > 0,
            "{} produced no conversations; the fixture did not traverse the load",
            case.label
        );
        let checksum = dataset_checksum(&dataset);
        if pass == 0 {
            expected_checksum = checksum;
            expected_conversations = conversations;
        } else {
            assert_eq!(
                checksum, expected_checksum,
                "{} loaded content drifted between warmup passes",
                case.label
            );
            assert_eq!(
                conversations, expected_conversations,
                "{} conversation count drifted between warmup passes",
                case.label
            );
        }
    }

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
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let dataset = build(runtime, registry, tokenizer, case);
            let elapsed = started.elapsed().as_nanos();
            let _ = probe.finish();
            (dataset, elapsed)
        } else {
            let started = Instant::now();
            let dataset = build(runtime, registry, tokenizer, case);
            (dataset, started.elapsed().as_nanos())
        };
        // The checksum walk allocates; it runs with no probe active.
        assert_eq!(
            dataset_checksum(&dataset),
            expected_checksum,
            "{} loaded content drifted on iteration {iteration}",
            case.label
        );
        assert_eq!(
            dataset.conversations().len(),
            expected_conversations,
            "{} conversation count drifted on iteration {iteration}",
            case.label
        );
        nanoseconds.push(elapsed);
    }

    // Allocation pass: the same load again, this time with the probe enabled.
    // Its wall-clock is not reported.
    for iteration in 0..iterations {
        let probe = AllocationProbe::start();
        let dataset = build(runtime, registry, tokenizer, case);
        let sample = probe.finish();
        assert_eq!(
            dataset_checksum(&dataset),
            expected_checksum,
            "{} counted content drifted on iteration {iteration}",
            case.label
        );
        assert_eq!(
            dataset.conversations().len(),
            expected_conversations,
            "{} counted conversation count drifted on iteration {iteration}",
            case.label
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
    }

    let allocation_count = median_u64(&mut allocation_counts);
    let allocated_bytes = median_u64(&mut allocated_bytes);
    let nanoseconds = median_u128(&mut nanoseconds);
    let rows = u64::try_from(case.rows.max(1)).expect("row count fits in u64");
    let ns_per_row = nanoseconds as f64 / rows as f64;
    println!(
        "{{\"format\":\"{}\",\"iterations\":{iterations},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"nanoseconds\":{nanoseconds},\"ns_per_row\":{ns_per_row:.1},\
         \"rows\":{rows},\"checksum\":{expected_checksum}}}",
        case.label
    );
}

/// Measure the first build in a fresh process (cold) and the builds that follow
/// it in the same process (warm), printing both on one line.
///
/// No warmup runs before the cold sample: the one-time corpus tokenization and
/// first-use cache population are exactly what a cold build pays, so any prior
/// pass would hide them.
fn measure_cold(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
    warm_iterations: u32,
) {
    let mut cold_nanoseconds = 0_u128;
    let mut expected: Option<(u64, usize)> = None;
    let mut warm = Vec::with_capacity(usize::try_from(warm_iterations).unwrap_or(0));
    for _ in 0..=warm_iterations {
        let started = Instant::now();
        let dataset = build(runtime, registry, tokenizer, case);
        let elapsed = started.elapsed().as_nanos();
        let observed = (dataset_checksum(&dataset), dataset.conversations().len());
        assert!(
            observed.1 > 0,
            "{} produced no conversations; the fixture did not traverse the load",
            case.label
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
                    case.label
                );
                warm.push(elapsed);
            }
        }
    }
    let (checksum, conversations) = expected.expect("the cold pass established content");
    let warm_nanoseconds = median_u128(&mut warm);
    println!(
        "{{\"arm\":\"{}\",\"mode\":\"cold\",\"cold_nanoseconds\":{cold_nanoseconds},\
         \"warm_nanoseconds\":{warm_nanoseconds},\"warm_iterations\":{warm_iterations},\
         \"rows\":{},\"conversations\":{conversations},\"checksum\":{checksum}}}",
        case.label, case.rows
    );
}

/// Per-stage cold attribution for one arm: `AIPERF_BENCH_STAGES=time` times the
/// first (cold) build stage by stage, and `AIPERF_BENCH_STAGES=alloc` counts the
/// allocations each stage makes in its own fresh process.
///
/// This exists only to answer "where does the remaining cold time go" for a
/// format whose whole-load delta is small. It is not a headline measurement:
/// the production claim is the whole-load cold number from
/// [`measure_cold`], and splitting the interval can only ever explain it, never
/// replace it. The stage replica is the same pipeline
/// [`LoaderRegistry::build_dataset_with_format`] runs; the mode proves that by
/// loading the same arm through the production entry point afterwards (a warm
/// pass that is not timed) and asserting both checksums agree.
fn measure_cold_stages(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
    mode: &str,
) {
    // Diagnostic control: publish the tokenizer's linear-time encoder before
    // the first build, so the measured interval excludes the one-time rank-table
    // walk and takes the fast encode path. Production never does this (the walk
    // is deliberately deferred off the first build), so this arm answers only
    // "how much of the cold compose is the tokenizer's slow path".
    let prewarm_tokenizer = env_flag("AIPERF_BENCH_PREWARM_TOKENIZER");
    if prewarm_tokenizer {
        tokenizer.warm_encode_path();
        tokenizer.warm_encode_path();
    }
    // Exactly one instrument is read per process: the probe's shared counters
    // serialize across worker threads, and a second pass in this process would
    // no longer be the cold build. The unused half of the line is zero.
    let sample = run_stages(runtime, registry, tokenizer, case, mode);

    // Warm self-check: the replica must produce exactly the production dataset.
    let production = build(runtime, registry, tokenizer, case);
    let production_checksum = dataset_checksum(&production);
    assert_eq!(
        dataset_checksum(&sample.dataset),
        production_checksum,
        "{}: the stage replica diverged from the production entry point",
        case.label
    );
    assert_eq!(
        sample.dataset.conversations().len(),
        production.conversations().len(),
        "{}: the stage replica diverged from the production entry point",
        case.label
    );

    let total_ns: u128 = [
        sample.load_ns,
        sample.compose_ns,
        sample.contexts_ns,
        sample.freeze_ns,
        sample.assemble_ns,
    ]
    .into_iter()
    .sum();
    let total_alloc: u64 = [
        sample.load_alloc,
        sample.compose_alloc,
        sample.contexts_alloc,
        sample.freeze_alloc,
        sample.assemble_alloc,
    ]
    .into_iter()
    .sum();
    let total_bytes: u64 = [
        sample.load_bytes,
        sample.compose_bytes,
        sample.contexts_bytes,
        sample.freeze_bytes,
        sample.assemble_bytes,
    ]
    .into_iter()
    .sum();
    let share = |value: u128| {
        if total_ns == 0 {
            0.0
        } else {
            100.0 * value as f64 / total_ns as f64
        }
    };
    let alloc_share = |value: u64| {
        if total_alloc == 0 {
            0.0
        } else {
            100.0 * value as f64 / total_alloc as f64
        }
    };
    println!(
        "{{\"arm\":\"{}\",\"mode\":\"cold-stages-{mode}\",\"prewarm_tokenizer\":{prewarm_tokenizer},\"stages_ns\":{{\
         \"load\":{},\"compose\":{},\"contexts\":{},\"freeze\":{},\"assemble\":{}}},\
         \"stage_share_pct\":{{\"load\":{:.2},\"compose\":{:.2},\"contexts\":{:.2},\
         \"freeze\":{:.2},\"assemble\":{:.2}}},\
         \"stages_alloc\":{{\"load\":{},\"compose\":{},\"contexts\":{},\"freeze\":{},\
         \"assemble\":{}}},\
         \"stage_alloc_share_pct\":{{\"load\":{:.2},\"compose\":{:.2},\"contexts\":{:.2},\
         \"freeze\":{:.2},\"assemble\":{:.2}}},\
         \"stages_bytes\":{{\"load\":{},\"compose\":{},\"contexts\":{},\"freeze\":{},\
         \"assemble\":{}}},\
         \"total_stages_ns\":{total_ns},\"total_stages_alloc\":{total_alloc},\
         \"total_stages_bytes\":{total_bytes},\"rows\":{},\"conversations\":{},\
         \"checksum\":{}}}",
        case.label,
        sample.load_ns,
        sample.compose_ns,
        sample.contexts_ns,
        sample.freeze_ns,
        sample.assemble_ns,
        share(sample.load_ns),
        share(sample.compose_ns),
        share(sample.contexts_ns),
        share(sample.freeze_ns),
        share(sample.assemble_ns),
        sample.load_alloc,
        sample.compose_alloc,
        sample.contexts_alloc,
        sample.freeze_alloc,
        sample.assemble_alloc,
        alloc_share(sample.load_alloc),
        alloc_share(sample.compose_alloc),
        alloc_share(sample.contexts_alloc),
        alloc_share(sample.freeze_alloc),
        alloc_share(sample.assemble_alloc),
        sample.load_bytes,
        sample.compose_bytes,
        sample.contexts_bytes,
        sample.freeze_bytes,
        sample.assemble_bytes,
        case.rows,
        production.conversations().len(),
        production_checksum,
    );
}

/// One build with its stage boundaries recorded.
struct StageSample {
    dataset: Dataset,
    load_ns: u128,
    compose_ns: u128,
    contexts_ns: u128,
    freeze_ns: u128,
    assemble_ns: u128,
    load_alloc: u64,
    compose_alloc: u64,
    contexts_alloc: u64,
    freeze_alloc: u64,
    assemble_alloc: u64,
    load_bytes: u64,
    compose_bytes: u64,
    contexts_bytes: u64,
    freeze_bytes: u64,
    assemble_bytes: u64,
}

/// Execute the exact `build_dataset_with_format` pipeline with per-stage
/// boundaries, using the requested instrument.
fn run_stages(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
    mode: &str,
) -> StageSample {
    assert!(
        matches!(mode, "time" | "alloc"),
        "AIPERF_BENCH_STAGES must be time or alloc; got {mode:?}"
    );
    runtime.block_on(async {
        let compose = &case.compose;
        let mut load = case.load.clone();
        load.rng_root = compose.rng_root;
        let registration = registry.get(case.format).expect("format is registered");
        let mut stage = StageMeter::new(mode);
        stage.begin();
        let rows = registration
            .loader
            .load(&load)
            .await
            .unwrap_or_else(|error| panic!("{} load failed: {error}", case.label));
        let (load_ns, load_alloc, load_bytes) = stage.finish();
        let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::with_chunk_target(
            aiperf_core::segment_store::layered::MAX_CHUNK_BYTES,
        )
        .expect("resident segment builder");
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids =
            aiperf_workloads::dataset::loaders::compose::SessionIdGenerator::new("session");
        stage.begin();
        let mut conversations = registration
            .composer
            .compose(
                rows,
                compose,
                tokenizer,
                &mut store,
                &mut programs,
                &mut session_ids,
            )
            .unwrap_or_else(|error| panic!("{} compose failed: {error}", case.label));
        let (compose_ns, compose_alloc, compose_bytes) = stage.finish();
        stage.begin();
        aiperf_workloads::dataset::loaders::compose::apply_common_contexts(
            &mut conversations,
            compose,
            tokenizer,
            &mut store,
        )
        .unwrap_or_else(|error| panic!("{} contexts failed: {error}", case.label));
        let (contexts_ns, contexts_alloc, contexts_bytes) = stage.finish();
        stage.begin();
        let frozen = store.freeze().expect("freeze");
        let (freeze_ns, freeze_alloc, freeze_bytes) = stage.finish();
        stage.begin();
        let context_mode = compose.resolve_context_mode(registration.loader.default_context_mode());
        let dataset = Dataset::new_with_origin(
            conversations,
            std::sync::Arc::new(frozen),
            programs.finish(),
            load.sampling_strategy
                .as_deref()
                .unwrap_or_else(|| registration.loader.preferred_sampling_strategy()),
            context_mode,
            aiperf_workloads::dataset::runtime_dataset::DatasetOrigin::General,
        )
        .unwrap_or_else(|error| panic!("{} assemble failed: {error}", case.label));
        let (assemble_ns, assemble_alloc, assemble_bytes) = stage.finish();
        StageSample {
            dataset,
            load_ns,
            compose_ns,
            contexts_ns,
            freeze_ns,
            assemble_ns,
            load_alloc,
            compose_alloc,
            contexts_alloc,
            freeze_alloc,
            assemble_alloc,
            load_bytes,
            compose_bytes,
            contexts_bytes,
            freeze_bytes,
            assemble_bytes,
        }
    })
}

/// Bracket one stage with the selected instrument.
struct StageMeter {
    mode: &'static str,
    started: Option<Instant>,
    probe: Option<AllocationProbe>,
}

impl StageMeter {
    fn new(mode: &str) -> Self {
        Self {
            mode: if mode == "alloc" { "alloc" } else { "time" },
            started: None,
            probe: None,
        }
    }

    fn begin(&mut self) {
        if self.mode == "alloc" {
            self.probe = Some(AllocationProbe::start());
        } else {
            self.started = Some(Instant::now());
        }
    }

    fn finish(&mut self) -> (u128, u64, u64) {
        if let Some(probe) = self.probe.take() {
            let sample = probe.finish();
            (0, sample.allocation_count, sample.allocated_bytes)
        } else {
            let ns = self.started.take().map_or(0, |at| at.elapsed().as_nanos());
            (ns, 0, 0)
        }
    }
}

/// Run one complete production load: registry `get` -> `load` -> `compose` ->
/// `freeze` -> `Dataset`.
fn build(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    tokenizer: &TiktokenTokenizer,
    case: &Case,
) -> Dataset {
    runtime.block_on(async {
        let (dataset, format) = registry
            .build_dataset_with_format(Some(case.format), &case.load, &case.compose, tokenizer)
            .await
            .unwrap_or_else(|error| panic!("{} load failed: {error}", case.label));
        assert_eq!(
            format, case.format,
            "registry resolved a different format than the requested id"
        );
        dataset
    })
}

/// Time one first-use tokenizer derivation in a fresh process.
///
/// `corpus` is the first tokenization of the embedded corpus exactly as a
/// corpus-driven format's compose does it (slow encoder, no rank table).
/// `corpus_fast` publishes the linear-time encoder first, so the two numbers
/// separate the corpus work from the rank-table walk. `rank` times the walk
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
        other => panic!("unknown AIPERF_BENCH_PROFILE {other}"),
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

/// Every format this crate registers, in registration order, plus the extra
/// token-native arm.
///
/// Formats whose loader reads one file get one file; the three formats that
/// define a directory source (`random_pool`, `raw_payload`,
/// `sagemaker_data_capture`) get a directory of shards, which is how the engine
/// hands them a capture.
fn cases(directory: &Path) -> Vec<Case> {
    let rankings_entries = std::env::var("AIPERF_BENCH_RANKINGS_ENTRIES")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(RANKINGS_ENTRIES);
    assert!(
        rankings_entries > 0,
        "rankings entry count must be positive"
    );
    let single_turn = write_jsonl_file(directory, "single_turn.jsonl", &single_turn_rows());
    let multi_turn = write_jsonl_file(directory, "multi_turn.jsonl", &multi_turn_rows());
    let random_pool = write_sharded_jsonl(directory, "random_pool", &random_pool_rows());
    let random_pool_wide =
        write_sharded_jsonl(directory, "random_pool_wide", &random_pool_wide_rows());
    let (raw_payload, raw_payload_rows_count) = match raw_payload_corpus() {
        Some(corpus) => corpus,
        None => (
            write_sharded_jsonl(directory, "raw_payload", &raw_payload_rows()),
            ROWS,
        ),
    };
    let raw_payload_token_native = write_sharded_jsonl(
        directory,
        "raw_payload_token_native",
        &raw_payload_token_native_rows(),
    );
    let mooncake = write_jsonl_file(directory, "mooncake_trace.jsonl", &mooncake_rows());
    let bailian = write_jsonl_file(directory, "bailian_trace.jsonl", &bailian_rows());
    let sagemaker = write_sharded_jsonl(directory, "sagemaker_data_capture", &sagemaker_rows());
    let inputs_json = write_file(directory, "inputs.json", inputs_json_document());
    let burst = write_file(directory, "burst_gpt.csv", burst_csv());

    vec![
        Case {
            format: "synthetic_rankings",
            label: "synthetic_rankings",
            load: LoadConfig::new(DatasetSource::Inline(
                json!({"__aiperf_synthetic_rankings": true}),
            )),
            compose: synthetic_compose(rankings_entries, Some(SyntheticRankingsConfig::default())),
            rows: rankings_entries,
        },
        Case {
            format: "synthetic",
            label: "synthetic",
            load: LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true}))),
            compose: synthetic_compose(SYNTHETIC_ENTRIES, None),
            rows: SYNTHETIC_ENTRIES,
        },
        Case {
            format: "single_turn",
            label: "single_turn",
            load: LoadConfig::new(DatasetSource::Path(single_turn)),
            compose: compose_config(),
            rows: ROWS,
        },
        Case {
            format: "multi_turn",
            label: "multi_turn",
            load: LoadConfig::new(DatasetSource::Path(multi_turn)),
            compose: compose_config(),
            rows: MULTI_TURN_SESSIONS,
        },
        Case {
            format: "mooncake_trace",
            label: "mooncake_trace",
            load: LoadConfig::new(DatasetSource::Path(mooncake)),
            compose: trace_compose(TRACE_BLOCK_SIZE),
            rows: ROWS,
        },
        Case {
            format: "sagemaker_data_capture",
            label: "sagemaker_data_capture",
            load: LoadConfig::new(DatasetSource::Path(sagemaker)),
            compose: compose_config(),
            rows: ROWS,
        },
        Case {
            format: "bailian_trace",
            label: "bailian_trace",
            load: LoadConfig::new(DatasetSource::Path(bailian)),
            compose: trace_compose(TRACE_BLOCK_SIZE),
            rows: ROWS,
        },
        Case {
            format: "burst_gpt_trace",
            label: "burst_gpt_trace",
            load: LoadConfig::new(DatasetSource::Path(burst)),
            compose: compose_config(),
            rows: ROWS,
        },
        Case {
            format: "random_pool",
            label: "random_pool",
            load: LoadConfig::new(DatasetSource::Path(random_pool)),
            compose: compose_config(),
            rows: ROWS,
        },
        // Extra arm: the same registered format at a pool size above the
        // per-build text-length memo's entry bound and a conversation count
        // that draws each pooled text several times. The arm above has more
        // distinct texts than conversations, so no text is ever drawn twice and
        // it cannot show what a repeated-text corpus pays.
        Case {
            format: "random_pool",
            label: "random_pool_wide",
            load: LoadConfig::new(DatasetSource::Path(random_pool_wide)),
            compose: random_pool_wide_compose(),
            rows: RANDOM_POOL_WIDE_CONVERSATIONS,
        },
        Case {
            format: "inputs_json",
            label: "inputs_json",
            load: LoadConfig::new(DatasetSource::Path(inputs_json)),
            compose: compose_config(),
            rows: ROWS,
        },
        Case {
            format: "raw_payload",
            label: "raw_payload",
            load: LoadConfig::new(DatasetSource::Path(raw_payload)),
            compose: compose_config(),
            rows: raw_payload_rows_count,
        },
        // Extra arm: the same registered format with `requires_raw_token_ids`,
        // which is the only configuration that reaches
        // `token_native_extra_body` (`src/raw_payload.rs:168-180`). The plain
        // arm above never enters that branch, so its delta is not a result for
        // this path.
        Case {
            format: "raw_payload",
            label: "raw_payload_token_native",
            load: LoadConfig::new(DatasetSource::Path(raw_payload_token_native)),
            compose: token_native_compose(),
            rows: ROWS,
        },
    ]
}

fn compose_config() -> ComposeConfig {
    ComposeConfig::new("bench-model", RngRoot::new(Some(RNG_SEED)))
}

/// A composition config that selects the token-native raw-payload path.
///
/// `requires_raw_token_ids` is the guard the composer reads before interning
/// authored `token_ids` and calling `token_native_extra_body`; without it the
/// raw arm stores the whole authored line instead and never enters that code.
fn token_native_compose() -> ComposeConfig {
    let mut compose = compose_config();
    compose.requires_raw_token_ids = true;
    compose
}

/// A composition config that pins the trace hash-block size the fixture uses.
fn trace_compose(block_size: usize) -> ComposeConfig {
    let mut compose = compose_config();
    compose
        .format_options
        .insert("block_size".into(), Value::from(block_size as u64));
    compose
}

/// A composition config that composes the wide random-pool arm.
///
/// `num_conversations` is the only knob that decides how many times a pooled
/// text is drawn; the format's own default is far below the fixture's pool
/// size, which would leave every text drawn at most once.
fn random_pool_wide_compose() -> ComposeConfig {
    let mut compose = compose_config();
    compose.format_options.insert(
        "num_conversations".into(),
        Value::from(RANDOM_POOL_WIDE_CONVERSATIONS as u64),
    );
    compose
}

/// A composition config whose synthetic shape generates real conversations.
fn synthetic_compose(entries: usize, rankings: Option<SyntheticRankingsConfig>) -> ComposeConfig {
    let mut compose = compose_config();
    compose.synthetic_config = Some(SyntheticDatasetConfig {
        entries,
        rankings,
        ..Default::default()
    });
    compose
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

/// Write `rows` as one JSONL file under `directory`.
fn write_jsonl_file(directory: &Path, name: &str, rows: &[String]) -> PathBuf {
    let mut bytes = String::new();
    for row in rows {
        bytes.push_str(row);
        bytes.push('\n');
    }
    write_file(directory, name, bytes.into_bytes())
}

/// Split `rows` across `SHARDS` JSONL shards under `directory/name/`.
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

/// A real corpus that replaces the generated `raw_payload` fixture.
///
/// `AIPERF_BENCH_RAW_PAYLOAD_DIR` names a directory of JSONL shards, or a
/// single JSONL file, whose rows are valid `raw_payload` records. The generated
/// fixture is realistic but small; the decode is a fraction of the whole load,
/// so a whole-load delta on this format is only resolvable at a real corpus
/// size. The row count is counted from the corpus so `ns_per_row` stays
/// meaningful, and the corpus is read here — outside every measured interval.
fn raw_payload_corpus() -> Option<(PathBuf, usize)> {
    let path = PathBuf::from(std::env::var_os("AIPERF_BENCH_RAW_PAYLOAD_DIR")?);
    let mut rows = 0;
    let mut count = |file: &Path| {
        let bytes = std::fs::read(file).expect("read a raw_payload corpus shard");
        rows += bytes
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .count();
    };
    if path.is_dir() {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(&path)
            .expect("read the raw_payload corpus directory")
            .map(|entry| entry.expect("raw_payload corpus entry").path())
            .filter(|entry| entry.extension().and_then(|suffix| suffix.to_str()) == Some("jsonl"))
            .collect();
        shards.sort();
        assert!(
            !shards.is_empty(),
            "the raw_payload corpus directory is empty"
        );
        for shard in &shards {
            count(shard);
        }
    } else {
        count(&path);
    }
    Some((path, rows))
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

/// Rows for the wide random-pool arm: many distinct texts, few conversations
/// per text.
///
/// The default `random_pool` fixture has more distinct texts than composed
/// conversations, so no text is ever drawn twice and a per-build text-length
/// memo cannot help. This arm inverts that ratio and crosses the memo's entry
/// bound, which is the regime a real pool corpus is in.
fn random_pool_wide_rows() -> Vec<String> {
    (0..RANDOM_POOL_WIDE_ENTRIES)
        .map(|index| {
            json!({
                "type": "random_pool",
                "texts": [filler(index)],
            })
            .to_string()
        })
        .collect()
}

fn raw_payload_rows() -> Vec<String> {
    (0..ROWS)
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
///
/// The keys are written in the order the extra body must retain, and the
/// excluded fields (`token_ids`, `model`, `max_tokens`) are interleaved with
/// the surviving ones so the copy loop actually skips over them.
fn raw_payload_token_native_rows() -> Vec<String> {
    (0..ROWS)
        .map(|index| {
            let token_ids: Vec<u64> = (0..TOKEN_NATIVE_TOKENS)
                .map(|offset| ((index * TOKEN_NATIVE_TOKENS + offset) % 50_000) as u64)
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
///
/// The prompt generator requires the final block to be in `(0, block_size]`,
/// so the count is `ceil(input_length / block_size)`; `base` keeps the ids
/// unique per session/row while rows that share a base reuse the same blocks.
fn hash_ids_for(base: usize, input_length: usize) -> Vec<i64> {
    let blocks = input_length.div_ceil(TRACE_BLOCK_SIZE);
    let base = (base as i64) * 1_000_000;
    (0..blocks).map(|offset| base + offset as i64).collect()
}

fn sagemaker_rows() -> Vec<String> {
    (0..ROWS)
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
