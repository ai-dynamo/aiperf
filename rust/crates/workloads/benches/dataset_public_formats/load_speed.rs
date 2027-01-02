// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Load -> compose calibration for the public-format dataset loaders.
//!
//! Run with `cargo bench -p aiperf-workloads --bench dataset_public_formats_load_speed`.
//!
//! The bench drives the entry point production uses: the format registry hands
//! back a paired loader/composer, the loader parses the fixture bytes into
//! `RawRow`s, and the composer interns the resulting conversations into a
//! segment store.
//!
//! It prints one JSON receipt per registered format id, plus the original
//! aggregate `public-formats` line (the `hf_conversation` multi-turn +
//! single-turn pair). Each
//! per-format receipt runs that format's own deterministic fixture through its
//! own loader and composer, so a number belongs to one format id instead of
//! being an average over the crate.
//!
//! The eight SPEED-Bench ids are driven through the pinned resolver's
//! cache-hit branch (`speed_bench::resolve::load_resolved_rows_in`), not the
//! byte-source fallback every other case uses. That branch is only entered for
//! a pinned `DatasetSource::HuggingFace` source, so each case pre-stages the
//! config's cache file from an embedded skeleton fixture and loads with a
//! fetcher that refuses every request. The skeleton is the resolved
//! `question_id|category|turn_count` sequence, which is exactly what the
//! resolver's manifest check hashes; the prompt text is not part of that
//! digest, so deterministic synthetic content stands in for it.
//!
//! `h_cua_perf` reads and sha256-verifies its trace on a tokio blocking
//! thread, so its receipt is taken in the process-global allocation scope,
//! which counts every thread's allocations. Every other receipt stays in the
//! thread-local scope, so the aggregate `public-formats` line and the other
//! per-format lines remain comparable to the numbers stated against them.
//!
//! The instrument is the allocation count; the receipt also reports the median
//! per-iteration elapsed time, which is the wall-clock outcome a speedup claim
//! has to show. A single-shot timing of a few hundred rows drifts between runs
//! by more than the change does, so the median over the measured iterations is
//! the figure to compare, not the total.
//!
//! Three properties keep the receipt comparable:
//!
//! * The measured pipeline runs on a one-thread rayon pool, so the thread-local
//!   allocation interval sees every allocation (the composers parallelize per
//!   row), the rayon split count does not depend on the host's core count, and
//!   the counters reproduce across machines.
//! * A receipt's scope is the one its measured work needs: the thread-local
//!   interval for work pinned to the measuring thread, and the process-global
//!   interval for `h_cua_perf`, whose load runs on a tokio blocking thread. The
//!   allocator feeds both scopes independently, so each count still answers the
//!   question its scope asks and the thread-local receipts are unchanged.
//! * The tokenizer is a deterministic stand-in. Encoding still allocates one
//!   `Vec<u32>` per call, so a redundant encode shows up in both counters, but
//!   its duration share is smaller than a real BPE backend's.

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
use std::time::{Duration, Instant};

use aiperf_core::config::model::speed_bench::{SPEED_BENCH_DATASET, SPEED_BENCH_REVISION};
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::allocation_probe::AllocationSample;
use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe as ProcessGlobalProbe;
use aiperf_core::model::exchange::{TextTokenizer, TokenizerResult};
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::{
    ContentMetadata, LayeredSegmentBuilder, LayeredSegmentStore, SegmentStore,
};
use aiperf_workloads::dataset::error::{DatasetError, Result as DatasetResult};
use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RawRow};
use aiperf_workloads::dataset::loaders::DatasetFormatRegistration;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::{ComposeConfig, SessionIdGenerator};
use aiperf_workloads::dataset::model::{Conversation, ModelId};
use aiperf_workloads::dataset::public_formats::BuiltinPublicDatasetFormats;
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Map, Value, json};
use sha2::Digest;

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Allocation-heavy reference composers for the interleaved same-process A/B,
/// avoiding machine drift between separate builds.
#[path = "support/baseline_composers.rs"]
mod baseline_composers;

/// SPEED-Bench cache-hit reference for the interleaved whole-load A/B
/// over eight pinned dataset IDs.
#[path = "support/baseline_speed_bench_load.rs"]
mod baseline_speed_bench_load;

/// Rows in the aggregate fixture.
const FIXTURE_ROWS: usize = 256;
/// Participating chat messages per aggregate row (two user/assistant pairs),
/// excluding the orphaned `from` marker and interposed system messages.
const MESSAGES_PER_ROW: usize = 4;
/// Timed repetitions after warmup.
const ITERATIONS: u64 = 50;
/// Untimed repetitions that warm parser, allocator, and pool state.
const WARMUP_ITERATIONS: usize = 2;
/// Public-format arms run per aggregate iteration.
const ARMS: u64 = 2;
/// Rows in each per-format fixture.
const FORMAT_ROWS: usize = 64;
/// Timed repetitions per format.
const FORMAT_ITERATIONS: u64 = 20;
/// Tool-using turns per `mooncake_hf` session; each contributes two assistant
/// boundaries, so the fixture's trajectories are the nested prefixes the format
/// exists to record.
const MOONCAKE_HF_TURNS: usize = 4;
/// Default rows in each interleaved baseline/optimized fixture. Larger than the
/// per-format fixture so a per-row delta clears the timer's resolution.
const AB_ROWS: usize = 512;

/// Rows in each interleaved baseline/optimized fixture.
///
/// `AIPERF_BENCH_AB_ROWS` overrides the default so one instrument can produce a
/// small/medium/large receipt from the same corpus shape; an unset, unparsable,
/// or zero value keeps [`AB_ROWS`], so a receipt taken without the override
/// stays comparable to the ones stated against that default.
fn ab_rows() -> usize {
    std::env::var("AIPERF_BENCH_AB_ROWS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|rows| *rows > 0)
        .unwrap_or(AB_ROWS)
}
/// Interleaved iterations per A/B format. Each iteration runs exactly one leg,
/// so each leg is sampled `AB_ITERATIONS / 2` times.
const AB_ITERATIONS: u64 = 80;
/// Interleaved iterations for the SPEED-Bench whole-load A/B. Each iteration
/// runs exactly one leg, so each leg is sampled `SPEED_BENCH_AB_ITERATIONS / 2`
/// times. The largest config carries a 32x synthetic prompt, so this is smaller
/// than `AB_ITERATIONS` to keep the calibration run tractable.
const SPEED_BENCH_AB_ITERATIONS: u64 = 40;
/// Trajectories in the `h_cua_perf` fixture.
const H_CUA_TRAJECTORIES: usize = 16;
/// Requests per `h_cua_perf` trajectory; trajectories x requests = `FORMAT_ROWS`.
const H_CUA_REQUESTS_PER_TRAJECTORY: usize = 4;

/// `h_cua_perf` fixture shape, overridable so the arm can be run at corpus
/// scale. The default is the small per-format fixture every other arm uses.
fn h_cua_trajectories() -> usize {
    env_usize("AIPERF_H_CUA_BENCH_TRAJECTORIES", H_CUA_TRAJECTORIES)
}

fn h_cua_requests_per_trajectory() -> usize {
    env_usize("AIPERF_H_CUA_BENCH_REQUESTS", H_CUA_REQUESTS_PER_TRAJECTORY)
}

/// Override a fixture dimension from the environment.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
}
/// Pinned SPEED-Bench configs the bench pre-stages, with the row count the
/// resolver's manifest pins for each. The skeleton fixture for a config is the
/// resolved `question_id|category|turn_count` sequence in pinned order, which
/// is exactly what `validate_manifest_rows` hashes.
const SPEED_BENCH_CONFIGS: &[(&str, usize)] = &[
    ("qualitative", 880),
    ("throughput_1k", 1536),
    ("throughput_2k", 1536),
    ("throughput_8k", 1536),
    ("throughput_16k", 1536),
    ("throughput_32k", 1536),
    ("throughput_100k", 384),
];

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown load_speed argument");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("build the single-thread calibration pool")
        .install(run);
}

fn run() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("build the current-thread runtime");
    let tokenizer = BenchTokenizer;
    let fixture = Bytes::from(build_fixture(FIXTURE_ROWS));
    let ab_rows = ab_rows();

    // `h_cua_perf` loads from a path, so its fixture lives on disk. The
    // directory owns the trace and its manifest and must outlive every
    // measured load, so it is bound here rather than inside the case list.
    let h_cua_directory = tempfile::tempdir().expect("create the h_cua_perf fixture directory");
    let h_cua_trace = write_h_cua_perf_fixture(h_cua_directory.path());

    // The pinned SPEED-Bench cases read the resolver's cache-hit branch, which
    // looks only under `AIPERF_DATASET_CACHE_DIR/speed-bench/v1.1`. Point that
    // override at a temp directory and pre-stage every pinned config there, so
    // a measured load never resolves, downloads, or reads a developer's real
    // cache. The directory must outlive every measured load, so it is bound
    // here rather than inside the case list.
    let speed_bench_directory =
        tempfile::tempdir().expect("create the SPEED-Bench cache directory");
    // SAFETY: `main` installs a one-thread rayon pool and `run` executes on
    // that thread, so nothing else reads the environment while it is set.
    unsafe {
        std::env::set_var("AIPERF_DATASET_CACHE_DIR", speed_bench_directory.path());
    }
    pre_stage_speed_bench_cache(&speed_bench_directory.path().join("speed-bench/v1.1"));

    let mut registry = LoaderRegistry::new();
    BuiltinPublicDatasetFormats::apply(&mut registry).expect("register the public dataset formats");
    let registration = registry
        .get("hf_conversation")
        .expect("hf_conversation is a public format");

    let multi_turn = compose_config(&conversation_options(true));
    let single_turn = compose_config(&conversation_options(false));

    // A byte source needs no credentials, so no environment token can add an
    // allocation to a measured interval.
    let mut load_config = LoadConfig::new(DatasetSource::Bytes(fixture.clone()));
    load_config.bearer_token = None;

    // Untimed: the loader's own output, so a loader change shows up in the
    // printed checksum without polluting the measured interval.
    let loaded_rows_checksum = {
        let rows = runtime
            .block_on(registration.loader.load(&load_config))
            .expect("load the fixture");
        checksum_rows(&rows)
    };

    for _ in 0..WARMUP_ITERATIONS {
        runtime.block_on(async {
            run_arm(registration, &load_config, &multi_turn, &tokenizer).await;
            run_arm(registration, &load_config, &single_turn, &tokenizer).await;
        });
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u64;
    let mut elapsed_ns = Vec::with_capacity(ITERATIONS as usize);
    let mut composed_checksum = None;

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for _ in 0..ITERATIONS {
        let composed = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let composed = runtime.block_on(async {
                let multi_turn_rows =
                    run_arm(registration, &load_config, &multi_turn, &tokenizer).await;
                let single_turn_rows =
                    run_arm(registration, &load_config, &single_turn, &tokenizer).await;
                (multi_turn_rows, single_turn_rows)
            });
            let elapsed = started.elapsed();
            let _ = probe.finish();
            let iteration_ns =
                u64::try_from(elapsed.as_nanos()).expect("iteration duration fits u64");
            nanoseconds += iteration_ns;
            elapsed_ns.push(iteration_ns);
            composed
        } else {
            let started = Instant::now();
            let composed = runtime.block_on(async {
                let multi_turn_rows =
                    run_arm(registration, &load_config, &multi_turn, &tokenizer).await;
                let single_turn_rows =
                    run_arm(registration, &load_config, &single_turn, &tokenizer).await;
                (multi_turn_rows, single_turn_rows)
            });
            let iteration_ns =
                u64::try_from(started.elapsed().as_nanos()).expect("iteration duration fits u64");
            nanoseconds += iteration_ns;
            elapsed_ns.push(iteration_ns);
            composed
        };

        // Building the digest allocates, so it runs outside the interval.
        let mut checksum = Checksum::new();
        checksum.composed(&composed.0);
        checksum.composed(&composed.1);
        match composed_checksum {
            Some(expected) => assert_eq!(
                expected,
                checksum.value(),
                "repetition changed the composed output"
            ),
            None => composed_checksum = Some(checksum.value()),
        }
    }

    // Allocation pass: the same work again, this time counted. Its wall-clock is
    // not reported.
    for _ in 0..ITERATIONS {
        let probe = AllocationProbe::start();
        let composed = runtime.block_on(async {
            let multi_turn_rows =
                run_arm(registration, &load_config, &multi_turn, &tokenizer).await;
            let single_turn_rows =
                run_arm(registration, &load_config, &single_turn, &tokenizer).await;
            (multi_turn_rows, single_turn_rows)
        });
        let sample = probe.finish();
        assert!(
            sample.allocation_count >= FIXTURE_ROWS as u64,
            "the allocation interval saw no per-row allocations; the measured \
             pipeline is not running on the counting thread"
        );
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;

        let mut checksum = Checksum::new();
        checksum.composed(&composed.0);
        checksum.composed(&composed.1);
        assert_eq!(
            composed_checksum.expect("at least one measured iteration"),
            checksum.value(),
            "counted repetition changed the composed output"
        );
    }

    let measured_rows = ITERATIONS * FIXTURE_ROWS as u64 * ARMS;
    let checksum =
        loaded_rows_checksum ^ composed_checksum.expect("at least one measured iteration");
    let median_nanoseconds = median_u64(&mut elapsed_ns);
    let receipt = json!({
        "format": "public-formats",
        "iterations": ITERATIONS,
        "allocation_count": allocation_count,
        "allocated_bytes": allocated_bytes,
        "allocs_per_row": allocation_count as f64 / measured_rows as f64,
        "nanoseconds": nanoseconds,
        "median_nanoseconds": median_nanoseconds,
        "ns_per_row": nanoseconds as f64 / measured_rows as f64,
        "median_ns_per_row": median_nanoseconds as f64 / (FIXTURE_ROWS as u64 * ARMS) as f64,
        "checksum": checksum,
    });
    println!("{receipt}");

    for case in &format_cases(&h_cua_trace) {
        println!("{}", measure_format(&runtime, &tokenizer, &registry, case));
    }

    // Interleaved whole-load A/B for the four formats that have a reference
    // composer. Both legs run in this process, alternating per iteration.
    for (format, baseline, fixture) in [
        (
            "accuracy",
            baseline_composers::compose_accuracy as BaselineCompose,
            accuracy_fixture(ab_rows),
        ),
        (
            "sharegpt",
            baseline_composers::compose_sharegpt as BaselineCompose,
            sharegpt_fixture(ab_rows),
        ),
        (
            "mt_bench",
            baseline_composers::compose_mt_bench as BaselineCompose,
            mt_bench_fixture(ab_rows),
        ),
        (
            "mmvu",
            baseline_composers::compose_mmvu as BaselineCompose,
            mmvu_fixture(ab_rows),
        ),
    ] {
        println!(
            "{}",
            measure_format_ab(
                &runtime,
                &tokenizer,
                &registry,
                format,
                format,
                baseline,
                None,
                fixture,
                ab_rows,
                Map::new(),
            )
        );
    }

    // Interleaved whole-load A/B for three formats. Alternate reference and
    // production loader/composer algorithms per iteration in one process.
    for (format, label, baseline, fixture, options) in [
        (
            "hf_instruction_response",
            "hf_instruction_response",
            baseline_composers::compose_hf_instruction as BaselineCompose,
            hf_instruction_fixture(ab_rows),
            options(&[("prompt_column", json!("instruction"))]),
        ),
        (
            "hf_conversation",
            "hf_conversation (multi_turn)",
            baseline_composers::compose_hf_conversation as BaselineCompose,
            build_fixture(ab_rows),
            conversation_options(true),
        ),
        (
            "hf_conversation",
            "hf_conversation (single_turn)",
            baseline_composers::compose_hf_conversation as BaselineCompose,
            build_fixture(ab_rows),
            conversation_options(false),
        ),
        (
            "spec_bench",
            "spec_bench",
            baseline_composers::compose_spec_bench as BaselineCompose,
            spec_bench_fixture(ab_rows),
            options(&[("multi_turn", json!(true))]),
        ),
    ] {
        println!(
            "{}",
            measure_format_ab(
                &runtime,
                &tokenizer,
                &registry,
                format,
                label,
                baseline,
                Some(baseline_load_jsonl as BaselineLoad),
                fixture,
                ab_rows,
                options,
            )
        );
    }

    // Interleaved whole-load A/B for eight pinned SPEED-Bench IDs. Each
    // ID's pre-staged cache is loaded through reference and production
    // cache-hit algorithms, alternating per iteration in one process.
    let speed_bench_cache_root = speed_bench_directory.path().join("speed-bench/v1.1");
    for (format, config) in [
        ("speed_bench", "qualitative"),
        ("speed_bench_qualitative", "qualitative"),
        ("speed_bench_throughput_1k", "throughput_1k"),
        ("speed_bench_throughput_2k", "throughput_2k"),
        ("speed_bench_throughput_8k", "throughput_8k"),
        ("speed_bench_throughput_16k", "throughput_16k"),
        ("speed_bench_throughput_32k", "throughput_32k"),
        ("speed_bench_throughput_100k", "throughput_100k"),
    ] {
        println!(
            "{}",
            measure_speed_bench_load_ab(
                &runtime,
                &tokenizer,
                &registry,
                format,
                config,
                &speed_bench_cache_root,
            )
        );
    }
}

/// The allocation scope a format's measured region is taken in.
#[derive(Clone, Copy)]
enum AllocationScope {
    /// The measured work runs on the measuring thread, so the thread-local
    /// interval sees every allocation.
    ThreadLocal,
    /// The measured work fans out to another thread, so only the
    /// process-global interval sees it.
    ProcessGlobal,
}

/// One measured iteration's allocation interval, in its format's scope.
enum ScopeProbe {
    ThreadLocal(AllocationProbe),
    ProcessGlobal(ProcessGlobalProbe),
}

impl ScopeProbe {
    fn start(scope: AllocationScope) -> Self {
        match scope {
            AllocationScope::ThreadLocal => Self::ThreadLocal(AllocationProbe::start()),
            AllocationScope::ProcessGlobal => Self::ProcessGlobal(ProcessGlobalProbe::start()),
        }
    }

    fn finish(self) -> AllocationSample {
        match self {
            Self::ThreadLocal(probe) => probe.finish(),
            Self::ProcessGlobal(probe) => probe.finish(),
        }
    }
}

/// One registered format's fixture and composer options.
struct FormatCase {
    /// Registered format id, which is also the receipt's `format` field.
    format: &'static str,
    /// Fixture source the format's loader reads.
    source: DatasetSource,
    /// One `format_options` map per arm run inside a measured iteration.
    arms: Vec<Map<String, Value>>,
    /// Which allocation scope this format's measured region is taken in.
    scope: AllocationScope,
    /// Rows the fixture yields, for the per-row normalization. Most fixtures
    /// are `FORMAT_ROWS`; the pinned SPEED-Bench configs carry their manifest
    /// row count.
    rows: usize,
}

/// Warm up, then measure one format's load -> compose pipeline and build its
/// receipt. A format the registry cannot drive reports `status:
/// "unmeasurable"` instead of a fabricated number.
fn measure_format(
    runtime: &tokio::runtime::Runtime,
    tokenizer: &BenchTokenizer,
    registry: &LoaderRegistry,
    case: &FormatCase,
) -> Value {
    let registration = match registry.get(case.format) {
        Ok(registration) => registration,
        Err(error) => {
            return unmeasurable(
                case.format,
                &format!("the registry has no registration for this format id: {error}"),
            );
        }
    };

    let mut load_config = LoadConfig::new(case.source.clone());
    load_config.bearer_token = None;
    // Every case is served from in-memory bytes, a local path, or the
    // pre-staged SPEED-Bench cache. A fetch is therefore a bug: refuse it
    // rather than silently reaching the network from a calibration run.
    load_config.fetcher = Arc::new(NoNetworkFetcher);

    // Untimed: the loader's own output, so a loader change shows up in the
    // printed checksum without polluting the measured interval.
    let loaded_rows_checksum = match runtime.block_on(registration.loader.load(&load_config)) {
        Ok(rows) => checksum_rows(&rows),
        Err(error) => {
            return unmeasurable(
                case.format,
                &format!("the generated fixture did not load: {error}"),
            );
        }
    };

    let compose_configs = case
        .arms
        .iter()
        .map(compose_config)
        .collect::<Vec<ComposeConfig>>();

    for _ in 0..WARMUP_ITERATIONS {
        runtime.block_on(async {
            for config in &compose_configs {
                run_arm(registration, &load_config, config, tokenizer).await;
            }
        });
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u64;
    let mut elapsed_ns = Vec::with_capacity(FORMAT_ITERATIONS as usize);
    let mut composed_checksum = None;

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for _ in 0..FORMAT_ITERATIONS {
        let composed = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = ScopeProbe::start(case.scope);
            let started = Instant::now();
            let composed = runtime.block_on(async {
                let mut composed = Vec::with_capacity(compose_configs.len());
                for config in &compose_configs {
                    composed.push(run_arm(registration, &load_config, config, tokenizer).await);
                }
                composed
            });
            let elapsed = started.elapsed();
            let _ = probe.finish();
            let iteration_ns =
                u64::try_from(elapsed.as_nanos()).expect("iteration duration fits u64");
            nanoseconds += iteration_ns;
            elapsed_ns.push(iteration_ns);
            composed
        } else {
            let started = Instant::now();
            let composed = runtime.block_on(async {
                let mut composed = Vec::with_capacity(compose_configs.len());
                for config in &compose_configs {
                    composed.push(run_arm(registration, &load_config, config, tokenizer).await);
                }
                composed
            });
            let iteration_ns =
                u64::try_from(started.elapsed().as_nanos()).expect("iteration duration fits u64");
            nanoseconds += iteration_ns;
            elapsed_ns.push(iteration_ns);
            composed
        };

        // Building the digest allocates, so it runs outside the interval.
        let mut checksum = Checksum::new();
        for arm in &composed {
            checksum.composed(arm);
        }
        match composed_checksum {
            Some(expected) => assert_eq!(
                expected,
                checksum.value(),
                "{}: repetition changed the composed output",
                case.format
            ),
            None => composed_checksum = Some(checksum.value()),
        }
    }

    // Allocation pass: the same work again, this time counted. Its wall-clock is
    // not reported.
    for _ in 0..FORMAT_ITERATIONS {
        let probe = ScopeProbe::start(case.scope);
        let composed = runtime.block_on(async {
            let mut composed = Vec::with_capacity(compose_configs.len());
            for config in &compose_configs {
                composed.push(run_arm(registration, &load_config, config, tokenizer).await);
            }
            composed
        });
        let sample = probe.finish();
        assert!(
            sample.allocation_count >= case.rows as u64,
            "{}: the allocation interval saw no per-row allocations; the measured \
             pipeline is not running under the interval's scope",
            case.format
        );
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;

        let mut checksum = Checksum::new();
        for arm in &composed {
            checksum.composed(arm);
        }
        assert_eq!(
            composed_checksum.expect("at least one measured iteration"),
            checksum.value(),
            "{}: counted repetition changed the composed output",
            case.format
        );
    }

    let measured_rows = FORMAT_ITERATIONS * case.rows as u64 * compose_configs.len() as u64;
    let checksum =
        loaded_rows_checksum ^ composed_checksum.expect("at least one measured iteration");
    let median_nanoseconds = median_u64(&mut elapsed_ns);
    json!({
        "format": case.format,
        "iterations": FORMAT_ITERATIONS,
        "allocation_count": allocation_count,
        "allocated_bytes": allocated_bytes,
        "allocs_per_row": allocation_count as f64 / measured_rows as f64,
        "nanoseconds": nanoseconds,
        "median_nanoseconds": median_nanoseconds,
        "ns_per_row": nanoseconds as f64 / measured_rows as f64,
        "median_ns_per_row": median_nanoseconds as f64 / (case.rows as u64 * compose_configs.len() as u64) as f64,
        "checksum": checksum,
    })
}

/// The receipt for a format this instrument cannot measure.
fn unmeasurable(format: &str, reason: &str) -> Value {
    json!({
        "format": format,
        "status": "unmeasurable",
        "reason": reason,
    })
}

/// Every format this crate registers, in registration order, with a fixture
/// shaped the way that format's loader and composer read it.
///
/// `h_cua_trace` is the on-disk trace the `h_cua_perf` case loads.
fn format_cases(h_cua_trace: &Path) -> Vec<FormatCase> {
    vec![
        bytes_case("accuracy", accuracy_fixture(FORMAT_ROWS), vec![Map::new()]),
        bytes_case("sharegpt", sharegpt_fixture(FORMAT_ROWS), vec![Map::new()]),
        bytes_case(
            "hf_instruction_response",
            hf_instruction_fixture(FORMAT_ROWS),
            vec![options(&[("prompt_column", json!("instruction"))])],
        ),
        bytes_case(
            "hf_conversation",
            build_fixture(FORMAT_ROWS),
            vec![conversation_options(true), conversation_options(false)],
        ),
        bytes_case("hf", hf_auto_fixture(), vec![Map::new()]),
        bytes_case("mt_bench", mt_bench_fixture(FORMAT_ROWS), vec![Map::new()]),
        bytes_case("mmvu", mmvu_fixture(FORMAT_ROWS), vec![Map::new()]),
        bytes_case(
            "spec_bench",
            spec_bench_fixture(FORMAT_ROWS),
            vec![options(&[("multi_turn", json!(true))])],
        ),
        speed_bench_case("speed_bench", "qualitative"),
        FormatCase {
            format: "h_cua_perf",
            source: DatasetSource::Path(h_cua_trace.to_path_buf()),
            arms: vec![Map::new()],
            // The load reads and sha256-verifies the trace on a tokio blocking
            // thread, so the thread-local interval would miss the dominant work.
            scope: AllocationScope::ProcessGlobal,
            rows: h_cua_trajectories() * h_cua_requests_per_trajectory(),
        },
        speed_bench_case("speed_bench_qualitative", "qualitative"),
        speed_bench_case("speed_bench_throughput_1k", "throughput_1k"),
        speed_bench_case("speed_bench_throughput_2k", "throughput_2k"),
        speed_bench_case("speed_bench_throughput_8k", "throughput_8k"),
        speed_bench_case("speed_bench_throughput_16k", "throughput_16k"),
        speed_bench_case("speed_bench_throughput_32k", "throughput_32k"),
        speed_bench_case("speed_bench_throughput_100k", "throughput_100k"),
        bytes_case("mooncake_hf", mooncake_hf_fixture(), vec![Map::new()]),
    ]
}

fn bytes_case(format: &'static str, rows: Vec<u8>, arms: Vec<Map<String, Value>>) -> FormatCase {
    FormatCase {
        format,
        source: DatasetSource::Bytes(Bytes::from(rows)),
        arms,
        scope: AllocationScope::ThreadLocal,
        rows: FORMAT_ROWS,
    }
}

/// A SPEED-Bench format id driven through the pinned resolver's cache-hit
/// branch.
///
/// Production reaches `speed_bench::resolve` only for a pinned
/// `DatasetSource::HuggingFace` source; the byte-source fallback every other
/// case uses never enters it. `config` selects which pinned config's
/// pre-staged cache the loader reads. The aggregate `speed_bench` id has no
/// manifest of its own, so it reads the `qualitative` config.
fn speed_bench_case(format: &'static str, config: &'static str) -> FormatCase {
    let rows = SPEED_BENCH_CONFIGS
        .iter()
        .find_map(|(name, rows)| (*name == config).then_some(*rows))
        .expect("every SPEED-Bench case names a pinned config");
    FormatCase {
        format,
        source: DatasetSource::HuggingFace {
            dataset: SPEED_BENCH_DATASET.to_string(),
            config: config.to_string(),
            split: "test".to_string(),
            max_rows: None,
            revision: Some(SPEED_BENCH_REVISION.to_string()),
        },
        arms: vec![Map::new()],
        scope: AllocationScope::ThreadLocal,
        rows,
    }
}

/// One arm's composed result, retained so the checksum can read its bytes.
struct Composed {
    conversations: Vec<Conversation>,
    store: LayeredSegmentStore,
}

/// Load the fixture and compose it into a fresh segment store.
async fn run_arm(
    registration: &DatasetFormatRegistration,
    load_config: &LoadConfig,
    compose_config: &ComposeConfig,
    tokenizer: &BenchTokenizer,
) -> Composed {
    let config = load_config.clone();
    let rows = registration
        .loader
        .load(&config)
        .await
        .expect("load the fixture");
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let conversations = registration
        .composer
        .compose(
            rows,
            compose_config,
            tokenizer,
            &mut segments,
            &mut programs,
            &mut session_ids,
        )
        .expect("compose the fixture");
    let store = segments.freeze().expect("freeze the composed segments");
    Composed {
        conversations,
        store,
    }
}

/// One interleaved A/B leg: reference or production composer. Both load
/// the same bytes through the same loader, isolating composer differences.
#[derive(Clone, Copy)]
enum Leg {
    Baseline,
    Production,
}

impl Leg {
    fn index(self) -> usize {
        match self {
            Self::Baseline => 0,
            Self::Production => 1,
        }
    }
}

/// Signature of a baseline composer copy.
type BaselineCompose = fn(
    Vec<RawRow>,
    &ComposeConfig,
    &dyn TextTokenizer,
    &mut LayeredSegmentBuilder,
    &mut SessionIdGenerator,
) -> DatasetResult<Vec<Conversation>>;

/// Signature of a baseline load copy over an in-memory byte source.
type BaselineLoad = fn(&Bytes) -> DatasetResult<Vec<RawRow>>;

/// Copying reference loader for an in-memory JSONL body.
///
/// `rows_from_public_bytes` first attempts a whole-document `Value` decode,
/// which fails on multi-line input, and then falls back to
/// `rows_from_bytes`, which copies every row's `wire` out of the source
/// buffer. The shipped path keeps a zero-copy slice of the same buffer
/// instead.
fn baseline_load_jsonl(bytes: &Bytes) -> DatasetResult<Vec<RawRow>> {
    let _ = serde_json::from_slice::<Value>(bytes);
    aiperf_workloads::dataset::loader::rows_from_bytes(bytes, None)
}

/// Load the fixture and compose it with the selected leg.
async fn run_leg(
    leg: Leg,
    baseline: BaselineCompose,
    baseline_load: Option<BaselineLoad>,
    registration: &DatasetFormatRegistration,
    load_config: &LoadConfig,
    compose_config: &ComposeConfig,
    tokenizer: &BenchTokenizer,
) -> Composed {
    let config = load_config.clone();
    let rows = match (leg, baseline_load) {
        (Leg::Baseline, Some(load)) => {
            let DatasetSource::Bytes(bytes) = &load_config.source else {
                panic!("a baseline load requires an in-memory byte source");
            };
            load(bytes).expect("load the fixture with the baseline loader")
        }
        _ => registration
            .loader
            .load(&config)
            .await
            .expect("load the fixture"),
    };
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let conversations = match leg {
        Leg::Baseline => baseline(
            rows,
            compose_config,
            tokenizer,
            &mut segments,
            &mut session_ids,
        ),
        Leg::Production => registration.composer.compose(
            rows,
            compose_config,
            tokenizer,
            &mut segments,
            &mut programs,
            &mut session_ids,
        ),
    }
    .expect("compose the fixture");
    let store = segments.freeze().expect("freeze the composed segments");
    Composed {
        conversations,
        store,
    }
}

/// One leg's accumulated samples.
#[derive(Default)]
struct LegSamples {
    allocation_count: u64,
    allocated_bytes: u64,
    elapsed_ns: Vec<u64>,
}

impl LegSamples {
    fn record_elapsed(&mut self, elapsed: Duration) {
        self.elapsed_ns
            .push(u64::try_from(elapsed.as_nanos()).expect("iteration duration fits u64"));
    }

    fn record_allocations(&mut self, sample: AllocationSample) {
        self.allocation_count += sample.allocation_count;
        self.allocated_bytes += sample.allocated_bytes;
    }

    fn median_ns(&mut self) -> u64 {
        median_u64(&mut self.elapsed_ns)
    }

    fn receipt(&mut self, rows: usize) -> Value {
        let median_ns = self.median_ns();
        let samples = self.elapsed_ns.len() as u64;
        let measured_rows = samples * rows as u64;
        json!({
            "samples": samples,
            "allocation_count": self.allocation_count,
            "allocated_bytes": self.allocated_bytes,
            "allocs_per_row": self.allocation_count as f64 / measured_rows as f64,
            "median_nanoseconds": median_ns,
            "median_ns_per_row": median_ns as f64 / rows as f64,
        })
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

/// Percent change from `baseline` to `optimized`, or `0.0` when the baseline is
/// zero (a delta from zero is not a percentage).
fn percent_change(baseline: f64, optimized: f64) -> f64 {
    if baseline == 0.0 {
        0.0
    } else {
        (optimized - baseline) / baseline * 100.0
    }
}

/// Interleaved whole-load A/B for one format.
///
/// One iteration runs exactly one leg, alternating baseline/optimized, so
/// machine drift lands on both legs in the same proportion. Each leg's elapsed
/// time is reported as the median of its samples.
///
/// Both legs load the same fixture bytes. When `baseline_load` is `Some`, the
/// baseline leg also runs the reference load path, so the whole load is
/// compared; otherwise both legs share the shipped loader and only the composer
/// differs. Every iteration asserts that the baseline and optimized legs
/// produce the same content checksum, so a baseline copy that does not
/// reproduce the shipped output fails the run instead of reporting a fabricated
/// delta.
#[allow(clippy::too_many_arguments)]
fn measure_format_ab(
    runtime: &tokio::runtime::Runtime,
    tokenizer: &BenchTokenizer,
    registry: &LoaderRegistry,
    format: &'static str,
    label: &'static str,
    baseline: BaselineCompose,
    baseline_load: Option<BaselineLoad>,
    fixture: Vec<u8>,
    rows: usize,
    options: Map<String, Value>,
) -> Value {
    let registration = match registry.get(format) {
        Ok(registration) => registration,
        Err(error) => {
            return unmeasurable(
                format,
                &format!("the registry has no registration for this format id: {error}"),
            );
        }
    };

    let mut load_config = LoadConfig::new(DatasetSource::Bytes(Bytes::from(fixture)));
    load_config.bearer_token = None;
    load_config.fetcher = Arc::new(NoNetworkFetcher);
    let compose_config = compose_config(&options);

    let loaded_rows_checksum = match runtime.block_on(registration.loader.load(&load_config)) {
        Ok(rows) => checksum_rows(&rows),
        Err(error) => {
            return unmeasurable(
                format,
                &format!("the generated fixture did not load: {error}"),
            );
        }
    };

    for _ in 0..WARMUP_ITERATIONS {
        for leg in [Leg::Baseline, Leg::Production] {
            runtime.block_on(run_leg(
                leg,
                baseline,
                baseline_load,
                registration,
                &load_config,
                &compose_config,
                tokenizer,
            ));
        }
    }

    let mut legs = [LegSamples::default(), LegSamples::default()];
    let mut expected_checksum = None;

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for iteration in 0..AB_ITERATIONS {
        let leg = if iteration % 2 == 0 {
            Leg::Baseline
        } else {
            Leg::Production
        };
        let (composed, elapsed) = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let composed = runtime.block_on(run_leg(
                leg,
                baseline,
                baseline_load,
                registration,
                &load_config,
                &compose_config,
                tokenizer,
            ));
            let elapsed = started.elapsed();
            let _ = probe.finish();
            (composed, elapsed)
        } else {
            let started = Instant::now();
            let composed = runtime.block_on(run_leg(
                leg,
                baseline,
                baseline_load,
                registration,
                &load_config,
                &compose_config,
                tokenizer,
            ));
            (composed, started.elapsed())
        };
        legs[leg.index()].record_elapsed(elapsed);

        // Building the digest allocates, so it runs outside the interval.
        let mut checksum = Checksum::new();
        checksum.composed(&composed);
        let checksum = checksum.value();
        match expected_checksum {
            Some(expected) => assert_eq!(
                expected,
                checksum,
                "{format}: the {} leg changed the composed output",
                match leg {
                    Leg::Baseline => "baseline",
                    Leg::Production => "optimized",
                }
            ),
            None => expected_checksum = Some(checksum),
        }
    }

    // Allocation pass: the same interleaved legs again, this time counted. Its
    // wall-clock is not reported.
    //
    // The interval is process-global, not thread-local: the shipped
    // prompt-list composer fans its prepass out to its own bounded pool
    // (`support::prepass_pool`), while the baseline copy runs on the current
    // rayon pool. A thread-local interval would count the baseline's
    // allocations and silently miss every optimized prepass allocation, which
    // reads as a large fake win. The process-global scope counts both legs'
    // workers, so the delta is the change and not the pool the leg ran on.
    for iteration in 0..AB_ITERATIONS {
        let leg = if iteration % 2 == 0 {
            Leg::Baseline
        } else {
            Leg::Production
        };
        let probe = ProcessGlobalProbe::start();
        let composed = runtime.block_on(run_leg(
            leg,
            baseline,
            baseline_load,
            registration,
            &load_config,
            &compose_config,
            tokenizer,
        ));
        let sample = probe.finish();
        assert!(
            sample.allocation_count >= rows as u64,
            "{format}: the allocation interval saw no per-row allocations; the measured \
             pipeline is not running on the counting thread"
        );
        legs[leg.index()].record_allocations(sample);

        let mut checksum = Checksum::new();
        checksum.composed(&composed);
        assert_eq!(
            expected_checksum.expect("at least one measured iteration"),
            checksum.value(),
            "{format}: the counted {} leg changed the composed output",
            match leg {
                Leg::Baseline => "baseline",
                Leg::Production => "optimized",
            }
        );
    }

    let baseline_receipt = legs[0].receipt(rows);
    let optimized_receipt = legs[1].receipt(rows);
    let delta = json!({
        "allocs_per_row_pct": percent_change(
            baseline_receipt["allocs_per_row"].as_f64().unwrap_or(0.0),
            optimized_receipt["allocs_per_row"].as_f64().unwrap_or(0.0),
        ),
        "allocated_bytes_pct": percent_change(
            baseline_receipt["allocated_bytes"].as_f64().unwrap_or(0.0),
            optimized_receipt["allocated_bytes"].as_f64().unwrap_or(0.0),
        ),
        "median_ns_pct": percent_change(
            baseline_receipt["median_nanoseconds"].as_f64().unwrap_or(0.0),
            optimized_receipt["median_nanoseconds"].as_f64().unwrap_or(0.0),
        ),
    });

    json!({
        "format": label,
        "registry_format": format,
        "mode": "interleaved_ab",
        "rows": rows,
        "iterations": AB_ITERATIONS,
        "iterations_per_leg": AB_ITERATIONS / 2,
        "loaded_rows_checksum": loaded_rows_checksum,
        "baseline": baseline_receipt,
        "optimized": optimized_receipt,
        "delta": delta,
        "checksum": expected_checksum.expect("at least one measured iteration"),
        "checksum_match": true,
    })
}

/// Interleaved whole-load A/B for one pinned SPEED-Bench id.
///
/// Both legs run the same composer; only the cache-hit loader branch differs.
/// The baseline leg uses the reference in
/// [`baseline_speed_bench_load`], the optimized leg is the shipped
/// `registration.loader.load`. One iteration runs exactly one leg, alternating
/// per iteration, so machine drift lands on both legs in the same proportion.
fn measure_speed_bench_load_ab(
    runtime: &tokio::runtime::Runtime,
    tokenizer: &BenchTokenizer,
    registry: &LoaderRegistry,
    format: &'static str,
    config: &'static str,
    cache_root: &Path,
) -> Value {
    let registration = match registry.get(format) {
        Ok(registration) => registration,
        Err(error) => {
            return unmeasurable(
                format,
                &format!("the registry has no registration for this format id: {error}"),
            );
        }
    };

    let rows = SPEED_BENCH_CONFIGS
        .iter()
        .find_map(|(name, rows)| (*name == config).then_some(*rows))
        .expect("every SPEED-Bench id names a pinned config");
    let cache_path = cache_root.join(format!("{config}.jsonl"));

    let mut load_config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: SPEED_BENCH_DATASET.to_string(),
        config: config.to_string(),
        split: "test".to_string(),
        max_rows: None,
        revision: Some(SPEED_BENCH_REVISION.to_string()),
    });
    load_config.bearer_token = None;
    load_config.fetcher = Arc::new(NoNetworkFetcher);
    let compose_config = compose_config(&Map::new());

    let loaded_rows_checksum = match runtime.block_on(registration.loader.load(&load_config)) {
        Ok(rows) => checksum_rows(&rows),
        Err(error) => {
            return unmeasurable(
                format,
                &format!("the pre-staged cache did not load: {error}"),
            );
        }
    };

    for _ in 0..WARMUP_ITERATIONS {
        for leg in [Leg::Baseline, Leg::Production] {
            runtime.block_on(run_load_leg(
                leg,
                registration,
                &load_config,
                config,
                &cache_path,
                &compose_config,
                tokenizer,
            ));
        }
    }

    let mut legs = [LegSamples::default(), LegSamples::default()];
    let mut expected_checksum = None;

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for iteration in 0..SPEED_BENCH_AB_ITERATIONS {
        let leg = if iteration % 2 == 0 {
            Leg::Baseline
        } else {
            Leg::Production
        };
        let (composed, elapsed) = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let composed = runtime.block_on(run_load_leg(
                leg,
                registration,
                &load_config,
                config,
                &cache_path,
                &compose_config,
                tokenizer,
            ));
            let elapsed = started.elapsed();
            let _ = probe.finish();
            (composed, elapsed)
        } else {
            let started = Instant::now();
            let composed = runtime.block_on(run_load_leg(
                leg,
                registration,
                &load_config,
                config,
                &cache_path,
                &compose_config,
                tokenizer,
            ));
            (composed, started.elapsed())
        };
        legs[leg.index()].record_elapsed(elapsed);

        // Building the digest allocates, so it runs outside the interval.
        let mut checksum = Checksum::new();
        checksum.composed(&composed);
        let checksum = checksum.value();
        match expected_checksum {
            Some(expected) => assert_eq!(
                expected,
                checksum,
                "{format}: the {} leg changed the composed output",
                match leg {
                    Leg::Baseline => "baseline",
                    Leg::Production => "optimized",
                }
            ),
            None => expected_checksum = Some(checksum),
        }
    }

    // Allocation pass: the same interleaved legs again, this time counted. Its
    // wall-clock is not reported.
    for iteration in 0..SPEED_BENCH_AB_ITERATIONS {
        let leg = if iteration % 2 == 0 {
            Leg::Baseline
        } else {
            Leg::Production
        };
        let probe = AllocationProbe::start();
        let composed = runtime.block_on(run_load_leg(
            leg,
            registration,
            &load_config,
            config,
            &cache_path,
            &compose_config,
            tokenizer,
        ));
        let sample = probe.finish();
        assert!(
            sample.allocation_count >= rows as u64,
            "{format}: the allocation interval saw no per-row allocations; the measured \
             pipeline is not running on the counting thread"
        );
        legs[leg.index()].record_allocations(sample);

        let mut checksum = Checksum::new();
        checksum.composed(&composed);
        assert_eq!(
            expected_checksum.expect("at least one measured iteration"),
            checksum.value(),
            "{format}: the counted {} leg changed the composed output",
            match leg {
                Leg::Baseline => "baseline",
                Leg::Production => "optimized",
            }
        );
    }

    let baseline_receipt = legs[0].receipt(rows);
    let optimized_receipt = legs[1].receipt(rows);
    let delta = json!({
        "allocs_per_row_pct": percent_change(
            baseline_receipt["allocs_per_row"].as_f64().unwrap_or(0.0),
            optimized_receipt["allocs_per_row"].as_f64().unwrap_or(0.0),
        ),
        "allocated_bytes_pct": percent_change(
            baseline_receipt["allocated_bytes"].as_f64().unwrap_or(0.0),
            optimized_receipt["allocated_bytes"].as_f64().unwrap_or(0.0),
        ),
        "median_ns_pct": percent_change(
            baseline_receipt["median_nanoseconds"].as_f64().unwrap_or(0.0),
            optimized_receipt["median_nanoseconds"].as_f64().unwrap_or(0.0),
        ),
    });

    json!({
        "format": format,
        "mode": "interleaved_ab_load",
        "config": config,
        "rows": rows,
        "iterations": SPEED_BENCH_AB_ITERATIONS,
        "iterations_per_leg": SPEED_BENCH_AB_ITERATIONS / 2,
        "loaded_rows_checksum": loaded_rows_checksum,
        "baseline": baseline_receipt,
        "optimized": optimized_receipt,
        "delta": delta,
        "checksum": expected_checksum.expect("at least one measured iteration"),
        "checksum_match": true,
    })
}

/// Load the pre-staged cache with the selected leg, then compose it with the
/// shipped composer.
async fn run_load_leg(
    leg: Leg,
    registration: &DatasetFormatRegistration,
    load_config: &LoadConfig,
    config: &str,
    cache_path: &Path,
    compose_config: &ComposeConfig,
    tokenizer: &BenchTokenizer,
) -> Composed {
    let rows = match leg {
        Leg::Baseline => baseline_speed_bench_load::load_baseline(config, cache_path)
            .expect("the baseline cache-hit load succeeds"),
        Leg::Production => registration
            .loader
            .load(&load_config.clone())
            .await
            .expect("the shipped cache-hit load succeeds"),
    };
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let conversations = registration
        .composer
        .compose(
            rows,
            compose_config,
            tokenizer,
            &mut segments,
            &mut programs,
            &mut session_ids,
        )
        .expect("compose the pre-staged cache");
    let store = segments.freeze().expect("freeze the composed segments");
    Composed {
        conversations,
        store,
    }
}

fn compose_config(options: &Map<String, Value>) -> ComposeConfig {
    let mut config = ComposeConfig::new("bench-model", RngRoot::new(Some(0x5eed)));
    config.format_options = options.clone();
    config
}

fn conversation_options(multi_turn: bool) -> Map<String, Value> {
    options(&[
        ("conversation_column", json!("messages")),
        ("multi_turn", json!(multi_turn)),
    ])
}

fn options(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), value.clone()))
        .collect()
}

/// A deterministic few-hundred-row JSONL fixture of multi-turn conversations.
///
/// Content length varies per row so the tokenizer and intern paths see more
/// than one size, and a quarter of the rows carry an `<image>` marker so the
/// text normalization branch is exercised. Orphaned `from` roles, cased chat
/// roles and interposed system messages make the A/B checksum guard exercise
/// current pairing semantics, not just clean alternating roles.
fn build_fixture(rows: usize) -> Vec<u8> {
    let mut buffer = Vec::new();
    for index in 0..rows {
        let mut messages = Vec::with_capacity(MESSAGES_PER_ROW * 2 + 1);
        messages.push(json!({"from": "human", "content": filler(index, 0)}));
        for turn in 0..MESSAGES_PER_ROW {
            let role = if turn % 2 == 0 { "User" } else { "Assistant" };
            let marker = if turn == 2 && index % 4 == 0 {
                "<image>"
            } else {
                ""
            };
            let content = format!("{marker}{}", filler(index, turn));
            messages.push(json!({"role": role, "content": content}));
            if turn % 2 == 0 {
                messages.push(json!({"role": "System", "content": "skip this message"}));
            }
        }
        let row = json!({"id": format!("row-{index:04}"), "messages": messages});
        serde_json::to_writer(&mut buffer, &row).expect("fixture row serializes");
        buffer.push(b'\n');
    }
    buffer
}

/// Deterministic prompt body, unique per row and turn.
fn filler(index: usize, turn: usize) -> String {
    const FILLER: &str = "the quick brown fox jumps over the lazy dog over and over";
    format!("row {index} turn {turn}: {}", FILLER.repeat(1 + index % 3))
}

/// Relative prompt-size weight for a pinned SPEED-Bench config.
///
/// The published throughput configs target 1k/2k/8k/16k/32k/100k-token prompts.
/// The fixture scales its synthetic content by the same 1:2:8:16:32:100 ratio
/// so each throughput id exercises a distinct workload instead of the same row
/// shape six times; qualitative stays at 1. The absolute size is scaled down so the
/// calibration bench stays tractable, but the ordering and ratio are the
/// published ones.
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
    let body = filler(turn, turn);
    let mut content = format!("{question_id} turn {turn}: ");
    for index in 0..weight {
        if index > 0 {
            content.push(' ');
        }
        content.push_str(&body);
    }
    content
}

fn jsonl(rows: impl IntoIterator<Item = Value>) -> Vec<u8> {
    let mut buffer = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut buffer, &row).expect("fixture row serializes");
        buffer.push(b'\n');
    }
    buffer
}

/// Accuracy problems: a prompt plus the task id that keys the result.
fn accuracy_fixture(rows: usize) -> Vec<u8> {
    jsonl((0..rows).map(|index| {
        json!({
            "prompt": filler(index, 0),
            "task": "bench-task",
            "metadata": {"generation_size": 64},
        })
    }))
}

/// ShareGPT conversations: two human/gpt pairs per row, with non-members
/// interposed so every A/B run checks filter-before-pair semantics. The first
/// pair carries a marker and padding so the checksum also checks verbatim text.
fn sharegpt_fixture(rows: usize) -> Vec<u8> {
    jsonl((0..rows).map(|index| {
        json!({
            "conversations": [
                {"from": "human", "value": format!("  <image>\n{}  ", filler(index, 0))},
                {"from": "system", "value": "skip this message"},
                {"from": "gpt", "value": format!("  {}  ", filler(index, 1))},
                {"from": "human", "value": filler(index, 2)},
                {"from": "tool", "value": "skip this result"},
                {"from": "gpt", "value": filler(index, 3)},
            ],
        })
    }))
}

/// Flat Hugging Face instruction/response rows.
fn hf_instruction_fixture(rows: usize) -> Vec<u8> {
    jsonl((0..rows).map(|index| {
        json!({
            "instruction": filler(index, 0),
            "response": filler(index, 1),
        })
    }))
}

/// Arbitrary Hugging Face rows whose prompt/completion layout the auto
/// composer infers.
///
/// The `messages` column is a non-empty array of `{role, content}` objects, so
/// `infer_row_layout` reports `RowLayout::Messages` and the composer's
/// in-place message-array arm runs, rather than the flat prompt arm a
/// `{prompt, completion}` row would select.
fn hf_auto_fixture() -> Vec<u8> {
    jsonl((0..FORMAT_ROWS).map(|index| {
        json!({
            "messages": [
                {"role": "user", "content": filler(index, 0)},
                {"role": "assistant", "content": filler(index, 1)},
            ],
        })
    }))
}

/// MT-Bench prompt lists.
fn mt_bench_fixture(rows: usize) -> Vec<u8> {
    jsonl((0..rows).map(|index| json!({"prompt": [filler(index, 0), filler(index, 1)]})))
}

/// MMVU video questions: a question, choices, and one video reference.
fn mmvu_fixture(rows: usize) -> Vec<u8> {
    jsonl((0..rows).map(|index| {
        json!({
            "question": filler(index, 0),
            "choices": {"A": "alpha", "B": "beta"},
            "video": "http://example.invalid/video.mp4",
        })
    }))
}

/// Spec-Bench turn lists.
fn spec_bench_fixture(rows: usize) -> Vec<u8> {
    jsonl((0..rows).map(|index| json!({"turns": [filler(index, 0), filler(index, 1)]})))
}

/// Pre-stage every pinned SPEED-Bench config under `root`, the directory
/// `speed_bench::resolve::cache_root` derives from
/// `AIPERF_DATASET_CACHE_DIR`.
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
///
/// The resolver reads `{root}/{config}.jsonl`, so the file name is the config
/// name. Each skeleton row becomes one cache row whose `messages` length is the
/// pinned turn count, which is what the manifest digest hashes.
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

/// A fetcher that refuses every request.
///
/// The SPEED-Bench cases must be served from the pre-staged cache: a cache
/// miss would otherwise resolve and download the source datasets, so the bench
/// fails loudly instead of reaching the network.
struct NoNetworkFetcher;

impl NoNetworkFetcher {
    fn refusal(url: &str) -> DatasetError {
        DatasetError::Validation(format!(
            "the load_speed bench is offline: refusing to fetch {url}. The SPEED-Bench cases \
             must be served from the pre-staged cache."
        ))
    }
}

#[async_trait]
impl DatasetFetcher for NoNetworkFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> DatasetResult<Bytes> {
        Err(Self::refusal(url))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        _bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> DatasetResult<Bytes> {
        Err(Self::refusal(url))
    }
}

/// Hugging Face agent trajectories mapped into recorded Mooncake replay; each
/// row's assistant boundary becomes one request.
///
/// The format records the whole message prefix before *every* assistant
/// boundary, so a single-boundary row measures only the mapping's degenerate
/// case: it never expands a trajectory, never re-decodes a prefix, and never
/// repeats a `tools` block. Each session here carries `MOONCAKE_HF_TURNS`
/// tool-using turns — two boundaries each, with the recorded tool result
/// between them — and one shared tool schema block, which is the shape the
/// published agent corpora have.
fn mooncake_hf_fixture() -> Vec<u8> {
    let tools = json!([
        {"type": "function", "function": {
            "name": "read_file",
            "description": "Read a file from the sandbox filesystem.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "description": "Absolute path to read."},
                "max_bytes": {"type": "integer", "description": "Truncate after this many bytes."}
            }, "required": ["path"]}
        }},
        {"type": "function", "function": {
            "name": "list_dir",
            "description": "List the entries of a directory in the sandbox filesystem.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "description": "Absolute directory path."}
            }, "required": ["path"]}
        }}
    ]);
    jsonl((0..FORMAT_ROWS).map(|index| {
        let mut messages = vec![json!({
            "role": "system",
            "content": filler(index, 0),
        })];
        for turn in 0..MOONCAKE_HF_TURNS {
            messages.push(json!({"role": "user", "content": filler(index, turn + 1)}));
            messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": format!("call-{index}-{turn}"), "type": "function",
                    "function": {"name": "read_file",
                        "arguments": format!("{{\"path\":\"/etc/f{turn}\"}}")}}],
            }));
            messages.push(json!({
                "role": "tool",
                "tool_call_id": format!("call-{index}-{turn}"),
                "content": filler(index, turn + 2),
            }));
            messages.push(json!({"role": "assistant", "content": filler(index, turn + 3)}));
        }
        json!({
            "session_id": format!("session-{index}"),
            "messages": messages,
            "tools": tools,
            "extra": {"temperature": 0.0, "max_tokens": 64},
        })
    }))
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
    const TRACE_NAME: &str = "trace.jsonl.zst";
    let trace = directory.join(TRACE_NAME);
    let trajectories = h_cua_trajectories();
    let requests_per_trajectory = h_cua_requests_per_trajectory();

    let mut plain = Vec::new();
    let mut session_turns = Map::new();
    for trajectory in 0..trajectories {
        let session = format!("traj-{trajectory:02}");
        session_turns.insert(session.clone(), json!(requests_per_trajectory));
        for request in 0..requests_per_trajectory {
            serde_json::to_writer(&mut plain, &h_cua_record(&session, request))
                .expect("h_cua_perf fixture record serializes");
            plain.push(b'\n');
        }
    }

    let compressed = zstd::stream::encode_all(std::io::Cursor::new(&plain), 0)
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
        // The real parsed size, so the loader's memory advisory stays silent
        // at corpus scale instead of comparing against a fixed tiny constant.
        "size_mb": plain.len() as f64 / 1e6,
        "num_turns": trajectories * requests_per_trajectory,
    });
    std::fs::write(
        directory.join("trace.meta.json"),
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

/// Median of the per-iteration elapsed times. Sorts in place.
fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn checksum_rows(rows: &[RawRow]) -> u64 {
    let mut checksum = Checksum::new();
    checksum.int(rows.len() as u64);
    for row in rows {
        match &row.wire {
            Some(wire) => checksum.bytes(wire),
            None => checksum
                .bytes(&serde_json::to_vec(&row.value).expect("serialize a loaded fixture row")),
        }
    }
    checksum.value()
}

/// Order-sensitive 64-bit content digest (FNV-1a) over the composed output.
struct Checksum(u64);

impl Checksum {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn value(self) -> u64 {
        self.0
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn int(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn text(&mut self, value: &str) {
        self.int(value.len() as u64);
        self.bytes(value.as_bytes());
    }

    fn optional_text(&mut self, value: Option<&str>) {
        match value {
            Some(value) => {
                self.int(1);
                self.text(value);
            }
            None => self.int(0),
        }
    }

    fn optional_int(&mut self, value: Option<u64>) {
        match value {
            Some(value) => {
                self.int(1);
                self.int(value);
            }
            None => self.int(0),
        }
    }

    fn composed(&mut self, composed: &Composed) {
        self.int(composed.conversations.len() as u64);
        for conversation in &composed.conversations {
            self.text(conversation.session_id.as_str());
            self.int(conversation.turns.len() as u64);
            for turn in &conversation.turns {
                self.optional_text(turn.role.as_deref());
                self.optional_int(turn.max_tokens.map(u64::from));
                self.optional_int(turn.input_tokens);
                self.optional_text(turn.source_kind.as_deref());
                self.optional_text(turn.model.as_ref().map(ModelId::as_str));
                self.int(turn.content.len() as u64);
                for group in &turn.content {
                    self.text(group.kind.as_str());
                    self.text(&group.name);
                    self.int(group.handles.len() as u64);
                    for handle in &group.handles {
                        let node = composed
                            .store
                            .required_node(*handle)
                            .expect("composed handle resolves");
                        if let ContentMetadata::Text { token_count, .. } = node.metadata {
                            self.int(u64::from(token_count));
                        }
                        if let Some(view) = node.bytes {
                            self.bytes(
                                composed
                                    .store
                                    .bytes(view)
                                    .expect("composed text bytes are readable"),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Deterministic stand-in for the endpoint tokenizer.
struct BenchTokenizer;

impl TextTokenizer for BenchTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(text
            .split_whitespace()
            .map(|word| u32::try_from(word.len()).unwrap_or(u32::MAX))
            .collect())
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        Ok(token_ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" "))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "bench-whitespace"
    }
}
