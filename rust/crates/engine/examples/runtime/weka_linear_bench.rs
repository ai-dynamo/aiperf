// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full-corpus **linear public-path** retained-memory and prepared-materialization
//! harness for the WEKA trace corpus.
//!
//! This is the linear counterpart of `weka_bench.rs`. It measures the **public**
//! linear path — load → reconstruct → compose → prepare → materialize — reached
//! through library APIs, and emits the reviewed `kind` row contract so the reviewed
//! driver and the frozen PSS sampler run
//! against it unchanged.
//!
//! **Not covered.** This harness does not exercise the scheduler, the HTTP
//! transport, records or artifacts, the CLI parent/worker process tree, or the
//! graph engine. Its residency numbers describe this example process only, and no
//! full-CLI claim is made anywhere in this file.
//!
//! Run:
//! ```bash
//! AIPERF_BENCH_SOURCE_HEAD=<verified-source-sha> cargo run -p aiperf-engine \
//!   --release --example runtime_weka_linear_bench -- /path/to/traces.jsonl 1000
//! ```
//!
//! Run only on the authorized benchmark target.
//!
//! # Two separately labelled measurement stages
//!
//! 1. **`prepared_resident`** — the resident census taken *after* preparation
//!    (`Dataset::lower_programs`, which resolves the endpoint bindings and
//!    performs the shape lowering internally) and *before* any dispatch. This is
//!    the number the resident-memory check consumes. It is emitted by
//!    `weka_retained_memory`, labelled with `measurement_stage`.
//! 2. **`dispatch`** — real `ConversationSession::materialize_prepared` calls at
//!    representative turns, with exact body bytes and digests. Emitted as
//!    `weka_program_materialization` rows, labelled with `measurement_stage`.
//!
//! The census is taken before dispatch precisely so dispatch's own diagnostic
//! overhead cannot contaminate it.
//!
//! # What this is, and what it is not
//!
//! **Pure composition.** Every step is an existing public API. The prepared path
//! mirrors the workloads `prompt_program_baseline` example; the WEKA
//! composition mirrors `runtime::online_execution`'s `lower_legacy_agentic`. This
//! example adds no product code, no new seam, and no re-export.
//!
//! **No graph reuse.** It imports no `weka_bench/probe.rs`, no
//! `SegmentItemsMaterializer`, no `BodyPlan`/`RequestBindings` construction. Its
//! counting allocator is its own, thread-local gated, and counts only inside the
//! measured loop.
//!
//! **No cross-engine count comparison.** `weka_compile_summary` carries the
//! reviewed three keys for row-contract compatibility, but they are *linear*
//! quantities named by `count_scope`, and are only ever compared
//! baseline-vs-candidate within this harness — never against a graph run.
//!
//! **Real digests, not substitutes.** `weka_static_content_digest` hashes the
//! exact prepared wire bytes this run materialized, under an explicitly versioned
//! linear scheme. It is a linear-arm content check, not a claim of wire parity:
//! byte-identity wire proof remains the fixed-identity matrix's scope.
//!
//! # Honest limits
//!
//! - `iterations` is the **real** repeat count for each selected turn's
//!   `materialize_prepared` loop. Cost is
//!   `iterations × selected turns × conversations`, so a full-corpus walk wants a
//!   modest `--iterations`; the row reports `total_materializations` so the cost
//!   is never invisible. Nothing is silently ignored.
//! - Reply capture between turns is deterministic and identical on both sides, so
//!   the delta chain the session accumulates is reproducible.
//! - Retained bytes are the dataset's visitor lower bound, not physical memory;
//!   self `VmHWM` and sampled tree PSS are different instruments, reported
//!   separately and never summed.
//! - `--tstar-slice` mirrors the agentic-replay parent path's t\* snapshot via
//!   ORIGINAL-CURSOR selection over the full canonical corpus (no sliced
//!   conversation copies). It is **off by default** so the default covers the
//!   whole composed corpus; the mode that ran is recorded in
//!   `configuration.trajectory_slice`.
//! - **Tolerated failures are counted, not concealed.** Reconstruction substitutes
//!   an empty string for a decode failure and zero for a token-count failure,
//!   exactly as the production legacy-WEKA path does — diverging would measure a
//!   different corpus than production. The occurrences are counted in
//!   `decode_fallbacks` and `token_count_fallbacks` on `weka_compile_summary`, so a
//!   failure is visible evidence rather than silence. Reconstruction itself fails
//!   closed: a truncated trace or a result/trace count mismatch aborts the run.
//! - **No body content is ever emitted.** Rows carry lengths, digests, counts and
//!   existing corpus identifiers only; the materialized bytes themselves stay in
//!   the private run artifact and are never printed into a parent summary.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use bytes::Bytes;
use serde_json::json;
use serde_json::value::RawValue;

use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_workloads::agentx::config::WekaConfig;
use aiperf_workloads::agentx::corpus::CorpusTokenSynth;
use aiperf_workloads::agentx::loader::{
    MainReconstructOptions, convert_traces_parallel, load_weka_traces_from_documents,
};
use aiperf_workloads::agentx::weka_dataset::{TrajectoryLaneOptions, select_trajectory_lanes};

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpoint, RawEndpointConfig};
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::rng::compat::python_random::PythonRandomGenerator;
use aiperf_core::rng::namespace::DATASET_CODING_CONTENT_CORPUS;
use aiperf_engine::kernel::preparation::load_local_tokenizer;
use aiperf_workloads::dataset::synthesis::coding::build_coding_corpus;
use aiperf_workloads::dataset::{ConversationSession, Dataset, EndpointRequestMaterializer};

/// Fixed declared seed, matching `weka_bench`'s `content_root_seed`. Both sides of
/// a paired comparison must use the same seed or the coding corpus differs.
const DECLARED_SEED: u64 = 1234;

/// Fixed declared benchmark id, retained for row identity on both sides of a
/// paired comparison. Cache-bust marker identity is NOT baked from it: the
/// canonical compiler leaves the marker as an unbound session-value slot that
/// realization binds (see `DECLARED_MARKER_VALUE`).
const DECLARED_BENCHMARK_ID: &str = "weka-linear-bench";

/// Fixed marker bytes this harness binds into the compiled cache-bust layout's
/// scalar slot zero before any materialization — the deterministic stand-in for
/// the per-realization runtime marker, identical on both sides of a paired run.
const DECLARED_MARKER_VALUE: &[u8] = b"012345abcdef";

/// Model name the prepared endpoint binds against. Fixed so both sides bind the
/// same request spec.
const PRIMARY_MODEL: &str = "weka-linear-bench-model";

/// Endpoint dialect this harness prepares and dispatches.
const ENDPOINT_ID: &str = "chat";

/// Versioned linear content-digest scheme. Digest framing length-prefixes the
/// conversation id, and composition goes through the canonical source-program
/// compiler (runtime-bound marker bytes, not a baked benchmark-id marker). Bump
/// the version whenever either changes. Never comparable with the graph
/// harness's `weka-static-seg-views-v2`, and never presented as wire parity.
const LINEAR_DIGEST_SCHEME: &str = "weka-linear-prepared-wires-v3";

/// Marker the comparator gates on to prove a run was not capped. Kept byte-exact
/// with `weka_bench.rs`'s uncapped arm so the same gate applies.
const UNCAPPED_SCOPE: &str = "uncapped supplied file; not necessarily the public full corpus";

/// Marker for a capped run. Kept byte-exact with `weka_bench.rs`'s capped arm.
const CAPPED_SCOPE: &str = "capped roots; full raw input still acquired";

/// Deterministic reply captured between turns so the delta chain the session
/// accumulates is reproducible across runs and across both sides.
const CAPTURED_REPLY: &str = "WEKA linear benchmark reply";

/// Tokens attributed to each captured reply.
const CAPTURED_REPLY_TOKENS: u64 = 1;

/// Counted, not concealed. Reconstruction tolerates a decode failure by
/// substituting an empty string, exactly as the production legacy-WEKA path does
/// (`runtime::online_execution`). The harness must tolerate it too, or it would
/// measure a different corpus than production — so the tolerance is kept and the
/// occurrence is counted instead, making a failure visible evidence rather than
/// silence. Atomics, because reconstruction runs the decoder on the rayon pool.
static DECODE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Counted, not concealed — the token-count counterpart of [`DECODE_FALLBACKS`].
/// Production tolerates a counting failure as zero tokens; this harness matches
/// that and reports how often it happened.
static TOKEN_COUNT_FALLBACKS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static CALLS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Counting allocator gated by a thread-local flag, so only the measured
/// materialization loop is counted and unrelated allocation is excluded.
struct CountingAllocator;

fn record(pointer: *mut u8, size: usize) {
    if !pointer.is_null() && COUNTING.with(Cell::get) {
        CALLS.with(|calls| calls.set(calls.get().saturating_add(1)));
        BYTES.with(|bytes| bytes.set(bytes.get().saturating_add(size as u64)));
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        record(pointer, layout.size());
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        record(pointer, layout.size());
        pointer
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let pointer = unsafe { System.realloc(pointer, layout, size) };
        record(pointer, size);
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn digest(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hash = blake3::Hasher::new();
    let mut buffer = [0; 65536];
    loop {
        let size = file.read(&mut buffer)?;
        if size == 0 {
            return Ok(hash.finalize().to_hex().to_string());
        }
        hash.update(&buffer[..size]);
    }
}

/// Read `/proc` fields into a name -> value map, or `None` when unavailable.
fn proc_fields(path: &str, names: &[&str]) -> Option<serde_json::Map<String, serde_json::Value>> {
    let text = fs::read_to_string(path).ok()?;
    Some(
        text.lines()
            .filter_map(|line| {
                let (name, rest) = line.split_once(':')?;
                if !names.contains(&name) {
                    return None;
                }
                let value: u64 = rest.split_whitespace().next()?.parse().ok()?;
                Some((name.to_owned(), json!(value)))
            })
            .collect(),
    )
}

/// Read the corpus into `RawValue` documents, mirroring the graph source's shape
/// rule: a WEKA file is either one trace as a whole JSON document or a JSONL
/// corpus with one trace per line. The bytes are read once and split in memory
/// rather than re-opened.
///
/// The corpus is untrusted data: it is never interpreted beyond the `RawValue`
/// boundary the loader requires, and no field is read here.
fn read_documents(path: &Path, label: &str) -> Result<Vec<Box<RawValue>>> {
    let bytes = fs::read(path).with_context(|| format!("reading corpus {label}"))?;

    if let Ok(text) = std::str::from_utf8(&bytes)
        && let Ok(document) = RawValue::from_string(text.to_owned())
    {
        return Ok(vec![document]);
    }

    let mut documents = Vec::new();
    for (index, line) in bytes.split(|byte| *byte == b'\n').enumerate() {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.iter().all(|byte| byte.is_ascii_whitespace()) {
            continue;
        }
        let text = std::str::from_utf8(line)
            .map_err(|error| anyhow!("{label} line {index} is not UTF-8: {error}"))?;
        let document = RawValue::from_string(text.to_owned())
            .map_err(|error| anyhow!("{label} line {index} is not a JSON document: {error}"))?;
        documents.push(document);
    }
    ensure!(
        !documents.is_empty(),
        "{label} produced no JSON documents; expected one trace per line or one whole document"
    );
    Ok(documents)
}

/// Representative turn indexes for one conversation: first, a small window, and
/// tail. Mirrors the graph harness's `[0, 9, 49, 99, len-1]` selection so the two
/// arms sample comparable positions.
fn selected_turn_indexes(turn_count: usize) -> Vec<usize> {
    let mut indexes = vec![0, 9, 49, 99, turn_count.saturating_sub(1)];
    indexes.sort_unstable();
    indexes.dedup();
    indexes.retain(|index| *index < turn_count);
    indexes
}

/// One deterministic materialization, returning the exact wire bytes.
fn materialize_once(
    session: &ConversationSession,
    endpoint: &dyn PreparedEndpoint,
) -> Result<Bytes> {
    let request = session.materialize_prepared(
        &EndpointRequestMaterializer,
        endpoint,
        PRIMARY_MODEL,
        CreditPhase::Profiling,
        &Overrides::new(),
        None,
    )?;
    Ok(request.body.to_wire()?)
}

/// Role-free by-kind payload bytes, computed with the same formula the baseline
/// adapter uses: `node.bytes + token_ids * 4 (+ hash_ids * 8)` — deliberately
/// WITHOUT the `node.role()` contribution that the raw `SegmentStore::census()`
/// adds.
///
/// This is the arm the paired comparison uses. The raw role-inclusive census is
/// preserved separately on the row as its own instrument and is never substituted
/// here. Keys are the actual `ContentKind::kind_name` spellings.
///
/// Extracted as a named function so the cross-formula fixtures exercise the real
/// measurement path rather than a re-typed copy of the formula.
fn rolefree_bytes_by_kind(
    store: &dyn aiperf_core::segment_store::SegmentStore,
) -> BTreeMap<String, usize> {
    let mut out: BTreeMap<String, usize> = BTreeMap::new();
    for handle in store.handles() {
        let Some(node) = store.node(handle) else {
            continue;
        };
        let mut bytes = node.bytes.map_or(0, |view| view.len());
        bytes += node.token_ids().map_or(0, |ids| ids.len() * 4);
        if let aiperf_core::segment_store::ContentMetadata::TraceHashIds { hash_ids, .. } =
            node.metadata
        {
            bytes += hash_ids.len() * 8;
        }
        *out.entry(node.kind_name().to_owned()).or_default() += bytes;
    }
    out
}

fn main() -> Result<()> {
    let path = env::args().nth(1).map(PathBuf::from).expect(
        "usage: weka_linear_bench <path-to-traces.jsonl> <iterations> [--root-limit N] \
         [--skip-static-digest] [--tstar-slice]",
    );

    // `iterations` is the real repeat count for each selected turn's
    // materialization loop. It is not ignored: the row reports the resulting
    // `total_materializations`.
    let iterations = env::args()
        .nth(2)
        .map(|value| value.parse::<u64>())
        .transpose()?
        .unwrap_or(1000);
    ensure!(iterations > 0, "iterations must be positive");

    let mut root_limit = None;
    let mut skip_static_digest = false;
    let mut tstar_slice = false;
    let mut options = env::args().skip(3);
    while let Some(option) = options.next() {
        match option.as_str() {
            "--root-limit" => {
                let limit = options
                    .next()
                    .ok_or_else(|| anyhow!("--root-limit needs a positive integer"))?
                    .parse::<usize>()?;
                ensure!(limit > 0, "--root-limit must be positive");
                root_limit = Some(limit);
            }
            "--skip-static-digest" => skip_static_digest = true,
            "--tstar-slice" => tstar_slice = true,
            _ => bail!("unknown WEKA linear benchmark option: {option}"),
        }
    }

    let source_head = env::var("AIPERF_BENCH_SOURCE_HEAD")?;
    ensure!(
        source_head.len() == 40 && source_head.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "AIPERF_BENCH_SOURCE_HEAD must be the verified full source SHA"
    );

    let label = path.display().to_string();
    let fixture_digest = digest(&path)?;
    println!(
        "{}",
        json!({
            "kind": "weka_bench_identity",
            "source_head_declared": source_head,
            "fixture": path,
            "fixture_blake3": fixture_digest,
            "executable_blake3": digest(&env::current_exe()?)?,
            "configuration": {
                "seed": DECLARED_SEED,
                "prompt_corpus": "coding",
                "benchmark_id": DECLARED_BENCHMARK_ID,
                "endpoint": ENDPOINT_ID,
                "primary_model": PRIMARY_MODEL,
                "root_limit": root_limit,
                "trajectory_slice": if tstar_slice { "tstar" } else { "none" },
                "iterations": iterations,
            },
            "selection_scope": if root_limit.is_some() { CAPPED_SCOPE } else { UNCAPPED_SCOPE },
            "static_prefix_digest_enabled": !skip_static_digest,
            "rayon_threads": rayon::current_num_threads(),
            "argv": env::args().collect::<Vec<_>>(),
            "engine": "linear",
            "prepared": true,
            "scope": "linear dataset load -> reconstruct -> compose -> prepare -> prepared dispatch; retained census taken after preparation and before dispatch",
        })
    );

    let started = Instant::now();

    let documents = read_documents(&path, &label)?;
    // Actual JSON documents parsed from the whole file, captured before the vector
    // is moved into the loader. This is the corpus size; `selection_stats.scanned`
    // below is NOT — see the note on the summary row.
    let documents_read = documents.len();
    let (traces, selection_stats) =
        load_weka_traces_from_documents(documents, &label, root_limit, None, None, None)
            .map_err(|error| anyhow!("loading WEKA traces from {label}: {error}"))?;
    ensure!(
        !traces.is_empty(),
        "WEKA corpus {label} produced no traces after selection"
    );
    // Selected trace count, captured before `traces` is borrowed by reconstruction.
    let selected_traces = traces.len();

    // Inline of the production path's `legacy_weka_corpus`: the coding corpus and
    // its derived child seed. Same public building blocks, same order.
    let tokenizer = load_local_tokenizer(Some("builtin"))
        .map_err(|error| anyhow!("loading builtin tokenizer: {error}"))?;
    let corpus: Arc<[u32]> = build_coding_corpus(tokenizer.as_ref(), DECLARED_SEED)
        .map_err(|error| anyhow!("building coding corpus: {error}"))?
        .into();
    let hash_base_seed =
        PythonRandomGenerator::derive_child_seed(DECLARED_SEED, DATASET_CODING_CONTENT_CORPUS);

    let cfg = WekaConfig::default();
    let reconstruct_options = MainReconstructOptions::default();
    let results = convert_traces_parallel(
        &traces,
        &HashMap::new(),
        &cfg,
        &reconstruct_options,
        |trace_id: &str, block_size: i64| {
            let decoder = tokenizer.clone();
            CorpusTokenSynth::new(
                corpus.clone(),
                block_size,
                hash_base_seed,
                trace_id,
                move |tokens: &[u32]| {
                    decoder.decode(tokens).unwrap_or_else(|_| {
                        DECODE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        String::new()
                    })
                },
            )
        },
    );
    // Reconstruction fails closed rather than measuring a partial corpus: a
    // truncated trace, or a result/trace count mismatch, aborts the run. This is
    // deliberately narrower than tokenization, whose tolerated failures are counted
    // instead (see `decode_fallbacks` / `token_count_fallbacks`).
    ensure!(
        results.len() == traces.len(),
        "trajectory WEKA reconstruction returned {} results for {} traces",
        results.len(),
        traces.len()
    );
    let mut conversations = Vec::new();
    for ((trace_id, _), result) in traces.iter().zip(results) {
        match result {
            Ok(reconstructed) => conversations.extend(reconstructed),
            Err(error) => {
                return Err(anyhow!(
                    "trajectory WEKA reconstruction failed for trace {trace_id}: {error}"
                ));
            }
        }
    }
    ensure!(
        !conversations.is_empty(),
        "trajectory WEKA reconstruction produced no conversations for {label}"
    );

    // `--tstar-slice` mirrors the agentic-replay parent path's initial
    // snapshot through ORIGINAL-CURSOR selection: the borrowed, metadata-only
    // selector draws one lane per sampling-pool tree and records each live
    // member's original next-turn cursor. Nothing is sliced or copied — the
    // full canonical corpus compiles below either way, and the cursor only
    // gates which turns this harness materializes.
    let tstar_cursors: std::collections::BTreeMap<String, usize> = if tstar_slice {
        // The selector's pool is the root trees, falling back to the whole
        // corpus when no roots exist; mirror that exactly for the lane count.
        let roots = conversations
            .iter()
            .filter(|conversation| conversation.parent_conversation_id.is_none())
            .count();
        let pool = if roots == 0 {
            conversations.len()
        } else {
            roots
        };
        let lanes = select_trajectory_lanes(
            &conversations,
            &TrajectoryLaneOptions {
                concurrency: pool,
                base_seed: DECLARED_SEED,
                start_min_ratio: 0.0,
                start_max_ratio: 1.0,
                allow_dataset_wrap: false,
                cache_bust_enabled: true,
                expected_num_sessions: None,
                full_pass: false,
                total_expected_requests: None,
                expected_duration_sec: None,
            },
        )
        .map_err(|error| anyhow!(error))?;
        ensure!(
            !lanes.lanes.is_empty(),
            "trajectory WEKA replay produced no profiling turns at t*"
        );
        // Each live member occurrence contributes its original cursor; a
        // template occurring in several snapshots keeps the earliest
        // outstanding position.
        let mut cursors = std::collections::BTreeMap::new();
        for lane in &lanes.lanes {
            for member in &lane.members {
                cursors
                    .entry(member.template_id.clone())
                    .and_modify(|cursor: &mut usize| {
                        *cursor = (*cursor).min(member.next_turn_index);
                    })
                    .or_insert(member.next_turn_index);
            }
        }
        cursors
    } else {
        std::collections::BTreeMap::new()
    };

    let count_tokens = |text: &str| {
        tokenizer.as_ref().count(text).unwrap_or_else(|_| {
            TOKEN_COUNT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            0
        })
    };
    let mut dataset: Dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        &conversations,
        true,
        true,
        CacheBustTarget::FirstTurnPrefix,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&count_tokens),
    )?;
    // Selection cursors and source programs do not borrow reconstructed bodies.
    drop(conversations);
    let compose_elapsed = started.elapsed();

    let fixture_digest_after = digest(&path)?;
    ensure!(
        fixture_digest == fixture_digest_after,
        "WEKA fixture changed during composition and preparation"
    );
    println!(
        "{}",
        json!({
            "kind": "weka_fixture_stability",
            "blake3_before_and_after_compile": fixture_digest_after,
            "stable": true,
            "scope": "before/after byte identity; not an atomic input snapshot",
        })
    );

    // ---- Preparation: the prepared path the resident-memory measurement needs.
    // `lower_programs` resolves the endpoint bindings and performs the shape
    // lowering internally.
    let endpoint = EndpointRegistry::builtin()?
        .prepare(&EndpointId::new(ENDPOINT_ID)?, RawEndpointConfig::default())?;
    let endpoint: &dyn PreparedEndpoint = endpoint.as_ref();
    let prepare_started = Instant::now();
    dataset.lower_programs(endpoint, PRIMARY_MODEL)?;
    let prepare_elapsed = prepare_started.elapsed();

    // Linear-honest counts. These are NOT graph counts: `traces` is composed
    // conversations, `nodes` is total authored turns, and `segments` is the count
    // of turns carrying an interned message-array body. `count_scope` names each
    // one so they can never be mistaken for, or compared against, graph counts.
    let conversation_count = dataset.conversations().len();
    let interned_turn_bodies: usize = dataset
        .conversations()
        .iter()
        .flat_map(|conversation| conversation.turns.iter())
        .filter(|turn| turn.message_program.is_some())
        .count();
    println!(
        "{}",
        json!({
            "kind": "weka_compile_summary",
            "traces": conversation_count,
            "nodes": dataset.metadata().total_turn_count,
            "segments": interned_turn_bodies,
            "elapsed_seconds": compose_elapsed.as_secs_f64(),
            "prepare_elapsed_seconds": prepare_elapsed.as_secs_f64(),
            "rayon_threads": rayon::current_num_threads(),
            "count_scope": "linear: traces = composed conversations; nodes = total authored turns; segments = turns carrying an interned message-array body; never comparable to graph counts",
            // Full-corpus evidence, stated rather than inferred — and the two
            // counts are NOT interchangeable.
            //
            // `documents_read` is the number of JSON documents parsed from the
            // whole file. That is the corpus size, and it is the same whether or
            // not a cap was applied, because the cap is a post-load selection
            // break and never limits the read.
            //
            // `selection_stats` describes the lazy selection pass, not the read.
            // `scanned` counts candidates the pass EXAMINED, and the pass stops
            // as soon as the cap is filled — so under `--root-limit 1` it is 1,
            // NOT the corpus size. `loaded` is the number of candidates KEPT,
            // which equals `selected_traces`. For an uncapped run the pass never
            // breaks, so `scanned == eligible == loaded == selected_traces` and
            // `rejected_by_maxctx` is 0 (this harness passes no max context
            // length). Never read `scanned` as the document count.
            "uncapped": root_limit.is_none(),
            "root_limit": root_limit,
            "documents_read": documents_read,
            "selected_traces": selected_traces,
            "conversations": conversation_count,
            "selection_stats": {
                "scanned": selection_stats.scanned,
                "rejected_by_maxctx": selection_stats.rejected_by_maxctx,
                "eligible": selection_stats.eligible,
                "loaded": selection_stats.loaded,
                "largest_observed": selection_stats.largest_observed,
                "smallest_observed": selection_stats.smallest_observed,
                "scope": "lazy filter-then-cap pass: scanned = candidates EXAMINED (stops at the cap, so it is 1 under --root-limit 1, not the corpus size); loaded = candidates KEPT == selected_traces; uncapped => scanned == eligible == loaded and rejected_by_maxctx == 0",
            },
            // Counted, not concealed: these mirror the production legacy-WEKA
            // path's tolerance, so a non-zero value is a real divergence signal
            // rather than a silent substitution.
            "decode_fallbacks": DECODE_FALLBACKS.load(Ordering::Relaxed),
            "token_count_fallbacks": TOKEN_COUNT_FALLBACKS.load(Ordering::Relaxed),
        })
    );

    // ---- Stage 1 census: prepared resident memory, BEFORE any dispatch, so
    // dispatch's own diagnostic overhead cannot contaminate it. Residency is read
    // FIRST, before the role-free walk and the raw census below allocate their
    // diagnostic maps — the same ordering the baseline adapter uses.
    let status = proc_fields("/proc/self/status", &["VmRSS", "VmHWM"]);
    let smaps = proc_fields(
        "/proc/self/smaps_rollup",
        &[
            "Rss",
            "Pss",
            "Pss_Anon",
            "Pss_File",
            "Pss_Shmem",
            "Private_Clean",
            "Private_Dirty",
        ],
    );

    // ---- Role-free by-kind payload bytes, the arm the baseline adapter reports.
    // See `rolefree_bytes_by_kind` for the formula and its rationale.
    let rolefree_by_kind = rolefree_bytes_by_kind(dataset.segments().as_ref());

    println!(
        "{}",
        json!({
            "kind": "weka_retained_memory",
            "process_status_kib": status,
            "process_smaps_rollup_kib": smaps,
            "process_scope": "example process only; not CLI parent/worker tree",
            "sampled_peak_pss": null,
            "retained": dataset.memory_footprint(),
            // Store-resident payload bytes by kind, from the public
            // `SegmentStore::census()`. Keys are the ACTUAL `ContentKind::kind_name`
            // spellings — "text-only", "token-ids", "trace-hash-ids" — NOT the Rust
            // struct field names, so they align with the baseline adapter's
            // `Payload::kind_name()` keys. `census()` returns `None` for an
            // uninstrumented store; that is emitted as null, never imputed.
            //
            // NOTE: this raw census counts `node.role()` bytes. The baseline adapter's
            // formula does not, so this arm is NOT the comparable one — see
            // `store_resident_rolefree_bytes_by_kind` below. The raw census is
            // preserved rather than replaced.
            "store_resident_bytes_by_kind": dataset.segments().census().map(|census| {
                json!({
                    "struct_bytes": census.struct_bytes,
                    "message": {"count": census.message.count, "bytes": census.message.bytes},
                    "text-only": {"count": census.text.count, "bytes": census.text.bytes},
                    "raw": {"count": census.raw.count, "bytes": census.raw.bytes},
                    "token-ids": {"count": census.token_ids.count, "bytes": census.token_ids.bytes},
                    "media": {"count": census.media.count, "bytes": census.media.bytes},
                    "trace-hash-ids": {"count": census.trace_hash_ids.count, "bytes": census.trace_hash_ids.bytes},
                })
            }),
            "store_resident_census_scope": "RAW census: logical payload bytes PLUS role bytes plus typed IDs, by kind, from SegmentStore::census(). Not comparable with the baseline adapter (whose formula omits roles); use store_resident_rolefree_bytes_by_kind for the paired comparison. struct_bytes has no baseline counterpart. Excludes shared chunk capacity and allocator overhead.",
            // Role-free, formula-identical to the baseline adapter's `payload_bytes`:
            // `node.bytes + token_ids * 4 (+ hash_ids * 8)`, WITHOUT the role
            // contribution the raw census adds. This is the comparable arm.
            "store_resident_rolefree_bytes_by_kind": rolefree_by_kind,
            "store_resident_rolefree_scope": "role-free payload bytes by kind, computed via the public SegmentStore::handles() + node() + NodeView surface with the same formula the baseline adapter uses. This is the paired-comparison arm; keys are ContentKind::kind_name spellings.",
            "measurement_stage": "prepared_resident",
            "retained_scope": "linear dataset visitor lower bound taken after Dataset::lower_programs and before any dispatch; excludes allocator overhead and opaque backing slack",
        })
    );

    // ---- Stage 2: real prepared dispatch over representative turns.
    let dataset = Arc::new(dataset);
    let mut hasher = blake3::Hasher::new();
    hasher.update(LINEAR_DIGEST_SCHEME.as_bytes());
    hasher.update(&[0]);
    let mut total_materializations: u64 = 0;
    let mut turns_selected: u64 = 0;
    let mut conversations_walked: u64 = 0;

    for conversation in dataset.conversations() {
        let turn_count = conversation.turns.len();
        if turn_count == 0 {
            continue;
        }
        // t* mode walks sampler-selected members only, each from its ORIGINAL
        // cursor onward: the pre-cursor prefix still accumulates as session
        // context (nothing is sliced), while materialization selection starts
        // at the cursor. Full mode walks every turn of every conversation.
        let start = match tstar_cursors.get(conversation.session_id.as_str()) {
            Some(cursor) => *cursor,
            None if tstar_slice => continue,
            None => 0,
        };
        let selected: Vec<usize> = if start > 0 {
            selected_turn_indexes(turn_count.saturating_sub(start))
                .into_iter()
                .map(|index| start + index)
                .collect()
        } else {
            selected_turn_indexes(turn_count)
        };
        let conversation_id = conversation.session_id.clone();
        let mut session = ConversationSession::new(dataset.clone(), conversation_id.clone())?;
        // Bind the compiled cache-bust layout's scalar slot zero BEFORE any
        // materialization, exactly as runtime realization binds it per
        // realized session; the compiled program carries no baked marker.
        session.bind_session_value(
            aiperf_workloads::dataset::program_bindings::session_value_key(0)?,
            Bytes::from_static(DECLARED_MARKER_VALUE),
        )?;
        conversations_walked += 1;

        for index in 0..turn_count {
            session.advance_to(index)?;
            if selected.contains(&index) {
                let wire = materialize_once(&session, endpoint)?;
                let body_bytes = wire.len();
                let body_digest = blake3::hash(&wire).to_hex().to_string();

                // Length-prefix the conversation id so the framing is
                // unambiguous: without it, two ids whose concatenation is
                // identical could produce the same stream. This is why the
                // scheme is versioned `v2`.
                let id_bytes = conversation_id.as_str().as_bytes();
                hasher.update(&(id_bytes.len() as u64).to_le_bytes());
                hasher.update(id_bytes);
                hasher.update(&(index as u64).to_le_bytes());
                hasher.update(&(body_bytes as u64).to_le_bytes());
                hasher.update(&wire);

                let cpu_start = thread_cpu_ns()?;
                let start = Instant::now();
                CALLS.with(|calls| calls.set(0));
                BYTES.with(|bytes| bytes.set(0));
                COUNTING.with(|flag| flag.set(true));
                let measured = (|| -> Result<()> {
                    for _ in 0..iterations {
                        black_box(materialize_once(&session, endpoint)?);
                    }
                    Ok(())
                })();
                COUNTING.with(|flag| flag.set(false));
                let elapsed = start.elapsed();
                let cpu_ns = thread_cpu_ns()? - cpu_start;
                measured?;
                total_materializations += iterations;
                turns_selected += 1;

                println!(
                    "{}",
                    json!({
                        "kind": "weka_program_materialization",
                        "trace": conversation_id,
                        "node": index,
                        "sorted_node_index": index,
                        "program_prefix_depth": index,
                        "mode": "prepared_wire",
                        "iterations": iterations,
                        "body_bytes": body_bytes,
                        "body_digest": body_digest,
                        "cpu_ns_per_request": cpu_ns as f64 / iterations as f64,
                        "wall_ns_per_request": elapsed.as_nanos() as f64 / iterations as f64,
                        "allocation_calls_per_request": CALLS.with(Cell::get) as f64 / iterations as f64,
                        "gross_requested_bytes_per_request": BYTES.with(Cell::get) as f64 / iterations as f64,
                        "measurement_stage": "dispatch",
                        "engine": "linear",
                        "scope": "ConversationSession::materialize_prepared -> RequestBody::to_wire at a representative turn; the delta chain includes deterministic captured replies from earlier turns; no HTTP/socket/scheduler",
                    })
                );
            }
            if session.should_capture_response() {
                let value = json!({"role": "assistant", "content": CAPTURED_REPLY});
                session.capture_response(
                    EndpointTurn {
                        raw_messages: Some(vec![value.clone()]),
                        lowered: Some(smallvec::smallvec![Bytes::from(serde_json::to_vec(
                            &value
                        )?)]),
                        ..EndpointTurn::default()
                    },
                    CAPTURED_REPLY_TOKENS,
                    Some(0),
                )?;
            }
        }
    }

    ensure!(
        turns_selected > 0,
        "no representative turns were materialized; the corpus produced no dispatchable turns"
    );

    println!(
        "{}",
        json!({
            "kind": "weka_dispatch_census",
            "conversations_walked": conversations_walked,
            "turns_selected": turns_selected,
            "iterations_per_turn": iterations,
            "total_materializations": total_materializations,
            "measurement_stage": "dispatch",
            "scope": "cost is iterations x selected turns x conversations; pass a smaller --iterations for a full-corpus walk",
        })
    );

    if skip_static_digest {
        println!(
            "{}",
            json!({
                "kind": "weka_static_content_digest",
                "digest": null,
                "reason": "explicit full-corpus measurement skip; no static-prefix equivalence claim",
            })
        );
    } else {
        let digest = hasher.finalize();
        println!("content_digest_scheme={LINEAR_DIGEST_SCHEME}");
        println!("content_digest={}", digest.to_hex());
        println!(
            "{}",
            json!({
                "kind": "weka_static_content_digest",
                "digest": digest.to_hex().to_string(),
                "scheme": LINEAR_DIGEST_SCHEME,
                "covers": "every materialized (conversation, turn) prepared wire, length-delimited, in walk order",
                "scope": "linear-arm content check over exact prepared wire bytes; NOT wire parity and not comparable with the graph harness's weka-static-seg-views-v2 scheme",
            })
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn thread_cpu_ns() -> Result<u64> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // CLOCK_THREAD_CPUTIME_ID excludes descheduling and unrelated rayon workers.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64)
}

#[cfg(not(target_os = "linux"))]
fn thread_cpu_ns() -> Result<u64> {
    bail!("WEKA linear CPU probe requires Linux CLOCK_THREAD_CPUTIME_ID")
}

/// Cross-formula fixtures.
///
/// These exercise the **real** measurement path — [`rolefree_bytes_by_kind`], the
/// same function `main` calls — not a re-typed copy of the formula. They pin the
/// candidate's role-free arm against the numbers the baseline adapter asserts
/// for the same two nodes, so a formula drift on either side fails here instead of
/// silently comparing different quantities.
///
/// Run with `cargo test --release -p aiperf-engine --example runtime_weka_linear_bench`.
#[cfg(test)]
mod cross_formula_fixtures {
    use super::rolefree_bytes_by_kind;
    use aiperf_core::segment_store::SegmentStore;
    use aiperf_core::segment_store::layered::LayeredSegmentBuilder;

    /// Text node: role `"user"` is exactly 4 bytes; the payload is `B` bytes.
    /// Role-free must equal `B`; the raw census must exceed it by exactly 4.
    #[test]
    fn text_fixture_role_free_excludes_the_four_byte_role() {
        const B: usize = 11;
        let mut builder = LayeredSegmentBuilder::new();
        builder
            .intern_text("user", &vec![b'x'; B], 7)
            .expect("intern text");
        let store = builder.freeze().expect("freeze");

        let rolefree = rolefree_bytes_by_kind(&store);
        assert_eq!(
            rolefree.get("text-only"),
            Some(&B),
            "role-free text bytes must be exactly the payload length"
        );

        let raw = store.census().expect("census");
        assert_eq!(raw.text.count, 1);
        assert_eq!(
            raw.text.bytes - rolefree["text-only"],
            4,
            "raw census minus role-free must be exactly the 4-byte role"
        );
    }

    /// Message node: role `"assistant"` is exactly 9 bytes; the wire is `W` bytes
    /// and there are `N` token ids. Role-free must equal `W + 4N`; the raw census
    /// must exceed it by exactly 9.
    #[test]
    fn message_fixture_role_free_excludes_the_nine_byte_role_and_keeps_token_ids() {
        const W: usize = 13;
        const N: usize = 3;
        let ids: Vec<u32> = (0..N as u32).collect();
        let mut builder = LayeredSegmentBuilder::new();
        builder
            .intern_message("assistant", &vec![b'x'; W], &ids)
            .expect("intern message");
        let store = builder.freeze().expect("freeze");

        let rolefree = rolefree_bytes_by_kind(&store);
        assert_eq!(
            rolefree.get("message"),
            Some(&(W + 4 * N)),
            "role-free message bytes must be wire length plus 4 bytes per token id"
        );

        let raw = store.census().expect("census");
        assert_eq!(raw.message.count, 1);
        assert_eq!(
            raw.message.bytes - rolefree["message"],
            9,
            "raw census minus role-free must be exactly the 9-byte role"
        );
    }

    /// The kind keys are the actual `ContentKind::kind_name` spellings — hyphens,
    /// not the Rust struct field names.
    #[test]
    fn kind_keys_are_the_actual_kind_name_spellings() {
        let mut builder = LayeredSegmentBuilder::new();
        builder
            .intern_text("user", &vec![b'x'; 4], 1)
            .expect("intern text");
        builder
            .intern_message("assistant", &vec![b'y'; 4], &[1u32])
            .expect("intern message");
        builder.intern_raw(&vec![b'z'; 4]).expect("intern raw");
        let store = builder.freeze().expect("freeze");

        let keys: Vec<String> = rolefree_bytes_by_kind(&store).into_keys().collect();
        for key in &keys {
            assert!(
                [
                    "message",
                    "text-only",
                    "raw",
                    "token-ids",
                    "media",
                    "trace-hash-ids"
                ]
                .contains(&key.as_str()),
                "unexpected kind key {key:?}: must be an actual ContentKind::kind_name spelling"
            );
        }
        assert!(keys.contains(&"text-only".to_owned()), "got {keys:?}");
        assert!(keys.contains(&"message".to_owned()), "got {keys:?}");
    }
}
