// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-format whole-load receipts for every built-in graph input format.
//!
//! `cargo bench -p aiperf-workloads --bench input_graph_formats_whole_load -- \
//!   --format <name> --samples <n> --workdir <dir>`
//!
//! One invocation measures exactly one format, so a fresh process owns the
//! page cache, the allocator and the recorder's `load_index` for that format.
//! The harness driver runs this binary once per format and folds the samples.
//!
//! # Measured region
//!
//! The region is the production entry point
//! [`load_execution_graph_input`], bracketed with `Instant` on both sides. That
//! call selects the format adapter, decodes the authored source, reads and
//! parses the corpus, lowers it to executable graph programs, and validates the
//! lowered bundle. Nothing about execution (transports, request loop, metrics)
//! is inside the interval.
//!
//! # Phase split
//!
//! A [`DatasetLoadTimingRecorder`] is handed to the same call, so the product
//! instrument records [`GRAPH_INPUT_LOAD_PHASE`] around the adapter's whole
//! decode/prepare/lower pass. The split this receipt can actually make is:
//!
//! - `graph_input_load` — the adapter span, from the product instrument.
//! - `unattributed` — whole-load wall minus that span: resolver selection,
//!   discriminator decode, and the post-adapter `validate_lowered_bundle`
//!   pass.
//!
//! A format whose adapter overrides the timed method with its own sub-phases
//! reports them in `phase_names`; a format with none reports only the envelope.
//! No split is invented: when the recorder collected nothing, `load_ns` is
//! absent rather than zero.
//!
//! # I/O bound
//!
//! `corpus_read_ns` is a separate, explicitly labelled instrument: a plain
//! `std::fs::read` of the same corpus file, median over several reads, measured
//! outside the load. It is a warm-page-cache lower bound on the corpus's I/O
//! cost, and it is what makes the I/O-vs-CPU classification checkable rather
//! than asserted.
//!
//! # Identity
//!
//! `corpus_sha256` digests the exact corpus bytes on disk. `checksum` folds the
//! loaded graph content. A receipt whose corpus digest or graph checksum moves
//! between samples is not measuring one corpus. For `generated_agent`, setting
//! `AIPERF_GENAGENT_BENCH_PROFILE` selects a UTF-8, non-symlink regular profile
//! of at most 1 MiB; an unreadable override is an error, never synthetic input.
//! `corpus_source` records that original absolute path (or `kind: synthetic`),
//! separately from `corpus_path`, which names the workdir copy.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/generated_profile.rs"]
mod generated_profile;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::dataset_timing::DatasetLoadTimingRecorder;
use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;
use aiperf_workloads::input::graph_input::GRAPH_INPUT_LOAD_PHASE;
use aiperf_workloads::input::graph_input::GraphInputContext;
use aiperf_workloads::input::graph_input::GraphInputExecutionPolicy;
use aiperf_workloads::input::graph_input::load_execution_graph_input;
use serde_json::json;
use serde_json::value::RawValue;
use sha2::Digest as _;
use sha2::Sha256;

/// Target node count for every format, so the numbers are comparable.
const TARGET_NODES: usize = 2000;

/// The nine built-in graph input formats, in the authored inventory order.
const FORMATS: [&str; 9] = [
    "dag_jsonl",
    "conditional_graph",
    "weka_trace",
    "dynamo_trace",
    "aiperf_trace",
    "tracelab",
    "agent_recording",
    "otel_genai",
    "generated_agent",
];

fn main() {
    let mut format: Option<String> = None;
    let mut samples = 7_usize;
    let mut workdir: Option<PathBuf> = None;
    let mut arguments = std::env::args().skip(1).peekable();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--bench" => {}
            "--format" => {
                format = Some(
                    arguments
                        .next()
                        .expect("--format must name one of the built-in graph formats"),
                );
            }
            "--samples" => {
                samples = arguments
                    .next()
                    .expect("--samples must name a positive integer")
                    .parse()
                    .expect("--samples must be a positive integer");
            }
            "--workdir" => {
                workdir = Some(
                    arguments
                        .next()
                        .map(PathBuf::from)
                        .expect("--workdir must name a directory"),
                );
            }
            other => panic!("unknown calibration argument {other:?}"),
        }
    }
    let format = format.expect("--format is required");
    assert!(
        FORMATS.contains(&format.as_str()),
        "unknown graph format {format:?}; built-in formats are {FORMATS:?}"
    );
    let workdir = workdir.expect("--workdir is required");
    std::fs::create_dir_all(&workdir).expect("create the corpus work directory");

    match run(&format, &workdir, samples) {
        Ok(receipt) => println!("{receipt}"),
        Err(error) => {
            // A format that cannot be loaded is a NO RESULT with its reason,
            // never a fabricated number.
            println!(
                "{}",
                json!({
                    "format": format,
                    "error": format!("{error:#}"),
                })
            );
        }
    }
}

/// Build the corpus, then measure `samples` whole loads plus one cold load.
fn run(format: &str, workdir: &Path, samples: usize) -> anyhow::Result<serde_json::Value> {
    let corpus = build_corpus(format, workdir)?;
    let authored = authored_input(format, &corpus.path)?;
    let raw = RawValue::from_string(authored).expect("authored input is valid JSON");

    let tokenizer = TiktokenTokenizer::builtin();
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("benchmark runtime");

    // The corpus read is measured outside the load, before the page cache is
    // warmed by any load, and again after: the first read is the I/O floor the
    // load would pay on a cold cache, the later ones the warm-cache floor.
    let cold_read_ns = time_read(&corpus.path)?;

    // One cold load: the first load in this process, so the corpus is read
    // through whatever page-cache state the process inherited.
    let cold = measure(&runtime, &resolver, &raw, &tokenizer, format)?;

    // One discarded warmup, then the measured samples. The warmup is not a
    // sample: it exists so the measured loads all run on a warmed cache and a
    // warmed allocator.
    let warmup = measure(&runtime, &resolver, &raw, &tokenizer, format)?;
    assert_eq!(
        warmup.checksum, cold.checksum,
        "the warmup load must produce the same graph as the cold load"
    );

    let mut measured = Vec::with_capacity(samples);
    for _ in 0..samples {
        measured.push(measure(&runtime, &resolver, &raw, &tokenizer, format)?);
    }
    let warm_read_ns = time_read(&corpus.path)?;

    let checksums: std::collections::BTreeSet<&str> = measured
        .iter()
        .map(|sample| sample.checksum.as_str())
        .collect();
    assert_eq!(
        checksums.len(),
        1,
        "every measured sample must load byte-identical graph content, got {checksums:?}"
    );
    let nodes: std::collections::BTreeSet<u64> =
        measured.iter().map(|sample| sample.nodes).collect();
    assert_eq!(
        nodes.len(),
        1,
        "every sample must lower the same node count"
    );

    Ok(json!({
        "format": format,
        "nodes": measured[0].nodes,
        "roots": measured[0].roots,
        "target_nodes": TARGET_NODES,
        "corpus_path": corpus.path.display().to_string(),
        "corpus_source": corpus.source,
        "corpus_bytes": corpus.bytes,
        "corpus_sha256": corpus.sha256,
        "corpus_cold_read_ns": cold_read_ns,
        "corpus_warm_read_ns": warm_read_ns,
        "phase_names": measured[0].phase_names,
        "timing_collected": measured[0].timing_collected,
        "cold": cold.to_json(),
        "samples": measured.iter().map(Sample::to_json).collect::<Vec<_>>(),
        "checksum": measured[0].checksum,
    }))
}

/// One whole load through the production entry point.
struct Sample {
    wall_ns: u64,
    load_ns: Option<u64>,
    total_ns: u64,
    phase_names: Vec<String>,
    timing_collected: bool,
    nodes: u64,
    roots: u64,
    checksum: String,
}

impl Sample {
    fn to_json(&self) -> serde_json::Value {
        json!({
            "wall_ns": self.wall_ns,
            "load_ns": self.load_ns,
            "total_ns": self.total_ns,
            "unattributed_ns": self.load_ns.map(|load| self.wall_ns.saturating_sub(load)),
        })
    }
}

fn measure(
    runtime: &tokio::runtime::Runtime,
    resolver: &BuiltinRunnerGraphInputAdapterResolver,
    raw: &RawValue,
    tokenizer: &TiktokenTokenizer,
    format: &str,
) -> anyhow::Result<Sample> {
    // The recorder is created outside the Instant bracket: it reads its own
    // origin and snapshots the cache environment, which is not load work. The
    // context carries the same recorder, so the adapter also reports the
    // authored source it reads.
    let recorder = DatasetLoadTimingRecorder::real();
    let context = GraphInputContext {
        tokenizer,
        run_random_seed: Some(42),
        load_timing: Some(&recorder),
    };
    let start = Instant::now();
    let prepared = runtime.block_on(load_execution_graph_input(
        resolver,
        raw,
        &context,
        "chat",
        GraphInputExecutionPolicy::default(),
        Some(&recorder),
    ))?;
    let wall_ns = u64::try_from(start.elapsed().as_nanos()).expect("the load fits in u64 ns");
    let timings = recorder.finish();
    assert_eq!(
        prepared.bundle.metadata.format, format,
        "the selected adapter must report the requested format"
    );
    let load_ns = timings
        .timing_collected
        .then(|| timings.phase_total_ns(GRAPH_INPUT_LOAD_PHASE));
    Ok(Sample {
        wall_ns,
        load_ns,
        total_ns: timings.total_ns,
        phase_names: timings
            .phase_names()
            .into_iter()
            .map(str::to_owned)
            .collect(),
        timing_collected: timings.timing_collected,
        nodes: prepared.bundle.metadata.node_count as u64,
        roots: prepared.bundle.metadata.root_count as u64,
        checksum: format!("{:016x}", checksum(&prepared.bundle)),
    })
}

/// A corpus on disk plus the identity of its exact bytes.
struct Corpus {
    path: PathBuf,
    source: serde_json::Value,
    bytes: usize,
    sha256: String,
}

/// Median of `reps` plain reads of the corpus file, in nanoseconds.
fn time_read(path: &Path) -> anyhow::Result<u64> {
    let mut readings = Vec::with_capacity(5);
    for _ in 0..5 {
        let start = Instant::now();
        let bytes = std::fs::read(path)?;
        readings.push(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        std::hint::black_box(bytes.len());
    }
    readings.sort_unstable();
    Ok(readings[readings.len() / 2])
}

/// The authored dataset object `load_execution_graph_input` consumes.
fn authored_input(format: &str, path: &Path) -> anyhow::Result<String> {
    let path = path.display().to_string();
    let value = match format {
        // `generated_agent` runs require the execution nonce the native parent
        // mints; a fixed nonce keeps the corpus identity stable across samples.
        "generated_agent" => json!({
            "type": "file",
            "format": format,
            "path": path,
            "sampling": "sequential",
            "options": {"execution_nonce": "0b9a3c1e-7f52-4d2a-9e61-5c8f0a4b7d13"},
        }),
        _ => json!({
            "type": "file",
            "format": format,
            "path": path,
            "sampling": "sequential",
        }),
    };
    Ok(serde_json::to_string(&value)?)
}

/// Generate the format's representative corpus and digest its bytes.
fn build_corpus(format: &str, workdir: &Path) -> anyhow::Result<Corpus> {
    let mut source = json!({"kind": "synthetic"});
    let (name, text) = match format {
        "dag_jsonl" => ("corpus.jsonl", dag_jsonl_corpus()),
        "conditional_graph" => ("corpus.yaml", conditional_graph_corpus()),
        "weka_trace" => ("corpus.jsonl", weka_trace_corpus()),
        "dynamo_trace" => ("corpus.jsonl", dynamo_trace_corpus()),
        "aiperf_trace" => ("corpus.jsonl", aiperf_trace_corpus()),
        "tracelab" => ("corpus.jsonl", tracelab_corpus()),
        "agent_recording" => ("corpus.json", agent_recording_corpus()),
        "otel_genai" => ("corpus.json", otel_genai_corpus()),
        // `AIPERF_GENAGENT_BENCH_PROFILE` substitutes a real vendored profile
        // for the synthetic 2000-tree fixture, so the same instrument can also
        // report the production shape (few trees, many requests each).
        "generated_agent" => {
            let requested = std::env::var_os("AIPERF_GENAGENT_BENCH_PROFILE").map(PathBuf::from);
            let profile =
                generated_profile::load_profile(requested.as_deref(), generated_agent_corpus)?;
            source = profile.source;
            ("profile.toml", profile.text)
        }
        other => anyhow::bail!("no corpus generator for graph format {other:?}"),
    };
    let path = workdir.join(name);
    std::fs::write(&path, text.as_bytes())?;
    let bytes = std::fs::read(&path)?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    Ok(Corpus {
        path,
        source,
        bytes: bytes.len(),
        sha256,
    })
}

/// A prompt body every authored format shares, so the tokenized content is not
/// what differentiates the formats.
const PROMPT: &str = "Summarize the failing test, name the function it exercises, and state the \
single smallest edit that would make it pass without changing unrelated behavior.";

/// `dag_jsonl`: one conversation per root, one turn per conversation.
fn dag_jsonl_corpus() -> String {
    let mut out = String::with_capacity(TARGET_NODES * 160);
    for index in 0..TARGET_NODES {
        let row = json!({
            "session_id": format!("dag-{index:05}"),
            "turns": [{
                "messages": [{"role": "user", "content": PROMPT}],
            }],
        });
        out.push_str(&row.to_string());
        out.push('\n');
    }
    out
}

/// `conditional_graph`: one authored graph with a single LLM node, pinned by
/// one trace per root.
fn conditional_graph_corpus() -> String {
    let mut out = String::with_capacity(TARGET_NODES * 48);
    out.push_str("graph:\n  state:\n");
    out.push_str("    messages: {type: messages, reducer: add_messages}\n");
    out.push_str("    out: {type: text, reducer: overwrite}\n");
    out.push_str("  nodes:\n");
    out.push_str("    n0:\n      node_type: llm\n      prompt:\n");
    let _ = writeln!(out, "        - {{role: user, content: \"{PROMPT}\"}}");
    out.push_str("      output: out\n");
    out.push_str("  edges:\n");
    out.push_str("    - {source: START, target: n0}\n");
    out.push_str("    - {source: n0, target: END}\n");
    out.push_str("traces:\n");
    for index in 0..TARGET_NODES {
        let _ = writeln!(out, "  - id: trace-{index:05}");
    }
    out
}

/// `weka_trace`: one trace per root, one leaf request per trace.
fn weka_trace_corpus() -> String {
    let mut out = String::with_capacity(TARGET_NODES * 220);
    for trace in 0..TARGET_NODES {
        if trace > 0 {
            out.push('\n');
        }
        let _ = write!(
            out,
            "{{\"id\":\"weka-trace-{trace:05}\",\"models\":[\"bench-model\"],\
             \"block_size\":16,\"hash_id_scope\":\"local\",\"tool_tokens\":0,\
             \"system_tokens\":16,\"requests\":[{{\"t\":0.000,\"type\":\"n\",\
             \"model\":\"bench-model\",\"in\":32,\"out\":320,\"hash_ids\":["
        );
        // Wide cache-block ids, above `u64::MAX` as a real capture publishes
        // them.
        for block in 0..2_u128 {
            if block > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{}",
                20_000_000_000_000_000_000_u128 + (trace as u128 * 100_000 + block) * 7_919
            );
        }
        out.push_str("],\"api_time\":0.412}]}");
    }
    out
}

/// `dynamo_trace`: one `request_end` record per root session.
fn dynamo_trace_corpus() -> String {
    let mut out = String::with_capacity(TARGET_NODES * 420);
    for index in 0..TARGET_NODES {
        let session = format!("dynamo-{index:05}");
        let start_ms = 1_700_000_000_000_i64 + index as i64 * 1_000;
        let record = json!({
            "schema": "dynamo.request.trace.v1",
            "event_type": "request_end",
            "event_time_unix_ms": start_ms + 900,
            "event_source": "dynamo",
            "agent_context": {
                "session_id": session,
                "trajectory_id": session,
            },
            "request": {
                "request_id": format!("{session}/turn-0"),
                "model": "bench-model",
                "input_tokens": 32_i64,
                "output_tokens": 8_i64,
                "cached_tokens": 0_i64,
                "request_received_ms": start_ms,
                "total_time_ms": 900.0,
                "ttft_ms": 42.5,
                "avg_itl_ms": 6.75,
                "kv_hit_rate": 0.0,
                "replay": {
                    "trace_block_size": 16_u64,
                    "input_length": 32_i64,
                    "input_sequence_hashes": [
                        9_000_000_000_000_000_000_u64 + index as u64,
                        9_000_000_000_000_000_001_u64 + index as u64,
                    ],
                },
            },
        });
        out.push_str(&record.to_string());
        out.push('\n');
    }
    out
}

/// `aiperf_trace`: one session per root, one inference call per session.
fn aiperf_trace_corpus() -> String {
    let mut out = String::with_capacity(TARGET_NODES * 420);
    for index in 0..TARGET_NODES {
        let session_id = 10_007_u64 + index as u64;
        let session = json!({
            "schema": "aiperf.trace.v1",
            "session_id": session_id,
            "block_size": 16_u64,
            "hash_id_salt": session_id,
            "time_anchor_ms": 1_760_000_000_000_u64,
            "segments": [
                {
                    "role": "system",
                    "kind": ["system"],
                    "hash_ids": [session_id * 1_000_000 + 1, session_id * 1_000_000 + 2],
                    "tokens": 32_u64,
                },
                {
                    "role": "user",
                    "kind": ["text"],
                    "hash_ids": [session_id * 1_000_000 + 3],
                    "tokens": 16_u64,
                },
            ],
            "inference_calls": [{
                "ts": 1_250.0,
                "model": "bench-model",
                "ttft_ms": 180.0,
                "e2e_latency_ms": 1_400.0,
                "segment_refs": [0, 1],
                "usage": {
                    "input_tokens": 0_u64,
                    "output_tokens": 96_u64,
                    "cache_read_input_tokens": 0_u64,
                },
            }],
        });
        out.push_str(&session.to_string());
        out.push('\n');
    }
    out
}

/// `tracelab`: one session per root, one timed round per session.
fn tracelab_corpus() -> String {
    let mut out = String::with_capacity(TARGET_NODES * 620);
    for index in 0..TARGET_NODES {
        let row = json!({
            "provider": "claude",
            "project": format!("project-{:02}", index % 8),
            "user": format!("user-{:02}", index % 5),
            "session_id": format!("claude:session-{index:08}"),
            "round_index": 0_u64,
            "model": "bench-model",
            "input_tokens_total": 64_u64,
            "prefix_tokens": 0_u64,
            "newly_append_tokens": 64_u64,
            "output_tokens": 180_u64,
            "reasoning_output_tokens": 0_u64,
            "first_input_event_type": "user_message",
            "timing_events": [
                {"event_type": "user_message", "timestamp": "2026-05-31T12:00:00.100Z"},
                {"event_type": "tool_call", "timestamp": "2026-05-31T12:00:00.400Z"},
                {"event_type": "tool_result", "timestamp": "2026-05-31T12:00:00.700Z"},
                {"event_type": "text", "timestamp": "2026-05-31T12:00:00.900Z"},
            ],
            "tools": [{
                "tool_name": "Read",
                "emitted_at": "2026-05-31T12:00:00.400Z",
                "result_at": "2026-05-31T12:00:00.700Z",
                "tool_wall_latency_ms": 300_u64,
            }],
        });
        out.push_str(&row.to_string());
        out.push('\n');
    }
    out
}

/// `agent_recording`: one strict Mini-SWE-Agent recording whose event list
/// carries one `model_call` per node.
fn agent_recording_corpus() -> String {
    let mut events = Vec::with_capacity(TARGET_NODES);
    for index in 0..TARGET_NODES {
        events.push(json!({
            "id": index as u64 + 1,
            "type": "model_call",
            "timestamp": 1.0 + index as f64,
            "duration_ns": 1_500_000_u64,
            "provider_request": {
                "messages": [{"role": "user", "content": PROMPT}],
                "model": "bench-model",
                "temperature": 0.7,
                "top_p": 0.8,
                "max_tokens": 4096_u64,
            },
            "response_message": {
                "role": "assistant",
                "content": format!("Step {index}: inspect the failing test and edit the function."),
            },
        }));
    }
    let recording = json!({
        "format": "mini-swe-agent-recording-1.0",
        "metadata": {
            "instance_id": "graph-format-receipt",
            "benchmark": "swebench",
            "instance": {"instance_id": "graph-format-receipt", "repo": "bench/repo"},
        },
        "events": events,
    });
    recording.to_string()
}

/// `otel_genai`: one OTLP export document with one LLM span per trace.
fn otel_genai_corpus() -> String {
    let mut spans = Vec::with_capacity(TARGET_NODES);
    for index in 0..TARGET_NODES {
        spans.push(json!({
            "traceId": format!("{index:032x}"),
            "spanId": format!("{index:016x}"),
            "name": "chat",
            "kind": 3,
            "attributes": [
                {"key": "gen_ai.request.model", "value": {"stringValue": "bench-model"}},
                {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
            ],
        }));
    }
    json!({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}).to_string()
}

/// `generated_agent`: a finite agent-loadgen profile with one turn per session.
fn generated_agent_corpus() -> String {
    format!(
        "schema_version = 5\n\
         seed = 7\n\
         [load]\n\
         num_sessions = {TARGET_NODES}\n\
         concurrent_sessions = 64\n\
         [trajectory]\n\
         turns = {{ kind = \"fixed\", value = 1 }}\n\
         think_time_ms = {{ kind = \"fixed\", value = 5 }}\n\
         output_tokens = {{ kind = \"fixed\", value = 8 }}\n\
         [tokens]\n\
         block_size = 16\n\
         system_prefix_tokens = {{ kind = \"fixed\", value = 32 }}\n\
         tool_catalog_tokens = {{ kind = \"fixed\", value = 16 }}\n\
         repository_tokens = {{ kind = \"fixed\", value = 16 }}\n\
         session_tokens = {{ kind = \"fixed\", value = 16 }}\n\
         user_tokens = {{ kind = \"fixed\", value = 16 }}\n\
         tool_result_tokens = {{ kind = \"fixed\", value = 16 }}\n\
         context_window_tokens = 4096\n"
    )
}

/// Stable 64-bit FNV-1a fold over the loaded graph content.
///
/// Covers the format identity, the bundle's reported counts, and the canonical
/// JSON of every lowered program. `serde_json` keeps object keys ordered, so the
/// fold is deterministic.
fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold_bytes(hash, bundle.metadata.format.as_bytes());
    hash = fold(hash, bundle.metadata.root_count as u64);
    hash = fold(hash, bundle.metadata.node_count as u64);
    hash = fold(hash, bundle.programs.len() as u64);
    let serialized = serde_json::to_vec(&bundle.programs).expect("serialize lowered programs");
    hash = fold(hash, serialized.len() as u64);
    fold_bytes(hash, &serialized)
}

fn fold(hash: u64, value: u64) -> u64 {
    fold_bytes(hash, &value.to_le_bytes())
}

fn fold_bytes(hash: u64, bytes: &[u8]) -> u64 {
    let mut hash = hash;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
