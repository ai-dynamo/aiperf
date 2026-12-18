// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exgentic load-speed calibration.
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench dataset_exgentic_load_speed
//! ```
//!
//! One iteration builds a complete dataset from an in-memory Exgentic source
//! through the public entry point (`LoaderRegistry::build_dataset`, which runs
//! the format loader and then its composer), and hashes the loaded content.
//! The run prints exactly one machine-readable JSON line:
//!
//! ```text
//! {"format":..,"iterations":..,"allocation_count":..,"allocated_bytes":..,
//!  "allocs_per_row":..,"nanoseconds":..,"ns_per_row":..,"checksum":..}
//! ```
//!
//! Definitions, so two builds can be compared without guessing:
//!
//! - `allocation_count` / `allocated_bytes` / `nanoseconds` are totals over all
//!   measured iterations (not per iteration).
//! - `allocs_per_row` and `ns_per_row` divide those totals by
//!   `iterations * ROWS_PER_ITERATION`, where one row is one loaded Exgentic
//!   session record ([`ROWS_PER_ITERATION`] = [`SESSIONS`]).
//! - `checksum` is an FNV-1a digest of the loaded content: session ids, turn
//!   scalars, and the interned message/tool/extra-body/header wire bytes. It is
//!   asserted identical on every iteration, so a nondeterministic load aborts
//!   the run instead of reporting a stable-looking number. A change to
//!   `checksum` between two builds means the loaded content changed.
//!
//! Allocation counts are the primary signal; wall clock on a shared cluster is
//! secondary.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

use std::sync::Arc;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::SegmentStore;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::exgentic::{
    ExgenticComposer, ExgenticDatasetLoader, ExgenticV2DatasetLoader,
};
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
use serde_json::{Value, json};

/// Agent sessions in the fixture (one loaded row each).
const SESSIONS: usize = 64;
/// Replayable LLM-call spans recorded per session.
const SPANS_PER_SESSION: usize = 6;
/// Authored messages per span.
const MESSAGES_PER_SPAN: usize = 8;
/// Loaded rows per iteration: one per session.
const ROWS_PER_ITERATION: usize = SESSIONS;
/// Measured iterations.
const ITERATIONS: usize = 50;
/// Unmeasured warm-up iterations.
const WARMUP_ITERATIONS: usize = 3;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    calibrate();
}

fn calibrate() {
    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            Arc::new(ExgenticDatasetLoader),
            Arc::new(ExgenticComposer),
        ))
        .expect("register the Exgentic v1 format");
    registry
        .register(DatasetFormatRegistration::new(
            Arc::new(ExgenticV2DatasetLoader),
            Arc::new(ExgenticComposer),
        ))
        .expect("register the Exgentic v2 format");
    let load = LoadConfig::new(DatasetSource::Inline(fixture()));
    let mut compose = ComposeConfig::new("target", RngRoot::new(Some(1)));
    compose
        .format_options
        .insert("max_conversations".into(), Value::from(SESSIONS));
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the calibration runtime");

    // Each registered id is measured through its own loader. The v2 loader
    // runs the load-time filter pass (`load_exgentic(config, true)`) that the
    // v1 loader does not, so the two ids are distinct measurements even though
    // they share the composer.
    for format in ["exgentic", "exgentic_v2"] {
        println!(
            "{}",
            measure(&runtime, &registry, &load, &compose, &tokenizer, format)
        );
    }
}

/// Measure one registered Exgentic id over `ITERATIONS` whole loads.
fn measure(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    load: &LoadConfig,
    compose: &ComposeConfig,
    tokenizer: &TiktokenTokenizer,
    format: &str,
) -> String {
    let load_once = || {
        runtime
            .block_on(registry.build_dataset(Some(format), load, compose, tokenizer))
            .unwrap_or_else(|error| panic!("{format} fixture must load: {error}"))
    };

    for _ in 0..WARMUP_ITERATIONS {
        load_once();
    }

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    let started = Instant::now();
    let mut checksum = 0_u64;
    let mut iterations = 0_usize;
    for iteration in 0..ITERATIONS {
        let dataset = if elapsed_with_probe {
            // Diagnostic: the defective ordering, with the probe active while
            // the load is timed.
            let probe = AllocationProbe::start();
            let dataset = load_once();
            let _ = probe.finish();
            dataset
        } else {
            load_once()
        };
        let digest = digest_dataset(&dataset);
        assert!(
            iteration == 0 || digest == checksum,
            "{format}: iteration {iteration} loaded different content than iteration 0"
        );
        checksum = digest;
        iterations = iteration + 1;
    }
    let elapsed = started.elapsed();

    // Allocation pass: the same loads and digests again, this time counted. Its
    // wall-clock is not reported.
    let probe = AllocationProbe::start();
    for iteration in 0..ITERATIONS {
        let dataset = load_once();
        let digest = digest_dataset(&dataset);
        assert!(
            iteration == 0 || digest == checksum,
            "{format}: counted iteration {iteration} loaded different content than iteration 0"
        );
    }
    let sample = probe.finish();

    let rows = (iterations * ROWS_PER_ITERATION) as f64;
    format!(
        "{{\"format\":\"{format}\",\"iterations\":{iterations},\"allocation_count\":{},\"allocated_bytes\":{},\"allocs_per_row\":{:.4},\"nanoseconds\":{},\"ns_per_row\":{:.4},\"checksum\":{checksum}}}",
        sample.allocation_count,
        sample.allocated_bytes,
        sample.allocation_count as f64 / rows,
        elapsed.as_nanos() as u64,
        elapsed.as_nanos() as f64 / rows,
    )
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

/// FNV-1a over every loaded field that carries authored content.
fn digest_dataset(dataset: &Dataset) -> u64 {
    let store: &dyn SegmentStore = dataset.segments().as_ref();
    let mut hash = FNV_OFFSET;
    for conversation in dataset.conversations() {
        hash = hash_bytes(hash, conversation.session_id.as_str().as_bytes());
        hash = hash_bytes(hash, &[u8::from(conversation.system.is_some())]);
        for turn in &conversation.turns {
            hash = hash_bytes(hash, &turn.max_tokens.unwrap_or(0).to_le_bytes());
            hash = hash_bytes(hash, &turn.input_tokens.unwrap_or(0).to_le_bytes());
            hash = hash_bytes(
                hash,
                &turn.timestamp_ms.unwrap_or(-1.0).to_bits().to_le_bytes(),
            );
            hash = hash_bytes(hash, &turn.delay_ms.unwrap_or(-1.0).to_bits().to_le_bytes());
            for handle in [
                turn.raw_messages,
                turn.tools,
                turn.extra_body,
                turn.extra_headers,
            ] {
                hash = hash_handle(hash, store, handle);
            }
        }
    }
    hash
}

fn hash_handle(hash: u64, store: &dyn SegmentStore, handle: Option<Handle>) -> u64 {
    let Some(handle) = handle else {
        return hash_bytes(hash, b"<absent>");
    };
    let node = store.node(handle).expect("composed handle must resolve");
    let Some(view) = node.bytes else {
        return hash_bytes(hash, b"<identity>");
    };
    hash_bytes(
        hash,
        store.bytes(view).expect("composed bytes must resolve"),
    )
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn hash_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// A recorded-trace shape: sessions of replayable spans whose attributes carry
/// system instructions, authored messages, tool definitions, usage counts and
/// request settings. v1 traces encode the message/tool columns as JSON strings
/// and v2 traces carry native arrays, so both encodings appear here.
fn fixture() -> Value {
    let sessions: Vec<Value> = (0..SESSIONS)
        .map(|session| {
            let spans: Vec<Value> = (0..SPANS_PER_SESSION)
                .map(|span| span_record(session, span))
                .collect();
            json!({
                "harness": "claude_code",
                "session_id": format!("trace-{session:03}"),
                "models": ["claude-opus-4-5"],
                "benchmark": "swebench",
                "spans": spans,
            })
        })
        .collect();
    Value::Array(sessions)
}

fn span_record(session: usize, span: usize) -> Value {
    let messages = messages(session, span);
    let tools = tools(session);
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
        "start_time": timestamp(session * SPANS_PER_SESSION + span),
        "end_time": timestamp(session * SPANS_PER_SESSION + span + 1),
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
                "content": system_prompt(session),
            }],
            "gen_ai.input.messages": message_column,
            "gen_ai.tool.definitions": tool_column,
        },
    })
}

fn messages(session: usize, span: usize) -> Vec<Value> {
    (0..MESSAGES_PER_SPAN)
        .map(|index| match index % 4 {
            0 => json!({
                "role": "user",
                "parts": [
                    {"type": "text", "content": narrative("request", session, span, index)},
                    {"type": "text", "content": narrative("context", session, span, index)},
                ],
            }),
            1 => json!({
                "role": "assistant",
                "parts": [
                    {"type": "thinking", "content": narrative("plan", session, span, index)},
                    {"type": "text", "content": narrative("reply", session, span, index)},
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
                        "content": narrative("result", session, span, index),
                    },
                }],
            }),
        })
        .collect()
}

fn tools(session: usize) -> Vec<Value> {
    ["read_file", "write_file", "run_tests"]
        .into_iter()
        .map(|name| {
            json!({
                "type": "function",
                "name": name,
                "description": format!(
                    "Exgentic fixture tool {name} for session {session}: {FILLER}"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": FILLER},
                        "content": {"type": "string", "description": FILLER},
                    },
                    "required": ["path"],
                },
            })
        })
        .collect()
}

/// Filler text of a realistic recorded-transcript length.
const FILLER: &str = "the recorded request snapshot carries this authored text verbatim \
into the replayed prompt so the loader copies real payload bytes rather than \
a placeholder token";

fn narrative(kind: &str, session: usize, span: usize, index: usize) -> String {
    format!("{kind} {session:03}/{span}/{index}: {FILLER}")
}

fn system_prompt(session: usize) -> String {
    format!("You are a coding agent in session {session}. {FILLER}. {FILLER}.")
}

/// RFC 3339 second-resolution timestamp `total` seconds into the fixture day.
fn timestamp(total: usize) -> String {
    let total = total % 86_400;
    let (hours, minutes, seconds) = (total / 3_600, (total / 60) % 60, total % 60);
    format!("2026-01-01T{hours:02}:{minutes:02}:{seconds:02}Z")
}
