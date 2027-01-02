// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation probe for the corpus-wide manifest extra request body.
//!
//! The counting allocator below is installed for this test binary only and
//! wraps the system allocator, recording every allocation on the thread that is
//! currently inside an [`AllocationProbe`] interval.
//!
//! # What this pins
//!
//! `manifest.defaults.extra_request_body` is one corpus-wide value, but it is
//! decoded into a `serde_json` `Map<String, Value>` — a heap tree several times
//! the size of the authored wire. Decoding it per trace makes a corpus pay that
//! tree once per recording. The bound below sits between "decoded once" and
//! "decoded once per trace", so it fails if the decode moves into the per-trace
//! path.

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

use aiperf_core::host_probe::allocation_probe;
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, RecordedAgentInputSource, discover_recorded_agent_input,
    lower_recorded_agent_corpus,
};
use serde_json::{Map, Value, json};

struct CountingSystem;

unsafe impl GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, new_size) };
        if !replacement.is_null() {
            allocation_probe::record_allocation(new_size);
        }
        replacement
    }
}

#[global_allocator]
static TEST_ALLOCATOR: CountingSystem = CountingSystem;

/// Traces in the probe manifest. Each one is a single model call, so the only
/// thing that grows with the trace count is the per-trace work on the manifest
/// body.
const TRACES: usize = 16;
/// Fields in the manifest extra request body. Many small fields make the
/// decoded `Value` tree much larger than the authored wire, which is what
/// separates "decoded once" from "decoded per trace".
const BODY_FIELDS: usize = 2_000;
/// Prompt tokens each probe recording's single model call reports.
const PROMPT_TOKENS: u64 = 3;
/// Completion tokens each probe recording's single model call reports.
const COMPLETION_TOKENS: u64 = 2;

#[test]
fn the_manifest_extra_request_body_is_decoded_once_for_the_whole_corpus() {
    let (full_many, body_bytes) = lower_probe_corpus(BODY_FIELDS, TRACES);
    let (empty_many, _) = lower_probe_corpus(0, TRACES);
    let (full_one, _) = lower_probe_corpus(BODY_FIELDS, 1);
    let (empty_one, _) = lower_probe_corpus(0, 1);

    // The empty-body arm measures every lowering cost the body does not cause
    // (programs, edges, the store's arenas), so differencing it out leaves the
    // body's own cost. An absolute bound cannot do that: the fixed lowering
    // cost is several times the body's, so it would either never fail or fail
    // on the wrong thing.
    let many = full_many.saturating_sub(empty_many);
    let one = full_one.saturating_sub(empty_one);
    println!(
        "AIPERF_ALLOCATION_SAMPLE traces={TRACES} body_bytes={body_bytes} \
         full_many={full_many} empty_many={empty_many} many={many} \
         full_one={full_one} empty_one={empty_one} one={one}"
    );
    // Each trace still emits the authored wire, so the body-attributable cost
    // grows with the trace count: `one` is one decode plus one emitted wire,
    // and `many` is one decode plus `TRACES` emitted wires. The growth per
    // extra trace is therefore the emitted wire alone. Moving the decode into
    // the per-trace path replaces that growth with a decode, which is many
    // times the wire, so a few wire copies is the widest honest allowance.
    let growth = many.saturating_sub(one) / (TRACES as u64 - 1);
    assert!(
        growth < body_bytes * 4,
        "the manifest extra request body must be decoded once for the corpus: \
         each extra trace added {growth} bytes, which is more than four copies \
         of the {body_bytes}-byte wire — the decode is repeating per trace \
         ({TRACES} traces paid {many} body-attributable bytes, one trace {one})"
    );
}

/// Lower one probe corpus and return its allocated bytes and the authored size
/// of its manifest extra request body.
///
/// `body_fields` is the number of fields in `manifest.defaults.extra_request_body`.
/// Zero leaves the body empty, which is the control arm: the same recordings,
/// the same lowering, with nothing for the body to decode or emit.
fn lower_probe_corpus(body_fields: usize, traces: usize) -> (u64, u64) {
    let root = tempfile::tempdir().expect("probe corpus directory");
    let mut tasks = Vec::with_capacity(traces);
    for index in 0..traces {
        let trace_id = format!("manifest-extra-probe-{index}");
        let recording = recording(&trace_id);
        std::fs::write(
            root.path().join(format!("{trace_id}.json")),
            serde_json::to_vec(&recording).expect("probe recording serializes"),
        )
        .expect("probe recording written");
        tasks.push(json!({
            "adapter": "pinchbench",
            "family": "probe",
            "task_id": trace_id,
            "recording": format!("{trace_id}.json"),
        }));
    }
    let mut body = Map::new();
    for field in 0..body_fields {
        body.insert(format!("manifest_field_{field}"), Value::from(field));
    }
    let body_bytes = serde_json::to_vec(&Value::Object(body.clone()))
        .expect("probe body serializes")
        .len() as u64;
    let mut defaults = defaults();
    defaults["extra_request_body"] = Value::Object(body);
    let aggregate = shape(traces);
    std::fs::write(
        root.path().join("manifest.json"),
        serde_json::to_vec(&json!({
            "name": "manifest-extra-probe",
            "mode": "replay",
            "defaults": defaults,
            "aggregate": aggregate,
            "attribution": {"source": "probe"},
            "tasks": tasks,
        }))
        .expect("probe manifest serializes"),
    )
    .expect("probe manifest written");

    let corpus = discover_recorded_agent_input(
        Some(root.path()),
        RecordedAgentInputSource::Manifest(std::path::PathBuf::from("manifest.json")),
    )
    .expect("the probe manifest validates");
    assert_eq!(corpus.traces.len(), traces);
    let resolver =
        BuiltinReplayRequestProfileResolver::new(true, 32_768, false, false, false, false)
            .expect("the probe profile resolves");

    let probe = AllocationProbe::start();
    let mut store = LayeredSegmentBuilder::new();
    let bundle = lower_recorded_agent_corpus(&corpus, &resolver, &mut store)
        .expect("the probe corpus lowers");
    let sample = probe.finish();

    assert_eq!(bundle.metadata.root_count, traces);
    assert!(
        sample.allocation_count > 0,
        "a real lowering cannot allocate nothing; the counting allocator is not \
         installed for this test binary"
    );
    (sample.allocated_bytes, body_bytes)
}

/// One minimal recording: a single model call with one user message.
fn recording(trace_id: &str) -> Value {
    json!({
        "format": "mini-swe-agent-recording-1.0",
        "metadata": {
            "instance_id": trace_id,
            "benchmark": "probe",
            "docker_image": "docker.io/swebench/probe:latest",
            "instance": {"instance_id": trace_id, "repo": "probe/repo"},
        },
        "events": [{
            "id": 1,
            "type": "model_call",
            "timestamp": 1.0,
            "duration_ns": 10,
            "provider_request": {"messages": [{"role": "user", "content": "one"}]},
            "response_message": {
                "role": "assistant",
                "content": "one",
                "extra": {"response": {"usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS}}},
            },
        }],
    })
}

fn defaults() -> Value {
    json!({
        "config": "mixed", "step_limit": 1, "cost_limit": 0.0,
        "environment_class": "mixed", "docker_network": "none", "per_inference_timeout": 1.0,
        "fallback_max_output_tokens": 1, "temperature": 0.0, "top_p": 0.0, "top_k": 1,
        "min_p": 0.0, "stream_for_timing": true, "raw_openai_stream_for_replay_timing": true,
        "replay_max_tokens_from_recording": true, "replay_max_tokens_margin": 0,
        "extra_request_body": {}, "cross_run_cache_isolation": true, "warmup": true,
        "measurement_scope": "agent_run_only"
    })
}

/// The aggregate `traces` probe recordings recompute to.
///
/// Every trace is one model call, so the corpus totals are the per-call usage
/// times the trace count: `isl_delta` equals `total_isl` because each trace has
/// a single model call and so contributes its whole input length as the delta,
/// and `peak_isl` is one call's input length. Discovery rejects a manifest
/// whose declared aggregate disagrees with its recordings, so this is derived
/// from the same constants as [`recording`] instead of being copied from
/// another fixture.
fn shape(traces: usize) -> Value {
    json!({
        "total_isl": PROMPT_TOKENS * traces as u64,
        "isl_delta": PROMPT_TOKENS * traces as u64,
        "peak_isl": PROMPT_TOKENS,
        "total_osl": COMPLETION_TOKENS * traces as u64,
        "model_calls": traces as u64,
        "tool_calls": 0,
        "tool_duration_ms": 0.0,
        "max_tool_call_duration_ms": 0.0,
        "timed_out_tool_calls": 0
    })
}
