// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation probes for the strict recorded-agent lowering path.
//!
//! The counting allocator below is installed for this test binary only and
//! wraps the system allocator, recording every allocation on the thread that is
//! currently inside an [`AllocationProbe`] interval. It is the same technique
//! `aiperf-routing`'s `tests/allocation_probe.rs` uses.
//!
//! # What this pins
//!
//! A recorded agent request replays the whole retained conversation prefix, so
//! the same message bytes appear in request after request. The content store
//! dedups them by content hash, and a dedup hit must cost nothing: the store
//! borrows the wire and packs it into its own arena only on the first
//! occurrence. Copying each message into a fresh buffer before the dedup check
//! makes every hit pay a full message copy, which is O(turns x history) for a
//! recording whose history grows.
//!
//! The assertion is a byte bound rather than an exact count: lowering also
//! allocates for programs, edges and the store's own arenas, and those are not
//! what this test is about. The bound sits between "the repeated prefix is
//! interned once" and "every occurrence is copied", so it fails against a
//! mutant that moves the copy back in front of the dedup check.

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
    BuiltinReplayRequestProfileResolver, discover_recorded_agent_recording_bytes,
    lower_recorded_agent_corpus,
};
use serde_json::{Value, json};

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

/// Agent turns in the probe recording. Each turn contributes one model call
/// whose request carries the retained history.
const TURNS: usize = 24;
/// Retained conversation length per request for the deep recording. The same
/// assistant/tool pair reappears in every later request, so each retained
/// message occurs about `TURNS / 2` times.
const DEEP_HISTORY_CAP: usize = 16;
/// Retained conversation length for the flat control recording: system plus
/// the current user message, so no message is repeated across requests. The
/// two recordings carry the same unique message content; only the number of
/// occurrences differs.
const FLAT_HISTORY_CAP: usize = 2;
/// Approximate size of one message body. Large enough that repeated message
/// bytes dominate the per-occurrence program-node cost, so the bound below is
/// about the copy and not about node bookkeeping.
const MESSAGE_REPEAT: usize = 96;

#[test]
fn a_dedup_hit_does_not_copy_the_message_wire() {
    let deep = fixture(DEEP_HISTORY_CAP);
    let flat = fixture(FLAT_HISTORY_CAP);
    let deep_allocated = lower_allocated_bytes(deep.0);
    let flat_allocated = lower_allocated_bytes(flat.0);

    assert!(
        deep.1 > flat.1,
        "the deep recording must carry more message occurrences: {} vs {}",
        deep.1,
        flat.1
    );
    // The two recordings differ only in how many times the same message bytes
    // are offered to the store. Borrowing the wire into the store makes a
    // dedup hit free, so the extra occurrences cost only their program nodes.
    // Copying before the dedup check would charge every extra occurrence a
    // full message copy.
    let extra_occurrence_bytes = deep.1 - flat.1;
    let extra_allocated = deep_allocated.saturating_sub(flat_allocated);
    println!(
        "AIPERF_ALLOCATION_SAMPLE deep={deep_allocated} flat={flat_allocated} \
         extra_allocated={extra_allocated} extra_occurrences={extra_occurrence_bytes}"
    );
    assert!(
        extra_allocated < extra_occurrence_bytes / 2,
        "a dedup hit must not copy the message wire: the deep recording offered \
         {extra_occurrence_bytes} more bytes of repeated messages and allocated \
         {extra_allocated} more bytes (deep {deep_allocated}, flat {flat_allocated})"
    );
}

/// Allocated bytes for one complete bytes-to-graph lowering of `recording`.
fn lower_allocated_bytes(recording: Vec<u8>) -> u64 {
    let corpus = discover_recorded_agent_recording_bytes(
        std::path::PathBuf::from("probe-recording.json"),
        recording,
    )
    .expect("the probe recording validates");
    let resolver =
        BuiltinReplayRequestProfileResolver::new(true, 32_768, false, false, false, false)
            .expect("the probe profile resolves");

    let probe = AllocationProbe::start();
    let mut store = LayeredSegmentBuilder::new();
    let bundle = lower_recorded_agent_corpus(&corpus, &resolver, &mut store)
        .expect("the probe recording lowers");
    let sample = probe.finish();

    assert_eq!(bundle.metadata.root_count, 1);
    assert!(
        sample.allocation_count > 0,
        "a real lowering cannot allocate nothing; the counting allocator is not \
         installed for this test binary"
    );
    sample.allocated_bytes
}

/// One recording with a growing retained history, plus the total number of
/// message bytes across every request it carries.
fn fixture(history_cap: usize) -> (Vec<u8>, u64) {
    let mut events = Vec::with_capacity(TURNS * 2);
    let mut message_bytes = 0_u64;
    let mut id = 1_u64;
    let mut timestamp = 1.0_f64;
    for turn in 0..TURNS {
        let tool_call_id = format!("call_{turn}");
        let command = format!("python -m pytest tests/test_module_{turn}.py -q");
        let arguments = json!({ "command": command.clone() }).to_string();
        let messages = history(turn, history_cap);
        for message in &messages {
            message_bytes += serde_json::to_vec(message)
                .expect("message serializes")
                .len() as u64;
        }
        events.push(json!({
            "id": id,
            "type": "model_call",
            "timestamp": timestamp,
            "duration_ns": 1_500_000_u64,
            "provider_request": {
                "messages": messages,
                "tool_choice": "auto",
                "parallel_tool_calls": false,
                "model": "probe-model",
                "temperature": 0.7,
                "top_p": 0.8,
                "max_tokens": 4096_u64,
            },
            "response_message": {
                "role": "assistant",
                "content": assistant_content(turn),
                "tool_calls": [{
                    "id": tool_call_id.clone(),
                    "type": "function",
                    "function": { "name": "bash", "arguments": arguments },
                }],
                "extra": {
                    "actions": [{ "command": command.clone(), "tool_call_id": tool_call_id.clone() }],
                    "response": {
                        "id": format!("chatcmpl-{turn}"),
                        "model": "probe-model",
                        "usage": {
                            "prompt_tokens": 1_000_u64 + turn as u64 * 37,
                            "completion_tokens": 64_u64,
                        },
                    },
                },
            },
        }));
        id += 1;
        timestamp += 1.0;
        events.push(json!({
            "id": id,
            "type": "tool_call",
            "timestamp": timestamp,
            "duration_ns": 4_000_000_u64,
            "action": { "command": command, "tool_call_id": tool_call_id },
        }));
        id += 1;
        timestamp += 0.5;
    }
    let recording = json!({
        "format": "mini-swe-agent-recording-1.0",
        "metadata": {
            "instance_id": format!("allocation-probe-{history_cap}"),
            "benchmark": "swebench",
            "docker_image": "docker.io/swebench/probe:latest",
            "instance": { "instance_id": format!("allocation-probe-{history_cap}"), "repo": "probe/repo" },
        },
        "events": events,
    });
    let bytes = serde_json::to_vec(&recording).expect("the probe recording serializes");
    (bytes, message_bytes)
}

/// Retained request history for one turn, truncated to `history_cap` entries.
fn history(turn: usize, history_cap: usize) -> Vec<Value> {
    let mut messages = Vec::with_capacity(history_cap);
    messages.push(json!({ "role": "system", "content": system_content() }));
    let retained = history_cap.saturating_sub(2) / 2;
    for step in turn.saturating_sub(retained)..turn {
        messages.push(json!({ "role": "assistant", "content": assistant_content(step) }));
        messages.push(json!({ "role": "tool", "content": tool_content(step) }));
    }
    messages.push(json!({ "role": "user", "content": user_content(turn) }));
    messages
}

fn system_content() -> String {
    "You are a software engineering agent. Inspect the repository, edit source files, and run the \
     test suite until every failing test passes."
        .repeat(MESSAGE_REPEAT)
}

fn assistant_content(step: usize) -> String {
    format!(
        "Step {step}: I will inspect the failing test and the code it exercises before editing. {}",
        "Reading the surrounding implementation to confirm the expected behavior. "
            .repeat(MESSAGE_REPEAT)
    )
}

fn tool_content(step: usize) -> String {
    format!(
        "tests/test_module::{step} PASSED\n{}",
        "collected 12 items, 12 passed in 0.42s\n".repeat(MESSAGE_REPEAT)
    )
}

fn user_content(turn: usize) -> String {
    format!(
        "Continue the task. Turn {turn}. {}",
        "Fix the remaining failing test without changing unrelated behavior. "
            .repeat(MESSAGE_REPEAT)
    )
}
