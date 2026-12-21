// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linear context-mode baseline: resident cache growth, dispatch CPU and body digests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use aiperf_workloads::dataset::{ConversationSession, Dataset, EndpointRequestMaterializer};
use bytes::Bytes;
use serde_json::json;

struct CountingSystem;
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

fn allocated(size: usize) {
    LIVE_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    ALLOCATED_BYTES.fetch_add(size as u64, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            allocated(layout.size());
        }
        pointer
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            allocated(layout.size());
        }
        pointer
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, size) };
        if !replacement.is_null() {
            LIVE_BYTES.fetch_sub(layout.size() as u64, Ordering::Relaxed);
            allocated(size);
        }
        replacement
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let memory_details = std::env::args().any(|argument| argument == "--memory-details");
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()?;
    for endpoint_id in ["chat", "messages", "responses"] {
        let endpoint = EndpointRegistry::builtin()?
            .prepare(&EndpointId::new(endpoint_id)?, RawEndpointConfig::default())?;
        for mode in [
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            for turns in [1, 16, 64, 256] {
                for width in [32, 4096] {
                    let mut builder = LayeredSegmentBuilder::new();
                    let mut conversation = Conversation::new("baseline");
                    let mut snapshot = Vec::new();
                    for index in 0..turns {
                        let message = json!({"role":"user","content":format!("{index}:{}", "x".repeat(width))});
                        let messages = match mode {
                            ConversationContextMode::DeltasWithResponses
                            | ConversationContextMode::DeltasWithoutResponses => vec![message],
                            _ => {
                                snapshot.push(message);
                                snapshot.clone()
                            }
                        };
                        let handle =
                            builder.intern_raw(Bytes::from(serde_json::to_vec(&messages)?))?;
                        conversation.turns.push(Turn {
                            raw_messages: Some(handle),
                            input_tokens: Some(1),
                            ..Turn::default()
                        });
                    }
                    let mut dataset = Dataset::new(
                        vec![conversation],
                        Arc::new(builder.freeze()?),
                        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                        "sequential",
                        mode,
                    )?;

                    // Initialize thread-local Rayon machinery outside the measured pass.
                    let mut warm = dataset.clone();
                    warm.lower_programs(endpoint.as_ref(), "model")?;
                    drop(warm);
                    let before = LIVE_BYTES.load(Ordering::Relaxed);
                    let allocated_before = ALLOCATED_BYTES.load(Ordering::Relaxed);
                    dataset.lower_programs(endpoint.as_ref(), "model")?;
                    let cache_live_bytes =
                        LIVE_BYTES.load(Ordering::Relaxed) as i128 - before as i128;
                    let precompute_allocated_bytes =
                        ALLOCATED_BYTES.load(Ordering::Relaxed) - allocated_before;
                    let dataset = Arc::new(dataset);
                    let mut session =
                        ConversationSession::new(dataset.clone(), SessionId::from("baseline"))?;
                    for index in 0..turns {
                        session.advance_to(index)?;
                        if index == 0 || index == turns - 1 {
                            let materialize = || {
                                session.materialize_prepared(
                                    &EndpointRequestMaterializer,
                                    endpoint.as_ref(),
                                    "model",
                                    CreditPhase::Profiling,
                                    &Overrides::new(),
                                    None,
                                )
                            };
                            let wire = materialize()?.body.to_wire()?;
                            let iterations = 100;
                            let allocations_before = ALLOCATIONS.load(Ordering::Relaxed);
                            let allocated_before = ALLOCATED_BYTES.load(Ordering::Relaxed);
                            let start = Instant::now();
                            for _ in 0..iterations {
                                black_box(materialize()?);
                            }
                            let ns = start.elapsed().as_nanos() / iterations;
                            let count = ALLOCATIONS.load(Ordering::Relaxed) - allocations_before;
                            let allocated =
                                ALLOCATED_BYTES.load(Ordering::Relaxed) - allocated_before;
                            let process_memory =
                                aiperf_core::host_probe::process_memory::ProcessMemorySnapshot::read_current();
                            println!(
                                "{}",
                                json!({
                                    "endpoint": endpoint_id, "mode": format!("{mode:?}"), "turns": turns, "width": width, "turn_index": index,
                                    "cache_live_bytes": cache_live_bytes, "precompute_allocated_bytes": precompute_allocated_bytes,
                                    "dispatch_ns_per_request": ns, "dispatch_allocations_per_request": count / iterations as u64,
                                    "dispatch_allocated_bytes_per_request": allocated / iterations as u64,
                                    "body_bytes": wire.len(), "body_digest": blake3::hash(&wire).to_hex().as_str(),
                                    "structure_memory": memory_details.then(|| dataset.memory_footprint()),
                                    "latency_measurement": !memory_details,
                                    "process_memory": process_memory.as_ref().ok(),
                                    "process_memory_error": process_memory.as_ref().err().map(ToString::to_string),
                                })
                            );
                        }
                        if session.should_capture_response() {
                            let value = json!({"role":"assistant","content":"reply"});
                            session.capture_response(
                                EndpointTurn {
                                    raw_messages: Some(vec![value.clone()]),
                                    lowered: Some(smallvec::smallvec![Bytes::from(
                                        serde_json::to_vec(&value)?
                                    )]),
                                    ..EndpointTurn::default()
                                },
                                1,
                                Some(0),
                            )?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
