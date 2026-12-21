// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Repeatable graph prompt storage and dispatch baseline, with exact body digests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe;
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::segment_store::program::PromptItem;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::input::compile_dag_jsonl_input;
use aiperf_workloads::graph::materialize::{PromptMaterializer, SegmentItemsMaterializer};
use serde_json::json;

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

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, size) };
        if !replacement.is_null() {
            allocation_probe::record_allocation(size);
        }
        replacement
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let memory_details = std::env::args().any(|argument| argument == "--memory-details");
    let tokenizer = TiktokenTokenizer::builtin();
    for turns in [1, 16, 64, 256] {
        for width in [32, 4096] {
            let input = json!([{
                "session_id": "baseline",
                "turns": (0..turns).map(|index| json!({
                    "messages": [{"role": "user", "content": format!("{index}:{}", "x".repeat(width))}]
                })).collect::<Vec<_>>()
            }]);
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let bundle = compile_dag_jsonl_input(
                GraphInputConfig {
                    load: LoadConfig::new(DatasetSource::Inline(input)),
                    root_limit: None,
                },
                &tokenizer,
            )
            .await?;
            let build_ns = started.elapsed().as_nanos();
            let build = probe.finish();
            let graph = &bundle.programs[0].profiling.graph;
            let items = graph.programs.item_count();
            let item_capacity_bytes = graph.programs.item_capacity() * size_of::<PromptItem>();
            let materializer = SegmentItemsMaterializer::new(bundle.segments.clone());
            materializer.prepare_graph(graph);
            for index in [0, turns - 1] {
                let node = graph
                    .nodes
                    .values()
                    .filter_map(|node| node.as_llm())
                    .find(|node| {
                        node.metadata
                            .get("turn_index")
                            .and_then(|value| value.as_u64())
                            == Some(index as u64)
                    })
                    .ok_or("missing measured turn")?;
                let prompt = materializer.build(graph, node, BTreeMap::new())?;
                let array = prompt.message_array()?;
                let wires: Vec<&serde_json::value::RawValue> = serde_json::from_slice(&array)?;
                let mut digest = blake3::Hasher::new();
                for wire in &wires {
                    digest.update(&(wire.get().len() as u64).to_le_bytes());
                    digest.update(wire.get().as_bytes());
                }
                let wire_bytes: usize = wires.iter().map(|wire| wire.get().len()).sum();
                let iterations = 1000;
                let probe = AllocationProbe::start();
                let started = Instant::now();
                for _ in 0..iterations {
                    let prompt =
                        materializer.build(black_box(graph), black_box(node), BTreeMap::new())?;
                    black_box(prompt.message_array()?);
                }
                let dispatch_ns = started.elapsed().as_nanos();
                let dispatch = probe.finish();
                let process_memory =
                    aiperf_core::host_probe::process_memory::ProcessMemorySnapshot::read_current();
                let retained_worker_memory = memory_details.then(|| {
                    let mut tracker = MemoryTracker::default();
                    tracker.inline_value("graph.bundle", &bundle);
                    bundle.record_memory(&mut tracker);
                    tracker.inline_value("graph.materializer", &materializer);
                    materializer.record_memory(&mut tracker);
                    tracker.inline_value("graph.bound_prompt", &prompt);
                    prompt.record_memory(&mut tracker);
                    tracker.finish()
                });
                println!(
                    "{}",
                    json!({
                        "turns": turns, "width": width, "turn_index": index,
                        "items": items, "item_capacity_bytes": item_capacity_bytes,
                        "program_nodes": graph.programs.len(),
                        "build_ns": build_ns, "build_allocations": build.allocation_count,
                        "build_allocated_bytes": build.allocated_bytes,
                        "dispatch_operation": "bind_and_materialize_message_array",
                        "dispatch_ns_per_request": dispatch_ns / iterations,
                        "dispatch_allocations_per_request": dispatch.allocation_count / iterations as u64,
                        "dispatch_allocated_bytes_per_request": dispatch.allocated_bytes / iterations as u64,
                        "message_bytes": wire_bytes, "message_digest": digest.finalize().to_hex().as_str(),
                        "structure_memory": memory_details.then(|| bundle.memory_footprint()),
                        "materializer_memory": memory_details.then(|| materializer.memory_footprint()),
                        "bound_prompt_memory": memory_details.then(|| prompt.memory_footprint()),
                        "retained_worker_memory": retained_worker_memory,
                        "latency_measurement": !memory_details,
                        "process_memory": process_memory.as_ref().ok(),
                        "process_memory_error": process_memory.as_ref().err().map(ToString::to_string),
                    })
                );
            }
        }
    }
    Ok(())
}
