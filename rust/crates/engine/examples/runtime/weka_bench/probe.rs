// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! WEKA production-graph retained-memory and body-materialization probes.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use aiperf_core::host_probe::allocation_probe::AllocationSample;
use aiperf_core::host_probe::allocation_probe::process_global;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::segment_store::body_plan::{BodyPlan, RequestBindings};
use aiperf_workloads::graph::materialize::{PromptMaterializer, SegmentItemsMaterializer};
use aiperf_workloads::graph::reducers::ChanVal;
use bytes::Bytes;
use serde_json::json;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static CALLS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

#[cfg(not(windows))]
static BACKING: mimalloc::MiMalloc = mimalloc::MiMalloc;
#[cfg(windows)]
static BACKING: std::alloc::System = std::alloc::System;

pub(super) struct CountingAllocator;

/// Report one successful allocation to every open interval.
///
/// Two intervals exist and they answer different questions:
///
/// - The thread-local `COUNTING` flag is `dispatch`'s own interval. Only the
///   thread that opened it counts, which is correct there because `dispatch`
///   renders on the calling thread.
/// - [`process_global`] counts every thread. The compile phase fans its CPU
///   work out to the rayon global pool, so a thread-local interval on the main
///   thread would see roughly one thread's share of the allocations and report
///   it as the phase total. That is a wrong number, which is worse than none.
///
/// The process-wide call is gated inside `aiperf_core::host_probe` on the number of
/// open intervals, so it costs one relaxed load per allocation when no
/// process-global interval is running, and nothing else.
fn record(pointer: *mut u8, size: usize) {
    if pointer.is_null() {
        return;
    }
    if COUNTING.get() {
        CALLS.set(CALLS.get().saturating_add(1));
        BYTES.set(BYTES.get().saturating_add(size as u64));
    }
    process_global::record_allocation(size);
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { BACKING.alloc(layout) };
        record(pointer, layout.size());
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { BACKING.alloc_zeroed(layout) };
        record(pointer, layout.size());
        pointer
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let pointer = unsafe { BACKING.realloc(pointer, layout, size) };
        record(pointer, size);
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { BACKING.dealloc(pointer, layout) }
    }
}

/// One allocation interval's totals.
#[derive(Clone, Copy, Debug)]
pub(super) struct Totals {
    pub(super) calls: u64,
    pub(super) bytes: u64,
}

impl From<AllocationSample> for Totals {
    fn from(sample: AllocationSample) -> Self {
        Self {
            calls: sample.allocation_count,
            bytes: sample.allocated_bytes,
        }
    }
}

/// Open, then always close, `dispatch`'s thread-local interval.
struct ThreadInterval;

impl ThreadInterval {
    fn open() -> Self {
        CALLS.set(0);
        BYTES.set(0);
        COUNTING.set(true);
        Self
    }
}

impl Drop for ThreadInterval {
    fn drop(&mut self) {
        COUNTING.set(false);
    }
}

/// Count allocations made by **every** thread while `body` runs.
///
/// This is the only correct scope for a phase that fans out to a thread pool.
/// Do not time `body` from inside this call: the two shared counters serialize
/// across workers, so a wall number taken here reports contention rather than
/// work. Use [`timed_counted`] and [`timed_uncounted`] to keep the two
/// measurements in separate passes.
pub(super) fn counted_by_process<T>(body: impl FnOnce() -> T) -> (T, Totals) {
    let probe = process_global::AllocationProbe::start();
    let value = body();
    (value, Totals::from(probe.finish()))
}

/// Count allocations made by the **calling thread only** while `body` runs.
///
/// This is the interval `dispatch` uses. On a fan-out phase it sees one
/// thread's share; [`counted_by_process`] exists so the self-test can show the
/// difference rather than assert it.
pub(super) fn counted_by_thread<T>(body: impl FnOnce() -> T) -> (T, Totals) {
    let _interval = ThreadInterval::open();
    let value = body();
    (
        value,
        Totals {
            calls: CALLS.get(),
            bytes: BYTES.get(),
        },
    )
}

/// Time `body` with no allocation interval open.
pub(super) fn timed_uncounted<T>(body: impl FnOnce() -> T) -> (T, Duration) {
    let started = Instant::now();
    let value = body();
    (value, started.elapsed())
}

/// Time `body` inside an open process-wide allocation interval.
///
/// The elapsed time therefore includes the counter contention an active
/// process-global interval causes; it is the "counting pass" cost, not a
/// throughput number for the work.
pub(super) fn timed_counted<T>(body: impl FnOnce() -> T) -> (T, Duration, Totals) {
    let probe = process_global::AllocationProbe::start();
    let started = Instant::now();
    let value = body();
    let elapsed = started.elapsed();
    (value, elapsed, Totals::from(probe.finish()))
}

pub(super) fn digest(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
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

fn proc_fields(path: &str, names: &[&str]) -> Option<BTreeMap<String, u64>> {
    let text = std::fs::read_to_string(path).ok()?;
    Some(
        text.lines()
            .filter_map(|line| {
                let (name, rest) = line.split_once(':')?;
                names.contains(&name).then(|| {
                    rest.split_whitespace()
                        .next()?
                        .parse()
                        .ok()
                        .map(|value| (name.to_owned(), value))
                })?
            })
            .collect(),
    )
}

pub(super) fn retained(bundle: &GraphInputBundle) -> anyhow::Result<()> {
    // Read residency before allocating diagnostic inventory rows.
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
    println!(
        "{}",
        json!({
            "kind": "weka_retained_memory",
            "process_status_kib": status,
            "process_smaps_rollup_kib": smaps,
            "process_scope": "example process only; not CLI parent/worker tree",
            "sampled_peak_pss": null,
            "retained": bundle.memory_footprint(),
        })
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn thread_cpu_ns() -> anyhow::Result<u64> {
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
fn thread_cpu_ns() -> anyhow::Result<u64> {
    anyhow::bail!("WEKA CPU probe requires Linux CLOCK_THREAD_CPUTIME_ID")
}

pub(super) fn dispatch(bundle: &GraphInputBundle, iterations: u64) -> anyhow::Result<()> {
    anyhow::ensure!(iterations > 0, "iterations must be positive");
    // Select the longest actual WEKA graph, never a separately synthesized chain.
    let plan = bundle
        .programs
        .iter()
        .max_by_key(|program| program.profiling.graph.total_node_count())
        .ok_or_else(|| anyhow::anyhow!("WEKA input produced no graph programs"))?;
    let graph = &plan.profiling.graph;
    let materializer = SegmentItemsMaterializer::new(bundle.segments.clone());
    materializer.prepare_graph(graph);
    let mut nodes: Vec<_> = graph
        .nodes
        .iter()
        .filter_map(|(id, node)| node.as_llm().map(|node| (id, node)))
        .collect();
    // Metadata is not guaranteed on recorded graphs; report program depth directly.
    nodes.sort_by_key(|(_, node)| {
        let mut depth = 0;
        let mut current = Some(node.program);
        while let Some(id) = current {
            depth += 1;
            current = graph.programs.node(id).ok().and_then(|node| node.prefix);
        }
        depth
    });
    let mut indexes = vec![0, 9, 49, 99, nodes.len().saturating_sub(1)];
    indexes.sort_unstable();
    indexes.dedup();
    for index in indexes {
        let Some((node_id, node)) = nodes.get(index) else {
            continue;
        };
        let mut program_depth = 0_usize;
        let mut current = Some(node.program);
        while let Some(id) = current {
            program_depth += 1;
            current = graph.programs.node(id)?.prefix;
        }
        let mut inputs = BTreeMap::new();
        for key in graph.programs.splice_keys(node.program)? {
            let name = graph
                .program_channels
                .get(key.0 as usize)
                .ok_or_else(|| anyhow::anyhow!("missing program splice name"))?;
            inputs.insert(
                name.clone(),
                Rc::new(ChanVal::encoded_messages(vec![(
                    json!({"role":"assistant","content":"WEKA benchmark reply"}),
                    Bytes::from_static(br#"{"role":"assistant","content":"WEKA benchmark reply"}"#),
                )])),
            );
        }
        let object = json!({"model":"weka-bench", "messages":[], "stream":node.streaming});
        let envelope = BodyPlan::from_object_reserving(
            object
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("envelope object"))?,
            &["messages"],
        )?;
        let bindings = RequestBindings::default();
        for mode in ["vectored", "contiguous_export"] {
            let render = || -> anyhow::Result<usize> {
                let prompt = materializer.build(graph, node, inputs.clone())?;
                let request = materializer.materialize_request(node, prompt)?;
                let body = request.prompt.render(&envelope, &bindings)?;
                if mode == "contiguous_export" {
                    Ok(std::hint::black_box(body.into_wire()?).len())
                } else {
                    Ok(std::hint::black_box(body.into_wire_body()?).len())
                }
            };
            let body_bytes = render()?;
            for _ in 0..100 {
                std::hint::black_box(render()?);
            }
            let cpu_start = thread_cpu_ns()?;
            let start = Instant::now();
            CALLS.set(0);
            BYTES.set(0);
            COUNTING.set(true);
            let result = (|| -> anyhow::Result<()> {
                for _ in 0..iterations {
                    std::hint::black_box(render()?);
                }
                Ok(())
            })();
            COUNTING.set(false);
            let elapsed = start.elapsed();
            let cpu_ns = thread_cpu_ns()? - cpu_start;
            result?;
            println!(
                "{}",
                json!({
                    "kind":"weka_program_materialization", "trace": plan.profiling.trace.id,
                    "node":node_id, "sorted_node_index":index, "program_id":format!("{:?}", node.program),
                    "program_prefix_depth":program_depth, "source_metadata":node.metadata,
                    "selected_graph_llm_nodes":nodes.len(), "splice_channels":inputs.len(),
                    "mode":mode, "iterations":iterations, "body_bytes":body_bytes,
                    "cpu_ns_per_request":cpu_ns as f64 / iterations as f64,
                    "wall_ns_per_request":elapsed.as_nanos() as f64 / iterations as f64,
                    "allocation_calls_per_request":CALLS.get() as f64 / iterations as f64,
                    "gross_requested_bytes_per_request":BYTES.get() as f64 / iterations as f64,
                    "scope":"production WEKA lowering + graph bind/materialize/render/body conversion/drop; deterministic encoded reply per referenced splice; snapshot clone included; envelope preparation excluded; no HTTP/socket/scheduler",
                    "node_request_overrides_applied_to_envelope":false,
                })
            );
        }
    }
    let mut tracker = MemoryTracker::default();
    tracker.inline_value("weka.bundle", bundle);
    bundle.record_memory(&mut tracker);
    tracker.inline_value("weka.materializer", &materializer);
    materializer.record_memory(&mut tracker);
    println!(
        "{}",
        json!({
            "kind": "weka_prepared_retained_memory",
            "scope": "whole bundle plus one warmed materializer for longest graph; shared backing deduplicated; transient request bodies and channel fixtures dropped",
            "retained": tracker.finish(),
        })
    );
    Ok(())
}
