// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decomposition of the graph execution boundary's cycle-search residual.
//!
//! `cargo bench -p aiperf-workloads --bench input_graph_cycle_decomp -- \
//!   --samples <n> --workdir <dir>`
//!
//! The measured region is the production entry point
//! [`load_execution_graph_input`], bracketed with `Instant`, with the product
//! `DatasetLoadTimingRecorder` attached. On the graph that load produced, the
//! bench then measures the cycle search three ways:
//!
//! 1. **Production, refusal-set difference.** `first_refused_issue` with
//!    `["graph-cycle"]` minus the same call with `[]`. The only work the empty
//!    set skips is the cycle branch, so the difference is that branch's cost
//!    with no replication involved.
//! 2. **Production, whole function.** `find_graph_cycle` alone, plus the
//!    caller's `BTreeSet` build.
//! 3. **Replicated sub-steps.** The same algorithm split into the node-id set,
//!    the adjacency build, the per-row sort/dedup, and the depth-first scan.
//!    Their sum is compared against (2) so the split is shown to be faithful
//!    rather than assumed.
//!
//! It also runs two flat-indexed prototypes (dense `u32` indices into the
//! graph's own sorted node order, with CSR adjacency) so the cost of the
//! name-to-index mapping can be measured instead of guessed: one resolves
//! endpoints by binary search over the sorted id vector, the other by a
//! `HashMap`.
//!
//! `checksum` folds the loaded content so two builds can be proven to produce
//! the same graph.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::validate::find_graph_cycle;
use aiperf_core::model::graph::validate::first_refused_issue;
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

/// Target node count, matching the per-format receipt so numbers are comparable.
const TARGET_NODES: usize = 2000;

/// Repeats for each component re-run; the median is reported.
const REPS: usize = 9;

fn main() {
    let mut samples = 7_usize;
    let mut workdir: Option<PathBuf> = None;
    let mut arguments = std::env::args().skip(1).peekable();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--bench" => {}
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
    let workdir = workdir.expect("--workdir is required");
    std::fs::create_dir_all(&workdir).expect("create the corpus work directory");

    match run(&workdir, samples) {
        Ok(receipt) => println!("{receipt}"),
        Err(error) => println!("{}", json!({"error": format!("{error:#}")})),
    }
}

fn run(workdir: &Path, samples: usize) -> anyhow::Result<serde_json::Value> {
    let corpus = build_corpus(workdir)?;
    let authored = json!({
        "type": "file",
        "format": "agent_recording",
        "path": corpus.path.display().to_string(),
        "sampling": "sequential",
    })
    .to_string();
    let raw = RawValue::from_string(authored).expect("authored input is valid JSON");

    let tokenizer = TiktokenTokenizer::builtin();
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("benchmark runtime");

    // One discarded warmup, then the measured samples.
    let warmup = measure(&runtime, &resolver, &raw, &tokenizer)?;
    let mut measured = Vec::with_capacity(samples);
    for _ in 0..samples {
        measured.push(measure(&runtime, &resolver, &raw, &tokenizer)?);
    }
    let checksums: BTreeSet<&str> = measured
        .iter()
        .map(|sample| sample.checksum.as_str())
        .collect();
    assert_eq!(
        checksums.len(),
        1,
        "every measured sample must load byte-identical graph content, got {checksums:?}"
    );
    assert_eq!(
        warmup.checksum, measured[0].checksum,
        "the warmup load must produce the same graph as the measured loads"
    );

    Ok(json!({
        "format": "agent_recording",
        "nodes": measured[0].nodes,
        "roots": measured[0].roots,
        "edges": measured[0].edges,
        "programs": measured[0].programs,
        "target_nodes": TARGET_NODES,
        "corpus_bytes": corpus.bytes,
        "corpus_sha256": corpus.sha256,
        "timing_collected": measured[0].timing_collected,
        "checksum": measured[0].checksum,
        "samples": measured.iter().map(Sample::to_json).collect::<Vec<_>>(),
    }))
}

struct Sample {
    wall_ns: u64,
    load_ns: Option<u64>,
    nodes: u64,
    roots: u64,
    edges: u64,
    programs: u64,
    timing_collected: bool,
    checksum: String,
    /// `first_refused_issue` with the cycle code refused (cycle + timing facets).
    refused_cycle_ns: u64,
    /// `first_refused_issue` with no refused code (timing facets only).
    refused_empty_ns: u64,
    /// Production `find_graph_cycle` over the loaded graph.
    find_cycle_ns: u64,
    /// Caller-side `BTreeSet<&str>` build over the graph's node keys.
    id_set_ns: u64,
    /// Adjacency build: endpoint membership + `BTreeMap` entry + push.
    adjacency_ns: u64,
    /// Per-row `sort_unstable` + `dedup`.
    sort_dedup_ns: u64,
    /// Depth-first scan over the prebuilt `BTreeMap` adjacency.
    dfs_ns: u64,
    /// Replicated current algorithm, end to end (sum check against `find_cycle_ns`).
    replicated_total_ns: u64,
    /// Flat prototype: dense indices resolved by binary search over the sorted ids.
    flat_bsearch_ns: u64,
    /// Flat prototype: dense indices resolved through a `HashMap`.
    flat_hash_ns: u64,
}

impl Sample {
    fn to_json(&self) -> serde_json::Value {
        json!({
            "wall_ns": self.wall_ns,
            "load_ns": self.load_ns,
            "outside_ns": self.load_ns.map(|load| self.wall_ns.saturating_sub(load)),
            "refused_cycle_ns": self.refused_cycle_ns,
            "refused_empty_ns": self.refused_empty_ns,
            "cycle_branch_ns": self.refused_cycle_ns.saturating_sub(self.refused_empty_ns),
            "find_cycle_ns": self.find_cycle_ns,
            "id_set_ns": self.id_set_ns,
            "adjacency_ns": self.adjacency_ns,
            "sort_dedup_ns": self.sort_dedup_ns,
            "dfs_ns": self.dfs_ns,
            "replicated_total_ns": self.replicated_total_ns,
            "flat_bsearch_ns": self.flat_bsearch_ns,
            "flat_hash_ns": self.flat_hash_ns,
        })
    }
}

fn measure(
    runtime: &tokio::runtime::Runtime,
    resolver: &BuiltinRunnerGraphInputAdapterResolver,
    raw: &RawValue,
    tokenizer: &TiktokenTokenizer,
) -> anyhow::Result<Sample> {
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
        prepared.bundle.metadata.format, "agent_recording",
        "the selected adapter must report the requested format"
    );
    let load_ns = timings
        .timing_collected
        .then(|| timings.phase_total_ns(GRAPH_INPUT_LOAD_PHASE));

    // The load emits one profiling plan for this corpus; measure that graph.
    let graph = &prepared
        .bundle
        .programs
        .first()
        .expect("the corpus lowers one program")
        .profiling
        .graph;
    let edges: Vec<(&str, &str)> = graph
        .edges
        .iter()
        .map(|edge| (edge.source.as_str(), edge.target.as_str()))
        .collect();
    let node_ids: BTreeSet<&str> = graph.nodes.keys().map(String::as_str).collect();

    // The flat prototypes must agree with the production search before their
    // timings mean anything.
    let production = find_graph_cycle(&node_ids, edges.iter().copied());
    let flat_bsearch = owned(flat_find_graph_cycle_bsearch(&node_ids, &edges));
    let flat_hash = owned(flat_find_graph_cycle_hash(&node_ids, &edges));
    assert_eq!(production, flat_bsearch, "flat/binary-search disagreement");
    assert_eq!(production, flat_hash, "flat/hash disagreement");

    let mut refused_cycle = Vec::with_capacity(REPS);
    let mut refused_empty = Vec::with_capacity(REPS);
    let mut find_cycle = Vec::with_capacity(REPS);
    let mut id_set = Vec::with_capacity(REPS);
    let mut adjacency = Vec::with_capacity(REPS);
    let mut sort_dedup = Vec::with_capacity(REPS);
    let mut dfs = Vec::with_capacity(REPS);
    let mut replicated_total = Vec::with_capacity(REPS);
    let mut flat_bsearch_ns = Vec::with_capacity(REPS);
    let mut flat_hash_ns = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let start = Instant::now();
        let found = first_refused_issue(graph, &["graph-cycle"]);
        refused_cycle.push(nanos(start));
        std::hint::black_box(found);

        let start = Instant::now();
        let found = first_refused_issue(graph, &[]);
        refused_empty.push(nanos(start));
        std::hint::black_box(found);

        let start = Instant::now();
        let found = find_graph_cycle(&node_ids, edges.iter().copied());
        find_cycle.push(nanos(start));
        std::hint::black_box(found);

        let start = Instant::now();
        let rebuilt: BTreeSet<&str> = graph.nodes.keys().map(String::as_str).collect();
        id_set.push(nanos(start));
        std::hint::black_box(&rebuilt);

        let start = Instant::now();
        let mut adjacent = BTreeMap::<&str, Vec<&str>>::new();
        for (source, target) in &edges {
            if node_ids.contains(source) && node_ids.contains(target) {
                adjacent.entry(*source).or_default().push(*target);
            }
        }
        adjacency.push(nanos(start));
        std::hint::black_box(&adjacent);

        let start = Instant::now();
        for targets in adjacent.values_mut() {
            targets.sort_unstable();
            targets.dedup();
        }
        sort_dedup.push(nanos(start));
        std::hint::black_box(&adjacent);

        let start = Instant::now();
        let found = dfs_only(&node_ids, &adjacent);
        dfs.push(nanos(start));
        std::hint::black_box(found);

        let start = Instant::now();
        let found = replicated_find_graph_cycle(&node_ids, &edges);
        replicated_total.push(nanos(start));
        std::hint::black_box(found);

        let start = Instant::now();
        let found = flat_find_graph_cycle_bsearch(&node_ids, &edges);
        flat_bsearch_ns.push(nanos(start));
        std::hint::black_box(found);

        let start = Instant::now();
        let found = flat_find_graph_cycle_hash(&node_ids, &edges);
        flat_hash_ns.push(nanos(start));
        std::hint::black_box(found);
    }

    Ok(Sample {
        wall_ns,
        load_ns,
        nodes: prepared.bundle.metadata.node_count as u64,
        roots: prepared.bundle.metadata.root_count as u64,
        edges: graph.edges.len() as u64,
        programs: prepared.bundle.programs.len() as u64,
        timing_collected: timings.timing_collected,
        checksum: format!("{:016x}", checksum(&prepared.bundle)),
        refused_cycle_ns: median(refused_cycle),
        refused_empty_ns: median(refused_empty),
        find_cycle_ns: median(find_cycle),
        id_set_ns: median(id_set),
        adjacency_ns: median(adjacency),
        sort_dedup_ns: median(sort_dedup),
        dfs_ns: median(dfs),
        replicated_total_ns: median(replicated_total),
        flat_bsearch_ns: median(flat_bsearch_ns),
        flat_hash_ns: median(flat_hash_ns),
    })
}

fn nanos(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Owned form of a borrowed cycle, so a prototype can be compared with the
/// production search, which returns owned ids.
fn owned(cycle: Option<Vec<&str>>) -> Option<Vec<String>> {
    cycle.map(|cycle| cycle.into_iter().map(str::to_owned).collect())
}

fn median(mut values: Vec<u64>) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}

/// The current algorithm, end to end, replicated for the sum check.
fn replicated_find_graph_cycle<'a>(
    node_ids: &BTreeSet<&'a str>,
    edges: &[(&'a str, &'a str)],
) -> Option<Vec<&'a str>> {
    let mut adjacent = BTreeMap::<&str, Vec<&str>>::new();
    for (source, target) in edges {
        if node_ids.contains(source) && node_ids.contains(target) {
            adjacent.entry(*source).or_default().push(*target);
        }
    }
    for targets in adjacent.values_mut() {
        targets.sort_unstable();
        targets.dedup();
    }
    dfs_only(node_ids, &adjacent)
}

/// The depth-first scan, given a prepared adjacency.
fn dfs_only<'a>(
    node_ids: &BTreeSet<&'a str>,
    adjacent: &BTreeMap<&'a str, Vec<&'a str>>,
) -> Option<Vec<&'a str>> {
    let mut state = BTreeMap::<&str, u8>::new();
    for node in node_ids {
        if state.contains_key(node) {
            continue;
        }
        let mut stack = vec![(*node, 0_usize)];
        let mut positions = BTreeMap::from([(*node, 0_usize)]);
        state.insert(*node, 1);
        while let Some((current, target_index)) = stack.last_mut() {
            let targets = adjacent
                .get(*current)
                .map(Vec::as_slice)
                .unwrap_or_default();
            if *target_index == targets.len() {
                let (completed, _) = stack.pop()?;
                positions.remove(completed);
                state.insert(completed, 2);
                continue;
            }
            let target = targets[*target_index];
            *target_index += 1;
            match state.get(target).copied().unwrap_or_default() {
                1 => {
                    let start = positions[target];
                    let mut cycle = stack[start..]
                        .iter()
                        .map(|(node, _)| *node)
                        .collect::<Vec<_>>();
                    cycle.push(target);
                    return Some(cycle);
                }
                2 => {}
                _ => {
                    let position = stack.len();
                    positions.insert(target, position);
                    state.insert(target, 1);
                    stack.push((target, 0));
                }
            }
        }
    }
    None
}

/// Flat prototype: dense indices over the graph's sorted node order, CSR
/// adjacency, endpoints resolved by binary search over the sorted id vector.
fn flat_find_graph_cycle_bsearch<'a>(
    node_ids: &BTreeSet<&'a str>,
    edges: &[(&'a str, &'a str)],
) -> Option<Vec<&'a str>> {
    let ids: Vec<&'a str> = node_ids.iter().copied().collect();
    let mut resolved: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for (source, target) in edges {
        let Ok(source_index) = ids.binary_search(source) else {
            continue;
        };
        let Ok(target_index) = ids.binary_search(target) else {
            continue;
        };
        resolved.push((source_index as u32, target_index as u32));
    }
    flat_cycle_from_resolved(&ids, &resolved)
}

/// Flat prototype: dense indices over the graph's sorted node order, CSR
/// adjacency, endpoints resolved through a `HashMap`.
fn flat_find_graph_cycle_hash<'a>(
    node_ids: &BTreeSet<&'a str>,
    edges: &[(&'a str, &'a str)],
) -> Option<Vec<&'a str>> {
    let ids: Vec<&'a str> = node_ids.iter().copied().collect();
    let index: HashMap<&str, u32> = ids
        .iter()
        .enumerate()
        .map(|(position, id)| (*id, position as u32))
        .collect();
    let mut resolved: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for (source, target) in edges {
        let (Some(&source_index), Some(&target_index)) = (index.get(source), index.get(target))
        else {
            continue;
        };
        resolved.push((source_index, target_index));
    }
    flat_cycle_from_resolved(&ids, &resolved)
}

/// CSR adjacency build, per-row sort/dedup, and the scan over dense indices.
fn flat_cycle_from_resolved<'a>(ids: &[&'a str], resolved: &[(u32, u32)]) -> Option<Vec<&'a str>> {
    let count = ids.len();
    let mut offsets = vec![0_u32; count + 1];
    for &(source, _) in resolved {
        offsets[source as usize + 1] += 1;
    }
    for index in 0..count {
        offsets[index + 1] += offsets[index];
    }
    let mut targets = vec![0_u32; resolved.len()];
    let mut cursor: Vec<u32> = offsets[..count].to_vec();
    for &(source, target) in resolved {
        targets[cursor[source as usize] as usize] = target;
        cursor[source as usize] += 1;
    }
    // A duplicate edge must not be mistaken for a cycle, so each row is
    // deduplicated exactly as the `BTreeMap` adjacency dedups its vectors.
    let mut row_len = vec![0_u32; count];
    for index in 0..count {
        let start = offsets[index] as usize;
        let end = offsets[index + 1] as usize;
        let row = &mut targets[start..end];
        row.sort_unstable();
        let mut unique = 0_usize;
        for position in 0..row.len() {
            if position == 0 || row[position] != row[position - 1] {
                row[unique] = row[position];
                unique += 1;
            }
        }
        row_len[index] = unique as u32;
    }

    let mut state = vec![0_u8; count];
    let mut positions = vec![u32::MAX; count];
    let mut stack: Vec<(u32, u32)> = Vec::with_capacity(count);
    for root in 0..count as u32 {
        if state[root as usize] != 0 {
            continue;
        }
        stack.push((root, 0));
        positions[root as usize] = 0;
        state[root as usize] = 1;
        while let Some(&(current, target_index)) = stack.last() {
            let start = offsets[current as usize] as usize;
            let degree = row_len[current as usize] as usize;
            if target_index as usize == degree {
                let (completed, _) = stack.pop()?;
                positions[completed as usize] = u32::MAX;
                state[completed as usize] = 2;
                continue;
            }
            let target = targets[start + target_index as usize];
            stack.last_mut()?.1 += 1;
            match state[target as usize] {
                1 => {
                    let begin = positions[target as usize] as usize;
                    let mut cycle = stack[begin..]
                        .iter()
                        .map(|&(node, _)| ids[node as usize])
                        .collect::<Vec<_>>();
                    cycle.push(ids[target as usize]);
                    return Some(cycle);
                }
                2 => {}
                _ => {
                    positions[target as usize] = stack.len() as u32;
                    state[target as usize] = 1;
                    stack.push((target, 0));
                }
            }
        }
    }
    None
}

struct Corpus {
    path: PathBuf,
    bytes: usize,
    sha256: String,
}

fn build_corpus(workdir: &Path) -> anyhow::Result<Corpus> {
    let path = workdir.join("corpus.json");
    std::fs::write(&path, agent_recording_corpus().as_bytes())?;
    let bytes = std::fs::read(&path)?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    Ok(Corpus {
        path,
        bytes: bytes.len(),
        sha256,
    })
}

/// The prompt body the per-format receipt uses, so content is comparable.
const PROMPT: &str = "Summarize the failing test, name the function it exercises, and state the \
single smallest edit that would make it pass without changing unrelated behavior.";

/// A Mini-SWE-Agent recording with one model call per node.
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

/// Stable 64-bit FNV-1a fold over the loaded graph content.
fn checksum(bundle: &GraphInputBundle) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut fold = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut header = String::new();
    let _ = write!(
        header,
        "{}|{}|{}|",
        bundle.metadata.format, bundle.metadata.root_count, bundle.metadata.node_count
    );
    fold(header.as_bytes());
    for program in &bundle.programs {
        let canonical = serde_json::to_string(&program.profiling.graph).unwrap_or_default();
        fold(canonical.as_bytes());
    }
    hash
}
