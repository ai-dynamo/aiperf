// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Attribution receipt for the graph execution boundary's outside-span share.
//!
//! `cargo bench -p aiperf-workloads --bench input_graph_outside_span -- \
//!   --format <name> --samples <n> --workdir <dir>`
//!
//! One invocation measures one format. The measured region is the production
//! entry point [`load_execution_graph_input`], bracketed with `Instant`, with
//! the product `DatasetLoadTimingRecorder` attached so the adapter's
//! `graph_input_load` span is recorded. The difference between the two is the
//! work the boundary does outside the adapter span: resolver selection, the
//! discriminator decode, and the post-adapter `validate_lowered_bundle` pass.
//!
//! # Attribution, not assertion
//!
//! The receipt that motivates this bench attributes that difference to
//! `validate_lowered_bundle` and resolver setup. This bench re-derives it: after
//! the measured load it re-runs the validator's own public facets
//! (`validate_detailed`, `validate_structure`, `validate_timing`,
//! `validate_programs`) on the exact graph the load produced, and reports their
//! medians. Those re-runs are warm and therefore label themselves as
//! wrapper-measured shares of the same work, not as the boundary's own timing.
//!
//! `checksum` folds the loaded content so two builds can be proven to produce
//! the same graph.
//!
//! # Formats
//!
//! `--format` accepts every format whose boundary pass is `Unchecked`, which is
//! exactly the set this bench targets: `agent_recording`, `dag_jsonl` and
//! `generated_agent`. Each generator writes the same 2000-node corpus the
//! per-format receipt uses, so the three rows are comparable.
//!
//! # Exit status
//!
//! A receipt is printed to stdout and the process exits 0. A failure prints the
//! diagnostic as one JSON object to stderr and exits 1, so an exit-status-driven
//! runner cannot accept a failed measurement as a result.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::validate::validate_detailed;
use aiperf_core::model::graph::validate::validate_programs;
use aiperf_core::model::graph::validate::validate_structure;
use aiperf_core::model::graph::validate::validate_timing;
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

/// Repeats for each facet re-run; the median is reported.
const FACET_REPS: usize = 5;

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
    let workdir = workdir.expect("--workdir is required");
    std::fs::create_dir_all(&workdir).expect("create the corpus work directory");

    match run(&format, &workdir, samples) {
        Ok(receipt) => println!("{receipt}"),
        Err(error) => {
            // The diagnostic is kept, but it goes to stderr and the process
            // fails: a runner that reads only the exit status must not be able
            // to accept a run that produced no receipt.
            eprintln!(
                "{}",
                json!({"format": format, "error": format!("{error:#}")})
            );
            std::process::exit(1);
        }
    }
}

fn run(format: &str, workdir: &Path, samples: usize) -> anyhow::Result<serde_json::Value> {
    let corpus = build_corpus(format, workdir)?;
    let mut authored = json!({
        "type": "file",
        "format": format,
        "path": corpus.path.display().to_string(),
        "sampling": "sequential",
    });
    if format == "generated_agent" {
        // `aiperf profile` always mints a run nonce and the adapter refuses a
        // `Run`-mode load without one. A fixed nonce keeps the plan identity —
        // and therefore the checksum — reproducible across processes.
        authored["options"] = json!({"execution_nonce": GENERATED_AGENT_NONCE});
    }
    let raw = RawValue::from_string(authored.to_string()).expect("authored input is valid JSON");

    let tokenizer = TiktokenTokenizer::builtin();
    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("benchmark runtime");

    // One discarded warmup, then the measured samples.
    let warmup = measure(&runtime, &resolver, &raw, &tokenizer, format)?;
    let mut measured = Vec::with_capacity(samples);
    for _ in 0..samples {
        measured.push(measure(&runtime, &resolver, &raw, &tokenizer, format)?);
    }
    let checksums: std::collections::BTreeSet<&str> = measured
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
        "format": format,
        "nodes": measured[0].nodes,
        "roots": measured[0].roots,
        "edges": measured[0].edges,
        "programs": measured[0].programs,
        "target_nodes": TARGET_NODES,
        "corpus_bytes": corpus.bytes,
        "corpus_sha256": corpus.sha256,
        "phase_names": measured[0].phase_names,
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
    phase_names: Vec<String>,
    timing_collected: bool,
    checksum: String,
    facet_detailed_ns: u64,
    facet_structure_ns: u64,
    facet_timing_ns: u64,
    facet_programs_ns: u64,
}

impl Sample {
    fn to_json(&self) -> serde_json::Value {
        json!({
            "wall_ns": self.wall_ns,
            "load_ns": self.load_ns,
            "outside_ns": self.load_ns.map(|load| self.wall_ns.saturating_sub(load)),
            "facet_detailed_ns": self.facet_detailed_ns,
            "facet_structure_ns": self.facet_structure_ns,
            "facet_timing_ns": self.facet_timing_ns,
            "facet_programs_ns": self.facet_programs_ns,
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

    // Warm re-runs of the validator's own public facets on the exact graph the
    // load produced. These are wrapper-measured: they run after the load, on a
    // warm cache, so they are a share of the same work rather than a
    // reproduction of the boundary's own interval.
    let mut detailed = Vec::with_capacity(FACET_REPS);
    let mut structure = Vec::with_capacity(FACET_REPS);
    let mut timing = Vec::with_capacity(FACET_REPS);
    let mut programs = Vec::with_capacity(FACET_REPS);
    let mut edges = 0_u64;
    for program in &prepared.bundle.programs {
        for plan in std::iter::once(&program.profiling).chain(program.warmup.as_ref()) {
            let graph = &plan.graph;
            edges = edges.max(graph.edges.len() as u64);
            for _ in 0..FACET_REPS {
                let start = Instant::now();
                let issues = validate_detailed(graph);
                detailed.push(nanos(start));
                std::hint::black_box(issues.len());

                let start = Instant::now();
                let issues = validate_structure(graph);
                structure.push(nanos(start));
                std::hint::black_box(issues.len());

                let start = Instant::now();
                let issues = validate_timing(graph);
                timing.push(nanos(start));
                std::hint::black_box(issues.len());

                let start = Instant::now();
                let issues = validate_programs(graph);
                programs.push(nanos(start));
                std::hint::black_box(issues.len());
            }
        }
    }

    Ok(Sample {
        wall_ns,
        load_ns,
        nodes: prepared.bundle.metadata.node_count as u64,
        roots: prepared.bundle.metadata.root_count as u64,
        edges,
        programs: prepared.bundle.programs.len() as u64,
        phase_names: timings
            .phase_names()
            .into_iter()
            .map(str::to_owned)
            .collect(),
        timing_collected: timings.timing_collected,
        checksum: format!("{:016x}", checksum(&prepared.bundle)),
        facet_detailed_ns: median(detailed),
        facet_structure_ns: median(structure),
        facet_timing_ns: median(timing),
        facet_programs_ns: median(programs),
    })
}

fn nanos(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn median(mut values: Vec<u64>) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}

struct Corpus {
    path: PathBuf,
    bytes: usize,
    sha256: String,
}

fn build_corpus(format: &str, workdir: &Path) -> anyhow::Result<Corpus> {
    let (name, text) = match format {
        "agent_recording" => ("corpus.json", agent_recording_corpus()),
        "dag_jsonl" => ("corpus.dag.jsonl", dag_jsonl_corpus()),
        "generated_agent" => ("profile.toml", generated_agent_corpus()),
        other => anyhow::bail!(
            "no corpus generator for graph format {other:?}; supported formats are \
             agent_recording, dag_jsonl and generated_agent"
        ),
    };
    let path = workdir.join(name);
    std::fs::write(&path, text.as_bytes())?;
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

/// The fixed run identity a `generated_agent` load plans under.
///
/// The adapter refuses a `Run`-mode load with no `execution_nonce`, and the
/// native parent mints a fresh one per run. A bench is one run repeated, so a
/// constant nonce is what makes the plan — and its checksum — reproducible.
const GENERATED_AGENT_NONCE: &str = "6f1c2f9a-0f4b-4a1e-9d3c-2b7e5a8c4d10";

/// One `dag_jsonl` session with one user turn per node, newline-terminated.
fn dag_jsonl_corpus() -> String {
    let turns: Vec<serde_json::Value> = (0..TARGET_NODES)
        .map(|index| {
            json!({
                "messages": [{"role": "user", "content": format!("{PROMPT} Turn {index}.")}],
            })
        })
        .collect();
    let document = json!({"session_id": "bench-session", "turns": turns});
    // `dag_jsonl` is a JSONL source: one document per line, newline-terminated.
    format!("{document}\n")
}

/// A `generated_agent` profile planning one 2000-turn session with no tools.
fn generated_agent_corpus() -> String {
    format!(
        "schema_version = 5\n\
         seed = 42\n\
         \n\
         [load]\n\
         num_sessions = 1\n\
         concurrent_sessions = 1\n\
         \n\
         [trajectory]\n\
         turns = {{ kind = \"fixed\", value = {TARGET_NODES} }}\n\
         think_time_ms = {{ kind = \"fixed\", value = 1 }}\n\
         output_tokens = {{ kind = \"fixed\", value = 8 }}\n\
         \n\
         [tokens]\n\
         system_prefix_tokens = {{ kind = \"fixed\", value = 0 }}\n\
         tool_catalog_tokens = {{ kind = \"fixed\", value = 0 }}\n\
         repository_tokens = {{ kind = \"fixed\", value = 0 }}\n\
         session_tokens = {{ kind = \"fixed\", value = 8 }}\n\
         user_tokens = {{ kind = \"fixed\", value = 8 }}\n\
         context_window_tokens = 196000\n\
         \n\
         [behavior]\n\
         tool_probability = 0.0\n\
         parallel_tool_probability = 0.0\n\
         subagent_probability = 0.0\n\
         swarm_probability = 0.0\n\
         completion_probability = 0.0\n\
         \n\
         [compaction]\n\
         trigger_fraction = 0.9\n\
         \n\
         [subagents]\n\
         max_depth = 0\n"
    )
}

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
