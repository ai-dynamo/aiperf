// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `generated_agent` graph source through the built-in adapter resolver.
//!
//! Covers the eager-planning contract at the runtime boundary: the vendored
//! profiles inspect, hostile profiles are refused before any tree is lowered,
//! and a lowered join node fires only once its latest predecessor has finished
//! plus the planned dependency delay, measured on the virtual clock.
//!
//! The run-wide eager bound is exercised here through the over-bound fixture
//! rather than through `diurnal-8h.toml`. That profile's plan fits the shipped
//! bound -- it stores 2.35 Gi unique prompt tokens against an 8 Gi bound -- but
//! planning it peaked at about 107 GiB resident (about 46 bytes per stored
//! token), which is not something a test process should allocate. The
//! bound's own refusal is pinned by the over-bound fixture at the CLI boundary
//! and by `aiperf_workloads::graph::generated_agent`'s unit tests.

#[path = "../../../benches/input/support/generated_profile.rs"]
mod generated_profile;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::graph::model::{END_NODE_ID, START_NODE_ID};
use aiperf_core::model::metrics::Phase;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::execution::LocalGraphTraceExecutionBackend;
use aiperf_workloads::graph::materialize::{GraphPrompt, SegmentItemsMaterializer};
use aiperf_workloads::graph::sink::{GraphReply, GraphSink, TraceSubphase};
use aiperf_workloads::input::graph_input::{
    BuiltinRunnerGraphInputAdapterResolver, PreparedRunnerGraphInput,
    prepare_local_graph_inspection_input,
};
use anyhow::Result;
use async_trait::async_trait;

const FORMAT: &str = "generated_agent";

/// A profile whose trees are small but always spawn a blocking swarm, so the
/// parent's next turn is a fan-in over every child's final request.
///
/// The swarm action, not the subagent action, is what fans out: both this port
/// and the oracle request exactly one child for `NextAction::Subagent` and
/// sample `fanout` only for `NextAction::Swarm`. A profile with
/// `subagent_probability = 1.0` and `swarm_probability = 0.0` therefore lowers
/// no fan-in at all.
const JOIN_PROFILE: &str = r#"schema_version = 5
seed = 11

[load]
num_sessions = 3
concurrent_sessions = 1

[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "uniform", min = 10, max = 20 }
output_tokens = { kind = "fixed", value = 8 }

[tokens]
block_size = 16
system_prefix_tokens = { kind = "fixed", value = 32 }
tool_catalog_tokens = { kind = "fixed", value = 32 }
repository_tokens = { kind = "fixed", value = 16 }
session_tokens = { kind = "fixed", value = 16 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096

[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 1.0
completion_probability = 0.0

[subagents]
max_depth = 1
turns = { kind = "uniform", min = 1, max = 3 }
fanout = { kind = "fixed", value = 3 }
spawn_delay_ms = { kind = "uniform", min = 1, max = 5 }
blocking_probability = 1.0
"#;

/// A minimal valid profile; hostile variants are derived from it.
const BASE_PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
num_sessions = 2
concurrent_sessions = 1
[trajectory]
turns = { kind = "fixed", value = 2 }
think_time_ms = { kind = "fixed", value = 5 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
"#;

fn vendored_profile(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../profiles/agent")
        .join(name)
}

fn write_profile(dir: &tempfile::TempDir, name: &str, text: &str) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, text).expect("write profile");
    path
}

async fn inspect(path: &Path) -> Result<PreparedRunnerGraphInput> {
    let tokenizer = TiktokenTokenizer::builtin();
    prepare_local_graph_inspection_input(
        &BuiltinRunnerGraphInputAdapterResolver::new(),
        path,
        FORMAT,
        &tokenizer as &dyn TextTokenizer,
        "chat",
        None,
        0,
    )
    .await
}

#[test]
fn whole_load_bench_uses_synthetic_profile_only_without_an_override() {
    let profile = generated_profile::load_profile(None, || BASE_PROFILE.to_owned()).unwrap();
    assert_eq!(profile.text, BASE_PROFILE);
    assert_eq!(profile.source, serde_json::json!({"kind": "synthetic"}));
}

#[test]
fn whole_load_bench_refuses_unreadable_profile_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.toml");
    let invalid_utf8 = dir.path().join("invalid.toml");
    std::fs::write(&invalid_utf8, [0xff]).unwrap();
    let oversized = dir.path().join("oversized.toml");
    std::fs::write(&oversized, vec![b'#'; 1024 * 1024 + 1]).unwrap();
    let directory = dir.path().to_path_buf();
    for path in [&missing, &invalid_utf8, &oversized, &directory] {
        let error = generated_profile::load_profile(Some(path), || {
            panic!("an explicit override must never fall back to synthetic input")
        })
        .err()
        .expect("invalid override must fail");
        assert!(format!("{error:#}").contains("AIPERF_GENAGENT_BENCH_PROFILE"));
    }
}

#[cfg(unix)]
#[test]
fn whole_load_bench_refuses_symlinked_profile_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let target = write_profile(&dir, "profile.toml", BASE_PROFILE);
    let link = dir.path().join("link.toml");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(generated_profile::load_profile(Some(&link), || unreachable!()).is_err());
}

#[tokio::test]
async fn whole_load_bench_records_the_profile_source_and_loads_its_exact_bytes() {
    let source = tempfile::tempdir().unwrap();
    let source_path = write_profile(&source, "original.toml", BASE_PROFILE);
    let profile = generated_profile::load_profile(Some(&source_path), || unreachable!()).unwrap();
    assert_eq!(profile.text, BASE_PROFILE);
    assert_eq!(
        profile.source,
        serde_json::json!({
            "kind": "profile",
            "path": std::path::absolute(&source_path).unwrap().display().to_string(),
        })
    );
    let workdir = tempfile::tempdir().unwrap();
    let copy = write_profile(&workdir, "profile.toml", &profile.text);
    assert_ne!(
        copy, source_path,
        "receipt source must not be the workdir copy"
    );
    let prepared = inspect(&copy).await.unwrap();
    assert_eq!(prepared.bundle.metadata.format, FORMAT);
    assert_eq!(prepared.bundle.programs.len(), 2);
}

async fn assert_vendored_profile_inspects(name: &str) {
    let prepared = inspect(&vendored_profile(name))
        .await
        .unwrap_or_else(|error| panic!("{name} must inspect: {error:#}"));
    assert_eq!(prepared.bundle.metadata.format, FORMAT, "{name}");
    assert!(!prepared.bundle.programs.is_empty(), "{name}");
    assert_eq!(
        prepared.bundle.metadata.root_count,
        prepared.bundle.programs.len(),
        "{name}"
    );
}

#[tokio::test]
async fn vendored_claude_code_profile_inspects() {
    assert_vendored_profile_inspects("claude-code.toml").await;
}

#[tokio::test]
async fn vendored_codex_profile_inspects() {
    assert_vendored_profile_inspects("codex.toml").await;
}

/// `swe-bench.toml` exercises a nonzero restart delay between a stream's
/// sessions.
#[tokio::test]
async fn vendored_swe_bench_profile_inspects() {
    assert_vendored_profile_inspects("swe-bench.toml").await;
}

async fn assert_refused(text: &str, expected: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_profile(&dir, "profile.toml", text);
    let error = match inspect(&path).await {
        Ok(_) => panic!("profile must be refused (expected {expected:?}):\n{text}"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains(expected),
        "expected {expected:?} in refusal: {error}"
    );
}

#[tokio::test]
async fn the_base_profile_is_accepted() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_profile(&dir, "profile.toml", BASE_PROFILE);
    let prepared = inspect(&path).await.expect("base profile inspects");
    assert_eq!(prepared.bundle.programs.len(), 2);
}

#[cfg(unix)]
#[tokio::test]
async fn a_symlinked_profile_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let target = write_profile(&dir, "target.toml", BASE_PROFILE);
    let link = dir.path().join("link.toml");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");
    let Err(error) = inspect(&link).await else {
        panic!("symlink refused");
    };
    let error = format!("{error:#}");
    assert!(error.contains("reading generated_agent profile"), "{error}");
}

#[tokio::test]
async fn a_profile_over_one_mebibyte_is_refused() {
    let mut text = String::from(BASE_PROFILE);
    text.push_str(&format!("# {}\n", "x".repeat(1024 * 1024)));
    assert_refused(&text, "reading generated_agent profile").await;
}

#[tokio::test]
async fn non_finite_numbers_are_refused() {
    for value in ["nan", "inf", "-inf"] {
        assert_refused(
            &format!("{BASE_PROFILE}[behavior]\ntool_probability = {value}\n"),
            "tool_probability",
        )
        .await;
    }
    assert_refused(
        &BASE_PROFILE.replace(
            "think_time_ms = { kind = \"fixed\", value = 5 }",
            "think_time_ms = { kind = \"log_normal\", median = nan, sigma = 1.0, min = 1, max = 9 }",
        ),
        "finite",
    )
    .await;
}

#[tokio::test]
async fn an_unknown_field_is_refused() {
    assert_refused(&format!("{BASE_PROFILE}surprise = 1\n"), "surprise").await;
}

#[tokio::test]
async fn retired_schema_versions_are_refused() {
    for version in ["3", "4"] {
        assert_refused(
            &BASE_PROFILE.replace("schema_version = 5", &format!("schema_version = {version}")),
            "schema",
        )
        .await;
    }
}

/// A profile may lower the caps but never raise them: `[limits]` is a ceiling
/// the operator declares, and the planner refuses one above the built-in cap
/// rather than honouring it. The declared values are derived from the effective
/// caps, so a fixture cannot silently stop exercising the refusal when a default
/// moves.
#[tokio::test]
async fn limits_above_the_caps_are_refused() {
    let limits = aiperf_workloads::graph::generated_agent::limits().expect("limits");
    assert_refused(
        &format!(
            "{BASE_PROFILE}[limits]\nmax_nodes = {}\n",
            limits.max_nodes + 1
        ),
        "max_nodes",
    )
    .await;
    assert_refused(
        &format!(
            "{BASE_PROFILE}[limits]\nmax_sessions = {}\n",
            limits.max_sessions + 1
        ),
        "max_sessions",
    )
    .await;
}

/// Virtual-time sink: records each request's dispatch and completion instant
/// and holds every request for a node-specific service time so that sibling
/// predecessors of a join finish at distinct instants.
struct TimingSink {
    clock: Rc<SimClock>,
    starts: RefCell<BTreeMap<String, i64>>,
    finishes: RefCell<BTreeMap<String, i64>>,
}

impl TimingSink {
    fn service_ns(&self, node_id: &str) -> i64 {
        let spread = node_id
            .bytes()
            .fold(0_i64, |acc, byte| (acc * 31 + i64::from(byte)) % 997);
        1_000_000 + spread * 7_000
    }
}

#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for TimingSink {
    async fn dispatch(
        &self,
        node_id: &str,
        _prompt: GraphPrompt,
        _max_tokens: Option<usize>,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        self.starts
            .borrow_mut()
            .insert(node_id.to_owned(), self.clock.now_ns());
        on_first_token();
        self.clock.clone().sleep(self.service_ns(node_id)).await;
        self.finishes
            .borrow_mut()
            .insert(node_id.to_owned(), self.clock.now_ns());
        Ok(GraphReply::from_text(format!("[{node_id}] ok")))
    }
}

/// Joins fire at the latest predecessor's finish plus the planned dependency
/// delay: never earlier, and not merely after the first predecessor.
///
/// A plain test: `SimClock::drive` owns and drops its own runtime, which tokio
/// forbids inside an async context, so inspection runs on a separate
/// current-thread runtime that is dropped before any tree is driven.
///
/// The tree is driven through `execute_static_trace`, the entry point a real
/// run uses. `execute_static_trace_result` is deliberately not used: it refuses
/// any plan declaring `unused_output` channels, and this lowering declares them
/// by construction. `emit_node_inputs` emits only static `Seg` prompt programs
/// -- no node's prompt splices a channel, and successors reference predecessor
/// outputs only as count-gated readiness inputs -- so every node's reply
/// channel is proven unread and the executor keeps readiness accounting while
/// retaining no reply bytes. A channel snapshot is therefore not observable for
/// these trees, and this test reads join timing from the sink instead.
#[test]
fn join_fan_in_waits_for_the_latest_predecessor_plus_its_delay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_profile(&dir, "join.toml", JOIN_PROFILE);
    let prepared = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("inspection runtime")
        .block_on(inspect(&path))
        .expect("join profile inspects");

    let mut joins_checked = 0_usize;
    let mut latest_was_decisive = 0_usize;
    for program in &prepared.bundle.programs {
        let plan = program.profiling.clone();
        let graph = plan.graph.clone();
        let clock = Rc::new(SimClock::new());
        let sink = Rc::new(TimingSink {
            clock: clock.clone(),
            starts: RefCell::default(),
            finishes: RefCell::default(),
        });
        let backend = LocalGraphTraceExecutionBackend::new(
            clock.clone(),
            Rc::new(SegmentItemsMaterializer::new(
                prepared.bundle.segments.clone(),
            )),
            sink.clone(),
        );
        let result = RefCell::new(None);
        let outcome = clock.clone().drive(Box::pin(async {
            *result.borrow_mut() = Some(
                backend
                    .execute_static_trace(plan, Phase::Profiling, TraceSubphase::Profiling, None)
                    .await,
            );
        }));
        assert!(!outcome.deadlocked, "generated tree deadlocked");
        result
            .borrow_mut()
            .take()
            .expect("driven body completed")
            .expect("generated tree executes");

        let starts = sink.starts.borrow();
        let finishes = sink.finishes.borrow();
        assert_eq!(
            starts.len(),
            graph.llm_node_count(),
            "every planned request is dispatched exactly once"
        );
        for target in graph.nodes.keys() {
            let incoming = graph
                .edges
                .iter()
                .filter(|edge| {
                    &edge.target == target
                        && edge.source != START_NODE_ID
                        && edge.source != END_NODE_ID
                })
                .collect::<Vec<_>>();
            if incoming.len() < 2 {
                continue;
            }
            let gates = incoming
                .iter()
                .map(|edge| {
                    let delay_us = edge
                        .delay_after_predecessor_us
                        .expect("generated edges carry a completion delay");
                    finishes[&edge.source] + (delay_us * 1_000.0) as i64
                })
                .collect::<Vec<_>>();
            let latest = gates.iter().copied().max().expect("two gates");
            let earliest = gates.iter().copied().min().expect("two gates");
            let start = starts[target];
            assert!(
                start >= latest,
                "join {target} started at {start} before its latest gate {latest}"
            );
            assert!(
                start - latest <= 1_000,
                "join {target} started {} ns after its latest gate",
                start - latest
            );
            joins_checked += 1;
            if latest > earliest {
                latest_was_decisive += 1;
            }
        }
    }
    assert!(joins_checked > 0, "the join profile must lower a fan-in");
    assert!(
        latest_was_decisive > 0,
        "at least one join must have predecessors finishing at distinct instants"
    );
}
