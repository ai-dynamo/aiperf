// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract coverage for recorded-agent replay across distributed partitions.

use std::collections::BTreeSet;

use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::graph::recorded_agent::RecordedCorpusDigest;
use aiperf_workloads::graph::supplement::{
    GraphSupplementError, GraphWorkerGroupPreflightBarrier, GraphWorkerGroupSupplement,
    PlannedReplayTraceInstance, ReplayBackendIdentity, TraceTerminalSupplement,
    merge_graph_worker_group_supplements,
};
use serde_json::{Value, json};
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputContext,
    aiperf_workloads::input::graph_input::GraphInputExecutionPolicy,
    aiperf_workloads::input::graph_input::PreparedRunnerGraphInput,
    aiperf_workloads::input::graph_input::prepare_recorded_agent_worker_group_assignment_plan,
    aiperf_workloads::input::graph_input::recorded_corpus_digest,
};

fn hermes_trace() -> Value {
    json!({
        "config": "sanitized-config",
        "model": "sanitized-model",
        "hardware": "sanitized-hardware",
        "engine": "sanitized-engine",
        "harness": "sanitized-harness",
        "task_id": "sanitized-task",
        "trial": 1,
        "tools": [{"type": "function", "function": {"name": "must-stay-inert"}}],
        "turns": [{
            "prompt_tokens": 3,
            "uncached_prompt_tokens": 3,
            "completion_tokens": 4,
            "input_messages": [{"role": "system", "content": "sanitized system"}],
            "output_message": {"role": "assistant", "content": "sanitized response"},
            "prefill_s": 0.125,
            "decode_s": 0.25
        }],
        "totals": {
            "prompt_tokens_peak": 3,
            "uncached_prompt_tokens": 3,
            "completion_tokens": 4,
            "prefill_s": 0.125,
            "decode_s": 0.25,
            "total_s": 0.375
        }
    })
}

fn request_replay_dataset(path: &std::path::Path) -> Value {
    json!({
        "type": "file",
        "format": "agent_recording",
        "path": path,
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
    })
}

fn profiling_phase() -> PhaseSpec {
    serde_json::from_value(json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 1,
        "sessions": 1
    }))
    .expect("phase decodes")
}

fn trace(trace_id: &str, worker_id: usize) -> TraceTerminalSupplement {
    TraceTerminalSupplement::new(
        "run".into(),
        format!("trajectory-{trace_id}"),
        trace_id.into(),
        worker_id,
        "recorded_replay",
    )
}

#[test]
fn merge_rejects_missing_duplicate_or_unknown_backend_supplement() {
    let expected = BTreeSet::from([
        PlannedReplayTraceInstance::new(0, "trajectory-one", "one"),
        PlannedReplayTraceInstance::new(0, "trajectory-two", "two"),
    ]);
    let missing = GraphWorkerGroupSupplement::new(0, vec![trace("one", 0)], BTreeSet::new());
    assert!(matches!(
        merge_graph_worker_group_supplements(&expected, [missing]),
        Err(GraphSupplementError::MissingTrace { .. })
    ));

    let duplicate = GraphWorkerGroupSupplement::new(
        0,
        vec![trace("one", 0), trace("one", 0), trace("two", 1)],
        BTreeSet::new(),
    );
    assert!(matches!(
        merge_graph_worker_group_supplements(&expected, [duplicate]),
        Err(GraphSupplementError::DuplicateTrace { .. })
    ));

    let mut identities = BTreeSet::new();
    identities.insert(ReplayBackendIdentity::from_wire("remote:unknown"));
    let unknown =
        GraphWorkerGroupSupplement::new(0, vec![trace("one", 0), trace("two", 1)], identities);
    assert!(matches!(
        merge_graph_worker_group_supplements(&expected, [unknown]),
        Err(GraphSupplementError::UnknownBackend { .. })
    ));
}

#[test]
fn merge_matches_controller_plan_without_runtime_run_identity() {
    let expected = BTreeSet::from([PlannedReplayTraceInstance::new(3, "trajectory-one", "one")]);
    let terminal = TraceTerminalSupplement::new(
        "runtime-origin-minted-after-start".into(),
        "trajectory-one".into(),
        "one".into(),
        4,
        "recorded_replay",
    )
    .with_planned_identity(PlannedReplayTraceInstance::new(3, "trajectory-one", "one"));
    let worker_group = GraphWorkerGroupSupplement::new(3, vec![terminal], BTreeSet::new())
        .with_expected_traces(expected.clone());

    let merged = merge_graph_worker_group_supplements(&expected, [worker_group])
        .expect("controller-planned identity must match without the runtime run identity");
    let [folded] = merged.traces.as_slice() else {
        panic!("exactly one trace expected: {:?}", merged.traces);
    };
    assert_eq!(folded.trace_id, "one");
    assert_eq!(folded.trajectory_id, "trajectory-one");
    assert_eq!(folded.worker_id, 4);
    assert_eq!(
        folded.planned_identity,
        Some(PlannedReplayTraceInstance::new(3, "trajectory-one", "one"))
    );
}

#[test]
fn planned_identity_preserves_original_worker_group_assignment() {
    let expected = BTreeSet::from([
        PlannedReplayTraceInstance::new(0, "trajectory-one", "one"),
        PlannedReplayTraceInstance::new(1, "trajectory-two", "two"),
    ]);
    let traces = vec![
        trace("one", 0).with_planned_identity(PlannedReplayTraceInstance::new(
            0,
            "trajectory-one",
            "one",
        )),
        trace("two", 0).with_planned_identity(PlannedReplayTraceInstance::new(
            1,
            "trajectory-two",
            "two",
        )),
    ];
    let reporting = GraphWorkerGroupSupplement::new(7, traces, BTreeSet::new())
        .with_expected_traces(expected.clone());

    let merged = merge_graph_worker_group_supplements(&expected, [reporting])
        .expect("planned identities must merge under a different reporting worker group");
    let assignments: Vec<(&str, Option<&PlannedReplayTraceInstance>)> = merged
        .traces
        .iter()
        .map(|folded| (folded.trace_id.as_str(), folded.planned_identity.as_ref()))
        .collect();
    assert_eq!(
        assignments,
        [
            (
                "one",
                Some(&PlannedReplayTraceInstance::new(0, "trajectory-one", "one"))
            ),
            (
                "two",
                Some(&PlannedReplayTraceInstance::new(1, "trajectory-two", "two"))
            ),
        ],
        "worker group 7 reported both traces; each must keep its planned group (0 and 1)"
    );
}

#[tokio::test]
async fn worker_group_preflight_rejects_missing_docker_image_before_warmup() {
    let barrier = GraphWorkerGroupPreflightBarrier::new(1);
    barrier.report(
        0,
        Err("Docker image preflight failed: image not found".into()),
    );

    assert!(matches!(
        barrier.await_all().await,
        Err(GraphSupplementError::FailedPreflight {
            worker_group_id: 0,
            ..
        })
    ));
}

/// One Hermès trace with `call_count` recorded calls.
fn hermes_trace_with_calls(task_id: &str, call_count: usize) -> Value {
    let mut trace = hermes_trace();
    trace["task_id"] = json!(task_id);
    trace["turns"] = json!(
        (0..call_count)
            .map(|index| json!({
                "prompt_tokens": 3,
                "uncached_prompt_tokens": 3,
                "completion_tokens": 4,
                "input_messages": [{"role": "user", "content": format!("request-{index}")}],
                "output_message": {"role": "assistant", "content": format!("recorded-{index}")},
                "prefill_s": 0.125,
                "decode_s": 0.25
            }))
            .collect::<Vec<_>>()
    );
    trace["totals"]["uncached_prompt_tokens"] = json!(3 * call_count);
    trace["totals"]["completion_tokens"] = json!(4 * call_count);
    trace["totals"]["prefill_s"] = json!(0.125 * call_count as f64);
    trace["totals"]["decode_s"] = json!(0.25 * call_count as f64);
    trace["totals"]["total_s"] = json!(0.375 * call_count as f64);
    trace
}

/// A request-only source lowers to ordinary static single-call traces, so it
/// authors no recorded-agent replay assignment plan: it distributes like an
/// ordinary graph, whose traces partition by canonical ordinal.
#[test]
fn request_only_source_authors_no_recorded_agent_assignment_plan() {
    let temporary = tempfile::tempdir().unwrap();
    let directory = temporary.path().join("traces");
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(
        directory.join("a.json"),
        serde_json::to_vec(&hermes_trace_with_calls("a-task", 2)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        directory.join("b.json"),
        serde_json::to_vec(&hermes_trace_with_calls("b-task", 1)).unwrap(),
    )
    .unwrap();

    let assignment = prepare_recorded_agent_worker_group_assignment_plan(
        &request_replay_dataset(&directory),
        &[profiling_phase()],
        "chat",
        None,
        GraphInputExecutionPolicy::default(),
    )
    .expect("request-only source lowers through the graph route");
    assert!(assignment.is_none());
}

#[cfg(unix)]
#[test]
fn worker_group_preparation_rejects_symlinked_request_replay_source() {
    use std::os::unix::fs::symlink;

    let temporary = tempfile::tempdir().unwrap();
    let target = temporary.path().join("target.json");
    let source = temporary.path().join("trace.json");
    std::fs::write(&target, serde_json::to_vec(&hermes_trace()).unwrap()).unwrap();
    symlink(&target, &source).unwrap();

    let error = prepare_recorded_agent_worker_group_assignment_plan(
        &request_replay_dataset(&source),
        &[profiling_phase()],
        "chat",
        None,
        GraphInputExecutionPolicy::default(),
    )
    .err()
    .expect("worker-group source acquisition must reject symlinks");
    let error = format!("{error:#}");

    assert!(
        error.contains("symlink") || error.contains("regular file"),
        "{error}"
    );
}

/// Write a two-trace Hermès corpus directory and return it.
fn write_hermes_corpus(parent: &std::path::Path) -> std::path::PathBuf {
    let directory = parent.join("traces");
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(
        directory.join("a.json"),
        serde_json::to_vec(&hermes_trace_with_calls("a-task", 2)).unwrap(),
    )
    .unwrap();
    std::fs::write(
        directory.join("b.json"),
        serde_json::to_vec(&hermes_trace_with_calls("b-task", 1)).unwrap(),
    )
    .unwrap();
    directory
}

/// Load a dataset through the worker's graph-input route under a
/// controller-planned corpus digest, exactly as a worker group does.
fn load_with_planned_digest(
    dataset: &Value,
    expected: Option<RecordedCorpusDigest>,
) -> anyhow::Result<PreparedRunnerGraphInput> {
    let input = serde_json::value::to_raw_value(dataset).expect("dataset encodes");
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(
        BuiltinRunnerGraphInputAdapterResolver::new().load_for_endpoint_with_policy(
            &input,
            &GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: None,
                load_timing: None,
            },
            "chat",
            GraphInputExecutionPolicy {
                expected_recorded_corpus_digest: expected,
                ..GraphInputExecutionPolicy::default()
            },
        ),
    )
}

/// Two independent acquisitions of the same corpus agree, including from a
/// different absolute location: the digest carries no host path prefix,
/// timestamp, or iteration-order dependence.
#[test]
fn request_only_corpus_digest_is_stable_across_independent_acquisitions() {
    let first_root = tempfile::tempdir().unwrap();
    let second_root = tempfile::tempdir().unwrap();
    let first = write_hermes_corpus(first_root.path());
    let second = write_hermes_corpus(second_root.path());

    let planned = recorded_corpus_digest(&request_replay_dataset(&first))
        .unwrap()
        .expect("a request-only source has a corpus digest");
    let again = recorded_corpus_digest(&request_replay_dataset(&first))
        .unwrap()
        .expect("a request-only source has a corpus digest");
    let relocated = recorded_corpus_digest(&request_replay_dataset(&second))
        .unwrap()
        .expect("a request-only source has a corpus digest");

    assert_eq!(planned, again);
    assert_eq!(planned, relocated);
    assert_eq!(planned.to_string(), relocated.to_string());
}

/// A dataset with no request-only recorded corpus carries no digest, so
/// unrelated workloads are unaffected.
#[test]
fn only_request_only_recorded_sources_have_a_corpus_digest() {
    assert!(
        recorded_corpus_digest(&json!({"type": "file", "format": "single_turn", "path": "x"}))
            .unwrap()
            .is_none()
    );
    let mut graph = request_replay_dataset(std::path::Path::new("/does/not/exist"));
    graph["graph"]["source_format"] = json!("auto");
    assert!(
        recorded_corpus_digest(&graph).unwrap().is_none(),
        "a graph-lowered recorded-agent source is not read for a request-only digest"
    );
}

/// An unchanged corpus proceeds through lowering under the planned digest.
#[test]
fn request_only_corpus_matching_the_planned_digest_proceeds() {
    let root = tempfile::tempdir().unwrap();
    let corpus = write_hermes_corpus(root.path());
    let dataset = request_replay_dataset(&corpus);
    let planned = recorded_corpus_digest(&dataset).unwrap().unwrap();

    let prepared = load_with_planned_digest(&dataset, Some(planned))
        .expect("an unchanged corpus lowers under its planned digest");

    assert!(prepared.bundle.is_request_replay());
    assert_eq!(prepared.bundle.programs.len(), 3);
}

/// A corpus changed between controller planning and worker acquisition is
/// refused at lowering, naming the corpus and both digests and never its
/// content.
#[test]
fn request_only_corpus_changed_after_planning_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let corpus = write_hermes_corpus(root.path());
    let dataset = request_replay_dataset(&corpus);
    let planned = recorded_corpus_digest(&dataset).unwrap().unwrap();

    let mut changed = hermes_trace_with_calls("b-task", 1);
    changed["turns"][0]["input_messages"][0]["content"] = json!("worker-side secret edit");
    std::fs::write(corpus.join("b.json"), serde_json::to_vec(&changed).unwrap()).unwrap();
    let actual = recorded_corpus_digest(&dataset).unwrap().unwrap();
    assert_ne!(planned, actual, "a byte change must move the digest");

    let error = format!(
        "{:#}",
        load_with_planned_digest(&dataset, Some(planned))
            .expect_err("a changed corpus must fail closed")
    );

    assert!(
        error.contains("changed after controller planning"),
        "{error}"
    );
    assert!(error.contains(&planned.to_string()), "{error}");
    assert!(error.contains(&actual.to_string()), "{error}");
    assert!(error.contains("source_format=hermes"), "{error}");
    assert!(!error.contains("worker-side secret edit"), "{error}");
}

/// A planned digest on a source that is not a request-only corpus is refused
/// rather than silently ignored.
#[test]
fn planned_corpus_digest_on_a_graph_recorded_source_is_refused() {
    let mut dataset = request_replay_dataset(std::path::Path::new("/does/not/exist"));
    dataset["graph"]["source_format"] = json!("auto");

    let error = format!(
        "{:#}",
        load_with_planned_digest(&dataset, Some(RecordedCorpusDigest::from_bytes([3; 32])))
            .expect_err("a digest for a non-request-only source must fail closed")
    );

    assert!(
        error.contains("not a request-only recorded corpus"),
        "{error}"
    );
}

/// Assignments carry the original authored index of the profiling phase, not
/// its position among profiling phases.
#[test]
fn recorded_agent_assignment_plan_uses_original_profiling_phase_index() {
    let replay_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/recorded_agent_replay");
    let dataset = json!({
        "type": "file",
        "format": "agent_recording",
        "replay_root": replay_root,
        "path": "canonical_manifest.json"
    });
    let phases = [true, true, false]
        .into_iter()
        .enumerate()
        .map(|(index, excluded)| {
            serde_json::from_value(json!({
                "type": "concurrency",
                "name": format!("phase-{index}"),
                "exclude_from_results": excluded,
                "concurrency": 1,
                "sessions": 3
            }))
            .expect("phase decodes")
        })
        .collect::<Vec<PhaseSpec>>();
    let plan = prepare_recorded_agent_worker_group_assignment_plan(
        &dataset,
        &phases,
        "chat",
        None,
        GraphInputExecutionPolicy::default(),
    )
    .expect("manifest prepares a finite replay assignment plan")
    .expect("strict replay has recorded task assignments");
    let mut assigned = 0;
    for group in 0..2 {
        for assignment in plan.assignments(group, 2).unwrap() {
            assert!(
                assignment.trace_id.starts_with("phase-2::"),
                "{}",
                assignment.trace_id
            );
            assert_eq!(
                aiperf_core::model::graph::model::graph_trace_instance_template_id(
                    &assignment.trace_id
                ),
                assignment.template_trace_id.as_deref()
            );
            plan.task_facts(&assignment)
                .expect("original template resolves");
            assigned += 1;
        }
    }
    assert_eq!(assigned, 3, "every profiling session is assigned");
}
