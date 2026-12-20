// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Dry-run graph proof of the corpus-wide Weka nested timestamp basis.
//!
//! Upstream aiperf#1396 (`fix(dataset): resolve Weka nested timestamp basis
//! per corpus`) resolves one basis over the whole selected corpus and rewrites
//! every subagent child timestamp into root-trace absolute time before
//! lowering. These tests drive the native `aiperf profile --dry-run` binary
//! over authored two-trace corpora and read the exact sim-clock child firing
//! times out of `profile_export.jsonl`, keyed by `x_correlation_id`, so a
//! regression in the basis policy shows up as a wrong scheduled time rather
//! than a config-acceptance diff.

use crate::common;

use common::{
    assert_credits_balanced, assert_request_count, run, run_without_synthetic_input_tokens,
};
use serde_json::{Value, json};

/// Cache-block size authored into every fixture trace; `in` stays one block
/// per hash id so the loader's block accounting holds.
const BLOCK: u64 = 16;

/// One normal WEKA leaf starting at `t` seconds over `hashes`.
fn leaf(t: f64, hashes: &[u64]) -> Value {
    json!({
        "t": t,
        "type": "n",
        "model": "m",
        "in": BLOCK * hashes.len() as u64,
        "out": 4,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": "end_turn",
        "api_time": 0.05,
        "think_time": 0.0,
    })
}

/// One subagent marker at `t` seconds wrapping `inner` nested requests.
fn marker(t: f64, agent_id: &str, inner: Vec<Value>) -> Value {
    json!({
        "t": t,
        "type": "subagent",
        "agent_id": agent_id,
        "subagent_type": "Explore",
        "duration_ms": 100,
        "total_tokens": 100,
        "tool_use_count": 1,
        "status": "completed",
        "models": ["m"],
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": inner,
    })
}

/// One whole WEKA trace document.
fn trace(id: &str, requests: Vec<Value>) -> Value {
    json!({
        "id": id,
        "models": ["m"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": requests,
    })
}

/// The discriminating corpus: `sa`'s first inner request lands exactly on its
/// marker (absolute-looking anchor evidence), while `sb`'s inner request
/// precedes its marker (relative evidence). Under `auto` the corpus-wide
/// ordering heuristic resolves relative for every trace and warns about the
/// conflicting anchor evidence; an explicit `absolute` basis must reject the
/// pre-marker `sb` child.
fn relative_witness_corpus() -> Vec<Value> {
    vec![
        trace(
            "a-trace",
            vec![
                leaf(0.0, &[1]),
                marker(2.0, "sa", vec![leaf(2.0, &[2]), leaf(2.2, &[3])]),
            ],
        ),
        trace(
            "b-trace",
            vec![leaf(0.0, &[1]), marker(4.0, "sb", vec![leaf(0.5, &[2])])],
        ),
    ]
}

/// The absolute control corpus: identical markers, but every inner timestamp
/// is already root-absolute, so `absolute` leaves the timeline untouched and
/// `auto` finds no relative evidence at all.
fn absolute_corpus() -> Vec<Value> {
    vec![
        trace(
            "a-trace",
            vec![
                leaf(0.0, &[1]),
                marker(2.0, "sa", vec![leaf(2.0, &[2]), leaf(2.2, &[3])]),
            ],
        ),
        trace(
            "b-trace",
            vec![leaf(0.0, &[1]), marker(4.0, "sb", vec![leaf(4.5, &[2])])],
        ),
    ]
}

/// Write one `.jsonl` WEKA source holding `traces`, one document per line.
fn write_corpus(traces: &[Value]) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("corpus tempdir");
    let path = dir.path().join("corpus.jsonl");
    let mut body = String::new();
    for trace in traces {
        body.push_str(&serde_json::to_string(trace).expect("serialize trace"));
        body.push('\n');
    }
    std::fs::write(&path, body).expect("write corpus");
    (dir, path.display().to_string())
}

/// Replay `corpus` under graph semantics through the sim-clock dry run.
fn replay(corpus: &[Value], extra: &[&str]) -> common::Run {
    let (_guard, path) = write_corpus(corpus);
    let mut args = vec![
        "--input-file",
        path.as_str(),
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "graph",
        "--num-conversations",
        "2",
        "--concurrency",
        "1",
    ];
    args.extend_from_slice(extra);
    // File/trace datasets reject the harness's default synthetic ISL flags.
    run_without_synthetic_input_tokens(&args)
}

/// Sim-clock start of one node, keyed by its exact `x_correlation_id`.
fn start_ns(run: &common::Run, correlation_id: &str) -> i64 {
    run.artifacts
        .jsonl()
        .iter()
        .find(|record| record["metadata"]["x_correlation_id"] == correlation_id)
        .unwrap_or_else(|| panic!("no record with x_correlation_id {correlation_id}"))
        ["metadata"]["request_start_monotonic_ns"]
        .as_i64()
        .expect("request_start_monotonic_ns")
}

/// The exact canonical child offsets (ns) the corpus-wide basis must produce:
/// `sa_first` from the a-trace root to `sa:0`, `sa_gap` from `sa:0` to `sa:1`,
/// and `sb_first` from the b-trace root to `sb:0`. Within-trace deltas are
/// anchored at each trace's own root, so they hold at any concurrency.
///
/// The expected values are exactly the canonical basis offsets. A `weka_trace`
/// file promotes to a `fixed_schedule` phase by type, and a fixed
/// schedule replays each node at its recorded absolute start: the graph
/// runtime's completion-edge pacing (`canonical_gap - api_time + sim service`)
/// belongs to the source-owned timing path (`--no-fixed-schedule`), not to the
/// promoted timeline. A 4.0s canonical offset therefore fires 4_000_000_000ns
/// after the trace root, and the 200ms sa:0->sa:1 gap stays 200_000_000ns.
///
/// `b-trace` is the second conversation, so its records carry `instance-1`.
fn assert_child_offsets(run: &common::Run, sa_first: i64, sa_gap: i64, sb_first: i64) {
    let a_root = start_ns(run, "phase-0::a-trace::instance-0:a-trace:0");
    let sa0 = start_ns(run, "phase-0::a-trace::instance-0:sa:0");
    let sa1 = start_ns(run, "phase-0::a-trace::instance-0:sa:1");
    let b_root = start_ns(run, "phase-0::b-trace::instance-1:b-trace:0");
    let sb0 = start_ns(run, "phase-0::b-trace::instance-1:sb:0");
    assert_eq!(sa0 - a_root, sa_first, "sa:0 offset from its root");
    assert_eq!(sa1 - sa0, sa_gap, "sa:1 offset from sa:0");
    assert_eq!(sb0 - b_root, sb_first, "sb:0 offset from its root");
}

/// `auto` resolves the mixed corpus to relative, shifts every pre-marker
/// child into marker-relative time, and warns about the anchor evidence.
#[test]
fn auto_basis_resolves_relative_and_shifts_children_corpus_wide() {
    let run = replay(&relative_witness_corpus(), &[]);
    run.assert_success();
    assert_request_count(&run, 5, "two roots plus three children").expect("all nodes execute");
    assert_credits_balanced(&run).expect("graph credits balance");
    // Relative: sa's children fire at canonical marker + inner (4.0s, 4.2s
    // after the a-trace root) and sb's child at 4.5s after the b-trace root.
    // The promoted fixed schedule replays those recorded instants verbatim.
    assert_child_offsets(&run, 4_000_000_000, 200_000_000, 4_500_000_000);
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains("Weka nested timestamp basis 'relative'"),
        "missing basis provenance:\n{diagnostics}"
    );
    assert!(
        diagnostics.contains(
            "Auto-selected relative Weka timestamps while also finding absolute-looking anchor \
             evidence"
        ),
        "missing conflict warning:\n{diagnostics}"
    );
    assert!(
        diagnostics.contains(
            "Trace 'a-trace' in WEKA source, subagent 'sa' (marker=2.0, first_inner=2.0)"
        ),
        "conflict warning must name the anchor evidence:\n{diagnostics}"
    );
}

/// An explicit `relative` basis produces the identical shift with configured
/// provenance and no auto-heuristic conflict warning.
#[test]
fn explicit_relative_basis_shifts_children_without_the_heuristic_warning() {
    let run = replay(
        &relative_witness_corpus(),
        &["--weka-nested-timestamp-basis", "relative"],
    );
    run.assert_success();
    assert_child_offsets(&run, 4_000_000_000, 200_000_000, 4_500_000_000);
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics
            .contains("Weka nested timestamp basis 'relative' (basis was explicitly configured)"),
        "missing configured-basis provenance:\n{diagnostics}"
    );
    assert!(
        !diagnostics.contains("Auto-selected relative Weka timestamps"),
        "an explicit basis must not emit the auto-heuristic conflict warning:\n{diagnostics}"
    );
}

/// `auto` on the already-absolute corpus finds no pre-marker child and keeps
/// the authored absolute timeline.
#[test]
fn auto_basis_resolves_absolute_when_no_child_precedes_its_marker() {
    let run = replay(&absolute_corpus(), &[]);
    run.assert_success();
    // Absolute: the authored 2.0s / 2.2s / 4.5s canonical offsets survive
    // unshifted: the promoted fixed schedule fires each recorded instant.
    assert_child_offsets(&run, 2_000_000_000, 200_000_000, 4_500_000_000);
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains("Weka nested timestamp basis 'absolute'"),
        "missing basis provenance:\n{diagnostics}"
    );
}

/// On the already-absolute corpus the explicit `absolute` basis leaves every
/// authored timestamp in place, with configured provenance.
#[test]
fn explicit_absolute_basis_preserves_absolute_children() {
    let run = replay(
        &absolute_corpus(),
        &["--weka-nested-timestamp-basis", "absolute"],
    );
    run.assert_success();
    assert_child_offsets(&run, 2_000_000_000, 200_000_000, 4_500_000_000);
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics
            .contains("Weka nested timestamp basis 'absolute' (basis was explicitly configured)"),
        "missing configured-basis provenance:\n{diagnostics}"
    );
}

/// An explicit `absolute` basis rejects the relative-witness corpus: `sb`'s
/// inner request precedes its marker by more than the join epsilon, and the
/// whole run fails closed naming the trace, subagent, and values.
#[test]
fn explicit_absolute_basis_rejects_a_pre_marker_child() {
    let run = replay(
        &relative_witness_corpus(),
        &["--weka-nested-timestamp-basis", "absolute"],
    );
    assert!(
        !run.success(),
        "a materially pre-marker child under an absolute basis must fail the run"
    );
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains(
            "Trace 'b-trace' in WEKA source, subagent 'sb': inner request[0] timestamp 0.5 \
             precedes its marker timestamp 4.0 under the absolute timestamp basis"
        ),
        "missing pre-marker rejection:\n{diagnostics}"
    );
}

/// The basis is a Weka-only knob: alongside a non-Weka file format, config
/// validation rejects it naming the offending format.
#[test]
fn the_basis_flag_is_rejected_for_a_non_weka_file_format() {
    let (_guard, path) = write_corpus(&relative_witness_corpus());
    let run = run_without_synthetic_input_tokens(&[
        "--input-file",
        path.as_str(),
        "--custom-dataset-type",
        "mooncake_trace",
        "--weka-nested-timestamp-basis",
        "relative",
        "--concurrency",
        "1",
    ]);
    assert!(
        !run.success(),
        "weka_nested_timestamp_basis must be rejected for mooncake_trace"
    );
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains(
            "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies to Weka \
             traces; got format mooncake_trace."
        ),
        "missing non-Weka rejection:\n{diagnostics}"
    );
}

/// Without any file or public dataset, the CLI guard rejects the flag before
/// config resolution.
#[test]
fn the_basis_flag_requires_a_file_or_public_dataset() {
    let run = run(&["--weka-nested-timestamp-basis", "relative"]);
    assert!(
        !run.success(),
        "the flag must require a file or public Weka dataset"
    );
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains(
            "--weka-nested-timestamp-basis requires a native file or public Weka replay dataset"
        ),
        "missing CLI guard diagnostic:\n{diagnostics}"
    );
}

fn assert_weka_per_turn_cap(semantics: &str) {
    let mut first = leaf(0.0, &[1]);
    first["api_time"] = json!(2.0);
    let mut second = leaf(10.0, &[1, 2]);
    second["think_time"] = json!(0.7);
    let corpus = [trace("cap-witness", vec![first, second])];
    let (_guard, path) = write_corpus(&corpus);
    let cases: &[(&[&str], i64)] = &[
        (&[], 8_016_000_000),
        (&["--inter-turn-delay-cap-seconds", "1.5"], 1_516_000_000),
        (&["--inter-turn-delay-cap-seconds", "0"], 16_000_000),
        (&["--use-think-time-only"], 716_000_000),
        (
            &[
                "--use-think-time-only",
                "--inter-turn-delay-cap-seconds",
                "0.5",
            ],
            516_000_000,
        ),
        (
            &[
                "--inter-turn-delay-cap-seconds",
                "1.5",
                "--trace-idle-gap-cap-seconds",
                "100",
            ],
            1_516_000_000,
        ),
        (&["--ignore-trace-delays"], 16_000_000),
    ];
    for (extra, expected_gap_ns) in cases {
        let mut args = vec![
            "--input-file",
            &path,
            "--custom-dataset-type",
            "weka_trace",
            "--replay-engine",
            semantics,
            // Per-turn timing controls shape recorded continuation delays, so
            // this proof stays on the source-owned timeline: a `weka_trace`
            // file otherwise promotes to `fixed_schedule` by type,
            // and that timeline replays recorded instants without consulting
            // the cap.
            "--no-fixed-schedule",
            "--dispatch",
            "centralized",
            "--trajectory-start-min-ratio",
            "0",
            "--trajectory-start-max-ratio",
            "0",
            "--num-conversations",
            "1",
            "--concurrency",
            "1",
        ];
        args.extend_from_slice(extra);
        let run = run_without_synthetic_input_tokens(&args);
        run.assert_success();
        let mut records = run.artifacts.jsonl();
        let start = |record: &Value| {
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("raw start timestamp")
        };
        records.sort_unstable_by_key(start);
        assert_eq!(records.len(), 2, "one record per turn");
        let has_primer = semantics == "trajectory" && extra.contains(&"--ignore-trace-delays");
        for (turn, record) in records.iter().enumerate() {
            assert!(record["error"].is_null(), "{record}");
            assert_eq!(
                common::Artifacts::metric(record, "output_sequence_length"),
                if has_primer && turn == 0 { 1.0 } else { 4.0 },
                "{semantics} options={extra:?}: turn {turn} output length"
            );
        }
        // Timestamp-less trajectory selection primes turn 0 with one token,
        // then profiles turn 1: TTFT only (10ms), not four-token service
        // (10ms + 3 * 2ms). Graph replay and timestamped trajectory retain
        // their ordinary four-token service time and the configured delays.
        let expected_gap_ns = if has_primer {
            10_000_000
        } else {
            *expected_gap_ns
        };
        assert_eq!(
            start(&records[1]) - start(&records[0]),
            expected_gap_ns,
            "{semantics} options={extra:?}: timing controls apply to continuation delays, not source timestamps"
        );
    }
}

#[test]
fn weka_per_turn_cap_nonfinite_cli_is_rejected() {
    for value in ["inf", "NaN"] {
        let run = run_without_synthetic_input_tokens(&["--inter-turn-delay-cap-seconds", value]);
        assert!(!run.success());
        assert!(
            run.diagnostics().contains("finite non-negative range"),
            "{}",
            run.diagnostics()
        );
    }
}

#[test]
fn weka_per_turn_cap_think_time_range_is_checked_after_override() {
    let first = leaf(0.0, &[1]);
    let mut second = leaf(1.0, &[1, 2]);
    second["think_time"] = json!(1.0e10);
    let (_guard, path) = write_corpus(&[trace("huge-think", vec![first, second])]);
    let args = [
        "--input-file",
        path.as_str(),
        "--custom-dataset-type",
        "weka_trace",
        // The out-of-range-timing rejection is a graph-lowering contract (the
        // graph runtime spec: "Graph lowering validates timing again after
        // think-time/cap overrides"). The default trajectory engine accepts a
        // float-representable think_time like the oracle does, so the
        // rejection half pins the graph engine explicitly.
        "--replay-engine",
        "graph",
        "--use-think-time-only",
        "--trajectory-start-min-ratio",
        "0",
        "--trajectory-start-max-ratio",
        "0",
    ];
    let run = run_without_synthetic_input_tokens(&args);
    assert!(!run.success());
    assert!(
        run.diagnostics().contains("out-of-range-timing"),
        "{}",
        run.diagnostics()
    );
    // The capped run stays on the default (trajectory) engine: a representable
    // cap bounds the delay, and trajectory acceptance matches the oracle's
    // float-typed think_time handling.
    let mut capped = args.to_vec();
    capped.retain(|arg| *arg != "--replay-engine" && *arg != "graph");
    capped.extend(["--inter-turn-delay-cap-seconds", "0"]);
    run_without_synthetic_input_tokens(&capped).assert_success();
}

/// Trajectory-engine shutdown: under the
/// default trajectory engine, a recorded think_time whose delay saturates the i64
/// virtual clock makes the member's next-turn timer unfireable within the run
/// (no idle-gap cap is configured here, so the recorded delay is never
/// clamped). The phase must still end once all fireable work drains — the
/// unfireable timer is armed uncounted and the pinned member is retired at
/// the phase cutoff — and the process must exit; a counted timer parked at the
/// saturated horizon would keep the drain barrier from resolving.
#[test]
fn weka_uncapped_out_of_range_think_time_terminates() {
    use wait_timeout::ChildExt as _;

    let first = leaf(0.0, &[1]);
    let mut second = leaf(1.0, &[1, 2]);
    second["think_time"] = json!(1.0e10);
    let (_guard, path) = write_corpus(&[trace("huge-think", vec![first, second])]);
    let dir = tempfile::tempdir().expect("artifact tempdir");
    let artifact = dir.path().join("out");
    let mut child = std::process::Command::new(common::binary())
        .args([
            "profile",
            "--model",
            common::MODEL,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--tokenizer",
            common::TOKENIZER,
            "--output-tokens-mean",
            "4",
            "--output-tokens-stddev",
            "0",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--dry-run-ttft-ms",
            "10",
            "--dry-run-itl-ms",
            "2",
            "--artifact-dir",
            artifact.to_str().expect("artifact path is UTF-8"),
            "--input-file",
            path.as_str(),
            "--custom-dataset-type",
            "weka_trace",
            "--use-think-time-only",
            "--trajectory-start-min-ratio",
            "0",
            "--trajectory-start-max-ratio",
            "0",
        ])
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn aiperf dry-run");
    // The unfireable continuation is truncated at the phase cutoff by design;
    // the run must COMPLETE successfully — an early panic would also produce
    // an exit status, so assert success and inspect the records: turn 1
    // executed, the horizon-saturated turn 2 never did (absent, not
    // fabricated at a fake timestamp).
    let status = child
        .wait_timeout(std::time::Duration::from_secs(120))
        .expect("wait on aiperf dry-run");
    let Some(status) = status else {
        // Do not leave the hung child running past the test.
        let _ = child.kill();
        let _ = child.wait();
        panic!("trajectory run with an out-of-range think_time did not exit");
    };
    assert!(
        status.success(),
        "trajectory run with an out-of-range think_time failed: {status}"
    );
    let records: Vec<serde_json::Value> =
        std::fs::read_to_string(artifact.join("profile_export.jsonl"))
            .expect("read record export")
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).expect("record json"))
            .collect();
    assert_eq!(
        records.len(),
        1,
        "exactly the first turn executes; the unfireable continuation is \
         truncated at the phase cutoff: {records:?}"
    );
    assert!(
        records[0]["error"].is_null(),
        "the executed turn completed cleanly: {records:?}"
    );
}

#[test]
fn weka_per_turn_cap_max_tokens_output_cap_selects_capped_peak_and_payload() {
    let mut request = leaf(0.0, &[1]);
    request["out"] = json!(100);
    let (_guard, path) = write_corpus(&[trace("output-cap", vec![request])]);
    let run = run_without_synthetic_input_tokens(&[
        "--input-file",
        path.as_str(),
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "trajectory",
        "--dispatch",
        "centralized",
        "--synthesis-max-osl",
        "2",
        "--max-context-length",
        "18",
        "--trajectory-start-min-ratio",
        "0",
        "--trajectory-start-max-ratio",
        "0",
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
        "--export-level",
        "raw",
        "--use-legacy-max-tokens",
    ]);
    run.assert_success();
    let raw = run.artifacts.raw_jsonl();
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0]["payload"]["max_tokens"], 2, "{}", raw[0]);
}

#[test]
fn weka_per_turn_cap_graph_raw_artifacts() {
    assert_weka_per_turn_cap("graph");
}

#[test]
fn weka_per_turn_cap_trajectory_raw_artifacts() {
    assert_weka_per_turn_cap("trajectory");
}

#[test]
fn inferencex_agentx_mvp_refuses_ignore_before_source_loading() {
    // Ordinary trajectory replay accepts the flag, but this scenario's recorded
    // timing lock does not. Malformed/local-only sources prove the scenario
    // refusal fires before parsing or fetching them.
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("invalid-weka.json");
    std::fs::write(&file, "not a WEKA document").unwrap();
    let path = file.to_str().unwrap();
    for source in [
        vec!["--input-file", path, "--custom-dataset-type", "weka_trace"],
        vec!["--hf-weka-dataset", "invalid/not-fetched"],
    ] {
        let mut args = source;
        args.extend([
            "--replay-engine",
            "trajectory",
            "--dispatch",
            "centralized",
            "--scenario",
            "inferencex-agentx-mvp",
            "--ignore-trace-delays",
        ]);
        let run = run_without_synthetic_input_tokens(&args);
        assert!(!run.success());
        assert!(
            run.diagnostics()
                .contains("requires ignore_trace_delays=false"),
            "{}",
            run.diagnostics()
        );
    }
}

#[test]
fn weka_per_turn_cap_generic_public_refused_before_fetch() {
    let run = common::run_config(
        r#"
schemaVersion: "2.0"
benchmark:
  model: m
  tokenizer:
    name: cl100k_base
  endpoint:
    url: http://127.0.0.1:9
    type: chat
    streaming: true
  transport:
    type: dry_run
    clock: sim
  replayEngine: trajectory
  dataset:
    type: public
    format: weka_trace
    source:
      type: hugging_face
      dataset: generic/not-fetched
    ignoreTraceDelays: true
  phases:
    - name: profiling
      type: concurrency
      requests: 2
      concurrency: 1
  artifacts:
    dir: $ARTIFACT_DIR
    records: [jsonl]
"#,
    );
    assert!(!run.success());
    assert!(
        run.diagnostics()
            .contains("generic Hugging Face format must be one of"),
        "{}",
        run.diagnostics()
    );
}

#[test]
fn weka_per_turn_cap_max_isl_refused_before_loading_both_arms() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("invalid-weka.json");
    std::fs::write(&file, "not a WEKA document").unwrap();
    let path = file.to_str().unwrap();
    for semantics in ["graph", "trajectory"] {
        let run = run_without_synthetic_input_tokens(&[
            "--input-file",
            path,
            "--custom-dataset-type",
            "weka_trace",
            "--replay-engine",
            semantics,
            "--dispatch",
            "centralized",
            "--synthesis-max-isl",
            "100",
        ]);
        assert!(!run.success());
        assert!(
            run.diagnostics().contains("use --max-context-length"),
            "{}",
            run.diagnostics()
        );
    }
}

#[test]
fn weka_per_turn_cap_nested_continuations_preserve_spawn_join() {
    let corpus = [trace(
        "cap-tree",
        vec![
            leaf(0.0, &[1]),
            leaf(10.0, &[1, 2]),
            marker(11.0, "sa", vec![leaf(11.0, &[9]), leaf(20.0, &[9, 10])]),
            leaf(25.0, &[1, 2, 3]),
        ],
    )];
    let (_guard, path) = write_corpus(&corpus);
    for semantics in ["graph", "trajectory"] {
        for (extra, continuation_ns) in [
            (vec!["--ignore-trace-delays"], 16_000_000),
            (vec!["--inter-turn-delay-cap-seconds", "0.5"], 516_000_000),
            (
                vec![
                    "--use-think-time-only",
                    "--inter-turn-delay-cap-seconds",
                    "0.5",
                ],
                16_000_000,
            ),
        ] {
            let mut args = vec![
                "--input-file",
                &path,
                "--custom-dataset-type",
                "weka_trace",
                "--replay-engine",
                semantics,
                // The continuation controls below gate recorded delays, so
                // keep the source-owned timeline: an auto-promoted
                // `fixed_schedule` replays recorded instants and
                // never consults them.
                "--no-fixed-schedule",
                "--dispatch",
                "centralized",
                "--trajectory-start-min-ratio",
                "0",
                "--trajectory-start-max-ratio",
                "0",
                "--weka-nested-timestamp-basis",
                "absolute",
                "--num-conversations",
                "1",
                "--concurrency",
                "1",
            ];
            args.extend_from_slice(&extra);
            let run = run_without_synthetic_input_tokens(&args);
            run.assert_success();
            let records = run.artifacts.jsonl();
            for record in &records {
                assert!(record["error"].is_null(), "{record}");
            }
            assert_eq!(
                records.len(),
                5,
                "{semantics}: all parent and nested turns execute"
            );
            // Child identification is engine-dependent by contract: the graph
            // path flattens subagent turns into the parent conversation with
            // the marker in x_correlation_id ("<root>::instance-N:sa:K"), while
            // the trajectory path mints a per-member UUID x_correlation_id (the
            // oracle's trajectory-source convention) and keeps the reconstructed
            // child id in conversation_id ("<trace>::sa:<agent>").
            let is_child = |record: &&Value| {
                let metadata = &record["metadata"];
                let corr = metadata["x_correlation_id"].as_str().unwrap_or_default();
                let conv = metadata["conversation_id"].as_str().unwrap_or_default();
                corr.contains(":sa:") || conv.contains(":sa:")
            };
            let mut parent_starts = records
                .iter()
                .filter(|record| !is_child(record))
                .map(|record| {
                    record["metadata"]["request_start_monotonic_ns"]
                        .as_i64()
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let mut child_starts = records
                .iter()
                .filter(is_child)
                .map(|record| {
                    record["metadata"]["request_start_monotonic_ns"]
                        .as_i64()
                        .unwrap()
                })
                .collect::<Vec<_>>();
            parent_starts.sort_unstable();
            child_starts.sort_unstable();
            assert_eq!(parent_starts.len(), 3, "{semantics}: parent identity");
            assert_eq!(child_starts.len(), 2, "{semantics}: child identity");
            let first_parent_gap_ns =
                if semantics == "trajectory" && extra.contains(&"--ignore-trace-delays") {
                    // Timestamp-less selection primes root turn 0 with one
                    // output token, then resumes profiling at turn 1. That
                    // barrier costs only the 10ms TTFT, not the normal four-
                    // token request's 16ms service time.
                    let primer = records
                        .iter()
                        .find(|record| {
                            !is_child(record)
                                && record["metadata"]["request_start_monotonic_ns"].as_i64()
                                    == Some(parent_starts[0])
                        })
                        .expect("root primer record");
                    assert_eq!(
                        common::Artifacts::metric(primer, "output_sequence_length"),
                        1.0
                    );
                    10_000_000
                } else {
                    continuation_ns
                };
            assert_eq!(
                parent_starts[1] - parent_starts[0],
                first_parent_gap_ns,
                "{semantics}: parent continuation {extra:?}"
            );
            assert!(
                child_starts[0] >= parent_starts[1],
                "{semantics}: child must not spawn on parent turn zero"
            );
            assert_eq!(
                child_starts[1] - child_starts[0],
                continuation_ns,
                "{semantics}: child continuation {extra:?}"
            );
            assert!(
                parent_starts[2] >= child_starts[1] + 16_000_000,
                "{semantics}: synchronous join waits for child completion"
            );
        }
    }
}

/// A native trajectory run must prime only its root, leave already-past
/// branches settled, and still launch and join later causal children. Reading
/// the raw records exercises the CLI, protocol-v2 lowering, warmup handoff and
/// dispatcher together instead of inferring execution from a lowered plan.
#[test]
fn trajectory_ignore_delays_settles_past_branches_and_runs_later_children() {
    let corpus = [trace(
        "null-time-tree",
        vec![
            leaf(0.0, &[1]),
            marker(1.0, "past", vec![leaf(1.0, &[7]), leaf(2.0, &[7, 8])]),
            leaf(10.0, &[1, 2]),
            marker(11.0, "future", vec![leaf(11.0, &[9]), leaf(12.0, &[9, 10])]),
            leaf(20.0, &[1, 2, 3]),
        ],
    )];
    let (_guard, path) = write_corpus(&corpus);
    let run = run_without_synthetic_input_tokens(&[
        "--input-file",
        &path,
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "trajectory",
        "--no-fixed-schedule",
        "--ignore-trace-delays",
        "--dispatch",
        "centralized",
        "--trajectory-start-min-ratio",
        "0",
        "--trajectory-start-max-ratio",
        "0",
        "--weka-nested-timestamp-basis",
        "absolute",
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
    ]);
    run.assert_success();
    let records = run.artifacts.jsonl();
    assert_eq!(
        records.len(),
        5,
        "one root primer, two root profiling turns and two later child turns"
    );
    for record in &records {
        assert!(record["error"].is_null(), "{record}");
    }
    let starts = |id: &str| {
        let mut starts = records
            .iter()
            .filter(|record| record["metadata"]["conversation_id"].as_str() == Some(id))
            .map(|record| {
                record["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .expect("raw start timestamp")
            })
            .collect::<Vec<_>>();
        starts.sort_unstable();
        starts
    };
    let parents = starts("null-time-tree");
    let children = starts("null-time-tree::sa:future");
    assert!(
        starts("null-time-tree::sa:past").is_empty(),
        "the primer must not relaunch its pre-cursor branch"
    );
    assert_eq!(
        parents.len(),
        3,
        "root warmup and profiling preserve original cursors"
    );
    assert_eq!(children.len(), 2, "the later causal branch must still run");
    assert!(
        children[0] >= parents[1],
        "the later child cannot precede its spawning root turn"
    );
    assert_eq!(
        children[1] - children[0],
        16_000_000,
        "recorded child pacing is removed, not the simulated service time"
    );
    assert!(
        parents[2] >= children[1] + 16_000_000,
        "the root join still waits for child completion"
    );
}
