// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Dry-run ports for warmup, think-time, duration, and admission timing tests.

use crate::common;

use common::{
    assert_concurrency_limit_hit, assert_concurrency_limit_respected, assert_credits_balanced,
    assert_request_count, assert_session_credits_match, assert_turn_indices_sequential, run,
    run_without_synthetic_input_tokens, verify_no_interleaving_within_session,
};

fn phase_count(run: &common::Run, phase: &str) -> usize {
    run.artifacts
        .jsonl()
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == phase)
        .count()
}

#[test]
fn warmup_request_count_is_isolated_from_profiling() {
    let run = run(&[
        "--request-count",
        "30",
        "--request-rate",
        "300",
        "--arrival-pattern",
        "constant",
        "--warmup-request-count",
        "20",
    ]);
    run.assert_success();
    assert_eq!(phase_count(&run, "warmup"), 20);
    assert_eq!(phase_count(&run, "profiling"), 30);
    assert_request_count(&run, 50, "warmup plus profiling records").expect("all terminal records");
    assert_credits_balanced(&run).expect("warmup and profiling credits complete");
}

#[test]
fn warmup_transitions_before_profiling_without_losing_requests() {
    let run = run(&[
        "--request-count",
        "20",
        "--request-rate",
        "300",
        "--arrival-pattern",
        "constant",
        "--warmup-request-count",
        "15",
    ]);
    run.assert_success();
    let records = run.artifacts.jsonl();
    let phases: Vec<_> = records
        .iter()
        .map(|record| record["metadata"]["benchmark_phase"].as_str().unwrap_or(""))
        .collect();
    let profiling_start = phases
        .iter()
        .position(|phase| *phase == "profiling")
        .expect("profiling records");
    assert!(
        phases[..profiling_start]
            .iter()
            .all(|phase| *phase == "warmup")
    );
    assert!(
        phases[profiling_start..]
            .iter()
            .all(|phase| *phase == "profiling")
    );
    assert_eq!(profiling_start, 15);
    assert_eq!(phases.len() - profiling_start, 20);
}

#[test]
fn session_turn_delay_preserves_each_conversation_lifecycle() {
    let run = run(&[
        "--num-sessions",
        "10",
        "--session-turns-mean",
        "3",
        "--session-turns-stddev",
        "0",
        "--session-turn-delay-mean",
        "100",
    ]);
    run.assert_success();
    assert_request_count(&run, 30, "think-time conversations").expect("all turns");
    assert_credits_balanced(&run).expect("balanced credits");
    assert_session_credits_match(&run, 3).expect("three turns per session");
    assert_turn_indices_sequential(&run).expect("turn indices");
    verify_no_interleaving_within_session(&run).expect("session issue order");

    let mut turns_by_session = std::collections::BTreeMap::new();
    for record in run.artifacts.jsonl() {
        let metadata = &record["metadata"];
        let session = metadata["x_correlation_id"]
            .as_str()
            .expect("session correlation id");
        let turn = metadata["turn_index"].as_u64().expect("turn index");
        let issued = metadata["credit_issued_monotonic_ns"]
            .as_i64()
            .expect("credit issue timestamp");
        let ended = metadata["request_end_monotonic_ns"]
            .as_i64()
            .expect("request end timestamp");
        turns_by_session
            .entry(session.to_owned())
            .or_insert_with(Vec::new)
            .push((turn, issued, ended));
    }
    for (session, turns) in &mut turns_by_session {
        turns.sort_unstable_by_key(|(turn, _, _)| *turn);
        for pair in turns.windows(2) {
            let (_, _, previous_end) = pair[0];
            let (_, next_issued, _) = pair[1];
            assert_eq!(
                next_issued - previous_end,
                100_000_000,
                "session {session} continuation must wait exactly 100 ms after terminal completion"
            );
        }
    }
}

fn scheduled_delay_run(
    path: &std::path::Path,
    dataset_format: &str,
    phase: serde_json::Value,
    ignore: bool,
) -> common::Run {
    // A complete config avoids the CLI helper's fixed 10 ms / 2 ms defaults.
    common::run_config(
        &serde_json::json!({
            "schemaVersion": "2.0",
            "randomSeed": 7,
            "runtime": {"workers": 1},
            "benchmark": {
                "model": common::MODEL,
                "tokenizer": {"name": common::TOKENIZER},
                "transport": {
                    "type": "dry_run", "clock": "sim",
                    "ttft_ms": 20, "itl_ms": 0,
                    "ttft_jitter_cv": 0, "itl_jitter_cv": 0
                },
                "endpoint": {
                    "type": "chat", "url": "http://dry-run.invalid:8000",
                    "streaming": true
                },
                "dataset": {
                    "type": "file", "format": dataset_format, "path": path,
                    "ignore_trace_delays": ignore
                },
                "profiling": phase,
                "artifacts": {
                    "dir": "$ARTIFACT_DIR", "records": ["jsonl"], "raw": true,
                    "trace": true
                }
            }
        })
        .to_string(),
    )
}

fn scheduled_timing_rows(run: &common::Run) -> Vec<(String, u64, i64, i64)> {
    let mut rows: Vec<_> = run
        .artifacts
        .jsonl()
        .into_iter()
        .map(|row| {
            assert!(
                row.get("error").is_none_or(serde_json::Value::is_null),
                "{row}"
            );
            assert_eq!(
                common::Artifacts::metric(&row, "output_sequence_length"),
                1.0
            );
            let metadata = &row["metadata"];
            (
                metadata["conversation_id"].as_str().unwrap().to_owned(),
                metadata["turn_index"].as_u64().unwrap(),
                metadata["request_start_monotonic_ns"].as_i64().unwrap(),
                metadata["request_end_monotonic_ns"].as_i64().unwrap(),
            )
        })
        .collect();
    for row in &rows {
        assert_eq!(row.3 - row.2, 20_000_000, "backend latency is unchanged");
    }
    rows.sort_by(|left, right| (&left.0, left.1).cmp(&(&right.0, right.1)));
    rows
}

#[test]
fn scheduled_ignore_trace_delays_changes_relative_waits_not_rate_or_concurrency() {
    let files = tempfile::tempdir().unwrap();
    let path = files.path().join("relative.jsonl");
    std::fs::write(
        &path,
        serde_json::json!({
        "session_id":"timing", "turns":[
            {"text":"first timing prompt", "output_length":1},
            {"text":"second timing prompt", "output_length":1, "delay":400}
        ]})
        .to_string(),
    )
    .unwrap();
    for rate in [false, true] {
        for ignore in [false, true] {
            let mut phase = serde_json::json!({
                "type": if rate { "constant" } else { "concurrency" },
                "sessions": 1, "requests": 2, "concurrency": 1
            });
            if rate {
                phase["rate"] = serde_json::json!(10);
            }
            let run = scheduled_delay_run(&path, "multi_turn", phase, ignore);
            run.assert_success();
            assert_request_count(&run, 2, "scheduled delay policy").unwrap();
            assert_credits_balanced(&run).unwrap();
            assert_concurrency_limit_respected(&run, 1, false).unwrap();
            let rows = scheduled_timing_rows(&run);
            assert_eq!(rows.len(), 2);
            assert_eq!((rows[0].1, rows[1].1), (0, 1));
            assert_eq!(rows[0].0, rows[1].0);
            let expected_gap = match (rate, ignore) {
                (false, false) => 420_000_000,
                (false, true) => 20_000_000,
                (true, false) => 500_000_000,
                (true, true) => 100_000_000,
            };
            assert_eq!(
                rows[1].2 - rows[0].2,
                expected_gap,
                "rate={rate} ignore={ignore}"
            );
        }
    }
}

#[test]
fn scheduled_ignore_trace_delays_preserves_absolute_arrivals_and_precedence() {
    let files = tempfile::tempdir().unwrap();
    let path = files.path().join("absolute.jsonl");
    std::fs::write(&path, concat!(
        "{\"session_id\":\"a\",\"timestamp\":100,\"input_length\":4,\"output_length\":1}\n",
        "{\"session_id\":\"a\",\"delay\":400,\"input_length\":4,\"output_length\":1}\n",
        "{\"session_id\":\"b\",\"timestamp\":1100,\"input_length\":4,\"output_length\":1}\n",
        "{\"session_id\":\"b\",\"timestamp\":1900,\"delay\":400,\"input_length\":4,\"output_length\":1}\n",
    )).unwrap();
    for ignore in [false, true] {
        let run = scheduled_delay_run(
            &path,
            "mooncake_trace",
            serde_json::json!({
                "type": "fixed_schedule", "auto_offset": true, "concurrency": 1
            }),
            ignore,
        );
        run.assert_success();
        assert_request_count(&run, 4, "absolute trace timing").unwrap();
        assert_credits_balanced(&run).unwrap();
        assert_concurrency_limit_respected(&run, 1, false).unwrap();
        let rows = scheduled_timing_rows(&run);
        assert_eq!(rows.len(), 4);
        assert_eq!((rows[0].1, rows[1].1, rows[2].1, rows[3].1), (0, 1, 0, 1));
        assert_eq!(rows[0].0, rows[1].0);
        assert_eq!(rows[2].0, rows[3].0);
        assert_ne!(rows[0].0, rows[2].0);
        let origin = rows[0].2;
        assert_eq!(
            rows[1].2 - origin,
            if ignore { 20_000_000 } else { 420_000_000 }
        );
        assert_eq!(
            rows[2].2 - origin,
            1_000_000_000,
            "root arrival grid preserved"
        );
        assert_eq!(
            rows[3].2 - origin,
            1_800_000_000,
            "absolute continuation beats relative delay"
        );
    }
}

#[test]
fn prefill_cap_limits_prefill_without_serializing_requests() {
    let run = run(&[
        "--request-count",
        "20",
        "--concurrency",
        "10",
        "--prefill-concurrency",
        "2",
    ]);
    run.assert_success();
    assert_concurrency_limit_respected(&run, 2, true).expect("prefill cap respected");
    assert_concurrency_limit_hit(&run, 2, true).expect("prefill cap exercised");
    assert_concurrency_limit_respected(&run, 10, false).expect("total cap respected");
    assert_concurrency_limit_hit(&run, 4, false).expect("independent decode overlap");
}

const USER_CENTRIC_PREFILL_RAMP_CONFIG: &str = r#"schemaVersion: "2.0"
randomSeed: 7
benchmark:
  model: openai/gpt-oss-120b
  tokenizer: {name: cl100k_base}
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 75
    itl_ms: 0
  endpoint:
    type: chat
    url: http://127.0.0.1:8000
    streaming: true
  dataset:
    type: synthetic
    prompts: {isl: 20, osl: 4}
    turns: {mean: 3, stddev: 0}
  phases:
    type: user_centric
    rate: 20
    users: 2
    requests: 6
    prefill_concurrency: 2
    prefill_ramp: {duration: 0.1, strategy: linear}
  artifacts:
    dir: $ARTIFACT_DIR
"#;

#[test]
fn user_centric_prefill_ramp_enforces_initial_slot_and_widens_for_continuations() {
    let run = common::run_config(USER_CENTRIC_PREFILL_RAMP_CONFIG);
    assert_user_centric_prefill_ramp(&run);
}

fn assert_user_centric_prefill_ramp(run: &common::Run) {
    run.assert_success();
    assert_request_count(run, 6, "user-centric ramp records").expect("all turns");
    assert_credits_balanced(run).expect("ramp cleanup drains credits");
    assert_concurrency_limit_respected(run, 2, true).expect("target prefill cap");
    assert_concurrency_limit_hit(run, 2, true).expect("ramp widens the pool");
    let mut issued = run
        .artifacts
        .jsonl()
        .iter()
        .map(|record| {
            record["metadata"]["credit_issued_monotonic_ns"]
                .as_i64()
                .expect("issue time")
        })
        .collect::<Vec<_>>();
    issued.sort_unstable();
    assert_eq!(
        issued[1] - issued[0],
        75_000_000,
        "the initial one-slot pool blocks the second user until first token, not its 50ms cadence"
    );
    assert_eq!(
        issued[2] - issued[0],
        100_000_000,
        "the continuation uses the second slot at the ramp target, rather than waiting until 150ms"
    );
}

#[test]
fn user_centric_prefill_ramp_cli_flags_lower_and_enforce_the_pool() {
    let run = run(&[
        "--request-count",
        "40",
        "--session-turns-mean",
        "3",
        "--session-turns-stddev",
        "0",
        "--user-centric-rate",
        "200",
        "--num-users",
        "2",
        "--prefill-concurrency",
        "2",
        "--prefill-concurrency-ramp-duration",
        "0.1",
    ]);
    run.assert_success();
    assert_request_count(&run, 40, "CLI-authored user-centric ramp").expect("all turns");
    assert_credits_balanced(&run).expect("all CLI-authored credits complete");
    assert_concurrency_limit_respected(&run, 2, true).expect("target cap");
    assert_concurrency_limit_hit(&run, 2, true).expect("CLI ramp widens the pool");
    let mut issued = run
        .artifacts
        .jsonl()
        .iter()
        .map(|record| {
            record["metadata"]["credit_issued_monotonic_ns"]
                .as_i64()
                .expect("issue time")
        })
        .collect::<Vec<_>>();
    issued.sort_unstable();
    assert_eq!(
        issued[1] - issued[0],
        10_000_000,
        "initial one-slot admission delays the second user beyond its 5ms cadence"
    );
}

#[test]
fn user_centric_prefill_ramp_with_adaptive_users_still_starts_at_one_slot() {
    let yaml = USER_CENTRIC_PREFILL_RAMP_CONFIG.replace(
        "    requests: 6",
        "    requests: 6\n    duration: 2\n    adaptive_scale:\n      enabled: true\n      control: {variable: users, min: 2, max: 4}\n      assessment_period: 1\n      sustain_duration: 1\n      min_completed_requests: 1\n      strategy: {type: ramp_until_fail, step_policy: sla_margin, base_step: 1, max_step_multiplier: 1}\n    sla: {request_latency: {p95: {le: 1000}}}",
    );
    let run = common::run_config(&yaml);
    assert_user_centric_prefill_ramp(&run);
}

#[test]
fn benchmark_duration_stops_admission_and_drains_issued_credits() {
    let run = run(&[
        "--num-sessions",
        "100",
        "--request-rate",
        "50",
        "--arrival-pattern",
        "constant",
        "--benchmark-duration",
        "0.2",
        "--benchmark-grace-period",
        "1.0",
    ]);
    run.assert_success();
    let count = run.artifacts.jsonl().len();
    assert!(
        (8..=12).contains(&count),
        "0.2 seconds at 50 QPS issued {count} requests"
    );
    assert_credits_balanced(&run).expect("duration cutoff drains issued credits");
}

/// The oracle promotes a timestamped trace to
/// fixed-schedule on timestamp PRESENCE alone (`data.get("timestamp") is not
/// None`), so a bailian file whose rows spell timestamps in the oracle-lax
/// string form must promote identically to the numeric spelling — the row
/// parser's lax coercion must not outrun the CLI's promotion probe. Both
/// spellings replay the trace exactly: one request per row (not the implicit
/// request-count default a concurrency phase would run) with the authored
/// inter-row gap honored.
#[test]
fn bailian_string_timestamps_promote_fixed_schedule_identically() {
    let files = tempfile::tempdir().expect("trace directory");
    let spellings = [
        concat!(
            "{\"chat_id\":1001,\"timestamp\":0.0,\"input_length\":20,\"output_length\":4}\n",
            "{\"chat_id\":1002,\"timestamp\":0.02,\"input_length\":20,\"output_length\":4}\n",
        ),
        concat!(
            "{\"chat_id\":\"1001\",\"timestamp\":\"0.0\",\"input_length\":\"20.0\",\"output_length\":4}\n",
            "{\"chat_id\":\"1002\",\"timestamp\":\"0.02\",\"input_length\":\"20.0\",\"output_length\":4}\n",
        ),
    ];
    for (index, contents) in spellings.iter().enumerate() {
        let trace = files.path().join(format!("trace{index}.jsonl"));
        std::fs::write(&trace, contents).expect("write trace");
        let run = run_without_synthetic_input_tokens(&[
            // No --fixed-schedule: promotion must come from the trace probe.
            "--custom-dataset-type",
            "bailian_trace",
            "--input-file",
            trace.to_str().expect("UTF-8 trace path"),
        ]);
        run.assert_success();
        assert_request_count(&run, 2, "bailian fixed-schedule replay")
            .expect("one request per trace row, not the implicit request-count default");
        let mut starts: Vec<i64> = run
            .artifacts
            .jsonl()
            .iter()
            .map(|row| {
                row["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .expect("start timestamp")
            })
            .collect();
        starts.sort_unstable();
        assert_eq!(
            starts[1] - starts[0],
            20_000_000,
            "the authored 20ms gap is honored (bailian timestamps are seconds): {starts:?}"
        );
    }
}

#[test]
fn fixed_schedule_rate_series_refuses_at_authoring() {
    let files = tempfile::tempdir().expect("fixture directory");
    let trace = files.path().join("schedule.jsonl");
    let series = files.path().join("series.json");
    std::fs::write(
        &trace,
        "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20}\n",
    )
    .expect("write timed trace");
    std::fs::write(&series, r#"[{"time_s":0,"qps":10},{"time_s":1,"qps":20}]"#)
        .expect("write rate series");
    let args = [
        "--fixed-schedule",
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        trace.to_str().expect("UTF-8 trace path"),
    ];
    let control = run_without_synthetic_input_tokens(&args);
    control.assert_success();
    assert_request_count(&control, 1, "fixed control").expect("authored request completes");
    let mut rejected_args = args.to_vec();
    rejected_args.extend([
        "--request-rate-series",
        series.to_str().expect("UTF-8 series path"),
    ]);
    let rejected = run_without_synthetic_input_tokens(&rejected_args);
    assert!(
        !rejected.output.status.success(),
        "fixed series must be refused"
    );
    let stderr = String::from_utf8_lossy(&rejected.output.stderr);
    let stdout = String::from_utf8_lossy(&rejected.output.stdout);
    println!("fixed-series refusal stdout:\n{stdout}\nstderr:\n{stderr}");
    for marker in [
        "Starting native AIPerf run",
        "AIPerf run started",
        "dataset build progress",
        "execution_failed",
    ] {
        assert!(
            !stderr.contains(marker) && !stdout.contains(marker),
            "authoring refusal must precede execution activity {marker}: {stderr} {stdout}"
        );
    }
    assert!(
        stderr.contains("--request-rate-series cannot be combined with --fixed-schedule"),
        "expected authoring refusal rather than execution-child failure: {stderr}"
    );
}

#[test]
fn fixed_schedule_smoothness_explicit_refuses_at_authoring() {
    assert_fixed_schedule_smoothness_refuses_at_authoring(true);
}

#[test]
fn fixed_schedule_smoothness_promoted_refuses_at_authoring() {
    assert_fixed_schedule_smoothness_refuses_at_authoring(false);
}

fn assert_fixed_schedule_smoothness_refuses_at_authoring(explicit: bool) {
    let files = tempfile::tempdir().expect("fixture directory");
    let trace = files.path().join("schedule.jsonl");
    std::fs::write(
        &trace,
        "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20}\n",
    )
    .expect("write timed trace");
    let mut args = vec![
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        trace.to_str().expect("UTF-8 trace path"),
    ];
    if explicit {
        args.push("--fixed-schedule");
    }
    let control = run_without_synthetic_input_tokens(&args);
    control.assert_success();
    assert_request_count(&control, 1, "fixed control").expect("authored request completes");
    args.extend(["--arrival-smoothness", "2"]);
    let rejected = run_without_synthetic_input_tokens(&args);
    let stderr = String::from_utf8_lossy(&rejected.output.stderr);
    let stdout = String::from_utf8_lossy(&rejected.output.stdout);
    println!("fixed-smoothness explicit={explicit} stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        !rejected.output.status.success(),
        "fixed smoothness must be refused (explicit={explicit})"
    );
    for marker in [
        "Starting native AIPerf run",
        "AIPerf run started",
        "dataset build progress",
        "execution_failed",
    ] {
        assert!(
            !stderr.contains(marker) && !stdout.contains(marker),
            "authoring refusal must precede execution activity {marker}: {stderr} {stdout}"
        );
    }
    assert!(
        stderr.contains("--arrival-smoothness cannot be combined with --fixed-schedule"),
        "expected authoring refusal: {stderr}"
    );
    assert!(
        stderr.contains("Remove --arrival-smoothness to replay the trace"),
        "expected trace replay advice: {stderr}"
    );
    assert!(
        stderr.contains("--no-fixed-schedule"),
        "expected timing-mode escape: {stderr}"
    );
    assert!(
        stderr.contains("ignore trace timestamps"),
        "expected escape consequence: {stderr}"
    );
    assert_eq!(
        stderr.contains("was auto-promoted to fixed_schedule"),
        !explicit,
        "promotion advice must match explicit={explicit}: {stderr}"
    );
    if explicit {
        assert!(
            stderr.contains("remove --fixed-schedule and pass --no-fixed-schedule"),
            "expected explicit fixed-schedule removal advice: {stderr}"
        );
    } else {
        assert!(
            !stderr.contains("remove --fixed-schedule"),
            "promoted replay must not advise removing an unauthored flag: {stderr}"
        );
    }
}

#[test]
fn fixed_schedule_refuses_competing_user_centric_authoring() {
    let files = tempfile::tempdir().expect("trace directory");
    let trace = files.path().join("schedule.jsonl");
    std::fs::write(
        &trace,
        "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20}\n",
    )
    .expect("write schedule");
    let trace = trace.to_str().expect("UTF-8 trace path");
    let base = [
        "--fixed-schedule",
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        trace,
    ];
    let control = run_without_synthetic_input_tokens(&base);
    control.assert_success();
    assert_request_count(&control, 1, "fixed control").expect("authored request");

    let mut conflicting = base.to_vec();
    conflicting.extend(["--user-centric-rate", "5", "--num-users", "2"]);
    for args in [conflicting.as_slice(), &conflicting[1..]] {
        let refused = run_without_synthetic_input_tokens(args);
        assert!(
            !refused.success(),
            "fixed schedule silently accepted competing user-centric fields: {}",
            refused.diagnostics()
        );
        assert!(refused.diagnostics().contains("--user-centric-rate"));
        assert!(refused.diagnostics().contains("fixed-schedule"));
        for marker in [
            "Starting native AIPerf run",
            "AIPerf run started",
            "dataset build progress",
            "execution_failed",
        ] {
            assert!(
                !refused.diagnostics().contains(marker),
                "authoring refusal must precede execution activity {marker}: {}",
                refused.diagnostics()
            );
        }
    }

    let mut warmup = base.to_vec();
    warmup.extend(["--warmup-request-count", "2", "--warmup-request-rate", "5"]);
    let control = run_without_synthetic_input_tokens(&warmup);
    control.assert_success();
    assert_eq!(phase_count(&control, "warmup"), 2);
    assert_eq!(phase_count(&control, "profiling"), 1);
}

#[test]
fn fixed_schedule_replays_authored_first_turns_and_turn_delays() {
    let files = tempfile::tempdir().expect("trace directory");
    let trace = files.path().join("schedule.jsonl");
    std::fs::write(
        &trace,
        concat!(
            "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20}\n",
            "{\"session_id\":\"b\",\"timestamp\":20,\"input_length\":20}\n",
            "{\"session_id\":\"a\",\"delay\":30,\"input_length\":20}\n",
            "{\"session_id\":\"b\",\"delay\":30,\"input_length\":20}\n",
        ),
    )
    .expect("write schedule");
    let trace = trace.to_str().expect("UTF-8 trace path");
    // `run()` unconditionally adds synthetic-only ISL-shaping flags, which
    // Python's `_reject_file_dataset_incompatible` correctly rejects
    // alongside `--input-file` (see `run_without_synthetic_input_tokens`'s
    // doc comment in common.rs) -- this test authors a file/trace dataset,
    // so it needs that helper instead.
    let run = run_without_synthetic_input_tokens(&[
        "--fixed-schedule",
        "--custom-dataset-type",
        "mooncake_trace",
        "--input-file",
        trace,
    ]);
    run.assert_success();
    assert_request_count(&run, 4, "fixed schedule").expect("all authored turns");
    assert_credits_balanced(&run).expect("balanced scheduled credits");
    assert_session_credits_match(&run, 2).expect("two turns per scheduled session");

    let rows = run.artifacts.jsonl();
    let mut first_issues: Vec<_> = rows
        .iter()
        .filter(|row| row["metadata"]["turn_index"] == 0)
        .map(|row| {
            row["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("start timestamp")
        })
        .collect();
    first_issues.sort_unstable();
    // `request_start_monotonic_ns` is monotonic, not zero-based at process
    // start (the sim clock's virtual-time baseline is an implementation
    // detail this test does not own), so this pins the authored 20ms gap
    // between session a's and session b's first turns -- the actual
    // invariant under test -- rather than an absolute epoch value.
    let gap = first_issues[1] - first_issues[0];
    assert_eq!(gap, 20_000_000, "first_issues: {first_issues:?}");
}
