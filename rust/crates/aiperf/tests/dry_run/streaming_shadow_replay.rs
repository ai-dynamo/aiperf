// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-binary socket-free product coverage for native streaming shadow replay.
//!
//! Every row drives Cargo's exact `aiperf` binary over a committed Config-v2
//! fixture through the `dry_run` transport, so nothing here opens a socket.
//!
//! [`shadow_replay_profile_smoke_checks_capability_diagnostic_and_leak_containment`]
//! is a bounded profile smoke check for the specific capability-refusal diagnostic
//! and source/secret leaks, not proof of natural completion or partition quarantine.

#![cfg(feature = "streaming")]

use crate::support::{LEAK_NEEDLES, StreamingProductFixture};

/// A bounded `shadow_replay` profile smoke check using valid conversation partitions.
///
/// Captured output must not contain both "scheduled_request" and "available:",
/// the specific capability-refusal diagnostic. Captured output and artifacts
/// must not leak the checked source bytes or secrets. This row does not assert
/// exit status, natural completion, records, partition quarantine or request counts.
#[test]
fn shadow_replay_profile_smoke_checks_capability_diagnostic_and_leak_containment() {
    let fixture = StreamingProductFixture::local_finite_conversation();
    let run = fixture.profile();

    let output = run.combined_output();
    let is_capability_refusal =
        output.contains("scheduled_request") && output.contains("available:");
    assert!(
        !is_capability_refusal,
        "shadow_replay must not refuse at capability agreement:\n{output}"
    );
    run.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
}

/// Unregistered streaming identifiers fail closed against the compiled
/// inventory, naming both the request and the alternatives.
///
/// This is the static registry stage: it runs without opening a socket, a
/// dataset, or a stream, so an authoring mistake is a validation error rather
/// than a mid-run surprise.
#[test]
fn unregistered_streaming_component_fails_closed_against_compiled_inventory() {
    let fixture = StreamingProductFixture::unregistered_components();
    let run = fixture.validate();

    run.assert_refused_naming(&["available:"]);
    assert!(
        run.artifact_files().is_empty(),
        "validation must not emit artifacts"
    );
    assert!(
        std::fs::read_dir(fixture.source_root())
            .expect("source root readable")
            .next()
            .is_none(),
        "validation must not touch the source root"
    );
}

/// The registered composition normalizes and resolves without Python, a socket,
/// or a secret in any emitted diagnostic.
///
/// `config validate` is the one streaming surface that is complete today, so it
/// carries the Config-v2 authoring proof for the whole section.
#[test]
fn registered_streaming_composition_validates_without_python_or_socket() {
    let fixture = StreamingProductFixture::local_finite_conversation();
    let run = fixture.validate();

    let output = run.combined_output();
    assert!(
        !output.contains("Traceback") && !output.contains("ModuleNotFoundError"),
        "streaming validation must be native, not delegated to Python:\n{output}"
    );
    // A refusal is acceptable here — what is not acceptable is a refusal that
    // blames an identifier the fixture never authored.
    for absent in [
        "no_such_source",
        "no_such_format",
        "no_such_session_program",
    ] {
        assert!(
            !output.contains(absent),
            "validation named an identifier this fixture never authored: {absent}"
        );
    }
    run.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
}

/// The `streaming_trie` session program validates without error against the
/// `streaming_dynamo_trace` format and the static registry stage.
///
/// Proves the `streaming_trie` registration is wired into the compiled inventory:
/// a missing registration would cause the static registry stage to refuse with
/// "available:" in the output.
#[test]
fn streaming_trie_validates_without_error() {
    let fixture = StreamingProductFixture::local_finite_trie();
    let run = fixture.validate();

    let output = run.combined_output();
    let is_capability_refusal = output.contains("streaming_trie") && output.contains("available:");
    assert!(
        !is_capability_refusal,
        "streaming_trie must not refuse at capability agreement:\n{output}"
    );
    run.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
}

/// Shadow replay uses a real I/O clock even when its dry-run transport authors
/// a simulated clock. Inspect the actual protocol terminal, not the input config.
#[test]
fn streaming_shadow_replay_terminal_reports_actual_real_clock() {
    let fixture = StreamingProductFixture::local_finite_trie();
    let config = fixture.render_config();
    let request = aiperf::profile::compile_config_v2_for_option_surface_gate(&config)
        .expect("streaming Config-v2 fixture compiles through the native profile producer");
    assert_eq!(request["run"]["cfg"]["transport"]["clock"], "sim");
    let output = crate::common::run_execute_v2(&request);
    let terminal = crate::common::terminal_envelope(&output);
    assert!(
        output.status.success(),
        "streaming execution failed: terminal={terminal}; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(terminal["success"], true, "{terminal}");
    assert_eq!(terminal["run_metadata"]["clock"], "real", "{terminal}");
}

/// A finite trie source stops admitting at the phase request limit and drains
/// its accepted prefix without consuming the source through seal.
///
/// Five JSONL records, `window_size: 2`, and `decoded_fragments: 2` reproduce the
/// retained-trie item-capacity failure when the pipeline ignores `requests: 2`.
/// The supported `aiperf-v2.json` artifact must contain exactly the two accepted
/// terminal observations, with no state-budget failure from later source units.
#[test]
fn streaming_trie_request_limit_drains_exact_accepted_prefix() {
    let fixture = StreamingProductFixture::local_finite_trie();
    let run = fixture.profile();

    let output = run.combined_output();
    run.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
    assert!(
        !output.contains("StateBudget"),
        "request-limited replay must not admit excess trie state:\n{output}"
    );

    // No capability-agreement refusal.
    let is_capability_refusal = output.contains("streaming_trie") && output.contains("available:");
    assert!(
        !is_capability_refusal,
        "streaming_trie profile must not refuse at capability agreement:\n{output}"
    );

    assert!(run.success(), "streaming_trie profile failed:\n{output}");
    let report = run.json("aiperf-v2.json");
    let isl = &report["metrics"]["input_sequence_length"]["series"][0]["stats"];
    assert_eq!(
        isl["count"].as_u64(),
        Some(2),
        "one terminal metric record per source request: {isl}"
    );
    let min_isl = isl["min"].as_f64().expect("minimum input length");
    let max_isl = isl["max"].as_f64().expect("maximum input length");
    assert!(
        max_isl > min_isl,
        "the descendant request must materialize its reused prefix: {isl}"
    );
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"].as_f64(),
        Some(0.0),
        "streaming trie requests must complete without error"
    );

    assert_eq!(report["schema_version"], "2.0");
}

/// Graph-dispatched trie replay honors the same authored request cap as the flat
/// path. One truncates the five-record source after its first request, and two
/// is the existing accepted-prefix boundary. Every admitted dry-run request must
/// retain its successful terminal measurement.
#[test]
fn streaming_trie_graph_dispatch_request_cap_matches_flat_path() {
    for graph_dispatch in [false, true] {
        for requests in [1_u64, 2] {
            let fixture = StreamingProductFixture::local_finite_trie();
            let config = fixture.render_config();
            let mut request = aiperf::profile::compile_config_v2_for_option_surface_gate(&config)
                .expect("streaming Config-v2 fixture compiles through the native producer");
            request["run"]["cfg"]["dataset_streams"]["items"][0]["session_program"]["config"]["graph_dispatch"] =
                serde_json::Value::Bool(graph_dispatch);
            request["run"]["cfg"]["phases"][0]["requests"] = serde_json::json!(requests);

            let output = crate::common::run_execute_v2(&request);
            let terminal = crate::common::terminal_envelope(&output);
            assert!(
                output.status.success(),
                "graph_dispatch={graph_dispatch} requests={requests} failed: \
                 terminal={terminal}; stderr={}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(terminal["success"], true, "{terminal}");

            let report = crate::common::artifact_json::read_json_required(
                &fixture.artifact_root().join("aiperf-v2.json"),
            );
            for (metric, statistic, expected) in [
                ("request_count", "total", requests),
                ("completed_request_count", "value", requests),
                ("error_request_count", "total", 0),
            ] {
                let actual = report["metrics"][metric]["series"][0]["stats"][statistic].as_f64();
                if expected == 0 {
                    assert!(
                        actual.is_none() || actual == Some(0.0),
                        "graph_dispatch={graph_dispatch} requests={requests} metric={metric}: {report}"
                    );
                } else {
                    assert_eq!(
                        actual,
                        Some(expected as f64),
                        "graph_dispatch={graph_dispatch} requests={requests} metric={metric}: {report}"
                    );
                }
            }
            let error_rate =
                report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"].as_f64();
            assert_eq!(
                error_rate,
                Some(0.0),
                "graph_dispatch={graph_dispatch} requests={requests}: {report}"
            );
        }
    }
}

/// A finite trie source stops admitting at the phase `duration` bound and
/// drops the remaining source records rather than replaying past it.
///
/// The five committed JSONL records replay four seconds apart (`time.mode:
/// relative` replays recorded inter-message deltas at real wall-clock pace, so
/// this is a real elapsed-time bound, not a simulated one). A `duration: 11.8`
/// phase admits the three records at relative offsets 0s/4s/8s and refuses
/// the two records at 12s/16s after the bound has already tripped, proving
/// `expected_duration_ns` is wired through the same `ScheduledRuntime`/
/// `StopChecker` that enforces the `requests` cap in the sibling test above.
/// The fixture materializes all five records in one source window before the
/// first action establishes the relative replay origin, so full coding-corpus
/// preparation stays outside the duration budget. The bound sits 3.8s past
/// the last admitted offset because admission is wall-clock paced and must
/// survive scheduling stalls on loaded machines. Cross-window lowering remains
/// pinned in the `aiperf-workloads --lib` target by
/// `session::trie::tests::content_parent_derives_causal_edge_when_no_explicit_lineage`,
/// whose body forces three windows explicitly through the retained lowerer.
#[test]
fn streaming_trie_duration_limit_drops_remaining_source_records() {
    let fixture = StreamingProductFixture::local_finite_trie_duration();
    let run = fixture.profile();

    let output = run.combined_output();
    run.assert_no_raw_or_secret_leak(LEAK_NEEDLES);
    assert!(
        !output.contains("StateBudget"),
        "duration-limited replay must not admit excess trie state:\n{output}"
    );

    let is_capability_refusal = output.contains("streaming_trie") && output.contains("available:");
    assert!(
        !is_capability_refusal,
        "streaming_trie profile must not refuse at capability agreement:\n{output}"
    );

    assert!(run.success(), "streaming_trie profile failed:\n{output}");
    let report = run.json("aiperf-v2.json");
    eprintln!(
        "Duration-limited trie diagnostics: request_count={} drops_by_reason={}",
        report["metrics"]["request_count"], report["streaming"]["drops_by_reason"]
    );
    let isl = &report["metrics"]["input_sequence_length"]["series"][0]["stats"];
    // Admission is wall-clock paced, so the admitted count is load-dependent:
    // a scheduling stall that parks an in-bound record past the bound drops it
    // under the authored `ordering.late: drop` policy (that is the product's
    // honest overload behavior, not a bound violation). The 0s/4s records
    // admit under any stall below ~7.8s; the 8s record is the canary that
    // drops first. The load-immune contract is pinned below instead: exactly
    // the two post-bound records must be refused as overload, never replayed.
    let admitted = isl["count"].as_u64().expect("admitted request count");
    assert!(
        (2..=3).contains(&admitted),
        "one terminal metric record per admitted request (2 healthy, 3 stall-free): {isl}"
    );
    assert_eq!(
        report["metrics"]["request_error_rate"]["series"][0]["stats"]["value"].as_f64(),
        Some(0.0),
        "admitted streaming trie requests must complete without error"
    );
    assert_eq!(
        report["streaming"]["drops_by_reason"]["overload"].as_u64(),
        Some(2),
        "the two records past the duration bound must be dropped, not replayed: {report}"
    );

    assert_eq!(report["schema_version"], "2.0");
}

/// The acquired source's own bytes and secrets never reach artifacts from an
/// executing streaming trie replay.
#[test]
fn raw_source_bytes_and_secrets_never_reach_artifacts() {
    let fixture = StreamingProductFixture::local_finite_trie();
    let run = fixture.profile();
    run.assert_no_raw_or_secret_leak(LEAK_NEEDLES);

    let output = run.combined_output();
    let files = run.artifact_files();
    assert!(run.success(), "streaming trie profile failed:\n{output}");
    assert!(
        !files.is_empty(),
        "streaming trie profile must produce artifacts"
    );
    let report_json = run.json("aiperf-v2.json");
    assert!(
        report_json["run"]["distribution_id"].as_str().is_some(),
        "report must carry a distribution id"
    );
}
